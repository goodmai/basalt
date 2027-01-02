import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

public final class Qwen3ASRModel: Module, LLMModel, KVCacheDimensionProvider, LoRAModel {
    public static let modelType = Qwen3ASRConfiguration.modelType
    public static let supportedModelTypes = Qwen3ASRConfiguration.supportedModelTypes
    public static let maxTranscribeTokens = 1024

    public let configuration: Qwen3ASRConfiguration
    public let vocabularySize: Int
    public let kvHeads: [Int]

    @ModuleInfo(key: "audio_tower") public var audioTower: Qwen3ASRAudioTower
    @ModuleInfo(key: "language_model") public var languageModel: Qwen3ASRTextBackbone
    @ModuleInfo(key: "lm_head") var lmHead: Linear?
    @ModuleInfo(key: "score") var score: Linear?

    public var loraLayers: [Module] { languageModel.layers }

    public init(_ config: Qwen3ASRConfiguration) {
        self.configuration = config
        self.vocabularySize = config.textConfig.vocabSize
        self.kvHeads = Array(repeating: config.textConfig.numKeyValueHeads, count: config.textConfig.numHiddenLayers)
        self._audioTower.wrappedValue = Qwen3ASRAudioTower(config.audioConfig)
        self._languageModel.wrappedValue = Qwen3ASRTextBackbone(config.textConfig)
        if config.taskMode == .forcedAlign {
            self._score.wrappedValue = Linear(config.textConfig.hiddenSize, config.classifyNum, bias: false)
        } else if !config.textConfig.tieWordEmbeddings {
            self._lmHead.wrappedValue = Linear(config.textConfig.hiddenSize, config.textConfig.vocabSize, bias: false)
        }
        super.init()
    }

    public convenience init(configurationData data: Data) throws {
        let decoded = try JSONDecoder.json5().decode(Qwen3ASRConfiguration.self, from: data).validated()
        self.init(decoded)
    }

    public func newCache(parameters: GenerateParameters?) throws -> [any KVCache] {
        try (0 ..< configuration.textConfig.numHiddenLayers).map { _ in
            try makeAttentionKVCache(parameters: parameters)
        }
    }

    public func encodeAudio(_ melFeatures: MLXArray) -> MLXArray {
        audioTower(melFeatures)
    }

    public func projectHead(_ hidden: MLXArray) -> MLXArray {
        if let score {
            return score(hidden)
        }
        if let lmHead {
            return lmHead(hidden)
        }
        return languageModel.embedTokens.asLinear(hidden)
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        let ids = inputs.ndim == 1 ? inputs.expandedDimensions(axis: 0) : inputs
        return projectHead(languageModel(ids, cache: cache))
    }

    public func callAsFunction(_ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?) -> LMOutput {
        LMOutput(logits: callAsFunction(input.tokens, cache: cache), state: state)
    }

    public func prepare(
        _ input: LMInput,
        cache: [KVCache],
        state: LMOutput.State?,
        prefill: PrefillParameters
    ) throws -> PrepareResult {
        guard let audio = input.audio else {
            return .tokens(try BasaltChunkedPrefill.prefillAllButTail(
                model: self, input: input, cache: cache, state: state, prefill: prefill
            ))
        }
        let ids = input.text.tokens.ndim == 1 ? input.text.tokens.expandedDimensions(axis: 0) : input.text.tokens
        let features = encodeAudio(audio.features)
        let merged = try mergeAudioEmbeddings(inputIds: ids, audioFeatures: features)
        guard merged.dim(1) > 0 else {
            throw BasaltError.invalidRequestStructure(details: "qwen3_asr multimodal prompt is empty")
        }
        let processed = try prefill.forEachChunk(total: merged.dim(1)) { range in
            _ = languageModel.forwardHidden(merged[0..., range, 0...], cache: cache)
            asyncEval(cache)
        }
        if processed > 0 { eval(cache) }
        let hidden = languageModel.forwardHidden(merged[0..., processed..., 0...], cache: cache)
        prefill.progress?(merged.dim(1), merged.dim(1))
        return .logits(LMOutput(logits: projectHead(hidden[0..., (hidden.dim(1) - 1)...]), state: state))
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var canonicalized: [(String, MLXArray)] = []
        canonicalized.reserveCapacity(weights.count)
        var convShapes: [String: [Int]] = [:]
        var sawAudioTowerWeights = false
        var sawPostLayerNorm = false
        for (rawKey, rawValue) in weights {
            guard let canonical = Qwen3ASRWeightKeyMapper.canonicalize(
                rawKey,
                taskMode: configuration.taskMode,
                tieWordEmbeddings: configuration.textConfig.tieWordEmbeddings
            ) else {
                continue
            }
            if canonical.hasPrefix("audio_tower.conv2d") || canonical.hasPrefix("audio_tower.layers.") {
                sawAudioTowerWeights = true
            }
            if canonical == "audio_tower.ln_post.weight" {
                sawPostLayerNorm = true
            }
            if canonical.hasPrefix("audio_tower.conv2d"), canonical.hasSuffix(".weight") {
                convShapes[canonical] = rawValue.shape
            }
            canonicalized.append((canonical, rawValue))
        }
        let checkpointIsOIHW = Qwen3ASRWeightKeyMapper.inferConv2dOIHWLayout(
            shapesByCanonicalKey: convShapes,
            audioConfig: configuration.audioConfig
        )
        var sanitized: [String: MLXArray] = [:]
        sanitized.reserveCapacity(canonicalized.count)
        for (canonical, rawValue) in canonicalized {
            var value = rawValue
            if Qwen3ASRWeightKeyMapper.needsConv2dOIHWToOHWITranspose(
                canonicalKey: canonical,
                tensorShape: value.shape,
                audioConfig: configuration.audioConfig,
                checkpointIsOIHW: checkpointIsOIHW
            ) {
                value = value.transposed(0, 2, 3, 1)
            }
            sanitized[canonical] = value
        }
        if sawAudioTowerWeights && !sawPostLayerNorm {
            audioTower.disablePostLayerNorm()
        } else if sawPostLayerNorm {
            audioTower.enablePostLayerNormIfNeeded()
        }
        FlintModel.quantizeModulesMatchingPackedWeights(in: self, weights: sanitized)
        return sanitized
    }
}

extension Qwen3ASRModel {
    public func mergeAudioEmbeddings(
        inputIds: MLXArray,
        audioFeatures: MLXArray
    ) throws(BasaltError) -> MLXArray {
        let ids = inputIds.ndim == 1 ? inputIds.expandedDimensions(axis: 0) : inputIds
        guard ids.ndim == 2, ids.dim(0) > 0, ids.dim(1) > 0 else {
            throw .invalidRequestStructure(details: "qwen3_asr inputIds must have shape [batch, seq] with positive dimensions")
        }
        let hiddenDim = configuration.textConfig.hiddenSize
        let flatFeatures: MLXArray
        if audioFeatures.ndim == 2 {
            flatFeatures = audioFeatures
        } else if audioFeatures.ndim == 3 {
            flatFeatures = audioFeatures.reshaped(-1, audioFeatures.dim(2))
        } else {
            throw .invalidRequestStructure(details: "qwen3_asr audioFeatures must be 2D or 3D")
        }
        guard flatFeatures.dim(1) == hiddenDim else {
            throw .invalidRequestStructure(
                details: "qwen3_asr audio feature width (\(flatFeatures.dim(1))) != text hidden_size (\(hiddenDim))"
            )
        }
        let mask = ids .== Int32(configuration.audioTokenId)
        let placeholderCount = mask.asType(.int32).sum().item(Int.self)
        let featureCount = flatFeatures.dim(0)
        guard placeholderCount == featureCount else {
            throw .invalidRequestStructure(
                details: "qwen3_asr audio placeholder count (\(placeholderCount)) != encoded audio frames (\(featureCount))"
            )
        }
        let inBounds = (ids .>= Int32(0)) .&& (ids .< Int32(configuration.textConfig.vocabSize))
        let safeIds = MLX.where(inBounds .&& (.!mask), ids, Int32(0))
        let textEmbeds = languageModel.embedTokens(safeIds)
        guard featureCount > 0 else { return textEmbeds }
        let rawIndex = cumsum(mask.reshaped(-1).asType(.int32), axis: 0) - Int32(1)
        let clipped = MLX.clip(rawIndex, min: Int32(0), max: Int32(featureCount - 1)).reshaped(mask.shape)
        return MLX.where(
            mask[.ellipsis, .newAxis],
            flatFeatures.take(clipped, axis: 0).asType(textEmbeds.dtype),
            textEmbeds
        )
    }

    public func forwardHidden(
        inputIds: MLXArray,
        melFeatures: MLXArray? = nil,
        cache: [KVCache]? = nil
    ) throws(BasaltError) -> MLXArray {
        let ids = inputIds.ndim == 1 ? inputIds.expandedDimensions(axis: 0) : inputIds
        guard let melFeatures else {
            return languageModel(ids, cache: cache)
        }
        let audioFeatures = encodeAudio(melFeatures)
        let merged = try mergeAudioEmbeddings(inputIds: ids, audioFeatures: audioFeatures)
        return languageModel.forwardHidden(merged, cache: cache)
    }

    public func forwardLogits(
        inputIds: MLXArray,
        melFeatures: MLXArray? = nil,
        cache: [KVCache]? = nil
    ) throws(BasaltError) -> MLXArray {
        projectHead(try forwardHidden(inputIds: inputIds, melFeatures: melFeatures, cache: cache))
    }

    public func predictTimestampLogits(
        inputIds: MLXArray,
        melFeatures: MLXArray
    ) throws(BasaltError) -> MLXArray {
        guard configuration.taskMode == .forcedAlign, let score else {
            throw .invalidRequestStructure(details: "qwen3_asr predictTimestamps requires a ForcedAligner configuration")
        }
        let hidden = try forwardHidden(inputIds: inputIds, melFeatures: melFeatures, cache: nil)
        return score(hidden)
    }

    public func predictTimestamps(
        inputIds: MLXArray,
        melFeatures: MLXArray,
        words: [String]? = nil,
        maxDurationMs: Double? = nil
    ) throws(BasaltError) -> (logits: MLXArray, timestamps: [Qwen3AlignedWordTimestamp]) {
        guard melFeatures.size > 0, MLX.isFinite(melFeatures).all().item(Bool.self) else {
            throw .invalidRequestStructure(details: "qwen3_asr melFeatures must be non-empty and finite")
        }
        let ids = inputIds.ndim == 1 ? inputIds.expandedDimensions(axis: 0) : inputIds
        let logits = try predictTimestampLogits(inputIds: ids, melFeatures: melFeatures)
        guard ids.dim(0) == 1 else {
            throw .invalidRequestStructure(details: "qwen3_asr word timestamp decoding expects batch size 1, got \(ids.dim(0))")
        }
        let rawIds = ids[0].asType(.int32).asArray(Int32.self).map(Int.init)
        let resolvedWords: [String]
        let positions: [Int]
        if let words {
            resolvedWords = words
            positions = try Qwen3ForcedAlignmentCore.timestampPositions(
                in: rawIds,
                timestampTokenId: configuration.timestampTokenId,
                expectedWordCount: words.count
            )
        } else {
            positions = rawIds.enumerated().compactMap { $1 == configuration.timestampTokenId ? $0 : nil }
            guard positions.count.isMultiple(of: 2) else {
                throw .invalidRequestStructure(details: "qwen3_asr forced alignment found odd timestamp token count \(positions.count)")
            }
            resolvedWords = (0 ..< (positions.count / 2)).map { "word_\($0)" }
        }
        guard !positions.isEmpty else { return (logits, []) }
        let selected = logits[0].take(MLXArray(positions.map(Int32.init)), axis: 0).asType(.float32)
        guard MLX.isFinite(selected).all().item(Bool.self) else {
            throw .nonFiniteLogits
        }
        let predicted = argMax(selected, axis: -1).asType(.int32).asArray(Int32.self).map(Int.init)
        let timestamps = try Qwen3ForcedAlignmentCore.decodeWordTimestamps(
            classIndices: predicted,
            words: resolvedWords,
            segmentTimeMs: configuration.timestampSegmentTimeMs,
            maxDurationMs: maxDurationMs,
            classifyNum: configuration.classifyNum
        )
        return (logits, timestamps)
    }

    public static func registerAliases() async {
        for type in supportedModelTypes {
            await LLMTypeRegistry.shared.registerModelType(type) { data in
                try Qwen3ASRModel(configurationData: data)
            }
        }
    }
}

extension Qwen3ASRModel: SpeechRecognitionModel {
    public func transcribe(
        audio: [Float],
        tokenizer: any MLXLMCommon.Tokenizer,
        temperature: Float,
        language: String?
    ) throws -> String {
        try transcribe(
            audio: audio,
            tokenizer: tokenizer,
            temperature: temperature,
            language: language,
            maxTokens: Self.maxTranscribeTokens
        )
    }

    public func transcribe(
        audio: [Float],
        tokenizer: any MLXLMCommon.Tokenizer,
        temperature: Float,
        language: String?,
        maxTokens: Int
    ) throws -> String {
        guard configuration.taskMode == .transcribe else {
            throw BasaltError.invalidRequestStructure(
                details: "qwen3_asr forced aligner cannot transcribe without reference text; call predictTimestamps instead"
            )
        }
        guard !audio.isEmpty else { return "" }
        guard audio.count <= AudioChunk.maxResampledSamples else {
            throw BasaltError.invalidRequestStructure(details: "qwen3_asr audio exceeds maximum sample count \(AudioChunk.maxResampledSamples)")
        }
        guard audio.allSatisfy(\.isFinite) else {
            throw BasaltError.invalidRequestStructure(details: "qwen3_asr audio contains non-finite samples")
        }
        let frames = max(1, (audio.count - 1) / WhisperAudio.hopLength + 1)
        let filters = WhisperAudio.melFilters(count: configuration.audioConfig.numMelBins)
        let mel = WhisperAudio.logMel(audio[...], filters: filters, frames: frames)
            .transposed(1, 0)
            .expandedDimensions(axis: 0)
        let audioFeatures = encodeAudio(mel)
        let promptIds = buildTranscriptionPromptIds(
            audioFrameCount: audioFeatures.dim(1),
            tokenizer: tokenizer,
            language: language
        )
        let merged = try mergeAudioEmbeddings(
            inputIds: MLXArray(promptIds.map(Int32.init)).reshaped(1, -1),
            audioFeatures: audioFeatures
        )
        let ids = try decodeAutoregressive(mergedEmbeddings: merged, temperature: temperature, maxTokens: maxTokens)
        return tokenizer.decode(tokenIds: ids, skipSpecialTokens: true).trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private func buildTranscriptionPromptIds(
        audioFrameCount: Int,
        tokenizer: any MLXLMCommon.Tokenizer,
        language: String?
    ) -> [Int] {
        var ids: [Int] = []
        ids.reserveCapacity(audioFrameCount + 32)
        ids.append(contentsOf: tokenizer.encode(text: "<|im_start|>system\n<|im_end|>\n<|im_start|>user\n", addSpecialTokens: false))
        if let startId = configuration.audioStartTokenId { ids.append(startId) }
        ids.append(contentsOf: repeatElement(configuration.audioTokenId, count: audioFrameCount))
        if let endId = configuration.audioEndTokenId { ids.append(endId) }
        let suffix = language.map { "<|im_end|>\n<|im_start|>assistant\nlanguage \($0)<asr_text>" }
            ?? "<|im_end|>\n<|im_start|>assistant\n"
        ids.append(contentsOf: tokenizer.encode(text: suffix, addSpecialTokens: false))
        return ids
    }

    private func decodeAutoregressive(mergedEmbeddings: MLXArray, temperature: Float, maxTokens: Int) throws -> [Int] {
        let budget = min(maxTokens, max(0, configuration.textConfig.maxPositionEmbeddings - mergedEmbeddings.dim(1)))
        guard budget > 0 else { return [] }
        let cache = try newCache(parameters: nil)
        let stopIds = Set(configuration.textConfig.eosTokenIds)
        let firstLogits = projectHead(languageModel.forwardHidden(mergedEmbeddings, cache: cache))[0..., -1, 0...]
        var current = pickToken(firstLogits, temperature: temperature)
        var generated: [Int] = []
        while generated.count < budget {
            try Task.checkCancellation()
            let next: MLXArray? = generated.count + 1 < budget
                ? pickToken(callAsFunction(current.reshaped(1, 1), cache: cache)[0..., -1, 0...], temperature: temperature)
                : nil
            if let next { asyncEval(next) }
            let tokenId = current.item(Int.self)
            guard !stopIds.contains(tokenId) else { break }
            generated.append(tokenId)
            guard let next else { break }
            current = next
        }
        return generated
    }

    private func pickToken(_ logits: MLXArray, temperature: Float) -> MLXArray {
        let floatLogits = logits.asType(.float32)
        guard temperature > 1e-4, temperature.isFinite else {
            return argMax(floatLogits, axis: -1)
        }
        return categorical(floatLogits * (1 / temperature), axis: -1)
    }
}
