import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXVLM

public final class QwenAudioJevDecisionHeads: Module {
    @ModuleInfo(key: "choice") public var choice: Linear
    @ModuleInfo(key: "noul") public var noul: Linear
    @ModuleInfo(key: "score") public var score: Linear

    public init(hiddenSize: Int, maxChoiceOptions: Int, maxScoreLevels: Int) {
        self._choice.wrappedValue = Linear(hiddenSize, maxChoiceOptions, bias: true)
        self._noul.wrappedValue = Linear(hiddenSize, 1, bias: true)
        self._score.wrappedValue = Linear(hiddenSize, maxScoreLevels, bias: true)
        super.init()
    }
}

public enum QwenAudioJevCheckpoint {
    private static let textNormSuffixes: [String] = [
        ".input_layernorm.weight",
        ".post_attention_layernorm.weight",
        "language_model.norm.weight",
        ".q_norm.weight",
        ".k_norm.weight",
    ]

    public static func sanitize(
        _ weights: [String: MLXArray],
        config: QwenAudioJevConfiguration,
        model: QwenAudioJevModel
    ) -> [String: MLXArray] {
        let expected = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        var remapped: [String: MLXArray] = [:]
        remapped.reserveCapacity(weights.count)
        for (rawKey, value) in weights {
            if shouldDrop(rawKey, arHeadRemoved: config.arHeadRemoved) { continue }
            remapped[normalizeKey(rawKey)] = value
        }
        let hasRawTextConv = remapped.contains { key, value in
            key.hasPrefix("language_model.") && key.contains("conv1d.weight") && value.ndim == 3 && value.dim(-1) != 1 && value.dim(1) == 1
        }
        let hasPyTorchAudioConv = hasRawTextConv || remapped.contains { key, value in
            guard key.hasPrefix("audio_encoder.conv"), key.hasSuffix(".conv.weight"),
                  value.ndim == 3, let expectedShape = expected[key]?.shape else { return false }
            return value.shape != expectedShape && [value.dim(0), value.dim(2), value.dim(1)] == expectedShape
        }
        var sanitized: [String: MLXArray] = [:]
        sanitized.reserveCapacity(remapped.count)
        for (key, rawValue) in remapped {
            sanitized[key] = transformWeight(
                key: key,
                value: rawValue,
                expectedShape: expected[key]?.shape,
                shiftTextNorms: hasRawTextConv,
                transposeSquareAudioConv: hasPyTorchAudioConv
            )
        }
        FlintModel.quantizeModulesMatchingPackedWeights(in: model, weights: sanitized)
        return sanitized
    }

    private static func shouldDrop(_ key: String, arHeadRemoved: Bool) -> Bool {
        if key.contains("rotary_emb.inv_freq") || key.contains(".mtp.") || key.hasPrefix("mtp.") {
            return true
        }
        if arHeadRemoved, key.hasPrefix("lm_head.") || key.hasPrefix("language_model.lm_head.") {
            return true
        }
        return false
    }

    private static func normalizeKey(_ rawKey: String) -> String {
        if rawKey.hasPrefix("model.language_model.") {
            return "language_model." + rawKey.dropFirst("model.language_model.".count)
        }
        if rawKey.hasPrefix("language_model.model.") {
            return "language_model." + rawKey.dropFirst("language_model.model.".count)
        }
        for prefix in ["audio_encoder.", "audio_adaptor.", "jev_decision_head."] {
            let wrapped = "model." + prefix
            if rawKey.hasPrefix(wrapped) {
                return prefix + rawKey.dropFirst(wrapped.count)
            }
        }
        return rawKey
    }

    private static func transformWeight(
        key: String,
        value: MLXArray,
        expectedShape: [Int]?,
        shiftTextNorms: Bool,
        transposeSquareAudioConv: Bool
    ) -> MLXArray {
        if key.hasPrefix("language_model."), key.contains("conv1d.weight"),
           value.ndim == 3, value.dim(-1) != 1, value.dim(1) == 1 {
            return value.movedAxis(source: 2, destination: 1)
        }
        if key.hasPrefix("audio_encoder.conv"), key.hasSuffix(".conv.weight"),
           value.ndim == 3, let expectedShape {
            let needsSwap = (value.shape != expectedShape && [value.dim(0), value.dim(2), value.dim(1)] == expectedShape)
                || (transposeSquareAudioConv && value.shape == expectedShape && value.dim(1) == value.dim(2))
            if needsSwap {
                return value.transposed(0, 2, 1)
            }
        }
        if shiftTextNorms, key.hasPrefix("language_model."), value.ndim == 1,
           textNormSuffixes.contains(where: { key.hasSuffix($0) }) {
            return value + MLXArray(1, dtype: value.dtype)
        }
        return value
    }
}

public final class QwenAudioJevModel: Module, LLMModel, KVCacheDimensionProvider {
    public static let modelType = QwenAudioJevConfiguration.modelType
    public static let supportedModelTypes = QwenAudioJevConfiguration.supportedModelTypes

    public let configuration: QwenAudioJevConfiguration
    public let vocabularySize: Int
    public let kvHeads: [Int]

    @ModuleInfo(key: "audio_encoder") public var audioEncoder: QwenAudioJevAudioEncoder
    @ModuleInfo(key: "audio_adaptor") public var audioAdaptor: QwenAudioJevAdaptor
    @ModuleInfo(key: "language_model") public var languageModel: QwenAudioJevTextBackbone
    @ModuleInfo(key: "jev_decision_head") public var jevDecisionHead: QwenAudioJevDecisionHeads

    public init(_ configuration: QwenAudioJevConfiguration) {
        self.configuration = configuration
        self.vocabularySize = configuration.textConfig.vocabSize
        self.kvHeads = Array(
            repeating: configuration.textConfig.numKeyValueHeads,
            count: configuration.textConfig.numHiddenLayers
        )
        self._audioEncoder.wrappedValue = QwenAudioJevAudioEncoder(configuration.audioConfig)
        self._audioAdaptor.wrappedValue = QwenAudioJevAdaptor(
            audioConfig: configuration.audioConfig,
            textHiddenSize: configuration.hiddenSize
        )
        self._languageModel.wrappedValue = QwenAudioJevTextBackbone(configuration.textConfig)
        self._jevDecisionHead.wrappedValue = QwenAudioJevDecisionHeads(
            hiddenSize: configuration.hiddenSize,
            maxChoiceOptions: configuration.maxChoiceOptions,
            maxScoreLevels: configuration.maxScoreLevels
        )
        super.init()
        train(false)
    }

    public convenience init(configurationData data: Data) throws {
        let decoded = try JSONDecoder.json5().decode(QwenAudioJevConfiguration.self, from: data).validated()
        self.init(decoded)
    }

    public var loraLayers: [Module] {
        languageModel.layers + audioEncoder.layers
    }

    public func newCache(parameters: GenerateParameters?) throws -> [any KVCache] {
        try languageModel.layers.map { layer in
            if layer.isLinear {
                return MambaCache()
            }
            return try makeAttentionKVCache(parameters: parameters)
        }
    }

    public func prepare(
        _ input: LMInput,
        cache: [KVCache],
        state: LMOutput.State?,
        prefill: PrefillParameters
    ) throws -> PrepareResult {
        if configuration.arHeadRemoved {
            throw BasaltError.invalidRequestStructure(
                details: "qwen_audio_jev has ar_head_removed=true and runs single-pass audio decisions via decide(...), not autoregressive token generation"
            )
        }
        return .tokens(try prefillAllButTail(input, cache: cache, state: state, prefill: prefill))
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        let ids = inputs.ndim == 1 ? inputs.reshaped(1, -1) : inputs
        let hidden = languageModel.forwardEmbeds(languageModel.embed(ids), cache: cache)
        return jevDecisionHead.choice(hidden)
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        QwenAudioJevCheckpoint.sanitize(weights, config: configuration, model: self)
    }

    public static func registerAliases() async {
        for type in supportedModelTypes {
            await LLMTypeRegistry.shared.registerModelType(type) { data in
                try QwenAudioJevModel(configurationData: data)
            }
            await VLMTypeRegistry.shared.registerModelType(type) { data in
                try QwenAudioJevModel(configurationData: data)
            }
        }
    }
}

extension QwenAudioJevModel {
    public func encodeAudio(_ melFeatures: MLXArray) throws(BasaltError) -> MLXArray {
        let mel3D = try validateMelFeatures(melFeatures)
        return audioAdaptor(audioEncoder(mel3D))
    }

    public func forwardMultimodalHidden(
        inputIds: MLXArray,
        melFeatures: MLXArray?,
        audioSpanStart: Int? = nil
    ) throws(BasaltError) -> (hidden: MLXArray, audioFrameCount: Int) {
        let ids = try validateInputIds(inputIds)
        let textEmbeds = languageModel.embed(ids)
        guard let melFeatures else {
            return (languageModel.forwardEmbeds(textEmbeds, cache: nil), 0)
        }
        let audioEmbeds = try encodeAudio(melFeatures)
        let audioCount = audioEmbeds.dim(1)
        let seqLen = ids.dim(1)
        let start = resolveAudioSpanStart(audioSpanStart, inputIds: ids)
        guard start >= 0, start <= seqLen, audioCount <= seqLen - start else {
            throw .invalidRequestStructure(
                details: "audio span starting at \(start) with \(audioCount) frames exceeds text sequence length \(seqLen)"
            )
        }
        let merged = spliceAudio(
            textEmbeds: textEmbeds,
            audioEmbeds: audioEmbeds.asType(textEmbeds.dtype),
            start: start
        )
        return (languageModel.forwardEmbeds(merged, cache: nil), audioCount)
    }

    public func decide(
        inputIds: MLXArray,
        melFeatures: MLXArray?,
        audioSpanStart: Int? = nil,
        decisionPosition: Int? = nil,
        question: QwenAudioJevQuestionKind
    ) throws(BasaltError) -> QwenAudioJevDecisionResult {
        try QwenAudioJevDecisionCore.validate(question: question, config: configuration)
        let (hidden, audioFrames) = try forwardMultimodalHidden(
            inputIds: inputIds,
            melFeatures: melFeatures,
            audioSpanStart: audioSpanStart
        )
        let seqLen = hidden.dim(1)
        let pos = decisionPosition ?? (seqLen - 1)
        guard pos >= 0, pos < seqLen else {
            throw .invalidRequestStructure(
                details: "decisionPosition \(pos) outside sequence range 0..<\(seqLen)"
            )
        }
        let decisionHidden = hidden[0, pos, 0...].expandedDimensions(axis: 0)
        return try decodeHead(decisionHidden: decisionHidden, question: question, audioFrames: audioFrames)
    }

    private func decodeHead(
        decisionHidden: MLXArray,
        question: QwenAudioJevQuestionKind,
        audioFrames: Int
    ) throws(BasaltError) -> QwenAudioJevDecisionResult {
        switch question {
        case .choice(let options):
            let raw = jevDecisionHead.choice(decisionHidden).asType(.float32).reshaped(-1)
            eval(raw)
            return try QwenAudioJevDecisionCore.decodeChoice(
                logits: raw.asArray(Float.self).map(Double.init),
                options: options,
                maxChoiceOptions: configuration.maxChoiceOptions,
                audioFrameCount: audioFrames
            )
        case .noul:
            let raw = jevDecisionHead.noul(decisionHidden).asType(.float32).reshaped(-1)
            eval(raw)
            guard let logit = raw.asArray(Float.self).first else { throw .nonFiniteLogits }
            return try QwenAudioJevDecisionCore.decodeNoul(
                logit: Double(logit),
                audioFrameCount: audioFrames
            )
        case .score(let levels, let minValue, let maxValue):
            let raw = jevDecisionHead.score(decisionHidden).asType(.float32).reshaped(-1)
            eval(raw)
            return try QwenAudioJevDecisionCore.decodeScore(
                logits: raw.asArray(Float.self).map(Double.init),
                levels: levels,
                minValue: minValue,
                maxValue: maxValue,
                maxScoreLevels: configuration.maxScoreLevels,
                audioFrameCount: audioFrames
            )
        }
    }
}

extension QwenAudioJevModel {
    private func validateMelFeatures(_ melFeatures: MLXArray) throws(BasaltError) -> MLXArray {
        guard melFeatures.dtype == .float16 || melFeatures.dtype == .bfloat16 || melFeatures.dtype == .float32 else {
            throw .invalidRequestStructure(details: "melFeatures must have floating-point dtype")
        }
        let expectedBins = configuration.audioConfig.inputSize
        let mel3D: MLXArray
        if melFeatures.ndim == 2 {
            guard melFeatures.dim(0) > 0, melFeatures.dim(1) == expectedBins else {
                throw .invalidRequestStructure(details: "expected 2D melFeatures [frames>0, \(expectedBins)], got \(melFeatures.shape)")
            }
            mel3D = melFeatures.expandedDimensions(axis: 0)
        } else if melFeatures.ndim == 3 {
            guard melFeatures.dim(0) == 1, melFeatures.dim(1) > 0, melFeatures.dim(2) == expectedBins else {
                throw .invalidRequestStructure(details: "expected 3D melFeatures [1, frames>0, \(expectedBins)], got \(melFeatures.shape)")
            }
            mel3D = melFeatures
        } else {
            throw .invalidRequestStructure(details: "melFeatures must be rank 2 or 3, got rank \(melFeatures.ndim)")
        }
        guard MLX.isFinite(mel3D).all().item(Bool.self) else {
            throw .invalidRequestStructure(details: "melFeatures must contain only finite values")
        }
        return mel3D
    }

    private func validateInputIds(_ inputIds: MLXArray) throws(BasaltError) -> MLXArray {
        guard inputIds.dtype == .int32 || inputIds.dtype == .int64 else {
            throw .invalidRequestStructure(details: "inputIds must have integer dtype")
        }
        let rawIds: MLXArray
        if inputIds.ndim == 1 {
            guard inputIds.dim(0) > 0 else {
                throw .invalidRequestStructure(details: "inputIds must be non-empty")
            }
            rawIds = inputIds.expandedDimensions(axis: 0)
        } else if inputIds.ndim == 2 {
            guard inputIds.dim(0) == 1, inputIds.dim(1) > 0 else {
                throw .invalidRequestStructure(details: "expected single-sequence inputIds [1, seqLen>0], got \(inputIds.shape)")
            }
            rawIds = inputIds
        } else {
            throw .invalidRequestStructure(details: "inputIds must be rank 1 or 2, got rank \(inputIds.ndim)")
        }
        let seqLen = rawIds.dim(1)
        guard seqLen <= configuration.textConfig.maxPositionEmbeddings else {
            throw .contextLengthExceeded(maxTokens: configuration.textConfig.maxPositionEmbeddings, requested: seqLen)
        }
        let wide = rawIds.asType(.int64)
        let minId = wide.min().item(Int64.self)
        let maxId = wide.max().item(Int64.self)
        guard minId >= 0, maxId < Int64(vocabularySize), maxId <= Int64(Int32.max) else {
            throw .invalidRequestStructure(details: "inputIds contain token outside vocabulary 0..<\(vocabularySize)")
        }
        return rawIds.asType(.int32)
    }

    private func resolveAudioSpanStart(_ explicit: Int?, inputIds: MLXArray) -> Int {
        if let explicit { return explicit }
        guard let audioTokenId = configuration.audioTokenId else { return 0 }
        let ids = inputIds.reshaped(-1).asArray(Int32.self)
        return ids.firstIndex(of: Int32(audioTokenId)) ?? 0
    }

    private func spliceAudio(textEmbeds: MLXArray, audioEmbeds: MLXArray, start: Int) -> MLXArray {
        let seqLen = textEmbeds.dim(1)
        let end = start + audioEmbeds.dim(1)
        var segments: [MLXArray] = []
        segments.reserveCapacity(3)
        if start > 0 { segments.append(textEmbeds[0..., 0 ..< start, 0...]) }
        segments.append(audioEmbeds)
        if end < seqLen { segments.append(textEmbeds[0..., end ..< seqLen, 0...]) }
        return segments.count == 1 ? segments[0] : concatenated(segments, axis: 1)
    }
}
