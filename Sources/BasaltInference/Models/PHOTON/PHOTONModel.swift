import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

public final class PHOTONModel: Module, LLMModel, KVCacheDimensionProvider {
    public static let modelType = PHOTONConfiguration.modelType
    public static let supportedModelTypes = PHOTONConfiguration.supportedModelTypes
    public static let decodingModeStateKey = LMOutput.Key<PHOTONDecodingMode>("basalt.photon.decodingMode")
    public static let scbKeyVisibilityModeStateKey = LMOutput.Key<PHOTONSCBKeyVisibilityMode>("basalt.photon.scbKeyVisibilityMode")

    public let vocabularySize: Int
    public let kvHeads: [Int]
    public let configuration: PHOTONConfiguration

    @ModuleInfo(key: "encoder_embed_tokens") public var encoderEmbedTokens: Embedding
    @ModuleInfo(key: "decoder_embed_tokens") public var decoderEmbedTokens: Embedding
    @ModuleInfo(key: "levels") package var levels: [PHOTONHierarchyLevel]
    @ModuleInfo(key: "lm_head") var lmHead: Linear?
    @ModuleInfo(key: "looped_trunk") public var loopedTrunk: LoopedPHOTONExecutor?
    public package(set) var lastLoopTelemetry: PHOTONLoopRunTelemetry?
    @ModuleInfo(key: "engram_bridge") public var engramBridge: PHOTONQwen4BridgeAdapter?
    @ModuleInfo(key: "sparse_copy_bypass") var sparseCopyBypass: PHOTONSparseCopyBypass?
    package var decodeBoostRuntime: PHOTONDecodeBoostRuntime?
    public var scbKeyVisibilityMode: PHOTONSCBKeyVisibilityMode
    package var scbRuntimeState = PHOTONSCBRuntimeState()
    package var lastSCBValidationError: BasaltError?

    private var embedScale: Float {
        configuration.isGemma4Donor ? Float(configuration.hiddenDim).squareRoot() : 1.0
    }

    func scaledEmbeddings(_ embedded: MLXArray) -> MLXArray {
        embedScale == 1.0 ? embedded : embedded * embedScale
    }

    var embedDType: DType {
        (decoderEmbedTokens as? QuantizedEmbedding)?.scales.dtype ?? decoderEmbedTokens.weight.dtype
    }

    public init(_ config: PHOTONConfiguration) {
        self.configuration = config
        self.scbKeyVisibilityMode = config.scbKeyVisibilityMode ?? .unrestrictedStock
        self.vocabularySize = config.vocabSize
        self.kvHeads = (0 ..< config.levels).flatMap { levelIdx in
            let enc = config.encoderLayerTypes(at: levelIdx).map {
                PHOTONAttentionSpec(config, layerType: $0).kvHeads
            }
            let dec = config.decoderLayerTypes(at: levelIdx).map {
                PHOTONAttentionSpec(config, layerType: $0).kvHeads
            }
            return enc + dec
        }
        self._encoderEmbedTokens.wrappedValue = Embedding(
            embeddingCount: config.vocabSize,
            dimensions: config.resolvedEncoderEmbedDim
        )
        self._decoderEmbedTokens.wrappedValue = Embedding(
            embeddingCount: config.vocabSize,
            dimensions: config.hiddenDim
        )
        self._levels.wrappedValue = (0 ..< config.levels).map { idx in
            PHOTONHierarchyLevel(config, levelIndex: idx)
        }
        if !config.tieWordEmbeddings {
            self._lmHead.wrappedValue = Linear(config.hiddenDim, config.vocabSize, bias: false)
        } else {
            self._lmHead.wrappedValue = nil
        }
        self._loopedTrunk.wrappedValue = Self.makeLoopedTrunk(config)
        self._engramBridge.wrappedValue = Self.makeEngramBridge(for: config)
        self._sparseCopyBypass.wrappedValue = config.sparseCopyBypass.flatMap { spec in
            spec.enabled ? PHOTONSparseCopyBypass(spec, configuration: config) : nil
        }
        super.init()
        scbRuntimeState.visibilityMode = scbKeyVisibilityMode
    }

    public convenience init(configurationData data: Data) throws {
        let config = try JSONDecoder.json5().decode(PHOTONConfiguration.self, from: data).validated()
        self.init(config)
    }

    public var loraLayers: [Module] {
        levels.flatMap { $0.encoder.layers + $0.decoder.layers }
    }

    public func newCache(parameters _: GenerateParameters?) throws -> [any KVCache] {
        (0 ..< configuration.levels).map { idx in
            PHOTONLevelCache(configuration: configuration, levelIndex: idx)
        }
    }

    @TaskLocal package static var deferLowerEncoderRelease = false

    package static func deferringLowerEncoderRelease<T>(_ body: () throws -> T) rethrows -> T {
        try $deferLowerEncoderRelease.withValue(true, operation: body)
    }

    public func releaseLowerEncoderCaches(in cache: [any KVCache]) {
        guard !Self.deferLowerEncoderRelease, configuration.levels > 1 else { return }
        for idx in 0 ..< (configuration.levels - 1) {
            (cache[idx] as? PHOTONLevelCache)?.releaseEncoderState()
        }
    }

    public func cacheFootprintSnapshot(in cache: [any KVCache]) -> PHOTONRuntimeKVSnapshot {
        let levelCaches = cache.compactMap { $0 as? PHOTONLevelCache }
        let encPos = levelCaches.map(\.encoderKVPositions)
        let encBytes = levelCaches.map(\.encoderKVBytes)
        let decPos = levelCaches.map(\.decoderWindowPositions)
        let decBytes = levelCaches.map(\.decoderKVBytes)
        let scratch = levelCaches.reduce(Int64(0)) { $0 + $1.scratchBytes }
        let total = encBytes.reduce(0, +) + decBytes.reduce(0, +) + scratch
        let lowerReleased = levelCaches.dropLast().allSatisfy(\.encoderReleased)
        return PHOTONRuntimeKVSnapshot(
            encoderKVPositionsPerLevel: encPos,
            encoderKVBytesPerLevel: encBytes,
            decoderWindowPositionsPerLevel: decPos,
            decoderKVBytesPerLevel: decBytes,
            scratchBytes: scratch,
            totalBytes: total,
            lowerEncoderLevelsReleased: lowerReleased
        )
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        forward(inputs, cache: cache, mode: configuration.decodingMode)
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        sanitizeCheckpointWeights(weights, metadata: [:])
    }

    public func sanitize(weights: [String: MLXArray], metadata: [String: String]) -> [String: MLXArray] {
        sanitizeCheckpointWeights(weights, metadata: metadata)
    }

    public func prepare() throws {
        try validatePreparedSCBState()
    }

    public func callAsFunction(_ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?) -> LMOutput {
        let mode = state?[Self.decodingModeStateKey] ?? configuration.decodingMode
        if let scbMode = state?[Self.scbKeyVisibilityModeStateKey],
           let validatedMode = try? scbMode.validated(),
           let first = cache?.first as? PHOTONLevelCache
        {
            first.scbPolicyState.visibilityMode = validatedMode
        }
        let logits = forward(input.tokens, cache: cache, mode: mode)
        return LMOutput(logits: logits, state: state)
    }

    public func prepare(
        _ input: LMInput,
        cache: [KVCache],
        state: LMOutput.State?,
        prefill: PrefillParameters
    ) throws -> PrepareResult {
        let text = input.text
        let total = text.tokens.ndim == 0 ? 0 : text.tokens.dim(-1)
        guard total > 0 else { return .tokens(text) }
        if let first = cache.first as? PHOTONLevelCache {
            let scbMode = try (state?[Self.scbKeyVisibilityModeStateKey] ?? scbKeyVisibilityMode).validated()
            configureSCBRequest(in: first, promptLength: first.offset + total, mode: scbMode)
        }
        let mode = state?[Self.decodingModeStateKey] ?? configuration.decodingMode
        if mode == .hierGen {
            return try prepareHierGen(text: text, total: total, cache: cache, prefill: prefill)
        }
        return try prepareRecGen(text: text, total: total, cache: cache, state: state, prefill: prefill)
    }

    public func forward(_ inputs: MLXArray, cache: [KVCache]?, mode: PHOTONDecodingMode) -> MLXArray {
        let batchTokens = inputs.ndim == 1 ? inputs.reshaped(1, -1) : inputs
        if engramBridge == nil,
           loopedTrunk == nil,
           cache == nil,
           batchTokens.dim(1) >= compressionRatio,
           batchTokens.dim(1).isMultiple(of: compressionRatio)
        {
            return forwardParallelUncached(batchTokens)
        }
        let isTransient = !(cache.map { $0.count == configuration.levels && $0 is [PHOTONLevelCache] } ?? false)
        let levelCaches = resolveLevelCaches(cache)
        defer { if isTransient { levelCaches[0].engramStepCache?.reset() } }
        return forwardStreaming(batchTokens, caches: levelCaches, mode: mode)
    }

    package func projectLogits(_ hidden: MLXArray) -> MLXArray {
        var logits = if let lmHead {
            lmHead(hidden)
        } else {
            decoderEmbedTokens.asLinear(hidden)
        }
        if let cap = configuration.gemma4.finalLogitSoftcapping, cap > 0 {
            logits = tanh(logits / cap) * cap
        }
        return logits
    }
}

extension PHOTONModel {
    private func prepareHierGen(
        text: LMInput.Text,
        total: Int,
        cache: [KVCache],
        prefill: PrefillParameters
    ) throws -> PrepareResult {
        let stepSize = prefill.resolvedStepSize()
        guard total > stepSize else { return .tokens(text) }
        let processed = try prefill.forEachChunk(total: total, reserving: 1) { range in
            _ = forward(slicedBatchTokens(text.tokens, range: range), cache: cache, mode: .hierGen)
            asyncEval(cache)
        }
        if processed > 0 { eval(cache) }
        let remaining = text.tokens.ndim == 1 ? text[processed...] : text[0..., processed...]
        return .tokens(remaining)
    }

    private func prepareRecGen(
        text: LMInput.Text,
        total: Int,
        cache: [KVCache],
        state: LMOutput.State?,
        prefill: PrefillParameters
    ) throws -> PrepareResult {
        let levelCaches = resolveLevelCaches(cache)
        let prefillMode: PHOTONDecodingMode = levelCaches.first?.encoderReleased == true ? .recGen : .hierGen
        if supportsVectorizedHierGenPrefill(firstOffset: levelCaches[0].offset, totalTokens: total, mode: prefillMode) {
            return try prefillVectorizedHierGen(
                text: text, total: total, levelCaches: levelCaches, state: state, prefill: prefill)
        }
        var processed = 0
        if total > 1 {
            processed = try prefill.forEachChunk(total: total, reserving: 1) { range in
                let chunk = slicedBatchTokens(text.tokens, range: range)
                _ = forwardStreaming(chunk, caches: levelCaches, mode: prefillMode)
                asyncEval(cache)
            }
        }
        let tailSlice = slicedBatchTokens(text.tokens, range: processed ..< total)
        let tailLogits = forwardStreaming(tailSlice, caches: levelCaches, mode: prefillMode)
        let lastLogits = tailLogits[0..., (tailLogits.dim(1) - 1)..., 0...]
        releaseLowerEncoderCaches(in: levelCaches)
        eval(cache)
        prefill.progress?(total, total)
        return .logits(LMOutput(logits: lastLogits, state: state))
    }

    func slicedBatchTokens(_ tokens: MLXArray, range: Range<Int>) -> MLXArray {
        if tokens.ndim == 1 {
            return tokens[range].reshaped(1, -1)
        }
        return tokens[0..., range]
    }

    package func resolveLevelCaches(_ cache: [KVCache]?) -> [PHOTONLevelCache] {
        if let cache,
           cache.count == configuration.levels,
           let typed = cache as? [PHOTONLevelCache],
           typed.first?.sparseCopyWidth == sparseCopyBypass?.spec.keyValueWidth
        {
            return typed
        }
        return (0 ..< configuration.levels).map { PHOTONLevelCache(configuration: configuration, levelIndex: $0) }
    }
}

extension PHOTONModel {
    func forwardStreaming(
        _ tokens: MLXArray,
        caches: [PHOTONLevelCache],
        mode: PHOTONDecodingMode
    ) -> MLXArray {
        let seqLen = tokens.dim(1)
        guard seqLen > 0 else {
            return MLXArray.zeros([tokens.dim(0), 0, vocabularySize], dtype: .float32)
        }
        ensureInitialized(caches: caches, batchSize: tokens.dim(0), dtype: embedDType)
        let effectiveMode: PHOTONDecodingMode = configuration.levels == 1 ? .hierGen : mode
        var cursor = 0
        var outputs: [MLXArray] = []
        let chunkSize0 = configuration.chunkFactors[0]
        while cursor < seqLen {
            let buffered = caches[0].offset % chunkSize0
            let take = Swift.min(seqLen - cursor, chunkSize0 - buffered)
            let span = tokens[0..., cursor ..< (cursor + take)]
            outputs.append(processTokenSpan(span, caches: caches, mode: effectiveMode))
            cursor += take
        }
        return outputs.count == 1 ? outputs[0] : concatenated(outputs, axis: 1)
    }

    package func ensureInitialized(
        caches: [PHOTONLevelCache],
        batchSize: Int,
        dtype: DType
    ) {
        let topIdx = configuration.levels - 1
        guard caches[topIdx].activeLatent == nil else { return }
        for idx in stride(from: topIdx, through: 0, by: -1) {
            if let bosLatent = levels[idx].bosLatent {
                let bos = broadcast(
                    bosLatent.asType(dtype),
                    to: [batchSize, 1, configuration.hiddenDim]
                )
                _ = levels[idx].encoder(bos, caches: caches[idx].encoderCaches())
            }
            let start = broadcast(
                levels[idx].startLatent.asType(dtype),
                to: [batchSize, 1, configuration.hiddenDim]
            )
            caches[idx].activeLatent = start
            let condLen = configuration.conditioningLengths[idx]
            let u = levels[idx].converter(start).reshaped(batchSize, condLen, configuration.hiddenDim)
            let decOut = levels[idx].decoder(u, caches: caches[idx].decoderCaches())
            caches[idx].lastDecoderOutput = decOut[0..., (condLen - 1) ..< condLen, 0...]
        }
    }

    private func processTokenSpan(
        _ span: MLXArray,
        caches: [PHOTONLevelCache],
        mode: PHOTONDecodingMode
    ) -> MLXArray {
        let take = span.dim(1)
        let buffered = caches[0].offset % configuration.chunkFactors[0]
        let completesChunk = (buffered + take) == configuration.chunkFactors[0]
        if !completesChunk {
            return processPartialSpan(span, caches: caches, mode: mode)
        }
        return processCompletingSpan(span, caches: caches, mode: mode)
    }

    package func processPartialSpan(
        _ span: MLXArray,
        caches: [PHOTONLevelCache],
        mode: PHOTONDecodingMode
    ) -> MLXArray {
        projectLogits(processPartialHidden(span, caches: caches, mode: mode))
    }

    func processPartialHidden(
        _ span: MLXArray,
        caches: [PHOTONLevelCache],
        mode: PHOTONDecodingMode
    ) -> MLXArray {
        let take = span.dim(1)
        let engramFeatures = lookupOneXEngram(for: span, cache0: caches[0])
        let decEmb = scaledEmbeddings(decoderEmbedTokens(span))
        let decOut = applyDecoderEngram(engramFeatures, to: levels[0].decoder(decEmb, caches: caches[0].decoderCaches()))
        if mode == .hierGen {
            caches[0].appendEncoderBuffer(applyEncoderEngram(engramFeatures, to: scaledEmbeddings(encoderEmbedTokens(span))))
        }
        let previousOffset = caches[0].offset
        advanceCacheOffsets(caches, by: take)
        let projected = applyingSparseCopy(decOut, embeddings: decEmb, cache: caches[0])
        if requiresSequentialVerification {
            caches[0].appendProjectedHidden(projected, previousOffset: previousOffset)
        }
        return projected
    }

    private func processCompletingSpan(
        _ span: MLXArray,
        caches: [PHOTONLevelCache],
        mode: PHOTONDecodingMode
    ) -> MLXArray {
        let take = span.dim(1)
        let engramFeatures = lookupOneXEngram(for: span, cache0: caches[0])
        var prefixLogits: MLXArray?
        if take > 1 {
            let prefixSpan = span[0..., ..<(take - 1)]
            let embeddings = scaledEmbeddings(decoderEmbedTokens(prefixSpan))
            let decPrefix = levels[0].decoder(embeddings, caches: caches[0].decoderCaches())
            let hidden = applyDecoderEngramPrefix(engramFeatures, to: decPrefix, length: take - 1)
            prefixLogits = projectLogits(applyingSparseCopy(hidden, embeddings: embeddings, cache: caches[0]))
        }
        let projected = completeHidden(span, features: engramFeatures, caches: caches, mode: mode)
        let boundaryLogits = projectLogits(projected)
        if let prefixLogits {
            return concatenated([prefixLogits, boundaryLogits], axis: 1)
        }
        return boundaryLogits
    }

    package func supportsVectorizedHierGenPrefill(firstOffset: Int, totalTokens: Int, mode: PHOTONDecodingMode) -> Bool {
        engramBridge == nil && loopedTrunk == nil && firstOffset == 0 && mode == .hierGen && totalTokens > compressionRatio
    }

    package func advanceCacheOffsets(_ caches: [PHOTONLevelCache], by count: Int) {
        for levelCache in caches {
            levelCache.offset += count
        }
    }
}

extension PHOTONModel {
    package func advanceHierarchyBoundary(
        topCompleted: Int,
        batchSize: Int,
        caches: [PHOTONLevelCache],
        mode: PHOTONDecodingMode
    ) -> MLXArray {
        let topLevel = configuration.levels
        runUpwardCascade(topCompleted: topCompleted, caches: caches, mode: mode)
        return runDownwardCascade(
            topCompleted: topCompleted,
            topLevel: topLevel,
            batchSize: batchSize,
            caches: caches,
            mode: mode
        )
    }

    private func runUpwardCascade(
        topCompleted: Int,
        caches: [PHOTONLevelCache],
        mode: PHOTONDecodingMode
    ) {
        let topLevel = configuration.levels
        if mode == .recGen {
            guard topCompleted == topLevel else { return }
            let topIdx = topLevel - 1
            if topIdx > 0, let bottleneck = caches[topIdx].lastDecoderOutput {
                caches[topIdx].appendDecoderReconstruction(bottleneck)
            }
            if let recInput = caches[topIdx].takeDecoderReconstruction() {
                let chunked = levels[topIdx].chunker(recInput)
                caches[topIdx].lastEncoderOutput = levels[topIdx].encoder(
                    chunked, caches: caches[topIdx].encoderCaches()
                )
            }
            return
        }
        for idx in 0 ..< topCompleted {
            guard let chunkInput = caches[idx].takeEncoderBuffer() else { continue }
            let chunked = levels[idx].chunker(chunkInput)
            let encoded = levels[idx].encoder(chunked, caches: caches[idx].encoderCaches())
            caches[idx].lastEncoderOutput = encoded
            if idx + 1 < topLevel {
                caches[idx + 1].appendEncoderBuffer(encoded)
                if idx + 1 == topLevel - 1 {
                    if topCompleted == topLevel {
                        _ = caches[idx + 1].takeDecoderReconstruction()
                    } else {
                        caches[idx + 1].appendDecoderReconstruction(encoded)
                    }
                }
            }
        }
    }

    func runDownwardCascade(
        topCompleted: Int,
        topLevel: Int,
        batchSize: Int,
        caches: [PHOTONLevelCache],
        mode: PHOTONDecodingMode
    ) -> MLXArray {
        var nextConditioning: MLXArray
        if topCompleted < topLevel {
            let parentIdx = topCompleted
            let stepInput = mode == .hierGen
                ? caches[parentIdx - 1].lastEncoderOutput!
                : caches[parentIdx].lastDecoderOutput!
            if mode == .recGen && parentIdx == topLevel - 1 {
                caches[parentIdx].appendDecoderReconstruction(stepInput)
            }
            let parentOut = levels[parentIdx].decoder(stepInput, caches: caches[parentIdx].decoderCaches())
            caches[parentIdx].lastDecoderOutput = parentOut
            nextConditioning = parentOut
        } else {
            let topIdx = topLevel - 1
            let topLatent = applyLoopedTrunkIfPresent(caches[topIdx].lastEncoderOutput!)
            caches[topIdx].resetDecoder()
            caches[topIdx].activeLatent = topLatent
            let condLen = configuration.conditioningLengths[topIdx]
            let uTop = levels[topIdx].converter(topLatent).reshaped(batchSize, condLen, configuration.hiddenDim)
            let decOut = levels[topIdx].decoder(uTop, caches: caches[topIdx].decoderCaches())
            nextConditioning = decOut[0..., (condLen - 1) ..< condLen, 0...]
            caches[topIdx].lastDecoderOutput = nextConditioning
        }
        let startDown = topCompleted == topLevel ? (topLevel - 2) : (topCompleted - 1)
        if startDown >= 0 {
            for idx in stride(from: startDown, through: 0, by: -1) {
                caches[idx].resetDecoder()
                caches[idx].activeLatent = nextConditioning
                let condLen = configuration.conditioningLengths[idx]
                let u = levels[idx].converter(nextConditioning).reshaped(batchSize, condLen, configuration.hiddenDim)
                let decOut = levels[idx].decoder(u, caches: caches[idx].decoderCaches())
                nextConditioning = decOut[0..., (condLen - 1) ..< condLen, 0...]
                caches[idx].lastDecoderOutput = nextConditioning
            }
        }
        return nextConditioning
    }
}

extension PHOTONModel {
    var requiresSequentialVerification: Bool { engramBridge != nil || sparseCopyBypass != nil }

    func completeHidden(
        _ span: MLXArray,
        features engramFeatures: MLXArray?,
        caches: [PHOTONLevelCache],
        mode: PHOTONDecodingMode
    ) -> MLXArray {
        let take = span.dim(1)
        if mode == .hierGen {
            caches[0].appendEncoderBuffer(applyEncoderEngram(engramFeatures, to: scaledEmbeddings(encoderEmbedTokens(span))))
        }
        let nextTotal = caches[0].offset + take
        let transition = PHOTONChunkScheduleCore.stepTransition(configuration, processedTokenCount: nextTotal)
        let topCompleted = transition.topCompletedLevel ?? 1
        let boundaryHidden = advanceHierarchyBoundary(
            topCompleted: topCompleted,
            batchSize: span.dim(0),
            caches: caches,
            mode: mode
        )
        advanceCacheOffsets(caches, by: take)
        let boundary = applyDecoderEngramSuffix(engramFeatures, to: boundaryHidden)
        let projected = applyingSparseCopy(
            boundary,
            embeddings: scaledEmbeddings(decoderEmbedTokens(span[0..., (take - 1)...])),
            cache: caches[0]
        )
        if requiresSequentialVerification { caches[0].setProjectedHiddenBoundary(projected) }
        return projected
    }

    func applyingSparseCopy(
        _ hidden: MLXArray,
        embeddings: @autoclosure () -> MLXArray,
        cache: PHOTONLevelCache?
    ) -> MLXArray {
        guard let sparseCopyBypass else { return hidden }
        let history = sparseCopyBypass.appending(embeddings(), to: cache?.sparseCopyHistory)
        cache?.sparseCopyHistory = history
        let resolved = resolvedSCBKeyBound(historyLength: history.dim(1), cache: cache)
        if resolved.isDecodeStep {
            recordSCBDecodeStep(clamped: resolved.clamped, mode: resolved.mode)
        }
        return sparseCopyBypass(hidden, history: history, allowedKeyUpperBound: resolved.upperBound)
    }
}
