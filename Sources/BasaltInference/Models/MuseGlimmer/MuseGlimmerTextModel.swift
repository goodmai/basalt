import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXVLM
import BasaltCore

extension ReasoningConfig {
    static let museGlimmer = ReasoningConfig(
        startDelimiter: " to=self<|message|>", endDelimiter: "<|eom|>", promptStrategy: .none,
        budgetTransition: ReasoningBudgetTransition(afterEndDelimiter: "<|start|>assistant to=user<|message|>"))
}

private struct MuseGlimmerTextEnvelope: Decodable {
    let textConfiguration: MuseGlimmerTextConfiguration

    private enum Key: String, CodingKey {
        case text = "text_config", vision = "vision_config", layers = "num_hidden_layers"
    }

    init(from decoder: any Decoder) throws {
        let fields = try decoder.container(keyedBy: Key.self)
        let nested = try fields.contains(.text) && !fields.decodeNil(forKey: .text)
        let text = nested ? try fields.superDecoder(forKey: .text) : decoder
        try Self.validateLayerCount(in: text, path: "text_config")
        if try fields.contains(.vision) && !fields.decodeNil(forKey: .vision) {
            try Self.validateLayerCount(in: fields.superDecoder(forKey: .vision), path: "vision_config")
        }
        textConfiguration = try MuseGlimmerTextConfiguration(from: text)
    }

    private static func validateLayerCount(in decoder: any Decoder, path: String) throws {
        let fields = try decoder.container(keyedBy: Key.self)
        guard let count = try fields.decodeIfPresent(Int.self, forKey: .layers) else { return }
        guard (1 ... MuseGlimmerConversionGuard.maxHiddenLayers).contains(count) else {
            throw BasaltError.modelConfigurationInvalid(path: path, reason: "muse_glimmer num_hidden_layers out of range")
        }
    }
}

extension MuseGlimmerTextConfiguration {
    public static func decodeFlexible(from data: Data) throws -> MuseGlimmerTextConfiguration {
        try JSONDecoder.json5().decode(MuseGlimmerTextEnvelope.self, from: data).textConfiguration.validated()
    }

    public func validated() throws(BasaltError) -> MuseGlimmerTextConfiguration {
        guard vocabularySize > 0, hiddenSize > 0, intermediateSize > 0, hiddenLayers > 0,
              headDimensions > 0, maxPositionEmbeddings > 0, slidingWindow > 0 else {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "muse_glimmer requires positive vocab_size, hidden_size, intermediate_size, head_dim, num_hidden_layers, max_position_embeddings and sliding_window"
            )
        }
        guard attentionHeads > 0, kvHeads > 0, attentionHeads.isMultiple(of: kvHeads) else {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "muse_glimmer num_attention_heads (\(attentionHeads)) must be divisible by num_key_value_heads (\(kvHeads))"
            )
        }
        try MuseGlimmerConversionGuard.validateTextGeometryBounds(self, path: modelType)
        guard maxPositionEmbeddings <= Int(Int32.max),
              slidingWindow <= Int(Int32.max) - MuseGlimmerSWACache.defaultMaxVerifyTokens else {
            throw .modelConfigurationInvalid(path: modelType, reason: "muse_glimmer positions exceed Int32 cache capacity")
        }
        guard layerTypes.count == hiddenLayers, layerRopeTheta.count == hiddenLayers else {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "muse_glimmer layer_types (\(layerTypes.count)) and layer_rope_theta (\(layerRopeTheta.count)) must match num_hidden_layers (\(hiddenLayers))"
            )
        }
        guard layerRopeTheta.allSatisfy({ $0 >= 0 && $0.isFinite }) else {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "muse_glimmer layer_rope_theta values must be finite and non-negative"
            )
        }
        if let invalid = layerTypes.first(where: { $0 != "sliding_attention" && $0 != "full_attention" }) {
            throw .modelConfigurationInvalid(path: modelType, reason: "unsupported muse_glimmer layer_type '\(invalid)'")
        }
        return self
    }
}

package struct MuseGlimmerAuxCaptureSpec {
    package let targetLayerIds: [Int]
    package let tapStyle: DFlashTapStyle
}

public final class MuseGlimmerTextModelInner: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    @ModuleInfo(key: "embed_norm") var embedNorm: MuseGlimmerScalelessRMSNorm
    @ModuleInfo var layers: [MuseGlimmerTextDecoderLayer]
    @ModuleInfo var norm: RMSNorm

    let config: MuseGlimmerTextConfiguration
    private let fullAttentionIndex: Int?
    private let slidingAttentionIndex: Int?
    package private(set) var cpuEmbedOffloadDecision: CPUEmbeddingOffloadDecision?

    private let compiledEmbed = CompiledTrace<MuseGlimmerTextModelInner>(state: { [$0.embedTokens] }) { inner, args in
        [inner.embedNorm(inner.embedTokens(args[0]))]
    }

    private let compiledFinalNorm = CompiledTrace<MuseGlimmerTextModelInner>(state: { [$0.norm] }) { inner, args in
        [inner.norm(args[0])]
    }

    public init(_ config: MuseGlimmerTextConfiguration) {
        self.config = config
        self._embedTokens.wrappedValue = Embedding(embeddingCount: config.vocabularySize, dimensions: config.hiddenSize)
        self._embedNorm.wrappedValue = MuseGlimmerScalelessRMSNorm(eps: config.rmsNormEps)
        self._layers.wrappedValue = (0 ..< config.hiddenLayers).map { MuseGlimmerTextDecoderLayer(config, layerIndex: $0) }
        self._norm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self.fullAttentionIndex = config.layerTypes.firstIndex(of: "full_attention")
        self.slidingAttentionIndex = config.layerTypes.firstIndex(of: "sliding_attention")
        super.init()
    }

    package var usesCPUEmbedOffload: Bool {
        cpuEmbedOffloadDecision?.shouldOffload == true && !training && MuseGlimmerCPUEmbedOffload.canGatherOnCPU(embedTokens)
    }

    package func setCPUEmbedOffloadDecision(_ decision: CPUEmbeddingOffloadDecision?) {
        if let decision, decision.shouldOffload, !MuseGlimmerCPUEmbedOffload.canGatherOnCPU(embedTokens) {
            cpuEmbedOffloadDecision = .keepOnGPU(reason: .invalidTableGeometry)
        } else {
            cpuEmbedOffloadDecision = decision
        }
        invalidateCompiledTraces()
    }

    package func invalidateFusedCache() {
        for layer in layers { layer.invalidateFusedCache() }
        if let decision = cpuEmbedOffloadDecision, decision.shouldOffload,
           !MuseGlimmerCPUEmbedOffload.canGatherOnCPU(embedTokens) {
            cpuEmbedOffloadDecision = nil
        }
    }

    @discardableResult
    public override func update(
        parameters: ModuleParameters, verify: VerifyUpdate, path: [String] = [], modulePath: [String] = []
    ) throws -> Self {
        do {
            let updated = try super.update(parameters: parameters, verify: verify, path: path, modulePath: modulePath)
            updated.invalidateFusedCache()
            updated.invalidateCompiledTraces()
            return updated
        } catch {
            invalidateFusedCache()
            invalidateCompiledTraces()
            throw error
        }
    }

    @discardableResult
    public override func update(
        modules: ModuleChildren, verify: VerifyUpdate, path: [String] = [], modulePath: [String] = []
    ) throws -> Self {
        do {
            let updated = try super.update(modules: modules, verify: verify, path: path, modulePath: modulePath)
            updated.invalidateFusedCache()
            updated.invalidateCompiledTraces()
            return updated
        } catch {
            invalidateFusedCache()
            invalidateCompiledTraces()
            throw error
        }
    }

    public override func updateModule(key: String, _ value: Any) throws {
        do {
            try super.updateModule(key: key, value)
            invalidateFusedCache()
            invalidateCompiledTraces()
        } catch {
            invalidateFusedCache()
            invalidateCompiledTraces()
            throw error
        }
    }

    public func callAsFunction(_ inputs: MLXArray? = nil, cache: [KVCache]? = nil, inputEmbedding: MLXArray? = nil) -> MLXArray {
        forwardWithCaptures(inputs: inputs, cache: cache, inputEmbedding: inputEmbedding, capture: nil, probe: currentBasaltForwardProbe).hidden
    }

    package func forwardWithCaptures(
        inputs: MLXArray?,
        cache: [KVCache]?,
        inputEmbedding: MLXArray?,
        capture: MuseGlimmerAuxCaptureSpec?,
        probe: (any ForwardProbe)?
    ) -> (hidden: MLXArray, fusedAuxHidden: MLXArray?) {
        let canCompile = Device.defaultDevice() == .gpu && !training && probe == nil
        var h = resolveInitialHidden(inputs: inputs, inputEmbedding: inputEmbedding, canCompile: canCompile)
        let (batch, seqLen) = (h.dim(0), h.dim(1))
        let useCompiled = canCompile && (1 ... MuseGlimmerFusedLinearGroup.defaultMaxFusedRows).contains(seqLen)
        let (fullMask, slidingMask) = resolveMasks(seqLen: seqLen, cache: cache)
        let sharedPos = Self.sharedPositions(batch: batch, seqLen: seqLen, cache: cache)
        let targetSet = capture.map { Set($0.targetLayerIds) } ?? []
        var captured: [Int: MLXArray] = [:]
        captured.reserveCapacity(targetSet.count)
        let auxProbe = probe as? DFlash2AuxHiddenProbe

        for (index, layer) in layers.enumerated() {
            auxProbe?.blockInput(layer: index, h)
            let layerCache = cache.flatMap { index < $0.count ? $0[index] : nil }
            let layerPos = sharedPos ?? MuseGlimmerTextAttention.resolvePositions(batch: batch, length: seqLen, ropeOffset: layerCache?.ropeOffset)
            let context = MuseGlimmerLayerStepContext(
                mask: layer.isSliding ? slidingMask : fullMask,
                cache: layerCache, positions: layerPos, probe: probe, useCompiled: useCompiled, standardCausalMask: true
            )
            h = layer.forward(h, context: context)
            if let probe { h = probe.residual(layer: index, h) }
            if let capture, targetSet.contains(index) {
                captured[index] = capture.tapStyle == .blockInput ? contiguous(h) : h
            }
        }
        let fusedAux = capture.flatMap { Self.fuseCaptures(captured, spec: $0, fallback: h) }
        return (useCompiled ? compiledFinalNorm(self, h) : norm(h), fusedAux)
    }
}

extension MuseGlimmerTextModelInner {
    private func resolveInitialHidden(inputs: MLXArray?, inputEmbedding: MLXArray?, canCompile: Bool) -> MLXArray {
        if let inputEmbedding { return inputEmbedding }
        guard let inputs else { preconditionFailure("MuseGlimmerTextModelInner requires inputs or inputEmbedding") }
        let ids = inputs.ndim == 1 ? inputs[.newAxis] : inputs
        if let decision = cpuEmbedOffloadDecision, decision.shouldOffload, !training,
           MuseGlimmerCPUEmbedOffload.canGatherOnCPU(embedTokens) {
            return embedNorm(MuseGlimmerCPUEmbedOffload.gather(ids, from: embedTokens, decision: decision))
        }
        if canCompile && (1 ... MuseGlimmerFusedLinearGroup.defaultMaxFusedRows).contains(ids.dim(1)) {
            return compiledEmbed(self, ids)
        }
        return embedNorm(embedTokens(ids))
    }

    private func resolveMasks(
        seqLen: Int, cache: [KVCache]?
    ) -> (full: MLXFast.ScaledDotProductAttentionMaskMode, sliding: MLXFast.ScaledDotProductAttentionMaskMode) {
        let fullRep = fullAttentionIndex.flatMap { slot in cache.flatMap { slot < $0.count ? $0[slot] : nil } }
        let slidingRep = slidingAttentionIndex.flatMap { slot in cache.flatMap { slot < $0.count ? $0[slot] : nil } }
        let fullMask = makeAttentionMask(n: seqLen, cache: fullRep, windowSize: nil)
        let slidingMask: MLXFast.ScaledDotProductAttentionMaskMode = slidingAttentionIndex == nil
            ? .none
            : makeAttentionMask(n: seqLen, cache: slidingRep, windowSize: config.slidingWindow)
        return (fullMask, slidingMask)
    }

    private static func sharedPositions(batch: Int, seqLen: Int, cache: [KVCache]?) -> MLXArray? {
        guard seqLen > 0 else { return nil }
        guard let cache, !cache.isEmpty else {
            return MuseGlimmerTextAttention.resolvePositions(batch: batch, length: seqLen, ropeOffset: nil)
        }
        guard case .scalar(let firstOffset) = cache[0].ropeOffset else { return nil }
        for entry in cache.dropFirst() {
            guard case .scalar(let value) = entry.ropeOffset, value == firstOffset else { return nil }
        }
        return MuseGlimmerTextAttention.resolvePositions(batch: batch, length: seqLen, ropeOffset: .scalar(firstOffset))
    }

    private static func fuseCaptures(_ captured: [Int: MLXArray], spec: MuseGlimmerAuxCaptureSpec, fallback: MLXArray) -> MLXArray? {
        guard !spec.targetLayerIds.isEmpty else { return nil }
        let parts = spec.targetLayerIds.map { captured[$0] ?? fallback }
        return parts.count > 1 ? concatenated(parts, axis: -1) : parts.first
    }
}

public final class MuseGlimmerTextModel: Module, LLMModel, KVCacheDimensionProvider, LoRAModel, BasaltProbableModel {
    public static let modelType = "muse_glimmer_text"
    public static let multimodalModelType = "muse_glimmer"

    public let vocabularySize: Int
    public let kvHeads: [Int]
    public let configuration: MuseGlimmerTextConfiguration

    package var dflashTargetLayerIds: [Int]?
    package var dflashTapStyle: DFlashTapStyle = .blockInput
    var defersNativeGGUFPreparation = false

    @ModuleInfo(key: "model") public var model: MuseGlimmerTextModelInner
    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    private let compiledHead = CompiledTrace<MuseGlimmerTextModel>(
        state: { model in model.lmHead.map { [$0] } ?? [model.model.embedTokens] }
    ) { model, args in
        let raw = model.projectRawLogits(args[0])
        return [
            MuseGlimmerMetalKernels.scaleAndSoftcapLogits(
                raw, multiplier: model.configuration.outputMultiplier, softcap: model.configuration.finalLogitSoftcapping
            )
        ]
    }

    public init(_ config: MuseGlimmerTextConfiguration) {
        self.configuration = config
        self.vocabularySize = config.vocabularySize
        self.kvHeads = Array(repeating: config.kvHeads, count: config.hiddenLayers)
        self._model.wrappedValue = MuseGlimmerTextModelInner(config)
        if !config.tieWordEmbeddings {
            self._lmHead.wrappedValue = Linear(config.hiddenSize, config.vocabularySize, bias: false)
        }
        super.init()
    }

    public var loraLayers: [Module] { model.layers }
    public var toolCallFormat: ToolCallFormat? { .atem }

    public var reasoningConfig: ReasoningConfig? { .museGlimmer }

    package func invalidateFusedCache() { model.invalidateFusedCache() }

    public func prepare() throws {
        guard !defersNativeGGUFPreparation else { return }
        var changed = false
        let snapshot = MuseGlimmerCPUEmbedOffload.liveMemorySnapshot(for: self)
        applyGGUFProjectionBudget(snapshot)
        if model.cpuEmbedOffloadDecision == nil {
            if MuseGlimmerCPUEmbedOffload.shouldOffload(for: self, memory: snapshot) {
                model.setCPUEmbedOffloadDecision(MuseGlimmerCPUEmbedOffload.evaluatePolicy(for: self, memory: snapshot))
                changed = true
            }
        }
        Memory.clearCache()
        for index in model.layers.indices {
            if autoreleasepool(invoking: { model.layers[index].prepareFusedPacks(installViews: true) }) {
                changed = true
                Memory.clearCache()
            }
        }
        if changed { compiledHead.invalidate() }
        Memory.clearCache()
    }

    @discardableResult
    public override func update(
        parameters: ModuleParameters, verify: VerifyUpdate, path: [String] = [], modulePath: [String] = []
    ) throws -> Self {
        do {
            let updated = try super.update(parameters: parameters, verify: verify, path: path, modulePath: modulePath)
            updated.invalidateFusedCache()
            updated.invalidateCompiledTraces()
            return updated
        } catch {
            invalidateFusedCache()
            invalidateCompiledTraces()
            throw error
        }
    }

    @discardableResult
    public override func update(
        modules: ModuleChildren, verify: VerifyUpdate, path: [String] = [], modulePath: [String] = []
    ) throws -> Self {
        do {
            let updated = try super.update(modules: modules, verify: verify, path: path, modulePath: modulePath)
            updated.invalidateFusedCache()
            updated.invalidateCompiledTraces()
            return updated
        } catch {
            invalidateFusedCache()
            invalidateCompiledTraces()
            throw error
        }
    }

    public override func updateModule(key: String, _ value: Any) throws {
        do {
            try super.updateModule(key: key, value)
            invalidateFusedCache()
            invalidateCompiledTraces()
        } catch {
            invalidateFusedCache()
            invalidateCompiledTraces()
            throw error
        }
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        let was1D = inputs.ndim == 1
        let logits = forwardWithProbe(was1D ? inputs[.newAxis] : inputs, cache: cache, probe: currentBasaltForwardProbe)
        return was1D ? logits.squeezed(axis: 0) : logits
    }

    package func forwardWithProbe(_ inputs: MLXArray, cache: [KVCache]?, probe: (any ForwardProbe)?) -> MLXArray {
        let activeProbe = probe ?? currentBasaltForwardProbe
        let result = model.forwardWithCaptures(inputs: inputs, cache: cache, inputEmbedding: nil, capture: nil, probe: activeProbe)
        return projectLogits(result.hidden, allowCompiled: activeProbe == nil)
    }

    public func callAsFunction(_ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?) -> LMOutput {
        let ids = input.tokens.ndim == 1 ? input.tokens[.newAxis] : input.tokens
        let emitMTP = state?[mtpEmitFlagKey] ?? false
        let targetIds = emitMTP ? (dflashTargetLayerIds ?? []) : []
        let activeProbe = currentBasaltForwardProbe
        let capture = targetIds.isEmpty ? nil : MuseGlimmerAuxCaptureSpec(targetLayerIds: targetIds, tapStyle: dflashTapStyle)
        let result = model.forwardWithCaptures(inputs: ids, cache: cache, inputEmbedding: nil, capture: capture, probe: activeProbe)
        let logits = projectLogitsForTextCall(result.hidden, emitMTP: emitMTP, allowCompiled: activeProbe == nil)
        guard emitMTP else { return LMOutput(logits: logits, state: state) }
        var outState = state ?? LMOutput.State()
        outState[mtpLastHiddenStatesKey] = result.fusedAuxHidden ?? result.hidden
        if outState[mtpSharedKVStatesKey] == nil { outState[mtpSharedKVStatesKey] = [:] }
        if outState[mtpSharedKVOffsetsKey] == nil { outState[mtpSharedKVOffsetsKey] = [:] }
        if outState[mtpSharedKVSourceIndicesKey] == nil { outState[mtpSharedKVSourceIndicesKey] = [:] }
        return LMOutput(logits: logits, state: outState)
    }

    package func forward(inputs: MLXArray?, cache: [KVCache]?, inputEmbedding: MLXArray?) -> MLXArray {
        let activeProbe = currentBasaltForwardProbe
        let result = model.forwardWithCaptures(inputs: inputs, cache: cache, inputEmbedding: inputEmbedding, capture: nil, probe: activeProbe)
        return projectLogits(result.hidden, allowCompiled: activeProbe == nil)
    }

    package func projectLogits(_ hidden: MLXArray, allowCompiled: Bool = true) -> MLXArray {
        if allowCompiled, !training, Device.defaultDevice() == .gpu,
           hidden.ndim == 3, (1 ... MuseGlimmerFusedLinearGroup.defaultMaxFusedRows).contains(hidden.dim(1)) {
            return compiledHead(self, hidden)
        }
        var logits = projectRawLogits(hidden)
        if !training {
            return MuseGlimmerMetalKernels.scaleAndSoftcapLogits(
                logits, multiplier: configuration.outputMultiplier, softcap: configuration.finalLogitSoftcapping
            )
        }
        logits = logits * configuration.outputMultiplier
        let cap = configuration.finalLogitSoftcapping
        if cap > 0 { logits = tanh(logits / cap) * cap }
        return logits
    }

    public func newCache(parameters: GenerateParameters?) throws -> [any KVCache] {
        try MuseGlimmerKVCacheFactory.makeCaches(configuration: configuration, parameters: parameters)
    }
}

extension MuseGlimmerTextModel {
    public var isPulsarDecodeEnabled: Bool { model.layers.allSatisfy(\.isPulsarDecodeEnabled) }

    public func setPulsarDecodeEnabled(_ enabled: Bool) {
        for layer in model.layers { layer.setPulsarDecodeEnabled(enabled) }
        invalidateCompiledTraces()
    }

    public func prepare(
        _ input: LMInput,
        cache: [any KVCache],
        state: LMOutput.State?,
        prefill: PrefillParameters
    ) throws -> PrepareResult {
        let prepared = try Qwen4Model.prepareTextInput(model: self, input: input, cache: cache, state: state, prefill: prefill)
        guard state?[mtpEmitFlagKey] != true, case .tokens(let tail) = prepared else { return prepared }
        let singleSequence = input.text.mask == nil && (tail.tokens.ndim < 2 || tail.tokens.dim(0) == 1)
        let tailLength = tail.tokens.ndim > 0 ? tail.tokens.dim(-1) : 0
        guard !training, singleSequence, prefill.lastRowLogitsOnly, currentBasaltForwardProbe == nil, tailLength > 1 else {
            return prepared
        }
        let activeCache = cache.isEmpty ? nil : cache
        let ids = tail.tokens.ndim == 1 ? tail.tokens[.newAxis] : tail.tokens
        let logits = withPreparedCache(cache, lengths: tail.sequenceLengths) {
            let result = model.forwardWithCaptures(inputs: ids, cache: activeCache, inputEmbedding: nil, capture: nil, probe: nil)
            return projectLogits(result.hidden[.ellipsis, (-1)..., 0...], allowCompiled: true)
        }
        let total = input.text.tokens.size
        prefill.progress?(total, total)
        return .logits(LMOutput(logits: logits, state: state))
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var out = [String: MLXArray](minimumCapacity: weights.count)
        for (rawKey, value) in weights {
            if rawKey.contains("rotary_emb.inv_freq")
                || rawKey.hasPrefix("vision_tower.")
                || rawKey.hasPrefix("vision_adapter.")
                || rawKey.hasPrefix("vision_projection")
                || rawKey.hasPrefix("model.vision_tower.")
                || rawKey.hasPrefix("model.vision_adapter.")
                || rawKey.hasPrefix("model.vision_projection") {
                continue
            }
            var key = rawKey
            if key.hasPrefix("language_model.model.") {
                key = "model." + key.dropFirst("language_model.model.".count)
            } else if key.hasPrefix("model.language_model.") {
                key = "model." + key.dropFirst("model.language_model.".count)
            } else if key.hasPrefix("language_model.lm_head.") {
                key = "lm_head." + key.dropFirst("language_model.lm_head.".count)
            }
            if configuration.tieWordEmbeddings && key.hasPrefix("lm_head.") { continue }
            out[key] = value
        }
        return out
    }
}

extension MLXInferenceEngine {
    static func registerMuseGlimmerAliases() async {
        for type in [MuseGlimmerTextModel.modelType, MuseGlimmerTextModel.multimodalModelType, "muse-glimmer"] {
            await LLMTypeRegistry.shared.registerModelType(type) { data in
                MuseGlimmerTextModel(try MuseGlimmerTextConfiguration.decodeFlexible(from: data))
            }
        }
        await VLMTypeRegistry.shared.registerModelType(MuseGlimmerTextModel.multimodalModelType) { data in
            _ = try MuseGlimmerTextConfiguration.decodeFlexible(from: data)
            let config = try JSONDecoder.json5().decode(MuseGlimmerConfiguration.self, from: data)
            try config.visionConfiguration.validateMuseGlimmer()
            let visionMetadata = try MuseGlimmerVisionMetadata.decodeFlexible(from: data)
            return MuseGlimmerVLM(config, visionMetadata: visionMetadata)
        }
    }
}

private struct MuseGlimmerVisionEnvelope: Decodable {
    let visionConfiguration: MuseGlimmerVisionMetadata?

    enum CodingKeys: String, CodingKey {
        case visionConfiguration = "vision_config"
    }
}

public struct MuseGlimmerVisionMetadata: Decodable, Sendable, Equatable {
    public let maxPositionEmbeddings: Int?
    public let useIJPosEncoding: Bool
    public let videoCompressionRatio: Int

    public var videoPoolFactor: Int {
        guard videoCompressionRatio > 0 else { return 0 }
        return Int(Double(videoCompressionRatio).squareRoot().rounded())
    }

    public init(maxPositionEmbeddings: Int? = nil, useIJPosEncoding: Bool = false, videoCompressionRatio: Int = 1) {
        self.maxPositionEmbeddings = maxPositionEmbeddings
        self.useIJPosEncoding = useIJPosEncoding
        self.videoCompressionRatio = videoCompressionRatio
    }

    enum CodingKeys: String, CodingKey {
        case maxPositionEmbeddings = "max_position_embeddings"
        case useIJPosEncoding = "use_ij_pos_encoding"
        case videoCompressionRatio = "video_compression_ratio"
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.maxPositionEmbeddings = try container.decodeIfPresent(Int.self, forKey: .maxPositionEmbeddings)
        self.useIJPosEncoding = try container.decodeIfPresent(Bool.self, forKey: .useIJPosEncoding) ?? false
        self.videoCompressionRatio = try container.decodeIfPresent(Int.self, forKey: .videoCompressionRatio) ?? 1
    }

    public static func decodeFlexible(from data: Data) throws -> MuseGlimmerVisionMetadata {
        let decoder = JSONDecoder.json5()
        if let nested = try decoder.decode(MuseGlimmerVisionEnvelope.self, from: data).visionConfiguration {
            return try nested.validated()
        }
        return try decoder.decode(MuseGlimmerVisionMetadata.self, from: data).validated()
    }

    public func validated() throws(BasaltError) -> MuseGlimmerVisionMetadata {
        if let maxPositionEmbeddings, maxPositionEmbeddings <= 0 {
            throw .modelConfigurationInvalid(
                path: "muse_glimmer_vision",
                reason: "muse_glimmer vision_config max_position_embeddings (\(maxPositionEmbeddings)) must be positive"
            )
        }
        let factor = videoPoolFactor
        let (square, overflow) = factor.multipliedReportingOverflow(by: factor)
        guard videoCompressionRatio > 0, !overflow, square == videoCompressionRatio else {
            throw .modelConfigurationInvalid(
                path: "muse_glimmer_vision",
                reason: "muse_glimmer vision_config video_compression_ratio (\(videoCompressionRatio)) must be a positive perfect square"
            )
        }
        return self
    }
}

extension MuseGlimmerVisionConfiguration {
    func validateMuseGlimmer() throws(BasaltError) {
        guard hiddenSize > 0, intermediateSize > 0, hiddenLayers > 0, attentionHeads > 0,
              hiddenSize.isMultiple(of: attentionHeads), mergeSize > 0, patchSize > 0, patchTemporal > 0,
              positionEmbeddingHeight > 0, positionEmbeddingWidth > 0, layerTypes.count == hiddenLayers
        else {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "invalid muse_glimmer vision_config dimensions or layer_types (\(layerTypes.count) vs \(hiddenLayers))"
            )
        }
    }
}
