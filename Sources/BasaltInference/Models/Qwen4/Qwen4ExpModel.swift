import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

package final class Qwen4ExpSparseMoeBlock: Module, UnaryLayer {
    let topK: Int
    let normTopkProb: Bool

    @ModuleInfo(key: "gate") var gate: Linear
    @ModuleInfo(key: "switch_mlp") var switchMLP: SwitchGLU
    @ModuleInfo(key: "shared_expert") var sharedExpert: Qwen4MLP?
    @ModuleInfo(key: "shared_expert_gate") var sharedExpertGate: Linear?

    package init(_ config: Qwen4ExpConfiguration) {
        let hidden = config.base.hiddenSize
        self.topK = config.numExpertsPerToken
        self.normTopkProb = config.normTopkProb
        self._gate.wrappedValue = Linear(hidden, config.numExperts, bias: false)
        self._switchMLP.wrappedValue = SwitchGLU(
            inputDims: hidden,
            hiddenDims: config.moeIntermediateSize,
            numExperts: config.numExperts
        )
        if config.sharedExpertIntermediateSize > 0 {
            self._sharedExpert.wrappedValue = Qwen4MLP(
                hiddenSize: hidden,
                intermediateSize: config.sharedExpertIntermediateSize
            )
            self._sharedExpertGate.wrappedValue = Linear(hidden, 1, bias: false)
        } else {
            self._sharedExpert.wrappedValue = nil
            self._sharedExpertGate.wrappedValue = nil
        }
        super.init()
    }

    package func callAsFunction(_ x: MLXArray) -> MLXArray {
        forward(x, layerIdx: 0, probe: nil)
    }

    package func forward(_ x: MLXArray, layerIdx: Int, probe: (any ForwardProbe)?) -> MLXArray {
        let rawLogits = gate(x)
        let (logits, masked) = probe.map { Qwen4ForwardProbe.maskRouterLogits(rawLogits, layerIdx: layerIdx, probe: $0) } ?? (rawLogits, false)
        let (indices, weights): (MLXArray, MLXArray)
        if !training, !masked, FusedMoERouterKernel.supports(logits, k: topK) {
            let r = FusedMoERouterKernel.route(logits, k: topK, normTopkProb: normTopkProb, softmaxBeforeTopK: true, weightDType: .float32)
            (indices, weights) = (r.indices, r.weights)
        } else {
            let r = LatentMoEReduction.routeSoftmax(logits: logits, topK: topK, normTopkProb: normTopkProb)
            (indices, weights) = (r.indices, r.weights)
        }
        probe?.routerTopK(layer: layerIdx, indices: indices, gates: weights)
        if let fused = fusedDecodeForward(x, indices: indices, weights: weights) { return fused }
        if let fusedVerify = fusedVerifyForward(x, indices: indices, weights: weights) { return fusedVerify }
        let out: MLXArray
        if let tfqOut = tfq6FusedMoEForward(x: x, indices: indices, weights: weights) {
            out = tfqOut
        } else {
            let expertOut = switchMLP(x, indices)
            let sharedOut = sharedExpert?(x)
            let sharedGateLogit = sharedOut != nil ? sharedExpertGate?(x) : nil
            if !training, let fused = Qwen4FusedOps.moeReduceAddSharedGPU(
                expertOut: expertOut, weights: weights, sharedOut: sharedOut, sharedGate: sharedGateLogit
            ) { return fused }
            let reduced = (expertOut.asType(.float32) * weights.expandedDimensions(axis: -1)).sum(axis: -2).asType(x.dtype)
            guard let sharedOut else { return reduced }
            if let sharedGateLogit {
                return reduced + sigmoid(sharedGateLogit.asType(.float32)).asType(sharedOut.dtype) * sharedOut
            }
            return reduced + sharedOut
        }
        guard let sharedOut = sharedExpert?(x) else { return out }
        if let sharedGateLogit = sharedExpertGate?(x) {
            return out + sigmoid(sharedGateLogit.asType(.float32)).asType(sharedOut.dtype) * sharedOut
        }
        return out + sharedOut
    }

    private func tfq6FusedMoEForward(x: MLXArray, indices: MLXArray, weights: MLXArray) -> MLXArray? {
        let kids = switchMLP.children()
        guard case .value(let gateTFQ as TFQ6SwitchLinear) = kids["gate_proj"],
              case .value(let upTFQ as TFQ6SwitchLinear) = kids["up_proj"],
              case .value(let downTFQ as TFQ6SwitchLinear) = kids["down_proj"] else {
            return nil
        }
        let leading = Array(x.shape.dropLast())
        return TFQ6MetalKernels.fusedMoE(
            x: x, expertInds: indices, routerWeights: weights,
            gate: gateTFQ.switchBuffers, up: upTFQ.switchBuffers, down: downTFQ.switchBuffers
        ).reshaped(leading + [x.dim(-1)])
    }
}

package final class Qwen4ExpDecoderLayer: Module {
    let layerIdx: Int
    let isLinear: Bool
    let hcCount: Int
    let hasEngramPLE: Bool
    let compiledDecode = Qwen4CompiledDecodeTrace()

    @ModuleInfo(key: "linear_attn") var linearAttn: Qwen4GatedDeltaNet?
    @ModuleInfo(key: "self_attn") var selfAttn: Qwen4Attention?
    @ModuleInfo(key: "mlp") var mlp: Module
    @ModuleInfo(key: "attn_hyper_connection") var attnHyperConnection: Qwen4GatedResidual
    @ModuleInfo(key: "mlp_hyper_connection") var mlpHyperConnection: Qwen4GatedResidual
    @ModuleInfo(key: "ple") var ple: Module?

    package init(_ config: Qwen4ExpConfiguration, layerIdx: Int) {
        self.layerIdx = layerIdx
        self.isLinear = config.base.isLinearLayer(layerIdx)
        self.hcCount = config.base.hcCount
        if isLinear {
            self._linearAttn.wrappedValue = Qwen4GatedDeltaNet(config.base)
        } else {
            self._selfAttn.wrappedValue = Qwen4Attention(config.base)
        }
        self._mlp.wrappedValue = Self.makeMLP(config, layerIdx: layerIdx)
        self._attnHyperConnection.wrappedValue = Qwen4GatedResidual(config.base)
        self._mlpHyperConnection.wrappedValue = Qwen4GatedResidual(config.base)
        if let pleOrderIdx = config.engramPLEOrderIndex(for: layerIdx) {
            self._ple.wrappedValue = Qwen4MoePLEBlock(config, pleLayerIndex: pleOrderIdx)
            self.hasEngramPLE = true
        } else if config.hasPLE(at: layerIdx) {
            self._ple.wrappedValue = Qwen4ExpPLEBlock(config)
            self.hasEngramPLE = false
        } else {
            self._ple.wrappedValue = nil
            self.hasEngramPLE = false
        }
        super.init()
    }

    private static func makeMLP(_ config: Qwen4ExpConfiguration, layerIdx: Int) -> Module {
        guard config.isMoELayer(layerIdx) else { return Qwen4MLP(config.base) }
        guard let latentSize = config.latentSize else { return Qwen4ExpSparseMoeBlock(config) }
        return GroupLatentMoEMixer(
            config: GroupLatentMoEConfig(
                dimensions: .init(
                    hiddenSize: config.base.hiddenSize,
                    latentSize: latentSize,
                    moeIntermediateSize: config.moeIntermediateSize,
                    sharedExpertIntermediateSize: config.sharedExpertIntermediateSize
                ),
                routing: .init(
                    numExperts: config.numExperts,
                    numGroups: config.latentGroups,
                    topK: config.numExpertsPerToken,
                    normTopkProb: config.normTopkProb
                )
            ),
            expertLabels: config.expertLabels
        )
    }

    package func callAsFunction(
        _ hyperStates: MLXArray,
        cos: MLXArray,
        sin: MLXArray,
        tokenIds: MLXArray?,
        cache: KVCache?,
        probe: (any ForwardProbe)? = nil
    ) -> MLXArray {
        if let engramPLE = ple as? Qwen4MoePLEBlock,
           let tokenIds,
           let gdnCache = cache as? Qwen4GDNCache,
           !gdnCache.suppressMultiStepCheckpoints,
           let linearAttn,
           hyperStates.dim(1) > 1,
           hyperStates.dim(1) <= Qwen4GDNCache.maximumRewind,
           gdnCache.offset > 0
        {
            return forwardMultiStepEngramVectorized(
                hyperStates, engramPLE: engramPLE, tokenIds: tokenIds,
                linearAttn: linearAttn, gdnCache: gdnCache, probe: probe
            )
        }
        let current = applyPLE(hyperStates, tokenIds: tokenIds, dtype: hyperStates.dtype, cache: cache)
        let attnMix = attnHyperConnection.mixRawInjection(current)
        if let auxProbe = probe as? DFlash2AuxHiddenProbe {
            auxProbe.blockInput(layer: layerIdx, attnMix.mixed)
        }
        let attnOut: MLXArray
        if let linearAttn {
            attnOut = linearAttn(attnMix.mixed, cache: cache, layerIdx: layerIdx, probe: probe)
        } else if let selfAttn {
            attnOut = selfAttn(attnMix.mixed, cos: cos, sin: sin, cache: cache, layerIdx: layerIdx, probe: probe)
        } else {
            preconditionFailure("Qwen4ExpDecoderLayer missing attention module")
        }
        let afterAttn = Qwen4GatedResidual.combineRaw(
            hyperInput: current,
            sublayerOutput: attnOut,
            rawInjection: attnMix.rawInjection!,
            hcCount: hcCount
        )
        return applyMLP(afterAttn, probe: probe)
    }

    func prepareSingleOrPrefillCheckpoint(steps: Int, cache: KVCache?) {
        guard let gdnCache = cache as? Qwen4GDNCache else { return }
        if steps == 1 {
            if !gdnCache.hasCheckpoints {
                gdnCache.resetCheckpoints(savingCurrent: true)
            }
        } else {
            gdnCache.resetCheckpoints(savingCurrent: false)
        }
    }
}

public final class Qwen4ExpTextModel: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    @ModuleInfo(key: "layers") var layers: [Qwen4ExpDecoderLayer]
    @ModuleInfo(key: "hyper_connection_mixer") var hyperConnectionMixer: Qwen4GatedResidual

    let configuration: Qwen4ExpConfiguration
    let rotaryEmb: Qwen4RotaryEmbedding
    let hcCount: Int
    private let firstIndexedIndex: Int?
    var attachedRowStoreLayers: Set<Int> = []
    let residentDecode = Qwen4ResidentDecodeCache()
    package var loopBridge: Qwen4LoopBridge? = nil

    package var hasAttachedNGramRowStore: Bool { !attachedRowStoreLayers.isEmpty }

    public init(_ config: Qwen4ExpConfiguration) {
        self.configuration = config
        self.hcCount = config.base.hcCount
        self.rotaryEmb = Qwen4RotaryEmbedding(config.base)
        self._embedTokens.wrappedValue = Embedding(
            embeddingCount: config.base.vocabSize,
            dimensions: config.base.hiddenSize
        )
        let built = (0 ..< config.base.numHiddenLayers).map { Qwen4ExpDecoderLayer(config, layerIdx: $0) }
        for idx in 0 ..< max(0, built.count - 1) {
            built[idx].compiledDecode.nextVerifyGate = (built[idx + 1].mlp as? Qwen4ExpSparseMoeBlock)?.gate
        }
        self._layers.wrappedValue = built
        self._hyperConnectionMixer.wrappedValue = Qwen4GatedResidual(config.base, useCombine: false)
        self.firstIndexedIndex = built.firstIndex { !$0.isLinear }
        super.init()
    }

    public func callAsFunction(
        _ inputs: MLXArray,
        cache: [KVCache]? = nil,
        probe: (any ForwardProbe)? = nil
    ) -> MLXArray {
        let normalized = inputs.ndim == 1 ? inputs.reshaped(1, -1) : inputs
        return forward(
            embeds: embedTokens(normalized),
            pleInputIds: normalized,
            positionIds: nil,
            cache: cache,
            probe: probe
        )
    }

    public func callAsFunction(
        inputsEmbeds: MLXArray,
        pleInputIds: MLXArray?,
        positionIds: MLXArray? = nil,
        cache: [KVCache]? = nil,
        probe: (any ForwardProbe)? = nil
    ) -> MLXArray {
        let normalizedIds = pleInputIds.map { $0.ndim == 1 ? $0.reshaped(1, -1) : $0 }
        return forward(
            embeds: inputsEmbeds,
            pleInputIds: normalizedIds,
            positionIds: positionIds,
            cache: cache,
            probe: probe
        )
    }

    private func forward(
        embeds: MLXArray,
        pleInputIds: MLXArray?,
        positionIds: MLXArray?,
        cache: [KVCache]?,
        probe: (any ForwardProbe)?
    ) -> MLXArray {
        let legacyPLECache = prepareLegacyPLE(tokenIds: pleInputIds, cache: cache)
        let b = embeds.dim(0)
        let s = embeds.dim(1)
        let prefetchedPLELayers = beginEngramForwardPrefetch(tokenIds: pleInputIds, batch: b, cache: cache)
        let pastOffset = firstIndexedIndex.flatMap { idx in
            let slot = firstPassCacheIndex(forLayer: idx)
            return cache.flatMap { slot < $0.count ? $0[slot].offset : nil }
        } ?? 0
        let pos = positionIds ?? broadcast(
            MLXArray(Int32(pastOffset) ..< Int32(pastOffset + s)).reshaped(1, s),
            to: [b, s]
        )
        let (cos, sin) = rotaryEmb.cosSin(positions: pos, dtype: rotaryDType(embeds.dtype))

        var hyper = (!training ? Qwen4FusedGatedOpsKernel.gatedResidualExpand(embeds, hcCount: hcCount) : nil)
            ?? MLX.tiled(embeds, repetitions: [1, 1, hcCount])
        if let loopBridge, loopBridge.config.numPasses > 1 {
            let loopInputs = LoopedForwardInputs(
                cos: cos, sin: sin, tokenIds: pleInputIds, dtype: embeds.dtype, cache: cache, probe: probe,
                loopRequest: Qwen4LoopRequestContext.current,
                prefillPassOverride: Qwen4ExpTextModel.loopPrefillPassOverride
            )
            hyper = forwardLooped(loopBridge, initialHyper: hyper, inputs: loopInputs)
        } else if b == 1, s == 1, probe == nil,
                  let fast = forwardSingleTokenOptimistic(initialHyper: hyper, cos: cos, sin: sin, tokenIds: pleInputIds, cache: cache) {
            hyper = fast
        } else if b == 1, s == 1, probe == nil,
                  let fast = forwardSingleTokenResidentCompiled(Qwen4ResidentDecodeInputs(
                      initialHyper: hyper, cos: cos, sin: sin, tokenIds: pleInputIds,
                      cache: cache, prefetchedPLELayers: prefetchedPLELayers
                  )) {
            hyper = fast
        } else {
            for (index, layer) in layers.enumerated() {
                if index > 0, prefetchedPLELayers.contains(index) {
                    flushPrefixBeforePLEPrefetch(hyper: hyper, cache: cache, beforeLayer: index)
                }
                let layerCache = cache.flatMap { index < $0.count ? $0[index] : nil }
                hyper = layer(hyper, cos: cos, sin: sin, tokenIds: pleInputIds, cache: layerCache, probe: probe)
                if let probe { hyper = probe.residual(layer: index, hyper) }
            }
        }
        if let legacyPLECache, let pleInputIds, configuration.pleNGramSize > 1 {
            let limit = configuration.pleNGramSize - 1 + Qwen4GDNCache.maximumRewind
            legacyPLECache.pleHistory.append(pleInputIds, limit: limit)
        }
        return hyperConnectionMixer.mix(hyper).mixed
    }

    func prepareLegacyPLE(tokenIds: MLXArray?, cache: [KVCache]?) -> (any Qwen4PLEHistoryCache)? {
        guard configuration.pleMode == .legacySharded, let tokenIds else { return nil }
        let pleIndex = configuration.pleLayerIdx
        guard pleIndex >= 0, pleIndex < layers.count, let legacyPLE = layers[pleIndex].ple as? Qwen4ExpPLEBlock else {
            return nil
        }
        let pleCache = cache.flatMap { pleIndex < $0.count ? $0[pleIndex] : nil } as? any Qwen4PLEHistoryCache
        if legacyPLE.hasAttachedRowStore {
            legacyPLE.beginStepPrefetch(tokenIds: tokenIds, previousTokens: pleCache?.pleHistory.rows ?? [])
        }
        return pleCache
    }

    @discardableResult
    public override func update(
        parameters: ModuleParameters,
        verify: VerifyUpdate,
        path: [String] = [],
        modulePath: [String] = []
    ) throws -> Self {
        invalidateCompiledTraces()
        return try super.update(parameters: parameters, verify: verify, path: path, modulePath: modulePath)
    }

    public override func updateModule(key: String, _ value: Any) throws {
        if key != "embed_tokens" || !ClusteredOutputHead.swapsOwnDraft(embedTokens, with: value) {
            invalidateCompiledTraces()
        }
        try super.updateModule(key: key, value)
    }

    package func newLayerCaches(parameters: GenerateParameters? = nil) -> [any KVCache] {
        let kvQuantMode = Qwen4Model.resolvedQSAKVQuantMode(for: parameters)
        if let loopBridge, loopBridge.config.numPasses > 1 {
            return Self.applyingKVQuantMode(kvQuantMode, to: loopedLayerCaches(bridge: loopBridge))
        }
        return layers.map { layer -> any KVCache in
            if layer.isLinear {
                return Qwen4GDNCache()
            }
            if layer.selfAttn?.indexer == nil { return KVCacheSimple() }
            return Qwen4QSACache(compressRatio: configuration.base.indexerCompressRatio, kvQuantMode: kvQuantMode)
        }
    }

    private static func applyingKVQuantMode(_ mode: Qwen4QSAKVQuantMode, to caches: [any KVCache]) -> [any KVCache] {
        guard mode != .fp16 else { return caches }
        var remapped: [ObjectIdentifier: Qwen4QSACache] = [:]
        return caches.map { cache in
            guard let qsa = cache as? Qwen4QSACache else { return cache }
            let id = ObjectIdentifier(qsa)
            if let existing = remapped[id] { return existing }
            let replacement = Qwen4QSACache(compressRatio: qsa.compressRatio, kvQuantMode: mode)
            remapped[id] = replacement
            return replacement
        }
    }
}

public final class Qwen4ExpModel: Module, LLMModel, KVCacheDimensionProvider, LoRAModel, BasaltProbableModel, Qwen4PLEHost {
    public static let modelType = "qwen4_exp"
    public static let latentModelType = "qwen4_exp_latent"
    public static let edgeModelType = "qwen4_edge"
    public static let moeModelType = "qwen4_moe"
    public static let moeTextModelType = "qwen4_moe_text"
    public static let supportedModelTypes = [modelType, latentModelType, edgeModelType, moeModelType, moeTextModelType]

    public let vocabularySize: Int
    public let kvHeads: [Int]
    public let configuration: Qwen4ExpConfiguration
    package var dflashTargetLayerIds: [Int]? = nil
    package var dflashTapStyle: DFlashTapStyle = .output
    package var kvaConfig = KVAPrefillConfig()
    let lmHeadAliasSlot = LMHeadAliasSlot()
    var activeMicroJev: MicroJevCartridge?

    @ModuleInfo(key: "model") public var model: Qwen4ExpTextModel
    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    public init(_ config: Qwen4ExpConfiguration) {
        self.configuration = config
        self.vocabularySize = config.base.vocabSize
        self.kvHeads = (0 ..< config.base.numHiddenLayers).map { index in
            config.base.isLinearLayer(index) ? config.base.linearNumValueHeads : config.base.numKeyValueHeads
        }
        self._model.wrappedValue = Qwen4ExpTextModel(config)
        if !config.base.tieWordEmbeddings {
            self._lmHead.wrappedValue = Linear(config.base.hiddenSize, config.base.vocabSize, bias: false)
        }
        super.init()
    }

    public convenience init(configurationData data: Data) throws {
        let config = try JSONDecoder.json5().decode(Qwen4ExpConfiguration.self, from: data).validated()
        self.init(config)
    }

    public var loraLayers: [Module] { model.layers }
    package var pleConfiguration: Qwen4ExpConfiguration { configuration }

    @discardableResult
    public override func update(
        parameters: ModuleParameters,
        verify: VerifyUpdate,
        path: [String] = [],
        modulePath: [String] = []
    ) throws -> Self {
        activeMicroJev = nil
        invalidateCompiledTraces()
        return try super.update(parameters: parameters, verify: verify, path: path, modulePath: modulePath)
    }

    public override func updateModule(key: String, _ value: Any) throws {
        if key != "lm_head" || !ClusteredOutputHead.swapsOwnDraft(lmHead, with: value) {
            activeMicroJev = nil
            invalidateCompiledTraces()
        }
        try super.updateModule(key: key, value)
    }

    package func attachNGramRowStore(_ store: NGramRowStore?) {
        model.attachNGramRowStore(store, layerIdx: nil)
    }

    package func attachNGramRowStore(_ store: NGramRowStore?, layerIdx: Int?) {
        model.attachNGramRowStore(store, layerIdx: layerIdx)
    }

    package func prefetchPLE(tokenIds: MLXArray, previousToken: Int32 = 0, cache: [KVCache]? = nil) {
        let layerIdx = configuration.pleLayerIdx
        guard layerIdx >= 0, layerIdx < model.layers.count,
              let legacy = model.layers[layerIdx].ple as? Qwen4ExpPLEBlock else { return }
        let prev = (cache.flatMap { layerIdx < $0.count ? $0[layerIdx] : nil } as? any Qwen4PLEHistoryCache)?.pleHistory.rows ?? []
        legacy.beginStepPrefetch(tokenIds: tokenIds, previousToken: previousToken, previousTokens: prev)
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        forwardWithProbe(inputs, cache: cache, probe: currentBasaltForwardProbe)
    }

    public func callAsFunction(_ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?) -> LMOutput {
        let ids = input.tokens.ndim == 1 ? input.tokens[.newAxis] : input.tokens
        let emitMTP = state?[mtpEmitFlagKey] ?? false
        let targetIds = emitMTP ? (dflashTargetLayerIds ?? []) : []
        let tapStyle = dflashTapStyle
        let modelLayers = model.layers
        let needsTailTransform = tapStyle == .blockInput && targetIds.contains { $0 + 1 >= modelLayers.count }
        let auxProbe = targetIds.isEmpty ? nil : DFlash2AuxHiddenProbe(
            targetLayerIds: targetIds,
            targetHiddenSize: configuration.base.hiddenSize,
            tapStyle: tapStyle,
            blockInputTransform: needsTailTransform ? { nextLayer, hyper in
                guard nextLayer >= 0, nextLayer < modelLayers.count else { return hyper }
                return modelLayers[nextLayer].attnHyperConnection.mixRawInjection(hyper).mixed
            } : nil
        )
        let activeProbe: (any ForwardProbe)? = auxProbe ?? currentBasaltForwardProbe
        let reqConfig = state?[loopedRequestConfigStateKey] ?? Qwen4LoopRequestContext.current
        let hidden = Qwen4LoopRequestContext.withRequest(reqConfig) {
            model(ids, cache: cache, probe: activeProbe)
        }
        let logits = projectLogits(hidden)
        guard emitMTP else { return LMOutput(logits: logits, state: state) }
        var outState = state ?? LMOutput.State()
        outState[mtpLastHiddenStatesKey] = auxProbe?.fusedAuxHidden(
            fallbackHiddenSize: configuration.base.hiddenSize, batch: ids.dim(0), seqLen: ids.dim(-1)
        ) ?? hidden
        outState[mtpSharedKVStatesKey] = [:]
        outState[mtpSharedKVOffsetsKey] = [:]
        outState[mtpSharedKVSourceIndicesKey] = [:]
        return LMOutput(logits: logits, state: outState)
    }

    package func projectLogits(_ hidden: MLXArray) -> MLXArray {
        if let lmHead {
            return lmHead(hidden)
        }
        return model.embedTokens.asLinear(hidden)
    }

    package func forwardWithProbe(_ inputs: MLXArray, cache: [KVCache]?, probe: (any ForwardProbe)?) -> MLXArray {
        projectLogits(model(inputs, cache: cache, probe: probe ?? currentBasaltForwardProbe))
    }

    public func newCache(parameters: GenerateParameters?) throws -> [any KVCache] {
        model.newLayerCaches(parameters: parameters)
    }

    public func prepare(
        _ input: LMInput,
        cache: [any KVCache],
        state: LMOutput.State?,
        prefill: PrefillParameters
    ) throws -> PrepareResult {
        if state?[mtpEmitFlagKey] == true {
            return try Qwen4Model.prepareTextInput(model: self, input: input, cache: cache, state: state, prefill: prefill)
        }
        return try Qwen4Model.withPrefillGDNMode(cache) {
            if let kvaResult = try runKVAPrefillIfEligible(input: input, cache: cache, state: state, prefill: prefill) {
                return kvaResult
            }
            return try runPrefillPrepare(input: input, cache: cache, state: state, prefill: prefill)
        }
    }

    func runPrefillPrepare(
        input: LMInput, cache: [any KVCache], state: LMOutput.State?, prefill: PrefillParameters,
        preserveTrailingSplit: Bool = false, didChunk: (Int) -> Void = { _ in }
    ) throws -> PrepareResult {
        let y = input.text
        let singleRow = y.tokens.ndim <= 1 || (y.tokens.ndim == 2 && y.tokens.dim(0) == 1)
        let flatTokens = y.tokens.ndim == 2 && singleRow ? y.tokens[0] : y.tokens
        let flatMask = y.mask.map { $0.ndim >= 2 && singleRow ? $0[0] : $0 }
        let total = flatTokens.ndim == 0 ? 0 : flatTokens.dim(-1)
        let activeCache = cache.isEmpty ? nil : cache
        let processed = try withPreparedCache(cache, lengths: y.sequenceLengths) {
            try runChunkedPrefillWave8(text: y, cache: cache, prefill: prefill, preserveTrailingSplit: preserveTrailingSplit, didChunk: didChunk)
        }
        if processed > 0 { eval(cache) }
        let tail = processed > 0
            ? Qwen4Model.slicedTextSuffix(tokens: flatTokens, mask: flatMask, singleRow: singleRow, from: processed)
            : LMInput.Text(tokens: flatTokens, mask: flatMask)
        let tailLength = tail.tokens.ndim > 0 ? tail.tokens.dim(-1) : 0
        guard prefill.lastRowLogitsOnly, tailLength > 1 else {
            return .tokens(tail)
        }
        let logits = withPreparedCache(cache, lengths: tail.sequenceLengths) {
            let hidden = model(tail.batchedForForward.tokens, cache: activeCache, probe: currentBasaltForwardProbe)
            return projectLogits(hidden[.ellipsis, (-1)..., 0...])
        }
        prefill.progress?(total, total)
        return .logits(LMOutput(logits: logits, state: state))
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var mapped = Qwen4Checkpoint.sanitizeText(
            weights,
            config: configuration.base,
            pleConvKernelSize: configuration.pleConvKernelSize
        )
        Qwen4Checkpoint.dequantizeBlockFP8(&mapped, configuredBlockSize: configuration.fp8BlockSize)
        Qwen4Checkpoint.sanitizeMoEAndPLE(&mapped, config: configuration, textPrefix: "model")
        FlintModel.quantizeModulesMatchingPackedWeights(in: self, weights: mapped)
        return mapped
    }
}

extension Qwen4ExpModel: Qwen4LoopedBridgeHost {
    package var loopBaseConfiguration: Qwen4ExpConfiguration { configuration }

    package func setLoopBridge(_ bridge: Qwen4LoopBridge?) throws(BasaltError) {
        if let bridge {
            try bridge.config.validated(
                numLayers: configuration.base.numHiddenLayers,
                modelHCCount: configuration.base.hcCount,
                modelHiddenSize: configuration.base.hiddenSize,
                pleLayerIndices: configuration.pleMode == .engramMultiHead
                    ? configuration.engramPLELayerIndices
                    : (configuration.pleMode == .legacySharded ? [configuration.pleLayerIdx] : [])
            )
        }
        model.loopBridge = bridge
    }
}
