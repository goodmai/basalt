import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

final class FrontierSparseMoEMLPBlock: Module {
    let layerIdx: Int
    @ModuleInfo(key: "gate") var gate: DeepseekV4MoEGate
    @ModuleInfo(key: "switch_mlp") var switchMLP: DeepseekV4SwitchGLU
    @ModuleInfo(key: "shared_experts") var sharedExperts: DeepseekV4MLP?

    init(_ config: FrontierSparseMoEConfiguration, layerIdx: Int) {
        self.layerIdx = layerIdx
        let dsv4 = Self.moeRouteConfig(config)
        self._gate.wrappedValue = DeepseekV4MoEGate(dsv4)
        self._switchMLP.wrappedValue = DeepseekV4SwitchGLU(
            inputDims: config.hiddenSize, hiddenDims: config.moeIntermediateSize, numExperts: config.nRoutedExperts
        )
        let sharedInter = config.sharedExpertIntermediateSize ?? (config.moeIntermediateSize * max(0, config.nSharedExperts))
        if sharedInter > 0 {
            self._sharedExperts.wrappedValue = DeepseekV4MLP(hiddenSize: config.hiddenSize, intermediateSize: sharedInter)
        }
    }

    func callAsFunction(_ x: MLXArray, probe: (any ForwardProbe)? = nil) -> MLXArray {
        let routed = gate(x, layerIdx: layerIdx, probe: probe)
        let expertOut = switchMLP(x, routed.indices)
        let combined = (expertOut.asType(.float32) * routed.weights.expandedDimensions(axis: -1)).sum(axis: -2).asType(x.dtype)
        return sharedExperts.map { combined + $0(x) } ?? combined
    }

    private static func moeRouteConfig(_ cfg: FrontierSparseMoEConfiguration) -> DeepseekV4Configuration {
        DeepseekV4Configuration { c in
            c.hiddenSize = cfg.hiddenSize
            c.nRoutedExperts = cfg.nRoutedExperts
            c.numExpertsPerTok = cfg.numExpertsPerTok
            c.nSharedExperts = cfg.nSharedExperts
            c.moeIntermediateSize = cfg.moeIntermediateSize
            c.scoringFunc = cfg.scoringFunc
            c.normTopkProb = cfg.normTopkProb
            c.routedScalingFactor = cfg.routedScalingFactor
            c.nGroup = cfg.nGroup
            c.topkGroup = cfg.topkGroup
            c.routerExpertBias = cfg.routerExpertBias
        }
    }
}

final class FrontierSparseMoEDecoderLayer: Module {
    let layerIdx: Int
    @ModuleInfo(key: "self_attn") var selfAttn: GatedMLAAttention
    @ModuleInfo(key: "mlp") var mlp: Module
    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: RMSNorm
    @ModuleInfo(key: "hc_attn") var hcAttn: HyperConnectionSublayer?
    @ModuleInfo(key: "hc_mlp") var hcMlp: HyperConnectionSublayer?

    init(_ config: FrontierSparseMoEConfiguration, layerIdx: Int) {
        self.layerIdx = layerIdx
        self._selfAttn.wrappedValue = GatedMLAAttention(Self.makeGatedMLAConfig(config, layerIdx: layerIdx))
        if config.isMoELayer(layerIdx) {
            self._mlp.wrappedValue = FrontierSparseMoEMLPBlock(config, layerIdx: layerIdx)
        } else {
            self._mlp.wrappedValue = DeepseekV4MLP(hiddenSize: config.hiddenSize, intermediateSize: config.intermediateSize)
        }
        self._inputLayerNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self._postAttentionLayerNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        if let hc = config.hyperConnectionSpec {
            self._hcAttn.wrappedValue = HyperConnectionSublayer(hiddenSize: config.hiddenSize, spec: hc, rmsNormEps: config.rmsNormEps)
            self._hcMlp.wrappedValue = HyperConnectionSublayer(hiddenSize: config.hiddenSize, spec: hc, rmsNormEps: config.rmsNormEps)
        }
    }

    func callAsFunction(
        _ state: MLXArray, computeDType: DType, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: DSALatentKVCache?, probe: (any ForwardProbe)?
    ) -> MLXArray {
        let afterAttn: MLXArray = if let hcAttn {
            hcAttn(state, computeDType: computeDType) { selfAttn(inputLayerNorm($0), mask: mask, cache: cache) }
        } else {
            state + selfAttn(inputLayerNorm(state), mask: mask, cache: cache)
        }
        let runMLP: (MLXArray) -> MLXArray = { [mlp] hIn in
            let normed = self.postAttentionLayerNorm(hIn)
            if let moe = mlp as? FrontierSparseMoEMLPBlock { return moe(normed, probe: probe) }
            if let dense = mlp as? DeepseekV4MLP { return dense(normed) }
            preconditionFailure("FrontierSparseMoEDecoderLayer missing MLP")
        }
        return if let hcMlp {
            hcMlp(afterAttn, computeDType: computeDType, body: runMLP)
        } else {
            afterAttn + runMLP(afterAttn)
        }
    }

    private static func makeGatedMLAConfig(_ cfg: FrontierSparseMoEConfiguration, layerIdx: Int) -> GatedMLAConfiguration {
        var mla = GatedMLAConfiguration(
            hiddenSize: cfg.hiddenSize,
            numHeads: cfg.numAttentionHeads,
            kvLoraRank: cfg.kvLoraRank,
            qkNopeHeadDim: cfg.qkNopeHeadDim,
            qkRopeHeadDim: cfg.isNoPELayer(layerIdx) ? 0 : cfg.qkRopeHeadDim,
            vHeadDim: cfg.vHeadDim
        )
        mla.qLoraRank = cfg.qLoraRank
        mla.rmsNormEps = cfg.rmsNormEps
        mla.ropeTheta = cfg.ropeTheta
        mla.ropeInterleave = cfg.ropeInterleave
        mla.maxPositionEmbeddings = cfg.maxPositionEmbeddings
        mla.useBias = cfg.attentionBias
        mla.outputGate = GatedMLAOutputGate(rawValue: cfg.outputGate) ?? .none
        mla.valueGate = GatedMLAValueGate(rawValue: cfg.valueGate) ?? .none
        mla.useOutputNorm = cfg.useOutputNorm
        if let topK = cfg.indexTopK {
            var idxConfig = DSALightningIndexer.Config(indexHeads: cfg.indexNHeads, indexHeadDim: cfg.indexHeadDim, topK: topK)
            idxConfig.rmsNormEps = cfg.rmsNormEps
            mla.indexer = idxConfig
        }
        return mla
    }
}

public final class FrontierSparseMoEModelInner: Module {
    let configuration: FrontierSparseMoEConfiguration
    @ModuleInfo(key: "embed_tokens") public var embedTokens: Embedding
    @ModuleInfo(key: "layers") var layers: [FrontierSparseMoEDecoderLayer]
    @ModuleInfo(key: "norm") var norm: RMSNorm

    init(_ config: FrontierSparseMoEConfiguration) {
        self.configuration = config
        self._embedTokens.wrappedValue = Embedding(embeddingCount: config.vocabSize, dimensions: config.hiddenSize)
        self._layers.wrappedValue = (0 ..< config.numHiddenLayers).map { FrontierSparseMoEDecoderLayer(config, layerIdx: $0) }
        self._norm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
    }

    func callAsFunction(
        _ inputs: MLXArray,
        cache: [KVCache]? = nil,
        inputEmbeddings: MLXArray? = nil,
        probe: (any ForwardProbe)? = nil
    ) -> MLXArray {
        let embedded = inputEmbeddings ?? embedTokens(inputs)
        let computeDType = embedded.dtype
        let mask = createAttentionMask(h: embedded, cache: cache?.first)
        let hcSpec = configuration.hyperConnectionSpec
        var state = hcSpec.map { HyperConnectionSublayer.expandStreams(embedded, rate: $0.expansionRate) } ?? embedded
        for (idx, layer) in layers.enumerated() {
            let layerCache = cache.flatMap { idx < $0.count ? $0[idx] as? DSALatentKVCache : nil }
            state = layer(state, computeDType: computeDType, mask: mask, cache: layerCache, probe: probe)
            if let probe {
                state = applyProbe(probe, layer: idx, state: state, hcSpec: hcSpec, dtype: computeDType)
            }
        }
        let collapsed = hcSpec.map { HyperConnectionSublayer.collapseStreams(state, mode: $0.collapseMode).asType(computeDType) } ?? state
        return norm(collapsed)
    }

    private func applyProbe(
        _ probe: any ForwardProbe, layer: Int, state: MLXArray, hcSpec: HyperConnectionSpec?, dtype: DType
    ) -> MLXArray {
        guard let hcSpec else { return probe.residual(layer: layer, state) }
        let collapsed = HyperConnectionSublayer.collapseStreams(state, mode: hcSpec.collapseMode).asType(dtype)
        return HyperConnectionSublayer.distributeProbeDelta(
            streams: state, collapsed: collapsed, edited: probe.residual(layer: layer, collapsed), mode: hcSpec.collapseMode
        )
    }
}

public final class FrontierSparseMoEModel: Module, LLMModel, KVCacheDimensionProvider, LoRAModel, BasaltProbableModel {
    public static let modelType = FrontierSparseMoEConfiguration.modelType
    public static let supportedModelTypes = FrontierSparseMoEConfiguration.supportedModelTypes

    public let vocabularySize: Int
    public let kvHeads: [Int]
    public let configuration: FrontierSparseMoEConfiguration

    @ModuleInfo(key: "model") public var model: FrontierSparseMoEModelInner
    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    public init(_ config: FrontierSparseMoEConfiguration) {
        self.configuration = config
        self.vocabularySize = config.vocabSize
        self.kvHeads = Array(repeating: 1, count: config.numHiddenLayers)
        self._model.wrappedValue = FrontierSparseMoEModelInner(config)
        if !config.tieWordEmbeddings {
            self._lmHead.wrappedValue = Linear(config.hiddenSize, config.vocabSize, bias: false)
        }
    }

    public var loraLayers: [Module] { model.layers }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        forwardWithProbe(inputs, cache: cache, probe: currentBasaltForwardProbe)
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?, inputEmbeddings: MLXArray?) -> MLXArray {
        let ids = inputs.ndim == 1 ? inputs[.newAxis] : inputs
        let embeds = inputEmbeddings.map { $0.ndim == 2 ? $0.expandedDimensions(axis: 0) : $0 }
        let hidden = model(ids, cache: cache, inputEmbeddings: embeds, probe: currentBasaltForwardProbe)
        return lmHead?(hidden) ?? model.embedTokens.asLinear(hidden)
    }

    package func forwardWithProbe(_ inputs: MLXArray, cache: [KVCache]?, probe: (any ForwardProbe)?) -> MLXArray {
        let ids = inputs.ndim == 1 ? inputs[.newAxis] : inputs
        let hidden = model(ids, cache: cache, probe: probe ?? currentBasaltForwardProbe)
        return lmHead?(hidden) ?? model.embedTokens.asLinear(hidden)
    }

    public func setForcePureMLX(_ force: Bool) {
        for layer in model.layers {
            layer.hcAttn?.forcePureMLX = force
            layer.hcMlp?.forcePureMLX = force
        }
    }

    public static func isProtectedFromQuantization(_ path: String) -> Bool {
        if path == "lm_head" || path.hasPrefix("lm_head.")
            || path.contains(".hc_attn") || path.contains(".hc_mlp")
            || path.contains(".indexer.k_norm") {
            return true
        }
        return !WeightConverter.isLinearPath(path + ".weight")
    }

    public func newCache(parameters: GenerateParameters?) throws -> [any KVCache] {
        (0 ..< configuration.numHiddenLayers).map { _ in DSALatentKVCache() }
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        let mapped = FrontierSparseMoECheckpoint.sanitize(weights, config: configuration)
        FlintModel.quantizeModulesMatchingPackedWeights(in: self, weights: mapped)
        return mapped
    }
}

extension FrontierSparseMoEModel {
    public convenience init(configurationData data: Data) throws {
        self.init(try JSONDecoder.json5().decode(FrontierSparseMoEConfiguration.self, from: data).validated())
    }

    public static func registerAliases() async {
        for type in supportedModelTypes {
            await LLMTypeRegistry.shared.registerModelType(type) { data in try FrontierSparseMoEModel(configurationData: data) }
        }
    }

    public static let tinyConfigJSON = """
        {"model_type": "hy4", "vocab_size": 256, "hidden_size": 64, "intermediate_size": 128,
         "moe_intermediate_size": 32, "num_hidden_layers": 3, "num_attention_heads": 4,
         "q_lora_rank": 24, "kv_lora_rank": 32, "qk_nope_head_dim": 16, "qk_rope_head_dim": 8, "v_head_dim": 16,
         "output_gate": "head_wise", "value_gate": "latent_gate", "use_output_norm": true,
         "index_topk": 4, "index_n_heads": 2, "index_head_dim": 16, "no_rope_layer_indices": [2],
         "hc_variant": "ihc", "hc_expansion_rate": 4, "hc_sinkhorn_iterations": 12, "hc_sinkhorn_eps": 1e-6,
         "n_routed_experts": 8, "num_experts_per_tok": 2, "n_shared_experts": 1,
         "first_k_dense_replace": 1, "moe_layer_freq": 1, "n_group": 2, "topk_group": 1,
         "scoring_func": "sigmoid", "norm_topk_prob": true, "routed_scaling_factor": 2.5,
         "rms_norm_eps": 1e-6, "rope_theta": 1000000.0, "max_position_embeddings": 1024, "tie_word_embeddings": false}
        """
}
