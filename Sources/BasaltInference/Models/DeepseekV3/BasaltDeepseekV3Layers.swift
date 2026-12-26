import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

public struct BasaltDeepseekV3Configuration: Codable, Sendable, ModelConfigurationValidating {
    public var vocabSize: Int
    public var hiddenSize: Int
    public var intermediateSize: Int
    public var moeIntermediateSize: Int
    public var numHiddenLayers: Int
    public var numAttentionHeads: Int
    public var numKeyValueHeads: Int
    public var nSharedExperts: Int?
    public var nRoutedExperts: Int?
    public var routedScalingFactor: Float
    public var kvLoraRank: Int
    public var qLoraRank: Int?
    public var qkRopeHeadDim: Int
    public var vHeadDim: Int
    public var qkNopeHeadDim: Int
    public var normTopkProb: Bool
    public var nGroup: Int?
    public var topkGroup: Int?
    public var numExpertsPerTok: Int?
    public var moeLayerFreq: Int
    public var firstKDenseReplace: Int
    public var maxPositionEmbeddings: Int
    public var rmsNormEps: Float
    public var ropeTheta: Float
    public var ropeScaling: [String: StringOrNumber]?
    public var attentionBias: Bool

    enum CodingKeys: String, CodingKey {
        case vocabSize = "vocab_size"
        case hiddenSize = "hidden_size"
        case intermediateSize = "intermediate_size"
        case moeIntermediateSize = "moe_intermediate_size"
        case numHiddenLayers = "num_hidden_layers"
        case numAttentionHeads = "num_attention_heads"
        case numKeyValueHeads = "num_key_value_heads"
        case nSharedExperts = "n_shared_experts"
        case nRoutedExperts = "n_routed_experts"
        case routedScalingFactor = "routed_scaling_factor"
        case kvLoraRank = "kv_lora_rank"
        case qLoraRank = "q_lora_rank"
        case qkRopeHeadDim = "qk_rope_head_dim"
        case vHeadDim = "v_head_dim"
        case qkNopeHeadDim = "qk_nope_head_dim"
        case normTopkProb = "norm_topk_prob"
        case nGroup = "n_group"
        case topkGroup = "topk_group"
        case numExpertsPerTok = "num_experts_per_tok"
        case moeLayerFreq = "moe_layer_freq"
        case firstKDenseReplace = "first_k_dense_replace"
        case maxPositionEmbeddings = "max_position_embeddings"
        case rmsNormEps = "rms_norm_eps"
        case ropeTheta = "rope_theta"
        case ropeScaling = "rope_scaling"
        case attentionBias = "attention_bias"
    }

    public var mla: BasaltMLAConfig {
        BasaltMLAConfig(
            heads: numAttentionHeads,
            kvLoraRank: kvLoraRank,
            qkNopeHeadDim: qkNopeHeadDim,
            qkRopeHeadDim: qkRopeHeadDim,
            vHeadDim: vHeadDim,
            ropeScaling: ropeScaling
        )
    }

    public func validateModelConfiguration() throws {
        try mla.validate(context: "deepseek_v3")
        if let qLoraRank, qLoraRank <= 0 {
            throw ModelFactoryError.invalidConfiguration(
                "deepseek_v3 needs a positive q_lora_rank or null, got \(qLoraRank)"
            )
        }
        if let nGroup, nGroup <= 0 {
            throw ModelFactoryError.invalidConfiguration(
                "deepseek_v3 needs a positive n_group or null, got \(nGroup)"
            )
        }
        if let topkGroup, topkGroup <= 0 {
            throw ModelFactoryError.invalidConfiguration(
                "deepseek_v3 needs a positive topk_group or null, got \(topkGroup)"
            )
        }
        if let nGroup, let topkGroup, topkGroup > nGroup {
            throw ModelFactoryError.invalidConfiguration(
                "deepseek_v3 needs topk_group (\(topkGroup)) <= n_group (\(nGroup))"
            )
        }
    }
}

private final class BasaltValidatedKvBProjection {
    let kvB: Linear

    init(_ kvB: Linear) {
        self.kvB = kvB
    }
}

final class BasaltDeepseekV3Attention: Module {
    let config: BasaltDeepseekV3Configuration
    let mla: BasaltMLAConfig
    let numHeads: Int
    let qLoraRank: Int?
    let qkRopeHeadDim: Int
    let kvLoraRank: Int
    let vHeadDim: Int
    let qkNopeHeadDim: Int
    let qHeadDim: Int
    var latentKVCache = true
    private var validatedKvBProj: BasaltValidatedKvBProjection?
    let fusedQKV = DeepseekFusedLinearPair()
    let combinedKvBCache = DeepseekCombinedKvBCache()

    let rope: RoPELayer
    @ModuleInfo(key: "q_proj") var qProj: Linear?
    @ModuleInfo(key: "q_a_proj") var qAProj: Linear?
    @ModuleInfo(key: "q_a_layernorm") var qALayerNorm: RMSNorm?
    @ModuleInfo(key: "q_b_proj") var qBProj: Linear?
    @ModuleInfo(key: "o_proj") var oProj: Linear
    @ModuleInfo(key: "kv_a_proj_with_mqa") var kvAProjWithMqa: Linear
    @ModuleInfo(key: "kv_a_layernorm") var kvALayerNorm: RMSNorm
    @ModuleInfo(key: "embed_q") var embedQ: BasaltMultiLinearProjection?
    @ModuleInfo(key: "unembed_out") var unembedOut: BasaltMultiLinearProjection?
    @ModuleInfo(key: "kv_b_proj") var kvBProj: Linear?

    init(config: BasaltDeepseekV3Configuration) {
        self.config = config
        self.mla = config.mla
        self.numHeads = config.numAttentionHeads
        self.qLoraRank = config.qLoraRank
        self.qkRopeHeadDim = config.qkRopeHeadDim
        self.kvLoraRank = config.kvLoraRank
        self.vHeadDim = config.vHeadDim
        self.qkNopeHeadDim = config.qkNopeHeadDim
        self.qHeadDim = config.qkNopeHeadDim + config.qkRopeHeadDim
        let hiddenSize = config.hiddenSize

        if let qLoraRank {
            self._qAProj.wrappedValue = Linear(hiddenSize, qLoraRank, bias: config.attentionBias)
            self._qALayerNorm.wrappedValue = RMSNorm(dimensions: qLoraRank, eps: 1e-6)
            self._qBProj.wrappedValue = Linear(qLoraRank, numHeads * qHeadDim, bias: false)
        } else {
            self._qProj.wrappedValue = Linear(hiddenSize, numHeads * qHeadDim, bias: false)
        }

        self._kvAProjWithMqa.wrappedValue = Linear(hiddenSize, kvLoraRank + qkRopeHeadDim, bias: config.attentionBias)
        self._kvALayerNorm.wrappedValue = RMSNorm(dimensions: kvLoraRank, eps: 1e-6)
        self._embedQ.wrappedValue = BasaltMultiLinear(inputDims: qkNopeHeadDim, outputDims: kvLoraRank, numHeads: numHeads)
        self._unembedOut.wrappedValue = BasaltMultiLinear(inputDims: kvLoraRank, outputDims: vHeadDim, numHeads: numHeads)
        self._oProj.wrappedValue = Linear(numHeads * vHeadDim, hiddenSize, bias: config.attentionBias)
        self.rope = initializeRope(
            dims: qkRopeHeadDim,
            base: config.ropeTheta,
            traditional: true,
            scalingConfig: config.ropeScaling,
            maxPositionEmbeddings: config.maxPositionEmbeddings
        )
    }

    var projections: BasaltMLAProjections {
        if let kvBProj { return .combined(kvBProj) }
        return .perHead(embedQ: embedQ!, unembedOut: unembedOut!)
    }

    func useCombinedProjection() {
        guard kvBProj == nil else { return }
        update(
            modules: ModuleChildren(values: [
                "embed_q": .none,
                "unembed_out": .none,
                "kv_b_proj": .value(Linear(kvLoraRank, numHeads * (qkNopeHeadDim + vHeadDim), bias: false)),
            ])
        )
    }

    func checkedProjections() -> BasaltMLAProjections {
        let proj = projections
        guard let kvBProj else { return proj }
        if validatedKvBProj?.kvB === kvBProj { return proj }
        do {
            try proj.validate(mla, context: "deepseek_v3")
        } catch {
            preconditionFailure("\(error)")
        }
        validatedKvBProj = BasaltValidatedKvBProjection(kvBProj)
        return proj
    }

    static func holdsLatent(_ cache: KVCache) -> Bool {
        !(cache is QuantizedKVCacheProtocol) && !(cache is TurboQuantKVCache) && !(cache is KVCacheAttentionProtocol)
    }

    @discardableResult
    override func update(
        parameters: ModuleParameters,
        verify: VerifyUpdate,
        path: [String] = [],
        modulePath: [String] = []
    ) throws -> Self {
        validatedKvBProj = nil
        invalidateCompiledTraces()
        return try super.update(parameters: parameters, verify: verify, path: path, modulePath: modulePath)
    }

    override func updateModule(key: String, _ value: Any) throws {
        validatedKvBProj = nil
        invalidateCompiledTraces()
        try super.updateModule(key: key, value)
    }

    func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: KVCache?
    ) -> MLXArray {
        let (b, l) = (x.dim(0), x.dim(1))
        let (qRaw, compressedKV) = projectQAndCompressedKV(x)
        let q = qRaw.reshaped(b, l, numHeads, qHeadDim).transposed(0, 2, 1, 3)
        let splitQ = split(q, indices: [qkNopeHeadDim], axis: -1)
        let splitKV = split(compressedKV, indices: [kvLoraRank], axis: -1)
        let kvLatent = expandedDimensions(kvALayerNorm(splitKV[0]), axis: 1)
        let offset = cache?.ropeOffset
        let qNope = splitQ[0]
        let qPe = applyRotaryPosition(rope, to: splitQ[1], offset: offset)
        let kPe = applyRotaryPosition(
            rope,
            to: splitKV[1].reshaped(b, l, 1, qkRopeHeadDim).transposed(0, 2, 1, 3),
            offset: offset
        )
        let proj = checkedProjections()
        let output: MLXArray
        if latentKVCache {
            precondition(
                cache.map(Self.holdsLatent) ?? true,
                "deepseek_v3 caches the MLA latent; \(cache.map { "\(type(of: $0))" } ?? "") attends over per-head keys and is refused rather than caching 21 times more"
            )
            let (latent, pe) = cache?.update(keys: kvLatent, values: kPe) ?? (kvLatent, kPe)
            output = mla.attention(
                qNope: qNope, qPe: qPe, latent: latent, pe: pe, mask: mask, projections: proj
            )
        } else {
            output = attentionWithCacheUpdate(
                queries: concatenated([qNope, qPe], axis: -1),
                keys: mla.expandedKeys(latent: kvLatent, pe: kPe, projections: proj),
                values: proj.unembed(kvLatent, mla),
                cache: cache,
                scale: mla.scale,
                mask: mask
            )
        }
        return oProj(output.transposed(0, 2, 1, 3).reshaped(b, l, -1))
    }
}

extension BasaltDeepseekV3Attention {
    var fusedTraceState: [Module] {
        fusedQKV.traceState + combinedKvBCache.traceState
    }

    func prepareFusedPacks() {
        if qLoraRank == nil, let qProj {
            fusedQKV.prepare(first: qProj, second: kvAProjWithMqa, training: training)
        }
        combinedKvBCache.prepare(kvBProj: kvBProj, mla: mla, training: training)
    }

    func projectQAndCompressedKV(_ x: MLXArray) -> (MLXArray, MLXArray) {
        if qLoraRank == nil, let qProj {
            if let pair = fusedQKV.project(x, first: qProj, second: kvAProjWithMqa, training: training) {
                return pair
            }
            return (qProj(x), kvAProjWithMqa(x))
        }
        return (qBProj!(qALayerNorm!(qAProj!(x))), kvAProjWithMqa(x))
    }

    func prepareDecodeState(_ x: MLXArray, ropeOffset: MLXArray) -> [MLXArray] {
        let (b, l) = (x.dim(0), x.dim(1))
        let (qRaw, compressedKV) = projectQAndCompressedKV(x)
        let q = qRaw.reshaped(b, l, numHeads, qHeadDim).transposed(0, 2, 1, 3)
        let splitQ = split(q, indices: [qkNopeHeadDim], axis: -1)
        let splitKV = split(compressedKV, indices: [kvLoraRank], axis: -1)
        let kvLatent = expandedDimensions(kvALayerNorm(splitKV[0]), axis: 1)
        let offset = RoPEOffset.batch(ropeOffset)
        let qPe = applyRotaryPosition(rope, to: splitQ[1], offset: offset)
        let kPe = applyRotaryPosition(
            rope,
            to: splitKV[1].reshaped(b, l, 1, qkRopeHeadDim).transposed(0, 2, 1, 3),
            offset: offset
        )
        let qAbs = combinedKvBCache.absorbQuery(splitQ[0]) ?? projections.absorbQuery(splitQ[0], mla)
        return [qAbs, qPe, kvLatent, kPe]
    }

    func finishDecodeOutput(_ latentOut: MLXArray) -> MLXArray {
        let (b, l) = (latentOut.dim(0), latentOut.dim(2))
        let output = combinedKvBCache.unembed(latentOut) ?? projections.unembed(latentOut, mla)
        return oProj(output.transposed(0, 2, 1, 3).reshaped(b, l, -1))
    }
}

final class BasaltDeepseekV3MLP: Module, UnaryLayer {
    let hiddenSize: Int
    let intermediateSize: Int
    private let fusedGateUp = DeepseekFusedLinearPair()
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear

    init(config: BasaltDeepseekV3Configuration, hiddenSize: Int? = nil, intermediateSize: Int? = nil) {
        self.hiddenSize = hiddenSize ?? config.hiddenSize
        self.intermediateSize = intermediateSize ?? config.intermediateSize
        self._gateProj.wrappedValue = Linear(self.hiddenSize, self.intermediateSize, bias: false)
        self._upProj.wrappedValue = Linear(self.hiddenSize, self.intermediateSize, bias: false)
        self._downProj.wrappedValue = Linear(self.intermediateSize, self.hiddenSize, bias: false)
    }

    var fusedTraceState: [Module] {
        fusedGateUp.traceState
    }

    @discardableResult
    override func update(
        parameters: ModuleParameters,
        verify: VerifyUpdate,
        path: [String] = [],
        modulePath: [String] = []
    ) throws -> Self {
        invalidateCompiledTraces()
        return try super.update(parameters: parameters, verify: verify, path: path, modulePath: modulePath)
    }

    override func updateModule(key: String, _ value: Any) throws {
        invalidateCompiledTraces()
        try super.updateModule(key: key, value)
    }

    func prepareFusedPacks() {
        fusedGateUp.prepare(first: gateProj, second: upProj, training: training)
    }

    func inlineForward(_ x: MLXArray) -> MLXArray {
        if let (gate, up) = fusedGateUp.project(x, first: gateProj, second: upProj, training: training) {
            return downProj(silu(gate) * up)
        }
        return downProj(silu(gateProj(x)) * upProj(x))
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        if let (gate, up) = fusedGateUp.project(x, first: gateProj, second: upProj, training: training) {
            return downProj(compiledSiluProduct(gate, up))
        }
        return downProj(compiledSiluProduct(gateProj(x), upProj(x)))
    }
}

private final class BasaltDeepseekGateParams {
    let array: MLXArray

    init(routedScalingFactor: Float, normTopkProb: Bool) {
        self.array = DeepseekV3MoEGateKernel.makeParams(
            routedScalingFactor: routedScalingFactor,
            normTopkProb: normTopkProb
        )
    }
}

final class BasaltDeepseekV3MoEGate: Module {
    let topK: Int
    let normTopkProb: Bool
    let nRoutedExperts: Int
    let routedScalingFactor: Float
    let nGroup: Int
    let topkGroup: Int?
    private let gateParams: BasaltDeepseekGateParams
    var weight: MLXArray
    var e_score_correction_bias: MLXArray

    init(config: BasaltDeepseekV3Configuration) {
        self.topK = config.numExpertsPerTok ?? 1
        self.normTopkProb = config.normTopkProb
        self.nRoutedExperts = config.nRoutedExperts ?? 1
        self.routedScalingFactor = config.routedScalingFactor
        self.nGroup = config.nGroup ?? 1
        self.topkGroup = config.topkGroup
        self.gateParams = BasaltDeepseekGateParams(
            routedScalingFactor: config.routedScalingFactor,
            normTopkProb: config.normTopkProb
        )
        self.weight = zeros([self.nRoutedExperts, config.hiddenSize])
        self.e_score_correction_bias = zeros([self.nRoutedExperts])
    }

    func callAsFunction(_ x: MLXArray) -> (MLXArray, MLXArray) {
        let logits = x.matmul(weight.T)
        if !training, DeepseekV3MoEGateKernel.canUse(
            logits: logits, bias: e_score_correction_bias, nGroup: nGroup, topK: topK
        ) {
            return DeepseekV3MoEGateKernel.run(
                logits: logits,
                bias: e_score_correction_bias,
                topK: topK,
                normTopkProb: normTopkProb,
                routedScalingFactor: routedScalingFactor,
                params: gateParams.array
            )
        }
        let originalScores = sigmoid(logits.asType(.float32))
        var scores = originalScores + e_score_correction_bias
        if nGroup > 1 {
            scores = unflatten(scores, axis: -1, shape: [nGroup, -1])
            let groupScores = top(scores, k: 2, axis: -1).sum(axis: -1, keepDims: true)
            let dropCount = nGroup - (topkGroup ?? 1)
            if dropCount > 0 {
                let groupIdx = argPartition(groupScores, kth: dropCount - 1, axis: -2)[.ellipsis, ..<dropCount, 0...]
                scores = putAlong(
                    scores,
                    stopGradient(groupIdx),
                    values: MLXArray(-Float.infinity, dtype: scores.dtype),
                    axis: -2
                )
            }
            scores = flattened(scores, start: -2, end: -1)
        }
        let inds = argPartition(-scores, kth: topK - 1, axis: -1)[.ellipsis, ..<topK]
        scores = takeAlong(originalScores, inds, axis: -1)
        if topK > 1, normTopkProb {
            scores = scores / scores.sum(axis: -1, keepDims: true)
        }
        return (inds, scores * routedScalingFactor)
    }
}

final class BasaltDeepseekV3MoE: Module, UnaryLayer {
    @ModuleInfo(key: "switch_mlp") var switchMLP: BasaltDeepseekV3SwitchGLU
    var gate: BasaltDeepseekV3MoEGate
    @ModuleInfo(key: "shared_experts") var sharedExperts: BasaltDeepseekV3MLP?

    init(config: BasaltDeepseekV3Configuration) {
        self._switchMLP.wrappedValue = BasaltDeepseekV3SwitchGLU(
            inputDims: config.hiddenSize,
            hiddenDims: config.moeIntermediateSize,
            numExperts: config.nRoutedExperts ?? 1
        )
        self.gate = BasaltDeepseekV3MoEGate(config: config)
        if let sharedExpertCount = config.nSharedExperts {
            self._sharedExperts.wrappedValue = BasaltDeepseekV3MLP(
                config: config,
                intermediateSize: config.moeIntermediateSize * sharedExpertCount
            )
        }
    }

    var fusedTraceState: [Module] {
        switchMLP.fusedTraceState + (sharedExperts?.fusedTraceState ?? [])
    }

    @discardableResult
    override func update(
        parameters: ModuleParameters,
        verify: VerifyUpdate,
        path: [String] = [],
        modulePath: [String] = []
    ) throws -> Self {
        invalidateCompiledTraces()
        return try super.update(parameters: parameters, verify: verify, path: path, modulePath: modulePath)
    }

    override func updateModule(key: String, _ value: Any) throws {
        invalidateCompiledTraces()
        try super.updateModule(key: key, value)
    }

    @discardableResult
    func prepareFusedPacks() -> Bool {
        let fusedSwitch = switchMLP.prepareFusedPacks()
        sharedExperts?.prepareFusedPacks()
        return fusedSwitch
    }

    func inlineForward(_ x: MLXArray) -> MLXArray {
        let (indices, scores) = gate(x)
        let y = switchMLP.inlineForward(x, indices)
        let combined = (y * MLX.expandedDimensions(scores, axis: -1)).sum(axis: -2).asType(y.dtype)
        if let shared = sharedExperts {
            return combined + shared.inlineForward(x)
        }
        return combined
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let (indices, scores) = gate(x)
        let y = switchMLP(x, indices)
        if let shared = sharedExperts {
            return deepseekCompiledWeightedSumWithShared(y, scores, shared(x))
        }
        return weightedExpertSum(y, scores).asType(y.dtype)
    }
}
