import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

public struct LLaDA2MoEConfiguration: Codable, Sendable, Equatable {
    public var hiddenSize: Int = 2048
    public var numHiddenLayers: Int = 20
    public var numAttentionHeads: Int = 16
    public var numKeyValueHeads: Int = 4
    public var headDim: Int = 128
    public var intermediateSize: Int = 5120
    public var moeIntermediateSize: Int = 512
    public var numExperts: Int = 64
    public var numExpertsPerTok: Int = 8
    public var numSharedExperts: Int = 1
    public var firstKDenseReplace: Int = 1
    public var vocabSize: Int = 157184
    public var rmsNormEps: Float = 1e-6
    public var ropeTheta: Float = 600_000
    public var maskTokenId: Int = 156895
    public var blockLength: Int = 32
    public var tieWordEmbeddings: Bool = false
    public var normTopkProb: Bool = true
    public var routedScalingFactor: Float = 1.0
    public var useQKNorm: Bool = false
    public var useBias: Bool = false
    public var scoreFunction: String = "softmax"
    public var partialRotaryFactor: Float = 1.0
    public var rotaryDim: Int?
    public var nGroup: Int = 1
    public var topkGroup: Int = 1
    public var moeRouterEnableExpertBias: Bool?

    public init(_ configure: (inout Self) -> Void = { _ in }) { configure(&self) }

    enum CodingKeys: String, CodingKey {
        case hiddenSize = "hidden_size", numHiddenLayers = "num_hidden_layers"
        case numAttentionHeads = "num_attention_heads", numKeyValueHeads = "num_key_value_heads"
        case headDim = "head_dim", intermediateSize = "intermediate_size"
        case moeIntermediateSize = "moe_intermediate_size", numExperts = "num_experts"
        case numExpertsPerTok = "num_experts_per_tok", numSharedExperts = "num_shared_experts"
        case firstKDenseReplace = "first_k_dense_replace", vocabSize = "vocab_size"
        case rmsNormEps = "rms_norm_eps", ropeTheta = "rope_theta"
        case maskTokenId = "mask_token_id", blockLength = "block_length"
        case tieWordEmbeddings = "tie_word_embeddings", normTopkProb = "norm_topk_prob"
        case routedScalingFactor = "routed_scaling_factor", useQKNorm = "use_qk_norm"
        case useBias = "use_bias", scoreFunction = "score_function"
        case partialRotaryFactor = "partial_rotary_factor", rotaryDim = "rotary_dim"
        case nGroup = "n_group", topkGroup = "topk_group"
        case moeRouterEnableExpertBias = "moe_router_enable_expert_bias"
    }

    private enum AliasKeys: String, CodingKey {
        case nRoutedExperts = "n_routed_experts", nSharedExperts = "n_shared_experts"
        case attentionBias = "attention_bias", useQKVBias = "use_qkv_bias"
        case scoringFunc = "scoring_func"
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let a = try decoder.container(keyedBy: AliasKeys.self)
        hiddenSize = try c.decode(Int.self, forKey: .hiddenSize)
        numHiddenLayers = try c.decode(Int.self, forKey: .numHiddenLayers)
        numAttentionHeads = try c.decode(Int.self, forKey: .numAttentionHeads)
        numKeyValueHeads = try c.decodeIfPresent(Int.self, forKey: .numKeyValueHeads) ?? numAttentionHeads
        headDim = try c.decodeIfPresent(Int.self, forKey: .headDim) ?? (numAttentionHeads > 0 ? hiddenSize / numAttentionHeads : 0)
        intermediateSize = try c.decode(Int.self, forKey: .intermediateSize)
        moeIntermediateSize = try c.decodeIfPresent(Int.self, forKey: .moeIntermediateSize) ?? intermediateSize
        numExperts = try c.decodeIfPresent(Int.self, forKey: .numExperts) ?? a.decodeIfPresent(Int.self, forKey: .nRoutedExperts) ?? 0
        numExpertsPerTok = try c.decodeIfPresent(Int.self, forKey: .numExpertsPerTok) ?? max(1, min(2, numExperts))
        numSharedExperts = try c.decodeIfPresent(Int.self, forKey: .numSharedExperts) ?? a.decodeIfPresent(Int.self, forKey: .nSharedExperts) ?? 0
        firstKDenseReplace = try c.decodeIfPresent(Int.self, forKey: .firstKDenseReplace) ?? 0
        vocabSize = try c.decode(Int.self, forKey: .vocabSize)
        rmsNormEps = try c.decodeIfPresent(Float.self, forKey: .rmsNormEps) ?? 1e-6
        ropeTheta = try c.decodeIfPresent(Float.self, forKey: .ropeTheta) ?? 600_000
        let defaultMask = vocabSize > 156_895 ? 156_895 : max(0, vocabSize - 1)
        maskTokenId = try c.decodeIfPresent(Int.self, forKey: .maskTokenId) ?? defaultMask
        blockLength = try c.decodeIfPresent(Int.self, forKey: .blockLength) ?? 32
        tieWordEmbeddings = try c.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) ?? false
        normTopkProb = try c.decodeIfPresent(Bool.self, forKey: .normTopkProb) ?? true
        routedScalingFactor = try c.decodeIfPresent(Float.self, forKey: .routedScalingFactor) ?? 1.0
        useQKNorm = try c.decodeIfPresent(Bool.self, forKey: .useQKNorm) ?? false
        useBias = try c.decodeIfPresent(Bool.self, forKey: .useBias)
            ?? a.decodeIfPresent(Bool.self, forKey: .attentionBias)
            ?? a.decodeIfPresent(Bool.self, forKey: .useQKVBias) ?? false
        scoreFunction = try c.decodeIfPresent(String.self, forKey: .scoreFunction)
            ?? a.decodeIfPresent(String.self, forKey: .scoringFunc) ?? "softmax"
        partialRotaryFactor = try c.decodeIfPresent(Float.self, forKey: .partialRotaryFactor) ?? 1.0
        rotaryDim = try c.decodeIfPresent(Int.self, forKey: .rotaryDim)
        nGroup = try c.decodeIfPresent(Int.self, forKey: .nGroup) ?? 1
        topkGroup = try c.decodeIfPresent(Int.self, forKey: .topkGroup) ?? 1
        moeRouterEnableExpertBias = try c.decodeIfPresent(Bool.self, forKey: .moeRouterEnableExpertBias)
        try validate(in: c)
    }

    public var usesExpertBias: Bool {
        moeRouterEnableExpertBias ?? (scoreFunction.lowercased() == "sigmoid")
    }

    public var rotaryDims: Int {
        if let rotaryDim, rotaryDim > 0 {
            return max(2, min(headDim, rotaryDim & ~1))
        }
        return max(2, min(headDim, Int((Float(headDim) * partialRotaryFactor).rounded()) & ~1))
    }

    public func isMoELayer(_ layerIndex: Int) -> Bool {
        numExperts > 0 && layerIndex >= firstKDenseReplace
    }

    private func validate(in c: KeyedDecodingContainer<CodingKeys>) throws {
        guard hiddenSize > 0, numHiddenLayers > 0, vocabSize > 0, intermediateSize > 0, moeIntermediateSize > 0 else {
            throw DecodingError.dataCorruptedError(forKey: .hiddenSize, in: c, debugDescription: "llada2_moe requires positive model dimensions")
        }
        guard numAttentionHeads > 0, numKeyValueHeads > 0,
              numAttentionHeads.isMultiple(of: numKeyValueHeads), headDim > 0, headDim.isMultiple(of: 2)
        else {
            throw DecodingError.dataCorruptedError(forKey: .numAttentionHeads, in: c, debugDescription: "llada2_moe requires valid GQA heads and even head_dim")
        }
        guard numExperts >= 0, numSharedExperts >= 0, firstKDenseReplace >= 0,
              numExperts == 0 || (1 ... numExperts).contains(numExpertsPerTok),
              (0 ..< vocabSize).contains(maskTokenId), blockLength >= 1, rmsNormEps > 0, ropeTheta > 0
        else {
            throw DecodingError.dataCorruptedError(forKey: .maskTokenId, in: c, debugDescription: "llada2_moe requires valid MoE, mask_token_id, and block_length parameters")
        }
        guard nGroup >= 1, topkGroup >= 1, topkGroup <= nGroup,
              nGroup == 1 || numExperts == 0 || numExperts.isMultiple(of: nGroup)
        else {
            throw DecodingError.dataCorruptedError(forKey: .nGroup, in: c, debugDescription: "llada2_moe requires valid n_group and topk_group")
        }
    }
}

final class LLaDA2MoEAttention: Module {
    let config: LLaDA2MoEConfiguration
    let rope: RoPE
    let scale: Float
    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear
    @ModuleInfo(key: "q_norm") var qNorm: RMSNorm?
    @ModuleInfo(key: "k_norm") var kNorm: RMSNorm?

    init(_ config: LLaDA2MoEConfiguration) {
        self.config = config
        self.scale = 1.0 / Float(config.headDim).squareRoot()
        self.rope = RoPE(dimensions: config.rotaryDims, traditional: false, base: config.ropeTheta)
        _qProj.wrappedValue = Linear(config.hiddenSize, config.numAttentionHeads * config.headDim, bias: config.useBias)
        _kProj.wrappedValue = Linear(config.hiddenSize, config.numKeyValueHeads * config.headDim, bias: config.useBias)
        _vProj.wrappedValue = Linear(config.hiddenSize, config.numKeyValueHeads * config.headDim, bias: config.useBias)
        _oProj.wrappedValue = Linear(config.numAttentionHeads * config.headDim, config.hiddenSize, bias: config.useBias)
        if config.useQKNorm {
            _qNorm.wrappedValue = RMSNorm(dimensions: config.headDim, eps: config.rmsNormEps)
            _kNorm.wrappedValue = RMSNorm(dimensions: config.headDim, eps: config.rmsNormEps)
        }
    }

    func installQKNorms(installQ: Bool, installK: Bool) {
        var pairs: [(String, Module)] = []
        if installQ, qNorm == nil {
            pairs.append(("q_norm", RMSNorm(dimensions: config.headDim, eps: config.rmsNormEps)))
        }
        if installK, kNorm == nil {
            pairs.append(("k_norm", RMSNorm(dimensions: config.headDim, eps: config.rmsNormEps)))
        }
        guard !pairs.isEmpty else { return }
        update(modules: ModuleChildren.unflattened(pairs))
        invalidateCompiledTraces()
    }

    func callAsFunction(_ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?) -> MLXArray {
        let (b, l) = (x.dim(0), x.dim(1))
        var q = qProj(x).reshaped(b, l, config.numAttentionHeads, config.headDim)
        var k = kProj(x).reshaped(b, l, config.numKeyValueHeads, config.headDim)
        if let qNorm { q = qNorm(q) }
        if let kNorm { k = kNorm(k) }
        let queries = applyRotaryPosition(rope, to: q.transposed(0, 2, 1, 3), offset: cache?.ropeOffset)
        let keys = applyRotaryPosition(rope, to: k.transposed(0, 2, 1, 3), offset: cache?.ropeOffset)
        let values = vProj(x).reshaped(b, l, config.numKeyValueHeads, config.headDim).transposed(0, 2, 1, 3)
        let attended = attentionWithCacheUpdate(queries: queries, keys: keys, values: values, cache: cache, scale: scale, mask: mask)
        return oProj(attended.transposed(0, 2, 1, 3).reshaped(b, l, -1))
    }
}

final class LLaDA2SparseMoE: Module, UnaryLayer {
    let layerIdx: Int
    let numExperts: Int
    let topK: Int
    let nGroup: Int
    let topkGroup: Int
    let normTopkProb: Bool
    let routedScalingFactor: Float
    let scoreFunction: String

    @ModuleInfo(key: "gate") var gate: Linear
    @ParameterInfo(key: "expert_bias") var expertBias: MLXArray?
    @ModuleInfo(key: "switch_mlp") var switchMLP: SwitchGLU
    @ModuleInfo(key: "shared_experts") var sharedExperts: DeepseekV4MLP?

    init(_ config: LLaDA2MoEConfiguration, layerIdx: Int) {
        self.layerIdx = layerIdx
        self.numExperts = config.numExperts
        self.topK = min(config.numExpertsPerTok, config.numExperts)
        self.nGroup = config.nGroup
        self.topkGroup = config.topkGroup
        self.normTopkProb = config.normTopkProb
        self.routedScalingFactor = config.routedScalingFactor
        self.scoreFunction = config.scoreFunction.lowercased()
        _gate.wrappedValue = Linear(config.hiddenSize, config.numExperts, bias: false)
        if config.usesExpertBias {
            _expertBias.wrappedValue = MLXArray.zeros([config.numExperts], dtype: .float32)
        }
        _switchMLP.wrappedValue = SwitchGLU(
            inputDims: config.hiddenSize,
            hiddenDims: config.moeIntermediateSize,
            numExperts: config.numExperts
        )
        if config.numSharedExperts > 0 {
            _sharedExperts.wrappedValue = DeepseekV4MLP(
                hiddenSize: config.hiddenSize,
                intermediateSize: config.moeIntermediateSize * config.numSharedExperts
            )
        }
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray { callAsFunction(x, probe: nil) }

    func callAsFunction(_ x: MLXArray, probe: (any ForwardProbe)?) -> MLXArray {
        var logits = gate(x).asType(.float32)
        let expertMask = probe?.expertMask(layer: layerIdx)
        probe?.routerLogits(layer: layerIdx, logits)
        if scoreFunction != "sigmoid", let expertMask {
            logits = MLX.where(expertMask .> 0, logits, MLXArray(-Float.infinity, dtype: .float32))
        }
        var scores = scoreFunction == "sigmoid" ? sigmoid(logits) : softmax(logits, axis: -1)
        var choice = expertBias.map { scores + $0.asType(.float32) } ?? scores
        if let expertMask {
            let keep = expertMask .> 0
            scores = MLX.where(keep, scores, MLXArray(Float(0), dtype: .float32))
            choice = MLX.where(keep, choice, MLXArray(-Float.infinity, dtype: .float32))
        }
        choice = maskInactiveGroups(choice)
        let indices = stopGradient(argSort(-choice, axis: -1)[.ellipsis, ..<topK]).asType(.int32)
        var weights = takeAlong(scores, indices, axis: -1)
        if normTopkProb && topK > 1 {
            weights = weights / (weights.sum(axis: -1, keepDims: true) + Float(1e-20))
        }
        if routedScalingFactor != 1.0 {
            weights = weights * routedScalingFactor
        }
        probe?.routerTopK(layer: layerIdx, indices: indices, gates: weights)
        let expertOut = switchMLP(x, indices)
        let combined = (expertOut.asType(.float32) * weights.expandedDimensions(axis: -1)).sum(axis: -2).asType(x.dtype)
        return sharedExperts.map { combined + $0(x) } ?? combined
    }

    private func maskInactiveGroups(_ choice: MLXArray) -> MLXArray {
        let dropGroups = nGroup - topkGroup
        guard dropGroups > 0, nGroup > 1, numExperts.isMultiple(of: nGroup) else { return choice }
        let perGroup = numExperts / nGroup
        let prefix = Array(choice.shape.dropLast())
        let grouped = choice.reshaped(prefix + [nGroup, perGroup])
        let groupScores = MLX.top(grouped, k: min(2, perGroup), axis: -1).sum(axis: -1, keepDims: true)
        let dropIdx = stopGradient(
            argPartition(groupScores, kth: dropGroups - 1, axis: -2)[.ellipsis, ..<dropGroups, 0...]
        )
        let expanded = broadcast(dropIdx, to: prefix + [dropGroups, perGroup])
        return putAlong(grouped, expanded, values: MLXArray(-Float.infinity, dtype: grouped.dtype), axis: -2)
            .reshaped(choice.shape)
    }
}

final class LLaDA2MoEDecoderLayer: Module {
    let layerIdx: Int
    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: RMSNorm
    @ModuleInfo(key: "self_attn") var selfAttn: LLaDA2MoEAttention
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: RMSNorm
    @ModuleInfo(key: "mlp") var mlp: Module

    init(_ config: LLaDA2MoEConfiguration, layerIdx: Int) {
        self.layerIdx = layerIdx
        _inputLayerNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        _selfAttn.wrappedValue = LLaDA2MoEAttention(config)
        _postAttentionLayerNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        if config.isMoELayer(layerIdx) {
            _mlp.wrappedValue = LLaDA2SparseMoE(config, layerIdx: layerIdx)
        } else {
            _mlp.wrappedValue = DeepseekV4MLP(hiddenSize: config.hiddenSize, intermediateSize: config.intermediateSize)
        }
    }

    func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: KVCache?,
        probe: (any ForwardProbe)? = nil
    ) -> MLXArray {
        let h = x + selfAttn(inputLayerNorm(x), mask: mask, cache: cache)
        let f = postAttentionLayerNorm(h)
        if let moe = mlp as? LLaDA2SparseMoE { return h + moe(f, probe: probe) }
        if let dense = mlp as? DeepseekV4MLP { return h + dense(f) }
        preconditionFailure("Unexpected MLP module in LLaDA2MoEDecoderLayer")
    }
}

public final class LLaDA2MoEModelInner: Module {
    @ModuleInfo(key: "embed_tokens") public var embedTokens: Embedding
    @ModuleInfo(key: "layers") var layers: [LLaDA2MoEDecoderLayer]
    @ModuleInfo(key: "norm") var norm: RMSNorm

    init(_ config: LLaDA2MoEConfiguration) {
        _embedTokens.wrappedValue = Embedding(embeddingCount: config.vocabSize, dimensions: config.hiddenSize)
        _layers.wrappedValue = (0 ..< config.numHiddenLayers).map { LLaDA2MoEDecoderLayer(config, layerIdx: $0) }
        _norm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
    }

    func callAsFunction(
        _ inputs: MLXArray,
        cache: [KVCache]?,
        attentionMask: MLXFast.ScaledDotProductAttentionMaskMode? = nil,
        probe: (any ForwardProbe)? = nil
    ) -> MLXArray {
        var h = embedTokens(inputs)
        let mask = attentionMask ?? createAttentionMask(h: h, cache: cache?.first)
        for (index, layer) in layers.enumerated() {
            let layerCache = cache.flatMap { index < $0.count ? $0[index] : nil }
            h = layer(h, mask: mask, cache: layerCache, probe: probe)
            if let probe { h = probe.residual(layer: index, h) }
        }
        return norm(h)
    }
}

public final class LLaDA2MoEModel: Module, LLMModel, KVCacheDimensionProvider, DiffusionLanguageModel, BasaltProbableModel {
    public static let modelType = "llada2_moe"
    public static let modelTypes = ["llada2_moe", "llada2"]
    public static let supportedModelTypes = modelTypes

    public let configuration: LLaDA2MoEConfiguration
    public let vocabularySize: Int
    public let kvHeads: [Int]
    public let maskTokenId: Int
    public var bidirectionalPrompt: Bool { true }
    public var additionalStopTokens: [String] { ["<|endoftext|>", "<|eot_id|>", "<|im_end|>"] }

    @ModuleInfo(key: "model") public var model: LLaDA2MoEModelInner
    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    public init(_ config: LLaDA2MoEConfiguration) {
        self.configuration = config
        self.vocabularySize = config.vocabSize
        self.kvHeads = Array(repeating: config.numKeyValueHeads, count: config.numHiddenLayers)
        self.maskTokenId = config.maskTokenId
        _model.wrappedValue = LLaDA2MoEModelInner(config)
        if !config.tieWordEmbeddings {
            _lmHead.wrappedValue = Linear(config.hiddenSize, config.vocabSize, bias: false)
        }
    }

    public convenience init(configurationData data: Data) throws {
        self.init(try JSONDecoder.json5().decode(LLaDA2MoEConfiguration.self, from: data))
    }

    public var loraLayers: [Module] { model.layers }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        forwardWithProbe(inputs, cache: cache, probe: currentBasaltForwardProbe)
    }

    package func forwardWithProbe(_ inputs: MLXArray, cache: [KVCache]?, probe: (any ForwardProbe)?) -> MLXArray {
        let ids = inputs.ndim == 1 ? inputs[.newAxis] : inputs
        return projectLogits(model(ids, cache: cache, probe: probe ?? currentBasaltForwardProbe))
    }

    public func hiddenStates(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        let ids = inputs.ndim == 1 ? inputs[.newAxis] : inputs
        return model(ids, cache: cache, probe: currentBasaltForwardProbe)
    }

    public func projectLogits(_ hidden: MLXArray) -> MLXArray {
        lmHead.map { $0(hidden) } ?? model.embedTokens.asLinear(hidden)
    }

    public func forward(
        _ inputs: MLXArray,
        cache: [KVCache]? = nil,
        attentionMask: MLXFast.ScaledDotProductAttentionMaskMode? = nil
    ) -> MLXArray {
        let ids = inputs.ndim == 1 ? inputs[.newAxis] : inputs
        return projectLogits(model(ids, cache: cache, attentionMask: attentionMask, probe: currentBasaltForwardProbe))
    }

    public func newCache(parameters: GenerateParameters?) throws -> [any KVCache] {
        try (0 ..< configuration.numHiddenLayers).map { _ in try makeAttentionKVCache(parameters: parameters) }
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        let mapped = LLaDA2MoECheckpoint.sanitize(weights, config: configuration)
        installQKNormsIfPresent(in: mapped)
        FlintModel.quantizeModulesMatchingPackedWeights(in: self, weights: mapped)
        invalidateCompiledTraces()
        return mapped
    }

    private func installQKNormsIfPresent(in mapped: [String: MLXArray]) {
        for (idx, layer) in model.layers.enumerated() {
            let prefix = "model.layers.\(idx).self_attn"
            let hasQ = mapped["\(prefix).q_norm.weight"] != nil
            let hasK = mapped["\(prefix).k_norm.weight"] != nil
            if hasQ || hasK {
                layer.selfAttn.installQKNorms(installQ: hasQ, installK: hasK)
            }
        }
    }
}

extension LLaDA2MoEModel {
    public static func makeBlockDiffusionMask(seqLen: Int, blockSize: Int, dtype: DType = .float32) -> MLXArray {
        let step = max(1, blockSize)
        let blocks = MLXArray((0 ..< seqLen).map { Int32($0 / step) })
        let allowed = blocks[0..., .newAxis] .>= blocks[.newAxis, 0...]
        return MLX.where(allowed, MLXArray(Float(0), dtype: dtype), MLXArray(-Float.infinity, dtype: dtype))
    }

    public func blockDiffusionStep(
        tokens: MLXArray,
        maskTokenId: Int? = nil,
        blockSize: Int? = nil,
        temperature: Float = 0.0,
        confidenceThreshold: Float = 0.9
    ) -> MLXArray {
        let squeezeBatch = tokens.ndim == 1
        let ids = squeezeBatch ? tokens[.newAxis] : tokens
        let (batch, seqLen) = (ids.dim(0), ids.dim(1))
        guard seqLen > 0 else { return tokens }
        let maskId = Int32(maskTokenId ?? self.maskTokenId)
        let resolvedBlock = max(1, blockSize ?? configuration.blockLength)
        let attnMask: MLXFast.ScaledDotProductAttentionMaskMode = seqLen <= resolvedBlock
            ? .none : .array(Self.makeBlockDiffusionMask(seqLen: seqLen, blockSize: resolvedBlock, dtype: .float32))
        let logits = suppressMaskLogit(forward(ids, cache: nil, attentionMask: attnMask).asType(.float32), maskId: Int(maskId))
        let candidates = sampleCandidates(logits, temperature: temperature)
        let probs = softmax(logits, axis: -1)
        let confidences = takeAlong(probs, candidates.expandedDimensions(axis: -1), axis: -1).squeezed(axis: -1)
        eval(ids, candidates, confidences)
        let updated = unmaskActiveBlocks(
            ids: ids.asType(.int32).asArray(Int32.self),
            candidates: candidates.asArray(Int32.self),
            confidences: confidences.asArray(Float.self),
            spec: UnmaskSpec(batch: batch, seqLen: seqLen, maskId: maskId, blockSize: resolvedBlock, threshold: confidenceThreshold)
        )
        let result = MLXArray(updated, [batch, seqLen]).asType(tokens.dtype)
        return squeezeBatch ? result.squeezed(axis: 0) : result
    }

    private struct UnmaskSpec {
        let batch: Int
        let seqLen: Int
        let maskId: Int32
        let blockSize: Int
        let threshold: Float
    }

    private func suppressMaskLogit(_ logits: MLXArray, maskId: Int) -> MLXArray {
        guard vocabularySize > 1, (0 ..< vocabularySize).contains(maskId) else { return logits }
        let indices = MLXArray(0 ..< vocabularySize).asType(.int32)
        return MLX.where(indices .== Int32(maskId), MLXArray(-Float.infinity, dtype: .float32), logits)
    }

    private func sampleCandidates(_ logits: MLXArray, temperature: Float) -> MLXArray {
        guard temperature > 0 else { return argMax(logits, axis: -1).asType(.int32) }
        let uniform = MLXRandom.uniform(low: Float(1e-6), high: Float(1.0 - 1e-6), logits.shape)
        return argMax(logits / temperature - MLX.log(-MLX.log(uniform)), axis: -1).asType(.int32)
    }

    private func unmaskActiveBlocks(
        ids: [Int32],
        candidates: [Int32],
        confidences: [Float],
        spec: UnmaskSpec
    ) -> [Int32] {
        var out = ids
        for b in 0 ..< spec.batch {
            let base = b * spec.seqLen
            guard let firstMask = (0 ..< spec.seqLen).first(where: { out[base + $0] == spec.maskId }) else { continue }
            let blockStart = (firstMask / spec.blockSize) * spec.blockSize
            let blockEnd = min(spec.seqLen, blockStart + spec.blockSize)
            var (bestPos, bestConf, unmaskedAny) = (firstMask, -Float.infinity, false)
            for pos in blockStart ..< blockEnd where out[base + pos] == spec.maskId {
                let conf = confidences[base + pos]
                if conf > bestConf { (bestConf, bestPos) = (conf, pos) }
                if conf >= spec.threshold {
                    out[base + pos] = candidates[base + pos]
                    unmaskedAny = true
                }
            }
            if !unmaskedAny { out[base + bestPos] = candidates[base + bestPos] }
        }
        return out
    }
}

enum LLaDA2MoECheckpoint {
    private static let quantParts = ["weight", "scales", "biases", "bias", "global_scale"]
    private static let keyAliases: [(String, String)] = [
        ("model.word_embeddings.", "model.embed_tokens."),
        (".attention.", ".self_attn."),
        (".self_attn.dense.", ".self_attn.o_proj."),
        (".self_attn.query_layernorm.", ".self_attn.q_norm."),
        (".self_attn.key_layernorm.", ".self_attn.k_norm."),
        (".post_layernorm.", ".post_attention_layernorm."),
        (".mlp.shared_expert.", ".mlp.shared_experts."),
        (".mlp.gate.expert_bias", ".mlp.expert_bias"),
        (".mlp.gate.e_score_correction_bias", ".mlp.expert_bias"),
    ]

    static func sanitize(_ weights: [String: MLXArray], config: LLaDA2MoEConfiguration) -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        out.reserveCapacity(weights.count)
        for (rawKey, value) in weights {
            guard !shouldDrop(rawKey, config: config) else { continue }
            var key = rawKey
            for (from, to) in keyAliases where key.contains(from) {
                key = key.replacingOccurrences(of: from, with: to)
            }
            out[key] = value
        }
        for idx in 0 ..< config.numHiddenLayers {
            splitFusedQKV(&out, layerPrefix: "model.layers.\(idx).self_attn", config: config)
            if config.isMoELayer(idx) {
                stackLayerExperts(&out, mlpPrefix: "model.layers.\(idx).mlp", numExperts: config.numExperts)
            }
        }
        return out
    }

    private static func shouldDrop(_ key: String, config: LLaDA2MoEConfiguration) -> Bool {
        if config.tieWordEmbeddings && key.hasPrefix("lm_head.") { return true }
        if key.contains("rotary_emb.inv_freq") { return true }
        let parts = key.split(separator: ".", maxSplits: 3)
        return parts.count >= 3 && parts[0] == "model" && parts[1] == "layers"
            && (Int(parts[2]).map { $0 >= config.numHiddenLayers } ?? false)
    }

    private static func splitFusedQKV(_ out: inout [String: MLXArray], layerPrefix: String, config: LLaDA2MoEConfiguration) {
        let qDim = config.numAttentionHeads * config.headDim
        let kvDim = config.numKeyValueHeads * config.headDim
        for part in quantParts {
            guard let fused = out.removeValue(forKey: "\(layerPrefix).query_key_value.\(part)") else { continue }
            if part == "global_scale" && fused.size == 1 {
                out["\(layerPrefix).q_proj.\(part)"] = stopGradient(fused)
                out["\(layerPrefix).k_proj.\(part)"] = stopGradient(fused)
                out["\(layerPrefix).v_proj.\(part)"] = stopGradient(fused)
                continue
            }
            guard fused.ndim >= 1, fused.dim(0) == qDim + 2 * kvDim else {
                out["\(layerPrefix).query_key_value.\(part)"] = fused
                continue
            }
            out["\(layerPrefix).q_proj.\(part)"] = fused[0 ..< qDim]
            out["\(layerPrefix).k_proj.\(part)"] = fused[qDim ..< (qDim + kvDim)]
            out["\(layerPrefix).v_proj.\(part)"] = fused[(qDim + kvDim)...]
        }
    }

    private static func stackLayerExperts(_ out: inout [String: MLXArray], mlpPrefix: String, numExperts: Int) {
        let (experts, sw) = ("\(mlpPrefix).experts", "\(mlpPrefix).switch_mlp")
        for part in quantParts {
            if let gateUp = out.removeValue(forKey: "\(experts).gate_up_proj.\(part)") {
                let (g, u) = DeepseekV4Checkpoint.splitGateUp(gateUp, part: part)
                out["\(sw).gate_proj.\(part)"] = g
                out["\(sw).up_proj.\(part)"] = u
            }
            if let down = out.removeValue(forKey: "\(experts).down_proj.\(part)") {
                out["\(sw).down_proj.\(part)"] = down
            }
        }
        for proj in ["gate_proj", "up_proj", "down_proj"] {
            for part in quantParts {
                if let alreadyStacked = out.removeValue(forKey: "\(experts).\(proj).\(part)") {
                    out["\(sw).\(proj).\(part)"] = alreadyStacked
                    continue
                }
                guard numExperts > 0, out["\(experts).0.\(proj).\(part)"] != nil else { continue }
                let keys = (0 ..< numExperts).map { "\(experts).\($0).\(proj).\(part)" }
                if keys.allSatisfy({ out[$0] != nil }) {
                    out["\(sw).\(proj).\(part)"] = MLX.stacked(keys.compactMap { out.removeValue(forKey: $0) })
                }
            }
        }
    }
}
