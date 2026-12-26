import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

public struct GatedDeltaNetStandaloneConfiguration: Codable, Sendable, Equatable {
    public var modelType: String = "gated_deltanet"
    public var vocabSize: Int = 32000
    public var hiddenSize: Int = 2048
    public var numHiddenLayers: Int = 24
    public var intermediateSize: Int = 5632
    public var numHeads: Int = 8
    public var numVHeads: Int = 8
    public var headDim: Int = 256
    public var headVDim: Int = 512
    public var allowNegEigval: Bool = false
    public var betaGuard: Bool = false
    public var useShortConv: Bool = true
    public var useGate: Bool = true
    public var convKernelSize: Int = 4
    public var chunkSize: Int = 64
    public var rmsNormEps: Float = 1e-6
    public var tieWordEmbeddings: Bool = false
    public var attentionLayerIndices: [Int] = []
    public var numAttentionHeads: Int = 16
    public var numKeyValueHeads: Int = 16
    public var attentionHeadDim: Int = 128
    public var slidingWindow: Int?
    public var ropeTheta: Float = 10_000.0

    public init(_ configure: (inout Self) -> Void = { _ in }) { configure(&self) }

    private struct NestedAttnConfig: Codable {
        let layers: [Int]?, numHeads: Int?, numKVHeads: Int?, headDim: Int?, windowSize: Int?, ropeTheta: Float?
        enum CodingKeys: String, CodingKey {
            case layers, numHeads = "num_heads", numKVHeads = "num_kv_heads"
            case headDim = "head_dim", windowSize = "window_size", ropeTheta = "rope_theta"
        }
    }

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type", vocabSize = "vocab_size", hiddenSize = "hidden_size"
        case numHiddenLayers = "num_hidden_layers", intermediateSize = "intermediate_size"
        case numHeads = "num_heads", numVHeads = "num_v_heads", headDim = "head_dim", headVDim = "head_v_dim"
        case allowNegEigval = "allow_neg_eigval", betaGuard = "beta_guard", useShortConv = "use_short_conv"
        case useGate = "use_gate", convKernelSize = "conv_kernel_size", chunkSize = "chunk_size"
        case rmsNormEps = "rms_norm_eps", tieWordEmbeddings = "tie_word_embeddings"
        case attentionLayerIndices = "attn_layers", numAttentionHeads = "num_attention_heads"
        case numKeyValueHeads = "num_key_value_heads", attentionHeadDim = "attention_head_dim"
        case slidingWindow = "sliding_window", ropeTheta = "rope_theta"
    }

    private enum AliasKeys: String, CodingKey {
        case hiddenRatio = "hidden_ratio", expandV = "expand_v", convSize = "conv_size", normEps = "norm_eps"
        case attn, attentionLayerIndices = "attention_layer_indices", layerTypes = "layer_types"
        case fullAttentionInterval = "full_attention_interval", slidingWindowSize = "sliding_window_size"
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let a = try decoder.container(keyedBy: AliasKeys.self)
        let nested = try a.decodeIfPresent(NestedAttnConfig.self, forKey: .attn)
        modelType = try c.decodeIfPresent(String.self, forKey: .modelType) ?? "gated_deltanet"
        vocabSize = try c.decode(Int.self, forKey: .vocabSize)
        hiddenSize = try c.decode(Int.self, forKey: .hiddenSize)
        numHiddenLayers = try c.decode(Int.self, forKey: .numHiddenLayers)
        let hiddenRatio = try a.decodeIfPresent(Float.self, forKey: .hiddenRatio) ?? 4.0
        intermediateSize = try c.decodeIfPresent(Int.self, forKey: .intermediateSize)
            ?? Self.resolveIntermediateSize(hiddenSize: hiddenSize, hiddenRatio: hiddenRatio)
        numHeads = try c.decodeIfPresent(Int.self, forKey: .numHeads) ?? 4
        numVHeads = try c.decodeIfPresent(Int.self, forKey: .numVHeads) ?? numHeads
        headDim = try c.decodeIfPresent(Int.self, forKey: .headDim) ?? (numHeads > 0 ? hiddenSize / numHeads : 0)
        let expandV = try a.decodeIfPresent(Float.self, forKey: .expandV) ?? 2.0
        headVDim = try c.decodeIfPresent(Int.self, forKey: .headVDim) ?? max(1, Int((Float(headDim) * expandV).rounded()))
        allowNegEigval = try c.decodeIfPresent(Bool.self, forKey: .allowNegEigval) ?? false
        betaGuard = try c.decodeIfPresent(Bool.self, forKey: .betaGuard) ?? false
        useShortConv = try c.decodeIfPresent(Bool.self, forKey: .useShortConv) ?? true
        useGate = try c.decodeIfPresent(Bool.self, forKey: .useGate) ?? true
        convKernelSize = try c.decodeIfPresent(Int.self, forKey: .convKernelSize) ?? a.decodeIfPresent(Int.self, forKey: .convSize) ?? 4
        chunkSize = try c.decodeIfPresent(Int.self, forKey: .chunkSize) ?? 64
        rmsNormEps = try c.decodeIfPresent(Float.self, forKey: .rmsNormEps) ?? a.decodeIfPresent(Float.self, forKey: .normEps) ?? 1e-6
        tieWordEmbeddings = try c.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) ?? false
        attentionLayerIndices = try Self.resolveAttentionLayers(c: c, a: a, nested: nested, layers: numHiddenLayers)
        numAttentionHeads = try nested?.numHeads ?? c.decodeIfPresent(Int.self, forKey: .numAttentionHeads) ?? numHeads
        numKeyValueHeads = try nested?.numKVHeads ?? c.decodeIfPresent(Int.self, forKey: .numKeyValueHeads) ?? numAttentionHeads
        attentionHeadDim = try nested?.headDim ?? c.decodeIfPresent(Int.self, forKey: .attentionHeadDim)
            ?? (numAttentionHeads > 0 ? hiddenSize / numAttentionHeads : headDim)
        slidingWindow = try nested?.windowSize ?? c.decodeIfPresent(Int.self, forKey: .slidingWindow)
            ?? a.decodeIfPresent(Int.self, forKey: .slidingWindowSize)
        ropeTheta = try nested?.ropeTheta ?? c.decodeIfPresent(Float.self, forKey: .ropeTheta) ?? 10_000.0
    }

    public func isAttentionLayer(_ index: Int) -> Bool { attentionLayerIndices.contains(index) }

    public func toGDN2Configuration() throws -> GatedDeltaNet2Configuration {
        let data = try JSONEncoder().encode(self)
        return try JSONDecoder().decode(GatedDeltaNet2Configuration.self, from: data).validated()
    }

    private static func resolveIntermediateSize(hiddenSize: Int, hiddenRatio: Float) -> Int {
        let raw = max(1, Int((Double(hiddenSize) * Double(hiddenRatio) * 2.0 / 3.0).rounded()))
        return hiddenSize >= 256 ? 256 * ((raw + 255) / 256) : raw
    }

    private static func resolveAttentionLayers(c: KeyedDecodingContainer<CodingKeys>, a: KeyedDecodingContainer<AliasKeys>, nested: NestedAttnConfig?, layers: Int) throws -> [Int] {
        if let nestedLayers = nested?.layers { return Array(Set(nestedLayers)).sorted() }
        if let explicit = try c.decodeIfPresent([Int].self, forKey: .attentionLayerIndices) ?? a.decodeIfPresent([Int].self, forKey: .attentionLayerIndices) {
            return Array(Set(explicit)).sorted()
        }
        if let types = try a.decodeIfPresent([String].self, forKey: .layerTypes), !types.isEmpty {
            return types.enumerated().compactMap { $0.element.contains("attention") && !$0.element.contains("linear") ? $0.offset : nil }
        }
        if let interval = try a.decodeIfPresent(Int.self, forKey: .fullAttentionInterval), interval > 0 {
            return (0 ..< layers).filter { ($0 + 1).isMultiple(of: interval) }
        }
        return []
    }
}

final class GatedDeltaNetStandaloneAttention: Module {
    let config: GatedDeltaNetStandaloneConfiguration
    let layerIdx: Int
    let scale: Float

    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "q_conv1d") var qConv1d: BailingHybridShortConv1d?
    @ModuleInfo(key: "k_conv1d") var kConv1d: BailingHybridShortConv1d?
    @ModuleInfo(key: "v_conv1d") var vConv1d: BailingHybridShortConv1d?
    @ModuleInfo(key: "b_proj") var bProj: Linear
    @ModuleInfo(key: "a_proj") var aProj: Linear
    @ParameterInfo(key: "A_log") var aLog: MLXArray
    @ParameterInfo(key: "dt_bias") var dtBias: MLXArray
    @ModuleInfo(key: "g_proj") var gProj: Linear?
    @ModuleInfo(key: "o_norm") var oNorm: RMSNorm
    @ModuleInfo(key: "o_proj") var oProj: Linear

    init(_ config: GatedDeltaNetStandaloneConfiguration, layerIdx: Int) {
        self.config = config
        self.layerIdx = layerIdx
        self.scale = 1.0 / Float(config.headDim).squareRoot()
        let (qkDim, vDim) = (config.numHeads * config.headDim, config.numVHeads * config.headVDim)
        _qProj.wrappedValue = Linear(config.hiddenSize, qkDim, bias: false)
        _kProj.wrappedValue = Linear(config.hiddenSize, qkDim, bias: false)
        _vProj.wrappedValue = Linear(config.hiddenSize, vDim, bias: false)
        if config.useShortConv {
            _qConv1d.wrappedValue = BailingHybridShortConv1d(channels: qkDim, kernelSize: config.convKernelSize)
            _kConv1d.wrappedValue = BailingHybridShortConv1d(channels: qkDim, kernelSize: config.convKernelSize)
            _vConv1d.wrappedValue = BailingHybridShortConv1d(channels: vDim, kernelSize: config.convKernelSize)
        }
        _bProj.wrappedValue = Linear(config.hiddenSize, config.numVHeads, bias: false)
        _aProj.wrappedValue = Linear(config.hiddenSize, config.numVHeads, bias: false)
        _aLog.wrappedValue = MLXArray.zeros([config.numVHeads], dtype: .float32)
        _dtBias.wrappedValue = MLXArray.zeros([config.numVHeads], dtype: .float32)
        if config.useGate { _gProj.wrappedValue = Linear(config.hiddenSize, vDim, bias: false) }
        _oNorm.wrappedValue = RMSNorm(dimensions: config.headVDim, eps: config.rmsNormEps)
        _oProj.wrappedValue = Linear(vDim, config.hiddenSize, bias: false)
    }

    func callAsFunction(_ x: MLXArray, cache: ArraysCache?, useChunked: Bool = true, useMetal: Bool = true, probe: (any ForwardProbe)? = nil) -> MLXArray {
        let (batch, steps, dtype) = (x.dim(0), x.dim(1), x.dtype)
        guard steps > 0 else { return MLXArray.zeros([batch, 0, x.dim(2)], dtype: dtype) }
        let ssmMask = cache?.makeMask(N: steps)
        let (qRaw, kRaw, vRaw) = projectQKV(x, cache: cache, mask: ssmMask)
        let q = BailingHybridKDAOps.l2Normalize(qRaw.reshaped(batch, steps, config.numHeads, config.headDim)) * scale
        let k = BailingHybridKDAOps.l2Normalize(kRaw.reshaped(batch, steps, config.numHeads, config.headDim))
        let v = vRaw.reshaped(batch, steps, config.numVHeads, config.headVDim).asType(.float32)
        let gLogScalar = -MLX.exp(aLog.asType(.float32)).reshaped(1, 1, config.numVHeads)
            * softplus(aProj(x).asType(.float32) + dtBias.asType(.float32))
        let gLog = broadcast(gLogScalar.expandedDimensions(axis: -1), to: [batch, steps, config.numVHeads, config.headDim])
        let beta = sigmoid(bProj(x).asType(.float32)) * (config.allowNegEigval ? Float(2.0) : Float(1.0))
        let erase = broadcast(beta.expandedDimensions(axis: -1), to: [batch, steps, config.numVHeads, config.headDim])
        let write = broadcast(beta.expandedDimensions(axis: -1), to: [batch, steps, config.numVHeads, config.headVDim])
        let inputs = GatedDeltaNet2Inputs(q: q, k: k, v: v, gLog: gLog, erase: erase, write: write).withBetaGuard(config.betaGuard)
        let (recurrenceOut, nextState) = GatedDeltaNet2Ops.forward(
            inputs, state: cache?[3], mask: ssmMask, chunkSize: useChunked ? config.chunkSize : 1, useMetal: useMetal && !training
        )
        if let cache {
            cache[3] = contiguous(nextState.asType(.float32))
            cache.offset += steps
            cache.advance(steps)
        }
        let normed = oNorm(recurrenceOut.asType(dtype))
        let rawOut = gProj.map { normed * silu($0(x).reshaped(batch, steps, config.numVHeads, config.headVDim).asType(.float32)).asType(dtype) } ?? normed
        let probed = probe.map { Qwen4ForwardProbe.applyHeadMask(rawOut.transposed(0, 2, 1, 3), layerIdx: layerIdx, probe: $0).transposed(0, 2, 1, 3) } ?? rawOut
        return oProj(probed.reshaped(batch, steps, -1))
    }

    private func projectQKV(_ x: MLXArray, cache: ArraysCache?, mask: MLXArray?) -> (MLXArray, MLXArray, MLXArray) {
        var (qIn, kIn, vIn) = (qProj(x), kProj(x), vProj(x))
        if let mask {
            let expanded = mask.expandedDimensions(axis: -1)
            qIn = MLX.where(expanded, qIn, MLXArray.zeros(like: qIn))
            kIn = MLX.where(expanded, kIn, MLXArray.zeros(like: kIn))
            vIn = MLX.where(expanded, vIn, MLXArray.zeros(like: vIn))
        }
        if config.useShortConv, let qConv1d, let kConv1d, let vConv1d {
            let (qOut, qState) = qConv1d(qIn, state: cache?[0])
            let (kOut, kState) = kConv1d(kIn, state: cache?[1])
            let (vOut, vState) = vConv1d(vIn, state: cache?[2])
            if let cache { (cache[0], cache[1], cache[2]) = (contiguous(qState), contiguous(kState), contiguous(vState)) }
            return (qOut, kOut, vOut)
        }
        if let cache {
            let b = x.dim(0)
            cache[0] = MLXArray.zeros([b, 0, config.numHeads * config.headDim], dtype: x.dtype)
            cache[1] = MLXArray.zeros([b, 0, config.numHeads * config.headDim], dtype: x.dtype)
            cache[2] = MLXArray.zeros([b, 0, config.numVHeads * config.headVDim], dtype: x.dtype)
        }
        return (silu(qIn), silu(kIn), silu(vIn))
    }
}

final class GatedDeltaNetStandaloneLayer: Module {
    let layerIdx: Int
    let isAttention: Bool
    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: RMSNorm
    @ModuleInfo(key: "attn") var attn: Module
    @ModuleInfo(key: "mlp") var mlp: GDN2MLP

    init(_ config: GatedDeltaNetStandaloneConfiguration, gdn2Config: GatedDeltaNet2Configuration, layerIdx: Int) {
        self.layerIdx = layerIdx
        self.isAttention = config.isAttentionLayer(layerIdx)
        _inputLayerNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        _postAttentionLayerNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        _attn.wrappedValue = isAttention ? GDN2SelfAttention(gdn2Config) : GatedDeltaNetStandaloneAttention(config, layerIdx: layerIdx)
        _mlp.wrappedValue = GDN2MLP(hiddenSize: config.hiddenSize, intermediateSize: config.intermediateSize)
    }

    func callAsFunction(_ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?, probe: (any ForwardProbe)? = nil) -> MLXArray {
        let normed = inputLayerNorm(x)
        let mixed: MLXArray
        if let full = attn as? GDN2SelfAttention { mixed = full(normed, mask: mask, cache: cache, layerIdx: layerIdx, probe: probe) }
        else if let linear = attn as? GatedDeltaNetStandaloneAttention { mixed = linear(normed, cache: cache as? ArraysCache, probe: probe) }
        else { preconditionFailure("Unexpected attention module in GatedDeltaNetStandaloneLayer") }
        let hidden = x + mixed
        return hidden + mlp(postAttentionLayerNorm(hidden))
    }
}

public final class GatedDeltaNetStandaloneModelInner: Module {
    @ModuleInfo(key: "embed_tokens") public var embedTokens: Embedding
    @ModuleInfo(key: "layers") var layers: [GatedDeltaNetStandaloneLayer]
    @ModuleInfo(key: "norm") var norm: RMSNorm
    private let slidingWindow: Int?
    private let firstAttentionIndex: Int?

    init(_ config: GatedDeltaNetStandaloneConfiguration, gdn2Config: GatedDeltaNet2Configuration) {
        self.slidingWindow = config.slidingWindow
        _embedTokens.wrappedValue = Embedding(embeddingCount: config.vocabSize, dimensions: config.hiddenSize)
        let built = (0 ..< config.numHiddenLayers).map { GatedDeltaNetStandaloneLayer(config, gdn2Config: gdn2Config, layerIdx: $0) }
        _layers.wrappedValue = built
        _norm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self.firstAttentionIndex = built.firstIndex { $0.isAttention }
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]? = nil, probe: (any ForwardProbe)? = nil) -> MLXArray {
        var hidden = embedTokens(inputs)
        let attnMask: MLXFast.ScaledDotProductAttentionMaskMode = firstAttentionIndex.map { slot in
            makeAttentionMask(n: hidden.dim(1), cache: cache.flatMap { slot < $0.count ? $0[slot] : nil }, windowSize: slidingWindow)
        } ?? .none
        for (index, layer) in layers.enumerated() {
            let layerCache = cache.flatMap { index < $0.count ? $0[index] : nil }
            hidden = layer(hidden, mask: layer.isAttention ? attnMask : .none, cache: layerCache, probe: probe)
            if let probe { hidden = probe.residual(layer: index, hidden) }
        }
        return norm(hidden)
    }
}

public final class GatedDeltaNetStandaloneModel: Module, LLMModel, KVCacheDimensionProvider, LoRAModel, BasaltProbableModel {
    public static let modelType = "gated_deltanet"
    public static let modelTypes = ["gated_deltanet", "gated_delta_net"]
    public static let supportedModelTypes = modelTypes

    public let vocabularySize: Int
    public let kvHeads: [Int]
    public let configuration: GatedDeltaNetStandaloneConfiguration

    @ModuleInfo(key: "model") public var model: GatedDeltaNetStandaloneModelInner
    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    public init(_ config: GatedDeltaNetStandaloneConfiguration) throws {
        let gdn2Config = try config.toGDN2Configuration()
        self.configuration = config
        self.vocabularySize = config.vocabSize
        self.kvHeads = (0 ..< config.numHiddenLayers).map { config.isAttentionLayer($0) ? config.numKeyValueHeads : config.numVHeads }
        _model.wrappedValue = GatedDeltaNetStandaloneModelInner(config, gdn2Config: gdn2Config)
        if !config.tieWordEmbeddings { _lmHead.wrappedValue = Linear(config.hiddenSize, config.vocabSize, bias: false) }
    }

    public convenience init(configurationData data: Data) throws {
        try self.init(try JSONDecoder.json5().decode(GatedDeltaNetStandaloneConfiguration.self, from: data))
    }

    public var loraLayers: [Module] { model.layers }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        forwardWithProbe(inputs, cache: cache, probe: currentBasaltForwardProbe)
    }

    package func forwardWithProbe(_ inputs: MLXArray, cache: [KVCache]?, probe: (any ForwardProbe)?) -> MLXArray {
        let ids = inputs.ndim == 1 ? inputs[.newAxis] : inputs
        let hidden = model(ids, cache: cache, probe: probe ?? currentBasaltForwardProbe)
        return lmHead.map { $0(hidden) } ?? model.embedTokens.asLinear(hidden)
    }

    public func newCache(parameters: GenerateParameters?) throws -> [any KVCache] {
        try model.layers.map { layer in
            guard layer.isAttention else { return ArraysCache(size: 4) }
            if let window = configuration.slidingWindow {
                return try makeHybridAttentionKVCache(parameters: parameters, slidingWindow: window, usesSlidingWindow: true)
            }
            return try makeAttentionKVCache(parameters: parameters)
        }
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        let mapped = GatedDeltaNetStandaloneCheckpoint.sanitize(weights, config: configuration)
        FlintModel.quantizeModulesMatchingPackedWeights(in: self, weights: mapped)
        return mapped
    }
}

enum GatedDeltaNetStandaloneCheckpoint {
    private static let infixAliases: [(String, String)] = [
        (".self_attn.", ".attn."), (".linear_attn.", ".attn."), (".mixer.", ".attn."), (".ffn.", ".mlp."),
        (".norm_1.", ".input_layernorm."), (".attn_norm.", ".input_layernorm."),
        (".norm_2.", ".post_attention_layernorm."), (".ffn_norm.", ".post_attention_layernorm."),
        (".mlp_norm.", ".post_attention_layernorm."), (".attn.beta_proj.", ".attn.b_proj."),
        (".attn.decay_proj.", ".attn.a_proj."), (".attn.gate_proj.", ".attn.g_proj."), (".attn.out_proj.", ".attn.o_proj."),
    ]

    static func sanitize(_ weights: [String: MLXArray], config: GatedDeltaNetStandaloneConfiguration) -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        out.reserveCapacity(weights.count)
        for (rawKey, rawValue) in weights {
            let key = canonicalKey(rawKey)
            guard !shouldDrop(key, config: config) else { continue }
            if key.hasSuffix("_conv1d.weight") {
                out[String(key.dropLast(".weight".count)) + ".conv.weight"] = normalizeConvWeight(rawValue, kernelSize: config.convKernelSize)
            } else if key.hasSuffix("_conv1d.bias") {
                out[String(key.dropLast(".bias".count)) + ".conv.bias"] = rawValue
            } else if key.hasSuffix("_conv1d.conv.weight") {
                out[key] = normalizeConvWeight(rawValue, kernelSize: config.convKernelSize)
            } else if (key.hasSuffix(".attn.dt_bias") || key.hasSuffix(".attn.A_log")), rawValue.size == config.numVHeads {
                out[key] = rawValue.reshaped(config.numVHeads)
            } else {
                out[key] = rawValue
            }
        }
        return out
    }

    private static func canonicalKey(_ raw: String) -> String {
        if raw == "transformer.wte.weight" || raw == "model.embeddings.weight" || raw == "backbone.embeddings.weight" {
            return "model.embed_tokens.weight"
        }
        if raw == "transformer.ln_f.weight" || raw == "backbone.norm_f.weight" { return "model.norm.weight" }
        var key = raw
        for (from, to) in [("transformer.h.", "model.layers."), ("model.blocks.", "model.layers."), ("backbone.layers.", "model.layers.")]
        where key.hasPrefix(from) {
            key = to + key.dropFirst(from.count)
            break
        }
        for (from, to) in infixAliases where key.contains(from) { key = key.replacingOccurrences(of: from, with: to) }
        return key
    }

    private static func shouldDrop(_ key: String, config: GatedDeltaNetStandaloneConfiguration) -> Bool {
        if config.tieWordEmbeddings && key.hasPrefix("lm_head.") { return true }
        if key.contains("rotary_emb.inv_freq") || key.hasSuffix(".attn.D") { return true }
        if !config.useShortConv && key.contains("_conv1d.") { return true }
        if !config.useGate && key.contains(".attn.g_proj.") { return true }
        let parts = key.split(separator: ".", maxSplits: 3)
        return parts.count >= 3 && parts[0] == "model" && parts[1] == "layers"
            && (Int(parts[2]).map { $0 >= config.numHiddenLayers } ?? false)
    }

    private static func normalizeConvWeight(_ weight: MLXArray, kernelSize: Int) -> MLXArray {
        if weight.ndim == 2 { return weight.expandedDimensions(axis: -1) }
        if weight.ndim == 3 && weight.dim(1) == 1 && weight.dim(2) == kernelSize && kernelSize != 1 {
            return weight.swappedAxes(1, 2)
        }
        return weight
    }
}
