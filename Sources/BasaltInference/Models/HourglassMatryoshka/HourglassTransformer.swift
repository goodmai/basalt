import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct HourglassStageDims: Codable, Equatable, Sendable {
    public let hiddenSize: Int
    public let heads: Int
    public let kvHeads: Int
    public let intermediateSize: Int
    public let layerCount: Int

    public init(
        hiddenSize: Int,
        heads: Int,
        kvHeads: Int,
        intermediateSize: Int,
        layerCount: Int
    ) {
        self.hiddenSize = hiddenSize
        self.heads = heads
        self.kvHeads = kvHeads
        self.intermediateSize = intermediateSize
        self.layerCount = layerCount
    }

    public var headDim: Int {
        heads > 0 ? hiddenSize / heads : 0
    }
}

public struct HourglassNormRoPEConfig: Codable, Equatable, Sendable {
    public let rmsNormEps: Float
    public let ropeTheta: Float

    public init(rmsNormEps: Float = 1e-5, ropeTheta: Float = 10_000.0) {
        self.rmsNormEps = rmsNormEps
        self.ropeTheta = ropeTheta
    }
}

public struct HourglassTransformerConfig: Codable, Equatable, Sendable {
    public let vocabularySize: Int
    public let outer: HourglassStageDims
    public let inner: HourglassStageDims
    public let outerPostLayers: Int
    public let downsampleFactor: Int
    public let normRoPE: HourglassNormRoPEConfig

    public init(
        vocabularySize: Int,
        outer: HourglassStageDims,
        inner: HourglassStageDims,
        outerPostLayers: Int = 1,
        downsampleFactor: Int = 2,
        normRoPE: HourglassNormRoPEConfig = HourglassNormRoPEConfig()
    ) {
        self.vocabularySize = vocabularySize
        self.outer = outer
        self.inner = inner
        self.outerPostLayers = max(0, outerPostLayers)
        self.downsampleFactor = downsampleFactor
        self.normRoPE = normRoPE
    }

    public func scalePlan(sequenceLength: Int) throws(HourglassScaleError) -> HourglassScalePlan {
        try HourglassScalePlan(
            sequenceLength: sequenceLength,
            downsampleFactor: downsampleFactor,
            outerWidth: outer.hiddenSize,
            innerWidth: inner.hiddenSize,
            outerHeads: outer.heads,
            innerHeads: inner.heads
        ).validated()
    }
}

public final class HourglassCausalLayer: Module {
    let dims: HourglassStageDims
    let scale: Float
    let rope: RoPE
    @ModuleInfo(key: "input_layernorm") var inputNorm: RMSNorm
    @ModuleInfo(key: "q_proj") var wq: Linear
    @ModuleInfo(key: "k_proj") var wk: Linear
    @ModuleInfo(key: "v_proj") var wv: Linear
    @ModuleInfo(key: "o_proj") var wo: Linear
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionNorm: RMSNorm
    @ModuleInfo(key: "gate_proj") var gate: Linear
    @ModuleInfo(key: "up_proj") var up: Linear
    @ModuleInfo(key: "down_proj") var down: Linear

    public init(dims: HourglassStageDims, normRoPE: HourglassNormRoPEConfig) {
        self.dims = dims
        let headDim = dims.headDim
        self.scale = pow(Float(headDim), -0.5)
        self.rope = RoPE(dimensions: headDim, traditional: false, base: normRoPE.ropeTheta)
        _inputNorm.wrappedValue = RMSNorm(dimensions: dims.hiddenSize, eps: normRoPE.rmsNormEps)
        _wq.wrappedValue = Linear(dims.hiddenSize, dims.heads * headDim, bias: false)
        _wk.wrappedValue = Linear(dims.hiddenSize, dims.kvHeads * headDim, bias: false)
        _wv.wrappedValue = Linear(dims.hiddenSize, dims.kvHeads * headDim, bias: false)
        _wo.wrappedValue = Linear(dims.heads * headDim, dims.hiddenSize, bias: false)
        _postAttentionNorm.wrappedValue = RMSNorm(dimensions: dims.hiddenSize, eps: normRoPE.rmsNormEps)
        _gate.wrappedValue = Linear(dims.hiddenSize, dims.intermediateSize, bias: false)
        _up.wrappedValue = Linear(dims.hiddenSize, dims.intermediateSize, bias: false)
        _down.wrappedValue = Linear(dims.intermediateSize, dims.hiddenSize, bias: false)
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let (batch, length) = (x.dim(0), x.dim(1))
        let normed = inputNorm(x)
        let q = rope(wq(normed).reshaped(batch, length, dims.heads, dims.headDim).transposed(0, 2, 1, 3))
        let k = rope(wk(normed).reshaped(batch, length, dims.kvHeads, dims.headDim).transposed(0, 2, 1, 3))
        let v = wv(normed).reshaped(batch, length, dims.kvHeads, dims.headDim).transposed(0, 2, 1, 3)
        let mask: MLXFast.ScaledDotProductAttentionMaskMode = length > 1 ? .causal : .none
        let attn = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale, mask: mask)
        let h = x + wo(attn.transposed(0, 2, 1, 3).reshaped(batch, length, dims.hiddenSize))
        let mlpInput = postAttentionNorm(h)
        return h + down(silu(gate(mlpInput)) * up(mlpInput))
    }
}

public final class HourglassCausalDownsampler: Module {
    public let downsampleFactor: Int
    public let outerWidth: Int
    public let innerWidth: Int
    @ModuleInfo(key: "norm") var norm: RMSNorm
    @ModuleInfo(key: "proj") var proj: Linear

    public init(downsampleFactor: Int, outerWidth: Int, innerWidth: Int, eps: Float = 1e-5) {
        self.downsampleFactor = max(1, downsampleFactor)
        self.outerWidth = outerWidth
        self.innerWidth = innerWidth
        _norm.wrappedValue = RMSNorm(dimensions: outerWidth, eps: eps)
        _proj.wrappedValue = Linear(self.downsampleFactor * outerWidth, innerWidth, bias: false)
    }

    public func callAsFunction(_ x: MLXArray, plan: HourglassScalePlan) -> MLXArray {
        let batch = x.dim(0)
        let shifted: MLXArray
        if plan.rightShiftAmount > 0 {
            let prefixZeros = MLXArray.zeros([batch, plan.rightShiftAmount, outerWidth], dtype: x.dtype)
            shifted = concatenated([prefixZeros, norm(x)], axis: 1)[0..., 0 ..< plan.paddedLength, 0...]
        } else {
            shifted = norm(x)
        }
        let grouped = shifted.reshaped(batch, plan.shortenedLength, downsampleFactor * outerWidth)
        return proj(grouped)
    }
}

public final class HourglassCausalUpsampler: Module {
    public let downsampleFactor: Int
    public let innerWidth: Int
    public let outerWidth: Int
    @ModuleInfo(key: "norm") var norm: RMSNorm
    @ModuleInfo(key: "proj") var proj: Linear

    public init(downsampleFactor: Int, innerWidth: Int, outerWidth: Int, eps: Float = 1e-5) {
        self.downsampleFactor = max(1, downsampleFactor)
        self.innerWidth = innerWidth
        self.outerWidth = outerWidth
        _norm.wrappedValue = RMSNorm(dimensions: innerWidth, eps: eps)
        _proj.wrappedValue = Linear(innerWidth, self.downsampleFactor * outerWidth, bias: false)
    }

    public func callAsFunction(_ shortened: MLXArray, residual: MLXArray, plan: HourglassScalePlan) -> MLXArray {
        let batch = shortened.dim(0)
        let expanded = proj(norm(shortened)).reshaped(batch, plan.paddedLength, outerWidth)
        let aligned = expanded[0..., 0 ..< plan.sequenceLength, 0...]
        return residual + aligned
    }
}

public final class HourglassVariableWidthModel: Module {
    public let config: HourglassTransformerConfig
    @ModuleInfo(key: "embed_tokens") public var embedTokens: Embedding
    @ModuleInfo(key: "pre_layers") public var preLayers: [HourglassCausalLayer]
    @ModuleInfo(key: "downsampler") public var downsampler: HourglassCausalDownsampler
    @ModuleInfo(key: "inner_layers") public var innerLayers: [HourglassCausalLayer]
    @ModuleInfo(key: "upsampler") public var upsampler: HourglassCausalUpsampler
    @ModuleInfo(key: "post_layers") public var postLayers: [HourglassCausalLayer]
    @ModuleInfo(key: "norm") public var norm: RMSNorm
    @ModuleInfo(key: "lm_head") public var lmHead: Linear

    public init(_ config: HourglassTransformerConfig) {
        self.config = config
        _embedTokens.wrappedValue = Embedding(embeddingCount: config.vocabularySize, dimensions: config.outer.hiddenSize)
        _preLayers.wrappedValue = (0 ..< config.outer.layerCount).map { _ in
            HourglassCausalLayer(dims: config.outer, normRoPE: config.normRoPE)
        }
        _downsampler.wrappedValue = HourglassCausalDownsampler(
            downsampleFactor: config.downsampleFactor,
            outerWidth: config.outer.hiddenSize,
            innerWidth: config.inner.hiddenSize,
            eps: config.normRoPE.rmsNormEps
        )
        _innerLayers.wrappedValue = (0 ..< config.inner.layerCount).map { _ in
            HourglassCausalLayer(dims: config.inner, normRoPE: config.normRoPE)
        }
        _upsampler.wrappedValue = HourglassCausalUpsampler(
            downsampleFactor: config.downsampleFactor,
            innerWidth: config.inner.hiddenSize,
            outerWidth: config.outer.hiddenSize,
            eps: config.normRoPE.rmsNormEps
        )
        _postLayers.wrappedValue = (0 ..< config.outerPostLayers).map { _ in
            HourglassCausalLayer(dims: config.outer, normRoPE: config.normRoPE)
        }
        _norm.wrappedValue = RMSNorm(dimensions: config.outer.hiddenSize, eps: config.normRoPE.rmsNormEps)
        _lmHead.wrappedValue = Linear(config.outer.hiddenSize, config.vocabularySize, bias: false)
    }

    public func hiddenStates(_ tokens: MLXArray) throws(HourglassScaleError) -> MLXArray {
        let plan = try config.scalePlan(sequenceLength: tokens.dim(1))
        var h = embedTokens(tokens)
        for layer in preLayers {
            h = layer(h)
        }
        var inner = downsampler(h, plan: plan)
        for layer in innerLayers {
            inner = layer(inner)
        }
        h = upsampler(inner, residual: h, plan: plan)
        for layer in postLayers {
            h = layer(h)
        }
        return norm(h)
    }

    public func callAsFunction(_ tokens: MLXArray) throws(HourglassScaleError) -> MLXArray {
        lmHead(try hiddenStates(tokens))
    }
}
