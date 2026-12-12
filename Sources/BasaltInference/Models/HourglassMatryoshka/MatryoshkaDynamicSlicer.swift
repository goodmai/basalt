import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public enum MatryoshkaDynamicSlicer {
    public static func applyLinear(
        _ linear: Linear,
        input: MLXArray,
        inWidth: Int,
        outWidth: Int
    ) -> MLXArray {
        let weightSlice = linear.weight[0 ..< outWidth, 0 ..< inWidth]
        let output = matmul(input, weightSlice.T)
        if let bias = linear.bias {
            return output + bias[0 ..< outWidth]
        }
        return output
    }

    public static func applyRMSNorm(
        _ norm: RMSNorm,
        input: MLXArray,
        width: Int
    ) -> MLXArray {
        let weightSlice = norm.weight[0 ..< width]
        return MLXFast.rmsNorm(input, weight: weightSlice, eps: norm.eps)
    }

    public static func applyEmbedding(
        _ embedding: Embedding,
        tokens: MLXArray,
        width: Int
    ) -> MLXArray {
        take(embedding.weight[0..., 0 ..< width], tokens, axis: 0)
    }

    public static func applySwiGLUMLP(
        gate: Linear,
        up: Linear,
        down: Linear,
        input: MLXArray,
        width: Int,
        intermediateWidth: Int
    ) -> MLXArray {
        let gated = silu(applyLinear(gate, input: input, inWidth: width, outWidth: intermediateWidth))
        let upProj = applyLinear(up, input: input, inWidth: width, outWidth: intermediateWidth)
        return applyLinear(down, input: gated * upProj, inWidth: intermediateWidth, outWidth: width)
    }
}

public final class MatryoshkaAttention: Module {
    public let fullDimensions: MatryoshkaModelDimensions
    let scale: Float
    let rope: RoPE
    @ModuleInfo(key: "q_proj") public var wq: Linear
    @ModuleInfo(key: "k_proj") public var wk: Linear
    @ModuleInfo(key: "v_proj") public var wv: Linear
    @ModuleInfo(key: "o_proj") public var wo: Linear

    public init(dimensions: MatryoshkaModelDimensions, ropeTheta: Float, bias: Bool = false) {
        self.fullDimensions = dimensions
        self.scale = pow(Float(dimensions.headDim), -0.5)
        self.rope = RoPE(dimensions: dimensions.headDim, traditional: false, base: ropeTheta)
        _wq.wrappedValue = Linear(dimensions.hiddenSize, dimensions.heads * dimensions.headDim, bias: bias)
        _wk.wrappedValue = Linear(dimensions.hiddenSize, dimensions.kvHeads * dimensions.headDim, bias: bias)
        _wv.wrappedValue = Linear(dimensions.hiddenSize, dimensions.kvHeads * dimensions.headDim, bias: bias)
        _wo.wrappedValue = Linear(dimensions.heads * dimensions.headDim, dimensions.hiddenSize, bias: bias)
    }

    public func callAsFunction(_ x: MLXArray, slice: MatryoshkaSliceSpec) -> MLXArray {
        let (batch, length) = (x.dim(0), x.dim(1))
        let headDim = fullDimensions.headDim
        let qOut = slice.heads * headDim
        let kvOut = slice.kvHeads * headDim
        let q = rope(
            MatryoshkaDynamicSlicer.applyLinear(wq, input: x, inWidth: slice.width, outWidth: qOut)
                .reshaped(batch, length, slice.heads, headDim)
                .transposed(0, 2, 1, 3)
        )
        let k = rope(
            MatryoshkaDynamicSlicer.applyLinear(wk, input: x, inWidth: slice.width, outWidth: kvOut)
                .reshaped(batch, length, slice.kvHeads, headDim)
                .transposed(0, 2, 1, 3)
        )
        let v = MatryoshkaDynamicSlicer.applyLinear(wv, input: x, inWidth: slice.width, outWidth: kvOut)
            .reshaped(batch, length, slice.kvHeads, headDim)
            .transposed(0, 2, 1, 3)
        let mask: MLXFast.ScaledDotProductAttentionMaskMode = length > 1 ? .causal : .none
        let attended = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale, mask: mask)
        let merged = attended.transposed(0, 2, 1, 3).reshaped(batch, length, qOut)
        return MatryoshkaDynamicSlicer.applyLinear(wo, input: merged, inWidth: qOut, outWidth: slice.width)
    }
}

public final class MatryoshkaDecoderLayer: Module {
    @ModuleInfo(key: "input_layernorm") public var inputNorm: RMSNorm
    @ModuleInfo(key: "self_attn") public var attention: MatryoshkaAttention
    @ModuleInfo(key: "post_attention_layernorm") public var postAttentionNorm: RMSNorm
    @ModuleInfo(key: "gate_proj") public var gate: Linear
    @ModuleInfo(key: "up_proj") public var up: Linear
    @ModuleInfo(key: "down_proj") public var down: Linear

    public init(
        dimensions: MatryoshkaModelDimensions,
        rmsNormEps: Float,
        ropeTheta: Float,
        bias: Bool = false
    ) {
        _inputNorm.wrappedValue = RMSNorm(dimensions: dimensions.hiddenSize, eps: rmsNormEps)
        _attention.wrappedValue = MatryoshkaAttention(dimensions: dimensions, ropeTheta: ropeTheta, bias: bias)
        _postAttentionNorm.wrappedValue = RMSNorm(dimensions: dimensions.hiddenSize, eps: rmsNormEps)
        _gate.wrappedValue = Linear(dimensions.hiddenSize, dimensions.intermediateSize, bias: bias)
        _up.wrappedValue = Linear(dimensions.hiddenSize, dimensions.intermediateSize, bias: bias)
        _down.wrappedValue = Linear(dimensions.intermediateSize, dimensions.hiddenSize, bias: bias)
    }

    public func callAsFunction(_ x: MLXArray, slice: MatryoshkaSliceSpec) -> MLXArray {
        let normed = MatryoshkaDynamicSlicer.applyRMSNorm(inputNorm, input: x, width: slice.width)
        let h = x + attention(normed, slice: slice)
        let mlpInput = MatryoshkaDynamicSlicer.applyRMSNorm(postAttentionNorm, input: h, width: slice.width)
        let mlpOut = MatryoshkaDynamicSlicer.applySwiGLUMLP(
            gate: gate,
            up: up,
            down: down,
            input: mlpInput,
            width: slice.width,
            intermediateWidth: slice.intermediateWidth
        )
        return h + mlpOut
    }
}

public final class MatryoshkaTransformerModel: Module {
    public let dimensions: MatryoshkaModelDimensions
    public let vocabularySize: Int
    public let rmsNormEps: Float
    public let ropeTheta: Float
    public let usesBias: Bool
    @ModuleInfo(key: "embed_tokens") public var embedTokens: Embedding
    @ModuleInfo(key: "layers") public var layers: [MatryoshkaDecoderLayer]
    @ModuleInfo(key: "norm") public var norm: RMSNorm
    @ModuleInfo(key: "lm_head") public var lmHead: Linear

    public init(
        dimensions: MatryoshkaModelDimensions,
        vocabularySize: Int,
        rmsNormEps: Float = 1e-5,
        ropeTheta: Float = 10_000.0,
        usesBias: Bool = false
    ) {
        self.dimensions = dimensions
        self.vocabularySize = vocabularySize
        self.rmsNormEps = rmsNormEps
        self.ropeTheta = ropeTheta
        self.usesBias = usesBias
        _embedTokens.wrappedValue = Embedding(embeddingCount: vocabularySize, dimensions: dimensions.hiddenSize)
        _layers.wrappedValue = (0 ..< dimensions.layerCount).map { _ in
            MatryoshkaDecoderLayer(dimensions: dimensions, rmsNormEps: rmsNormEps, ropeTheta: ropeTheta, bias: usesBias)
        }
        _norm.wrappedValue = RMSNorm(dimensions: dimensions.hiddenSize, eps: rmsNormEps)
        _lmHead.wrappedValue = Linear(dimensions.hiddenSize, vocabularySize, bias: usesBias)
    }

    public var fullSliceSpec: MatryoshkaSliceSpec {
        MatryoshkaSliceSpec(
            width: dimensions.hiddenSize,
            heads: dimensions.heads,
            kvHeads: dimensions.kvHeads,
            intermediateWidth: dimensions.intermediateSize,
            depth: dimensions.layerCount
        )
    }

    public func hiddenStates(
        _ tokens: MLXArray,
        slice: MatryoshkaSliceSpec? = nil
    ) throws(MatryoshkaSliceError) -> MLXArray {
        let resolved = try (slice ?? fullSliceSpec).validated(against: dimensions)
        var h = MatryoshkaDynamicSlicer.applyEmbedding(embedTokens, tokens: tokens, width: resolved.width)
        for index in 0 ..< resolved.depth {
            h = layers[index](h, slice: resolved)
        }
        return MatryoshkaDynamicSlicer.applyRMSNorm(norm, input: h, width: resolved.width)
    }

    public func callAsFunction(
        _ tokens: MLXArray,
        slice: MatryoshkaSliceSpec? = nil
    ) throws(MatryoshkaSliceError) -> MLXArray {
        let resolved = try (slice ?? fullSliceSpec).validated(against: dimensions)
        let hidden = try hiddenStates(tokens, slice: resolved)
        return MatryoshkaDynamicSlicer.applyLinear(lmHead, input: hidden, inWidth: resolved.width, outWidth: vocabularySize)
    }
}

extension MatryoshkaTransformerModel {
    public func makeTruncatedSubModel(
        slice: MatryoshkaSliceSpec
    ) throws(MatryoshkaSliceError) -> MatryoshkaTransformerModel {
        let checked = try slice.validated(against: dimensions)
        let smallDims = MatryoshkaModelDimensions(
            hiddenSize: checked.width,
            heads: checked.heads,
            kvHeads: checked.kvHeads,
            headDim: dimensions.headDim,
            intermediateSize: checked.intermediateWidth,
            layerCount: checked.depth
        )
        let sub = MatryoshkaTransformerModel(
            dimensions: smallDims,
            vocabularySize: vocabularySize,
            rmsNormEps: rmsNormEps,
            ropeTheta: ropeTheta,
            usesBias: usesBias
        )
        var updates: [(String, MLXArray)] = []
        updates.append(("embed_tokens.weight", stopGradient(embedTokens.weight[0..., 0 ..< checked.width])))
        updates.append(("norm.weight", stopGradient(norm.weight[0 ..< checked.width])))
        updates.append(("lm_head.weight", stopGradient(lmHead.weight[0..., 0 ..< checked.width])))
        if let headBias = lmHead.bias {
            updates.append(("lm_head.bias", stopGradient(headBias)))
        }
        for idx in 0 ..< checked.depth {
            appendTruncatedLayerWeights(from: layers[idx], index: idx, slice: checked, into: &updates)
        }
        sub.update(parameters: ModuleParameters.unflattened(updates))
        eval(sub)
        return sub
    }

    private func appendTruncatedLayerWeights(
        from layer: MatryoshkaDecoderLayer,
        index: Int,
        slice: MatryoshkaSliceSpec,
        into updates: inout [(String, MLXArray)]
    ) {
        let p = "layers.\(index)."
        let qOut = slice.heads * dimensions.headDim
        let kvOut = slice.kvHeads * dimensions.headDim
        updates.append((p + "input_layernorm.weight", stopGradient(layer.inputNorm.weight[0 ..< slice.width])))
        updates.append((p + "post_attention_layernorm.weight", stopGradient(layer.postAttentionNorm.weight[0 ..< slice.width])))
        appendLinearSlice(layer.attention.wq, key: p + "self_attn.q_proj", inW: slice.width, outW: qOut, into: &updates)
        appendLinearSlice(layer.attention.wk, key: p + "self_attn.k_proj", inW: slice.width, outW: kvOut, into: &updates)
        appendLinearSlice(layer.attention.wv, key: p + "self_attn.v_proj", inW: slice.width, outW: kvOut, into: &updates)
        appendLinearSlice(layer.attention.wo, key: p + "self_attn.o_proj", inW: qOut, outW: slice.width, into: &updates)
        appendLinearSlice(layer.gate, key: p + "gate_proj", inW: slice.width, outW: slice.intermediateWidth, into: &updates)
        appendLinearSlice(layer.up, key: p + "up_proj", inW: slice.width, outW: slice.intermediateWidth, into: &updates)
        appendLinearSlice(layer.down, key: p + "down_proj", inW: slice.intermediateWidth, outW: slice.width, into: &updates)
    }

    private func appendLinearSlice(
        _ linear: Linear,
        key: String,
        inW: Int,
        outW: Int,
        into updates: inout [(String, MLXArray)]
    ) {
        updates.append((key + ".weight", stopGradient(linear.weight[0 ..< outW, 0 ..< inW])))
        if let bias = linear.bias {
            updates.append((key + ".bias", stopGradient(bias[0 ..< outW])))
        }
    }
}
