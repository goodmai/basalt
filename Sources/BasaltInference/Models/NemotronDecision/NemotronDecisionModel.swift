import Foundation
import MLX
import MLXLMCommon
import MLXNN
import BasaltCore

private func nemotronLlama4AttentionScale(
    positions: MLXArray,
    beta: Float,
    maxPositionEmbeddings: Int
) -> MLXArray {
    let scaling = 1 + beta * MLX.log(1 + MLX.floor(positions.asType(.float32) / Float(maxPositionEmbeddings)))
    return scaling[0..., .newAxis]
}

private func makeNemotronRoPE(_ config: NemotronDecisionConfig) -> any RoPELayer {
    let headDim = config.resolvedHeadDim
    let base = config.effectiveRopeTheta
    guard let params = config.ropeParameters else {
        return RoPE(dimensions: headDim, traditional: false, base: base)
    }
    let ropeType = params.ropeType?.lowercased() ?? "default"
    if ropeType == "yarn" {
        return YarnRoPE(
            dimensions: headDim,
            traditional: false,
            maxPositionEmbeddings: config.maxPositionEmbeddings ?? 262_144,
            base: base,
            scalingFactor: params.factor ?? 1.0,
            originalMaxPositionEmbeddings: params.originalMaxPositionEmbeddings ?? 16_384,
            betaFast: params.betaFast ?? 32.0,
            betaSlow: params.betaSlow ?? 1.0,
            mscale: params.mscale ?? 1.0,
            mscaleAllDim: params.mscaleAllDim ?? 0.0,
            attentionFactor: params.attentionFactor
        )
    }
    let scale = (ropeType == "linear" ? params.factor.map { 1.0 / $0 } : nil) ?? 1.0
    return RoPE(dimensions: headDim, traditional: false, base: base, scale: scale)
}

final class NemotronDecisionAttention: Module {
    let nHeads: Int
    let nKVHeads: Int
    let headDim: Int
    let scale: Float

    @ModuleInfo(key: "q_proj") var wq: Linear
    @ModuleInfo(key: "k_proj") var wk: Linear
    @ModuleInfo(key: "v_proj") var wv: Linear
    @ModuleInfo(key: "o_proj") var wo: Linear

    let rope: any RoPELayer

    init(_ config: NemotronDecisionConfig) {
        let dim = config.hiddenSize
        nHeads = config.attentionHeads
        nKVHeads = config.kvHeads
        headDim = config.resolvedHeadDim
        scale = pow(Float(headDim), -0.5)
        _wq.wrappedValue = Linear(dim, nHeads * headDim, bias: false)
        _wk.wrappedValue = Linear(dim, nKVHeads * headDim, bias: false)
        _wv.wrappedValue = Linear(dim, nKVHeads * headDim, bias: false)
        _wo.wrappedValue = Linear(nHeads * headDim, dim, bias: false)
        rope = makeNemotronRoPE(config)
        super.init()
    }

    func callAsFunction(
        _ x: MLXArray,
        attnScale: MLXArray?,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        positions: MLXArray?
    ) -> MLXArray {
        let (batch, seqLen) = (x.dim(0), x.dim(1))
        var queries = wq(x).reshaped(batch, seqLen, nHeads, headDim).transposed(0, 2, 1, 3)
        var keys = wk(x).reshaped(batch, seqLen, nKVHeads, headDim).transposed(0, 2, 1, 3)
        let values = wv(x).reshaped(batch, seqLen, nKVHeads, headDim).transposed(0, 2, 1, 3)
        queries = applyRoPE(queries, positions: positions)
        keys = applyRoPE(keys, positions: positions)
        if let attnScale {
            queries = queries * attnScale
        }
        let attended = MLXFast.scaledDotProductAttention(
            queries: queries,
            keys: keys,
            values: values,
            scale: scale,
            mask: mask
        ).transposed(0, 2, 1, 3).reshaped(batch, seqLen, nHeads * headDim)
        return wo(attended)
    }

    private func applyRoPE(_ tensor: MLXArray, positions: MLXArray?) -> MLXArray {
        guard let positions else {
            return rope(tensor, offset: 0)
        }
        let perToken = tensor.squeezed(axis: 0).transposed(1, 0, 2).expandedDimensions(axis: 2)
        let rotated = rope(perToken, offset: positions)
        return rotated.squeezed(axis: 2).transposed(1, 0, 2).expandedDimensions(axis: 0)
    }
}

final class NemotronDecisionMLP: Module, UnaryLayer {
    @ModuleInfo(key: "gate_proj") var gate: Linear
    @ModuleInfo(key: "down_proj") var down: Linear
    @ModuleInfo(key: "up_proj") var up: Linear

    init(_ config: NemotronDecisionConfig) {
        let dim = config.hiddenSize
        let hidden = config.intermediateSize
        _gate.wrappedValue = Linear(dim, hidden, bias: false)
        _down.wrappedValue = Linear(hidden, dim, bias: false)
        _up.wrappedValue = Linear(dim, hidden, bias: false)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        down(silu(gate(x)) * up(x))
    }
}

final class NemotronDecisionBlock: Module {
    @ModuleInfo(key: "self_attn") var attention: NemotronDecisionAttention
    @ModuleInfo(key: "mlp") var mlp: NemotronDecisionMLP
    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: RMSNorm

    init(_ config: NemotronDecisionConfig) {
        _attention.wrappedValue = NemotronDecisionAttention(config)
        _mlp.wrappedValue = NemotronDecisionMLP(config)
        _inputLayerNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        _postAttentionLayerNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
    }

    func callAsFunction(
        _ x: MLXArray,
        attnScale: MLXArray?,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        positions: MLXArray?
    ) -> MLXArray {
        let h = x + attention(inputLayerNorm(x), attnScale: attnScale, mask: mask, positions: positions)
        return h + mlp(postAttentionLayerNorm(h))
    }
}

private final class NemotronDecisionInner: Module {
    let config: NemotronDecisionConfig

    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    let layers: [NemotronDecisionBlock]
    let norm: RMSNorm

    init(_ config: NemotronDecisionConfig) {
        self.config = config
        _embedTokens.wrappedValue = Embedding(embeddingCount: config.vocabSize, dimensions: config.hiddenSize)
        layers = (0 ..< config.hiddenLayers).map { _ in NemotronDecisionBlock(config) }
        norm = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        super.init()
    }

    func callAsFunction(
        _ inputs: MLXArray,
        attentionMask: MLXArray?,
        positions: MLXArray?
    ) -> MLXArray {
        var h = embedTokens(inputs)
        let maskMode: MLXFast.ScaledDotProductAttentionMaskMode = attentionMask.map { .array($0) } ?? .none
        let attnScale = resolveAttentionScale(seqLen: inputs.dim(1), positions: positions, dtype: h.dtype)
        for layer in layers {
            h = layer(h, attnScale: attnScale, mask: maskMode, positions: positions)
        }
        return norm(h)
    }

    private func resolveAttentionScale(seqLen: Int, positions: MLXArray?, dtype: DType) -> MLXArray? {
        guard let params = config.ropeParameters,
              let beta = params.llama4ScalingBeta, beta != 0,
              let origMax = params.originalMaxPositionEmbeddings, origMax > 0 else {
            return nil
        }
        let pos = positions ?? MLXArray(Int32(0) ..< Int32(seqLen))
        return nemotronLlama4AttentionScale(positions: pos, beta: beta, maxPositionEmbeddings: origMax).asType(dtype)
    }
}

public final class NemotronDecisionModel: Module {
    public let config: NemotronDecisionConfig
    private let model: NemotronDecisionInner

    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    public init(_ config: NemotronDecisionConfig) throws(BasaltError) {
        try config.validate(path: "NemotronDecisionModel")
        self.config = config
        model = NemotronDecisionInner(config)
        if !config.tieWordEmbeddings {
            _lmHead.wrappedValue = Linear(config.hiddenSize, config.vocabSize, bias: false)
        }
    }

    public func forwardHidden(
        _ inputs: MLXArray,
        attentionMask: MLXArray? = nil,
        positions: MLXArray? = nil
    ) throws(BasaltError) -> MLXArray {
        try validate(inputs, mask: attentionMask, positions: positions, checkDeviceBounds: true)
        return model(inputs, attentionMask: attentionMask, positions: positions)
    }

    package func forwardHiddenPrevalidated(
        _ inputs: MLXArray,
        attentionMask: MLXArray? = nil,
        positions: MLXArray? = nil
    ) throws(BasaltError) -> MLXArray {
        try validate(inputs, mask: attentionMask, positions: positions, checkDeviceBounds: false)
        return model(inputs, attentionMask: attentionMask, positions: positions)
    }

    public func readoutLogits(
        _ inputs: MLXArray,
        marks: [Int],
        attentionMask: MLXArray? = nil,
        positions: MLXArray? = nil
    ) throws(BasaltError) -> MLXArray {
        guard inputs.ndim == 2, inputs.dim(0) == 1,
              marks.allSatisfy({ $0 > 0 && $0 <= inputs.dim(1) }) else {
            throw .invalidRequestStructure(details: "readout requires one sequence and one-based marks within it")
        }
        let hidden = try forwardHidden(inputs, attentionMask: attentionMask, positions: positions)
        guard !marks.isEmpty else {
            return MLXArray.zeros([0, config.vocabSize], dtype: hidden.dtype)
        }
        let indices = MLXArray(marks.map { Int32($0 - 1) })
        let gathered = hidden[0].take(indices, axis: 0)
        return projectLogits(gathered)
    }

    package func readoutLabelLogits(
        _ inputs: MLXArray,
        marks: [Int],
        labelTokenIDs: [Int32],
        attentionMask: MLXArray? = nil,
        positions: MLXArray? = nil
    ) throws(BasaltError) -> MLXArray {
        guard inputs.ndim == 2, inputs.dim(0) == 1,
              marks.allSatisfy({ $0 > 0 && $0 <= inputs.dim(1) }),
              labelTokenIDs.allSatisfy({ $0 >= 0 && Int($0) < config.vocabSize }) else {
            throw .invalidRequestStructure(details: "readout requires one sequence, valid marks, and in-range label IDs")
        }
        let hidden = try forwardHiddenPrevalidated(inputs, attentionMask: attentionMask, positions: positions)
        guard !marks.isEmpty, !labelTokenIDs.isEmpty else {
            return MLXArray.zeros([marks.count, labelTokenIDs.count], dtype: hidden.dtype)
        }
        let indices = MLXArray(marks.map { Int32($0 - 1) })
        let gathered = hidden[0].take(indices, axis: 0)
        return projectSelectedLogits(gathered, tokenIDs: labelTokenIDs)
    }

    package func readoutBatchedLabelLogits(
        _ inputs: MLXArray,
        marks: [Int],
        labelTokenIDs: [Int32],
        attentionMask: MLXArray? = nil
    ) throws(BasaltError) -> MLXArray {
        guard inputs.ndim == 2,
              inputs.dim(0) == marks.count,
              marks.allSatisfy({ $0 > 0 && $0 <= inputs.dim(1) }),
              labelTokenIDs.allSatisfy({ $0 >= 0 && Int($0) < config.vocabSize }) else {
            throw .invalidRequestStructure(details: "batched readout requires one mark per batch row and in-range label IDs")
        }
        let hidden = try forwardHiddenPrevalidated(inputs, attentionMask: attentionMask, positions: nil)
        guard !marks.isEmpty, !labelTokenIDs.isEmpty else {
            return MLXArray.zeros([marks.count, labelTokenIDs.count], dtype: hidden.dtype)
        }
        let seqLen = inputs.dim(1)
        let flatIndices = MLXArray(marks.enumerated().map { Int32($0.offset * seqLen + ($0.element - 1)) })
        let gathered = hidden.reshaped(marks.count * seqLen, hidden.dim(2)).take(flatIndices, axis: 0)
        return projectSelectedLogits(gathered, tokenIDs: labelTokenIDs)
    }

    public func fullLogits(
        _ inputs: MLXArray,
        attentionMask: MLXArray? = nil,
        positions: MLXArray? = nil
    ) throws(BasaltError) -> MLXArray {
        projectLogits(try forwardHidden(inputs, attentionMask: attentionMask, positions: positions))
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var sanitized: [String: MLXArray] = [:]
        sanitized.reserveCapacity(weights.count)
        for (key, value) in weights {
            if key.contains("self_attn.rotary_emb.inv_freq") { continue }
            if config.tieWordEmbeddings, key.split(separator: ".").contains("lm_head") { continue }
            sanitized[key] = value
        }
        return sanitized
    }

    private func validate(
        _ inputs: MLXArray, mask: MLXArray?, positions: MLXArray?, checkDeviceBounds: Bool
    ) throws(BasaltError) {
        guard inputs.ndim == 2, inputs.dim(0) > 0, inputs.dim(1) > 0,
              inputs.dim(1) <= config.effectiveMaxLength, inputs.dtype == .int32 else {
            throw .invalidRequestStructure(details: "expected non-empty Int32 decision inputs [batch, length] within the context")
        }
        let batch = inputs.dim(0)
        let length = inputs.dim(1)
        if let mask {
            let square = [length, length]
            let validShape = mask.shape == square
                || mask.shape == [1, 1] + square
                || mask.shape == [batch, 1] + square
                || mask.shape == [batch, 1, 1, length]
            guard mask.dtype == .bool, validShape else {
                throw .invalidRequestStructure(details: "expected a square boolean decision mask")
            }
        }
        if let positions {
            guard batch == 1, positions.shape == [length], positions.dtype == .int32 else {
                throw .invalidRequestStructure(details: "expected bounded Int32 positions for one decision sequence")
            }
            if checkDeviceBounds {
                guard positions.min().item(Int32.self) >= 0, positions.max().item(Int32.self) < Int32(config.effectiveMaxLength) else {
                    throw .invalidRequestStructure(details: "expected bounded Int32 positions for one decision sequence")
                }
            }
        }
        if checkDeviceBounds {
            guard inputs.min().item(Int32.self) >= 0, inputs.max().item(Int32.self) < Int32(config.vocabSize) else {
                throw .invalidRequestStructure(details: "decision token outside vocabulary")
            }
        }
    }

    private func projectLogits(_ hidden: MLXArray) -> MLXArray {
        if let lmHead { return lmHead(hidden) }
        return model.embedTokens.asLinear(hidden)
    }

    private func projectSelectedLogits(_ hidden: MLXArray, tokenIDs: [Int32]) -> MLXArray {
        let idx = MLXArray(tokenIDs)
        if let lmHead {
            if !(lmHead is any Quantized) {
                let subWeight = lmHead.weight.take(idx, axis: 0)
                var out = matmul(hidden, subWeight.T)
                if let bias = lmHead.bias {
                    out = out + bias.take(idx, axis: 0)
                }
                return out
            }
            return lmHead(hidden).take(idx, axis: 1)
        }
        if !(model.embedTokens is any Quantized) {
            let subWeight = model.embedTokens.weight.take(idx, axis: 0)
            return matmul(hidden, subWeight.T)
        }
        return model.embedTokens.asLinear(hidden).take(idx, axis: 1)
    }
}
