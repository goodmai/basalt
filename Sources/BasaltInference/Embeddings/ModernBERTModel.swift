import Foundation
import MLX
import MLXNN
import MLXLMCommon
import BasaltCore

extension ModernBERTActivation {
    func apply(_ x: MLXArray) -> MLXArray {
        switch self {
        case .gelu: MLXNN.gelu(x)
        case .geluPytorchTanh, .geluNew: MLXNN.geluApproximate(x)
        case .geluFast: MLXNN.geluFastApproximate(x)
        case .silu: MLXNN.silu(x)
        }
    }
}

final class ModernBERTEmbeddings: Module {
    @ModuleInfo(key: "tok_embeddings") var tokEmbeddings: Embedding
    @ModuleInfo(key: "norm") var norm: LayerNorm

    init(_ config: ModernBERTConfiguration) {
        self._tokEmbeddings.wrappedValue = Embedding(embeddingCount: config.vocabSize, dimensions: config.hiddenSize)
        self._norm.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: config.normEps, affine: true, bias: config.normBias)
    }

    func callAsFunction(_ inputIds: MLXArray) -> MLXArray {
        norm(tokEmbeddings(inputIds))
    }
}

final class ModernBERTAttention: Module {
    let numHeads: Int
    let headDim: Int
    let scale: Float
    let ropeTheta: Float
    let isGlobal: Bool
    let rope: RoPE

    @ModuleInfo(key: "Wqkv") var wqkv: Linear
    @ModuleInfo(key: "Wo") var wo: Linear

    init(_ config: ModernBERTConfiguration, layerIndex: Int) {
        self.numHeads = config.numAttentionHeads
        self.headDim = config.headDim
        self.scale = 1.0 / sqrt(Float(config.headDim))
        self.isGlobal = config.isGlobalLayer(layerIndex)
        self.ropeTheta = config.ropeTheta(forLayer: layerIndex)
        self.rope = RoPE(dimensions: config.headDim, traditional: false, base: self.ropeTheta)
        self._wqkv.wrappedValue = Linear(config.hiddenSize, 3 * config.hiddenSize, bias: config.attentionBias)
        self._wo.wrappedValue = Linear(config.hiddenSize, config.hiddenSize, bias: config.attentionBias)
    }

    func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        positionIds: MLXArray? = nil
    ) -> MLXArray {
        let batch = x.dim(0)
        let seqLen = x.dim(1)
        let qkv = wqkv(x).reshaped(batch, seqLen, 3, numHeads, headDim)
        var q = qkv[0..., 0..., 0, 0..., 0...].transposed(0, 2, 1, 3)
        var k = qkv[0..., 0..., 1, 0..., 0...].transposed(0, 2, 1, 3)
        let v = qkv[0..., 0..., 2, 0..., 0...].transposed(0, 2, 1, 3)
        if let positionIds {
            (q, k) = Self.applyIndexedRoPE(q: q, k: k, positionIds: positionIds, headDim: headDim, theta: ropeTheta)
        } else {
            q = rope(q)
            k = rope(k)
        }
        let out = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale, mask: mask)
        return wo(out.transposed(0, 2, 1, 3).reshaped(batch, seqLen, numHeads * headDim))
    }

    private static func applyIndexedRoPE(
        q: MLXArray,
        k: MLXArray,
        positionIds: MLXArray,
        headDim: Int,
        theta: Float
    ) -> (MLXArray, MLXArray) {
        let half = headDim / 2
        let exponents = (MLXArray(0 ..< half).asType(.float32) * 2.0) / Float(headDim)
        let invFreq = pow(theta, -exponents)
        let pos = positionIds.asType(.float32)
        let angles = pos[.ellipsis, .newAxis] * invFreq[.newAxis, .newAxis, 0...]
        let full = concatenated([angles, angles], axis: -1)
        let cos = MLX.cos(full).asType(q.dtype)[0..., .newAxis, 0..., 0...]
        let sin = MLX.sin(full).asType(q.dtype)[0..., .newAxis, 0..., 0...]
        let qRot = concatenated([-q[.ellipsis, half...], q[.ellipsis, ..<half]], axis: -1)
        let kRot = concatenated([-k[.ellipsis, half...], k[.ellipsis, ..<half]], axis: -1)
        return (q * cos + qRot * sin, k * cos + kRot * sin)
    }
}

final class ModernBERTMLP: Module {
    @ModuleInfo(key: "Wi") var wi: Linear
    @ModuleInfo(key: "Wo") var wo: Linear

    init(_ config: ModernBERTConfiguration) {
        self._wi.wrappedValue = Linear(config.hiddenSize, 2 * config.intermediateSize, bias: config.mlpBias)
        self._wo.wrappedValue = Linear(config.intermediateSize, config.hiddenSize, bias: config.mlpBias)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let projected = wi(x)
        let parts = split(projected, parts: 2, axis: -1)
        return wo(MLXNN.gelu(parts[0]) * parts[1])
    }
}

final class ModernBERTEncoderLayer: Module {
    let isGlobal: Bool

    @ModuleInfo(key: "attn_norm") var attnNorm: LayerNorm?
    @ModuleInfo(key: "attn") var attn: ModernBERTAttention
    @ModuleInfo(key: "mlp_norm") var mlpNorm: LayerNorm
    @ModuleInfo(key: "mlp") var mlp: ModernBERTMLP

    init(_ config: ModernBERTConfiguration, layerIndex: Int) {
        self.isGlobal = config.isGlobalLayer(layerIndex)
        self._attnNorm.wrappedValue = layerIndex == 0
            ? nil
            : LayerNorm(dimensions: config.hiddenSize, eps: config.normEps, affine: true, bias: config.normBias)
        self._attn.wrappedValue = ModernBERTAttention(config, layerIndex: layerIndex)
        self._mlpNorm.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: config.normEps, affine: true, bias: config.normBias)
        self._mlp.wrappedValue = ModernBERTMLP(config)
    }

    func callAsFunction(
        _ hiddenStates: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        positionIds: MLXArray? = nil
    ) -> MLXArray {
        let normedAttn = attnNorm?(hiddenStates) ?? hiddenStates
        let h = hiddenStates + attn(normedAttn, mask: mask, positionIds: positionIds)
        return h + mlp(mlpNorm(h))
    }
}

final class ModernBERTPredictionHead: Module {
    let activation: ModernBERTActivation

    @ModuleInfo(key: "dense") var dense: Linear
    @ModuleInfo(key: "norm") var norm: LayerNorm

    init(_ config: ModernBERTConfiguration) {
        self.activation = config.resolvedClassifierActivation
        self._dense.wrappedValue = Linear(config.hiddenSize, config.hiddenSize, bias: config.classifierBias)
        self._norm.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: config.normEps, affine: true, bias: config.normBias)
    }

    func callAsFunction(_ hiddenStates: MLXArray) -> MLXArray {
        norm(activation.apply(dense(hiddenStates)))
    }
}

final class ModernBERTDecoder: Module {
    @ModuleInfo(key: "proj") var proj: Linear?
    @ParameterInfo(key: "bias") var bias: MLXArray?

    init(_ config: ModernBERTConfiguration, tied: Bool) {
        if tied {
            self._proj.wrappedValue = nil
            self._bias.wrappedValue = config.decoderBias ? zeros([config.vocabSize]) : nil
        } else {
            self._proj.wrappedValue = Linear(config.hiddenSize, config.vocabSize, bias: config.decoderBias)
            self._bias.wrappedValue = nil
        }
    }

    func callAsFunction(_ hiddenStates: MLXArray, embeddings: Embedding) -> MLXArray {
        if let proj {
            return proj(hiddenStates)
        }
        let logits = embeddings.asLinear(hiddenStates)
        if let bias {
            return logits + bias.asType(logits.dtype)
        }
        return logits
    }
}

enum ModernBERTMaskBuilder {
    static func masks(
        seqLen: Int,
        attentionMask: MLXArray?,
        localWindowRadius: Int
    ) -> (global: MLXFast.ScaledDotProductAttentionMaskMode, local: MLXFast.ScaledDotProductAttentionMaskMode) {
        let eye = MLXArray.eye(seqLen).asType(.bool)[.newAxis, .newAxis, 0..., 0...]
        let positions = MLXArray(0 ..< seqLen)
        let distance = MLX.abs(positions[0..., .newAxis] - positions[.newAxis, 0...])
        let needsLocal = seqLen > localWindowRadius + 1
        let windowMask = (distance .<= MLXArray(localWindowRadius))[.newAxis, .newAxis, 0..., 0...]
        guard let attentionMask else {
            return (.none, needsLocal ? .array(windowMask) : .none)
        }
        let maskBool = attentionMask.asType(.bool)
        let keepKeys = maskBool[0..., .newAxis, .newAxis, 0...]
        let padQueries = logicalNot(maskBool)[0..., .newAxis, 0..., .newAxis]
        let safeGlobal = keepKeys | (padQueries & eye)
        let globalMode: MLXFast.ScaledDotProductAttentionMaskMode = .array(safeGlobal)
        guard needsLocal else { return (globalMode, globalMode) }
        let safeLocal = (windowMask & keepKeys) | (padQueries & eye)
        return (globalMode, .array(safeLocal))
    }
}

enum ModernBERTSanitizer {
    private struct SplitMLPBuffer {
        var gate: [String: (key: String, value: MLXArray)] = [:]
        var up: [String: (key: String, value: MLXArray)] = [:]

        mutating func capture(rawKey: String, key: String, value: MLXArray) -> Bool {
            if key.hasSuffix(".mlp.gate_proj.weight") || key.hasSuffix(".mlp.gate_proj.bias") {
                let target = key.replacingOccurrences(of: ".mlp.gate_proj.", with: ".mlp.Wi.")
                gate[target] = (rawKey, value)
                return true
            }
            if key.hasSuffix(".mlp.up_proj.weight") || key.hasSuffix(".mlp.up_proj.bias") {
                let target = key.replacingOccurrences(of: ".mlp.up_proj.", with: ".mlp.Wi.")
                up[target] = (rawKey, value)
                return true
            }
            return false
        }

        func fuse(into result: inout [String: MLXArray]) {
            for target in gate.keys.sorted() {
                guard let g = gate[target], let u = up[target] else { continue }
                ModernBERTSanitizer.insert(
                    key: target,
                    rawKey: g.key,
                    value: concatenated([g.value, u.value], axis: 0),
                    into: &result)
            }
        }
    }

    static func sanitize(
        _ weights: [String: MLXArray],
        includeMLMHead: Bool,
        tiedDecoder: Bool
    ) -> [String: MLXArray] {
        var result: [String: MLXArray] = [:]
        result.reserveCapacity(weights.count)
        var splitMLP = SplitMLPBuffer()
        for rawKey in weights.keys.sorted() {
            guard let value = weights[rawKey],
                  let key = normalizedKey(rawKey, includeMLMHead: includeMLMHead, tiedDecoder: tiedDecoder) else {
                continue
            }
            if splitMLP.capture(rawKey: rawKey, key: key, value: value) {
                continue
            }
            insert(key: key, rawKey: rawKey, value: value, into: &result)
        }
        splitMLP.fuse(into: &result)
        return result
    }

    private static func normalizedKey(_ rawKey: String, includeMLMHead: Bool, tiedDecoder: Bool) -> String? {
        var key = rawKey
        while key.hasPrefix("model.") {
            key = String(key.dropFirst("model.".count))
        }
        if key.hasPrefix("head.") || key.hasPrefix("decoder.") {
            guard includeMLMHead else { return nil }
            if !tiedDecoder && (key == "decoder.weight" || key == "decoder.bias") {
                return key.replacingOccurrences(of: "decoder.", with: "decoder.proj.")
            }
            if tiedDecoder && key == "decoder.weight" {
                return nil
            }
        }
        return key
    }

    private static func insert(key: String, rawKey: String, value: MLXArray, into result: inout [String: MLXArray]) {
        if result[key] != nil {
            result["__collision__.\(rawKey)"] = value
        } else {
            result[key] = value
        }
    }
}

public final class ModernBERTModel: Module, BaseLanguageModel {
    public let config: ModernBERTConfiguration
    public let includeMLMHead: Bool
    public let tiedDecoder: Bool

    @ModuleInfo(key: "embeddings") var embeddings: ModernBERTEmbeddings
    @ModuleInfo(key: "layers") var layers: [ModernBERTEncoderLayer]
    @ModuleInfo(key: "final_norm") var finalNorm: LayerNorm
    @ModuleInfo(key: "head") var head: ModernBERTPredictionHead?
    @ModuleInfo(key: "decoder") var decoder: ModernBERTDecoder?

    public init(_ config: ModernBERTConfiguration, includeMLMHead: Bool = false, untiedDecoder: Bool = false) {
        self.config = config
        self.includeMLMHead = includeMLMHead
        self.tiedDecoder = !untiedDecoder && config.tieWordEmbeddings
        self._embeddings.wrappedValue = ModernBERTEmbeddings(config)
        self._layers.wrappedValue = (0 ..< config.numHiddenLayers).map { ModernBERTEncoderLayer(config, layerIndex: $0) }
        self._finalNorm.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: config.normEps, affine: true, bias: config.normBias)
        self._head.wrappedValue = includeMLMHead ? ModernBERTPredictionHead(config) : nil
        self._decoder.wrappedValue = includeMLMHead ? ModernBERTDecoder(config, tied: self.tiedDecoder) : nil
    }

    public func forward(
        _ inputIds: MLXArray,
        attentionMask: MLXArray? = nil,
        positionIds: MLXArray? = nil
    ) -> MLXArray {
        let ids = inputIds.ndim == 1 ? inputIds.reshaped(1, -1) : inputIds
        let masks = ModernBERTMaskBuilder.masks(
            seqLen: ids.dim(1),
            attentionMask: attentionMask,
            localWindowRadius: config.localWindowRadius)
        var hidden = embeddings(ids)
        for layer in layers {
            hidden = layer(hidden, mask: layer.isGlobal ? masks.global : masks.local, positionIds: positionIds)
        }
        return finalNorm(hidden)
    }

    public func pool(
        _ hiddenStates: MLXArray,
        attentionMask: MLXArray? = nil,
        strategy: ModernBERTPoolingStrategy
    ) -> MLXArray {
        let h = hiddenStates.asType(.float32)
        switch strategy {
        case .cls:
            return h[0..., 0, 0...]
        case .mean:
            let mask = (attentionMask ?? MLXArray.ones([h.dim(0), h.dim(1)], type: Float.self)).asType(.float32)
            let expanded = mask.expandedDimensions(axes: [-1])
            let masked = MLX.where(expanded .> MLXArray(Float(0)), h * expanded, MLXArray(Float(0)))
            let denom = MLX.maximum(MLX.sum(mask, axis: -1, keepDims: true), MLXArray(Float(1e-9)))
            return MLX.sum(masked, axis: 1) / denom
        case .max:
            let mask = (attentionMask ?? MLXArray.ones([h.dim(0), h.dim(1)], type: Int32.self)).asType(.bool)
            let expanded = mask.expandedDimensions(axes: [-1])
            let negInf = MLXArray(-Float.greatestFiniteMagnitude, dtype: .float32)
            let masked = MLX.where(expanded, h, negInf)
            return MLX.max(masked, axis: 1)
        case .last:
            let mask = (attentionMask ?? MLXArray.ones([h.dim(0), h.dim(1)], type: Int32.self)).asType(.int32)
            let counts = MLX.sum(mask, axis: -1)
            let indices = MLX.maximum(counts - MLXArray(Int32(1)), MLXArray(Int32(0))).expandedDimensions(axes: [1, 2])
            return MLX.squeezed(MLX.takeAlong(h, indices, axis: 1), axis: 1)
        }
    }

    public func predictMaskedLogits(
        _ inputIds: MLXArray,
        attentionMask: MLXArray? = nil,
        positionIds: MLXArray? = nil
    ) throws(BasaltError) -> MLXArray {
        guard let head, let decoder else {
            throw .invalidRequestStructure(details: "ModernBERT checkpoint was loaded without a masked language modeling head")
        }
        let hidden = forward(inputIds, attentionMask: attentionMask, positionIds: positionIds)
        return decoder(head(hidden), embeddings: embeddings.tokEmbeddings)
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        ModernBERTSanitizer.sanitize(weights, includeMLMHead: includeMLMHead, tiedDecoder: tiedDecoder)
    }

    public func sanitize(weights: [String: MLXArray], metadata: [String: String]) -> [String: MLXArray] {
        ModernBERTSanitizer.sanitize(weights, includeMLMHead: includeMLMHead, tiedDecoder: tiedDecoder)
    }
}
