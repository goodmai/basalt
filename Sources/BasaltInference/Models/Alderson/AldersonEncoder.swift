import BasaltCore
import Foundation
import MLX
import MLXNN

public final class AldersonHeadDelta: Module {
    @ModuleInfo(key: "fc1") public var fc1: Linear
    @ModuleInfo(key: "fc2") public var fc2: Linear

    public init(_ config: AldersonConfiguration) {
        self._fc1.wrappedValue = Linear(config.hiddenSize, config.headDeltaDim, bias: true)
        self._fc2.wrappedValue = Linear(config.headDeltaDim, 1, bias: true)
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        fc2(MLXNN.silu(fc1(x)))
    }
}

public final class AldersonUpperLayer: Module {
    public let configuration: AldersonConfiguration
    public let scale: Float

    @ModuleInfo(key: "attn_norm") public var attnNorm: RMSNorm
    @ModuleInfo(key: "Wqkv") public var wqkv: Linear
    @ModuleInfo(key: "Wo") public var wo: Linear
    @ModuleInfo(key: "mlp_norm") public var mlpNorm: RMSNorm
    @ModuleInfo(key: "Wi") public var wi: Linear
    @ModuleInfo(key: "mlp_Wo") public var mlpWo: Linear

    public init(_ config: AldersonConfiguration) {
        self.configuration = config
        self.scale = 1.0 / sqrt(Float(config.headDim))
        self._attnNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.normEps)
        self._wqkv.wrappedValue = Linear(config.hiddenSize, 3 * config.hiddenSize, bias: false)
        self._wo.wrappedValue = Linear(config.hiddenSize, config.hiddenSize, bias: false)
        self._mlpNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.normEps)
        self._wi.wrappedValue = Linear(config.hiddenSize, 2 * config.intermediateSize, bias: false)
        self._mlpWo.wrappedValue = Linear(config.intermediateSize, config.hiddenSize, bias: false)
    }

    public func callAsFunction(
        _ x: MLXArray,
        positions: MLXArray,
        mask: MLXArray
    ) -> (x2: MLXArray, mlpOut: MLXArray) {
        let an = attnNorm(x)
        let attnOut = AldersonEncoder.multiHeadAttention(
            an, wqkv: wqkv, positions: positions, mask: mask, config: configuration, scale: scale)
        let x2 = x + wo(attnOut)
        let mn = mlpNorm(x2)
        let parts = split(wi(mn), parts: 2, axis: -1)
        let mo = mlpWo(MLXNN.geluApproximate(parts[0]) * parts[1])
        return (x2, mo)
    }
}

public final class AldersonEncoder: Module {
    public let configuration: AldersonConfiguration
    public let scale: Float

    @ModuleInfo(key: "emb") public var emb: Embedding
    @ModuleInfo(key: "l0_Wqkv") public var l0Wqkv: Linear
    @ModuleInfo(key: "l0_Wo") public var l0Wo: Linear
    @ModuleInfo(key: "l0_mlp_norm") public var l0MlpNorm: RMSNorm
    @ModuleInfo(key: "l0_Wi") public var l0Wi: Linear
    @ModuleInfo(key: "l0_mlp_Wo") public var l0MlpWo: Linear
    @ModuleInfo(key: "span_score_h") public var spanScoreH: Linear
    @ModuleInfo(key: "span_score_a") public var spanScoreA: Linear
    @ParameterInfo(key: "max_mix") public var maxMix: MLXArray
    @ModuleInfo(key: "upper") public var upper: [AldersonUpperLayer]
    @ModuleInfo(key: "final_norm") public var finalNorm: RMSNorm
    @ParameterInfo(key: "layer_fuse_weights") public var layerFuseWeights: MLXArray
    @ModuleInfo(key: "attn_u") public var attnU: Linear
    @ModuleInfo(key: "attn_v") public var attnV: Linear
    @ModuleInfo(key: "pool_proj") public var poolProj: Linear
    @ModuleInfo(key: "norm") public var norm: LayerNorm
    @ModuleInfo(key: "binary_head") public var binaryHead: Linear
    @ModuleInfo(key: "head_delta") public var headDelta: AldersonHeadDelta

    public init(_ config: AldersonConfiguration) {
        self.configuration = config
        self.scale = 1.0 / sqrt(Float(config.headDim))
        self._emb.wrappedValue = Embedding(embeddingCount: config.vocabSize, dimensions: config.hiddenSize)
        self._l0Wqkv.wrappedValue = Linear(config.hiddenSize, 3 * config.hiddenSize, bias: false)
        self._l0Wo.wrappedValue = Linear(config.hiddenSize, config.hiddenSize, bias: false)
        self._l0MlpNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.normEps)
        self._l0Wi.wrappedValue = Linear(config.hiddenSize, 2 * config.intermediateSize, bias: false)
        self._l0MlpWo.wrappedValue = Linear(config.intermediateSize, config.hiddenSize, bias: false)
        self._spanScoreH.wrappedValue = Linear(config.hiddenSize, 1, bias: true)
        self._spanScoreA.wrappedValue = Linear(config.hiddenSize, 1, bias: false)
        self._maxMix.wrappedValue = MLXArray.zeros([1, 1, config.hiddenSize], dtype: .float32)
        self._upper.wrappedValue = (0 ..< config.numUpperLayers).map { _ in AldersonUpperLayer(config) }
        self._finalNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.normEps)
        self._layerFuseWeights.wrappedValue = MLXArray.zeros([3], dtype: .float32)
        self._attnU.wrappedValue = Linear(config.hiddenSize, config.attnPoolDim, bias: true)
        self._attnV.wrappedValue = Linear(config.attnPoolDim, 1, bias: true)
        self._poolProj.wrappedValue = Linear(3 * config.hiddenSize, config.hiddenSize, bias: true)
        self._norm.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: config.normEps, affine: true, bias: true)
        self._binaryHead.wrappedValue = Linear(config.hiddenSize, 1, bias: true)
        self._headDelta.wrappedValue = AldersonHeadDelta(config)
    }

    public func callAsFunction(
        inputIds: MLXArray,
        attentionMask: MLXArray? = nil
    ) -> (eventEmb: MLXArray, baseLogit: MLXArray) {
        let ids = inputIds.ndim == 1 ? inputIds.expandedDimensions(axis: 0) : inputIds
        let rawMask = attentionMask.map { $0.ndim == 1 ? $0.expandedDimensions(axis: 0) : $0 }
            ?? MLXArray.ones(ids.shape, dtype: .float32)
        let (hPad, maskPad) = padToSpanStride(emb(ids).asType(.float32), mask: rawMask.asType(.float32))
        let (hU0, spanMask) = runLayer0AndPool(h: hPad, mask: maskPad)
        let l0MlpOut = runLayer0MLP(hU0)
        let fused = runUpperLayersAndFuse(hU0: hU0, l0MlpOut: l0MlpOut, spanMask: spanMask)
        let eventEmb = triplePoolAndNorm(fused, spanMask: spanMask)
        let baseLogit = binaryHead(eventEmb).squeezed(axis: -1) + headDelta(eventEmb).squeezed(axis: -1)
        return (eventEmb, baseLogit)
    }
}

extension AldersonEncoder {
    private func padToSpanStride(_ h: MLXArray, mask: MLXArray) -> (MLXArray, MLXArray) {
        let stride = configuration.spanStride
        let batch = h.dim(0)
        let seqLen = h.dim(1)
        let rem = seqLen % stride
        let pad = seqLen == 0 ? stride : (rem == 0 ? 0 : stride - rem)
        guard pad > 0 else { return (h, mask) }
        let hZeros = MLXArray.zeros([batch, pad, configuration.hiddenSize], dtype: .float32)
        let mZeros = MLXArray.zeros([batch, pad], dtype: .float32)
        return (concatenated([h, hZeros], axis: 1), concatenated([mask, mZeros], axis: 1))
    }

    private func runLayer0AndPool(h: MLXArray, mask: MLXArray) -> (MLXArray, MLXArray) {
        let batch = h.dim(0)
        let lc = h.dim(1)
        let stride = configuration.spanStride
        let spans = lc / stride
        let pos0 = MLXArray(0 ..< lc).asType(.float32)
        let l0Attn = Self.multiHeadAttention(
            h, wqkv: l0Wqkv, positions: pos0, mask: mask, config: configuration, scale: scale)
        let negMask = Float(-10_000.0) * (Float(1.0) - mask)
        let sal = (spanScoreH(h) + spanScoreA(l0Attn)).squeezed(axis: -1) + negMask
        let sw = softmax(sal.reshaped(batch, spans, stride), axis: -1).expandedDimensions(axis: -1)
        let hW = h.reshaped(batch, spans, stride, configuration.hiddenSize)
        let aW = l0Attn.reshaped(batch, spans, stride, configuration.hiddenSize)
        let mW = mask.reshaped(batch, spans, stride)
        let hAttn = (sw * hW).sum(axis: 2)
        let aAttn = (sw * aW).sum(axis: 2)
        let negMW = (Float(-10_000.0) * (Float(1.0) - mW)).expandedDimensions(axis: -1)
        let hMax = (hW + negMW).max(axis: 2)
        let hBase = hAttn + maxMix.asType(.float32) * (hMax - hAttn)
        let spanMask = (mW.max(axis: 2) .> Float(0.5)).asType(.float32)
        let hU0 = (hBase + l0Wo(aAttn)) * spanMask.expandedDimensions(axis: -1)
        return (hU0, spanMask)
    }

    private func runLayer0MLP(_ hU0: MLXArray) -> MLXArray {
        let mn = l0MlpNorm(hU0)
        let parts = split(l0Wi(mn), parts: 2, axis: -1)
        return l0MlpWo(MLXNN.geluApproximate(parts[0]) * parts[1])
    }

    private func runUpperLayersAndFuse(hU0: MLXArray, l0MlpOut: MLXArray, spanMask: MLXArray) -> MLXArray {
        let spans = hU0.dim(1)
        let posU = (MLXArray(0 ..< spans).asType(.float32)) * Float(configuration.spanStride)
        var prevX = hU0
        var prevMo = l0MlpOut
        var uxList: [MLXArray] = []
        uxList.reserveCapacity(upper.count)
        for layer in upper {
            let ux = prevX + prevMo
            uxList.append(ux)
            let res = layer(ux, positions: posU, mask: spanMask)
            prevX = res.x2
            prevMo = res.mlpOut
        }
        let hLast = finalNorm(prevX + prevMo)
        let lw = softmax(layerFuseWeights.asType(.float32), axis: -1)
        if uxList.count >= 2 {
            let a = uxList[uxList.count - 2]
            let b = uxList[uxList.count - 1]
            return lw[0] * a + lw[1] * b + lw[2] * hLast
        }
        let only = uxList.first ?? hU0
        return lw[0] * only + lw[1] * only + lw[2] * hLast
    }

    private func triplePoolAndNorm(_ hf: MLXArray, spanMask: MLXArray) -> MLXArray {
        let sm3 = spanMask.expandedDimensions(axis: -1)
        let smSum = sm3.sum(axis: 1)
        let meanP = (hf * sm3).sum(axis: 1) / maximum(smSum, Float(1.0))
        let negSM = Float(-10_000.0) * (Float(1.0) - sm3)
        let maxRaw = (hf + negSM).max(axis: 1)
        let maxP = which(smSum .> Float(0.0), maxRaw, MLXArray.zeros(maxRaw.shape, dtype: .float32))
        let au = tanh(attnU(hf))
        let av = attnV(au) + negSM
        let aw = softmax(av, axis: 1)
        let attnP = (aw * hf).sum(axis: 1)
        let cat = concatenated([meanP, maxP, attnP], axis: -1)
        let pooled = MLXNN.geluApproximate(poolProj(cat)) + meanP
        return norm(pooled)
    }

    static func multiHeadAttention(
        _ x: MLXArray,
        wqkv: Linear,
        positions: MLXArray,
        mask: MLXArray,
        config: AldersonConfiguration,
        scale: Float
    ) -> MLXArray {
        let batch = x.dim(0)
        let seqLen = x.dim(1)
        let numHeads = config.numAttentionHeads
        let headDim = config.headDim
        let qkv = split(wqkv(x), parts: 3, axis: -1)
        let qRaw = qkv[0].reshaped(batch, seqLen, numHeads, headDim).transposed(0, 2, 1, 3)
        let kRaw = qkv[1].reshaped(batch, seqLen, numHeads, headDim).transposed(0, 2, 1, 3)
        let v = qkv[2].reshaped(batch, seqLen, numHeads, headDim).transposed(0, 2, 1, 3)
        let (q, k) = applyRoPE(q: qRaw, k: kRaw, positions: positions, headDim: headDim, theta: config.ropeTheta)
        let addMask = ((Float(1.0) - mask) * Float(-1e9))
            .expandedDimensions(axis: 1)
            .expandedDimensions(axis: 1)
        let attn = MLXFast.scaledDotProductAttention(
            queries: q, keys: k, values: v, scale: scale, mask: .array(addMask))
        return attn.transposed(0, 2, 1, 3).reshaped(batch, seqLen, numHeads * headDim)
    }

    private static func applyRoPE(
        q: MLXArray,
        k: MLXArray,
        positions: MLXArray,
        headDim: Int,
        theta: Float
    ) -> (MLXArray, MLXArray) {
        let half = headDim / 2
        let exponents = (MLXArray(0 ..< half).asType(.float32) * Float(2.0)) / Float(headDim)
        let invFreq = pow(MLXArray(theta), -exponents)
        let angles = positions.expandedDimensions(axis: -1) * invFreq.expandedDimensions(axis: 0)
        let full = concatenated([angles, angles], axis: -1)
        let cos = MLX.cos(full).expandedDimensions(axis: 0).expandedDimensions(axis: 0)
        let sin = MLX.sin(full).expandedDimensions(axis: 0).expandedDimensions(axis: 0)
        let qRot = concatenated([-q[.ellipsis, half...], q[.ellipsis, ..<half]], axis: -1)
        let kRot = concatenated([-k[.ellipsis, half...], k[.ellipsis, ..<half]], axis: -1)
        return (q * cos + qRot * sin, k * cos + kRot * sin)
    }
}
