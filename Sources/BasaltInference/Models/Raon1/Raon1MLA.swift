import Foundation
import MLX
import MLXLMCommon
import MLXNN

package final class Raon1MLA: Module {
    package let numHeads: Int
    package let qkNopeHeadDim: Int
    package let qkRopeHeadDim: Int
    package let vHeadDim: Int
    package let kvLoraRank: Int
    package let scale: Float
    package var useFusedDecodeKernel: Bool = true

    @ModuleInfo(key: "q_a_proj") package var qAProj: Linear
    @ModuleInfo(key: "q_a_layernorm") package var qALayerNorm: RMSNorm
    @ModuleInfo(key: "q_b_proj") package var qBProj: Linear
    @ModuleInfo(key: "kv_a_proj_with_mqa") package var kvAProjWithMqa: Linear
    @ModuleInfo(key: "kv_a_layernorm") package var kvALayerNorm: RMSNorm
    @ModuleInfo(key: "embed_q") package var embedQ: Module
    @ModuleInfo(key: "unembed_out") package var unembedOut: Module
    @ModuleInfo(key: "g_proj") package var gProj: Linear?
    @ModuleInfo(key: "o_proj") package var oProj: Linear

    package init(_ config: Raon1Configuration) {
        self.numHeads = config.numAttentionHeads
        self.qkNopeHeadDim = config.qkNopeHeadDim
        self.qkRopeHeadDim = config.qkRopeHeadDim
        self.vHeadDim = config.vHeadDim
        self.kvLoraRank = config.kvLoraRank
        self.scale = pow(Float(config.qkNopeHeadDim + config.qkRopeHeadDim), -0.5)

        let hidden = config.hiddenSize
        self._qAProj.wrappedValue = Linear(hidden, config.qLoraRank, bias: false)
        self._qALayerNorm.wrappedValue = RMSNorm(dimensions: config.qLoraRank, eps: config.mlaLatentNormEps)
        self._qBProj.wrappedValue = Linear(config.qLoraRank, numHeads * config.qkHeadDim, bias: false)
        self._kvAProjWithMqa.wrappedValue = Linear(hidden, kvLoraRank + qkRopeHeadDim, bias: false)
        self._kvALayerNorm.wrappedValue = RMSNorm(dimensions: kvLoraRank, eps: config.mlaLatentNormEps)
        self._embedQ.wrappedValue = Raon1MultiLinear(
            inputDims: qkNopeHeadDim,
            outputDims: kvLoraRank,
            numHeads: numHeads
        )
        self._unembedOut.wrappedValue = Raon1MultiLinear(
            inputDims: kvLoraRank,
            outputDims: vHeadDim,
            numHeads: numHeads
        )
        self._gProj.wrappedValue = config.mlaUseOutputGate
            ? Linear(hidden, numHeads * vHeadDim, bias: false)
            : nil
        self._oProj.wrappedValue = Linear(numHeads * vHeadDim, hidden, bias: false)
        super.init()
    }

    package func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode = .none,
        cache: KVCache? = nil
    ) -> MLXArray {
        let p = projectQueryAndKV(x)
        let out: MLXArray
        if let qCache = cache as? QuantizedKVCacheProtocol {
            out = attendQuantized(p, cache: qCache, mask: mask)
        } else {
            out = attendStandard(p, cache: cache, mask: mask)
        }
        return finalizeOutput(out, gate: p.gate, batch: p.batch, length: p.length)
    }

    private func projectQueryAndKV(_ x: MLXArray) -> Raon1MLAProjection {
        let batch = x.dim(0)
        let length = x.dim(1)
        let qa = qAProj(x)
        let q = qBProj(qALayerNorm(qa))
            .reshaped(batch, length, numHeads, qkNopeHeadDim + qkRopeHeadDim)
            .transposed(0, 2, 1, 3)
        let qParts = split(q, indices: [qkNopeHeadDim], axis: -1)
        let kva = kvAProjWithMqa(x)
        let kvParts = split(kva, indices: [kvLoraRank], axis: -1)
        let latent = kvALayerNorm(kvParts[0]).expandedDimensions(axis: 1)
        let extra = kvParts[1].expandedDimensions(axis: 1)
        let gate = gProj.map { $0(x) }
        return Raon1MLAProjection(
            qNope: qParts[0],
            qExtra: qParts[1],
            latent: latent,
            extra: extra,
            gate: gate,
            batch: batch,
            length: length
        )
    }
}

private struct Raon1MLAProjection {
    let qNope: MLXArray
    let qExtra: MLXArray
    let latent: MLXArray
    let extra: MLXArray
    let gate: MLXArray?
    let batch: Int
    let length: Int
}

extension Raon1MLA {
    private func attendStandard(
        _ p: Raon1MLAProjection,
        cache: KVCache?,
        mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> MLXArray {
        var latent = p.latent
        var extra = p.extra
        if let cache {
            (latent, extra) = cache.update(keys: latent, values: extra)
        }
        let keyLength = latent.dim(2)
        if p.length == 1 && (cache == nil || keyLength == 1) {
            let latentHead = broadcast(latent, to: [p.batch, numHeads, 1, kvLoraRank])
            return Raon1MLAAbsorption.project(unembedOut, latentHead)
        }
        if p.length == 1 && !training && useFusedDecodeKernel && Self.maskIsNoneOrCausal(mask) {
            let qAbs = Raon1MLAAbsorption.project(embedQ, p.qNope)
            if Raon1MLAKernel.canUseKernel(qAbs: qAbs, qExtra: p.qExtra, latent: latent, extra: extra) {
                let latentOut = Raon1MLAKernel.run(qAbs: qAbs, qExtra: p.qExtra, latent: latent, extra: extra, scale: scale)
                return Raon1MLAAbsorption.project(unembedOut, latentOut)
            }
        }
        let rawPe = matmul(p.qExtra * scale, extra.swappedAxes(-1, -2))
        let peScores = Self.applyMask(rawPe, mask: mask, queryLength: p.length, keyLength: keyLength)
        if p.length == 1 {
            let qAbs = Raon1MLAAbsorption.project(embedQ, p.qNope)
            let latentOut = MLXFast.scaledDotProductAttention(
                queries: qAbs, keys: latent, values: latent, scale: scale, mask: .array(peScores)
            )
            return Raon1MLAAbsorption.project(unembedOut, latentOut)
        }
        let key = Raon1MLAAbsorption.project(embedQ, latent, transpose: false)
        let value = Raon1MLAAbsorption.project(unembedOut, latent)
        return MLXFast.scaledDotProductAttention(
            queries: p.qNope, keys: key, values: value, scale: scale, mask: .array(peScores)
        )
    }

    private func attendQuantized(
        _ p: Raon1MLAProjection,
        cache: QuantizedKVCacheProtocol,
        mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> MLXArray {
        let (qLatent, qExtraCache) = cache.updateQuantized(keys: p.latent, values: p.extra)
        let keyLength = qExtraCache.0.dim(2)
        if p.length == 1 && keyLength == 1 {
            let deqLatent = dequantizeLatent(qLatent, cache: cache, dtype: p.qNope.dtype)
            let latentHead = broadcast(deqLatent, to: [p.batch, numHeads, 1, kvLoraRank])
            return Raon1MLAAbsorption.project(unembedOut, latentHead)
        }
        let rawPe = quantizedMM(
            p.qExtra * scale, qExtraCache.0, scales: qExtraCache.1, biases: qExtraCache.2,
            transpose: true, groupSize: cache.groupSize, bits: cache.bits, mode: cache.mode
        )
        let peScores = Self.applyMask(rawPe, mask: mask, queryLength: p.length, keyLength: keyLength)
        if p.length == 1 {
            let qAbs = Raon1MLAAbsorption.project(embedQ, p.qNope)
            var scores = quantizedMM(
                qAbs * scale, qLatent.0, scales: qLatent.1, biases: qLatent.2,
                transpose: true, groupSize: cache.groupSize, bits: cache.bits, mode: cache.mode
            )
            scores = softmax(scores + peScores, axis: -1, precise: true)
            let latentOut = quantizedMM(
                scores, qLatent.0, scales: qLatent.1, biases: qLatent.2,
                transpose: false, groupSize: cache.groupSize, bits: cache.bits, mode: cache.mode
            )
            return Raon1MLAAbsorption.project(unembedOut, latentOut)
        }
        let deqLatent = dequantizeLatent(qLatent, cache: cache, dtype: p.qNope.dtype)
        let key = Raon1MLAAbsorption.project(embedQ, deqLatent, transpose: false)
        let value = Raon1MLAAbsorption.project(unembedOut, deqLatent)
        return MLXFast.scaledDotProductAttention(
            queries: p.qNope, keys: key, values: value, scale: scale, mask: .array(peScores)
        )
    }

    private func dequantizeLatent(
        _ qLatent: (MLXArray, MLXArray, MLXArray?),
        cache: QuantizedKVCacheProtocol,
        dtype: DType
    ) -> MLXArray {
        dequantized(
            qLatent.0, scales: qLatent.1, biases: qLatent.2,
            groupSize: cache.groupSize, bits: cache.bits, mode: cache.mode
        ).asType(dtype)
    }

    private func finalizeOutput(_ out: MLXArray, gate: MLXArray?, batch: Int, length: Int) -> MLXArray {
        var reshaped = out.transposed(0, 2, 1, 3).reshaped(batch, length, -1)
        if let gate {
            reshaped = reshaped * sigmoid(gate)
        }
        return oProj(reshaped)
    }

    private static func applyMask(
        _ peScores: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        queryLength: Int,
        keyLength: Int
    ) -> MLXArray {
        let extraMask: MLXArray?
        switch mask {
        case .none:
            return peScores
        case .causal:
            extraMask = nil
        case .array(let array):
            extraMask = array
        case .arrays(let arrays):
            extraMask = arrays.first
        }
        let withExtra = applyExtraMask(peScores, extraMask: extraMask)
        guard queryLength > 1 else { return withExtra }
        let qOffset = max(0, keyLength - queryLength)
        let qPos = MLXArray(Int32(qOffset) ..< Int32(qOffset + queryLength)).reshaped(1, 1, queryLength, 1)
        let kPos = MLXArray(Int32(0) ..< Int32(keyLength)).reshaped(1, 1, 1, keyLength)
        let causal = kPos .<= qPos
        return MLX.where(causal, withExtra, MLXArray.maskFill(for: peScores.dtype))
    }

    private static func maskIsNoneOrCausal(_ mask: MLXFast.ScaledDotProductAttentionMaskMode) -> Bool {
        switch mask {
        case .none, .causal: true
        case .array, .arrays: false
        }
    }

    private static func applyExtraMask(_ scores: MLXArray, extraMask: MLXArray?) -> MLXArray {
        guard let extraMask else { return scores }
        if extraMask.dtype == .bool {
            return MLX.where(extraMask, scores, MLXArray.maskFill(for: scores.dtype))
        }
        return scores + extraMask.asType(scores.dtype)
    }
}
