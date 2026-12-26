import Foundation
import MLX
import MLXLMCommon
import MLXNN

extension BailingHybridMLAAttention {
    func embedAbsorbedQuery(_ qNope: MLXArray) -> MLXArray? {
        absorptionCache.embedQuery(qNope) ?? BailingHybridMLAAbsorption.embedQuery(
            qNope, kvBProj: kvBProj, heads: numHeads, nopeDim: qkNopeHeadDim, vDim: vHeadDim
        )
    }

    func unembedAbsorbedOutput(_ latentOut: MLXArray) -> MLXArray? {
        absorptionCache.unembedOutput(latentOut) ?? BailingHybridMLAAbsorption.unembedOutput(
            latentOut, kvBProj: kvBProj, heads: numHeads, nopeDim: qkNopeHeadDim, vDim: vHeadDim
        )
    }

    func attendFusedAbsorbedDecode(
        qAbs: MLXArray,
        qPe: MLXArray,
        latent: MLXArray,
        pe: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> MLXArray? {
        guard !training, qAbs.dim(2) == 1, Self.maskIsNoneOrCausal(mask),
              BasaltMLADecodeKernel.canUse(qAbs: qAbs, qPe: qPe, latent: latent, pe: pe, scale: scale)
        else { return nil }
        let latentOut = BasaltMLADecodeKernel.run(qAbs: qAbs, qPe: qPe, latent: latent, pe: pe, scale: scale)
        return unembedAbsorbedOutput(latentOut)
    }

    package var fusedTraceState: [Module] {
        fusedInProj.traceState + absorptionCache.traceState
    }
}

extension BailingHybridMLAAttention {
    private var fusableInputLinears: [Linear]? {
        let qFirst: Linear? = qAProj ?? qProj
        guard let qFirst else { return nil }
        if let gProj {
            return [qFirst, kvAProjWithMqa, gProj]
        }
        return [qFirst, kvAProjWithMqa]
    }

    package func prepareFusedPacks() {
        if let linears = fusableInputLinears {
            fusedInProj.prepare(linears, training: training)
        }
        absorptionCache.prepare(
            kvBProj: kvBProj, heads: numHeads, nopeDim: qkNopeHeadDim, vDim: vHeadDim, training: training
        )
    }

    package func canCompileDecode(cache: KVCache?) -> Bool {
        guard !training,
              !BailingHybridMoERouterKernel.isDisabled,
              indexer == nil,
              rope != nil,
              qkNopeHeadDim > 0,
              qkRopeHeadDim > 0,
              BailingHybridMLAAbsorption.canAbsorb(kvBProj),
              let cache,
              !(cache is DSALatentKVCache),
              !(cache is QuantizedKVCacheProtocol),
              !(cache is TurboQuantKVCache),
              !(cache is KVCacheAttentionProtocol)
        else { return false }
        return true
    }

    package func prepareDecodeState(_ x: MLXArray, ropeOffset: MLXArray) -> [MLXArray] {
        let batch = x.dim(0)
        let length = x.dim(1)
        let (rawQ, compressed, gateRaw) = projectFusedInputs(x)
        let shapedQ = rawQ.reshaped(batch, length, numHeads, qkHeadDim).transposed(0, 2, 1, 3)
        let qParts = split(shapedQ, indices: [qkNopeHeadDim], axis: -1)
        let offset = RoPEOffset.batch(ropeOffset)
        guard let rope else {
            preconditionFailure("BailingHybridMLAAttention RoPE missing in compiled decode")
        }
        let qPe = applyRotaryPosition(rope, to: qParts[1], offset: offset)
        let kvParts = split(compressed, indices: [kvLoraRank], axis: -1)
        let kvLatent = kvALayerNorm(kvParts[0])
            .reshaped(batch, length, 1, kvLoraRank)
            .transposed(0, 2, 1, 3)
        let kPeRaw = kvParts[1]
            .reshaped(batch, length, 1, qkRopeHeadDim)
            .transposed(0, 2, 1, 3)
        let kPe = applyRotaryPosition(rope, to: kPeRaw, offset: offset)
        guard let qAbs = absorptionCache.embedQuery(qParts[0])
            ?? BailingHybridMLAAbsorption.embedQuery(
                qParts[0], kvBProj: kvBProj, heads: numHeads, nopeDim: qkNopeHeadDim, vDim: vHeadDim
            )
        else {
            preconditionFailure("BailingHybridMLAAttention query absorption failed in compiled decode")
        }
        if let gateRaw {
            return [qAbs, qPe, kvLatent, kPe, gateRaw]
        }
        return [qAbs, qPe, kvLatent, kPe]
    }

    package func finishDecodeOutput(_ latentOut: MLXArray, gateRaw: MLXArray?, dtype: DType) -> MLXArray {
        let batch = latentOut.dim(0)
        let length = latentOut.dim(2)
        guard let attended = absorptionCache.unembedOutput(latentOut)
            ?? BailingHybridMLAAbsorption.unembedOutput(
                latentOut, kvBProj: kvBProj, heads: numHeads, nopeDim: qkNopeHeadDim, vDim: vHeadDim
            )
        else {
            preconditionFailure("BailingHybridMLAAttention output unembed failed in compiled decode")
        }
        var merged = attended.transposed(0, 2, 1, 3)
        if let oNorm {
            merged = oNorm(merged)
        }
        if let gateRaw {
            let gate = sigmoid(gateRaw.asType(.float32)).asType(dtype)
            if gateGranularity == "head_wise" {
                merged = merged * gate.expandedDimensions(axis: -1)
            } else {
                merged = merged * gate.reshaped(batch, length, numHeads, vHeadDim)
            }
        }
        return dense(merged.reshaped(batch, length, -1))
    }

    private func projectFusedInputs(_ x: MLXArray) -> (rawQ: MLXArray, compressedKV: MLXArray, gateRaw: MLXArray?) {
        if let linears = fusableInputLinears,
           let parts = fusedInProj.project(x, linears: linears, training: training)
        {
            let rawQ: MLXArray
            if let qALayerNorm, let qBProj {
                rawQ = qBProj(qALayerNorm(parts[0]))
            } else {
                rawQ = parts[0]
            }
            let gateRaw = gProj != nil ? parts[2] : nil
            return (rawQ, parts[1], gateRaw)
        }
        let rawQ: MLXArray
        if let qAProj, let qALayerNorm, let qBProj {
            rawQ = qBProj(qALayerNorm(qAProj(x)))
        } else if let qProj {
            rawQ = qProj(x)
        } else {
            preconditionFailure("BailingHybridMLAAttention query projection not initialized")
        }
        return (rawQ, kvAProjWithMqa(x), gProj.map { $0(x) })
    }
}
