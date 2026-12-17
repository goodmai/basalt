import Foundation
import MLX
import MLXLMCommon
import MLXNN

final class DFlashResidualProbe: ForwardProbe {
    private(set) var lastResidual: MLXArray?

    func residual(layer _: Int, _ hidden: MLXArray) -> MLXArray {
        lastResidual = hidden
        return hidden
    }

    func attentionWeights(layer _: Int, _: MLXArray) {}
    func wantsAttention(layer _: Int) -> Bool { false }
    func headMask(layer _: Int) -> MLXArray? { nil }
    func routerLogits(layer _: Int, _: MLXArray) {}
    func expertMask(layer _: Int) -> MLXArray? { nil }
}

public struct LanguageModelDFlashTarget: DFlashTargetModel {
    public let model: any LanguageModel
    public let hiddenSize: Int

    public init(_ model: any LanguageModel, hiddenSize: Int) {
        self.model = model
        self.hiddenSize = max(1, hiddenSize)
    }

    public func newCache() throws -> [any KVCache] { try model.newCache(parameters: nil) }

    public func forwardWithHidden(tokens: MLXArray, cache: [any KVCache]?) -> (logits: MLXArray, hiddenStates: MLXArray) {
        let probe = DFlashResidualProbe()
        let output = withForwardProbe(probe) { model(LMInput.Text(tokens: tokens), cache: cache, state: nil) }
        if let residual = probe.lastResidual {
            return (output.logits, residual)
        }
        return (output.logits, MLXArray.zeros([tokens.dim(0), tokens.dim(-1), hiddenSize], type: Float.self))
    }

    public func trimCache(_ cache: [any KVCache], count: Int) {
        guard count > 0 else { return }
        _ = trimPromptCache(cache, numTokens: count)
    }
}

extension DFlashAttention {
    struct BlockMaskSpec {
        let blockLen: Int
        let ctxLen: Int
        let queryOffset: Int
        let floorPos: Int
        let window: Int
        let causalWithinBlock: Bool
        let dtype: DType
    }

    static func blockAttentionMask(_ spec: BlockMaskSpec) -> MLXFast.ScaledDotProductAttentionMaskMode {
        let totalLen = spec.ctxLen + spec.blockLen
        guard totalLen > 0, spec.blockLen > 0 else { return .none }
        let needsWindow = spec.ctxLen > 0 && (spec.window < spec.ctxLen + spec.blockLen || spec.floorPos > 0)
        guard spec.causalWithinBlock || needsWindow else { return .none }
        let s = max(0, spec.queryOffset)
        let lo = max(0, s - spec.ctxLen)
        var allowed = [Bool](repeating: true, count: spec.blockLen * totalLen)
        for row in 0 ..< spec.blockLen {
            for k in 0 ..< totalLen {
                let ok: Bool
                if k < spec.ctxLen {
                    let absPos = lo + k
                    ok = absPos >= spec.floorPos && absPos > (s + row - spec.window)
                } else if spec.causalWithinBlock {
                    ok = (k - spec.ctxLen) <= row
                } else {
                    ok = true
                }
                allowed[row * totalLen + k] = ok
            }
        }
        if allowed.allSatisfy({ $0 }) { return .none }
        let boolArr = MLXArray(allowed, [1, 1, spec.blockLen, totalLen])
        return .array(MLX.where(boolArr, MLXArray(Float(0), dtype: spec.dtype), MLXArray(-Float.infinity, dtype: spec.dtype)))
    }

    func projectContextKV(
        _ context: MLXArray,
        startPos: Int,
        ringCache: DFlashRingKVCache,
        layerIndex: Int
    ) {
        let count = context.dim(1)
        guard count > 0 else { return }
        let projK = wk(context).reshaped(count, numKVHeads * headDim)
        let projV = wv(context).reshaped(count, numKVHeads, headDim)
        let positions = Array(startPos ..< (startPos + count))
        let kRoped: MLXArray
        if Device.defaultDevice() == .gpu, headDim <= 128, headDim.isMultiple(of: 2) {
            let table = DFlashRingKVCache.ropeTable(positions: positions, headDim: headDim, theta: ropeTheta)
            if let gpuK = DFlash2MetalKernels.normRope(
                DFlash2MetalKernels.NormRopeRequest(
                    input: projK,
                    gamma: kNorm.weight,
                    cosSinTable: table,
                    heads: numKVHeads,
                    headDim: headDim,
                    eps: rmsNormEps
                )
            ) {
                kRoped = gpuK
            } else {
                let rawK = kNorm(projK.reshaped(1, count, numKVHeads, headDim)).transposed(0, 2, 1, 3)
                kRoped = rope(rawK, offset: startPos)[0].transposed(1, 0, 2)
            }
        } else {
            let rawK = kNorm(projK.reshaped(1, count, numKVHeads, headDim)).transposed(0, 2, 1, 3)
            kRoped = rope(rawK, offset: startPos)[0].transposed(1, 0, 2)
        }
        ringCache.writeSlotRows(layer: layerIndex, keys: kRoped, values: projV, startPos: startPos)
    }

    func forwardWithRing(
        _ x: MLXArray,
        ringCache: DFlashRingKVCache,
        layerIndex: Int,
        queryOffset: Int,
        useMetalAttention: Bool = true
    ) -> MLXArray {
        let (batch, blockLen) = (x.dim(0), x.dim(1))
        let rawQ = qNorm(wq(x).reshaped(batch, blockLen, numHeads, headDim)).transposed(0, 2, 1, 3)
        let q = rope(rawQ, offset: max(0, queryOffset))
        let rawKBlk = kNorm(wk(x).reshaped(batch, blockLen, numKVHeads, headDim)).transposed(0, 2, 1, 3)
        let kBlk = rope(rawKBlk, offset: max(0, queryOffset))
        let vBlk = wv(x).reshaped(batch, blockLen, numKVHeads, headDim).transposed(0, 2, 1, 3)
        let (kCtx, vCtx) = ringCache.readWindowedKV(layer: layerIndex, anchorPos: queryOffset)
        if useMetalAttention, batch == 1, blockLen <= 8, headDim <= 128,
           let gpuOut = DFlash2MetalKernels.windowedAttentionDual(
               DFlash2MetalKernels.WindowedAttentionRequest(
                   q: q[0].transposed(1, 0, 2),
                   kCtx: kCtx[0].transposed(1, 0, 2),
                   vCtx: vCtx[0].transposed(1, 0, 2),
                   kBlk: kBlk[0].transposed(1, 0, 2),
                   vBlk: vBlk[0].transposed(1, 0, 2),
                   anchorPos: queryOffset,
                   floorPos: ringCache.floor,
                   window: min(attentionWindow, ringCache.window),
                   causalWithinBlock: causalWithinBlock
               )
           ) {
            return wo(gpuOut.f32.reshaped(1, blockLen, -1).asType(x.dtype))
        }
        let ctxLen = kCtx.dim(2)
        let kAll = ctxLen > 0 ? concatenated([kCtx.asType(kBlk.dtype), kBlk], axis: 2) : kBlk
        let vAll = ctxLen > 0 ? concatenated([vCtx.asType(vBlk.dtype), vBlk], axis: 2) : vBlk
        let maskMode = Self.blockAttentionMask(
            BlockMaskSpec(
                blockLen: blockLen,
                ctxLen: ctxLen,
                queryOffset: queryOffset,
                floorPos: ringCache.floor,
                window: min(attentionWindow, ringCache.window),
                causalWithinBlock: causalWithinBlock,
                dtype: q.dtype
            )
        )
        let attended = MLXFast.scaledDotProductAttention(queries: q, keys: kAll, values: vAll, scale: scale, mask: maskMode)
        return wo(attended.transposed(0, 2, 1, 3).reshaped(batch, blockLen, -1))
    }
}

extension DFlashLayer {
    func forwardAttentionBranch(_ x: MLXArray, context: MLXArray, queryOffset: Int) -> MLXArray {
        let xn = inputLayerNorm(x)
        guard let attentionConv else {
            return x + attention(xn, context: context, queryOffset: queryOffset)
        }
        let dyn = attentionConv.projectDynamicKernels(xn)
        let xc = attentionConv.applyBranch(xn, branch: 0, dyn: dyn)
        let attnOut = attention(xc, context: context, queryOffset: queryOffset)
        return attentionConv.applyBranch(attnOut, branch: 1, dyn: dyn, residual: x)
    }

    func forwardMLPBranch(_ h: MLXArray) -> MLXArray {
        let xn = postAttentionLayerNorm(h)
        guard let mlpConv else {
            return h + mlp(xn)
        }
        let dyn = mlpConv.projectDynamicKernels(xn)
        let xc = mlpConv.applyBranch(xn, branch: 0, dyn: dyn)
        let mlpOut = mlp(xc)
        return mlpConv.applyBranch(mlpOut, branch: 1, dyn: dyn, residual: h)
    }

    func forwardWithRing(
        _ x: MLXArray,
        ringCache: DFlashRingKVCache,
        layerIndex: Int,
        queryOffset: Int,
        useMetalAttention: Bool = true
    ) -> MLXArray {
        let xn = inputLayerNorm(x)
        let h: MLXArray
        if let attentionConv {
            let dyn = attentionConv.projectDynamicKernels(xn)
            let xc = attentionConv.applyBranch(xn, branch: 0, dyn: dyn)
            let attnOut = attention.forwardWithRing(
                xc, ringCache: ringCache, layerIndex: layerIndex, queryOffset: queryOffset, useMetalAttention: useMetalAttention
            )
            h = attentionConv.applyBranch(attnOut, branch: 1, dyn: dyn, residual: x)
        } else {
            h = x + attention.forwardWithRing(
                xn, ringCache: ringCache, layerIndex: layerIndex, queryOffset: queryOffset, useMetalAttention: useMetalAttention
            )
        }
        return forwardMLPBranch(h)
    }
}
