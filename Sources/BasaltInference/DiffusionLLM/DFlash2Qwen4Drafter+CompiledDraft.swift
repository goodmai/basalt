import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

package final class DFlash2CompiledDraftCache: CompiledTraceInvalidating {
    private var ingestByLen: [Int: ([MLXArray]) -> [MLXArray]] = [:]
    private var draftSegmentsByBlockLen: [Int: [([MLXArray]) -> [MLXArray]]] = [:]

    package init() {}

    package var compiledIngestCount: Int { ingestByLen.count }
    package var compiledDraftBlockCount: Int { draftSegmentsByBlockLen.count }

    package func invalidate() {
        ingestByLen.removeAll()
        draftSegmentsByBlockLen.removeAll()
    }

    func ingestTrace(
        forLength len: Int,
        build: () -> (([MLXArray]) -> [MLXArray])?
    ) -> (([MLXArray]) -> [MLXArray])? {
        if let cached = ingestByLen[len] { return cached }
        guard let built = build() else { return nil }
        ingestByLen[len] = built
        return built
    }

    func draftSegments(
        forBlockLen blockLen: Int,
        build: () -> [([MLXArray]) -> [MLXArray]]?
    ) -> [([MLXArray]) -> [MLXArray]]? {
        if let cached = draftSegmentsByBlockLen[blockLen] { return cached }
        guard let built = build() else { return nil }
        draftSegmentsByBlockLen[blockLen] = built
        return built
    }
}

package struct DFlash2CompiledStepRequest {
    let blockInput: MLXArray
    let ringCache: DFlashRingKVCache
    let queryOffset: Int
    let draftCount: Int
    let useMetalAttention: Bool
}

extension DFlash2DraftModel {
    func ingestContextCompiled(
        auxHidden: MLXArray,
        startPos: Int,
        ringCache: DFlashRingKVCache,
        recordRowLog: Bool
    ) -> Bool {
        guard !training,
              auxHidden.ndim == 3, auxHidden.dim(0) == 1,
              !layers.isEmpty,
              !hasUntracedDraftModules()
        else { return false }
        let count = auxHidden.dim(1)
        guard count >= 1, count <= 16 else { return false }
        guard let trace = compiledDraft.ingestTrace(forLength: count, build: {
            buildCompiledIngestTrace()
        }) else { return false }
        let offsetArr = MLXArray(Int32(max(0, startPos)))
        let outputs = trace([auxHidden, offsetArr])
        guard outputs.count == 1 + layers.count * 2 else { return false }
        if recordRowLog {
            ringCache.writeRowLog(hiddenNormRows: outputs[0][0], startPos: startPos)
        }
        for idx in 0 ..< layers.count {
            ringCache.writeLinearRows(
                layer: idx,
                keys: outputs[1 + idx * 2],
                values: outputs[2 + idx * 2],
                startPos: startPos
            )
        }
        ringCache.advancePosition(to: startPos + count)
        return true
    }

    func encodeDraftHiddenIncrementalCompiled(
        _ req: DFlash2CompiledStepRequest,
        targetIO: some DFlashSharedTargetIO
    ) -> MLXArray? {
        guard !training,
              !config.useDynamicConv,
              req.blockInput.ndim == 2, req.blockInput.dim(0) == 1,
              !layers.isEmpty,
              !hasUntracedDraftModules()
        else { return nil }
        let blockLen = req.blockInput.dim(1)
        guard blockLen >= 2,
              let segments = compiledDraft.draftSegments(forBlockLen: blockLen, build: {
                  buildCompiledDraftSegments()
              }),
              segments.count == layers.count + 1
        else { return nil }
        let hidden0 = targetIO.embedTokens(req.blockInput)
        let offsetArr = MLXArray(Int32(max(0, req.queryOffset)))
        var stepOut = segments[0]([hidden0, offsetArr])
        guard stepOut.count == 4 else { return nil }
        var carry = stepOut[0]
        var q = stepOut[1]
        var kBlk = stepOut[2]
        var vBlk = stepOut[3]
        let masks = sharedMasksForDraftStep(
            blockLen: blockLen, queryOffset: req.queryOffset,
            ringCache: req.ringCache, dtype: q.dtype
        )
        for idx in 0 ..< layers.count {
            let attn = layers[idx].attention
            let mask = attn.isFullAttention ? masks.full : masks.sliding
            let attended = attn.attendWithRing(DFlashAttention.RingAttendInputs(
                q: q, kBlk: kBlk, vBlk: vBlk,
                ringCache: req.ringCache, layerIndex: idx, queryOffset: req.queryOffset,
                outDType: carry.dtype, useMetalAttention: req.useMetalAttention, sharedMask: mask
            ))
            if idx + 1 < layers.count {
                stepOut = segments[idx + 1]([carry, attended, offsetArr])
                guard stepOut.count == 4 else { return nil }
                carry = stepOut[0]
                q = stepOut[1]
                kBlk = stepOut[2]
                vBlk = stepOut[3]
            } else {
                let finalOut = segments[layers.count]([carry, attended])
                guard let normed = finalOut.first else { return nil }
                return normed[0..., 1 ..< (1 + req.draftCount), 0...]
            }
        }
        return nil
    }

    func sharedMasksForDraftStep(
        blockLen: Int,
        queryOffset: Int,
        ringCache: DFlashRingKVCache,
        dtype: DType
    ) -> (sliding: DFlashAttention.CachedAttentionMask, full: DFlashAttention.CachedAttentionMask) {
        let s = max(0, queryOffset)
        let slidingWindow = min(config.attentionWindow, ringCache.window)
        let slidingLo = ringCache.validLowerBound(anchorPos: s)
        let slidingCtxLen = max(0, s - slidingLo)
        let slidingMask = DFlashAttention.blockAttentionMask(DFlashAttention.BlockMaskSpec(
            blockLen: blockLen,
            ctxLen: slidingCtxLen,
            queryOffset: s,
            floorPos: ringCache.floor,
            window: slidingWindow,
            causalWithinBlock: config.causalWithinBlock,
            isFullAttention: false,
            dtype: dtype
        ))
        let firstFullIdx = layers.firstIndex { $0.attention.isFullAttention } ?? -1
        let fullLo = firstFullIdx >= 0
            ? ringCache.lowerBound(layer: firstFullIdx, anchorPos: s)
            : max(0, ringCache.floor)
        let fullCtxLen = max(0, s - fullLo)
        let fullMask = DFlashAttention.blockAttentionMask(DFlashAttention.BlockMaskSpec(
            blockLen: blockLen,
            ctxLen: fullCtxLen,
            queryOffset: s,
            floorPos: ringCache.floor,
            window: slidingWindow,
            causalWithinBlock: config.causalWithinBlock,
            isFullAttention: true,
            dtype: dtype
        ))
        return (
            DFlashAttention.CachedAttentionMask(ctxLen: slidingCtxLen, dtype: dtype, mask: slidingMask),
            DFlashAttention.CachedAttentionMask(ctxLen: fullCtxLen, dtype: dtype, mask: fullMask)
        )
    }
}

private extension DFlash2DraftModel {
    func hasUntracedDraftModules() -> Bool {
        namedModules().contains { $0.1 is UntracedModule }
    }

    func resolvedContextActDType() -> DType {
        (fc as? QuantizedLinear)?.scales.dtype
            ?? (fc.weight.dtype.isFloatingPoint ? fc.weight.dtype : .bfloat16)
    }

    func buildCompiledIngestTrace() -> (([MLXArray]) -> [MLXArray])? {
        var mods: [Module] = [fc, hiddenNorm]
        for layer in layers {
            mods.append(contentsOf: [layer.attention.wk, layer.attention.kNorm, layer.attention.wv])
        }
        let weights = mods.flatMap { $0.innerState() }
        let actDType = resolvedContextActDType()
        return MLX.compile(inputs: [weights]) { [unowned self] args in
            let aux = args[0]
            let offsetArr = args[1]
            let count = aux.dim(1)
            let hNorm = self.hiddenNorm(self.fc(aux.asType(actDType)))
            var out: [MLXArray] = [hNorm]
            out.reserveCapacity(1 + self.layers.count * 2)
            for layer in self.layers {
                let attn = layer.attention
                let rawK = attn.kNorm(
                    attn.wk(hNorm).reshaped(1, count, attn.numKVHeads, attn.headDim)
                ).transposed(0, 2, 1, 3)
                let kRoped = attn.rope(rawK, offset: offsetArr)
                let projV = attn.wv(hNorm).reshaped(1, count, attn.numKVHeads, attn.headDim).transposed(0, 2, 1, 3)
                out.append(kRoped)
                out.append(projV)
            }
            return out
        }
    }

    func buildCompiledDraftSegments() -> [([MLXArray]) -> [MLXArray]]? {
        var segments: [([MLXArray]) -> [MLXArray]] = []
        segments.reserveCapacity(layers.count + 1)
        segments.append(buildPreAttentionSegment(layer: layers[0]))
        for idx in 1 ..< layers.count {
            segments.append(buildMiddleSegment(prevLayer: layers[idx - 1], nextLayer: layers[idx]))
        }
        segments.append(buildFinalPostSegment(lastLayer: layers[layers.count - 1]))
        return segments
    }

    func buildPreAttentionSegment(layer: DFlashLayer) -> ([MLXArray]) -> [MLXArray] {
        let attn = layer.attention
        let weights = [layer.inputLayerNorm, attn.wq, attn.qNorm, attn.wk, attn.kNorm, attn.wv]
            .flatMap { $0.innerState() }
        return MLX.compile(inputs: [weights]) { [unowned layer] args in
            let x = args[0]
            let offsetArr = args[1]
            let (q, kBlk, vBlk) = Self.projectBlockQKV(x: x, layer: layer, offsetArr: offsetArr)
            return [x, q, kBlk, vBlk]
        }
    }

    func buildMiddleSegment(prevLayer: DFlashLayer, nextLayer: DFlashLayer) -> ([MLXArray]) -> [MLXArray] {
        let nextAttn = nextLayer.attention
        let weights: [MLXArray] = [
            prevLayer.attention.wo, prevLayer.postAttentionLayerNorm, prevLayer.mlp,
            nextLayer.inputLayerNorm, nextAttn.wq, nextAttn.qNorm, nextAttn.wk, nextAttn.kNorm, nextAttn.wv,
        ].flatMap { $0.innerState() }
        return MLX.compile(inputs: [weights]) { [unowned prevLayer, unowned nextLayer] args in
            let afterAttn = args[0] + prevLayer.attention.wo(args[1])
            let hNext = afterAttn + prevLayer.mlp(prevLayer.postAttentionLayerNorm(afterAttn))
            let (q, kBlk, vBlk) = Self.projectBlockQKV(x: hNext, layer: nextLayer, offsetArr: args[2])
            return [hNext, q, kBlk, vBlk]
        }
    }

    func buildFinalPostSegment(lastLayer: DFlashLayer) -> ([MLXArray]) -> [MLXArray] {
        let weights: [MLXArray] = [
            lastLayer.attention.wo, lastLayer.postAttentionLayerNorm, lastLayer.mlp, norm,
        ].flatMap { $0.innerState() }
        return MLX.compile(inputs: [weights]) { [unowned self, unowned lastLayer] args in
            let afterAttn = args[0] + lastLayer.attention.wo(args[1])
            let out = afterAttn + lastLayer.mlp(lastLayer.postAttentionLayerNorm(afterAttn))
            return [self.norm(out)]
        }
    }

    static func projectBlockQKV(
        x: MLXArray,
        layer: DFlashLayer,
        offsetArr: MLXArray
    ) -> (q: MLXArray, k: MLXArray, v: MLXArray) {
        let (batch, blockLen) = (x.dim(0), x.dim(1))
        let xn = layer.inputLayerNorm(x)
        let attn = layer.attention
        let rawQ = attn.qNorm(attn.wq(xn).reshaped(batch, blockLen, attn.numHeads, attn.headDim)).transposed(0, 2, 1, 3)
        let q = attn.rope(rawQ, offset: offsetArr)
        let rawK = attn.kNorm(attn.wk(xn).reshaped(batch, blockLen, attn.numKVHeads, attn.headDim)).transposed(0, 2, 1, 3)
        let k = attn.rope(rawK, offset: offsetArr)
        let v = attn.wv(xn).reshaped(batch, blockLen, attn.numKVHeads, attn.headDim).transposed(0, 2, 1, 3)
        return (q, k, v)
    }
}
