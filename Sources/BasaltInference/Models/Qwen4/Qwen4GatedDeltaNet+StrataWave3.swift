import Foundation
import MLX
import MLXLMCommon
import MLXNN

package struct Qwen4GDNVerifyWindow {
    var baseSlots: [MLXArray?]
    let baseOffset: Int
    var steps: Int
    let inputs: Qwen4GDNDecodeInputs
    let geometry: Qwen4GDNGeometry
}

extension Qwen4GDNCache {
    func trimVerifyWindow(_ n: Int) -> Int? {
        guard n > 0, let win = verifyWindow, n <= win.steps else { return nil }
        let keep = win.steps - n
        if keep == 0 {
            for idx in 0 ..< min(4, win.baseSlots.count) {
                self[idx] = win.baseSlots[idx]
            }
            offset = win.baseOffset
            verifyWindow = nil
            pleHistory.trim(n)
            loopPhaseTracker?.rewind(to: offset)
            return n
        }
        guard let committed = Qwen4GDNMetalKernel.multiStep(
            win.inputs,
            geometry: win.geometry,
            commitMode: .commitPrefix(keep)
        ) else {
            return nil
        }
        self[0] = committed.nextConvState
        self[1] = committed.nextRecState
        offset = win.baseOffset + keep
        verifyWindow = Qwen4GDNVerifyWindow(
            baseSlots: win.baseSlots,
            baseOffset: win.baseOffset,
            steps: keep,
            inputs: win.inputs,
            geometry: win.geometry
        )
        pleHistory.trim(n)
        loopPhaseTracker?.rewind(to: offset)
        return n
    }
}

extension Qwen4GatedDeltaNet {
    func forwardStepStandard(
        _ x: MLXArray,
        cache: (any KVCache)?,
        effectiveMask: MLXArray?,
        allowKernel: Bool,
        layerIdx: Int,
        probe: (any ForwardProbe)?
    ) -> MLXArray {
        let (b, s, dtype) = (x.dim(0), x.dim(1), x.dtype)
        let arraysCache = cache as? ArraysCache
        let gdnCache = cache as? Qwen4GDNCache
        var (qkv, z, aIn, betaIn) = projectInputs(x, batch: b, steps: s)
        if s == 1, effectiveMask == nil, allowKernel,
           let fused = tryFusedDecodeStep(
               qkv: qkv, z: z, a: aIn, b: betaIn,
               gdnCache: gdnCache, arraysCache: arraysCache
           ) {
            return finishOutput(fused, batch: b, steps: s, layerIdx: layerIdx, probe: probe)
        }
        if let effectiveMask {
            qkv = MLX.where(effectiveMask[.ellipsis, .newAxis], qkv, 0)
        }
        let convState = gdnCache?[0] ?? arraysCache?[0]
        let (qNorm, kNorm, v, newConvState) = computeConvAndQKV(
            qkv: qkv, convState: convState, batch: b, seqLen: s, dtype: dtype
        )
        if s == 1, effectiveMask == nil, allowKernel,
           let upd = Qwen4GDNUzuKernels.deltaNetUpdate(Qwen4GDNUpdateInputs(
               q: qNorm, k: kNorm, v: v, z: z, a: aIn, b: betaIn,
               aLog: aLog, dtBias: dtBias, normWeight: norm.weight,
               state: gdnCache?[1] ?? arraysCache?[1], eps: norm.eps, useSigmoid: norm.useSigmoid
           ))
        {
            storeCacheState(
                convState: newConvState, recState: upd.nextState, steps: s,
                gdnCache: gdnCache, arraysCache: arraysCache
            )
            return finishOutput(upd.gated, batch: b, steps: s, layerIdx: layerIdx, probe: probe)
        }
        let chunkedInputs = Qwen4GDNChunkedInputs(
            q: qNorm, k: kNorm, v: v, a: aIn, b: betaIn, aLog: aLog, dtBias: dtBias,
            state: gdnCache?[1] ?? arraysCache?[1]
        )
        let (y, newRecState) = runGDNRecurrence(
            chunkedInputs, mask: effectiveMask, allowKernel: allowKernel, steps: s
        )
        storeCacheState(
            convState: newConvState, recState: newRecState, steps: s,
            gdnCache: gdnCache, arraysCache: arraysCache
        )
        let gated = norm(y, gate: z)
        return finishOutput(gated, batch: b, steps: s, layerIdx: layerIdx, probe: probe)
    }

    var supportsFusedConvKernel: Bool {
        conv1d.bias == nil && conv1d.groups == convDim
            && conv1d.padding == 0 && conv1d.stride == 1 && conv1d.dilation == 1
    }

    func forwardVerifyLoopFallback(
        _ x: MLXArray,
        gdnCache: Qwen4GDNCache,
        useKernel: Bool?,
        layerIdx: Int,
        probe: (any ForwardProbe)?
    ) -> MLXArray {
        let steps = x.dim(1)
        gdnCache.resetCheckpoints(savingCurrent: true)
        var pieces: [MLXArray] = []
        pieces.reserveCapacity(steps)
        for idx in 0 ..< steps {
            let slice = x[0..., idx ..< (idx + 1), 0...]
            pieces.append(forwardStep(slice, cache: gdnCache, mask: nil, useKernel: useKernel, layerIdx: layerIdx, probe: probe))
            gdnCache.pushCheckpoint()
        }
        return concatenated(pieces, axis: 1)
    }

    func forwardVerifyWindow(
        _ x: MLXArray,
        gdnCache: Qwen4GDNCache,
        useKernel: Bool?,
        layerIdx: Int,
        probe: (any ForwardProbe)?
    ) -> MLXArray? {
        guard !training, useKernel != false, probe == nil, supportsFusedConvKernel else { return nil }
        let (b, steps) = (x.dim(0), x.dim(1))
        let baseSlots = [gdnCache[0], gdnCache[1], gdnCache[2], gdnCache[3]]
        let baseOffset = gdnCache.offset
        let (qkv, z, aIn, betaIn) = projectInputs(x, batch: b, steps: steps)
        let inputs = Qwen4GDNDecodeInputs(
            qkv: qkv, z: z, a: aIn, b: betaIn,
            convWeight: conv1d.weight, aLog: aLog, dtBias: dtBias, normWeight: norm.weight,
            priorConv: gdnCache[0], recState: gdnCache[1],
            eps: norm.eps, useSigmoid: norm.useSigmoid
        )
        guard let result = Qwen4GDNMetalKernel.multiStep(inputs, geometry: gdnGeometry, commitMode: .commitAll) else {
            return nil
        }
        gdnCache.resetCheckpoints(savingCurrent: true)
        gdnCache[0] = result.nextConvState
        gdnCache[1] = result.nextRecState
        gdnCache.advance(steps)
        gdnCache.verifyWindow = Qwen4GDNVerifyWindow(
            baseSlots: baseSlots, baseOffset: baseOffset, steps: steps, inputs: inputs, geometry: gdnGeometry
        )
        return finishOutput(result.gated, batch: b, steps: steps, layerIdx: layerIdx, probe: nil)
    }

    func forwardBatchedStep(
        _ x: MLXArray,
        batchCache: BatchQwen4GDNCache
    ) -> MLXArray? {
        guard supportsFusedConvKernel else { return nil }
        let b = x.dim(0)
        let slots = batchCache.core.activeSlots.isEmpty ? Array(0 ..< b) : batchCache.core.activeSlots
        guard slots.count == b else { return nil }
        let (qkv, z, aIn, betaIn) = projectInputs(x, batch: b, steps: 1)
        let inputs = Qwen4GDNDecodeInputs(
            qkv: qkv, z: z, a: aIn, b: betaIn,
            convWeight: conv1d.weight, aLog: aLog, dtBias: dtBias, normWeight: norm.weight,
            priorConv: nil, recState: nil, eps: norm.eps, useSigmoid: norm.useSigmoid
        )
        guard let result = Qwen4GDNMetalKernel.batchedStep(
            inputs,
            geometry: gdnGeometry,
            convPool: batchCache.convPool,
            recPool: batchCache.recPool,
            slotTable: batchCache.slotTableArray(for: slots)
        ) else { return nil }
        batchCache.commitStep(slots: slots, nextConvRows: result.nextConvState, nextRecRows: result.nextRecState)
        return result.gated
    }
}

extension Qwen4GatedDeltaNet {
    func forwardPrefillFused(
        _ x: MLXArray,
        gdnCache: Qwen4GDNCache?,
        arraysCache: ArraysCache?
    ) -> MLXArray? {
        guard supportsFusedConvKernel else { return nil }
        let (b, s) = (x.dim(0), x.dim(1))
        let fusedInputs: Qwen4GDNFusedPrefillInputs
        if let packed = projectPackedPrefill(x) {
            let stride = packed.dim(2)
            fusedInputs = Qwen4GDNFusedPrefillInputs(
                qkv: packed, z: packed, a: packed, b: packed, packedStride: stride,
                convWeight: conv1d.weight, aLog: aLog, dtBias: dtBias, normWeight: norm.weight,
                priorConv: gdnCache?[0] ?? arraysCache?[0], recState: gdnCache?[1] ?? arraysCache?[1],
                eps: norm.eps, useSigmoid: norm.useSigmoid
            )
        } else {
            let (qkv, z, aIn, betaIn) = projectInputs(x, batch: b, steps: s)
            fusedInputs = Qwen4GDNFusedPrefillInputs(
                qkv: qkv, z: z, a: aIn, b: betaIn, packedStride: 0,
                convWeight: conv1d.weight, aLog: aLog, dtBias: dtBias, normWeight: norm.weight,
                priorConv: gdnCache?[0] ?? arraysCache?[0], recState: gdnCache?[1] ?? arraysCache?[1],
                eps: norm.eps, useSigmoid: norm.useSigmoid
            )
        }
        let res = (s <= 64)
            ? Qwen4GDNUzuKernels.scanFusedNorm(fusedInputs, geometry: gdnGeometry)
            : Qwen4GDNUzuKernels.chunkedPrefillGC32(fusedInputs, geometry: gdnGeometry)
        guard let res else { return nil }
        storeCacheState(
            convState: res.nextConvState, recState: res.nextRecState,
            steps: s, gdnCache: gdnCache, arraysCache: arraysCache
        )
        return res.gated
    }

    private func projectPackedPrefill(_ x: MLXArray) -> MLXArray? {
        guard type(of: inProjQKV) == Linear.self,
              type(of: inProjZ) == Linear.self,
              type(of: inProjA) == Linear.self,
              type(of: inProjB) == Linear.self,
              inProjQKV.bias == nil, inProjZ.bias == nil, inProjA.bias == nil, inProjB.bias == nil
        else { return nil }
        let w = concatenated([inProjQKV.weight, inProjZ.weight, inProjA.weight, inProjB.weight], axis: 0)
        return matmul(x, w.T)
    }
}
