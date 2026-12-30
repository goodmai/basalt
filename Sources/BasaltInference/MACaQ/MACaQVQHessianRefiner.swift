import BasaltCore
import Foundation
import MLX

package struct MACaQBlockLDLQOptions: Sendable, Equatable {
    package var blockCols: Int
    package var damp: Float
    package var rowChunkElements: Int

    package init(blockCols: Int = 64, damp: Float = 0.01, rowChunkElements: Int = 33_554_432) {
        self.blockCols = blockCols
        self.damp = damp
        self.rowChunkElements = rowChunkElements
    }

    func chunkRows(rows: Int, columns: Int, entries: Int, topK: Int = 1) -> Int {
        let scoreBudget = 8_388_608
        let count = max(1, entries)
        let candidates = max(1, min(topK, count))
        let tiles = 1 + (count - 1) / 1024
        let weightBudget = tiles > 1 ? min(rowChunkElements, 2_097_152) : rowChunkElements
        let scoreRows = scoreBudget / min(count, 1024)
        let mergeRows = max(scoreBudget / count, scoreBudget / candidates / tiles)
        let dequantRows = scoreBudget / candidates / 4
        return max(1, min(rows, weightBudget / max(1, columns), scoreRows, mergeRows, dequantRows))
    }
}

package enum MACaQVQHessianRefiner {
    package static func hessianLoss(values: MLXArray, target: MLXArray, hessian: MLXArray) -> Float {
        guard values.size > 0, target.size > 0 else { return 0 }
        if hessian.ndim == 2 { return MACaQMath.hessianLoss(values: values, target: target, hessian: hessian) }
        let cols = target.dim(-1)
        let diff = values.asType(.float32) - target.asType(.float32)
        let loss = ((diff * diff) * extractRawNonNegDiag(hessian, cols: cols).reshaped(1, cols)).sum()
        eval(loss)
        return loss.item(Float.self)
    }

    package static func quantizeInitial(
        weight: MLXArray, codebook: MLXArray, groupSize: Int = 64, layout: MACaQVQLayout
    ) throws(BasaltError) -> VectorCodebookV2Weights {
        if layout.isSigned {
            let q = try MACaQSignFactoredVQ.quantizeSign4(weight, codebook: codebook, groupSize: groupSize, layout: layout)
            return VectorCodebookV2Weights(
                codes: q.codes, scales: q.scales, codebook: codebook.asType(.bfloat16),
                groupSize: groupSize, columns: weight.dim(-1), layout: layout)
        }
        return try VectorCodebookV2Codec.quantize(weight, codebook: codebook, groupSize: groupSize, layout: layout)
    }

    package static func dequantizeV2(_ weights: VectorCodebookV2Weights, dtype: DType = .float32) throws(BasaltError) -> MLXArray {
        if weights.layout.isSigned {
            return try MACaQSignFactoredVQ.dequantizeSign4(
                codes: weights.codes, scales: weights.scales, codebook: weights.codebook,
                groupSize: weights.groupSize, layout: weights.layout, dtype: dtype)
        }
        return try VectorCodebookV2Codec.dequantize(weights, dtype: dtype)
    }

    package static func countCodeChanges(old: VectorCodebookV2Weights, new: VectorCodebookV2Weights) throws(BasaltError) -> Int {
        guard old.codes.size > 0, old.codes.shape == new.codes.shape else { return 0 }
        let layout = new.layout
        let diff: MLXArray
        if layout.isSigned {
            let u0 = try unpackSignedParts(old.codes, columns: old.columns, layout: layout, entries: old.codebook.dim(-2))
            let u1 = try unpackSignedParts(new.codes, columns: new.columns, layout: layout, entries: new.codebook.dim(-2))
            diff = ((u0.indices .!= u1.indices) .|| (u0.signMask .!= u1.signMask)).asType(.int32).sum()
        } else {
            let c0 = try VectorCodebookV2Codec.unpack(old.codes, layout: layout, columns: old.columns)
            let c1 = try VectorCodebookV2Codec.unpack(new.codes, layout: layout, columns: new.columns)
            diff = (c0 .!= c1).asType(.int32).sum()
        }
        eval(diff)
        return Int(diff.item(Int32.self))
    }
}

extension MACaQVQHessianRefiner {
    package static func hessianWeightedEM(
        weight: MLXArray, hessian: MLXArray, initial: VectorCodebookV2Weights, steps: Int = 2, allowCodebookRefit: Bool = true
    ) throws(BasaltError) -> VectorCodebookV2Weights {
        guard steps > 0, weight.ndim == 2, weight.size > 0 else { return initial }
        let cols = weight.dim(1)
        guard cols == initial.columns, cols.isMultiple(of: initial.groupSize), cols.isMultiple(of: initial.layout.vectorDim) else {
            return initial
        }
        let wF32 = which(isFinite(weight.asType(.float32)), weight.asType(.float32), Float(0))
        let hDiag = extractHessianDiag(hessian, cols: cols)
        var best = initial
        var bestLoss = hessianLoss(values: try dequantizeV2(best, dtype: .float32), target: wF32, hessian: hessian)
        guard bestLoss.isFinite else { return initial }
        var assignment = assignForLayout(
            weight: wF32, scales: initial.scales, codebook: initial.codebook, hDiag: hDiag, layout: initial.layout)
        for _ in 0 ..< steps {
            let cand = try emStep(
                weight: wF32, hDiag: hDiag, current: best, assignment: &assignment, allowCodebookRefit: allowCodebookRefit)
            let candLoss = hessianLoss(values: try dequantizeV2(cand, dtype: .float32), target: wF32, hessian: hessian)
            if candLoss.isFinite, candLoss <= bestLoss * 1.00001 + 1e-10 { (best, bestLoss) = (cand, candLoss) } else { break }
        }
        return best
    }

    private static func emStep(
        weight: MLXArray, hDiag: MLXArray, current: VectorCodebookV2Weights,
        assignment: inout LayoutAssignment, allowCodebookRefit: Bool
    ) throws(BasaltError) -> VectorCodebookV2Weights {
        let layout = current.layout
        let (rows, cols, d) = (weight.dim(0), current.columns, layout.vectorDim)
        let hVecBroad = broadcast(hDiag.reshaped(1, cols / d, d), to: [rows, cols / d, d]).reshaped(-1, d)
        let cbNext = allowCodebookRefit
            ? refitCodebookForLayout(weight: weight, assigned: assignment, scales: current.scales, hVecBroad: hVecBroad, current: current)
            : current.codebook
        let unit0 = reconstructedUnit(assigned: assignment, codebook: cbNext, layout: layout, rows: rows, cols: cols)
        let scalesNext = refitScalesWeighted(weight: weight, unit: unit0, hDiag: hDiag, oldScales: current.scales, positiveOnly: layout.isSigned)
        assignment = assignForLayout(weight: weight, scales: scalesNext, codebook: cbNext, hDiag: hDiag, layout: layout)
        let packed = try packAssigned(assignment, layout: layout, columns: cols)
        eval(packed, scalesNext, cbNext)
        return VectorCodebookV2Weights(codes: packed, scales: scalesNext, codebook: cbNext, groupSize: current.groupSize, columns: cols, layout: layout)
    }

    private static func refitCodebookForLayout(
        weight: MLXArray, assigned: LayoutAssignment, scales: MLXArray, hVecBroad: MLXArray, current: VectorCodebookV2Weights
    ) -> MLXArray {
        let (layout, d) = (current.layout, current.layout.vectorDim)
        let scaleVec = repeated(scales.asType(.float32), count: current.groupSize / d, axis: -1).reshaped(-1, 1)
        let wVecs = weight.reshaped(-1, d)
        if layout == .residual2x8 {
            let (cb0Old, cb1Old) = (current.codebook[0], current.codebook[1])
            let (c0F, c1F) = (assigned.primary.reshaped(-1), assigned.secondary!.reshaped(-1))
            let cb0 = refitSingleTable(targetVecs: wVecs - cb1Old.asType(.float32).take(c1F, axis: 0) * scaleVec, codesFlat: c0F, scaleVec: scaleVec, hVecBroad: hVecBroad, oldCB: cb0Old, clampNonNeg: false)
            let cb1 = refitSingleTable(targetVecs: wVecs - cb0.asType(.float32).take(c0F, axis: 0) * scaleVec, codesFlat: c1F, scaleVec: scaleVec, hVecBroad: hVecBroad, oldCB: cb1Old, clampNonNeg: false)
            let combined = stacked([cb0, cb1], axis: 0)
            eval(combined)
            return combined
        }
        let target = layout.isSigned ? (wVecs * assigned.signFactors!.reshaped(-1, d)) : wVecs
        return refitSingleTable(targetVecs: target, codesFlat: assigned.primary.reshaped(-1), scaleVec: scaleVec, hVecBroad: hVecBroad, oldCB: current.codebook, clampNonNeg: layout.isSigned)
    }

    private static func refitSingleTable(
        targetVecs: MLXArray, codesFlat: MLXArray, scaleVec: MLXArray, hVecBroad: MLXArray, oldCB: MLXArray, clampNonNeg: Bool
    ) -> MLXArray {
        let (k, hs) = (oldCB.dim(0), hVecBroad * scaleVec)
        let (numer, denom) = MACaQBucketAccumulation.accumulatePairs(
            codesFlat: codesFlat, bucketCount: k, numerValues: hs * targetVecs, denomValues: hs * scaleVec)
        let oldF = oldCB.asType(.float32)
        var ratio = numer / maximum(denom, Float(1e-12))
        if clampNonNeg { ratio = maximum(ratio, Float(0)) }
        let clean = which(isFinite(ratio), which(denom .> Float(1e-12), ratio, oldF), oldF)
        eval(clean)
        return clean.asType(oldCB.dtype)
    }

    private static func refitScalesWeighted(
        weight: MLXArray, unit: MLXArray, hDiag: MLXArray, oldScales: MLXArray, positiveOnly: Bool
    ) -> MLXArray {
        let (rows, groups) = (weight.dim(0), oldScales.dim(-1))
        let gs = weight.dim(1) / groups
        let (wG, uG, hG) = (weight.reshaped(rows, groups, gs), unit.reshaped(rows, groups, gs), hDiag.reshaped(1, groups, gs))
        let (wu, uu, limit) = ((hG * wG * uG).sum(axis: -1), (hG * uG * uG).sum(axis: -1), Float(Float16.greatestFiniteMagnitude))
        let candS = clip(wu / maximum(uu, Float(1e-12)), min: positiveOnly ? 1e-6 : -limit, max: limit)
        let oldF = oldScales.asType(.float32)
        let chosen = which(uu .> Float(1e-12), candS, oldF)
        return which(isFinite(chosen), chosen, oldF).asType(oldScales.dtype)
    }
}

extension MACaQVQHessianRefiner {
    package static func flipRefine(
        weight: MLXArray, hessian: MLXArray, initial: VectorCodebookV2Weights,
        topK: Int = 8, maxSweeps: Int = 4, compiled: Bool = true
    ) throws(BasaltError) -> (weights: VectorCodebookV2Weights, res: MACaQFlipResult) {
        let wF32 = which(isFinite(weight.asType(.float32)), weight.asType(.float32), Float(0))
        let deq0 = try dequantizeV2(initial, dtype: .float32)
        let lossBefore = hessianLoss(values: deq0, target: wF32, hessian: hessian)
        guard weight.ndim == 2, weight.size > 0, weight.dim(1) == initial.columns, topK > 0, maxSweeps > 0, lossBefore.isFinite else {
            return (initial, MACaQFlipResult(flips: 0, sweeps: 0, lossBefore: lossBefore, lossAfter: lossBefore))
        }
        let (rows, cols) = (weight.dim(0), initial.columns)
        let hRawDiag = extractRawNonNegDiag(hessian, cols: cols)
        let maxH = hRawDiag.max()
        eval(maxH)
        guard maxH.item(Float.self) > 1e-30 else {
            return (initial, MACaQFlipResult(flips: 0, sweeps: 0, lossBefore: lossBefore, lossAfter: lossBefore))
        }
        let is2D = hessian.ndim == 2 && hessian.dim(0) == cols && hessian.dim(1) == cols
        let hF32: MLXArray? = is2D ? Float(0.5) * (hessian.asType(.float32) + hessian.asType(.float32).T) : nil
        let layout = initial.layout
        let choose: @Sendable ([MLXArray]) -> [MLXArray] = {
            chooseFlip($0, layout: layout, topK: topK, fullHessian: is2D)
        }
        let ctx = FlipContext(
            hFull: hF32, hDiag: hRawDiag, codebook: initial.codebook.asType(.float32),
            layout: layout, groupSize: initial.groupSize, choose: compiled ? compile(choose) : choose)
        let chunkRows = MACaQBlockLDLQOptions().chunkRows(
            rows: rows, columns: cols, entries: initial.codebook.dim(-2), topK: topK)
        let unpackedAll = try unpackForFlip(initial)
        var rawChunks: [MLXArray] = []
        var (totalFlips, maxSweepsRun) = (0, 0)
        for r0 in stride(from: 0, to: rows, by: chunkRows) {
            let r1 = min(rows, r0 + chunkRows)
            let res = runFlipChunk(wTarget: wF32[r0 ..< r1], deqInit: deq0[r0 ..< r1], scales: initial.scales[r0 ..< r1].asType(.float32), initCodes: unpackedAll.slice(r0 ..< r1), ctx: ctx, maxSweeps: maxSweeps)
            rawChunks.append(res.rawCodes); totalFlips += res.flips; maxSweepsRun = max(maxSweepsRun, res.sweeps)
        }
        let packed = try packRawLayoutCodes(rawChunks.count == 1 ? rawChunks[0] : concatenated(rawChunks, axis: 0), layout: initial.layout, columns: cols)
        let cand = VectorCodebookV2Weights(codes: packed, scales: initial.scales, codebook: initial.codebook, groupSize: initial.groupSize, columns: cols, layout: initial.layout)
        let lossAfter = hessianLoss(values: try dequantizeV2(cand, dtype: .float32), target: wF32, hessian: hessian)
        if lossAfter.isFinite, lossAfter <= lossBefore * 1.00001 + 1e-10 {
            return (cand, MACaQFlipResult(flips: totalFlips, sweeps: maxSweepsRun, lossBefore: lossBefore, lossAfter: lossAfter))
        }
        return (initial, MACaQFlipResult(flips: 0, sweeps: maxSweepsRun, lossBefore: lossBefore, lossAfter: lossBefore))
    }

    fileprivate struct FlipContext {
        let hFull: MLXArray?
        let hDiag: MLXArray
        let codebook: MLXArray
        let layout: MACaQVQLayout
        let groupSize: Int
        let choose: @Sendable ([MLXArray]) -> [MLXArray]
    }

    fileprivate struct FlipCodeSet { var primary: MLXArray; var secondary: MLXArray?; func slice(_ r: Range<Int>) -> FlipCodeSet { FlipCodeSet(primary: primary[r], secondary: secondary.map { $0[r] }) } }
    fileprivate struct FlipChunkState { let wTarget: MLXArray; let scaleVec: MLXArray; var colWHat: [MLXArray]; var colP: [MLXArray]; var colS: [MLXArray]?; var g: MLXArray }
    fileprivate struct FlipEvalSlice { let wHatSlice: MLXArray; let gSlice: MLXArray; let hBlockDiag: MLXArray; let hBlock2D: MLXArray? }
    fileprivate struct FlipBlockWindow { let bStart: Int; let bEnd: Int; var gBlk: MLXArray? }
    fileprivate struct FlipTargetSpec { let table: MLXArray; let offset: MLXArray?; let code: MLXArray; let isPrimary: Bool }

    private static func unpackForFlip(_ weights: VectorCodebookV2Weights) throws(BasaltError) -> FlipCodeSet {
        let layout = weights.layout
        if layout.isSigned {
            let parts = try unpackSignedParts(weights.codes, columns: weights.columns, layout: layout, entries: weights.codebook.dim(-2))
            let cw = (parts.indices.asType(.uint32) | (parts.signMask.asType(.uint32) << UInt32(layout.magnitudeBits))).asType(.int32)
            return FlipCodeSet(primary: cw, secondary: nil)
        }
        let u = try VectorCodebookV2Codec.unpack(weights.codes, layout: layout, columns: weights.columns).asType(.uint32)
        if layout == .residual2x8 {
            return FlipCodeSet(primary: (u & UInt32(0xFF)).asType(.int32), secondary: ((u >> UInt32(8)) & UInt32(0xFF)).asType(.int32))
        }
        return FlipCodeSet(primary: u.asType(.int32), secondary: nil)
    }

    private static func runFlipChunk(
        wTarget: MLXArray, deqInit: MLXArray, scales: MLXArray, initCodes: FlipCodeSet, ctx: FlipContext, maxSweeps: Int
    ) -> (rawCodes: MLXArray, flips: Int, sweeps: Int) {
        let (cols, d) = (wTarget.dim(1), ctx.layout.vectorDim)
        let numVecs = cols / d
        var state = FlipChunkState(
            wTarget: wTarget, scaleVec: repeated(scales, count: ctx.groupSize / d, axis: -1),
            colWHat: (0 ..< numVecs).map { v in deqInit[0..., (v * d) ..< ((v + 1) * d)] },
            colP: (0 ..< numVecs).map { v in initCodes.primary[0..., v] },
            colS: initCodes.secondary.map { sec in (0 ..< numVecs).map { v in sec[0..., v] } },
            g: ctx.hFull.map { matmul(deqInit - wTarget, $0) } ?? ((deqInit - wTarget) * ctx.hDiag.reshaped(1, cols)))
        var (totalFlips, sweepsRun) = (0, 0)
        for sweep in 0 ..< maxSweeps {
            sweepsRun += 1
            let sweepFlips = runFlipSweep(numVecs: numVecs, cols: cols, d: d, state: &state, ctx: ctx)
            totalFlips += sweepFlips
            if sweepFlips == 0 || sweep + 1 == maxSweeps { break }
            if let hFull = ctx.hFull { state.g = matmul(concatenated(state.colWHat, axis: 1) - wTarget, hFull); eval(state.g) }
        }
        let pStack = stacked(state.colP, axis: 1).asType(.uint32)
        let rawCodes = state.colS.map { (pStack & UInt32(0xFF)) | ((stacked($0, axis: 1).asType(.uint32) & UInt32(0xFF)) << UInt32(8)) } ?? pStack
        eval(rawCodes)
        return (rawCodes, totalFlips, sweepsRun)
    }
}

private extension MACaQVQHessianRefiner {
    static func runFlipSweep(
        numVecs: Int, cols: Int, d: Int, state: inout FlipChunkState, ctx: FlipContext
    ) -> Int {
        var sweepFlipsArr = MLXArray(Int32(0))
        var gRem = ctx.hFull != nil ? state.g : nil
        for v0 in stride(from: 0, to: numVecs, by: 16) {
            let v1 = min(numVecs, v0 + 16)
            let (bStart, bEnd) = (v0 * d, v1 * d)
            let bWidth = bEnd - bStart
            var block = FlipBlockWindow(bStart: bStart, bEnd: bEnd, gBlk: gRem.map { $0[0..., 0 ..< bWidth] })
            var blockDeltas: [MLXArray] = []
            for v in v0 ..< v1 {
                let step = flipVectorColumn(v: v, block: &block, state: &state, ctx: ctx)
                sweepFlipsArr = sweepFlipsArr + step.flips
                if ctx.hFull != nil { blockDeltas.append(step.delta) }
            }
            if let hFull = ctx.hFull, let rem = gRem, bEnd < cols {
                let deltaBlk = concatenated(blockDeltas, axis: 1)
                let nextRem = rem[0..., bWidth...] + matmul(deltaBlk, hFull[bStart ..< bEnd, bEnd ..< cols])
                eval(nextRem, sweepFlipsArr)
                gRem = nextRem
            } else {
                eval(sweepFlipsArr)
            }
        }
        eval(sweepFlipsArr)
        return Int(sweepFlipsArr.item(Int32.self))
    }

    static func flipVectorColumn(
        v: Int, block: inout FlipBlockWindow, state: inout FlipChunkState, ctx: FlipContext
    ) -> (flips: MLXArray, delta: MLXArray) {
        if ctx.layout == .residual2x8, let secondary = state.colS?[v] {
            let (cb0, cb1) = (ctx.codebook[0], ctx.codebook[1])
            let t0 = FlipTargetSpec(table: cb0, offset: cb1.take(secondary, axis: 0), code: state.colP[v], isPrimary: true)
            let s0 = applySingleFlip(v: v, target: t0, block: &block, state: &state, ctx: ctx)
            let t1 = FlipTargetSpec(table: cb1, offset: cb0.take(state.colP[v], axis: 0), code: secondary, isPrimary: false)
            let s1 = applySingleFlip(v: v, target: t1, block: &block, state: &state, ctx: ctx)
            return (s0.flips + s1.flips, s0.delta + s1.delta)
        }
        let target = FlipTargetSpec(table: ctx.codebook, offset: nil, code: state.colP[v], isPrimary: true)
        return applySingleFlip(v: v, target: target, block: &block, state: &state, ctx: ctx)
    }

    static func applySingleFlip(
        v: Int, target: FlipTargetSpec, block: inout FlipBlockWindow, state: inout FlipChunkState, ctx: FlipContext
    ) -> (flips: MLXArray, delta: MLXArray) {
        let d = ctx.layout.vectorDim
        let cRange = (v * d) ..< ((v + 1) * d)
        let locRange = (v * d - block.bStart) ..< ((v + 1) * d - block.bStart)
        let (hBlockDiag, scaleCol) = (ctx.hDiag[cRange], state.scaleVec[0..., v ..< (v + 1)])
        let gSlice = block.gBlk.map { $0[0..., locRange] } ?? ((state.colWHat[v] - state.wTarget[0..., cRange]) * hBlockDiag.reshaped(1, d))
        var inputs = [state.colWHat[v], gSlice, scaleCol, target.code, hBlockDiag, target.table]
        if let offset = target.offset { inputs.append(offset) }
        if let hFull = ctx.hFull { inputs.append(hFull[cRange, cRange]) }
        let outputs = ctx.choose(inputs)
        let (bestCode, delta, flips) = (outputs[0], outputs[1], outputs[2])
        if target.isPrimary { state.colP[v] = bestCode } else { state.colS?[v] = bestCode }
        state.colWHat[v] = state.colWHat[v] + delta
        if let hFull = ctx.hFull, let gBlk = block.gBlk {
            block.gBlk = gBlk + matmul(delta, hFull[cRange, block.bStart ..< block.bEnd])
        }
        return (flips, delta)
    }

    static func chooseFlip(
        _ inputs: [MLXArray], layout: MACaQVQLayout, topK: Int, fullHessian: Bool
    ) -> [MLXArray] {
        let d = layout.vectorDim
        let (current, gSlice, scaleCol) = (inputs[0], inputs[1], inputs[2])
        let (curCode, hBlockDiag, table) = (inputs[3], inputs[4], inputs[5])
        let offset = layout == .residual2x8 ? inputs[6] : nil
        let (safeH, safeS) = (maximum(hBlockDiag, Float(1e-12)), which(abs(scaleCol) .> Float(1e-12), scaleCol, Float(1)))
        let baseNorm = (current - gSlice / safeH.reshaped(1, d)) / safeS
        let normOpt = offset.map { baseNorm - $0 } ?? baseNorm
        let (candCodes, candDeq): (MLXArray, MLXArray)
        if layout.isSigned {
            let optNeg = normOpt .< Float(0)
            let optMask = (optNeg.asType(.int32) * MLXArray([Int32(1), 2, 4, 8]).reshaped(1, 4)).sum(axis: -1)
            let magIdx = topKCentroidIndices(vectors: abs(normOpt), codebook: table, hWeight: safeH, k: topK)
            candCodes = (magIdx.asType(.uint32) | (optMask.asType(.uint32).expandedDimensions(axis: -1) << UInt32(layout.magnitudeBits))).asType(.int32)
            candDeq = table.take(magIdx, axis: 0) * which(optNeg, Float(-1), Float(1)).expandedDimensions(axis: 1) * scaleCol.expandedDimensions(axis: -1)
        } else {
            candCodes = topKCentroidIndices(vectors: normOpt, codebook: table, hWeight: safeH, k: topK)
            let base = table.take(candCodes, axis: 0)
            candDeq = (offset.map { base + $0.expandedDimensions(axis: 1) } ?? base) * scaleCol.expandedDimensions(axis: -1)
        }
        let slice = FlipEvalSlice(wHatSlice: current, gSlice: gSlice, hBlockDiag: hBlockDiag, hBlock2D: fullHessian ? inputs.last : nil)
        let res = evaluateBestFlip(candDeq: candDeq, candCodes: candCodes, curCode: curCode, slice: slice)
        return [res.bestCode, res.acceptedDelta, res.flips]
    }

    static func evaluateBestFlip(
        candDeq: MLXArray, candCodes: MLXArray, curCode: MLXArray, slice: FlipEvalSlice
    ) -> (bestCode: MLXArray, acceptedDelta: MLXArray, flips: MLXArray) {
        let (rows, d) = (slice.wHatSlice.dim(0), slice.wHatSlice.dim(1))
        let delta = candDeq - slice.wHatSlice.expandedDimensions(axis: 1)
        let linear = Float(2) * (delta * slice.gSlice.expandedDimensions(axis: 1)).sum(axis: -1)
        let quad = slice.hBlock2D.map { (matmul(delta, $0) * delta).sum(axis: -1) }
            ?? ((delta * delta) * slice.hBlockDiag.reshaped(1, 1, d)).sum(axis: -1)
        let dLoss = linear + quad
        let bestPos = argMin(dLoss, axis: -1).asType(.int32)
        let pos2D = bestPos.expandedDimensions(axis: 1)
        let (bestDL, bestQ, bestCode) = (
            takeAlong(dLoss, pos2D, axis: 1).squeezed(axis: 1),
            takeAlong(quad, pos2D, axis: 1).squeezed(axis: 1),
            takeAlong(candCodes, pos2D, axis: 1).squeezed(axis: 1))
        let bestDelta = takeAlong(delta, broadcast(bestPos.reshaped(rows, 1, 1), to: [rows, 1, d]), axis: 1).squeezed(axis: 1)
        let improve = isFinite(bestDL) .&& all(isFinite(bestDelta), axis: -1)
            .&& (bestDL .< -Float(1e-5) * maximum(bestQ, Float(1e-12)))
            .&& (bestDL .< Float(0)) .&& (bestCode .!= curCode)
        return (which(improve, bestCode, curCode), which(improve.expandedDimensions(axis: -1), bestDelta, Float(0)), improve.asType(.int32).sum())
    }
}

extension MACaQVQHessianRefiner {
    struct LayoutAssignment { let primary: MLXArray; let secondary: MLXArray?; let negMask: MLXArray?; let signFactors: MLXArray? }

    static func quantizeHessianDiagonal(
        weight: MLXArray, hDiag: MLXArray, codebook: MLXArray, groupSize: Int, layout: MACaQVQLayout
    ) throws(BasaltError) -> VectorCodebookV2Weights {
        let (rows, cols) = (weight.dim(0), weight.dim(1))
        let grouped = weight.reshaped(rows, cols / groupSize, groupSize)
        let scales = minimum(maximum(sqrt(mean(grouped * grouped, axis: -1)), Float(1e-6)), Float(Float16.greatestFiniteMagnitude)).asType(.bfloat16)
        let packed = try packAssigned(assignForLayout(weight: weight, scales: scales, codebook: codebook, hDiag: hDiag, layout: layout), layout: layout, columns: cols)
        eval(packed, scales)
        return VectorCodebookV2Weights(codes: packed, scales: scales, codebook: codebook.asType(.bfloat16), groupSize: groupSize, columns: cols, layout: layout)
    }

    static func assignForLayout(
        weight: MLXArray, scales: MLXArray, codebook: MLXArray, hDiag: MLXArray, layout: MACaQVQLayout
    ) -> LayoutAssignment {
        let (rows, cols, d) = (weight.dim(0), weight.dim(1), layout.vectorDim)
        let scaleF = repeated(scales.asType(.float32), count: cols / scales.dim(-1), axis: -1)
        let norm = (weight / which(abs(scaleF) .> Float(1e-12), scaleF, Float(1))).reshaped(rows, cols / d, d)
        let hVec = hDiag.reshaped(cols / d, d)
        if layout == .residual2x8 {
            let (cb0, cb1) = (codebook[0].asType(.float32), codebook[1].asType(.float32))
            var c0 = assignHessianWeighted(vectors: norm, codebook: cb0, hVec: hVec)
            var c1 = assignHessianWeighted(vectors: norm - cb0.take(c0, axis: 0), codebook: cb1, hVec: hVec)
            c0 = assignHessianWeighted(vectors: norm - cb1.take(c1, axis: 0), codebook: cb0, hVec: hVec)
            c1 = assignHessianWeighted(vectors: norm - cb0.take(c0, axis: 0), codebook: cb1, hVec: hVec)
            return LayoutAssignment(primary: c0, secondary: c1, negMask: nil, signFactors: nil)
        }
        if layout.isSigned {
            let negMask = norm .< Float(0)
            return LayoutAssignment(primary: assignHessianWeighted(vectors: abs(norm), codebook: codebook.asType(.float32), hVec: hVec), secondary: nil, negMask: negMask, signFactors: which(negMask, Float(-1), Float(1)))
        }
        return LayoutAssignment(primary: assignHessianWeighted(vectors: norm, codebook: codebook.asType(.float32), hVec: hVec), secondary: nil, negMask: nil, signFactors: nil)
    }

    static func reconstructedUnit(assigned: LayoutAssignment, codebook: MLXArray, layout: MACaQVQLayout, rows: Int, cols: Int) -> MLXArray {
        if layout == .residual2x8 {
            return (codebook[0].asType(.float32).take(assigned.primary, axis: 0) + codebook[1].asType(.float32).take(assigned.secondary!, axis: 0)).reshaped(rows, cols)
        }
        let u = codebook.asType(.float32).take(assigned.primary, axis: 0)
        return (layout.isSigned ? (u * assigned.signFactors!) : u).reshaped(rows, cols)
    }

    static func rawCodesFromAssignment(_ assigned: LayoutAssignment, layout: MACaQVQLayout) -> MLXArray {
        if layout == .residual2x8 {
            return (assigned.primary.asType(.uint32) & UInt32(0xFF)) | ((assigned.secondary!.asType(.uint32) & UInt32(0xFF)) << UInt32(8))
        }
        if layout.isSigned, let neg = assigned.negMask {
            let signMask = (neg.asType(.uint32) * MLXArray([UInt32(1), 2, 4, 8]).reshaped(1, 1, 4)).sum(axis: -1)
            return (assigned.primary.asType(.uint32) & UInt32((1 << layout.magnitudeBits) - 1)) | (signMask << UInt32(layout.magnitudeBits))
        }
        return assigned.primary.asType(.uint32)
    }

    static func packAssigned(_ assigned: LayoutAssignment, layout: MACaQVQLayout, columns: Int) throws(BasaltError) -> MLXArray {
        try packRawLayoutCodes(rawCodesFromAssignment(assigned, layout: layout), layout: layout, columns: columns)
    }

    static func packRawLayoutCodes(_ rawCodes: MLXArray, layout: MACaQVQLayout, columns: Int) throws(BasaltError) -> MLXArray {
        if layout.isSigned { return try MACaQSignFactoredVQ.packSign4(rawCodes.asType(.uint32), layout: layout) }
        let typed = (layout == .singleU16 || layout == .residual2x8) ? rawCodes.asType(.uint16) : rawCodes.asType(.uint8)
        return try VectorCodebookV2Codec.pack(typed, layout: layout, columns: columns)
    }

    static func unpackSignedParts(
        _ packed: MLXArray, columns: Int, layout: MACaQVQLayout, entries: Int
    ) throws(BasaltError) -> (indices: MLXArray, signFactors: MLXArray, signMask: MLXArray) {
        let unp = try MACaQSignFactoredVQ.unpackSign4(packed, columns: columns, layout: layout)
        let idx = minimum(unp.indices.asType(.int32), Int32(max(0, entries - 1)))
        let negMask: MLXArray
        if unp.signs.ndim == idx.ndim + 1 && unp.signs.dim(-1) == layout.vectorDim {
            if unp.signs.dtype.isFloatingPoint { negMask = unp.signs.asType(.float32) .< Float(0) }
            else if [.int8, .int16, .int32, .int64].contains(unp.signs.dtype) {
                let s32 = unp.signs.asType(.int32)
                let anyNeg = (s32 .< Int32(0)).any()
                eval(anyNeg)
                negMask = anyNeg.item(Bool.self) ? (s32 .< Int32(0)) : (s32 .!= Int32(0))
            } else { negMask = unp.signs.asType(.uint32) .!= UInt32(0) }
        } else {
            let shifts = MLXArray([UInt32(0), 1, 2, 3]).reshaped([Int](repeating: 1, count: idx.ndim) + [4])
            negMask = ((unp.signs.asType(.uint32).expandedDimensions(axis: -1) >> shifts) & UInt32(1)) .!= UInt32(0)
        }
        let bitW = MLXArray([Int32(1), 2, 4, 8]).reshaped([Int](repeating: 1, count: idx.ndim) + [4])
        return (idx, which(negMask, Float(-1), Float(1)), (negMask.asType(.int32) * bitW).sum(axis: -1))
    }
}

extension MACaQVQHessianRefiner {
    static func extractRawNonNegDiag(_ hessian: MLXArray?, cols: Int) -> MLXArray {
        guard let hessian else { return MLXArray.ones([cols], dtype: .float32) }
        let raw: MLXArray
        if hessian.ndim == 2 && hessian.dim(0) == cols && hessian.dim(1) == cols { raw = diagonal(hessian.asType(.float32)) }
        else if hessian.ndim == 1 && hessian.dim(0) == cols { raw = hessian.asType(.float32) }
        else { return MLXArray.ones([cols], dtype: .float32) }
        return maximum(which(isFinite(raw), raw, Float(0)), Float(0))
    }

    static func extractHessianDiag(_ hessian: MLXArray?, cols: Int) -> MLXArray {
        let diag = extractRawNonNegDiag(hessian, cols: cols)
        let peak = diag.max()
        eval(peak)
        return peak.item(Float.self) > 1e-30 ? diag : MLXArray.ones([cols], dtype: .float32)
    }

    static func assignHessianWeighted(vectors: MLXArray, codebook: MLXArray, hVec: MLXArray) -> MLXArray {
        let (rows, numVecs, k, cbF) = (vectors.dim(0), vectors.dim(1), codebook.dim(0), codebook.asType(.float32))
        let cbChunk = min(k, 1024)
        let chunkM = max(1, min(rows, 4_194_304 / max(1, numVecs * cbChunk)))
        let penalty = k <= 1024 ? matmul(hVec, (cbF * cbF).T).expandedDimensions(axis: 0) : nil
        if k == 256, vectors.dim(-1) == 4, let penalty,
           let assigned = MACaQVectorAssignment.nearest(
               weighted: vectors * hVec.expandedDimensions(axis: 0),
               codebook: cbF,
               penalty: penalty.squeezed(axis: 0)) {
            return assigned
        }
        var outChunks: [MLXArray] = []
        for r0 in stride(from: 0, to: rows, by: chunkM) {
            let r1 = min(rows, r0 + chunkM)
            let hx = vectors[r0 ..< r1] * hVec.expandedDimensions(axis: 0)
            if let penalty {
                outChunks.append(argMin(addMM(penalty, hx, cbF.T, alpha: -2), axis: -1).asType(.int32))
                continue
            }
            var bestS = MLXArray.full([r1 - r0, numVecs], values: MLXArray(Float.infinity), dtype: .float32)
            var bestI = MLXArray.zeros([r1 - r0, numVecs], dtype: .int32)
            for c0 in stride(from: 0, to: k, by: cbChunk) {
                let slice = cbF[c0 ..< min(k, c0 + cbChunk)]
                let scoreBias = matmul(hVec, (slice * slice).T).expandedDimensions(axis: 0)
                let sc = addMM(scoreBias, hx, slice.T, alpha: -2)
                let locI = argMin(sc, axis: -1).asType(.int32)
                let locS = takeAlong(sc, locI.expandedDimensions(axis: -1), axis: -1).squeezed(axis: -1)
                let better = locS .< bestS
                (bestS, bestI) = (which(better, locS, bestS), which(better, locI + Int32(c0), bestI))
            }
            outChunks.append(bestI)
        }
        return outChunks.count == 1 ? outChunks[0] : concatenated(outChunks, axis: 0)
    }

    static func topKCentroidIndices(vectors: MLXArray, codebook: MLXArray, hWeight: MLXArray, k: Int) -> MLXArray {
        let (rows, entries, d) = (vectors.dim(0), codebook.dim(0), vectors.dim(1))
        let clampedK = max(1, min(k, entries))
        if clampedK == entries {
            return broadcast(MLXArray(0 ..< entries).asType(.int32).reshaped(1, entries), to: [rows, entries])
        }
        let hx = vectors * hWeight.reshaped(1, d)
        if entries <= 1024 {
            let bias = (codebook * codebook * hWeight.reshaped(1, d)).sum(axis: -1).reshaped(1, entries)
            let sc = addMM(bias, hx, codebook.T, alpha: -2)
            return argPartition(sc, kth: clampedK - 1, axis: -1)[0..., 0 ..< clampedK].asType(.int32)
        }
        var (candS, candI) = ([MLXArray](), [MLXArray]())
        for c0 in stride(from: 0, to: entries, by: 1024) {
            let c1 = min(entries, c0 + 1024)
            let slice = codebook[c0 ..< c1]
            let bias = (slice * slice * hWeight.reshaped(1, d)).sum(axis: -1).reshaped(1, c1 - c0)
            let sc = addMM(bias, hx, slice.T, alpha: -2)
            let locI = argPartition(sc, kth: min(clampedK, c1 - c0) - 1, axis: -1)[0..., 0 ..< min(clampedK, c1 - c0)].asType(.int32)
            candS.append(takeAlong(sc, locI, axis: -1))
            candI.append(locI + Int32(c0))
        }
        let (allS, allI) = (concatenated(candS, axis: -1), concatenated(candI, axis: -1))
        return takeAlong(allI, argPartition(allS, kth: clampedK - 1, axis: -1)[0..., 0 ..< clampedK].asType(.int32), axis: -1).asType(.int32)
    }
}
