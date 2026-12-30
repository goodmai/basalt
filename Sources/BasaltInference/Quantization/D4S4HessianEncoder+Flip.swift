import BasaltCore
import Foundation
import MLX

extension D4S4HessianEncoder {
    private struct FlipState {
        let wTarget: MLXArray
        let stepVec: MLXArray
        var colWHat: [MLXArray]
        var colCodes: [MLXArray]
        var g: MLXArray
    }

    private struct FlipContext {
        let hRot: MLXArray
        let hDiag: MLXArray
        let tableF: MLXArray
        let topK: Int
    }

    static func flipPolish(
        candidate: QuantCandidate, wRot: MLXArray, hRot: MLXArray,
        tableF: MLXArray, ladderF: MLXArray, config: D4S4HessianConfig
    ) -> QuantCandidate {
        guard config.flipSweeps > 0, config.flipTopK > 0 else { return candidate }
        let (rows, cols) = (wRot.dim(0), wRot.dim(1))
        let deq0 = dequantizeRotated(
            codes: candidate.codes, rowScales: candidate.rowScales,
            ladderIndices: candidate.ladderIndices, ladderF: ladderF, tableF: tableF)
        let lossBefore = MACaQMath.hessianLoss(values: deq0, target: wRot, hessian: hRot)
        guard lossBefore.isFinite else { return candidate }
        let bytes = candidate.ladderIndices.asType(.uint32)
        let unpacked = stacked([bytes & UInt32(15), (bytes >> UInt32(4)) & UInt32(15)], axis: -1)
            .reshaped(rows, cols / 64)
            .asType(.int32)
        let gScales = candidate.rowScales.expandedDimensions(axis: -1) * ladderF.take(unpacked, axis: 0)
        let stepAll = repeated(gScales, count: 16, axis: -1)
        let ctx = FlipContext(
            hRot: hRot, hDiag: MACaQVQHessianRefiner.extractRawNonNegDiag(hRot, cols: cols),
            tableF: tableF, topK: config.flipTopK)
        let chunkRows = max(1, min(rows, config.rowChunkElements / max(1, cols)))
        var codeChunks: [MLXArray] = []
        for r0 in stride(from: 0, to: rows, by: chunkRows) {
            let r1 = min(rows, r0 + chunkRows)
            codeChunks.append(runFlipChunk(
                wTarget: wRot[r0 ..< r1], deqInit: deq0[r0 ..< r1], stepVec: stepAll[r0 ..< r1],
                initCodes: candidate.codes[r0 ..< r1], ctx: ctx, maxSweeps: config.flipSweeps))
        }
        let newCodes = codeChunks.count == 1 ? codeChunks[0] : concatenated(codeChunks, axis: 0)
        let polished = QuantCandidate(codes: newCodes, rowScales: candidate.rowScales, ladderIndices: candidate.ladderIndices)
        let deqAfter = dequantizeRotated(
            codes: newCodes, rowScales: candidate.rowScales,
            ladderIndices: candidate.ladderIndices, ladderF: ladderF, tableF: tableF)
        let lossAfter = MACaQMath.hessianLoss(values: deqAfter, target: wRot, hessian: hRot)
        return (lossAfter.isFinite && lossAfter <= lossBefore * 1.00001 + 1e-10) ? polished : candidate
    }

    private static func runFlipChunk(
        wTarget: MLXArray, deqInit: MLXArray, stepVec: MLXArray,
        initCodes: MLXArray, ctx: FlipContext, maxSweeps: Int
    ) -> MLXArray {
        let numVecs = wTarget.dim(1) / 4
        var state = FlipState(
            wTarget: wTarget, stepVec: stepVec,
            colWHat: (0 ..< numVecs).map { v in deqInit[0..., (v * 4) ..< ((v + 1) * 4)] },
            colCodes: (0 ..< numVecs).map { v in initCodes[0..., v].asType(.int32) },
            g: matmul(deqInit - wTarget, ctx.hRot))
        for sweep in 0 ..< maxSweeps {
            let flips = runFlipSweep(numVecs: numVecs, cols: wTarget.dim(1), state: &state, ctx: ctx)
            if flips == 0 || sweep + 1 == maxSweeps { break }
            state.g = matmul(concatenated(state.colWHat, axis: 1) - wTarget, ctx.hRot)
            eval(state.g)
        }
        let stackedCodes = stacked(state.colCodes, axis: 1).asType(.uint8)
        eval(stackedCodes)
        return stackedCodes
    }

    private static func runFlipSweep(numVecs: Int, cols: Int, state: inout FlipState, ctx: FlipContext) -> Int {
        var totalFlips = MLXArray(Int32(0))
        var gRem = state.g
        for v0 in stride(from: 0, to: numVecs, by: 16) {
            let v1 = min(numVecs, v0 + 16)
            let (bStart, bEnd) = (v0 * 4, v1 * 4)
            let bWidth = bEnd - bStart
            var gBlk = gRem[0..., 0 ..< bWidth]
            var deltas: [MLXArray] = []
            for v in v0 ..< v1 {
                let res = flipVector(v: v, bStart: bStart, bEnd: bEnd, gBlk: &gBlk, state: &state, ctx: ctx)
                totalFlips = totalFlips + res.flips
                deltas.append(res.delta)
            }
            if bEnd < cols {
                let deltaBlk = concatenated(deltas, axis: 1)
                gRem = gRem[0..., bWidth...] + matmul(deltaBlk, ctx.hRot[bStart ..< bEnd, bEnd ..< cols])
                eval(gRem, totalFlips)
            } else {
                eval(totalFlips)
            }
        }
        eval(totalFlips)
        return Int(totalFlips.item(Int32.self))
    }

    private static func flipVector(
        v: Int, bStart: Int, bEnd: Int, gBlk: inout MLXArray, state: inout FlipState, ctx: FlipContext
    ) -> (flips: MLXArray, delta: MLXArray) {
        let cRange = (v * 4) ..< ((v + 1) * 4)
        let locRange = (v * 4 - bStart) ..< ((v + 1) * 4 - bStart)
        let hBlockDiag = ctx.hDiag[cRange]
        let safeH = maximum(hBlockDiag, Float(1e-12))
        let scaleCol = state.stepVec[0..., v ..< (v + 1)]
        let safeS = which(abs(scaleCol) .> Float(1e-12), scaleCol, Float(1))
        let gSlice = gBlk[0..., locRange]
        let normOpt = (state.colWHat[v] - gSlice / safeH.reshaped(1, 4)) / safeS
        let candCodes = MACaQVQHessianRefiner.topKCentroidIndices(
            vectors: normOpt, codebook: ctx.tableF, hWeight: safeH, k: ctx.topK)
        let candDeq = ctx.tableF.take(candCodes, axis: 0) * scaleCol.expandedDimensions(axis: -1)
        let delta = candDeq - state.colWHat[v].expandedDimensions(axis: 1)
        let linear = Float(2) * (delta * gSlice.expandedDimensions(axis: 1)).sum(axis: -1)
        let quad = (matmul(delta, ctx.hRot[cRange, cRange]) * delta).sum(axis: -1)
        let dLoss = linear + quad
        let bestPos = argMin(dLoss, axis: -1).asType(.int32)
        let pos2D = bestPos.expandedDimensions(axis: 1)
        let bestDL = takeAlong(dLoss, pos2D, axis: 1).squeezed(axis: 1)
        let bestQ = takeAlong(quad, pos2D, axis: 1).squeezed(axis: 1)
        let bestCode = takeAlong(candCodes, pos2D, axis: 1).squeezed(axis: 1)
        let rows = state.colWHat[v].dim(0)
        let bestDelta = takeAlong(delta, broadcast(bestPos.reshaped(rows, 1, 1), to: [rows, 1, 4]), axis: 1).squeezed(axis: 1)
        let improve = isFinite(bestDL) .&& all(isFinite(bestDelta), axis: -1)
            .&& (bestDL .< -Float(1e-5) * maximum(bestQ, Float(1e-12)))
            .&& (bestDL .< Float(0)) .&& (bestCode .!= state.colCodes[v])
        let accepted = which(improve.expandedDimensions(axis: -1), bestDelta, Float(0))
        state.colCodes[v] = which(improve, bestCode, state.colCodes[v])
        state.colWHat[v] = state.colWHat[v] + accepted
        gBlk = gBlk + matmul(accepted, ctx.hRot[cRange, bStart ..< bEnd])
        return (improve.asType(.int32).sum(), accepted)
    }
}

extension D4S4HessianEncoder {
    static func refineLadderIndices(
        candidate: QuantCandidate, wRot: MLXArray, hRot: MLXArray,
        tableF: MLXArray, ladderF: MLXArray
    ) -> QuantCandidate {
        let (rows, cols) = (wRot.dim(0), wRot.dim(1))
        let groups = cols / D4S4Constants.columnsPerLadderScale
        let bytes = candidate.ladderIndices.asType(.uint32)
        let unpacked = stacked([bytes & UInt32(15), (bytes >> UInt32(4)) & UInt32(15)], axis: -1)
            .reshaped(rows, groups)
            .asType(.int32)
        let vectors = tableF.take(candidate.codes.asType(.int32), axis: 0)
            .reshaped(rows, groups, D4S4Constants.columnsPerLadderScale)
        let scaledBlocks = vectors * candidate.rowScales.reshaped(rows, 1, 1)
        let initQ = (scaledBlocks * ladderF.take(unpacked, axis: 0).expandedDimensions(axis: -1))
            .reshaped(rows, cols)
        var gradRem = matmul(initQ - wRot, hRot)
        var groupCols: [MLXArray] = []
        groupCols.reserveCapacity(groups)
        for g in 0 ..< groups {
            let (c0, c1) = (g * 64, (g + 1) * 64)
            let uGrp = scaledBlocks[0..., g, 0...]
            let curIdx = unpacked[0..., g]
            let curL = ladderF.take(curIdx, axis: 0)
            let aQuad = (matmul(uGrp, hRot[c0 ..< c1, c0 ..< c1]) * uGrp).sum(axis: -1)
            let bLin = Float(2) * (uGrp * gradRem[0..., 0 ..< 64]).sum(axis: -1)
            let dl = ladderF.reshaped(1, D4S4Constants.ladderSize) - curL.expandedDimensions(axis: 1)
            let cost = bLin.expandedDimensions(axis: 1) * dl + aQuad.expandedDimensions(axis: 1) * (dl * dl)
            let bestL = argMin(cost, axis: -1).asType(.int32)
            let bestCost = takeAlong(cost, bestL.expandedDimensions(axis: 1), axis: 1).squeezed(axis: 1)
            let improve = isFinite(bestCost) .&& (bestCost .< -Float(1e-7) * maximum(aQuad, Float(1e-12)))
            let nextIdx = which(improve, bestL, curIdx)
            let deltaL = ladderF.take(nextIdx, axis: 0) - curL
            groupCols.append(nextIdx)
            if c1 < cols {
                gradRem = gradRem[0..., 64...]
                    + matmul(uGrp * deltaL.expandedDimensions(axis: 1), hRot[c0 ..< c1, c1 ..< cols])
                if (g + 1).isMultiple(of: 4) { eval(gradRem) }
            }
        }
        let packed = packLadderNibbles(stacked(groupCols, axis: 1))
        eval(packed)
        return QuantCandidate(codes: candidate.codes, rowScales: candidate.rowScales, ladderIndices: packed)
    }
}
