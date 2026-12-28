import BasaltCore
import Foundation
import MLX

extension MACaQVQHessianRefiner {
    package static func quantizeBlockLDLQ(
        weight: MLXArray, hessian: MLXArray, codebook: MLXArray, groupSize: Int = 64,
        layout: MACaQVQLayout, options: MACaQBlockLDLQOptions = MACaQBlockLDLQOptions()
    ) throws(BasaltError) -> VectorCodebookV2Weights {
        let d = layout.vectorDim
        guard groupSize > 0, groupSize.isMultiple(of: d) else {
            throw .modelConfigurationInvalid(path: layout.rawValue, reason: "groupSize \(groupSize) incompatible with vectorDim \(d)")
        }
        guard weight.ndim == 2, weight.size > 0 else {
            return try quantizeInitial(weight: weight, codebook: codebook, groupSize: groupSize, layout: layout)
        }
        let (rows, cols) = (weight.dim(0), weight.dim(1))
        guard cols.isMultiple(of: groupSize), cols.isMultiple(of: d) else {
            throw .modelConfigurationInvalid(path: layout.rawValue, reason: "columns \(cols) incompatible with groupSize \(groupSize) / vectorDim \(d)")
        }
        let wF32 = which(isFinite(weight.asType(.float32)), weight.asType(.float32), Float(0))
        let baseline = try quantizeHessianDiagonal(
            weight: wF32, hDiag: extractHessianDiag(hessian, cols: cols), codebook: codebook, groupSize: groupSize, layout: layout)
        let blockW = resolveLDLQBlockWidth(requested: options.blockCols, groupSize: groupSize, cols: cols, vectorDim: d)
        guard hessian.ndim == 2, hessian.dim(0) == cols, hessian.dim(1) == cols, blockW < cols,
              let factor = computeLDLQFactors(hessian: hessian, cols: cols, vectorDim: d, damp: options.damp) else { return baseline }
        let chunkRows = max(1, min(rows, options.rowChunkElements / max(1, cols)))
        var (codeChunks, scaleChunks) = ([MLXArray](), [MLXArray]())
        for r0 in stride(from: 0, to: rows, by: chunkRows) {
            let chunk = quantizeLDLQRowChunk(
                wChunk: wF32[r0 ..< min(rows, r0 + chunkRows)], factor: factor,
                codebook: codebook, groupSize: groupSize, blockW: blockW, layout: layout)
            codeChunks.append(chunk.rawCodes)
            scaleChunks.append(chunk.scales)
        }
        let packed = try packRawLayoutCodes(codeChunks.count == 1 ? codeChunks[0] : concatenated(codeChunks, axis: 0), layout: layout, columns: cols)
        let candidate = VectorCodebookV2Weights(
            codes: packed, scales: scaleChunks.count == 1 ? scaleChunks[0] : concatenated(scaleChunks, axis: 0),
            codebook: codebook.asType(.bfloat16), groupSize: groupSize, columns: cols, layout: layout)
        return try selectBetterRows(baseline: baseline, candidate: candidate, target: wF32, hessian: hessian)
    }

    fileprivate struct LDLQFactors {
        let uF32: MLXArray
        let vecInv: [MLXArray]
        let vecEffDiag: [MLXArray]
    }

    private static func selectBetterRows(
        baseline: VectorCodebookV2Weights, candidate: VectorCodebookV2Weights, target: MLXArray, hessian: MLXArray
    ) throws(BasaltError) -> VectorCodebookV2Weights {
        let hF = hessian.asType(.float32)
        let dBase = try dequantizeV2(baseline, dtype: .float32) - target
        let dCand = try dequantizeV2(candidate, dtype: .float32) - target
        let rBase = (matmul(dBase, hF) * dBase).sum(axis: -1)
        let rCand = (matmul(dCand, hF) * dCand).sum(axis: -1)
        let better = isFinite(rCand) .&& (rCand .< rBase)
        let rows = target.dim(0)
        let cMask = better.reshaped([rows] + Array(repeating: 1, count: max(0, baseline.codes.ndim - 1)))
        let sMask = better.reshaped([rows] + Array(repeating: 1, count: max(0, baseline.scales.ndim - 1)))
        let codes = which(cMask, candidate.codes, baseline.codes)
        let scales = which(sMask, candidate.scales, baseline.scales)
        eval(codes, scales)
        return VectorCodebookV2Weights(
            codes: codes, scales: scales, codebook: baseline.codebook,
            groupSize: baseline.groupSize, columns: baseline.columns, layout: baseline.layout)
    }

    private static func computeLDLQFactors(hessian: MLXArray, cols: Int, vectorDim d: Int, damp: Float) -> LDLQFactors? {
        guard let uF64 = try? Float64LazyBatchLDLQ.factor(hessian: hessian, damp: Double(max(1e-5, damp))) else { return nil }
        let uHost: [Double] = Device.withDefaultDevice(.cpu) {
            let flat = contiguous(uF64).reshaped(-1)
            eval(flat)
            return flat.asArray(Double.self)
        }
        guard uHost.count == cols * cols, uHost.allSatisfy(\.isFinite) else { return nil }
        var (invList, diagList) = ([MLXArray](), [MLXArray]())
        for v in 0 ..< (cols / d) {
            let pair = invertUpperBlock(uHost, offset: v * d, dim: d, fullDim: cols)
            invList.append(pair.inv)
            diagList.append(pair.effDiag)
        }
        let uF32 = MLXArray(uHost.map(Float.init), [cols, cols])
        eval(uF32)
        return LDLQFactors(uF32: uF32, vecInv: invList, vecEffDiag: diagList)
    }

    private static func invertUpperBlock(_ uHost: [Double], offset: Int, dim w: Int, fullDim cols: Int) -> (inv: MLXArray, effDiag: MLXArray) {
        var inv = [Double](repeating: 0.0, count: w * w)
        for i in stride(from: w - 1, through: 0, by: -1) {
            let dVal = uHost[(offset + i) * cols + (offset + i)]
            let invD = abs(dVal) > 1e-15 ? (1.0 / dVal) : 0.0
            inv[i * w + i] = invD
            if i + 1 < w {
                for j in (i + 1) ..< w {
                    var sum = 0.0
                    for p in (i + 1) ... j { sum += uHost[(offset + i) * cols + (offset + p)] * inv[p * w + j] }
                    inv[i * w + j] = -sum * invD
                }
            }
        }
        var effDiag = [Float](repeating: 1.0, count: w)
        for i in 0 ..< w {
            var sq = 0.0
            for j in i ..< w { sq += inv[i * w + j] * inv[i * w + j] }
            effDiag[i] = Float(max(sq, 1e-12))
        }
        return (MLXArray(inv.map(Float.init), [w, w]), MLXArray(effDiag, [w]))
    }
}

private extension MACaQVQHessianRefiner {
    static func quantizeLDLQRowChunk(
        wChunk: MLXArray, factor: LDLQFactors, codebook: MLXArray, groupSize: Int, blockW: Int, layout: MACaQVQLayout
    ) -> (rawCodes: MLXArray, scales: MLXArray) {
        let (rows, cols, d, cbF) = (wChunk.dim(0), wChunk.dim(1), layout.vectorDim, codebook.asType(.float32))
        let limit = Float(Float16.greatestFiniteMagnitude)
        var (wRem, curScale) = (wChunk, MLXArray.ones([rows, 1], dtype: .bfloat16))
        var (blockCodes, groupScales) = ([MLXArray](), [MLXArray]())
        for bIdx in 0 ..< (cols / blockW) {
            let (bStart, bEnd, nVec) = (bIdx * blockW, (bIdx + 1) * blockW, blockW / d)
            if bStart.isMultiple(of: groupSize) {
                let grp = wRem[0..., 0 ..< groupSize]
                curScale = minimum(maximum(sqrt(mean(grp * grp, axis: -1, keepDims: true)), Float(1e-6)), limit).asType(.bfloat16)
                groupScales.append(curScale)
            }
            var (wBlk, errVecs) = (wRem[0..., 0 ..< blockW], [MLXArray]())
            for lv in 0 ..< nVec {
                let (gVec, gCol0, gCol1) = ((bStart / d) + lv, bStart + lv * d, bStart + (lv + 1) * d)
                let wVec = wBlk[0..., 0 ..< d]
                let sub = assignWhitenedForLayout(
                    weight: wVec, scales: curScale, codebook: cbF,
                    invFactor: factor.vecInv[gVec], hDiag: factor.vecEffDiag[gVec], layout: layout)
                blockCodes.append(rawCodesFromAssignment(sub, layout: layout))
                let qVec = reconstructedUnit(assigned: sub, codebook: cbF, layout: layout, rows: rows, cols: d) * curScale.asType(.float32)
                let eVec = matmul(wVec - qVec, factor.vecInv[gVec])
                errVecs.append(eVec)
                if lv + 1 < nVec { wBlk = wBlk[0..., d...] - matmul(eVec, factor.uF32[gCol0 ..< gCol1, gCol1 ..< bEnd]) }
            }
            if bEnd < cols {
                let errBlk = errVecs.count == 1 ? errVecs[0] : concatenated(errVecs, axis: 1)
                wRem = wRem[0..., blockW...] - matmul(errBlk, factor.uF32[bStart ..< bEnd, bEnd ..< cols])
                if (bIdx + 1).isMultiple(of: 4) { eval(wRem) }
            }
        }
        let (rawCodes, scales) = (concatenated(blockCodes, axis: 1), concatenated(groupScales, axis: 1))
        eval(rawCodes, scales)
        return (rawCodes, scales)
    }

    private static func assignWhitenedForLayout(
        weight: MLXArray, scales: MLXArray, codebook: MLXArray,
        invFactor: MLXArray, hDiag: MLXArray, layout: MACaQVQLayout
    ) -> LayoutAssignment {
        if layout.isSigned {
            return assignForLayout(weight: weight, scales: scales, codebook: codebook, hDiag: hDiag, layout: layout)
        }
        let rows = weight.dim(0)
        let sF = scales.asType(.float32)
        let norm = weight / which(abs(sF) .> Float(1e-12), sF, Float(1))
        if layout == .residual2x8 {
            let (cb0, cb1) = (codebook[0].asType(.float32), codebook[1].asType(.float32))
            let (cb0W, cb1W) = (matmul(cb0, invFactor), matmul(cb1, invFactor))
            var c0 = nearestWhitened(vectors: norm, codebookW: cb0W, invFactor: invFactor)
            var c1 = nearestWhitened(vectors: norm - cb0.take(c0, axis: 0), codebookW: cb1W, invFactor: invFactor)
            c0 = nearestWhitened(vectors: norm - cb1.take(c1, axis: 0), codebookW: cb0W, invFactor: invFactor)
            c1 = nearestWhitened(vectors: norm - cb0.take(c0, axis: 0), codebookW: cb1W, invFactor: invFactor)
            return LayoutAssignment(primary: c0.reshaped(rows, 1), secondary: c1.reshaped(rows, 1), negMask: nil, signFactors: nil)
        }
        let cbW = matmul(codebook.asType(.float32), invFactor)
        let c0 = nearestWhitened(vectors: norm, codebookW: cbW, invFactor: invFactor)
        return LayoutAssignment(primary: c0.reshaped(rows, 1), secondary: nil, negMask: nil, signFactors: nil)
    }

    private static func nearestWhitened(vectors: MLXArray, codebookW: MLXArray, invFactor: MLXArray) -> MLXArray {
        let (rows, k) = (vectors.dim(0), codebookW.dim(0))
        let xW = matmul(vectors, invFactor)
        if k <= 1024 {
            let sq = (codebookW * codebookW).sum(axis: -1).reshaped(1, k)
            return argMin(sq - Float(2) * matmul(xW, codebookW.T), axis: -1).asType(.int32)
        }
        var bestS = MLXArray.full([rows], values: MLXArray(Float.infinity), dtype: .float32)
        var bestI = MLXArray.zeros([rows], dtype: .int32)
        for c0 in stride(from: 0, to: k, by: 1024) {
            let slice = codebookW[c0 ..< min(k, c0 + 1024)]
            let sc = (slice * slice).sum(axis: -1).reshaped(1, slice.dim(0)) - Float(2) * matmul(xW, slice.T)
            let locI = argMin(sc, axis: -1).asType(.int32)
            let locS = takeAlong(sc, locI.expandedDimensions(axis: -1), axis: -1).squeezed(axis: -1)
            let better = locS .< bestS
            (bestS, bestI) = (which(better, locS, bestS), which(better, locI + Int32(c0), bestI))
        }
        return bestI
    }

    private static func resolveLDLQBlockWidth(requested: Int, groupSize: Int, cols: Int, vectorDim: Int) -> Int {
        var w = (max(vectorDim, min(requested, min(groupSize, max(vectorDim, cols / 2)))) / vectorDim) * vectorDim
        while w > vectorDim && (!groupSize.isMultiple(of: w) || !cols.isMultiple(of: w)) { w -= vectorDim }
        return max(vectorDim, w)
    }
}
