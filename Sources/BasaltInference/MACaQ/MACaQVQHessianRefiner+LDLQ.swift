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
        let entries = layout == .residual2x8 ? codebook.dim(1) : codebook.dim(0)
        let whitened = precomputeWhitenedCodebooks(codebook: codebook, vecInv: factor.vecInv, layout: layout)
        let spec = LDLQChunkSpec(
            factor: factor, codebook: codebook, whitened: whitened,
            groupSize: groupSize, blockW: blockW, layout: layout)
        let chunkRows = options.chunkRows(rows: rows, columns: cols, entries: entries)
        var (codeChunks, scaleChunks) = ([MLXArray](), [MLXArray]())
        for r0 in stride(from: 0, to: rows, by: chunkRows) {
            let chunk = quantizeLDLQRowChunk(wChunk: wF32[r0 ..< min(rows, r0 + chunkRows)], spec: spec)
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

    fileprivate struct WhitenedCodebooks {
        let primaryW: [MLXArray]
        let primarySq: [MLXArray]
        let secondaryW: [MLXArray]?
        let secondarySq: [MLXArray]?
    }

    fileprivate struct LDLQChunkSpec {
        let factor: LDLQFactors
        let codebook: MLXArray
        let whitened: WhitenedCodebooks?
        let groupSize: Int
        let blockW: Int
        let layout: MACaQVQLayout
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
    package static let maxWhitenedPrecomputeFloats = 16_777_216

    package static func shouldPrecomputeWhitenedCodebooks(
        vectorCount: Int, entries: Int, vectorDim: Int, tables: Int
    ) -> Bool {
        guard vectorCount > 0, entries > 0, entries <= 1024, vectorDim > 0, tables > 0,
              vectorDim < maxWhitenedPrecomputeFloats / entries else { return false }
        let perTable = entries * (vectorDim + 1)
        guard perTable > 0, tables <= maxWhitenedPrecomputeFloats / perTable else { return false }
        return vectorCount <= maxWhitenedPrecomputeFloats / (perTable * tables)
    }
}

private extension MACaQVQHessianRefiner {
    static func precomputeWhitenedCodebooks(
        codebook: MLXArray, vecInv: [MLXArray], layout: MACaQVQLayout
    ) -> WhitenedCodebooks? {
        guard !layout.isSigned, !vecInv.isEmpty else { return nil }
        let tables = layout == .residual2x8 ? 2 : 1
        let entries = layout == .residual2x8 ? codebook.dim(1) : codebook.dim(0)
        guard shouldPrecomputeWhitenedCodebooks(
            vectorCount: vecInv.count, entries: entries, vectorDim: layout.vectorDim, tables: tables
        ) else { return nil }
        let invBatch = stacked(vecInv, axis: 0)
        if layout == .residual2x8 {
            let (p0, s0) = buildWhitenedTable(codebook[0].asType(.float32), invBatch: invBatch)
            let (p1, s1) = buildWhitenedTable(codebook[1].asType(.float32), invBatch: invBatch)
            return WhitenedCodebooks(primaryW: p0, primarySq: s0, secondaryW: p1, secondarySq: s1)
        }
        let (p0, s0) = buildWhitenedTable(codebook.asType(.float32), invBatch: invBatch)
        return WhitenedCodebooks(primaryW: p0, primarySq: s0, secondaryW: nil, secondarySq: nil)
    }

    private static func buildWhitenedTable(_ cb: MLXArray, invBatch: MLXArray) -> ([MLXArray], [MLXArray]) {
        let (count, k) = (invBatch.dim(0), cb.dim(0))
        let cbW = matmul(cb.expandedDimensions(axis: 0), invBatch)
        let cbSq = (cbW * cbW).sum(axis: -1).reshaped(count, 1, k)
        eval(cbW, cbSq)
        var (ws, sqs) = ([MLXArray](), [MLXArray]())
        ws.reserveCapacity(count)
        sqs.reserveCapacity(count)
        for i in 0 ..< count {
            ws.append(cbW[i])
            sqs.append(cbSq[i])
        }
        return (ws, sqs)
    }

    static func quantizeLDLQRowChunk(
        wChunk: MLXArray, spec: LDLQChunkSpec
    ) -> (rawCodes: MLXArray, scales: MLXArray) {
        let (rows, cols, d, cbF) = (wChunk.dim(0), wChunk.dim(1), spec.layout.vectorDim, spec.codebook.asType(.float32))
        let limit = Float(Float16.greatestFiniteMagnitude)
        let evalStride = spec.blockW >= 64 ? 2 : 4
        var (wRem, curScale) = (wChunk, MLXArray.ones([rows, 1], dtype: .bfloat16))
        var (blockCodes, groupScales) = ([MLXArray](), [MLXArray]())
        for bIdx in 0 ..< (cols / spec.blockW) {
            let (bStart, bEnd, nVec) = (bIdx * spec.blockW, (bIdx + 1) * spec.blockW, spec.blockW / d)
            if bStart.isMultiple(of: spec.groupSize) {
                let grp = wRem[0..., 0 ..< spec.groupSize]
                curScale = minimum(maximum(sqrt(mean(grp * grp, axis: -1, keepDims: true)), Float(1e-6)), limit).asType(.bfloat16)
                groupScales.append(curScale)
            }
            var (wBlk, errVecs) = (wRem[0..., 0 ..< spec.blockW], [MLXArray]())
            for lv in 0 ..< nVec {
                let (gVec, gCol0, gCol1) = ((bStart / d) + lv, bStart + lv * d, bStart + (lv + 1) * d)
                let wVec = wBlk[0..., 0 ..< d]
                let sub = assignLDLQVector(weight: wVec, scales: curScale, codebook: cbF, spec: spec, gVec: gVec)
                blockCodes.append(sub.codes)
                let qVec = sub.unit * curScale.asType(.float32)
                let eVec = matmul(wVec - qVec, spec.factor.vecInv[gVec])
                errVecs.append(eVec)
                if lv + 1 < nVec { wBlk = wBlk[0..., d...] - matmul(eVec, spec.factor.uF32[gCol0 ..< gCol1, gCol1 ..< bEnd]) }
            }
            if bEnd < cols {
                let errBlk = errVecs.count == 1 ? errVecs[0] : concatenated(errVecs, axis: 1)
                wRem = wRem[0..., spec.blockW...] - matmul(errBlk, spec.factor.uF32[bStart ..< bEnd, bEnd ..< cols])
                if (bIdx + 1).isMultiple(of: evalStride) { eval(wRem) }
            }
        }
        let (rawCodes, scales) = (concatenated(blockCodes, axis: 1), concatenated(groupScales, axis: 1))
        eval(rawCodes, scales)
        return (rawCodes, scales)
    }
}

private extension MACaQVQHessianRefiner {
    private static func assignLDLQVector(
        weight: MLXArray, scales: MLXArray, codebook: MLXArray, spec: LDLQChunkSpec, gVec: Int
    ) -> (codes: MLXArray, unit: MLXArray) {
        if spec.layout == .sign4U8 {
            let scale = scales.asType(.float32)
            let normalized = weight / which(abs(scale) .> Float(1e-12), scale, Float(1))
            if let result = MACaQVectorAssignment.signed4(
                normalized: normalized, codebook: codebook, diagonal: spec.factor.vecEffDiag[gVec]
            ) {
                return result
            }
        }
        let a = assignWhitenedForLayout(weight: weight, scales: scales, codebook: codebook, spec: spec, gVec: gVec)
        return (
            rawCodesFromAssignment(a, layout: spec.layout),
            reconstructedUnit(assigned: a, codebook: codebook, layout: spec.layout, rows: weight.dim(0), cols: weight.dim(1))
        )
    }

    private static func assignWhitenedForLayout(
        weight: MLXArray, scales: MLXArray, codebook: MLXArray, spec: LDLQChunkSpec, gVec: Int
    ) -> LayoutAssignment {
        let invFactor = spec.factor.vecInv[gVec]
        if spec.layout.isSigned {
            return assignForLayout(
                weight: weight, scales: scales, codebook: codebook, hDiag: spec.factor.vecEffDiag[gVec], layout: spec.layout)
        }
        let rows = weight.dim(0)
        let sF = scales.asType(.float32)
        let normW = matmul(weight / which(abs(sF) .> Float(1e-12), sF, Float(1)), invFactor)
        if spec.layout == .residual2x8 {
            let (cb0W, sq0, cb1W, sq1) = resolveResidualWhitened(
                codebook: codebook, invFactor: invFactor, whitened: spec.whitened, gVec: gVec)
            if let ids = MACaQVectorAssignment.nearestResidual(
                weighted: normW, primary: cb0W, primaryPenalty: sq0, secondary: cb1W, secondaryPenalty: sq1
            ) {
                return LayoutAssignment(primary: ids.primary, secondary: ids.secondary, negMask: nil, signFactors: nil)
            }
            var c0 = nearestWhitenedPrecomputed(xW: normW, codebookW: cb0W, sq: sq0)
            var c1 = nearestWhitenedPrecomputed(xW: normW - cb0W.take(c0, axis: 0), codebookW: cb1W, sq: sq1)
            c0 = nearestWhitenedPrecomputed(xW: normW - cb1W.take(c1, axis: 0), codebookW: cb0W, sq: sq0)
            c1 = nearestWhitenedPrecomputed(xW: normW - cb0W.take(c0, axis: 0), codebookW: cb1W, sq: sq1)
            return LayoutAssignment(primary: c0.reshaped(rows, 1), secondary: c1.reshaped(rows, 1), negMask: nil, signFactors: nil)
        }
        let cbW = spec.whitened?.primaryW[gVec] ?? matmul(codebook.asType(.float32), invFactor)
        let sq = spec.whitened?.primarySq[gVec] ?? (cbW * cbW).sum(axis: -1).reshaped(1, cbW.dim(0))
        let c0 = nearestWhitenedPrecomputed(xW: normW, codebookW: cbW, sq: sq)
        return LayoutAssignment(primary: c0.reshaped(rows, 1), secondary: nil, negMask: nil, signFactors: nil)
    }

    private static func resolveResidualWhitened(
        codebook: MLXArray, invFactor: MLXArray, whitened: WhitenedCodebooks?, gVec: Int
    ) -> (MLXArray, MLXArray, MLXArray, MLXArray) {
        if let whitened, let cb1W = whitened.secondaryW?[gVec], let sq1 = whitened.secondarySq?[gVec] {
            return (whitened.primaryW[gVec], whitened.primarySq[gVec], cb1W, sq1)
        }
        let cb0W = matmul(codebook[0].asType(.float32), invFactor)
        let cb1W = matmul(codebook[1].asType(.float32), invFactor)
        let sq0 = (cb0W * cb0W).sum(axis: -1).reshaped(1, cb0W.dim(0))
        let sq1 = (cb1W * cb1W).sum(axis: -1).reshaped(1, cb1W.dim(0))
        return (cb0W, sq0, cb1W, sq1)
    }

    private static func nearestWhitenedPrecomputed(xW: MLXArray, codebookW: MLXArray, sq: MLXArray) -> MLXArray {
        if let fast = MACaQVectorAssignment.nearest(weighted: xW, codebook: codebookW, penalty: sq) {
            return fast
        }
        let (rows, k) = (xW.dim(0), codebookW.dim(0))
        if k <= 1024 {
            return argMin(sq - Float(2) * matmul(xW, codebookW.T), axis: -1).asType(.int32)
        }
        var bestS = MLXArray.full([rows], values: MLXArray(Float.infinity), dtype: .float32)
        var bestI = MLXArray.zeros([rows], dtype: .int32)
        for c0 in stride(from: 0, to: k, by: 1024) {
            let c1 = min(k, c0 + 1024)
            let sc = sq[0..., c0 ..< c1] - Float(2) * matmul(xW, codebookW[c0 ..< c1].T)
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
