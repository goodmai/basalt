import BasaltCore
import Foundation
import MLX

package struct D4S4HessianConfig: Sendable, Equatable {
    package var calibrationBatches = 16
    package var calibrationSeqLen = 256
    package var blockGroupSize = 4
    package var maxHessianBytes = 2_400_000_000
    package var damp: Double = 0.15
    package var flipSweeps = 0
    package var flipTopK = 16
    package var emSteps = 1
    package var rowChunkElements = 8_388_608

    package init() {}
}

package struct D4S4EncodedProjection {
    package let codes: MLXArray
    package let rowScales: MLXArray
    package let ladderIndices: MLXArray
    package let ladder: MLXArray
    package let table: MLXArray
    package let hadamardFactors: MLXArray

    var storage: D4S4Storage {
        D4S4Storage(
            codes: codes, rowScales: rowScales, indices: ladderIndices,
            ladder: ladder, table: table, hadamardFactors: hadamardFactors)
    }

    package func serialized(base: String) -> [String: MLXArray] {
        [
            "\(base).codes": codes,
            "\(base).row_scales": rowScales,
            "\(base).ladder_indices": ladderIndices,
            "\(base).ladder": ladder,
            "\(base).table": table,
            "\(base).output_hadamard_factors": hadamardFactors,
        ]
    }

    func toCalibratedPayload(signs: [Float]) -> D4S4CalibratedPayload {
        eval(codes, rowScales, ladderIndices, ladder, table)
        return D4S4CalibratedPayload(
            codes: codes.asArray(UInt8.self),
            rowScales: rowScales.asArray(Float.self),
            ladderIndices: ladderIndices.asArray(UInt8.self),
            ladder: ladder.asArray(Float16.self),
            table: table.asArray(Int8.self),
            hadamardSigns: signs,
            rows: codes.dim(0),
            columns: codes.dim(1) * D4S4Constants.valuesPerCode)
    }
}

package struct D4S4CalibratedPayload: Sendable, Equatable {
    package let codes: [UInt8]
    package let rowScales: [Float]
    package let ladderIndices: [UInt8]
    package let ladder: [Float16]
    package let table: [Int8]
    package let hadamardSigns: [Float]
    package let rows: Int
    package let columns: Int

    package func serialized(base: String) -> [String: MLXArray] {
        [
            "\(base).codes": MLXArray(codes, [rows, columns / D4S4Constants.valuesPerCode]),
            "\(base).row_scales": MLXArray(rowScales, [rows]),
            "\(base).ladder_indices": MLXArray(ladderIndices, [rows, columns / D4S4Constants.columnsPerLadderIndexByte]),
            "\(base).ladder": MLXArray(ladder, [D4S4Constants.ladderSize]),
            "\(base).table": MLXArray(table, [D4S4Constants.codebookSize, D4S4Constants.valuesPerCode]),
            "\(base).output_hadamard_factors": MLXArray(hadamardSigns, [columns]).asType(.bfloat16),
        ]
    }
}

package enum D4S4HessianEncoder {
    struct QuantCandidate {
        let codes: MLXArray
        let rowScales: MLXArray
        let ladderIndices: MLXArray
    }

    private struct TableFit {
        let table: MLXArray
        let unitDivisor: Float
    }

    package static func quantizeProjection(
        weight: MLXArray,
        hessian: MLXArray?,
        seedKey: String,
        config: D4S4HessianConfig = D4S4HessianConfig(),
        sampleCount: Int? = nil
    ) throws(BasaltError) -> D4S4EncodedProjection {
        guard weight.ndim == 2 else {
            throw .modelConfigurationInvalid(path: seedKey, reason: "D4S4 expects 2D weight, got rank \(weight.ndim)")
        }
        let (rows, cols) = (weight.dim(0), weight.dim(1))
        guard rows > 0, cols > 0, cols.isMultiple(of: D4S4Constants.columnsPerLadderIndexByte) else {
            throw .modelConfigurationInvalid(
                path: seedKey,
                reason: "D4S4 requires positive rows and columns divisible by \(D4S4Constants.columnsPerLadderIndexByte), got \(rows)x\(cols)")
        }
        let rawF32 = toFloat32(weight)
        let finiteMask = MLX.all(MLX.isFinite(rawF32))
        eval(finiteMask)
        guard finiteMask.item(Bool.self) else {
            throw .modelConfigurationInvalid(path: seedKey, reason: "D4S4 quantization rejects non-finite (NaN/Inf) weights")
        }
        let signs = D4S4MathCore.hadamardSigns(columns: cols, seedKey: seedKey)
        let factors = MLXArray(signs, [cols]).asType(.bfloat16)
        let wRot = FusedKroneckerRHT.blockHadamardForward(
            rawF32, signs: factors, blockSize: D4S4Constants.hadamardBlockSize)
        eval(wRot, factors)
        guard let hRot = rotateHessianIfValid(hessian, factors: factors, cols: cols) else {
            return try encodeWeightOnly(wRot: wRot, factors: factors)
        }
        return encodeWithHessian(
            wRot: wRot, hRot: hRot, factors: factors, seedKey: seedKey, config: config, sampleCount: sampleCount)
    }

    package static func effectiveDamp(baseDamp: Double, cols: Int, sampleCount: Int?) -> Double {
        let base = max(1e-5, baseDamp.isFinite ? baseDamp : 0.15)
        guard let sampleCount, sampleCount > 0 else { return base }
        let sampleFloor = min(0.50, 0.12 * Double(max(1, cols)) / Double(sampleCount))
        return max(base, sampleFloor)
    }

    static func regularizeHessian(_ hRot: MLXArray, cols: Int, damp: Double) -> MLXArray {
        let diagMean = diagonal(hRot).mean()
        eval(diagMean)
        let shift = Float(damp * max(1e-30, Double(diagMean.item(Float.self))))
        let hReg = hRot + shift * eye(cols, dtype: .float32)
        eval(hReg)
        return hReg
    }

    private static func toFloat32(_ array: MLXArray) -> MLXArray {
        array.asType(.float32, stream: array.dtype == .float64 ? .cpu : .default)
    }

    private static func rotateHessianIfValid(_ hessian: MLXArray?, factors: MLXArray, cols: Int) -> MLXArray? {
        guard let hessian, hessian.ndim == 2, hessian.dim(0) == cols, hessian.dim(1) == cols else { return nil }
        let hf = toFloat32(hessian)
        let hSym = Float(0.5) * (hf + hf.T)
        let h1 = FusedKroneckerRHT.blockHadamardForward(
            hSym, signs: factors, blockSize: D4S4Constants.hadamardBlockSize)
        let hRot = FusedKroneckerRHT.blockHadamardForward(
            h1.T, signs: factors, blockSize: D4S4Constants.hadamardBlockSize).T
        let hSymRot = Float(0.5) * (hRot + hRot.T)
        let diagPeak = maximum(diagonal(hSymRot), Float(0)).max()
        let ok = MLX.all(MLX.isFinite(hSymRot))
        eval(hSymRot, diagPeak, ok)
        guard ok.item(Bool.self), diagPeak.item(Float.self) > 1e-30 else { return nil }
        return hSymRot
    }

    private static func encodeWeightOnly(wRot: MLXArray, factors: MLXArray) throws(BasaltError) -> D4S4EncodedProjection {
        let (rows, cols) = (wRot.dim(0), wRot.dim(1))
        let quantized = try D4S4MathCore.quantizeRows(wRot.asArray(Float.self), rows: rows, columns: cols)
        let ladderF16 = quantized.ladder.map(Float16.init)
        return D4S4EncodedProjection(
            codes: MLXArray(quantized.codes, [rows, cols / D4S4Constants.valuesPerCode]),
            rowScales: MLXArray(quantized.rowScales, [rows]),
            ladderIndices: MLXArray(quantized.ladderIndices, [rows, cols / D4S4Constants.columnsPerLadderIndexByte]),
            ladder: MLXArray(ladderF16, [D4S4Constants.ladderSize]),
            table: MLXArray(quantized.table, [D4S4Constants.codebookSize, D4S4Constants.valuesPerCode]),
            hadamardFactors: factors)
    }

    private static func encodeWithHessian(
        wRot: MLXArray, hRot: MLXArray, factors: MLXArray, seedKey: String,
        config: D4S4HessianConfig, sampleCount: Int?
    ) -> D4S4EncodedProjection {
        let cols = wRot.dim(1)
        let effDamp = effectiveDamp(baseDamp: config.damp, cols: cols, sampleCount: sampleCount)
        let hReg = regularizeHessian(hRot, cols: cols, damp: effDamp)
        let hDiag = MACaQVQHessianRefiner.extractHessianDiag(hReg, cols: cols)
        let fit = fitInt8Codebook(wRot: wRot, hDiag: hDiag, seed: hashSeed(seedKey), emSteps: config.emSteps)
        let ladder = fitAdaptiveLadder(wRot: wRot)
        let ladderF = ladder.asType(.float32)
        let tableF = fit.table.asType(.float32)
        let baseline = quantizeDiagonalBaseline(
            wRot: wRot, hRot: hReg, hDiag: hDiag, tableF: tableF, ladderF: ladderF, unitDivisor: fit.unitDivisor)
        var chosen = baseline
        var ldlqConfig = config
        ldlqConfig.damp = effDamp
        if let ldlq = quantizeBlockLDLQ(
            wRot: wRot, hRot: hRot, tableF: tableF, ladderF: ladderF,
            unitDivisor: fit.unitDivisor, config: ldlqConfig) {
            let laddered = refineLadderIndices(
                candidate: ldlq, wRot: wRot, hRot: hReg, tableF: tableF, ladderF: ladderF)
            let polished = flipPolish(
                candidate: laddered, wRot: wRot, hRot: hReg, tableF: tableF, ladderF: ladderF, config: ldlqConfig)
            let refitScales = refitRowScales(
                wRot: wRot, candidate: polished, ladderF: ladderF, tableF: tableF, hRot: hReg)
            let finalCand = QuantCandidate(
                codes: polished.codes, rowScales: refitScales, ladderIndices: polished.ladderIndices)
            chosen = selectBetterRows(
                baseline: baseline, candidate: finalCand, wRot: wRot, hRot: hReg, ladderF: ladderF, tableF: tableF)
        }
        return D4S4EncodedProjection(
            codes: chosen.codes, rowScales: chosen.rowScales, ladderIndices: chosen.ladderIndices,
            ladder: ladder, table: fit.table, hadamardFactors: factors)
    }

    private static func hashSeed(_ text: String) -> UInt64 {
        var h: UInt64 = 0xcbf2_9ce4_8422_2325
        for byte in text.utf8 {
            h ^= UInt64(byte)
            h &*= 0x0000_0100_0000_01b3
        }
        return h == 0 ? 0x9e37_79b9_7f4a_7c15 : h
    }
}

private extension D4S4HessianEncoder {
    private static func centeredTableFit() -> TableFit {
        TableFit(
            table: MLXArray(D4S4Codebook.centered, [D4S4Constants.codebookSize, D4S4Constants.valuesPerCode]),
            unitDivisor: 1.39)
    }

    private static func fitInt8Codebook(wRot: MLXArray, hDiag: MLXArray, seed: UInt64, emSteps: Int) -> TableFit {
        let (rows, cols) = (wRot.dim(0), wRot.dim(1))
        let groups = cols / D4S4Constants.columnsPerLadderScale
        let grouped = wRot.reshaped(rows, groups, D4S4Constants.columnsPerLadderScale)
        let gRMS = maximum(sqrt(mean(grouped * grouped, axis: -1, keepDims: true)), Float(1e-6))
        let vecs = (grouped / gRMS).reshaped(-1, D4S4Constants.valuesPerCode)
        let total = vecs.dim(0)
        guard total >= D4S4Constants.codebookSize - 1 else { return centeredTableFit() }
        let targetK = D4S4Constants.codebookSize - 1
        var rng = SplitMix64(seed: seed)
        let cap = max(targetK, 49_152)
        let samples = total > cap
            ? vecs.take(MLXArray(EMeansCore.sampleUniqueIndices(count: total, k: cap, rng: &rng)), axis: 0)
            : vecs
        eval(samples)
        var cfg = EMeansConfig(clusters: targetK, epochs: 2.5, finalizer: .lastEpochMean, seed: seed)
        if samples.dim(0) < targetK * 2 { cfg.revivalInterval = 0 }
        guard let result = try? EMeans.fit(samples, config: cfg, denseClusterLimit: targetK) else {
            return centeredTableFit()
        }
        var cb = concatenated([MLXArray.zeros([1, 4], dtype: .float32), result.centroids.asType(.float32)], axis: 0)
        if emSteps > 0 {
            cb = refineCodebookEM(cb: cb, wRot: wRot, gRMS: gRMS, hDiag: hDiag, steps: emSteps)
        }
        let clean = which(isFinite(cb), cb, Float(0))
        let maxAbs = abs(clean).max()
        eval(clean, maxAbs)
        let peak = maxAbs.item(Float.self)
        guard peak.isFinite, peak > 1e-6 else { return centeredTableFit() }
        let qScale = Float(127.0) / peak
        let i8 = clip(MLX.round(clean * qScale), min: Float(-127), max: Float(127)).asType(.int8)
        eval(i8)
        return TableFit(table: i8, unitDivisor: qScale)
    }

    static func refineCodebookEM(
        cb: MLXArray, wRot: MLXArray, gRMS: MLXArray, hDiag: MLXArray, steps: Int
    ) -> MLXArray {
        let (rows, cols) = (wRot.dim(0), wRot.dim(1))
        let numVecs = cols / D4S4Constants.valuesPerCode
        let scaleVec = repeated(gRMS.squeezed(axis: -1), count: 16, axis: -1)
        let norm3D = (wRot.reshaped(rows, cols / 64, 64) / gRMS).reshaped(rows, numVecs, 4)
        let hVec = hDiag.reshaped(numVecs, 4)
        let hBroad = broadcast(hVec.expandedDimensions(axis: 0), to: [rows, numVecs, 4]).reshaped(-1, 4)
        let sFlat = scaleVec.reshaped(-1, 1)
        let wFlat = wRot.reshaped(-1, 4)
        let hs = hBroad * sFlat
        let contributions = concatenated([hs * wFlat, hs * sFlat], axis: -1)
        let zeroRow = MLXArray.zeros([1, 4], dtype: .float32)
        var current = cb
        for _ in 0 ..< steps {
            let codes = MACaQVQHessianRefiner.assignHessianWeighted(
                vectors: norm3D, codebook: current, hVec: hVec).reshaped(-1)
            let sums = codebookSums(contributions, codes: codes)
            let numer = sums[0..., ..<4]
            let denom = sums[0..., 4...]
            let ratio = numer / maximum(denom, Float(1e-12))
            let updated = which(isFinite(ratio) .&& (denom .> Float(1e-12)), ratio, current)
            current = concatenated([zeroRow, updated[1...]], axis: 0)
            eval(current)
        }
        return current
    }

    static func fitAdaptiveLadder(wRot: MLXArray) -> MLXArray {
        let (rows, cols) = (wRot.dim(0), wRot.dim(1))
        let groups = cols / D4S4Constants.columnsPerLadderScale
        let grouped = wRot.reshaped(rows, groups, D4S4Constants.columnsPerLadderScale)
        let gRMS = maximum(sqrt(mean(grouped * grouped, axis: -1)), Float(1e-12))
        let rowMax = maximum(gRMS.max(axis: -1, keepDims: true), Float(1e-12))
        let ratios = (gRMS / rowMax).reshaped(-1)
        eval(ratios)
        let host = ratios.asArray(Float.self)
        let step = max(1, host.count / 4096)
        var sample: [Float] = []
        sample.reserveCapacity(min(host.count, 4096))
        for i in stride(from: 0, to: host.count, by: step) where host[i].isFinite && host[i] > 0 {
            sample.append(host[i])
        }
        sample.sort()
        let p02 = sample.isEmpty ? Float(0.0625) : sample[sample.count / 50]
        let lo = Double(min(Float(0.40), max(Float(0.0625), p02 * 0.65)))
        var rungs = (0 ..< D4S4Constants.ladderSize).map { idx in
            Float16(lo * Foundation.pow(1.0 / lo, Double(idx) / Double(D4S4Constants.ladderSize - 1)))
        }
        rungs[D4S4Constants.ladderSize - 1] = Float16(1.0)
        return MLXArray(rungs, [D4S4Constants.ladderSize])
    }

    static func initialRowScales(wRot: MLXArray, unitDivisor: Float, headroom: Float) -> MLXArray {
        let (rows, cols) = (wRot.dim(0), wRot.dim(1))
        let grouped = wRot.reshaped(rows, cols / 64, 64)
        let gRMS = sqrt(mean(grouped * grouped, axis: -1))
        let rowMax = maximum(gRMS.max(axis: -1), Float(1e-12))
        let upper = (Float.greatestFiniteMagnitude / 128).nextDown
        return clip((rowMax * headroom) / max(unitDivisor, 1e-6), min: Float.leastNormalMagnitude, max: upper)
    }
}

extension D4S4HessianEncoder {
    static func codebookSums(_ values: MLXArray, codes: MLXArray) -> MLXArray {
        let k = D4S4Constants.codebookSize
        let ids = MLXArray((0 ..< k).map(Int32.init)).reshaped(k, 1)
        let chunk = 4_194_304 / k
        var sums = MLXArray.zeros([k, values.dim(1)], dtype: .float32)
        for start in stride(from: 0, to: codes.dim(0), by: chunk) {
            let range = start ..< min(start + chunk, codes.dim(0))
            let mask = (ids .== codes[range].expandedDimensions(axis: 0)).asType(.float32)
            sums = sums + matmul(mask, values[range])
        }
        return sums
    }

    static func dequantizeRotated(
        codes: MLXArray, rowScales: MLXArray, ladderIndices: MLXArray, ladderF: MLXArray, tableF: MLXArray
    ) -> MLXArray {
        let rows = codes.dim(0)
        let cols = codes.dim(1) * D4S4Constants.valuesPerCode
        let groups = cols / D4S4Constants.columnsPerLadderScale
        let bytes = ladderIndices.asType(.uint32)
        let unpacked = stacked([bytes & UInt32(15), (bytes >> UInt32(4)) & UInt32(15)], axis: -1)
            .reshaped(rows, groups)
            .asType(.int32)
        let scales = rowScales.expandedDimensions(axis: -1) * ladderF.take(unpacked, axis: 0)
        let vectors = tableF.take(codes.asType(.int32), axis: 0)
        let blocks = vectors.reshaped(rows, groups, D4S4Constants.columnsPerLadderScale)
        return (blocks * scales.expandedDimensions(axis: -1)).reshaped(rows, cols)
    }

    static func packLadderNibbles(_ unpacked: MLXArray) -> MLXArray {
        let (rows, groups) = (unpacked.dim(0), unpacked.dim(1))
        let pairs = unpacked.asType(.uint32).reshaped(rows, groups / 2, 2)
        let lo = pairs[0..., 0..., 0] & UInt32(15)
        let hi = (pairs[0..., 0..., 1] & UInt32(15)) << UInt32(4)
        return (lo | hi).asType(.uint8)
    }

    private static func quantizeDiagonalBaseline(
        wRot: MLXArray, hRot: MLXArray, hDiag: MLXArray, tableF: MLXArray, ladderF: MLXArray, unitDivisor: Float
    ) -> QuantCandidate {
        let (rows, cols) = (wRot.dim(0), wRot.dim(1))
        let groups = cols / D4S4Constants.columnsPerLadderScale
        let grouped = wRot.reshaped(rows, groups, D4S4Constants.columnsPerLadderScale)
        let gRMS = sqrt(mean(grouped * grouped, axis: -1))
        let initScales = initialRowScales(wRot: wRot, unitDivisor: unitDivisor, headroom: 1.0)
        let target = gRMS / maximum(initScales.expandedDimensions(axis: -1) * max(unitDivisor, 1e-6), Float(1e-12))
        let unpackedL = argMin(abs(target.expandedDimensions(axis: -1) - ladderF.reshaped(1, 1, 16)), axis: -1).asType(.int32)
        let packedL = packLadderNibbles(unpackedL)
        let gScales = initScales.expandedDimensions(axis: -1) * ladderF.take(unpackedL, axis: 0)
        let safeScale = maximum(gScales, Float(1e-12))
        let norm3D = (grouped / safeScale.expandedDimensions(axis: -1)).reshaped(rows, cols / 4, 4)
        let codes = MACaQVQHessianRefiner.assignHessianWeighted(
            vectors: norm3D, codebook: tableF, hVec: hDiag.reshaped(cols / 4, 4)).asType(.uint8)
        let initial = QuantCandidate(codes: codes, rowScales: initScales, ladderIndices: packedL)
        let refit = refitRowScales(wRot: wRot, candidate: initial, ladderF: ladderF, tableF: tableF, hRot: hRot)
        eval(codes, refit, packedL)
        return QuantCandidate(codes: codes, rowScales: refit, ladderIndices: packedL)
    }

    private static func refitRowScales(
        wRot: MLXArray, candidate: QuantCandidate, ladderF: MLXArray, tableF: MLXArray, hRot: MLXArray
    ) -> MLXArray {
        let rows = wRot.dim(0)
        let unit = dequantizeRotated(
            codes: candidate.codes, rowScales: MLXArray.ones([rows], dtype: .float32),
            ladderIndices: candidate.ladderIndices, ladderF: ladderF, tableF: tableF)
        let uh = matmul(unit, hRot)
        let numer = (wRot * uh).sum(axis: -1)
        let denom = (unit * uh).sum(axis: -1)
        let upper = (Float.greatestFiniteMagnitude / 128).nextDown
        let raw = numer / maximum(denom, Float(1e-12))
        let valid = isFinite(numer) .&& isFinite(denom) .&& (denom .> Float(1e-12)) .&& (numer .> Float(0)) .&& isFinite(raw)
        let refined = clip(which(valid, raw, candidate.rowScales), min: Float.leastNormalMagnitude, max: upper)
        eval(refined)
        return refined
    }

    private static func selectBetterRows(
        baseline: QuantCandidate, candidate: QuantCandidate,
        wRot: MLXArray, hRot: MLXArray, ladderF: MLXArray, tableF: MLXArray
    ) -> QuantCandidate {
        let dBase = dequantizeRotated(
            codes: baseline.codes, rowScales: baseline.rowScales,
            ladderIndices: baseline.ladderIndices, ladderF: ladderF, tableF: tableF) - wRot
        let dCand = dequantizeRotated(
            codes: candidate.codes, rowScales: candidate.rowScales,
            ladderIndices: candidate.ladderIndices, ladderF: ladderF, tableF: tableF) - wRot
        let rBase = (matmul(dBase, hRot) * dBase).sum(axis: -1)
        let rCand = (matmul(dCand, hRot) * dCand).sum(axis: -1)
        let better = isFinite(rCand) .&& (rCand .< rBase)
        let mask2D = better.expandedDimensions(axis: 1)
        let codes = which(mask2D, candidate.codes, baseline.codes)
        let scales = which(better, candidate.rowScales, baseline.rowScales)
        let indices = which(mask2D, candidate.ladderIndices, baseline.ladderIndices)
        eval(codes, scales, indices)
        return QuantCandidate(codes: codes, rowScales: scales, ladderIndices: indices)
    }
}

private extension D4S4HessianEncoder {
    struct LDLQFactors {
        let uF32: MLXArray
        let invAll: MLXArray
        let cbWAll: MLXArray
        let sqAll: MLXArray
    }

    static func computeLDLQFactors(
        hessian: MLXArray, cols: Int, damp: Double, tableF: MLXArray
    ) -> LDLQFactors? {
        guard let uF64 = try? Float64LazyBatchLDLQ.factor(hessian: hessian, damp: max(1e-5, damp)) else { return nil }
        let uHost: [Double] = Device.withDefaultDevice(.cpu) {
            let flat = contiguous(uF64).reshaped(-1)
            eval(flat)
            return flat.asArray(Double.self)
        }
        guard uHost.count == cols * cols, uHost.allSatisfy(\.isFinite) else { return nil }
        let vecCount = cols / 4
        var invHost: [Float] = []
        invHost.reserveCapacity(vecCount * 16)
        for v in 0 ..< vecCount {
            invHost.append(contentsOf: invertUpper4x4(uHost, offset: v * 4, fullDim: cols))
        }
        let invAll = MLXArray(invHost, [vecCount, 4, 4])
        let cbWAll = matmul(tableF.expandedDimensions(axis: 0), invAll)
        let sqAll = (cbWAll * cbWAll).sum(axis: -1)
        let uF32 = MLXArray(uHost.map(Float.init), [cols, cols])
        eval(uF32, invAll, cbWAll, sqAll)
        return LDLQFactors(uF32: uF32, invAll: invAll, cbWAll: cbWAll, sqAll: sqAll)
    }

    static func invertUpper4x4(_ uHost: [Double], offset: Int, fullDim cols: Int) -> [Float] {
        var inv = [Double](repeating: 0.0, count: 16)
        for i in stride(from: 3, through: 0, by: -1) {
            let dVal = uHost[(offset + i) * cols + (offset + i)]
            let invD = abs(dVal) > 1e-15 ? (1.0 / dVal) : 0.0
            inv[i * 4 + i] = invD
            if i + 1 < 4 {
                for j in (i + 1) ..< 4 {
                    var sum = 0.0
                    for p in (i + 1) ... j { sum += uHost[(offset + i) * cols + (offset + p)] * inv[p * 4 + j] }
                    inv[i * 4 + j] = -sum * invD
                }
            }
        }
        return inv.map(Float.init)
    }

    static func quantizeBlockLDLQ(
        wRot: MLXArray, hRot: MLXArray, tableF: MLXArray, ladderF: MLXArray,
        unitDivisor: Float, config: D4S4HessianConfig
    ) -> QuantCandidate? {
        let (rows, cols) = (wRot.dim(0), wRot.dim(1))
        guard let factor = computeLDLQFactors(
            hessian: hRot, cols: cols, damp: config.damp, tableF: tableF) else { return nil }
        let rowScales = initialRowScales(wRot: wRot, unitDivisor: unitDivisor, headroom: 1.10)
        let chunkRows = max(1, min(rows, config.rowChunkElements / max(1, cols)))
        var (codeChunks, idxChunks) = ([MLXArray](), [MLXArray]())
        for r0 in stride(from: 0, to: rows, by: chunkRows) {
            let r1 = min(rows, r0 + chunkRows)
            let chunk = quantizeLDLQChunk(
                wChunk: wRot[r0 ..< r1], rowScale: rowScales[r0 ..< r1].expandedDimensions(axis: 1),
                factor: factor, tableF: tableF, ladderF: ladderF, unitDivisor: unitDivisor)
            codeChunks.append(chunk.codes)
            idxChunks.append(chunk.ladderIndices)
        }
        let codes = codeChunks.count == 1 ? codeChunks[0] : concatenated(codeChunks, axis: 0)
        let indices = idxChunks.count == 1 ? idxChunks[0] : concatenated(idxChunks, axis: 0)
        eval(codes, indices, rowScales)
        return QuantCandidate(codes: codes, rowScales: rowScales, ladderIndices: indices)
    }

    static func quantizeLDLQChunk(
        wChunk: MLXArray, rowScale: MLXArray, factor: LDLQFactors,
        tableF: MLXArray, ladderF: MLXArray, unitDivisor: Float
    ) -> (codes: MLXArray, ladderIndices: MLXArray) {
        let cols = wChunk.dim(1)
        let groups = cols / D4S4Constants.columnsPerLadderScale
        let denomScale = maximum(rowScale * max(unitDivisor, 1e-6), Float(1e-12))
        var wRem = wChunk
        var vecCodes: [MLXArray] = []
        var groupIndices: [MLXArray] = []
        vecCodes.reserveCapacity(cols / 4)
        groupIndices.reserveCapacity(groups)
        for g in 0 ..< groups {
            let (gStart, gEnd) = (g * 64, (g + 1) * 64)
            var wGrp = wRem[0..., 0 ..< 64]
            let blkRMS = sqrt(mean(wGrp * wGrp, axis: -1, keepDims: true))
            let lIdx = argMin(abs((blkRMS / denomScale) - ladderF.reshaped(1, 16)), axis: -1).asType(.int32)
            groupIndices.append(lIdx)
            let step = maximum(rowScale * ladderF.take(lIdx, axis: 0).expandedDimensions(axis: 1), Float(1e-12))
            var errVecs: [MLXArray] = []
            errVecs.reserveCapacity(16)
            for lv in 0 ..< 16 {
                let (gVec, gCol0, gCol1) = (g * 16 + lv, gStart + lv * 4, gStart + (lv + 1) * 4)
                let wVec = wGrp[0..., 0 ..< 4]
                let inv4 = factor.invAll[gVec]
                let cbW = factor.cbWAll[gVec]
                let sq = factor.sqAll[gVec].reshaped(1, D4S4Constants.codebookSize)
                let xW = matmul(wVec / step, inv4)
                let code = argMin(sq - Float(2) * matmul(xW, cbW.T), axis: -1).asType(.int32)
                vecCodes.append(code.asType(.uint8))
                let qVec = tableF.take(code, axis: 0) * step
                let eVec = matmul(wVec - qVec, inv4)
                errVecs.append(eVec)
                if lv + 1 < 16 {
                    wGrp = wGrp[0..., 4...] - matmul(eVec, factor.uF32[gCol0 ..< gCol1, gCol1 ..< gEnd])
                }
            }
            if gEnd < cols {
                let errGrp = concatenated(errVecs, axis: 1)
                wRem = wRem[0..., 64...] - matmul(errGrp, factor.uF32[gStart ..< gEnd, gEnd ..< cols])
                if (g + 1).isMultiple(of: 2) { eval(wRem) }
            }
        }
        let codes = stacked(vecCodes, axis: 1)
        let packedL = packLadderNibbles(stacked(groupIndices, axis: 1))
        eval(codes, packedL)
        return (codes, packedL)
    }
}
