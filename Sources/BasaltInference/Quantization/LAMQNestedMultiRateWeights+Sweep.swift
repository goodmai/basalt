import BasaltCore
import Foundation
import MLX

extension LAMQNestedMultiRateWeights {
    private struct SweepSpec {
        let rows: Int
        let cols: Int
        let rateCount: Int
        let levelCount: Int
        let uHost: [Double]
        let tablesHost: [Double]
        let weights: [Double]
    }

    package static func multirateSweep(
        matrix: MLXArray,
        hessian: MLXArray? = nil,
        tables: MLXArray,
        weights: [Double],
        damp: Double = 0.01
    ) throws(BasaltError) -> MLXArray {
        try validateSweepInputs(matrix: matrix, hessian: hessian, tables: tables, weights: weights, damp: damp)
        guard let hessian else {
            return independentSweep(matrix: matrix, tables: tables, weights: weights)
        }
        return Device.withDefaultDevice(.cpu) {
            ldlqSweepCPU(matrix: matrix, hessian: hessian, tables: tables, weights: weights, damp: damp)
        }
    }

    private static func validateSweepInputs(
        matrix: MLXArray,
        hessian: MLXArray?,
        tables: MLXArray,
        weights: [Double],
        damp: Double
    ) throws(BasaltError) {
        guard matrix.ndim == 2, matrix.dim(0) > 0, matrix.dim(1) > 0 else {
            throw .invalidRequestStructure(details: "nested: multirateSweep expects non-empty 2D matrix, got \(matrix.shape)")
        }
        guard tables.ndim == 2, tables.dim(0) > 0, tables.dim(1) > 0, tables.dim(1) <= 256 else {
            throw .invalidRequestStructure(details: "nested: invalid tables shape \(tables.shape)")
        }
        guard weights.count == tables.dim(0),
              weights.allSatisfy({ $0.isFinite && $0 >= 0.0 }),
              weights.contains(where: { $0 > 0.0 }) else {
            throw .invalidRequestStructure(details: "nested: rate weights must match tables rows and have positive sum")
        }
        guard damp.isFinite && damp >= 0.0 else {
            throw .invalidRequestStructure(details: "nested: invalid damp \(damp)")
        }
        if let hessian {
            let n = matrix.dim(1)
            guard hessian.ndim == 2, hessian.dim(0) == n, hessian.dim(1) == n else {
                throw .invalidRequestStructure(details: "nested: hessian shape \(hessian.shape) must be [\(n), \(n)]")
            }
        }
    }

    private static func independentSweep(
        matrix: MLXArray,
        tables: MLXArray,
        weights: [Double]
    ) -> MLXArray {
        if Device.defaultDevice() == .gpu && (matrix.dtype == .float64 || tables.dtype == .float64) {
            return Device.withDefaultDevice(.cpu) {
                independentSweep(matrix: matrix, tables: tables, weights: weights)
            }
        }
        let rows = matrix.dim(0)
        let cols = matrix.dim(1)
        let rCount = tables.dim(0)
        let kCount = tables.dim(1)
        let wf = matrix.asType(.float32)
        let tf = tables.asType(.float32).reshaped([rCount, 1, 1, kCount])
        let wArr = MLXArray(weights.map(Float.init), [rCount, 1, 1, 1])
        var parts: [MLXArray] = []
        for start in stride(from: 0, to: rows, by: 128) {
            let end = min(rows, start + 128)
            let chunk = wf[start ..< end].reshaped([1, end - start, cols, 1])
            let cost = sum(wArr * square(chunk - tf), axis: 0)
            parts.append(argMin(cost, axis: -1).asType(.uint8))
        }
        return parts.count == 1 ? parts[0] : concatenated(parts, axis: 0)
    }

    private static func ldlqSweepCPU(
        matrix: MLXArray,
        hessian: MLXArray,
        tables: MLXArray,
        weights: [Double],
        damp: Double
    ) -> MLXArray {
        let rows = matrix.dim(0)
        let cols = matrix.dim(1)
        let rCount = tables.dim(0)
        let rm = rCount * rows
        let (uHost, u64, dead) = upperInverseCholesky(hessian: hessian, damp: damp)
        let mat64 = matrix.asType(.float64)
        let tab64 = tables.asType(.float64)
        eval(mat64, tab64)
        let spec = SweepSpec(
            rows: rows, cols: cols, rateCount: rCount, levelCount: tables.dim(1),
            uHost: uHost, tablesHost: tab64.asArray(Double.self), weights: weights)
        var tCol = buildReplicatedColumns(
            matHost: mat64.asArray(Double.self), rows: rows, cols: cols, rateCount: rCount, dead: dead)
        var indices = [UInt8](repeating: 0, count: rows * cols)
        for b0 in stride(from: 0, to: cols, by: 128) {
            let b1 = min(b0 + 128, cols)
            let zCol = runLazySweepBlock(tCol: &tCol, spec: spec, range: b0 ..< b1, indices: &indices)
            if b1 < cols {
                let uSub = u64[b0 ..< b1, b1 ..< cols]
                let zArr = MLXArray(zCol, [b1 - b0, rm])
                let upd = matmul(uSub.T, zArr, stream: .cpu)
                eval(upd)
                let updHost = upd.asArray(Double.self)
                let base = b1 * rm
                for idx in 0 ..< updHost.count { tCol[base + idx] -= updHost[idx] }
            }
        }
        return MLXArray(indices, [rows, cols])
    }
}

extension LAMQNestedMultiRateWeights {
    private static func buildReplicatedColumns(
        matHost: [Double],
        rows: Int,
        cols: Int,
        rateCount: Int,
        dead: [Bool]
    ) -> [Double] {
        let rm = rateCount * rows
        var tCol = [Double](repeating: 0.0, count: cols * rm)
        for col in 0 ..< cols where !dead[col] {
            let colBase = col * rm
            for row in 0 ..< rows {
                let val = matHost[row * cols + col]
                for r in 0 ..< rateCount {
                    tCol[colBase + r * rows + row] = val
                }
            }
        }
        return tCol
    }

    private static func runLazySweepBlock(
        tCol: inout [Double],
        spec: SweepSpec,
        range: Range<Int>,
        indices: inout [UInt8]
    ) -> [Double] {
        let rm = spec.rateCount * spec.rows
        var zCol = [Double](repeating: 0.0, count: range.count * rm)
        for j in range {
            let tBase = j * rm
            let zBase = (j - range.lowerBound) * rm
            let uDiag = spec.uHost[j * spec.cols + j]
            let invUDiag = abs(uDiag) > 1e-12 ? (1.0 / uDiag) : 0.0
            for row in 0 ..< spec.rows {
                let bestK = bestNestedIndex(tCol: tCol, tBase: tBase, row: row, spec: spec)
                indices[row * spec.cols + j] = UInt8(bestK)
                for r in 0 ..< spec.rateCount {
                    let target = tCol[tBase + r * spec.rows + row]
                    let recon = spec.tablesHost[r * spec.levelCount + bestK]
                    zCol[zBase + r * spec.rows + row] = (target - recon) * invUDiag
                }
            }
            for col in (j + 1) ..< range.upperBound {
                let uVal = spec.uHost[j * spec.cols + col]
                guard uVal != 0.0 else { continue }
                let colBase = col * rm
                for idx in 0 ..< rm { tCol[colBase + idx] -= zCol[zBase + idx] * uVal }
            }
        }
        return zCol
    }

    private static func bestNestedIndex(
        tCol: [Double],
        tBase: Int,
        row: Int,
        spec: SweepSpec
    ) -> Int {
        var bestK = 0
        var bestCost = Double.infinity
        for k in 0 ..< spec.levelCount {
            var cost = 0.0
            for r in 0 ..< spec.rateCount {
                let diff = tCol[tBase + r * spec.rows + row] - spec.tablesHost[r * spec.levelCount + k]
                cost += spec.weights[r] * diff * diff
            }
            if cost < bestCost {
                bestCost = cost
                bestK = k
            }
        }
        return bestK
    }

    private static func upperInverseCholesky(
        hessian: MLXArray,
        damp: Double
    ) -> (uHost: [Double], u64: MLXArray, dead: [Bool]) {
        let n = hessian.dim(0)
        let h64 = hessian.asType(.float64)
        let sym = 0.5 * (h64 + h64.T)
        eval(sym)
        var hHost = sym.asArray(Double.self)
        var dead = [Bool](repeating: false, count: n)
        var diagSum = 0.0
        for i in 0 ..< n {
            let d = hHost[i * n + i]
            if !d.isFinite || d <= 0.0 {
                dead[i] = true
                hHost[i * n + i] = 1.0
                diagSum += 1.0
            } else {
                diagSum += d
            }
        }
        let meanDiag = max(diagSum / Double(max(1, n)), 1e-12)
        let baseDamp = max(damp * meanDiag, 1e-10)
        let rev = MLXArray((0 ..< n).reversed().map(Int32.init))
        for mult in [1.0, 4.0, 16.0, 100.0] {
            if let factored = tryUpperInverseCholesky(hHost: hHost, n: n, shift: baseDamp * mult, rev: rev) {
                return (factored.uHost, factored.u64, dead)
            }
        }
        let eye64 = MLXArray.eye(n, dtype: .float64)
        eval(eye64)
        return (eye64.asArray(Double.self), eye64, dead)
    }

    private static func tryUpperInverseCholesky(
        hHost: [Double],
        n: Int,
        shift: Double,
        rev: MLXArray
    ) -> (uHost: [Double], u64: MLXArray)? {
        var dampedHost = hHost
        for i in 0 ..< n { dampedHost[i * n + i] += shift }
        let damped = MLXArray(dampedHost, [n, n])
        let hRev = damped.take(rev, axis: 0).take(rev, axis: 1)
        let lRev = MLXLinalg.cholesky(hRev, upper: false, stream: .cpu)
        let lFinite = all(isFinite(lRev))
        let minDiag = min(abs(lRev.diagonal()))
        eval(lRev, lFinite, minDiag)
        guard lFinite.item(Bool.self), minDiag.item(Double.self) > 1e-12 else {
            return nil
        }
        let uInvRev = MLXLinalg.triInv(lRev, upper: false, stream: .cpu)
        let u = uInvRev.take(rev, axis: 0).take(rev, axis: 1)
        let uFinite = all(isFinite(u))
        eval(u, uFinite)
        guard uFinite.item(Bool.self) else { return nil }
        return (u.asArray(Double.self), u)
    }
}
