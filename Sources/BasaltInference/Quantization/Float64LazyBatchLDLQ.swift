import Accelerate
import BasaltCore
import Foundation
import MLX

public enum Float64LazyBatchLDLQ: Sendable {
    public static func factor(
        hessian: MLXArray,
        damp: Double = 0.01
    ) throws(BasaltError) -> MLXArray {
        guard damp.isFinite, damp >= 0.0 else {
            throw .invalidRequestStructure(details: "ldlq factor requires finite non-negative damp, got \(damp)")
        }
        let prepared = try prepareSymmetrizedHessian(hessian)
        let k = prepared.dim
        let dampMultipliers: [Double] = [damp, 10.0 * damp, 100.0 * damp]
        var work = [Double](repeating: 0.0, count: k * k)
        for multiplier in dampMultipliers {
            work = prepared.sym
            let shift = multiplier * prepared.diagMean
            for i in 0 ..< k {
                work[i * k + i] += shift
            }
            if choleskyInvertAndUpperFactor(&work, dim: k) {
                return fromDoubleHost(work, shape: [k, k])
            }
        }
        throw .invalidRequestStructure(details: "Hessian is not positive definite even after 100x damping")
    }

    public static func round(
        matrix x: MLXArray,
        upperFactor u: MLXArray,
        levels: MLXArray,
        blockSize: Int = 128
    ) throws(BasaltError) -> (quantized: MLXArray, codes: MLXArray) {
        guard blockSize > 0 else {
            throw .invalidRequestStructure(details: "ldlq round requires blockSize > 0, got \(blockSize)")
        }
        var state = try buildRoundState(matrix: x, upperFactor: u, levels: levels, blockSize: blockSize)
        var a = 0
        while a < state.cols {
            let b = min(a + blockSize, state.cols)
            try processRoundBlock(start: a, end: b, state: &state)
            if b < state.cols {
                applyInterBlockUpdate(start: a, end: b, state: &state)
            }
            a = b
        }
        let shape = [state.rows, state.cols]
        return (
            quantized: fromDoubleHost(state.q, shape: shape),
            codes: fromInt32Host(state.codes, shape: shape)
        )
    }
}

private extension Float64LazyBatchLDLQ {
    struct RoundState {
        var x: [Double]
        var q: [Double]
        var codes: [Int32]
        var xbT: [Double]
        var errT: [Double]
        let u: [Double]
        let levels: [Double]
        let mids: [Double]
        let rows: Int
        let cols: Int
    }
}

private extension Float64LazyBatchLDLQ {
    static func prepareSymmetrizedHessian(
        _ hessian: MLXArray
    ) throws(BasaltError) -> (sym: [Double], diagMean: Double, dim: Int) {
        guard hessian.ndim == 2, hessian.dim(0) > 0, hessian.dim(0) == hessian.dim(1) else {
            throw .invalidRequestStructure(
                details: "ldlq factor requires non-empty square 2D Hessian, got shape \(hessian.shape)"
            )
        }
        let k = hessian.dim(0)
        var sym = toDoubleHost(hessian)
        guard sym.count == k * k, sym.allSatisfy(\.isFinite) else {
            throw .invalidRequestStructure(details: "ldlq factor Hessian contains non-finite entries")
        }
        for i in 0 ..< k {
            for j in (i + 1) ..< k {
                let avg = 0.5 * (sym[i * k + j] + sym[j * k + i])
                sym[i * k + j] = avg
                sym[j * k + i] = avg
            }
        }
        var diagSum = 0.0
        for i in 0 ..< k {
            diagSum += sym[i * k + i]
        }
        let diagMean = diagSum / Double(k)
        guard diagMean.isFinite, diagMean > 0.0 else {
            throw .invalidRequestStructure(details: "ldlq factor Hessian diagonal mean must be positive and finite")
        }
        return (sym, diagMean, k)
    }

    static func choleskyInvertAndUpperFactor(_ work: inout [Double], dim k: Int) -> Bool {
        var uplo: CChar = 76
        var n = Int32(k)
        var lda = Int32(k)
        var info: Int32 = 0
        work.withUnsafeMutableBufferPointer { buf in
            dpotrf_(&uplo, &n, buf.baseAddress, &lda, &info)
        }
        guard info == 0 else { return false }
        work.withUnsafeMutableBufferPointer { buf in
            dpotri_(&uplo, &n, buf.baseAddress, &lda, &info)
        }
        guard info == 0 else { return false }
        for col in 0 ..< k {
            for row in (col + 1) ..< k {
                work[row * k + col] = work[col * k + row]
            }
        }
        guard work.allSatisfy(\.isFinite) else { return false }
        work.withUnsafeMutableBufferPointer { buf in
            dpotrf_(&uplo, &n, buf.baseAddress, &lda, &info)
        }
        guard info == 0 else { return false }
        for row in 1 ..< k {
            for col in 0 ..< row {
                work[row * k + col] = 0.0
            }
        }
        return work.allSatisfy(\.isFinite)
    }
}

private extension Float64LazyBatchLDLQ {
    static func buildRoundState(
        matrix x: MLXArray,
        upperFactor u: MLXArray,
        levels: MLXArray,
        blockSize: Int
    ) throws(BasaltError) -> RoundState {
        guard x.ndim == 2, x.dim(0) > 0, x.dim(1) > 0 else {
            throw .invalidRequestStructure(details: "ldlq round requires non-empty 2D matrix, got shape \(x.shape)")
        }
        let m = x.dim(0)
        let k = x.dim(1)
        guard u.ndim == 2, u.dim(0) == k, u.dim(1) == k else {
            throw .invalidRequestStructure(
                details: "ldlq round requires upperFactor [\(k), \(k)], got shape \(u.shape)"
            )
        }
        guard levels.ndim == 1, levels.dim(0) > 0 else {
            throw .invalidRequestStructure(details: "ldlq round requires non-empty 1D levels, got shape \(levels.shape)")
        }
        let xHost = toDoubleHost(x)
        let uHost = toDoubleHost(u)
        let levelsHost = toDoubleHost(levels)
        guard xHost.allSatisfy(\.isFinite), uHost.allSatisfy(\.isFinite), levelsHost.allSatisfy(\.isFinite) else {
            throw .invalidRequestStructure(details: "ldlq round inputs must contain only finite values")
        }
        for i in 1 ..< levelsHost.count where levelsHost[i] < levelsHost[i - 1] {
            throw .invalidRequestStructure(details: "ldlq round requires sorted non-decreasing levels")
        }
        for j in 0 ..< k where uHost[j * k + j] == 0.0 {
            throw .invalidRequestStructure(details: "ldlq round upperFactor diagonal at \(j) must be non-zero")
        }
        var mids: [Double] = []
        if levelsHost.count > 1 {
            mids.reserveCapacity(levelsHost.count - 1)
            for i in 0 ..< (levelsHost.count - 1) {
                mids.append(0.5 * (levelsHost[i] + levelsHost[i + 1]))
            }
        }
        let maxBlock = min(blockSize, k)
        return RoundState(
            x: xHost,
            q: [Double](repeating: 0.0, count: m * k),
            codes: [Int32](repeating: 0, count: m * k),
            xbT: [Double](repeating: 0.0, count: maxBlock * m),
            errT: [Double](repeating: 0.0, count: maxBlock * m),
            u: uHost,
            levels: levelsHost,
            mids: mids,
            rows: m,
            cols: k
        )
    }

    static func processRoundBlock(start a: Int, end b: Int, state: inout RoundState) throws(BasaltError) {
        let w = b - a
        let m = state.rows
        let k = state.cols
        for j in 0 ..< w {
            let colOffset = j * m
            let srcCol = a + j
            for r in 0 ..< m {
                state.xbT[colOffset + r] = state.x[r * k + srcCol]
            }
        }
        for j in 0 ..< w {
            let globalCol = a + j
            let diag = state.u[globalCol * k + globalCol]
            let colOffset = j * m
            for r in 0 ..< m {
                let val = state.xbT[colOffset + r]
                guard val.isFinite else {
                    throw .invalidRequestStructure(details: "ldlq round encountered non-finite residual")
                }
                let code = bucketizeIndex(val, mids: state.mids)
                let qVal = state.levels[code]
                state.q[r * k + globalCol] = qVal
                state.codes[r * k + globalCol] = Int32(code)
                state.errT[colOffset + r] = (val - qVal) / diag
            }
            if j + 1 < w {
                updateIntraBlockColumns(j: j, width: w, start: a, state: &state)
            }
        }
    }

    static func updateIntraBlockColumns(j: Int, width w: Int, start a: Int, state: inout RoundState) {
        let m = state.rows
        let k = state.cols
        let globalRow = a + j
        let colOffset = j * m
        state.errT.withUnsafeBufferPointer { errBuf in
            state.xbT.withUnsafeMutableBufferPointer { xbBuf in
                guard let errBase = errBuf.baseAddress, let xbBase = xbBuf.baseAddress else { return }
                let errCol = errBase + colOffset
                for col in (j + 1) ..< w {
                    let uVal = state.u[globalRow * k + (a + col)]
                    if uVal != 0.0 {
                        cblas_daxpy(Int32(m), -uVal, errCol, 1, xbBase + col * m, 1)
                    }
                }
            }
        }
    }
}

private extension Float64LazyBatchLDLQ {
    static func applyInterBlockUpdate(start a: Int, end b: Int, state: inout RoundState) {
        let w = b - a
        let m = state.rows
        let k = state.cols
        state.errT.withUnsafeBufferPointer { errBuf in
            state.u.withUnsafeBufferPointer { uBuf in
                state.x.withUnsafeMutableBufferPointer { xBuf in
                    guard let errBase = errBuf.baseAddress,
                          let uBase = uBuf.baseAddress,
                          let xBase = xBuf.baseAddress else { return }
                    cblas_dgemm(
                        CblasRowMajor,
                        CblasTrans,
                        CblasNoTrans,
                        Int32(m),
                        Int32(k - b),
                        Int32(w),
                        -1.0,
                        errBase,
                        Int32(m),
                        uBase + a * k + b,
                        Int32(k),
                        1.0,
                        xBase + b,
                        Int32(k)
                    )
                }
            }
        }
    }

    static func bucketizeIndex(_ value: Double, mids: [Double]) -> Int {
        var lo = 0
        var hi = mids.count
        while lo < hi {
            let mid = (lo + hi) >> 1
            if mids[mid] < value {
                lo = mid + 1
            } else {
                hi = mid
            }
        }
        return lo
    }

    static func toDoubleHost(_ array: MLXArray) -> [Double] {
        if array.dtype != .float64 {
            eval(array)
        }
        let cpuFlat = Device.withDefaultDevice(.cpu) {
            let typed = array.dtype == .float64 ? array : array.asType(.float64, stream: .cpu)
            let flat = contiguous(typed).reshaped(-1)
            eval(flat)
            return flat
        }
        return cpuFlat.asArray(Double.self)
    }

    static func fromDoubleHost(_ values: [Double], shape: [Int]) -> MLXArray {
        Device.withDefaultDevice(.cpu) {
            let array = MLXArray(values, shape)
            eval(array)
            return array
        }
    }

    static func fromInt32Host(_ values: [Int32], shape: [Int]) -> MLXArray {
        let array = MLXArray(values, shape)
        eval(array)
        return array
    }
}
