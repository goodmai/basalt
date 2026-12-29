#if canImport(Accelerate)
import Accelerate
#endif
import Foundation

struct GemmDims {
    let m: Int
    let n: Int
    let k: Int
}

enum CayleyLinearAlgebra {
    static func identity(_ dim: Int) -> [Double] {
        var mat = [Double](repeating: 0, count: dim * dim)
        for i in 0 ..< dim { mat[i * dim + i] = 1.0 }
        return mat
    }

    static func floatToDouble(_ values: [Float]) -> [Double] {
        guard !values.isEmpty else { return [] }
        #if canImport(Accelerate)
        var out = [Double](repeating: 0, count: values.count)
        values.withUnsafeBufferPointer { src in
            out.withUnsafeMutableBufferPointer { dst in
                guard let s = src.baseAddress, let d = dst.baseAddress else { return }
                vDSP_vspdp(s, 1, d, 1, vDSP_Length(values.count))
            }
        }
        return out
        #else
        return values.map(Double.init)
        #endif
    }

    static func doubleToFloat(_ values: [Double]) -> [Float] {
        guard !values.isEmpty else { return [] }
        #if canImport(Accelerate)
        var out = [Float](repeating: 0, count: values.count)
        values.withUnsafeBufferPointer { src in
            out.withUnsafeMutableBufferPointer { dst in
                guard let s = src.baseAddress, let d = dst.baseAddress else { return }
                vDSP_vdpsp(s, 1, d, 1, vDSP_Length(values.count))
            }
        }
        return out
        #else
        return values.map(Float.init)
        #endif
    }

    static func fillCubicGradient(_ rotated: [Double], into out: inout [Double]) {
        let count = rotated.count
        rotated.withUnsafeBufferPointer { src in
            out.withUnsafeMutableBufferPointer { dst in
                guard let s = src.baseAddress, let d = dst.baseAddress else { return }
                for idx in 0 ..< count {
                    let y = s[idx]
                    d[idx] = 4.0 * y * y * y
                }
            }
        }
    }

    static func quarticLoss(_ values: [Double]) -> Double {
        values.withUnsafeBufferPointer { buf in
            guard let base = buf.baseAddress else { return 0.0 }
            let count = buf.count
            var s0 = 0.0
            var s1 = 0.0
            var s2 = 0.0
            var s3 = 0.0
            var idx = 0
            let limit = count & ~3
            while idx < limit {
                let q0 = base[idx] * base[idx]
                let q1 = base[idx + 1] * base[idx + 1]
                let q2 = base[idx + 2] * base[idx + 2]
                let q3 = base[idx + 3] * base[idx + 3]
                s0 += q0 * q0
                s1 += q1 * q1
                s2 += q2 * q2
                s3 += q3 * q3
                idx += 4
            }
            var total = (s0 + s1) + (s2 + s3)
            while idx < count {
                let q = base[idx] * base[idx]
                total += q * q
                idx += 1
            }
            return total
        }
    }

    static func gemm(
        _ a: [Double],
        _ b: [Double],
        transA: Bool = false,
        dims: GemmDims,
        into out: inout [Double]
    ) {
        guard dims.m > 0, dims.n > 0, dims.k > 0 else { return }
        #if canImport(Accelerate)
        if let m32 = Int32(exactly: dims.m),
           let n32 = Int32(exactly: dims.n),
           let k32 = Int32(exactly: dims.k) {
            let lda = transA ? m32 : k32
            let opA = transA ? CblasTrans : CblasNoTrans
            a.withUnsafeBufferPointer { ap in
                b.withUnsafeBufferPointer { bp in
                    out.withUnsafeMutableBufferPointer { cp in
                        guard let aBase = ap.baseAddress,
                              let bBase = bp.baseAddress,
                              let cBase = cp.baseAddress else { return }
                        cblas_dgemm(
                            CblasRowMajor, opA, CblasNoTrans,
                            m32, n32, k32, 1.0,
                            aBase, lda, bBase, n32,
                            0.0, cBase, n32
                        )
                    }
                }
            }
            return
        }
        #endif
        gemmScalar(a, b, transA: transA, dims: dims, into: &out)
    }

    static func matmul(_ a: [Double], _ b: [Double], dim: Int) -> [Double] {
        var out = [Double](repeating: 0, count: dim * dim)
        gemm(a, b, dims: GemmDims(m: dim, n: dim, k: dim), into: &out)
        return out
    }

    static func matmulRight(_ w: [Float], rows: Int, cols: Int, rhs: [Double]) -> [Double] {
        var out = [Double](repeating: 0, count: rows * cols)
        let wDouble = floatToDouble(w)
        gemm(wDouble, rhs, dims: GemmDims(m: rows, n: cols, k: cols), into: &out)
        return out
    }
}

extension CayleyLinearAlgebra {
    static func cayley(skewA: [Double], dim: Int) throws(BasaltError) -> [Double] {
        guard dim > 0 else { return [] }
        #if canImport(Accelerate)
        if let n32 = Int32(exactly: dim) {
            return try cayleyLAPACK(skewA: skewA, dim: dim, n32: n32)
        }
        #endif
        return try cayleyScalar(skewA: skewA, dim: dim)
    }

    #if canImport(Accelerate)
    private static func cayleyLAPACK(skewA: [Double], dim: Int, n32: Int32) throws(BasaltError) -> [Double] {
        let dimSq = dim * dim
        var aCol = [Double](repeating: 0, count: dimSq)
        var bCol = [Double](repeating: 0, count: dimSq)
        for i in 0 ..< dim {
            let rowOffset = i * dim
            for j in 0 ..< dim {
                let eye = i == j ? 1.0 : 0.0
                let entry = skewA[rowOffset + j]
                let colIdx = j * dim + i
                aCol[colIdx] = eye + entry
                bCol[colIdx] = eye - entry
            }
        }
        var m = n32
        var n = n32
        var lda = n32
        var ldb = n32
        var nrhs = n32
        var info: Int32 = 0
        var ipiv = [Int32](repeating: 0, count: dim)
        aCol.withUnsafeMutableBufferPointer { ap in
            ipiv.withUnsafeMutableBufferPointer { ip in
                dgetrf_(&m, &n, ap.baseAddress, &lda, ip.baseAddress, &info)
            }
        }
        guard info == 0 else {
            throw .modelConfigurationInvalid(path: "spinquant", reason: "Singular matrix in Cayley transform")
        }
        for i in 0 ..< dim {
            let pivot = abs(aCol[i * dim + i])
            guard pivot.isFinite, pivot > 1e-14 else {
                throw .modelConfigurationInvalid(path: "spinquant", reason: "Singular matrix in Cayley transform")
            }
        }
        var trans: CChar = 78
        aCol.withUnsafeBufferPointer { ap in
            ipiv.withUnsafeBufferPointer { ip in
                bCol.withUnsafeMutableBufferPointer { bp in
                    dgetrs_(&trans, &n, &nrhs, ap.baseAddress, &lda, ip.baseAddress, bp.baseAddress, &ldb, &info)
                }
            }
        }
        guard info == 0 else {
            throw .modelConfigurationInvalid(path: "spinquant", reason: "Singular matrix in Cayley transform")
        }
        var out = [Double](repeating: 0, count: dimSq)
        for i in 0 ..< dim {
            let rowOffset = i * dim
            for j in 0 ..< dim {
                out[rowOffset + j] = bCol[j * dim + i]
            }
        }
        return out
    }
    #endif

    static func cayleyScalar(skewA: [Double], dim: Int) throws(BasaltError) -> [Double] {
        var lhs = [Double](repeating: 0, count: dim * dim)
        var rhs = [Double](repeating: 0, count: dim * dim)
        for i in 0 ..< dim {
            for j in 0 ..< dim {
                let eye = i == j ? 1.0 : 0.0
                (lhs[i * dim + j], rhs[i * dim + j]) = (eye + skewA[i * dim + j], eye - skewA[i * dim + j])
            }
        }
        return try solveScalar(&lhs, &rhs, dim: dim)
    }

    private static func solveScalar(_ lhs: inout [Double], _ rhs: inout [Double], dim: Int) throws(BasaltError) -> [Double] {
        for col in 0 ..< dim {
            var (pRow, pMag) = (col, abs(lhs[col * dim + col]))
            for row in (col + 1) ..< dim where abs(lhs[row * dim + col]) > pMag {
                (pMag, pRow) = (abs(lhs[row * dim + col]), row)
            }
            guard pMag.isFinite, pMag > 1e-14 else {
                throw .modelConfigurationInvalid(path: "spinquant", reason: "Singular matrix in Cayley transform")
            }
            if pRow != col {
                for k in 0 ..< dim {
                    lhs.swapAt(col * dim + k, pRow * dim + k)
                    rhs.swapAt(col * dim + k, pRow * dim + k)
                }
            }
            let inv = 1.0 / lhs[col * dim + col]
            for k in col ..< dim { lhs[col * dim + k] *= inv }
            for k in 0 ..< dim { rhs[col * dim + k] *= inv }
            for row in 0 ..< dim where row != col && lhs[row * dim + col] != 0 {
                let factor = lhs[row * dim + col]
                for k in col ..< dim { lhs[row * dim + k] -= factor * lhs[col * dim + k] }
                for k in 0 ..< dim { rhs[row * dim + k] -= factor * rhs[col * dim + k] }
            }
        }
        return rhs
    }

    static func gemmScalar(
        _ a: [Double],
        _ b: [Double],
        transA: Bool,
        dims: GemmDims,
        into out: inout [Double]
    ) {
        for idx in 0 ..< (dims.m * dims.n) { out[idx] = 0.0 }
        if transA {
            for p in 0 ..< dims.k {
                let aRow = p * dims.m
                let bRow = p * dims.n
                for i in 0 ..< dims.m {
                    let api = a[aRow + i]
                    let cRow = i * dims.n
                    for j in 0 ..< dims.n { out[cRow + j] += api * b[bRow + j] }
                }
            }
        } else {
            for i in 0 ..< dims.m {
                let aRow = i * dims.k
                let cRow = i * dims.n
                for p in 0 ..< dims.k {
                    let aip = a[aRow + p]
                    let bRow = p * dims.n
                    for j in 0 ..< dims.n { out[cRow + j] += aip * b[bRow + j] }
                }
            }
        }
    }
}
