import Accelerate
import BasaltCore
import Foundation
import MLX

public typealias AWQScaleQuantizer = ([MatrixF64], [Double]) -> [MatrixF64]
public typealias AWQClipQuantizer = (MatrixF64, [Double]) -> MatrixF64
public typealias AWQBlockOutput = ([MatrixF64]) -> MatrixF64

public struct MatrixF64: Sendable, Equatable {
    public let rows, cols: Int
    public var data: [Double]
    public init(rows: Int, cols: Int, data: [Double]) {
        precondition(rows >= 0 && cols >= 0 && data.count == rows * cols)
        (self.rows, self.cols, self.data) = (rows, cols, data)
    }
    public static func zeros(rows: Int, cols: Int) -> MatrixF64 { MatrixF64(rows: rows, cols: cols, data: [Double](repeating: 0, count: rows * cols)) }
    public static func eye(_ n: Int) -> MatrixF64 { var out = zeros(rows: n, cols: n); for i in 0 ..< n { out.data[i * n + i] = 1.0 }; return out }
    public static func from(_ array: MLXArray) -> MatrixF64 {
        let twoD = array.ndim == 1 ? array.expandedDimensions(axis: 0) : array.reshaped([-1, array.dim(-1)])
        let (r, c) = (twoD.dim(0), twoD.dim(1))
        if twoD.dtype == .float64 {
            let vals = Device.withDefaultDevice(.cpu) { eval(twoD); return twoD.asArray(Double.self) }
            return MatrixF64(rows: r, cols: c, data: vals)
        }
        let f32 = twoD.asType(.float32); eval(f32)
        return MatrixF64(rows: r, cols: c, data: f32.asArray(Float.self).map(Double.init))
    }
    public func toMLXArray(dtype: DType = .float32) -> MLXArray {
        if dtype == .float64 { return Device.withDefaultDevice(.cpu) { let a = MLXArray(data, [rows, cols]); eval(a); return a } }
        let a = MLXArray(data.map(Float.init), [rows, cols]).asType(dtype); eval(a); return a
    }
    private static func dgemm(_ a: MatrixF64, _ b: MatrixF64, transA: Bool) -> MatrixF64 {
        let (m, n, k) = (transA ? a.cols : a.rows, b.cols, transA ? a.rows : a.cols)
        precondition(k == b.rows); var out = [Double](repeating: 0, count: m * n)
        guard m > 0, n > 0, k > 0 else { return MatrixF64(rows: m, cols: n, data: out) }
        a.data.withUnsafeBufferPointer { ap in b.data.withUnsafeBufferPointer { bp in out.withUnsafeMutableBufferPointer { cp in
            cblas_dgemm(CblasRowMajor, transA ? CblasTrans : CblasNoTrans, CblasNoTrans, Int32(m), Int32(n), Int32(k), 1.0, ap.baseAddress!, Int32(a.cols), bp.baseAddress!, Int32(b.cols), 0.0, cp.baseAddress!, Int32(n))
        } } }
        return MatrixF64(rows: m, cols: n, data: out)
    }
    public func matmul(_ rhs: MatrixF64) -> MatrixF64 { Self.dgemm(self, rhs, transA: false) }
    public func covariance() -> MatrixF64 { Self.dgemm(self, self, transA: true) }
    public func transposed() -> MatrixF64 {
        var out = [Double](repeating: 0, count: rows * cols)
        for r in 0 ..< rows { for c in 0 ..< cols { out[c * rows + r] = data[r * cols + c] } }
        return MatrixF64(rows: cols, cols: rows, data: out)
    }
    public func scaledColumns(_ scales: [Double], divide: Bool = false) -> MatrixF64 {
        var out = data; for r in 0 ..< rows { for c in 0 ..< cols { out[r * cols + c] = divide ? out[r * cols + c] / scales[c] : out[r * cols + c] * scales[c] } }
        return MatrixF64(rows: rows, cols: cols, data: out)
    }
    public func relativeFrobeniusDiff(to reference: MatrixF64) -> Double {
        precondition(rows == reference.rows && cols == reference.cols); var (diffSq, refSq) = (0.0, 0.0)
        for i in data.indices { let d = data[i] - reference.data[i]; diffSq += d * d; refSq += reference.data[i] * reference.data[i] }
        let refNorm = refSq.squareRoot(); return refNorm == 0 ? diffSq.squareRoot() : diffSq.squareRoot() / refNorm
    }
}

enum MatrixLinalgF64: Sendable {
    static func choleskyLower(_ matrix: MatrixF64) -> MatrixF64? {
        let n = matrix.rows; guard n == matrix.cols else { return nil }
        var l = [Double](repeating: 0, count: n * n)
        for i in 0 ..< n {
            for j in 0 ... i {
                var sum = 0.0; for k in 0 ..< j { sum += l[i * n + k] * l[j * n + k] }
                let sym = 0.5 * (matrix.data[i * n + j] + matrix.data[j * n + i])
                if i == j { guard sym - sum > 1e-15 else { return nil }; l[i * n + j] = (sym - sum).squareRoot() } else { l[i * n + j] = (sym - sum) / l[j * n + j] }
            }
        }
        return MatrixF64(rows: n, cols: n, data: l)
    }
    static func choleskyUpper(_ matrix: MatrixF64) -> MatrixF64? {
        let n = matrix.rows; guard n == matrix.cols else { return nil }
        var u = [Double](repeating: 0, count: n * n)
        for i in 0 ..< n {
            var diag = matrix.data[i * n + i]; for k in 0 ..< i { diag -= u[k * n + i] * u[k * n + i] }
            guard diag > 1e-18 else { return nil }; let d = diag.squareRoot(); u[i * n + i] = d
            for j in (i + 1) ..< n { var s = matrix.data[i * n + j]; for k in 0 ..< i { s -= u[k * n + i] * u[k * n + j] }; u[i * n + j] = s / d }
        }
        return MatrixF64(rows: n, cols: n, data: u)
    }
    static func invertLower(_ lower: MatrixF64) -> MatrixF64 {
        let n = lower.rows; var inv = [Double](repeating: 0, count: n * n)
        for col in 0 ..< n {
            inv[col * n + col] = 1.0 / lower.data[col * n + col]
            for row in (col + 1) ..< n { var sum = 0.0; for k in col ..< row { sum += lower.data[row * n + k] * inv[k * n + col] }; inv[row * n + col] = -sum / lower.data[row * n + row] }
        }
        return MatrixF64(rows: n, cols: n, data: inv)
    }
    static func whiteningFactor(_ hessian: MatrixF64) -> MatrixF64 {
        if let l = choleskyLower(hessian) { return l }
        let n = hessian.rows; var a = [Double](repeating: 0, count: n * n)
        for r in 0 ..< n { for c in 0 ..< n { a[c * n + r] = 0.5 * (hessian.data[r * n + c] + hessian.data[c * n + r]) } }
        var (jobz, uplo, n32, lda, lwork, info): (CChar, CChar, Int32, Int32, Int32, Int32) = (78, 85, Int32(n), Int32(n), -1, 0)
        var (w, workQuery) = ([Double](repeating: 0, count: n), 0.0)
        dsyev_(&jobz, &uplo, &n32, &a, &lda, &w, &workQuery, &lwork, &info)
        lwork = max(1, Int32(workQuery.rounded(.up))); var work = [Double](repeating: 0, count: Int(lwork))
        dsyev_(&jobz, &uplo, &n32, &a, &lda, &w, &work, &lwork, &info)
        let shift = max(-(info == 0 ? (w.first ?? 0.0) : 0.0) + 1e-6, 1e-6)
        var shifted = hessian; for i in 0 ..< n { shifted.data[i * n + i] += shift }
        if let l = choleskyLower(shifted) { return l }
        for jitter in [1e-4, 1e-2, 1.0] { var retry = shifted; for i in 0 ..< n { retry.data[i * n + i] += jitter }; if let l = choleskyLower(retry) { return l } }
        return MatrixF64.eye(n)
    }
    static func gptqUpperInv(hessian: MatrixF64, damping: Double) -> (u: MatrixF64, dead: [Bool]) {
        let n = hessian.rows; var (h, dead, diagSum) = (hessian, [Bool](repeating: false, count: n), 0.0)
        for i in 0 ..< n { if h.data[i * n + i] == 0.0 { (dead[i], h.data[i * n + i]) = (true, 1.0) }; diagSum += h.data[i * n + i] }
        let damp = damping * (diagSum / Double(max(1, n))); for i in 0 ..< n { h.data[i * n + i] += damp }
        let lInv = invertLower(whiteningFactor(h))
        return (choleskyUpper(lInv.transposed().matmul(lInv)) ?? lInv.transposed(), dead)
    }
    static func economySVD(_ matrix: MatrixF64) -> (u: MatrixF64, s: [Double], vt: MatrixF64) {
        let (m, n) = (matrix.rows, matrix.cols); let k = min(m, n)
        guard k > 0 else { return (MatrixF64.zeros(rows: m, cols: 0), [], MatrixF64.zeros(rows: 0, cols: n)) }
        var aCol = [Double](repeating: 0, count: m * n)
        for r in 0 ..< m { for c in 0 ..< n { aCol[c * m + r] = matrix.data[r * n + c] } }
        var (jobz, m32, n32, lda, ldu, ldvt): (CChar, Int32, Int32, Int32, Int32, Int32) = (83, Int32(m), Int32(n), Int32(m), Int32(m), Int32(k))
        var (s, uCol, vtCol) = ([Double](repeating: 0, count: k), [Double](repeating: 0, count: m * k), [Double](repeating: 0, count: k * n))
        var (iwork, workQuery, lwork, info) = ([Int32](repeating: 0, count: 8 * k), 0.0, Int32(-1), Int32(0))
        dgesdd_(&jobz, &m32, &n32, &aCol, &lda, &s, &uCol, &ldu, &vtCol, &ldvt, &workQuery, &lwork, &iwork, &info)
        lwork = max(1, Int32(workQuery.rounded(.up))); var work = [Double](repeating: 0, count: Int(lwork))
        dgesdd_(&jobz, &m32, &n32, &aCol, &lda, &s, &uCol, &ldu, &vtCol, &ldvt, &work, &lwork, &iwork, &info)
        var (uRow, vtRow) = ([Double](repeating: 0, count: m * k), [Double](repeating: 0, count: k * n))
        for r in 0 ..< m { for c in 0 ..< k { uRow[r * k + c] = uCol[c * m + r] } }
        for r in 0 ..< k { for c in 0 ..< n { vtRow[r * n + c] = vtCol[c * k + r] } }
        return (MatrixF64(rows: m, cols: k, data: uRow), s, MatrixF64(rows: k, cols: n, data: vtRow))
    }
}

public enum QuantGridRule: String, Sendable, Equatable { case gptqMinMax, awqMinMax }
public struct SplitScale: Sendable, Equatable {
    public let rule: QuantGridRule; public let bits, groupSize: Int
    public init(rule: QuantGridRule, bits: Int, groupSize: Int) { (self.rule, self.bits, self.groupSize) = (rule, bits, groupSize) }
}
public struct SplitOffset: Sendable, Equatable {
    public let rule: QuantGridRule; public let bits, groupSize: Int
    public init(rule: QuantGridRule, bits: Int, groupSize: Int) { (self.rule, self.bits, self.groupSize) = (rule, bits, groupSize) }
}
public struct RestrictGrid: Sendable, Equatable {
    public enum Target: Sendable, Equatable { case unboundedIntegers, unsignedInt(bits: Int), box(maxVal: [Double], groupSize: Int) }
    public let target: Target; public init(_ target: Target) { self.target = target }
}
public struct GaugeDiagFolded: Sendable, Equatable {
    public let scales: [Double]; public let alpha: Double
    public init(scales: [Double], alpha: Double) { (self.scales, self.alpha) = (scales, alpha) }
}
public struct GaugeWhitening: Sendable, Equatable { public let hessian: MatrixF64?; public init(hessian: MatrixF64?) { self.hessian = hessian } }
public struct MaskMagnitude: Sendable, Equatable { public let sparsity: Double; public init(sparsity: Double) { self.sparsity = sparsity } }
public struct MaskWanda: Sendable, Equatable { public let sparsity: Double; public init(sparsity: Double) { self.sparsity = sparsity } }
public struct SweepColumnBlock: Sendable, Equatable {
    public let bits, groupSize, blockSize: Int; public let damping: Double
    public init(bits: Int, groupSize: Int, blockSize: Int, damping: Double = 0.01) { (self.bits, self.groupSize, self.blockSize, self.damping) = (bits, groupSize, blockSize, damping) }
}
public struct TruncateSVD: Sendable, Equatable {
    public let keepRatio: Double; public let explicitRank: Int?
    public init(keepRatio: Double, explicitRank: Int? = nil) { (self.keepRatio, self.explicitRank) = (keepRatio, explicitRank) }
}
public struct ContractFactor: Sendable, Equatable {
    public enum Target: String, Sendable, Equatable { case identity, whiteningInverse }
    public let target: Target; public init(target: Target) { self.target = target }
}
public enum QuantOperator: Sendable, Equatable {
    case splitScale(SplitScale), splitOffset(SplitOffset), restrictGrid(RestrictGrid)
    case gaugeDiagFolded(GaugeDiagFolded), gaugeWhitening(GaugeWhitening), maskMagnitude(MaskMagnitude)
    case maskWanda(MaskWanda), sweepColumnBlock(SweepColumnBlock), truncateSVD(TruncateSVD), contractFactor(ContractFactor)
}
public struct QuantOperatorWord: Sendable, Equatable {
    public let name: String; public let operators: [QuantOperator]
    public init(name: String, operators: [QuantOperator]) { (self.name, self.operators) = (name, operators) }
}

public struct OperatorWordState: Sendable, Equatable {
    public var core: MatrixF64
    public var hessian, activations, factorU, factorV, rightFactor: MatrixF64?
    public var normGain, scales, zeros, chosenClipMax: [Double]?
    public var codes: [Int32]?; public var mask: [Bool]?; public var groupSize: Int; public var chosenAlpha: Double?
    public init(weight: MatrixF64, hessian: MatrixF64? = nil, activations: MatrixF64? = nil, normGain: [Double]? = nil, groupSize: Int = 64) {
        (self.core, self.hessian, self.activations, self.normGain, self.groupSize) = (weight, hessian, activations, normGain, groupSize)
    }
    public func reconstructedWeight() -> MatrixF64 {
        if let scales, let zeros {
            let groups = core.cols / groupSize; var out = [Double](repeating: 0, count: core.rows * core.cols)
            for r in 0 ..< core.rows { for c in 0 ..< core.cols { let g = r * groups + (c / groupSize); out[r * core.cols + c] = scales[g] * (core.data[r * core.cols + c] - zeros[g]) } }
            return MatrixF64(rows: core.rows, cols: core.cols, data: out)
        }
        if let factorU, let factorV { let uv = factorU.matmul(factorV); return rightFactor.map { uv.matmul($0) } ?? uv }
        return rightFactor.map { core.matmul($0) } ?? core
    }
}

enum OperatorWordEvaluator: Sendable {
    static func gridParams(matrix: MatrixF64, groupSize: Int, bits: Int, rule: QuantGridRule) -> (scales: [Double], zeros: [Double]) {
        let (groups, maxq) = (matrix.cols / groupSize, Double((1 << bits) - 1))
        var (scales, zeros) = ([Double](repeating: 0, count: matrix.rows * groups), [Double](repeating: 0, count: matrix.rows * groups))
        for r in 0 ..< matrix.rows {
            for g in 0 ..< groups {
                let start = r * matrix.cols + g * groupSize; var (lo, hi) = (matrix.data[start], matrix.data[start])
                for k in 1 ..< groupSize { let v = matrix.data[start + k]; if v < lo { lo = v }; if v > hi { hi = v } }
                if rule == .gptqMinMax {
                    (lo, hi) = (min(lo, 0.0), max(hi, 0.0)); if lo == 0.0 && hi == 0.0 { (lo, hi) = (-1.0, 1.0) }
                    let s = (hi - lo) / maxq; (scales[r * groups + g], zeros[r * groups + g]) = (s, (-lo / s).rounded(.toNearestOrEven))
                } else {
                    let s = max(hi - lo, 1e-5) / maxq; (scales[r * groups + g], zeros[r * groups + g]) = (s, min(max((-lo / s).rounded(.toNearestOrEven), 0.0), maxq))
                }
            }
        }
        return (scales, zeros)
    }
    static func evaluate(_ word: QuantOperatorWord, initialState: OperatorWordState) -> OperatorWordState {
        var state = initialState; for op in word.operators { apply(op, to: &state) }; return state
    }
    private static func apply(_ op: QuantOperator, to state: inout OperatorWordState) {
        switch op {
        case .splitScale(let s): applySplitScale(s, to: &state)
        case .splitOffset(let s): applySplitOffset(s, to: &state)
        case .restrictGrid(let s): applyRestrict(s, to: &state)
        case .gaugeDiagFolded(let s): applyGaugeDiag(s, to: &state)
        case .gaugeWhitening(let s):
            let l = MatrixLinalgF64.whiteningFactor(s.hessian ?? state.hessian ?? MatrixF64.eye(state.core.cols))
            (state.core, state.rightFactor) = (state.core.matmul(l), MatrixLinalgF64.invertLower(l))
        case .maskMagnitude(let s): applyMaskMagnitude(s, to: &state)
        case .maskWanda(let s): applyMaskWanda(s, to: &state)
        case .sweepColumnBlock(let s): applySweep(s, to: &state)
        case .truncateSVD(let s): applyTruncateSVD(s, to: &state)
        case .contractFactor:
            if let r = state.rightFactor, let fv = state.factorV { (state.factorV, state.rightFactor) = (fv.matmul(r), nil) }
            if let fu = state.factorU, let fv = state.factorV { state.core = fu.matmul(fv) }
        }
    }
    private static func applySplitScale(_ spec: SplitScale, to state: inout OperatorWordState) {
        state.groupSize = spec.groupSize
        if state.scales == nil {
            let (s, z) = gridParams(matrix: state.core, groupSize: spec.groupSize, bits: spec.bits, rule: spec.rule)
            state.scales = s; if state.zeros == nil { state.zeros = z }
        }
        let (scales, groups) = (state.scales!, state.core.cols / spec.groupSize)
        for r in 0 ..< state.core.rows { for c in 0 ..< state.core.cols { state.core.data[r * state.core.cols + c] /= scales[r * groups + (c / spec.groupSize)] } }
    }
    private static func applySplitOffset(_ spec: SplitOffset, to state: inout OperatorWordState) {
        let zeros = state.zeros ?? [Double](repeating: 0, count: state.core.rows * (state.core.cols / spec.groupSize))
        state.zeros = zeros; let groups = state.core.cols / spec.groupSize
        for r in 0 ..< state.core.rows { for c in 0 ..< state.core.cols { state.core.data[r * state.core.cols + c] += zeros[r * groups + (c / spec.groupSize)] } }
    }
    private static func applyGaugeDiag(_ spec: GaugeDiagFolded, to state: inout OperatorWordState) {
        state.chosenAlpha = spec.alpha; state.core = state.core.scaledColumns(spec.scales)
        if var g = state.normGain, g.count == spec.scales.count { for c in g.indices { g[c] /= spec.scales[c] }; state.normGain = g }
        if let act = state.activations, act.cols == spec.scales.count { state.activations = act.scaledColumns(spec.scales, divide: true) }
    }
}

extension OperatorWordEvaluator {
    private static func applyRestrict(_ spec: RestrictGrid, to state: inout OperatorWordState) {
        switch spec.target {
        case .unboundedIntegers: for i in state.core.data.indices { state.core.data[i] = state.core.data[i].rounded(.toNearestOrEven) }
        case .unsignedInt(let bits):
            let maxq = Double((1 << bits) - 1); var intCodes = [Int32](repeating: 0, count: state.core.data.count)
            for i in state.core.data.indices { let q = min(max(state.core.data[i].rounded(.toNearestOrEven), 0.0), maxq); (state.core.data[i], intCodes[i]) = (q, Int32(q)) }
            state.codes = intCodes
        case .box(let maxVal, let gs):
            state.chosenClipMax = maxVal; let groups = state.core.cols / gs
            for r in 0 ..< state.core.rows { for c in 0 ..< state.core.cols { let (b, idx) = (maxVal[r * groups + (c / gs)], r * state.core.cols + c); state.core.data[idx] = min(max(state.core.data[idx], -b), b) } }
        }
    }
    private static func applyMaskMagnitude(_ spec: MaskMagnitude, to state: inout OperatorWordState) {
        let mags = state.core.data.map { Swift.abs($0) }; let thresh = mags.sorted()[min(mags.count - 1, max(0, Int(Double(mags.count) * spec.sparsity)))]
        var keep = [Bool](repeating: false, count: mags.count)
        for i in mags.indices { keep[i] = mags[i] > thresh; if !keep[i] { state.core.data[i] = 0.0 } }
        state.mask = keep
    }
    private static func applyMaskWanda(_ spec: MaskWanda, to state: inout OperatorWordState) {
        let h = state.hessian ?? MatrixF64.eye(state.core.cols); let sqrtDiag = (0 ..< state.core.cols).map { max(h.data[$0 * h.cols + $0], 0.0).squareRoot() }
        let pruneCount = min(state.core.cols, max(0, Int(Double(state.core.cols) * spec.sparsity))); var keep = [Bool](repeating: true, count: state.core.data.count)
        for r in 0 ..< state.core.rows {
            let rowStart = r * state.core.cols
            let order = (0 ..< state.core.cols).sorted { a, b in let (sa, sb) = (Swift.abs(state.core.data[rowStart + a]) * sqrtDiag[a], Swift.abs(state.core.data[rowStart + b]) * sqrtDiag[b]); return sa == sb ? a < b : sa < sb }
            for c in order.prefix(pruneCount) { (keep[rowStart + c], state.core.data[rowStart + c]) = (false, 0.0) }
        }
        state.mask = keep
    }
    private static func applySweep(_ spec: SweepColumnBlock, to state: inout OperatorWordState) {
        let (u, dead) = MatrixLinalgF64.gptqUpperInv(hessian: state.hessian ?? MatrixF64.eye(state.core.cols), damping: spec.damping)
        let (rows, cols, gs) = (state.core.rows, state.core.cols, spec.groupSize); let (groups, maxq) = (cols / gs, Double((1 << spec.bits) - 1))
        var t = state.core.data; for r in 0 ..< rows { for c in 0 ..< cols where dead[c] { t[r * cols + c] = 0.0 } }
        var (fixed, scales, zeros) = ([Double](repeating: 0, count: rows * cols), [Double](repeating: 0, count: rows * groups), [Double](repeating: 0, count: rows * groups))
        for j in 0 ..< cols {
            let g = j / gs
            if j % gs == 0 {
                var slice = [Double](repeating: 0, count: rows * gs); for r in 0 ..< rows { for k in 0 ..< gs { slice[r * gs + k] = t[r * cols + j + k] } }
                let (s, z) = gridParams(matrix: MatrixF64(rows: rows, cols: gs, data: slice), groupSize: gs, bits: spec.bits, rule: .gptqMinMax)
                for r in 0 ..< rows { (scales[r * groups + g], zeros[r * groups + g]) = (s[r], z[r]) }
            }
            let invDiag = u.data[j * cols + j]
            for r in 0 ..< rows {
                let (colVal, s, z) = (t[r * cols + j], scales[r * groups + g], zeros[r * groups + g]); fixed[r * cols + j] = colVal
                let err = (colVal - s * (min(max((colVal / s).rounded(.toNearestOrEven) + z, 0.0), maxq) - z)) / invDiag
                for k in (j + 1) ..< cols { t[r * cols + k] -= err * u.data[j * cols + k] }
            }
        }
        (state.core, state.scales, state.zeros, state.groupSize) = (MatrixF64(rows: rows, cols: cols, data: fixed), scales, zeros, gs)
    }
    private static func applyTruncateSVD(_ spec: TruncateSVD, to state: inout OperatorWordState) {
        let (rows, cols) = (state.core.rows, state.core.cols)
        let k = max(1, min(spec.explicitRank ?? Int(Double(rows * cols) * spec.keepRatio / Double(rows + cols)), min(rows, cols)))
        let (u, s, vt) = MatrixLinalgF64.economySVD(state.core); let sqrtS = (0 ..< k).map { max(s[$0], 0.0).squareRoot() }
        var (uData, vData) = ([Double](repeating: 0, count: rows * k), [Double](repeating: 0, count: k * cols))
        for r in 0 ..< rows { for c in 0 ..< k { uData[r * k + c] = u.data[r * u.cols + c] * sqrtS[c] } }
        for r in 0 ..< k { for c in 0 ..< cols { vData[r * cols + c] = sqrtS[r] * vt.data[r * cols + c] } }
        (state.factorU, state.factorV) = (MatrixF64(rows: rows, cols: k, data: uData), MatrixF64(rows: k, cols: cols, data: vData))
    }
}

public enum QuantMethodKind: String, CaseIterable, Sendable, Equatable {
    case rtnW4G64 = "RTN w4 g64", rtnW3G64 = "RTN w3 g64", gptqW4G64 = "GPTQ w4 g64", gptqW3G64 = "GPTQ w3 g64"
    case awqW4G64 = "AWQ w4 g64", awqW3G64 = "AWQ w3 g64", magnitude50 = "Magnitude 50%", wanda50 = "Wanda 50%"
    case svdKeep08 = "SVD keep 0.8", svdLLMKeep08 = "SVD-LLM keep 0.8"
    public var bits: Int { switch self { case .rtnW4G64, .gptqW4G64, .awqW4G64: 4; case .rtnW3G64, .gptqW3G64, .awqW3G64: 3; default: 16 } }
    public var defaultGroupSize: Int { 64 }
    public var hasDiscreteChoices: Bool { self != .svdKeep08 && self != .svdLLMKeep08 }
}
public struct AWQAgreementDetails: Sendable, Equatable {
    public let scaleAlphaAgreement, clipAgreement, finalCodeAgreement: Double
    public init(scaleAlphaAgreement: Double, clipAgreement: Double, finalCodeAgreement: Double) { (self.scaleAlphaAgreement, self.clipAgreement, self.finalCodeAgreement) = (scaleAlphaAgreement, clipAgreement, finalCodeAgreement) }
}
public struct QuantCompletenessCounts: Sendable, Equatable {
    public let layers, matrices: Int; public let hasDiscreteChoices: Bool
    public init(layers: Int, matrices: Int, hasDiscreteChoices: Bool) { (self.layers, self.matrices, self.hasDiscreteChoices) = (layers, matrices, hasDiscreteChoices) }
}
public struct QuantCompletenessReport: Sendable, Equatable {
    public let methodName: String; public let integerCodeAgreement, maxRelFrobeniusDiff, maxLogitGap: Double
    public let layerCount, matrixCount: Int; public let hasDiscreteChoices: Bool; public let awqDetails: AWQAgreementDetails?
    public init(methodName: String, integerCodeAgreement: Double, maxRelFrobeniusDiff: Double, maxLogitGap: Double, counts: QuantCompletenessCounts, awqDetails: AWQAgreementDetails? = nil) {
        (self.methodName, self.integerCodeAgreement, self.maxRelFrobeniusDiff, self.maxLogitGap) = (methodName, integerCodeAgreement, maxRelFrobeniusDiff, maxLogitGap)
        (self.layerCount, self.matrixCount, self.hasDiscreteChoices, self.awqDetails) = (counts.layers, counts.matrices, counts.hasDiscreteChoices, awqDetails)
    }
}
public struct AWQWordArgs: Sendable, Equatable {
    public let scales: [Double]; public let alpha: Double; public let clipMax: [Double]
    public init(scales: [Double], alpha: Double, clipMax: [Double]) { (self.scales, self.alpha, self.clipMax) = (scales, alpha, clipMax) }
}

public enum QuantOperatorWordCompleteness: Sendable {
    public static func awqSearchScale(inputs: MatrixF64, blockOutput: AWQBlockOutput, weights: [MatrixF64], quantizer: AWQScaleQuantizer, gridSize: Int = 20) -> (scales: [Double], alpha: Double) {
        var xMean = [Double](repeating: 0, count: inputs.cols); let invRows = 1.0 / Double(max(1, inputs.rows))
        for r in 0 ..< inputs.rows { for c in 0 ..< inputs.cols { xMean[c] += Swift.abs(inputs.data[r * inputs.cols + c]) * invRows } }
        let org = blockOutput(weights); var (bestLoss, bestAlpha, bestScales) = (Double.infinity, 0.0, [Double](repeating: 1.0, count: inputs.cols))
        for step in 0 ..< gridSize {
            let alpha = Double(step) / Double(gridSize); var s = xMean.map { max(Foundation.pow($0, alpha), 1e-4) }
            let denom = max(((s.max() ?? 1.0) * (s.min() ?? 1.0)).squareRoot(), 1e-12); for i in s.indices { s[i] /= denom }
            let out = blockOutput(quantizer(weights, s)); var loss = 0.0
            for i in org.data.indices { let d = org.data[i] - out.data[i]; loss += d * d }; loss /= Double(max(1, org.data.count))
            if loss < bestLoss { (bestLoss, bestAlpha, bestScales) = (loss, alpha, s) }
        }
        return (bestScales, bestAlpha)
    }
    public static func awqSearchClip(weight: MatrixF64, inputs: MatrixF64, quantizer: AWQClipQuantizer, groupSize: Int, gridSize: Int = 20, maxShrink: Double = 0.5) -> [Double] {
        let sampleRows = Array(stride(from: 0, to: inputs.rows, by: max(1, inputs.rows / 512))); let groups = weight.cols / groupSize
        var orgMax = [Double](repeating: 0, count: weight.rows * groups)
        for r in 0 ..< weight.rows { for g in 0 ..< groups { var m = 0.0; for k in 0 ..< groupSize { m = max(m, Swift.abs(weight.data[r * weight.cols + g * groupSize + k])) }; orgMax[r * groups + g] = m } }
        let orgOut = partialGroupOutputs(weight: weight, inputs: inputs, sampleRows: sampleRows, groupSize: groupSize)
        var (best, minErr) = (orgMax, [Double](repeating: Double.infinity, count: weight.rows * groups))
        for iS in 0 ..< Int(maxShrink * Double(gridSize)) {
            let maxVal = orgMax.map { $0 * (1.0 - Double(iS) / Double(gridSize)) }
            let qOut = partialGroupOutputs(weight: quantizer(weight, maxVal), inputs: inputs, sampleRows: sampleRows, groupSize: groupSize)
            for idx in 0 ..< (weight.rows * groups) {
                var err = 0.0; let base = idx * sampleRows.count; for t in 0 ..< sampleRows.count { let d = qOut[base + t] - orgOut[base + t]; err += d * d }
                err /= Double(max(1, sampleRows.count)); if err < minErr[idx] { (minErr[idx], best[idx]) = (err, maxVal[idx]) }
            }
        }
        return best
    }
    private static func partialGroupOutputs(weight: MatrixF64, inputs: MatrixF64, sampleRows: [Int], groupSize: Int) -> [Double] {
        let groups = weight.cols / groupSize; var out = [Double](repeating: 0, count: weight.rows * groups * sampleRows.count)
        for r in 0 ..< weight.rows {
            for g in 0 ..< groups {
                let (outBase, wBase) = ((r * groups + g) * sampleRows.count, r * weight.cols + g * groupSize)
                for (tIdx, rowIdx) in sampleRows.enumerated() {
                    let xBase = rowIdx * inputs.cols + g * groupSize; var acc = 0.0
                    for k in 0 ..< groupSize { acc += inputs.data[xBase + k] * weight.data[wBase + k] }; out[outBase + tIdx] = acc
                }
            }
        }
        return out
    }
    public static func buildWord(for method: QuantMethodKind, groupSize: Int = 64, hessian: MatrixF64? = nil, awq: AWQWordArgs? = nil) -> QuantOperatorWord {
        let b = method.bits
        let rtnTail: [QuantOperator] = [.splitScale(.init(rule: .gptqMinMax, bits: b, groupSize: groupSize)), .restrictGrid(.init(.unboundedIntegers)), .splitOffset(.init(rule: .gptqMinMax, bits: b, groupSize: groupSize)), .restrictGrid(.init(.unsignedInt(bits: b)))]
        switch method {
        case .rtnW4G64, .rtnW3G64: return QuantOperatorWord(name: method.rawValue, operators: rtnTail)
        case .gptqW4G64, .gptqW3G64: return QuantOperatorWord(name: method.rawValue, operators: [.sweepColumnBlock(.init(bits: b, groupSize: groupSize, blockSize: groupSize))] + rtnTail)
        case .awqW4G64, .awqW3G64:
            let awqTail: [QuantOperator] = [.splitScale(.init(rule: .awqMinMax, bits: b, groupSize: groupSize)), .restrictGrid(.init(.unboundedIntegers)), .splitOffset(.init(rule: .awqMinMax, bits: b, groupSize: groupSize)), .restrictGrid(.init(.unsignedInt(bits: b)))]
            let prefix: [QuantOperator] = awq.map { [.gaugeDiagFolded(.init(scales: $0.scales, alpha: $0.alpha)), .restrictGrid(.init(.box(maxVal: $0.clipMax, groupSize: groupSize)))] } ?? []
            return QuantOperatorWord(name: method.rawValue, operators: prefix + awqTail)
        case .magnitude50: return QuantOperatorWord(name: method.rawValue, operators: [.maskMagnitude(.init(sparsity: 0.5))])
        case .wanda50: return QuantOperatorWord(name: method.rawValue, operators: [.maskWanda(.init(sparsity: 0.5))])
        case .svdKeep08: return QuantOperatorWord(name: method.rawValue, operators: [.truncateSVD(.init(keepRatio: 0.8)), .contractFactor(.init(target: .identity))])
        case .svdLLMKeep08: return QuantOperatorWord(name: method.rawValue, operators: [.gaugeWhitening(.init(hessian: hessian)), .truncateSVD(.init(keepRatio: 0.8)), .contractFactor(.init(target: .whiteningInverse))])
        }
    }
    public static func evaluateWord(_ word: QuantOperatorWord, initialState: OperatorWordState) -> OperatorWordState {
        OperatorWordEvaluator.evaluate(word, initialState: initialState)
    }
}

private struct GPTQWorkspace { let rows, cols: Int; var w, w1, err1, qOut, scale, zero: [Double]; var codes: [Int32] }

extension QuantOperatorWordCompleteness {
    public static func referenceRTN(weight: MatrixF64, bits: Int, groupSize: Int) -> (weight: MatrixF64, codes: [Int32]) {
        let (scales, zeros) = OperatorWordEvaluator.gridParams(matrix: weight, groupSize: groupSize, bits: bits, rule: .gptqMinMax)
        return quantizeFromGrid(weight: weight, scales: scales, zeros: zeros, groupSize: groupSize, bits: bits)
    }
    public static func referenceAWQPseudoQuantize(weight: MatrixF64, bits: Int, groupSize: Int) -> (weight: MatrixF64, codes: [Int32]) {
        let (scales, zeros) = OperatorWordEvaluator.gridParams(matrix: weight, groupSize: groupSize, bits: bits, rule: .awqMinMax)
        return quantizeFromGrid(weight: weight, scales: scales, zeros: zeros, groupSize: groupSize, bits: bits)
    }
    public static func quantizeFromGrid(weight: MatrixF64, scales: [Double], zeros: [Double], groupSize: Int, bits: Int) -> (weight: MatrixF64, codes: [Int32]) {
        let (groups, maxq) = (weight.cols / groupSize, Double((1 << bits) - 1))
        var (out, codes) = ([Double](repeating: 0, count: weight.data.count), [Int32](repeating: 0, count: weight.data.count))
        for r in 0 ..< weight.rows {
            for c in 0 ..< weight.cols {
                let (idx, gIdx) = (r * weight.cols + c, r * groups + (c / groupSize))
                let q = min(max((weight.data[idx] / scales[gIdx]).rounded(.toNearestOrEven) + zeros[gIdx], 0.0), maxq)
                (codes[idx], out[idx]) = (Int32(q), scales[gIdx] * (q - zeros[gIdx]))
            }
        }
        return (MatrixF64(rows: weight.rows, cols: weight.cols, data: out), codes)
    }
    public static func referenceGPTQ(weight: MatrixF64, hessian: MatrixF64, bits: Int, groupSize: Int, blockSize: Int = 128, damping: Double = 0.01) -> (weight: MatrixF64, codes: [Int32]) {
        let (u, dead) = MatrixLinalgF64.gptqUpperInv(hessian: hessian, damping: damping); let (rows, cols, maxq) = (weight.rows, weight.cols, Double((1 << bits) - 1))
        var w = weight.data; for r in 0 ..< rows { for c in 0 ..< cols where dead[c] { w[r * cols + c] = 0.0 } }
        var ws = GPTQWorkspace(rows: rows, cols: cols, w: w, w1: [], err1: [], qOut: [Double](repeating: 0, count: rows * cols), scale: [Double](repeating: 1, count: rows), zero: [Double](repeating: 0, count: rows), codes: [Int32](repeating: 0, count: rows * cols))
        for i1 in stride(from: 0, to: cols, by: blockSize) {
            let (i2, bLen) = (min(i1 + blockSize, cols), min(i1 + blockSize, cols) - i1)
            (ws.w1, ws.err1) = ([Double](repeating: 0, count: rows * bLen), [Double](repeating: 0, count: rows * bLen))
            for r in 0 ..< rows { for i in 0 ..< bLen { ws.w1[r * bLen + i] = ws.w[r * cols + i1 + i] } }
            for i in 0 ..< bLen {
                let j = i1 + i
                if j % groupSize == 0 {
                    var slice = [Double](repeating: 0, count: rows * groupSize); for r in 0 ..< rows { for k in 0 ..< groupSize { slice[r * groupSize + k] = ws.w[r * cols + j + k] } }
                    (ws.scale, ws.zero) = OperatorWordEvaluator.gridParams(matrix: MatrixF64(rows: rows, cols: groupSize, data: slice), groupSize: groupSize, bits: bits, rule: .gptqMinMax)
                }
                quantizeGPTQColumn(&ws, u: u, maxq: maxq, i1: i1, i: i)
            }
            if i2 < cols { flushGPTQBlock(&ws, u: u, i1: i1, i2: i2) }
        }
        return (MatrixF64(rows: rows, cols: cols, data: ws.qOut), ws.codes)
    }
    private static func quantizeGPTQColumn(_ ws: inout GPTQWorkspace, u: MatrixF64, maxq: Double, i1: Int, i: Int) {
        let (j, bLen) = (i1 + i, ws.w1.count / max(1, ws.rows)); let diag = u.data[j * ws.cols + j]
        for r in 0 ..< ws.rows {
            let wVal = ws.w1[r * bLen + i]; let cVal = min(max((wVal / ws.scale[r]).rounded(.toNearestOrEven) + ws.zero[r], 0.0), maxq); let qVal = ws.scale[r] * (cVal - ws.zero[r])
            (ws.qOut[r * ws.cols + j], ws.codes[r * ws.cols + j]) = (qVal, Int32(cVal))
            let err = (wVal - qVal) / diag; ws.err1[r * bLen + i] = err
            for k in (i + 1) ..< bLen { ws.w1[r * bLen + k] -= err * u.data[j * ws.cols + i1 + k] }
        }
    }
    private static func flushGPTQBlock(_ ws: inout GPTQWorkspace, u: MatrixF64, i1: Int, i2: Int) {
        let bLen = i2 - i1
        for r in 0 ..< ws.rows { for k in i2 ..< ws.cols { var d = 0.0; for i in 0 ..< bLen { d += ws.err1[r * bLen + i] * u.data[(i1 + i) * ws.cols + k] }; ws.w[r * ws.cols + k] -= d } }
    }
    public static func referenceMagnitude(weight: MatrixF64, sparsity: Double) -> (weight: MatrixF64, keep: [Bool]) {
        let mags = weight.data.map { Swift.abs($0) }; let thresh = mags.sorted()[min(mags.count - 1, max(0, Int(Double(mags.count) * sparsity)))]
        var (out, keep) = (weight.data, [Bool](repeating: false, count: mags.count))
        for i in mags.indices { keep[i] = mags[i] > thresh; if !keep[i] { out[i] = 0.0 } }
        return (MatrixF64(rows: weight.rows, cols: weight.cols, data: out), keep)
    }
    public static func referenceWanda(weight: MatrixF64, hessian: MatrixF64, sparsity: Double) -> (weight: MatrixF64, keep: [Bool]) {
        let sqrtDiag = (0 ..< weight.cols).map { max(hessian.data[$0 * hessian.cols + $0], 0.0).squareRoot() }
        let pruneCount = min(weight.cols, max(0, Int(Double(weight.cols) * sparsity))); var (out, keep) = (weight.data, [Bool](repeating: true, count: weight.data.count))
        for r in 0 ..< weight.rows {
            let rowStart = r * weight.cols
            let order = (0 ..< weight.cols).sorted { a, b in let (sa, sb) = (Swift.abs(weight.data[rowStart + a]) * sqrtDiag[a], Swift.abs(weight.data[rowStart + b]) * sqrtDiag[b]); return sa == sb ? a < b : sa < sb }
            for c in order.prefix(pruneCount) { (keep[rowStart + c], out[rowStart + c]) = (false, 0.0) }
        }
        return (MatrixF64(rows: weight.rows, cols: weight.cols, data: out), keep)
    }
    public static func referenceSVD(weight: MatrixF64, hessian: MatrixF64?, keepRatio: Double) -> MatrixF64 {
        let l = hessian.map { MatrixLinalgF64.whiteningFactor($0) } ?? MatrixF64.eye(weight.cols); let lInv = MatrixLinalgF64.invertLower(l)
        let k = max(1, min(Int(Double(weight.rows * weight.cols) * keepRatio / Double(weight.rows + weight.cols)), min(weight.rows, weight.cols)))
        let (u, s, vt) = MatrixLinalgF64.economySVD(weight.matmul(l)); let sqrtS = (0 ..< k).map { max(s[$0], 0.0).squareRoot() }
        var (uData, vData) = ([Double](repeating: 0, count: weight.rows * k), [Double](repeating: 0, count: k * weight.cols))
        for r in 0 ..< weight.rows { for c in 0 ..< k { uData[r * k + c] = u.data[r * u.cols + c] * sqrtS[c] } }
        for r in 0 ..< k { for c in 0 ..< weight.cols { vData[r * weight.cols + c] = sqrtS[r] * vt.data[r * weight.cols + c] } }
        return MatrixF64(rows: weight.rows, cols: k, data: uData).matmul(MatrixF64(rows: k, cols: weight.cols, data: vData).matmul(lInv))
    }
}

extension QuantOperatorWordCompleteness {
    public static func refAWQScaleCandidate(bits: Int, groupSize: Int) -> AWQScaleQuantizer {
        { weights, scales in weights.map { referenceAWQPseudoQuantize(weight: $0.scaledColumns(scales), bits: bits, groupSize: groupSize).weight.scaledColumns(scales, divide: true) } }
    }
    public static func wordAWQScaleCandidate(bits: Int, groupSize: Int) -> AWQScaleQuantizer {
        { weights, scales in
            let word = buildWord(for: bits == 4 ? .awqW4G64 : .awqW3G64, groupSize: groupSize)
            return weights.map { evaluateWord(QuantOperatorWord(name: "awq.cand", operators: [.gaugeDiagFolded(.init(scales: scales, alpha: 0))] + word.operators), initialState: OperatorWordState(weight: $0, groupSize: groupSize)).reconstructedWeight().scaledColumns(scales, divide: true) }
        }
    }
    public static func refAWQClipCandidate(bits: Int, groupSize: Int) -> AWQClipQuantizer {
        { w, maxVal in referenceAWQPseudoQuantize(weight: clampMatrix(w, maxVal: maxVal, groupSize: groupSize), bits: bits, groupSize: groupSize).weight }
    }
    public static func wordAWQClipCandidate(bits: Int, groupSize: Int) -> AWQClipQuantizer {
        { w, maxVal in
            let awqWord = buildWord(for: bits == 4 ? .awqW4G64 : .awqW3G64, groupSize: groupSize)
            return evaluateWord(QuantOperatorWord(name: "awq.clip", operators: [.restrictGrid(.init(.box(maxVal: maxVal, groupSize: groupSize)))] + awqWord.operators), initialState: OperatorWordState(weight: w, groupSize: groupSize)).reconstructedWeight()
        }
    }
    public static func clampMatrix(_ weight: MatrixF64, maxVal: [Double], groupSize: Int) -> MatrixF64 {
        let groups = weight.cols / groupSize; var out = weight.data
        for r in 0 ..< weight.rows { for c in 0 ..< weight.cols { let (b, idx) = (maxVal[r * groups + (c / groupSize)], r * weight.cols + c); out[idx] = min(max(out[idx], -b), b) } }
        return MatrixF64(rows: weight.rows, cols: weight.cols, data: out)
    }
    public static func compareMatrix(
        weight: MatrixF64, hessian: MatrixF64? = nil, activations: MatrixF64? = nil,
        method: QuantMethodKind, groupSize: Int = 64, referenceBlockSize: Int? = nil
    ) -> (report: QuantCompletenessReport, refWeight: MatrixF64, wordWeight: MatrixF64) {
        let act = activations ?? MatrixF64.eye(weight.cols); let h = hessian ?? act.covariance()
        let (refW, wordW, agree, awq): (MatrixF64, MatrixF64, Double, AWQAgreementDetails?)
        switch method {
        case .rtnW4G64, .rtnW3G64:
            let (r, s) = (referenceRTN(weight: weight, bits: method.bits, groupSize: groupSize), evaluateWord(buildWord(for: method, groupSize: groupSize), initialState: OperatorWordState(weight: weight, groupSize: groupSize)))
            (refW, wordW, agree, awq) = (r.weight, s.reconstructedWeight(), fractionEqual(r.codes, s.codes ?? []), nil)
        case .gptqW4G64, .gptqW3G64:
            let (r, s) = (referenceGPTQ(weight: weight, hessian: h, bits: method.bits, groupSize: groupSize, blockSize: referenceBlockSize ?? groupSize), evaluateWord(buildWord(for: method, groupSize: groupSize, hessian: h), initialState: OperatorWordState(weight: weight, hessian: h, groupSize: groupSize)))
            (refW, wordW, agree, awq) = (r.weight, s.reconstructedWeight(), fractionEqual(r.codes, s.codes ?? []), nil)
        case .awqW4G64, .awqW3G64:
            let res = compareSingleAWQ(weight: weight, inputs: act, method: method, groupSize: groupSize); (refW, wordW, agree, awq) = (res.refW, res.wordW, res.agree, res.details)
        case .magnitude50:
            let (r, s) = (referenceMagnitude(weight: weight, sparsity: 0.5), evaluateWord(buildWord(for: method, groupSize: groupSize), initialState: OperatorWordState(weight: weight, groupSize: groupSize)))
            (refW, wordW, agree, awq) = (r.weight, s.reconstructedWeight(), fractionEqual(r.keep, s.mask ?? []), nil)
        case .wanda50:
            let (r, s) = (referenceWanda(weight: weight, hessian: h, sparsity: 0.5), evaluateWord(buildWord(for: method, groupSize: groupSize, hessian: h), initialState: OperatorWordState(weight: weight, hessian: h, groupSize: groupSize)))
            (refW, wordW, agree, awq) = (r.weight, s.reconstructedWeight(), fractionEqual(r.keep, s.mask ?? []), nil)
        case .svdKeep08, .svdLLMKeep08:
            let hUse: MatrixF64? = method == .svdLLMKeep08 ? h : nil
            let (r, s) = (referenceSVD(weight: weight, hessian: hUse, keepRatio: 0.8), evaluateWord(buildWord(for: method, groupSize: groupSize, hessian: hUse), initialState: OperatorWordState(weight: weight, hessian: hUse, groupSize: groupSize)))
            (refW, wordW, agree, awq) = (r, s.reconstructedWeight(), 1.0, nil)
        }
        let gap = maxMatrixDiff(act.matmul(refW.transposed()), act.matmul(wordW.transposed()))
        return (QuantCompletenessReport(methodName: method.rawValue, integerCodeAgreement: agree, maxRelFrobeniusDiff: wordW.relativeFrobeniusDiff(to: refW), maxLogitGap: gap, counts: QuantCompletenessCounts(layers: 1, matrices: 1, hasDiscreteChoices: method.hasDiscreteChoices), awqDetails: awq), refW, wordW)
    }
    private static func compareSingleAWQ(weight: MatrixF64, inputs: MatrixF64, method: QuantMethodKind, groupSize: Int) -> (refW: MatrixF64, wordW: MatrixF64, agree: Double, details: AWQAgreementDetails) {
        let blockOut: AWQBlockOutput = { ws in inputs.matmul(ws[0].transposed()) }
        let (refS, refA) = awqSearchScale(inputs: inputs, blockOutput: blockOut, weights: [weight], quantizer: refAWQScaleCandidate(bits: method.bits, groupSize: groupSize))
        let (wordS, wordA) = awqSearchScale(inputs: inputs, blockOutput: blockOut, weights: [weight], quantizer: wordAWQScaleCandidate(bits: method.bits, groupSize: groupSize))
        let refClip = awqSearchClip(weight: weight.scaledColumns(refS), inputs: inputs.scaledColumns(refS, divide: true), quantizer: refAWQClipCandidate(bits: method.bits, groupSize: groupSize), groupSize: groupSize)
        let wordClip = awqSearchClip(weight: weight.scaledColumns(wordS), inputs: inputs.scaledColumns(wordS, divide: true), quantizer: wordAWQClipCandidate(bits: method.bits, groupSize: groupSize), groupSize: groupSize)
        let refFinal = referenceAWQPseudoQuantize(weight: clampMatrix(weight.scaledColumns(refS), maxVal: refClip, groupSize: groupSize), bits: method.bits, groupSize: groupSize)
        let wordState = evaluateWord(buildWord(for: method, groupSize: groupSize, awq: AWQWordArgs(scales: wordS, alpha: wordA, clipMax: wordClip)), initialState: OperatorWordState(weight: weight, activations: inputs, groupSize: groupSize))
        let (alphaAg, clipAg, codeAg) = (refA == wordA ? 1.0 : 0.0, fractionEqual(refClip, wordClip), fractionEqual(refFinal.codes, wordState.codes ?? []))
        return (refFinal.weight, wordState.reconstructedWeight(), min(alphaAg, min(clipAg, codeAg)), AWQAgreementDetails(scaleAlphaAgreement: alphaAg, clipAgreement: clipAg, finalCodeAgreement: codeAg))
    }
    public static func fractionEqual<T: Equatable>(_ a: [T], _ b: [T]) -> Double {
        guard !a.isEmpty, a.count == b.count else { return 0.0 }
        var matches = 0; for i in a.indices where a[i] == b[i] { matches += 1 }; return Double(matches) / Double(a.count)
    }
    public static func maxMatrixDiff(_ a: MatrixF64, _ b: MatrixF64) -> Double {
        var best = 0.0; for i in a.data.indices { best = max(best, Swift.abs(a.data[i] - b.data[i])) }; return best
    }
    public static func compareLogits(_ refLogits: MLXArray, _ wordLogits: MLXArray) -> (maxLogitGap: Double, greedyMatch: Bool) {
        let gap = abs(refLogits.asType(.float32) - wordLogits.asType(.float32)).max()
        let (refTop, wordTop) = (argMax(refLogits[0..., -1, 0...], axis: -1), argMax(wordLogits[0..., -1, 0...], axis: -1))
        eval(gap, refTop, wordTop); return (Double(gap.item(Float.self)), refTop.asArray(Int32.self) == wordTop.asArray(Int32.self))
    }
}
