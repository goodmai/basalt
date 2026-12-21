import Foundation

public enum BilinearSchemeKind: String, Sendable, Codable, CaseIterable, Equatable {
    case strassen2x2Rank7
    case winograd2x2Rank7
    case recursiveStrassen4x4Rank49
    case blockedStrassen8x8
    case complex4x4AlphaEvolveRank48

    public var tileDimension: Int {
        switch self {
        case .strassen2x2Rank7, .winograd2x2Rank7: 2
        case .recursiveStrassen4x4Rank49, .complex4x4AlphaEvolveRank48: 4
        case .blockedStrassen8x8: 8
        }
    }

    public var rank: Int {
        switch self {
        case .strassen2x2Rank7, .winograd2x2Rank7: 7
        case .recursiveStrassen4x4Rank49: 49
        case .blockedStrassen8x8: 343
        case .complex4x4AlphaEvolveRank48: 48
        }
    }

    public var naiveMultiplications: Int { tileDimension * tileDimension * tileDimension }
    public var multiplicationSavingRatio: Double { 1.0 - (Double(rank) / Double(naiveMultiplications)) }
}

public enum BilinearAccumulationPrecision: String, Sendable, Codable, Equatable {
    case fp32
    case fp64
}

public struct ComplexScalar: Sendable, Codable, Equatable {
    public let real: Double
    public let imag: Double
    public static let zero = ComplexScalar(real: 0.0, imag: 0.0)
    public static let one = ComplexScalar(real: 1.0, imag: 0.0)

    public init(real: Double, imag: Double = 0.0) {
        self.real = real
        self.imag = imag
    }

    public var isFinite: Bool { real.isFinite && imag.isFinite }
    public var magnitude: Double { hypot(real, imag) }
    public static func + (lhs: ComplexScalar, rhs: ComplexScalar) -> ComplexScalar { ComplexScalar(real: lhs.real + rhs.real, imag: lhs.imag + rhs.imag) }
    public static func - (lhs: ComplexScalar, rhs: ComplexScalar) -> ComplexScalar { ComplexScalar(real: lhs.real - rhs.real, imag: lhs.imag - rhs.imag) }
    public static func * (lhs: ComplexScalar, rhs: ComplexScalar) -> ComplexScalar {
        ComplexScalar(real: lhs.real * rhs.real - lhs.imag * rhs.imag, imag: lhs.real * rhs.imag + lhs.imag * rhs.real)
    }

    public static func gaussMultiply(_ lhs: ComplexScalar, _ rhs: ComplexScalar) -> ComplexScalar {
        let p1 = lhs.real * rhs.real
        let p2 = lhs.imag * rhs.imag
        let p3 = (lhs.real + lhs.imag) * (rhs.real + rhs.imag)
        return ComplexScalar(real: p1 - p2, imag: p3 - p1 - p2)
    }
}

public struct BilinearTensorIdentityReport: Sendable, Codable, Equatable {
    public let rows: Int
    public let inner: Int
    public let cols: Int
    public let rank: Int
    public let isComplex: Bool
    public let maxResidual: Double
    public let isExact: Bool
}

public struct BilinearParityReport: Sendable, Codable, Equatable {
    public let scheme: BilinearSchemeKind
    public let rank: Int
    public let naiveMultiplications: Int
    public let multiplicationSavingRatio: Double
    public let maxAbsError: Double
    public let relativeFrobeniusError: Double
    public let withinAdmissionBound: Bool
}

public struct BilinearRooflineGate: Sendable, Codable, Equatable {
    public static let defaultAppleSiliconRidgePoint: Double = 55.0
    public let m: Int
    public let n: Int
    public let k: Int
    public let bytesPerElement: Int
    public let ridgePointFlopPerByte: Double
    public let arithmeticIntensity: Double
    public let admitted: Bool

    public init(m: Int, n: Int, k: Int, bytesPerElement: Int = 2, ridgePointFlopPerByte: Double = BilinearRooflineGate.defaultAppleSiliconRidgePoint) throws(MathFrontierCoreError) {
        guard m > 0, n > 0, k > 0 else { throw .invalidParameter("roofline dimensions m, n, k must be > 0") }
        guard bytesPerElement > 0 else { throw .invalidParameter("bytesPerElement must be > 0") }
        guard ridgePointFlopPerByte.isFinite, ridgePointFlopPerByte > 0 else { throw .invalidParameter("ridgePointFlopPerByte must be finite and > 0") }
        let intensity = (2.0 * Double(m) * Double(n) * Double(k)) / (Double(m * k + k * n + m * n) * Double(bytesPerElement))
        self.m = m; self.n = n; self.k = k
        self.bytesPerElement = bytesPerElement
        self.ridgePointFlopPerByte = ridgePointFlopPerByte
        self.arithmeticIntensity = intensity
        self.admitted = intensity > ridgePointFlopPerByte
    }

    public static func evaluate(m: Int, n: Int, k: Int, bytesPerElement: Int = 2, ridgePointFlopPerByte: Double = BilinearRooflineGate.defaultAppleSiliconRidgePoint) throws(MathFrontierCoreError) -> BilinearRooflineGate {
        try BilinearRooflineGate(m: m, n: n, k: k, bytesPerElement: bytesPerElement, ridgePointFlopPerByte: ridgePointFlopPerByte)
    }
}

public struct BilinearTensorFactor: Sendable, Codable, Equatable {
    public let rows: Int
    public let inner: Int
    public let cols: Int
    public let u: [[Double]]
    public let v: [[Double]]
    public let w: [[Double]]
    public let uImag: [[Double]]?
    public let vImag: [[Double]]?
    public let wImag: [[Double]]?
    public var rank: Int { u.count }
    public var isComplex: Bool { uImag != nil || vImag != nil || wImag != nil }

    public init(rows: Int, inner: Int, cols: Int, u: [[Double]], v: [[Double]], w: [[Double]]) throws(MathFrontierCoreError) {
        try Self.validateShapes(rows: rows, inner: inner, cols: cols, rank: u.count)
        try Self.validateFactorSlices(u, expectedRank: u.count, expectedWidth: rows * inner, label: "u")
        try Self.validateFactorSlices(v, expectedRank: u.count, expectedWidth: inner * cols, label: "v")
        try Self.validateFactorSlices(w, expectedRank: u.count, expectedWidth: rows * cols, label: "w")
        self.rows = rows; self.inner = inner; self.cols = cols
        self.u = u; self.v = v; self.w = w
        self.uImag = nil; self.vImag = nil; self.wImag = nil
    }

    public init(rows: Int, inner: Int, cols: Int, uComplex: [[ComplexScalar]], vComplex: [[ComplexScalar]], wComplex: [[ComplexScalar]]) throws(MathFrontierCoreError) {
        try Self.validateShapes(rows: rows, inner: inner, cols: cols, rank: uComplex.count)
        let (uRe, uIm) = try Self.splitComplexSlices(uComplex, expectedRank: uComplex.count, expectedWidth: rows * inner, label: "uComplex")
        let (vRe, vIm) = try Self.splitComplexSlices(vComplex, expectedRank: uComplex.count, expectedWidth: inner * cols, label: "vComplex")
        let (wRe, wIm) = try Self.splitComplexSlices(wComplex, expectedRank: uComplex.count, expectedWidth: rows * cols, label: "wComplex")
        self.rows = rows; self.inner = inner; self.cols = cols
        self.u = uRe; self.v = vRe; self.w = wRe
        self.uImag = uIm; self.vImag = vIm; self.wImag = wIm
    }

    init(uncheckedShape: (rows: Int, inner: Int, cols: Int), u: [[Double]], v: [[Double]], w: [[Double]]) {
        self.rows = uncheckedShape.rows; self.inner = uncheckedShape.inner; self.cols = uncheckedShape.cols
        self.u = u; self.v = v; self.w = w
        self.uImag = nil; self.vImag = nil; self.wImag = nil
    }

    private static func validateShapes(rows: Int, inner: Int, cols: Int, rank: Int) throws(MathFrontierCoreError) {
        guard rows > 0, inner > 0, cols > 0 else { throw .invalidParameter("tensor factor dimensions must be > 0") }
        guard rank > 0 else { throw .emptyInput("bilinear factor rank") }
    }

    private static func validateFactorSlices(_ slices: [[Double]], expectedRank: Int, expectedWidth: Int, label: String) throws(MathFrontierCoreError) {
        guard slices.count == expectedRank else { throw .invalidDimension(expected: "\(expectedRank)", actual: slices.count) }
        for slice in slices {
            guard slice.count == expectedWidth else { throw .invalidDimension(expected: "\(expectedWidth)", actual: slice.count) }
            if slice.contains(where: { !$0.isFinite }) { throw .nonFiniteValue("bilinear factor \(label)") }
        }
    }

    private static func splitComplexSlices(_ slices: [[ComplexScalar]], expectedRank: Int, expectedWidth: Int, label: String) throws(MathFrontierCoreError) -> ([[Double]], [[Double]]) {
        guard slices.count == expectedRank else { throw .invalidDimension(expected: "\(expectedRank)", actual: slices.count) }
        var realPart: [[Double]] = []; var imagPart: [[Double]] = []
        for slice in slices {
            guard slice.count == expectedWidth else { throw .invalidDimension(expected: "\(expectedWidth)", actual: slice.count) }
            var rRow: [Double] = []; var iRow: [Double] = []
            for item in slice {
                guard item.isFinite else { throw .nonFiniteValue("bilinear factor \(label)") }
                rRow.append(item.real); iRow.append(item.imag)
            }
            realPart.append(rRow); imagPart.append(iRow)
        }
        return (realPart, imagPart)
    }
}

extension BilinearTensorFactor {
    public func verifyTensorIdentity(tolerance: Double = 1e-12) throws(MathFrontierCoreError) -> BilinearTensorIdentityReport {
        guard tolerance.isFinite, tolerance >= 0 else { throw .invalidParameter("tolerance must be finite and >= 0") }
        let maxResidual = computeIdentityResidual()
        return BilinearTensorIdentityReport(rows: rows, inner: inner, cols: cols, rank: rank, isComplex: isComplex, maxResidual: maxResidual, isExact: maxResidual.isFinite && maxResidual <= tolerance)
    }

    public func multiplyReal(a: [Double], b: [Double]) throws(MathFrontierCoreError) -> [Double] {
        try multiplyComplexOnReal(a: a, b: b).real
    }

    public func multiplyComplexOnReal(a: [Double], b: [Double]) throws(MathFrontierCoreError) -> (real: [Double], maxImaginaryLeakage: Double) {
        guard a.count == rows * inner else { throw .invalidDimension(expected: "\(rows * inner)", actual: a.count) }
        guard b.count == inner * cols else { throw .invalidDimension(expected: "\(inner * cols)", actual: b.count) }
        if a.contains(where: { !$0.isFinite }) { throw .nonFiniteValue("factor multiply A") }
        if b.contains(where: { !$0.isFinite }) { throw .nonFiniteValue("factor multiply B") }
        return isComplex ? executeComplexOnReal(a: a, b: b) : (executeReal(a: a, b: b), 0.0)
    }

    private func computeIdentityResidual() -> Double {
        var maxResidual = 0.0
        for aIdx in 0 ..< (rows * inner) {
            let (row, k1) = (aIdx / inner, aIdx % inner)
            for bIdx in 0 ..< (inner * cols) {
                let (k2, col) = (bIdx / cols, bIdx % cols)
                for cIdx in 0 ..< (rows * cols) {
                    let expected = (k1 == k2 && cIdx == row * cols + col) ? 1.0 : 0.0
                    let diff = isComplex
                        ? complexTensorResidual(aIdx: aIdx, bIdx: bIdx, cIdx: cIdx, expected: expected)
                        : realTensorResidual(aIdx: aIdx, bIdx: bIdx, cIdx: cIdx, expected: expected)
                    maxResidual = max(maxResidual, diff)
                }
            }
        }
        return maxResidual
    }

    private func realTensorResidual(aIdx: Int, bIdx: Int, cIdx: Int, expected: Double) -> Double {
        var sum = 0.0
        for r in 0 ..< rank { sum += u[r][aIdx] * v[r][bIdx] * w[r][cIdx] }
        return abs(sum - expected)
    }

    private func complexTensorResidual(aIdx: Int, bIdx: Int, cIdx: Int, expected: Double) -> Double {
        var sum = ComplexScalar.zero
        for r in 0 ..< rank {
            sum = sum + (complexEntry(u, uImag, r: r, idx: aIdx) * complexEntry(v, vImag, r: r, idx: bIdx) * complexEntry(w, wImag, r: r, idx: cIdx))
        }
        return hypot(sum.real - expected, sum.imag)
    }

    private func executeReal(a: [Double], b: [Double]) -> [Double] {
        var out = Array(repeating: 0.0, count: rows * cols)
        for r in 0 ..< rank {
            var left = 0.0; var right = 0.0
            for idx in 0 ..< a.count { left += u[r][idx] * a[idx] }
            for idx in 0 ..< b.count { right += v[r][idx] * b[idx] }
            let prod = left * right
            for cIdx in 0 ..< out.count { out[cIdx] += w[r][cIdx] * prod }
        }
        return out
    }

    private func executeComplexOnReal(a: [Double], b: [Double]) -> (real: [Double], maxImaginaryLeakage: Double) {
        var out = Array(repeating: ComplexScalar.zero, count: rows * cols)
        for r in 0 ..< rank {
            var left = ComplexScalar.zero; var right = ComplexScalar.zero
            for idx in 0 ..< a.count {
                let c = complexEntry(u, uImag, r: r, idx: idx)
                left = ComplexScalar(real: left.real + c.real * a[idx], imag: left.imag + c.imag * a[idx])
            }
            for idx in 0 ..< b.count {
                let c = complexEntry(v, vImag, r: r, idx: idx)
                right = ComplexScalar(real: right.real + c.real * b[idx], imag: right.imag + c.imag * b[idx])
            }
            let prod = ComplexScalar.gaussMultiply(left, right)
            for cIdx in 0 ..< out.count { out[cIdx] = out[cIdx] + ComplexScalar.gaussMultiply(complexEntry(w, wImag, r: r, idx: cIdx), prod) }
        }
        var maxImag = 0.0
        let realOut = out.map { item -> Double in maxImag = max(maxImag, abs(item.imag)); return item.real }
        return (realOut, maxImag)
    }

    private func complexEntry(_ real: [[Double]], _ imag: [[Double]]?, r: Int, idx: Int) -> ComplexScalar {
        ComplexScalar(real: real[r][idx], imag: imag?[r][idx] ?? 0.0)
    }
}

public enum AlphaEvolveBilinearMatmulCore {
    private struct MatrixShape { let m: Int; let k: Int; let n: Int }

    public static func strassen2x2Factor() -> BilinearTensorFactor {
        BilinearTensorFactor(
            uncheckedShape: (2, 2, 2),
            u: [[1, 0, 0, 1], [0, 0, 1, 1], [1, 0, 0, 0], [0, 0, 0, 1], [1, 1, 0, 0], [-1, 0, 1, 0], [0, 1, 0, -1]],
            v: [[1, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, -1], [-1, 0, 1, 0], [0, 0, 0, 1], [1, 1, 0, 0], [0, 0, 1, 1]],
            w: [[1, 0, 0, 1], [0, 0, 1, -1], [0, 1, 0, 1], [1, 0, 1, 0], [-1, 1, 0, 0], [0, 0, 0, 1], [1, 0, 0, 0]]
        )
    }

    public static func winograd2x2Factor() -> BilinearTensorFactor {
        BilinearTensorFactor(
            uncheckedShape: (2, 2, 2),
            u: [[1, 0, 0, 0], [0, 1, 0, 0], [1, 1, -1, -1], [0, 0, 0, 1], [0, 0, 1, 1], [-1, 0, 1, 1], [1, 0, -1, 0]],
            v: [[1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [1, -1, -1, 1], [-1, 1, 0, 0], [1, -1, 0, 1], [0, -1, 0, 1]],
            w: [[1, 1, 1, 1], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, -1, 0], [0, 1, 0, 1], [0, 1, 1, 1], [0, 0, 1, 1]]
        )
    }

    public static func verifyTensorIdentity(_ factor: BilinearTensorFactor, tolerance: Double = 1e-12) throws(MathFrontierCoreError) -> BilinearTensorIdentityReport {
        try factor.verifyTensorIdentity(tolerance: tolerance)
    }

    public static func validateAlphaEvolve4x4Rank48Factor(_ factor: BilinearTensorFactor, tolerance: Double = 1e-12) throws(MathFrontierCoreError) -> BilinearTensorIdentityReport {
        guard factor.rows == 4, factor.inner == 4, factor.cols == 4 else { throw .invalidDimension(expected: "4x4x4", actual: factor.rows) }
        guard factor.rank == BilinearSchemeKind.complex4x4AlphaEvolveRank48.rank else { throw .invalidDimension(expected: "48", actual: factor.rank) }
        return try factor.verifyTensorIdentity(tolerance: tolerance)
    }

    public static func naiveGemm(_ a: [Double], _ b: [Double], m: Int, k: Int, n: Int) throws(MathFrontierCoreError) -> [Double] {
        try validateGemmInputs(a, b, m: m, k: k, n: n)
        var out = Array(repeating: 0.0, count: m * n)
        for row in 0 ..< m {
            for kk in 0 ..< k {
                let aVal = a[row * k + kk]
                for col in 0 ..< n { out[row * n + col] += aVal * b[kk * n + col] }
            }
        }
        return out
    }

    public static func multiplyStrassen2x2(_ a: [Double], _ b: [Double]) throws(MathFrontierCoreError) -> [Double] {
        try validateGemmInputs(a, b, m: 2, k: 2, n: 2)
        return strassen2x2Unchecked(a, b)
    }

    public static func multiplyWinograd2x2(_ a: [Double], _ b: [Double]) throws(MathFrontierCoreError) -> [Double] {
        try validateGemmInputs(a, b, m: 2, k: 2, n: 2)
        return winograd2x2Unchecked(a, b)
    }

    public static func multiplyStrassen2x2(_ a: [Float], _ b: [Float], accumulation: BilinearAccumulationPrecision = .fp64) throws(MathFrontierCoreError) -> [Float] {
        try multiplyFloat(a, b, shape: MatrixShape(m: 2, k: 2, n: 2), scheme: .strassen2x2Rank7, accumulation: accumulation)
    }

    public static func multiplyWinograd2x2(_ a: [Float], _ b: [Float], accumulation: BilinearAccumulationPrecision = .fp64) throws(MathFrontierCoreError) -> [Float] {
        try multiplyFloat(a, b, shape: MatrixShape(m: 2, k: 2, n: 2), scheme: .winograd2x2Rank7, accumulation: accumulation)
    }

    public static func multiplyRecursiveStrassen4x4(_ a: [Double], _ b: [Double]) throws(MathFrontierCoreError) -> [Double] {
        try validateGemmInputs(a, b, m: 4, k: 4, n: 4)
        return strassenSquareUnchecked(a, b, n: 4)
    }

    public static func multiplyRecursiveStrassen4x4(_ a: [Float], _ b: [Float], accumulation: BilinearAccumulationPrecision = .fp64) throws(MathFrontierCoreError) -> [Float] {
        try multiplyFloat(a, b, shape: MatrixShape(m: 4, k: 4, n: 4), scheme: .recursiveStrassen4x4Rank49, accumulation: accumulation)
    }

    public static func multiplyBlocked8x8(_ a: [Double], _ b: [Double], m: Int, k: Int, n: Int) throws(MathFrontierCoreError) -> [Double] {
        try multiply(a, b, m: m, k: k, n: n, scheme: .blockedStrassen8x8)
    }

    public static func multiplyBlocked8x8(_ a: [Float], _ b: [Float], m: Int, k: Int, n: Int, accumulation: BilinearAccumulationPrecision = .fp64) throws(MathFrontierCoreError) -> [Float] {
        try multiplyFloat(a, b, shape: MatrixShape(m: m, k: k, n: n), scheme: .blockedStrassen8x8, accumulation: accumulation)
    }

    public static func multiply(_ a: [Double], _ b: [Double], m: Int, k: Int, n: Int, scheme: BilinearSchemeKind) throws(MathFrontierCoreError) -> [Double] {
        let shape = MatrixShape(m: m, k: k, n: n)
        try validateTiledGemm(a, b, shape: shape, tile: scheme.tileDimension)
        return try dispatchTiled(a, b, shape: shape, scheme: scheme)
    }
}

extension AlphaEvolveBilinearMatmulCore {
    public static func multiplyComplex2x2GaussStrassen(_ a: [ComplexScalar], _ b: [ComplexScalar]) throws(MathFrontierCoreError) -> [ComplexScalar] {
        try validateComplexMatrix(a, expectedCount: 4, context: "complex 2x2 A")
        try validateComplexMatrix(b, expectedCount: 4, context: "complex 2x2 B")
        let m1 = ComplexScalar.gaussMultiply(a[0] + a[3], b[0] + b[3])
        let m2 = ComplexScalar.gaussMultiply(a[2] + a[3], b[0])
        let m3 = ComplexScalar.gaussMultiply(a[0], b[1] - b[3])
        let m4 = ComplexScalar.gaussMultiply(a[3], b[2] - b[0])
        let m5 = ComplexScalar.gaussMultiply(a[0] + a[1], b[3])
        let m6 = ComplexScalar.gaussMultiply(a[2] - a[0], b[0] + b[1])
        let m7 = ComplexScalar.gaussMultiply(a[1] - a[3], b[2] + b[3])
        return [m1 + m4 - m5 + m7, m3 + m5, m2 + m4, m1 - m2 + m3 + m6]
    }

    public static func naiveComplexGemm(_ a: [ComplexScalar], _ b: [ComplexScalar], m: Int, k: Int, n: Int) throws(MathFrontierCoreError) -> [ComplexScalar] {
        guard m > 0, k > 0, n > 0 else { throw .invalidParameter("complex GEMM dimensions must be > 0") }
        try validateComplexMatrix(a, expectedCount: m * k, context: "complex GEMM A")
        try validateComplexMatrix(b, expectedCount: k * n, context: "complex GEMM B")
        var out = Array(repeating: ComplexScalar.zero, count: m * n)
        for row in 0 ..< m {
            for kk in 0 ..< k {
                let aVal = a[row * k + kk]
                for col in 0 ..< n { out[row * n + col] = out[row * n + col] + (aVal * b[kk * n + col]) }
            }
        }
        return out
    }

    public static func kroneckerProduct(_ lhs: BilinearTensorFactor, _ rhs: BilinearTensorFactor) throws(MathFrontierCoreError) -> BilinearTensorFactor {
        guard !lhs.isComplex, !rhs.isComplex else { throw .invalidParameter("kroneckerProduct supports real bilinear tensor factors") }
        var uOut: [[Double]] = []; var vOut: [[Double]] = []; var wOut: [[Double]] = []
        for r1 in 0 ..< lhs.rank {
            for r2 in 0 ..< rhs.rank {
                uOut.append(kroneckerMatrix(lhs.u[r1], rowsA: lhs.rows, colsA: lhs.inner, rhs.u[r2], rowsB: rhs.rows, colsB: rhs.inner))
                vOut.append(kroneckerMatrix(lhs.v[r1], rowsA: lhs.inner, colsA: lhs.cols, rhs.v[r2], rowsB: rhs.inner, colsB: rhs.cols))
                wOut.append(kroneckerMatrix(lhs.w[r1], rowsA: lhs.rows, colsA: lhs.cols, rhs.w[r2], rowsB: rhs.rows, colsB: rhs.cols))
            }
        }
        return try BilinearTensorFactor(rows: lhs.rows * rhs.rows, inner: lhs.inner * rhs.inner, cols: lhs.cols * rhs.cols, u: uOut, v: vOut, w: wOut)
    }

    public static func unitaryDFT4x4ComplexTransform(_ factor: BilinearTensorFactor) throws(MathFrontierCoreError) -> BilinearTensorFactor {
        guard factor.rows == 4, factor.inner == 4, factor.cols == 4, !factor.isComplex else {
            throw .invalidParameter("unitaryDFT4x4ComplexTransform requires a real 4x4x4 BilinearTensorFactor")
        }
        let qMat = dft4x4Matrix(inverse: false); let qInv = dft4x4Matrix(inverse: true)
        var uC: [[ComplexScalar]] = []; var vC: [[ComplexScalar]] = []; var wC: [[ComplexScalar]] = []
        for r in 0 ..< factor.rank {
            uC.append(complexMatMul4x4(complexMatMul4x4(qMat, factor.u[r].map { ComplexScalar(real: $0) }), qInv))
            vC.append(complexMatMul4x4(complexMatMul4x4(qMat, factor.v[r].map { ComplexScalar(real: $0) }), qInv))
            wC.append(complexMatMul4x4(complexMatMul4x4(qInv, factor.w[r].map { ComplexScalar(real: $0) }), qMat))
        }
        return try BilinearTensorFactor(rows: 4, inner: 4, cols: 4, uComplex: uC, vComplex: vC, wComplex: wC)
    }

    public static func verifyParity(a: [Double], b: [Double], dimension: Int, scheme: BilinearSchemeKind, tolerance: Double = 1e-11) throws(MathFrontierCoreError) -> BilinearParityReport {
        guard tolerance.isFinite, tolerance >= 0 else { throw .invalidParameter("tolerance must be finite and >= 0") }
        let reference = try naiveGemm(a, b, m: dimension, k: dimension, n: dimension)
        let candidate = try multiply(a, b, m: dimension, k: dimension, n: dimension, scheme: scheme)
        let tiles = dimension / scheme.tileDimension; let blocks = tiles * tiles * tiles
        return buildParityReport(candidate: candidate, reference: reference, scheme: scheme, rank: blocks * scheme.rank, naiveMultiplications: blocks * scheme.naiveMultiplications, tolerance: tolerance)
    }

    public static func verifyParityFloat(a: [Float], b: [Float], dimension: Int, scheme: BilinearSchemeKind, accumulation: BilinearAccumulationPrecision = .fp32, tolerance: Double = 1e-4) throws(MathFrontierCoreError) -> BilinearParityReport {
        guard tolerance.isFinite, tolerance >= 0 else { throw .invalidParameter("tolerance must be finite and >= 0") }
        let reference = try naiveGemm(a.map { Double($0) }, b.map { Double($0) }, m: dimension, k: dimension, n: dimension)
        let candidate = try multiplyFloat(a, b, shape: MatrixShape(m: dimension, k: dimension, n: dimension), scheme: scheme, accumulation: accumulation).map { Double($0) }
        let tiles = dimension / scheme.tileDimension; let blocks = tiles * tiles * tiles
        return buildParityReport(candidate: candidate, reference: reference, scheme: scheme, rank: blocks * scheme.rank, naiveMultiplications: blocks * scheme.naiveMultiplications, tolerance: tolerance)
    }

    public static func verifyFactorParity(a: [Double], b: [Double], factor: BilinearTensorFactor, scheme: BilinearSchemeKind, tolerance: Double = 1e-11) throws(MathFrontierCoreError) -> BilinearParityReport {
        guard tolerance.isFinite, tolerance >= 0 else { throw .invalidParameter("tolerance must be finite and >= 0") }
        let reference = try naiveGemm(a, b, m: factor.rows, k: factor.inner, n: factor.cols)
        let candidate = try factor.multiplyReal(a: a, b: b)
        return buildParityReport(candidate: candidate, reference: reference, scheme: scheme, rank: factor.rank, naiveMultiplications: factor.rows * factor.inner * factor.cols, tolerance: tolerance)
    }
}

extension AlphaEvolveBilinearMatmulCore {
    private static func dispatchTiled<T: FloatingPoint>(_ a: [T], _ b: [T], shape: MatrixShape, scheme: BilinearSchemeKind) throws(MathFrontierCoreError) -> [T] {
        switch scheme {
        case .strassen2x2Rank7: return blockedMultiplyUnchecked(a, b, shape: shape, tile: 2) { strassen2x2Unchecked($0, $1) }
        case .winograd2x2Rank7: return blockedMultiplyUnchecked(a, b, shape: shape, tile: 2) { winograd2x2Unchecked($0, $1) }
        case .recursiveStrassen4x4Rank49: return blockedMultiplyUnchecked(a, b, shape: shape, tile: 4) { strassenSquareUnchecked($0, $1, n: 4) }
        case .blockedStrassen8x8: return blockedMultiplyUnchecked(a, b, shape: shape, tile: 8) { strassenSquareUnchecked($0, $1, n: 8) }
        case .complex4x4AlphaEvolveRank48: throw .invalidParameter("complex4x4AlphaEvolveRank48 requires an explicit verified BilinearTensorFactor")
        }
    }

    private static func multiplyFloat(_ a: [Float], _ b: [Float], shape: MatrixShape, scheme: BilinearSchemeKind, accumulation: BilinearAccumulationPrecision) throws(MathFrontierCoreError) -> [Float] {
        try validateTiledGemm(a, b, shape: shape, tile: scheme.tileDimension)
        if accumulation == .fp64 {
            return try dispatchTiled(a.map { Double($0) }, b.map { Double($0) }, shape: shape, scheme: scheme).map { Float($0) }
        }
        return try dispatchTiled(a, b, shape: shape, scheme: scheme)
    }

    private static func buildParityReport(candidate: [Double], reference: [Double], scheme: BilinearSchemeKind, rank: Int, naiveMultiplications: Int, tolerance: Double) -> BilinearParityReport {
        var maxAbs = 0.0; var diffSq = 0.0; var refSq = 0.0
        for idx in 0 ..< reference.count {
            let diff = candidate[idx] - reference[idx]
            maxAbs = max(maxAbs, abs(diff)); diffSq += diff * diff; refSq += reference[idx] * reference[idx]
        }
        let relFrob = sqrt(diffSq) / max(sqrt(refSq), 1e-15)
        let saving = 1.0 - (Double(rank) / Double(naiveMultiplications))
        return BilinearParityReport(scheme: scheme, rank: rank, naiveMultiplications: naiveMultiplications, multiplicationSavingRatio: saving, maxAbsError: maxAbs, relativeFrobeniusError: relFrob, withinAdmissionBound: maxAbs.isFinite && relFrob.isFinite && maxAbs <= tolerance)
    }

    private static func strassen2x2Unchecked<T: FloatingPoint>(_ a: [T], _ b: [T]) -> [T] {
        let m1 = (a[0] + a[3]) * (b[0] + b[3]); let m2 = (a[2] + a[3]) * b[0]
        let m3 = a[0] * (b[1] - b[3]); let m4 = a[3] * (b[2] - b[0])
        let m5 = (a[0] + a[1]) * b[3]; let m6 = (a[2] - a[0]) * (b[0] + b[1])
        let m7 = (a[1] - a[3]) * (b[2] + b[3])
        return [m1 + m4 - m5 + m7, m3 + m5, m2 + m4, m1 - m2 + m3 + m6]
    }

    private static func winograd2x2Unchecked<T: FloatingPoint>(_ a: [T], _ b: [T]) -> [T] {
        let s1 = a[2] + a[3]; let s2 = s1 - a[0]; let s3 = a[0] - a[2]; let s4 = a[1] - s2
        let t1 = b[1] - b[0]; let t2 = b[3] - t1; let t3 = b[3] - b[1]; let t4 = t2 - b[2]
        let p1 = a[0] * b[0]; let p2 = a[1] * b[2]; let p3 = s4 * b[3]; let p4 = a[3] * t4
        let p5 = s1 * t1; let p6 = s2 * t2; let p7 = s3 * t3
        let u2 = p1 + p6; let u3 = u2 + p7
        return [p1 + p2, u2 + p5 + p3, u3 - p4, u3 + p5]
    }

    private static func strassenSquareUnchecked<T: FloatingPoint>(_ a: [T], _ b: [T], n: Int) -> [T] {
        if n == 2 { return strassen2x2Unchecked(a, b) }
        let half = n / 2
        let (a11, a12, a21, a22) = splitQuadrants(a, n: n)
        let (b11, b12, b21, b22) = splitQuadrants(b, n: n)
        let m1 = strassenSquareUnchecked(addMat(a11, a22), addMat(b11, b22), n: half)
        let m2 = strassenSquareUnchecked(addMat(a21, a22), b11, n: half)
        let m3 = strassenSquareUnchecked(a11, subMat(b12, b22), n: half)
        let m4 = strassenSquareUnchecked(a22, subMat(b21, b11), n: half)
        let m5 = strassenSquareUnchecked(addMat(a11, a12), b22, n: half)
        let m6 = strassenSquareUnchecked(subMat(a21, a11), addMat(b11, b12), n: half)
        let m7 = strassenSquareUnchecked(subMat(a12, a22), addMat(b21, b22), n: half)
        return mergeQuadrants(addMat(subMat(addMat(m1, m4), m5), m7), addMat(m3, m5), addMat(m2, m4), addMat(addMat(subMat(m1, m2), m3), m6), half: half)
    }

    private static func blockedMultiplyUnchecked<T: FloatingPoint>(_ a: [T], _ b: [T], shape: MatrixShape, tile: Int, kernel: ([T], [T]) -> [T]) -> [T] {
        var out = Array(repeating: T.zero, count: shape.m * shape.n)
        for bm in stride(from: 0, to: shape.m, by: tile) {
            for bn in stride(from: 0, to: shape.n, by: tile) {
                for bk in stride(from: 0, to: shape.k, by: tile) {
                    let cTile = kernel(extractTile(a, strideCols: shape.k, rowOffset: bm, colOffset: bk, tile: tile), extractTile(b, strideCols: shape.n, rowOffset: bk, colOffset: bn, tile: tile))
                    accumulateTile(&out, tileData: cTile, strideCols: shape.n, rowOffset: bm, colOffset: bn, tile: tile)
                }
            }
        }
        return out
    }
}

extension AlphaEvolveBilinearMatmulCore {
    private static func splitQuadrants<T: FloatingPoint>(_ mat: [T], n: Int) -> ([T], [T], [T], [T]) {
        let h = n / 2
        return (extractTile(mat, strideCols: n, rowOffset: 0, colOffset: 0, tile: h), extractTile(mat, strideCols: n, rowOffset: 0, colOffset: h, tile: h), extractTile(mat, strideCols: n, rowOffset: h, colOffset: 0, tile: h), extractTile(mat, strideCols: n, rowOffset: h, colOffset: h, tile: h))
    }

    private static func mergeQuadrants<T: FloatingPoint>(_ c11: [T], _ c12: [T], _ c21: [T], _ c22: [T], half: Int) -> [T] {
        let n = half * 2
        var out = Array(repeating: T.zero, count: n * n)
        for row in 0 ..< half {
            for col in 0 ..< half {
                let s = row * half + col
                out[row * n + col] = c11[s]; out[row * n + half + col] = c12[s]
                out[(half + row) * n + col] = c21[s]; out[(half + row) * n + half + col] = c22[s]
            }
        }
        return out
    }

    private static func extractTile<T: FloatingPoint>(_ mat: [T], strideCols: Int, rowOffset: Int, colOffset: Int, tile: Int) -> [T] {
        var out = Array(repeating: T.zero, count: tile * tile)
        for row in 0 ..< tile { for col in 0 ..< tile { out[row * tile + col] = mat[(rowOffset + row) * strideCols + colOffset + col] } }
        return out
    }

    private static func accumulateTile<T: FloatingPoint>(_ out: inout [T], tileData: [T], strideCols: Int, rowOffset: Int, colOffset: Int, tile: Int) {
        for row in 0 ..< tile { for col in 0 ..< tile { out[(rowOffset + row) * strideCols + colOffset + col] += tileData[row * tile + col] } }
    }

    private static func addMat<T: FloatingPoint>(_ lhs: [T], _ rhs: [T]) -> [T] { zip(lhs, rhs).map { $0 + $1 } }
    private static func subMat<T: FloatingPoint>(_ lhs: [T], _ rhs: [T]) -> [T] { zip(lhs, rhs).map { $0 - $1 } }

    private static func kroneckerMatrix(_ a: [Double], rowsA: Int, colsA: Int, _ b: [Double], rowsB: Int, colsB: Int) -> [Double] {
        let outCols = colsA * colsB
        var out = Array(repeating: 0.0, count: rowsA * rowsB * outCols)
        for i1 in 0 ..< rowsA {
            for j1 in 0 ..< colsA {
                let aVal = a[i1 * colsA + j1]
                for i2 in 0 ..< rowsB {
                    for j2 in 0 ..< colsB { out[(i1 * rowsB + i2) * outCols + j1 * colsB + j2] = aVal * b[i2 * colsB + j2] }
                }
            }
        }
        return out
    }

    private static func dft4x4Matrix(inverse: Bool) -> [ComplexScalar] {
        let s = inverse ? -0.5 : 0.5
        let table = [ComplexScalar(real: 0.5), ComplexScalar(real: 0.0, imag: s), ComplexScalar(real: -0.5), ComplexScalar(real: 0.0, imag: -s)]
        return (0 ..< 16).map { table[(($0 / 4) * ($0 % 4)) % 4] }
    }

    private static func complexMatMul4x4(_ lhs: [ComplexScalar], _ rhs: [ComplexScalar]) -> [ComplexScalar] {
        var out = Array(repeating: ComplexScalar.zero, count: 16)
        for row in 0 ..< 4 {
            for kk in 0 ..< 4 {
                let aVal = lhs[row * 4 + kk]
                for col in 0 ..< 4 { out[row * 4 + col] = out[row * 4 + col] + (aVal * rhs[kk * 4 + col]) }
            }
        }
        return out
    }

    private static func validateGemmInputs<T: FloatingPoint>(_ a: [T], _ b: [T], m: Int, k: Int, n: Int) throws(MathFrontierCoreError) {
        guard m > 0, k > 0, n > 0 else { throw .invalidParameter("GEMM dimensions m, k, n must be > 0") }
        guard a.count == m * k else { throw .invalidDimension(expected: "\(m * k)", actual: a.count) }
        guard b.count == k * n else { throw .invalidDimension(expected: "\(k * n)", actual: b.count) }
        if a.contains(where: { !$0.isFinite }) { throw .nonFiniteValue("matrix A") }
        if b.contains(where: { !$0.isFinite }) { throw .nonFiniteValue("matrix B") }
    }

    private static func validateTiledGemm<T: FloatingPoint>(_ a: [T], _ b: [T], shape: MatrixShape, tile: Int) throws(MathFrontierCoreError) {
        try validateGemmInputs(a, b, m: shape.m, k: shape.k, n: shape.n)
        guard shape.m % tile == 0 else { throw .invalidDimension(expected: "multiple of \(tile)", actual: shape.m) }
        guard shape.k % tile == 0 else { throw .invalidDimension(expected: "multiple of \(tile)", actual: shape.k) }
        guard shape.n % tile == 0 else { throw .invalidDimension(expected: "multiple of \(tile)", actual: shape.n) }
    }

    private static func validateComplexMatrix(_ matrix: [ComplexScalar], expectedCount: Int, context: String) throws(MathFrontierCoreError) {
        guard matrix.count == expectedCount else { throw .invalidDimension(expected: "\(expectedCount)", actual: matrix.count) }
        if matrix.contains(where: { !$0.isFinite }) { throw .nonFiniteValue(context) }
    }
}
