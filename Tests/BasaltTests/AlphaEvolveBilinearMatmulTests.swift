import BasaltCore
import Foundation
import Testing

private enum BilinearMatmulFixtures {
    static func deterministicMatrix(count: Int, seed: UInt64) -> [Double] {
        var state = seed
        var values: [Double] = []
        values.reserveCapacity(count)
        for _ in 0 ..< count {
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            let unit = Double((state >> 11) & ((1 << 53) - 1)) / Double(1 << 53)
            values.append((unit - 0.5) * 4.0)
        }
        return values
    }

    static func deterministicComplexMatrix(count: Int, seed: UInt64) -> [ComplexScalar] {
        let raw = deterministicMatrix(count: count * 2, seed: seed)
        return (0 ..< count).map { ComplexScalar(real: raw[$0 * 2], imag: raw[$0 * 2 + 1]) }
    }
}

@Suite("H-I1 AlphaEvolve Bilinear Matmul Decompositions and Roofline Gate (#1310)")
struct AlphaEvolveBilinearMatmulTests {
    @Test("Strassen 2x2 and Winograd 2x2 satisfy the exact rank-7 bilinear tensor identity")
    func strassenAndWinogradExactTensorIdentity() throws {
        let strassen = AlphaEvolveBilinearMatmulCore.strassen2x2Factor()
        let winograd = AlphaEvolveBilinearMatmulCore.winograd2x2Factor()

        let strassenReport = try AlphaEvolveBilinearMatmulCore.verifyTensorIdentity(strassen)
        #expect(strassenReport.isExact)
        #expect(strassenReport.rank == 7)
        #expect(strassenReport.maxResidual < 1e-14)
        #expect(!strassenReport.isComplex)

        let winogradReport = try AlphaEvolveBilinearMatmulCore.verifyTensorIdentity(winograd)
        #expect(winogradReport.isExact)
        #expect(winogradReport.rank == 7)
        #expect(winogradReport.maxResidual < 1e-14)
        #expect(!winogradReport.isComplex)
    }

    @Test("Strassen 2x2, Winograd 2x2, recursive 4x4, and blocked 8x8 achieve FP64 parity under 1e-11")
    func fp64ParityAcrossAllRealBilinearSchemes() throws {
        let cases: [(BilinearSchemeKind, Int, Int, Int)] = [
            (.strassen2x2Rank7, 2, 7, 8),
            (.winograd2x2Rank7, 2, 7, 8),
            (.recursiveStrassen4x4Rank49, 4, 49, 64),
            (.blockedStrassen8x8, 8, 343, 512),
            (.blockedStrassen8x8, 16, 2744, 4096),
        ]
        for (index, item) in cases.enumerated() {
            let (scheme, dim, expectedRank, expectedNaive) = item
            let matA = BilinearMatmulFixtures.deterministicMatrix(count: dim * dim, seed: 0x1310_0001 &+ UInt64(index) &* 97)
            let matB = BilinearMatmulFixtures.deterministicMatrix(count: dim * dim, seed: 0x1310_00F1 &+ UInt64(index) &* 131)
            let report = try AlphaEvolveBilinearMatmulCore.verifyParity(a: matA, b: matB, dimension: dim, scheme: scheme, tolerance: 1e-11)
            #expect(report.withinAdmissionBound)
            #expect(report.rank == expectedRank)
            #expect(report.naiveMultiplications == expectedNaive)
            #expect(report.maxAbsError < 1e-11)
            #expect(report.relativeFrobeniusError < 1e-11)
            #expect(abs(report.multiplicationSavingRatio - scheme.multiplicationSavingRatio) < 1e-12)
        }
    }

    @Test("FP32 and FP64-accumulated Float bilinear matmul achieves #228 parity under 1e-4")
    func fp32AndMixedAccumulationParity() throws {
        let schemes: [(BilinearSchemeKind, Int)] = [
            (.strassen2x2Rank7, 2),
            (.winograd2x2Rank7, 2),
            (.recursiveStrassen4x4Rank49, 4),
            (.blockedStrassen8x8, 8),
        ]
        for (index, item) in schemes.enumerated() {
            let (scheme, dim) = item
            let matA = BilinearMatmulFixtures.deterministicMatrix(count: dim * dim, seed: 0x4200 &+ UInt64(index)).map { Float($0) }
            let matB = BilinearMatmulFixtures.deterministicMatrix(count: dim * dim, seed: 0x9900 &+ UInt64(index)).map { Float($0) }
            let fp32Report = try AlphaEvolveBilinearMatmulCore.verifyParityFloat(a: matA, b: matB, dimension: dim, scheme: scheme, accumulation: .fp32, tolerance: 1e-4)
            #expect(fp32Report.withinAdmissionBound)
            #expect(fp32Report.maxAbsError < 1e-4)
            let fp64Report = try AlphaEvolveBilinearMatmulCore.verifyParityFloat(a: matA, b: matB, dimension: dim, scheme: scheme, accumulation: .fp64, tolerance: 1e-4)
            #expect(fp64Report.withinAdmissionBound)
            #expect(fp64Report.maxAbsError < 1e-5)
        }
    }

    @Test("Complex 2x2 Gauss 3-mult Strassen matches naive complex GEMM exactly")
    func complex2x2GaussStrassenParity() throws {
        let a = BilinearMatmulFixtures.deterministicComplexMatrix(count: 4, seed: 0xCAFE_1310)
        let b = BilinearMatmulFixtures.deterministicComplexMatrix(count: 4, seed: 0xBEEF_1310)
        let reference = try AlphaEvolveBilinearMatmulCore.naiveComplexGemm(a, b, m: 2, k: 2, n: 2)
        let candidate = try AlphaEvolveBilinearMatmulCore.multiplyComplex2x2GaussStrassen(a, b)
        let maxErr = zip(candidate, reference).reduce(0.0) { max($0, ($1.0 - $1.1).magnitude) }
        #expect(maxErr < 1e-12)
    }

    @Test("Complex 4x4 unitary DFT bilinear factor verifies exact complex Brent identity and real-valued parity")
    func complex4x4FactorVerificationAndRank48Rejection() throws {
        let s2 = AlphaEvolveBilinearMatmulCore.strassen2x2Factor()
        let s4 = try AlphaEvolveBilinearMatmulCore.kroneckerProduct(s2, s2)
        let complex4 = try AlphaEvolveBilinearMatmulCore.unitaryDFT4x4ComplexTransform(s4)

        let idReport = try AlphaEvolveBilinearMatmulCore.verifyTensorIdentity(complex4)
        #expect(idReport.isExact)
        #expect(idReport.isComplex)
        #expect(idReport.rank == 49)
        #expect(idReport.maxResidual < 1e-12)

        let a = BilinearMatmulFixtures.deterministicMatrix(count: 16, seed: 0x7711)
        let b = BilinearMatmulFixtures.deterministicMatrix(count: 16, seed: 0x8822)
        let realResult = try complex4.multiplyComplexOnReal(a: a, b: b)
        #expect(realResult.maxImaginaryLeakage < 1e-12)

        let parity = try AlphaEvolveBilinearMatmulCore.verifyFactorParity(a: a, b: b, factor: complex4, scheme: .recursiveStrassen4x4Rank49, tolerance: 1e-11)
        #expect(parity.withinAdmissionBound)
        #expect(parity.maxAbsError < 1e-11)

        let uIm48 = try #require(complex4.uImag).prefix(48)
        let vIm48 = try #require(complex4.vImag).prefix(48)
        let wIm48 = try #require(complex4.wImag).prefix(48)
        let uC48 = zip(complex4.u.prefix(48), uIm48).map { zip($0.0, $0.1).map { ComplexScalar(real: $0.0, imag: $0.1) } }
        let vC48 = zip(complex4.v.prefix(48), vIm48).map { zip($0.0, $0.1).map { ComplexScalar(real: $0.0, imag: $0.1) } }
        let wC48 = zip(complex4.w.prefix(48), wIm48).map { zip($0.0, $0.1).map { ComplexScalar(real: $0.0, imag: $0.1) } }
        let invalid48 = try BilinearTensorFactor(rows: 4, inner: 4, cols: 4, uComplex: uC48, vComplex: vC48, wComplex: wC48)
        let rejected = try AlphaEvolveBilinearMatmulCore.validateAlphaEvolve4x4Rank48Factor(invalid48)
        #expect(!rejected.isExact)
        #expect(rejected.maxResidual > 0.01)
    }

    @Test("Roofline admission gate rejects memory-bound decode M=1 and admits compute-bound prefill M=N=K=512")
    func rooflineAdmissionGateBehavior() throws {
        let decodeGate = try BilinearRooflineGate.evaluate(m: 1, n: 4096, k: 4096, bytesPerElement: 2)
        #expect(!decodeGate.admitted)
        #expect(decodeGate.arithmeticIntensity < 2.0)
        #expect(decodeGate.ridgePointFlopPerByte == 55.0)

        let prefillFP16 = try BilinearRooflineGate.evaluate(m: 512, n: 512, k: 512, bytesPerElement: 2)
        #expect(prefillFP16.admitted)
        #expect(prefillFP16.arithmeticIntensity > 170.0)

        let prefillFP32 = try BilinearRooflineGate.evaluate(m: 512, n: 512, k: 512, bytesPerElement: 4)
        #expect(prefillFP32.admitted)
        #expect(prefillFP32.arithmeticIntensity > 85.0)
    }
}

extension AlphaEvolveBilinearMatmulTests {
    @Test("All entry points fail closed on mismatched dimensions, non-finite inputs, and invalid parameters")
    func failClosedValidation() throws {
        #expect(throws: MathFrontierCoreError.self) {
            _ = try AlphaEvolveBilinearMatmulCore.multiplyStrassen2x2([1.0, 2.0, 3.0] as [Double], [1.0, 2.0, 3.0, 4.0] as [Double])
        }
        #expect(throws: MathFrontierCoreError.self) {
            _ = try AlphaEvolveBilinearMatmulCore.multiplyWinograd2x2([1.0, .nan, 3.0, 4.0] as [Double], [1.0, 2.0, 3.0, 4.0] as [Double])
        }
        #expect(throws: MathFrontierCoreError.self) {
            _ = try AlphaEvolveBilinearMatmulCore.multiplyRecursiveStrassen4x4(Array(repeating: 1.0, count: 16), Array(repeating: Double.infinity, count: 16))
        }
        #expect(throws: MathFrontierCoreError.self) {
            _ = try AlphaEvolveBilinearMatmulCore.multiplyBlocked8x8(Array(repeating: 1.0, count: 49), Array(repeating: 1.0, count: 49), m: 7, k: 7, n: 7)
        }
        #expect(throws: MathFrontierCoreError.self) {
            _ = try AlphaEvolveBilinearMatmulCore.multiply(Array(repeating: 1.0, count: 16), Array(repeating: 1.0, count: 16), m: 4, k: 4, n: 4, scheme: .complex4x4AlphaEvolveRank48)
        }
        #expect(throws: MathFrontierCoreError.self) {
            _ = try BilinearRooflineGate.evaluate(m: 0, n: 512, k: 512, bytesPerElement: 2)
        }
        #expect(throws: MathFrontierCoreError.self) {
            _ = try BilinearRooflineGate.evaluate(m: 512, n: 512, k: 512, bytesPerElement: 2, ridgePointFlopPerByte: .nan)
        }
        #expect(throws: MathFrontierCoreError.self) {
            _ = try AlphaEvolveBilinearMatmulCore.multiplyComplex2x2GaussStrassen([ComplexScalar(real: .nan, imag: 0), .one, .zero, .one], [.one, .zero, .zero, .one])
        }
    }

    @Test("Direct Double and Float tile executors match naive GEMM across 2x2, 4x4, and 8x8 blocks")
    func directTileExecutorsParity() throws {
        let a2 = BilinearMatmulFixtures.deterministicMatrix(count: 4, seed: 11)
        let b2 = BilinearMatmulFixtures.deterministicMatrix(count: 4, seed: 22)
        let ref2 = try AlphaEvolveBilinearMatmulCore.naiveGemm(a2, b2, m: 2, k: 2, n: 2)
        let s2 = try AlphaEvolveBilinearMatmulCore.multiplyStrassen2x2(a2, b2)
        let w2 = try AlphaEvolveBilinearMatmulCore.multiplyWinograd2x2(a2, b2)
        let s2f = try AlphaEvolveBilinearMatmulCore.multiplyStrassen2x2(a2.map { Float($0) }, b2.map { Float($0) }, accumulation: .fp64)
        let w2f = try AlphaEvolveBilinearMatmulCore.multiplyWinograd2x2(a2.map { Float($0) }, b2.map { Float($0) }, accumulation: .fp32)
        let s2Err = zip(s2, ref2).reduce(0.0) { max($0, abs($1.0 - $1.1)) }
        let w2Err = zip(w2, ref2).reduce(0.0) { max($0, abs($1.0 - $1.1)) }
        let s2fErr = zip(s2f.map { Double($0) }, ref2).reduce(0.0) { max($0, abs($1.0 - $1.1)) }
        let w2fErr = zip(w2f.map { Double($0) }, ref2).reduce(0.0) { max($0, abs($1.0 - $1.1)) }
        #expect(s2Err < 1e-12 && w2Err < 1e-12 && s2fErr < 1e-5 && w2fErr < 1e-4)

        let a4 = BilinearMatmulFixtures.deterministicMatrix(count: 16, seed: 33)
        let b4 = BilinearMatmulFixtures.deterministicMatrix(count: 16, seed: 44)
        let ref4 = try AlphaEvolveBilinearMatmulCore.naiveGemm(a4, b4, m: 4, k: 4, n: 4)
        let c4 = try AlphaEvolveBilinearMatmulCore.multiplyRecursiveStrassen4x4(a4, b4)
        let c4f = try AlphaEvolveBilinearMatmulCore.multiplyRecursiveStrassen4x4(a4.map { Float($0) }, b4.map { Float($0) }, accumulation: .fp64)
        let c4Err = zip(c4, ref4).reduce(0.0) { max($0, abs($1.0 - $1.1)) }
        let c4fErr = zip(c4f.map { Double($0) }, ref4).reduce(0.0) { max($0, abs($1.0 - $1.1)) }
        #expect(c4Err < 1e-11 && c4fErr < 1e-4)

        let a8 = BilinearMatmulFixtures.deterministicMatrix(count: 64, seed: 55)
        let b8 = BilinearMatmulFixtures.deterministicMatrix(count: 64, seed: 66)
        let ref8 = try AlphaEvolveBilinearMatmulCore.naiveGemm(a8, b8, m: 8, k: 8, n: 8)
        let c8 = try AlphaEvolveBilinearMatmulCore.multiplyBlocked8x8(a8, b8, m: 8, k: 8, n: 8)
        let c8f = try AlphaEvolveBilinearMatmulCore.multiplyBlocked8x8(a8.map { Float($0) }, b8.map { Float($0) }, m: 8, k: 8, n: 8, accumulation: .fp64)
        let c8Err = zip(c8, ref8).reduce(0.0) { max($0, abs($1.0 - $1.1)) }
        let c8fErr = zip(c8f.map { Double($0) }, ref8).reduce(0.0) { max($0, abs($1.0 - $1.1)) }
        #expect(c8Err < 1e-11 && c8fErr < 1e-4)
    }

    @Test("BilinearSchemeKind metadata reports exact ranks, naive counts, and multiplication saving ratios")
    func schemeKindMetadataConsistency() {
        let ok = BilinearSchemeKind.allCases.allSatisfy { scheme in
            scheme.rank > 0 && scheme.rank < scheme.naiveMultiplications && scheme.multiplicationSavingRatio > 0.0
        }
        #expect(ok)
        #expect(BilinearSchemeKind.complex4x4AlphaEvolveRank48.rank == 48)
        #expect(BilinearSchemeKind.complex4x4AlphaEvolveRank48.naiveMultiplications == 64)
        #expect(abs(BilinearSchemeKind.complex4x4AlphaEvolveRank48.multiplicationSavingRatio - 0.25) < 1e-12)
        #expect(BilinearSchemeKind.blockedStrassen8x8.rank == 343)
        #expect(BilinearSchemeKind.blockedStrassen8x8.naiveMultiplications == 512)
    }
}
