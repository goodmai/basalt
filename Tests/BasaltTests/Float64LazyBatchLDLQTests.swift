import BasaltCore
import Foundation
import MLX
import Testing
@testable import BasaltInference

@Suite("Float64 Lazy-Batch LDLQ Cholesky & Rounding Solver (#1405)")
struct Float64LazyBatchLDLQTests {
    @Test("Damped inverse of an asymmetric Hessian across tile boundaries", arguments: [1, 12, 31, 32, 33, 65])
    func factorProducesExactUpperCholesky(k: Int) throws {
        var rng = TestSplitMix64(seed: 140501)
        let raw = makeRandomDoubles(count: k * k, rng: &rng)
        var asymH = [Double](repeating: 0.0, count: k * k)
        for i in 0 ..< k {
            for j in 0 ..< k {
                var dot = 0.0
                for p in 0 ..< k {
                    dot += raw[p * k + i] * raw[p * k + j]
                }
                let skew = Double(i - j) * 0.02
                asymH[i * k + j] = dot + skew
            }
            asymH[i * k + i] += 0.25
        }
        let hArray = Device.withDefaultDevice(.cpu) { MLXArray(asymH, [k, k]) }
        let uArray = try Float64LazyBatchLDLQ.factor(hessian: hArray, damp: 0.01)
        #expect(uArray.dtype == .float64)
        #expect(uArray.shape == [k, k])
        let uHost = readDoubles(uArray)
        verifyUpperCholeskyOfInverse(uHost: uHost, rawHessian: asymH, dim: k, damp: 0.01, tolerance: 1e-11)
    }

    @Test("Factor retries with tenfold and hundredfold damping")
    func factorEscalatesDamping() throws {
        let h10 = [
            2.0, 0.0, 0.0, 0.0,
            0.0, 2.0, 0.0, 0.0,
            0.0, 0.0, 2.0, 0.0,
            0.0, 0.0, 0.0, -0.05,
        ]
        let u10 = try Float64LazyBatchLDLQ.factor(
            hessian: Device.withDefaultDevice(.cpu) { MLXArray(h10, [4, 4]) },
            damp: 0.01
        )
        verifyUpperCholeskyOfInverse(uHost: readDoubles(u10), rawHessian: h10, dim: 4, damp: 0.1, tolerance: 1e-12)

        let h100 = [
            2.0, 0.0, 0.0, 0.0,
            0.0, 2.0, 0.0, 0.0,
            0.0, 0.0, 2.0, 0.0,
            0.0, 0.0, 0.0, -0.5,
        ]
        let u100 = try Float64LazyBatchLDLQ.factor(
            hessian: Device.withDefaultDevice(.cpu) { MLXArray(h100, [4, 4]) },
            damp: 0.01
        )
        verifyUpperCholeskyOfInverse(uHost: readDoubles(u100), rawHessian: h100, dim: 4, damp: 1.0, tolerance: 1e-12)
    }

    @Test("Round achieves 100% code parity with naive column-by-column Float64 LDLQ across seeds and block sizes")
    func roundParityWithNaiveReference() throws {
        let levelsHost = (-7 ... 7).map { Double($0) * 0.35 } + [2.8]
        let levels = Device.withDefaultDevice(.cpu) { MLXArray(levelsHost, [levelsHost.count]) }
        let cases: [(seed: UInt64, rows: Int, cols: Int, blockSize: Int)] = [
            (140511, 8, 19, 7),
            (140512, 12, 37, 8),
            (140513, 6, 65, 16),
            (140514, 5, 1, 128),
        ]
        for testCase in cases {
            var rng = TestSplitMix64(seed: testCase.seed)
            let hMat = makePDHessian(dim: testCase.cols, rng: &rng)
            let xMat = makeRandomDoubles(count: testCase.rows * testCase.cols, rng: &rng)
            let hArr = Device.withDefaultDevice(.cpu) { MLXArray(hMat, [testCase.cols, testCase.cols]) }
            let xArr = Device.withDefaultDevice(.cpu) { MLXArray(xMat, [testCase.rows, testCase.cols]) }

            let uArr = try Float64LazyBatchLDLQ.factor(hessian: hArr, damp: 0.01)
            let result = try Float64LazyBatchLDLQ.round(
                matrix: xArr,
                upperFactor: uArr,
                levels: levels,
                blockSize: testCase.blockSize
            )
            #expect(result.quantized.dtype == .float64)
            #expect(result.codes.dtype == .int32)
            #expect(result.quantized.shape == [testCase.rows, testCase.cols])
            #expect(result.codes.shape == [testCase.rows, testCase.cols])

            let ref = naiveColumnByColumnLDLQ(
                x: xMat,
                u: readDoubles(uArr),
                levels: levelsHost,
                rows: testCase.rows,
                cols: testCase.cols
            )
            let actualQ = readDoubles(result.quantized)
            let actualCodes = readInt32s(result.codes)
            #expect(actualCodes == ref.codes)
            var maxDiff = 0.0
            for idx in 0 ..< actualQ.count {
                maxDiff = max(maxDiff, abs(actualQ[idx] - ref.quantized[idx]))
            }
            #expect(maxDiff < 1e-12)
        }

        let singleLevel = Device.withDefaultDevice(.cpu) { MLXArray([0.5], [1]) }
        let uSingle = try Float64LazyBatchLDLQ.factor(
            hessian: Device.withDefaultDevice(.cpu) { MLXArray([1.0, 0.0, 0.0, 2.0], [2, 2]) }
        )
        let resSingle = try Float64LazyBatchLDLQ.round(
            matrix: Device.withDefaultDevice(.cpu) { MLXArray([-1.0, 3.0, 0.0, 0.5], [2, 2]) },
            upperFactor: uSingle,
            levels: singleLevel,
            blockSize: 1
        )
        #expect(readInt32s(resSingle.codes) == [0, 0, 0, 0])
        #expect(readDoubles(resSingle.quantized) == [0.5, 0.5, 0.5, 0.5])
    }

    @Test("Ill-conditioned wide Hessian preserves 100% Float64 self-consistency and beats Float32 quantization loss")
    func illConditionedWideHessianStability() throws {
        let k = 512
        let m = 8
        let hHost = makeIllConditionedHadamardHessian(dim: k, conditionNumber: 1e6)
        var rng = TestSplitMix64(seed: 140599)
        let xHost = makeRandomDoubles(count: m * k, rng: &rng)
        let levelsHost = (-8 ... 7).map { (Double($0) + 0.5) * 0.28 }

        let hArr = Device.withDefaultDevice(.cpu) { MLXArray(hHost, [k, k]) }
        let xArr = Device.withDefaultDevice(.cpu) { MLXArray(xHost, [m, k]) }
        let levelsArr = Device.withDefaultDevice(.cpu) { MLXArray(levelsHost, [levelsHost.count]) }

        let damp = 1e-7
        let uArr = try Float64LazyBatchLDLQ.factor(hessian: hArr, damp: damp)
        let res128 = try Float64LazyBatchLDLQ.round(matrix: xArr, upperFactor: uArr, levels: levelsArr, blockSize: 128)
        let res64 = try Float64LazyBatchLDLQ.round(matrix: xArr, upperFactor: uArr, levels: levelsArr, blockSize: 64)

        let codes128 = readInt32s(res128.codes)
        let codes64 = readInt32s(res64.codes)
        #expect(codes128 == codes64)

        let q64 = readDoubles(res128.quantized)
        let q32 = runFloat32LDLQLossBaseline(
            x: xHost,
            hessian: hHost,
            levels: levelsHost,
            rows: m,
            cols: k,
            damp: damp
        )
        let loss64 = quadraticLoss(x: xHost, q: q64, hessian: hHost, rows: m, cols: k)
        let loss32 = quadraticLoss(x: xHost, q: q32, hessian: hHost, rows: m, cols: k)
        #expect(loss64.isFinite && loss32.isFinite)
        #expect(loss64 < loss32)
    }

    @Test("Invalid dimensions, non-PD Hessians, NaNs, and mismatched shapes throw BasaltError")
    func errorPathsThrowInvalidRequestStructure() {
        let nonSquare = Device.withDefaultDevice(.cpu) { MLXArray([Double](repeating: 1.0, count: 6), [2, 3]) }
        expectInvalidRequest { _ = try Float64LazyBatchLDLQ.factor(hessian: nonSquare) }

        let emptyH = Device.withDefaultDevice(.cpu) { MLXArray.zeros([0, 0], dtype: .float64) }
        expectInvalidRequest { _ = try Float64LazyBatchLDLQ.factor(hessian: emptyH) }

        let nanH = Device.withDefaultDevice(.cpu) { MLXArray([1.0, 0.0, 0.0, Double.nan], [2, 2]) }
        expectInvalidRequest { _ = try Float64LazyBatchLDLQ.factor(hessian: nanH) }

        let zeroH = Device.withDefaultDevice(.cpu) { MLXArray([Double](repeating: 0.0, count: 9), [3, 3]) }
        expectInvalidRequest { _ = try Float64LazyBatchLDLQ.factor(hessian: zeroH) }

        let nonPD = Device.withDefaultDevice(.cpu) { MLXArray([10.0, 0.0, 0.0, -5.0], [2, 2]) }
        expectInvalidRequest { _ = try Float64LazyBatchLDLQ.factor(hessian: nonPD, damp: 0.01) }

        let pd = Device.withDefaultDevice(.cpu) { MLXArray([2.0, 0.0, 0.0, 2.0], [2, 2]) }
        expectInvalidRequest { _ = try Float64LazyBatchLDLQ.factor(hessian: pd, damp: -0.1) }

        let x2x3 = Device.withDefaultDevice(.cpu) { MLXArray([Double](repeating: 0.1, count: 6), [2, 3]) }
        let u3x3 = Device.withDefaultDevice(.cpu) { MLXArray([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], [3, 3]) }
        let u2x2 = Device.withDefaultDevice(.cpu) { MLXArray([1.0, 0.0, 0.0, 1.0], [2, 2]) }
        let levels = Device.withDefaultDevice(.cpu) { MLXArray([-1.0, 1.0], [2]) }

        expectInvalidRequest { _ = try Float64LazyBatchLDLQ.round(matrix: x2x3, upperFactor: u2x2, levels: levels) }
        expectInvalidRequest { _ = try Float64LazyBatchLDLQ.round(matrix: x2x3, upperFactor: u3x3, levels: levels, blockSize: 0) }

        let unsortedLevels = Device.withDefaultDevice(.cpu) { MLXArray([1.0, -1.0], [2]) }
        expectInvalidRequest { _ = try Float64LazyBatchLDLQ.round(matrix: x2x3, upperFactor: u3x3, levels: unsortedLevels) }

        let zeroDiagU = Device.withDefaultDevice(.cpu) { MLXArray([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], [3, 3]) }
        expectInvalidRequest { _ = try Float64LazyBatchLDLQ.round(matrix: x2x3, upperFactor: zeroDiagU, levels: levels) }

        let infX = Device.withDefaultDevice(.cpu) { MLXArray([0.0, Double.infinity, 0.0, 0.0, 0.0, 0.0], [2, 3]) }
        expectInvalidRequest { _ = try Float64LazyBatchLDLQ.round(matrix: infX, upperFactor: u3x3, levels: levels) }

        let emptyX = Device.withDefaultDevice(.cpu) { MLXArray.zeros([0, 3], dtype: .float64) }
        expectInvalidRequest { _ = try Float64LazyBatchLDLQ.round(matrix: emptyX, upperFactor: u3x3, levels: levels) }

        let emptyLevels = Device.withDefaultDevice(.cpu) { MLXArray.zeros([0], dtype: .float64) }
        expectInvalidRequest { _ = try Float64LazyBatchLDLQ.round(matrix: x2x3, upperFactor: u3x3, levels: emptyLevels) }
    }
}

private struct TestSplitMix64 {
    private var state: UInt64

    init(seed: UInt64) {
        self.state = seed
    }

    mutating func nextUInt64() -> UInt64 {
        state &+= 0x9E3779B97F4A7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
        z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
        return z ^ (z >> 31)
    }

    mutating func nextUniform() -> Double {
        Double(nextUInt64() >> 11) * (1.0 / 9007199254740992.0)
    }

    mutating func nextNormal() -> Double {
        let u1 = max(1e-12, nextUniform())
        let u2 = nextUniform()
        return sqrt(-2.0 * log(u1)) * cos(2.0 * Double.pi * u2)
    }
}

private extension Float64LazyBatchLDLQTests {
    func expectInvalidRequest(_ body: () throws -> Void) {
        do {
            try body()
            Issue.record("Expected BasaltError.invalidRequestStructure")
        } catch let error as BasaltError {
            guard case .invalidRequestStructure = error else {
                Issue.record("Unexpected BasaltError case: \(error)")
                return
            }
        } catch {
            Issue.record("Unexpected error: \(error)")
        }
    }

    func readDoubles(_ array: MLXArray) -> [Double] {
        let cpu = Device.withDefaultDevice(.cpu) {
            let typed = array.dtype == .float64 ? array : array.asType(.float64, stream: .cpu)
            let flat = contiguous(typed).reshaped(-1)
            eval(flat)
            return flat
        }
        return cpu.asArray(Double.self)
    }

    func readInt32s(_ array: MLXArray) -> [Int32] {
        let flat = contiguous(array).reshaped(-1)
        eval(flat)
        return flat.asArray(Int32.self)
    }

    func makeRandomDoubles(count: Int, rng: inout TestSplitMix64) -> [Double] {
        (0 ..< count).map { _ in rng.nextNormal() }
    }

    func makePDHessian(dim k: Int, rng: inout TestSplitMix64) -> [Double] {
        let a = makeRandomDoubles(count: k * k, rng: &rng)
        var h = [Double](repeating: 0.0, count: k * k)
        for i in 0 ..< k {
            for j in i ..< k {
                var dot = 0.0
                for p in 0 ..< k {
                    dot += a[p * k + i] * a[p * k + j]
                }
                if i == j { dot += 0.1 }
                h[i * k + j] = dot
                h[j * k + i] = dot
            }
        }
        return h
    }

    func verifyUpperCholeskyOfInverse(
        uHost: [Double],
        rawHessian: [Double],
        dim k: Int,
        damp: Double,
        tolerance: Double
    ) {
        for i in 0 ..< k {
            #expect(uHost[i * k + i] > 0.0)
            for j in 0 ..< i {
                #expect(abs(uHost[i * k + j]) <= 1e-15)
            }
        }
        var sym = [Double](repeating: 0.0, count: k * k)
        var diagSum = 0.0
        for i in 0 ..< k {
            for j in 0 ..< k {
                sym[i * k + j] = 0.5 * (rawHessian[i * k + j] + rawHessian[j * k + i])
            }
            diagSum += sym[i * k + i]
        }
        let shift = damp * (diagSum / Double(k))
        for i in 0 ..< k { sym[i * k + i] += shift }

        var hInv = [Double](repeating: 0.0, count: k * k)
        for i in 0 ..< k {
            for j in 0 ..< k {
                var acc = 0.0
                for p in 0 ... min(i, j) {
                    acc += uHost[p * k + i] * uHost[p * k + j]
                }
                hInv[i * k + j] = acc
            }
        }
        var maxIdentityErr = 0.0
        for i in 0 ..< k {
            for j in 0 ..< k {
                var prod = 0.0
                for p in 0 ..< k {
                    prod += hInv[i * k + p] * sym[p * k + j]
                }
                let target = i == j ? 1.0 : 0.0
                maxIdentityErr = max(maxIdentityErr, abs(prod - target))
            }
        }
        #expect(maxIdentityErr < tolerance)
    }

    func naiveColumnByColumnLDLQ(
        x: [Double],
        u: [Double],
        levels: [Double],
        rows m: Int,
        cols k: Int
    ) -> (quantized: [Double], codes: [Int32]) {
        var work = x
        var quantized = [Double](repeating: 0.0, count: m * k)
        var codes = [Int32](repeating: 0, count: m * k)
        for j in 0 ..< k {
            let diag = u[j * k + j]
            for r in 0 ..< m {
                let val = work[r * k + j]
                var bestIdx = 0
                var bestDist = abs(val - levels[0])
                for c in 1 ..< levels.count {
                    let dist = abs(val - levels[c])
                    if dist < bestDist {
                        bestDist = dist
                        bestIdx = c
                    }
                }
                let qVal = levels[bestIdx]
                quantized[r * k + j] = qVal
                codes[r * k + j] = Int32(bestIdx)
                let err = (val - qVal) / diag
                for col in (j + 1) ..< k {
                    work[r * k + col] -= err * u[j * k + col]
                }
            }
        }
        return (quantized, codes)
    }
}

private extension Float64LazyBatchLDLQTests {
    func makeIllConditionedHadamardHessian(dim k: Int, conditionNumber: Double) -> [Double] {
        var mat = [Double](repeating: 0.0, count: k * k)
        let logCond = log10(conditionNumber)
        for i in 0 ..< k {
            mat[i * k + i] = pow(10.0, -logCond * Double(i) / Double(max(1, k - 1)))
        }
        var strideLen = 1
        while strideLen < k {
            for i in stride(from: 0, to: k, by: strideLen * 2) {
                for j in 0 ..< strideLen {
                    let r1 = (i + j) * k
                    let r2 = (i + j + strideLen) * k
                    for c in 0 ..< k {
                        let a = mat[r1 + c]
                        let b = mat[r2 + c]
                        mat[r1 + c] = a + b
                        mat[r2 + c] = a - b
                    }
                }
            }
            strideLen *= 2
        }
        strideLen = 1
        while strideLen < k {
            for r in 0 ..< k {
                let rowOff = r * k
                for i in stride(from: 0, to: k, by: strideLen * 2) {
                    for j in 0 ..< strideLen {
                        let a = mat[rowOff + i + j]
                        let b = mat[rowOff + i + j + strideLen]
                        mat[rowOff + i + j] = a + b
                        mat[rowOff + i + j + strideLen] = a - b
                    }
                }
            }
            strideLen *= 2
        }
        let invK = 1.0 / Double(k)
        for idx in 0 ..< mat.count {
            mat[idx] *= invK
        }
        return mat
    }

    func runFloat32LDLQLossBaseline(
        x: [Double],
        hessian: [Double],
        levels: [Double],
        rows m: Int,
        cols k: Int,
        damp: Double
    ) -> [Double] {
        let levelsF32 = levels.map(Float.init)
        var diagSum: Float = 0.0
        for i in 0 ..< k { diagSum += Float(hessian[i * k + i]) }
        let diagMean = diagSum / Float(k)
        var uF32 = [Float](repeating: 0.0, count: k * k)
        for mult in [Float(damp), Float(10.0 * damp), Float(100.0 * damp)] {
            var mat = hessian.map(Float.init)
            let shift = mult * diagMean
            for i in 0 ..< k { mat[i * k + i] += shift }
            if let factored = float32UpperFactorOfInverse(mat, dim: k) {
                uF32 = factored
                break
            }
        }
        var work = x.map(Float.init)
        var qOut = [Double](repeating: 0.0, count: m * k)
        for j in 0 ..< k {
            let diag = uF32[j * k + j]
            for r in 0 ..< m {
                let val = work[r * k + j]
                var bestIdx = 0
                var bestDist = abs(val - levelsF32[0])
                for c in 1 ..< levelsF32.count {
                    let dist = abs(val - levelsF32[c])
                    if dist < bestDist {
                        bestDist = dist
                        bestIdx = c
                    }
                }
                let qVal = levelsF32[bestIdx]
                qOut[r * k + j] = Double(qVal)
                let err = (val - qVal) / diag
                for col in (j + 1) ..< k {
                    work[r * k + col] -= err * uF32[j * k + col]
                }
            }
        }
        return qOut
    }
}

private extension Float64LazyBatchLDLQTests {
    func float32UpperFactorOfInverse(_ matrix: [Float], dim k: Int) -> [Float]? {
        guard let lower = float32LowerCholesky(matrix, dim: k) else { return nil }
        let hInv = float32InverseFromLower(lower, dim: k)
        return float32UpperCholesky(hInv, dim: k)
    }

    func float32LowerCholesky(_ matrix: [Float], dim k: Int) -> [Float]? {
        var lower = [Float](repeating: 0.0, count: k * k)
        for i in 0 ..< k {
            for j in 0 ... i {
                var sum = matrix[i * k + j]
                for p in 0 ..< j { sum -= lower[i * k + p] * lower[j * k + p] }
                if i == j {
                    guard sum.isFinite, sum > 0.0 else { return nil }
                    lower[i * k + j] = sqrt(sum)
                } else {
                    lower[i * k + j] = sum / lower[j * k + j]
                }
            }
        }
        return lower
    }

    func float32InverseFromLower(_ lower: [Float], dim k: Int) -> [Float] {
        var invLower = [Float](repeating: 0.0, count: k * k)
        for i in 0 ..< k {
            invLower[i * k + i] = 1.0 / lower[i * k + i]
            for j in 0 ..< i {
                var sum: Float = 0.0
                for p in j ..< i { sum -= lower[i * k + p] * invLower[p * k + j] }
                invLower[i * k + j] = sum / lower[i * k + i]
            }
        }
        var hInv = [Float](repeating: 0.0, count: k * k)
        for i in 0 ..< k {
            for j in i ..< k {
                var sum: Float = 0.0
                for p in max(i, j) ..< k { sum += invLower[p * k + i] * invLower[p * k + j] }
                hInv[i * k + j] = sum
                hInv[j * k + i] = sum
            }
        }
        return hInv
    }

    func float32UpperCholesky(_ matrix: [Float], dim k: Int) -> [Float]? {
        var upper = [Float](repeating: 0.0, count: k * k)
        for i in 0 ..< k {
            var diag = matrix[i * k + i]
            for p in 0 ..< i { diag -= upper[p * k + i] * upper[p * k + i] }
            guard diag.isFinite, diag > 0.0 else { return nil }
            let dSqrt = sqrt(diag)
            upper[i * k + i] = dSqrt
            for j in (i + 1) ..< k {
                var sum = matrix[i * k + j]
                for p in 0 ..< i { sum -= upper[p * k + i] * upper[p * k + j] }
                upper[i * k + j] = sum / dSqrt
            }
        }
        return upper
    }

    func quadraticLoss(x: [Double], q: [Double], hessian: [Double], rows m: Int, cols k: Int) -> Double {
        var total = 0.0
        for r in 0 ..< m {
            let rowOff = r * k
            for i in 0 ..< k {
                let ei = x[rowOff + i] - q[rowOff + i]
                var hDot = 0.0
                for j in 0 ..< k {
                    hDot += hessian[i * k + j] * (x[rowOff + j] - q[rowOff + j])
                }
                total += ei * hDot
            }
        }
        return total
    }
}
