import Foundation
import MLX
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Feature-map linear attention and FAVOR+ parallel-vs-recurrent state parity (#816)", .serialized)
struct FeatureMapLinearAttentionTests {
    @Test(
        "ELU plus one and FAVOR+ feature maps stay strictly positive across extreme negative, zero, and positive inputs",
        arguments: LinearAttentionFeatureMap.allCases
    )
    func featureMapsAreStrictlyPositive(featureMap: LinearAttentionFeatureMap) throws {
        let config = LinearAttentionConfiguration(
            hiddenSize: 16,
            numHeads: 2,
            featureMap: featureMap,
            randomFeatures: 32,
            eps: 1e-6,
            seed: 42
        )
        let attn = try FeatureMapLinearAttention(config: config)
        let probes: [Float] = [-50.0, -10.0, -2.0, -1.0, 0.0, 0.5, 2.0, 4.0]
        var values: [Float] = []
        values.reserveCapacity(2 * 2 * 4 * 8)
        for idx in 0 ..< (2 * 2 * 4 * 8) {
            values.append(probes[idx % probes.count] + Float((idx / 8) % 3) * 0.25)
        }
        let input = MLXArray(values, [2, 2, 4, 8])
        let mapped = attn.applyFeatureMap(input)
        eval(mapped)

        #expect(mapped.shape == [2, 2, 4, config.featureDim])
        let flat = mapped.asArray(Float.self)
        let flatFinite = flat.allSatisfy { $0.isFinite }
        #expect(flatFinite)
        let minValue = mapped.min().item(Float.self)
        #expect(minValue > 0)
        #expect(minValue >= config.eps)

        if featureMap == .eluPlusOne {
            let canonical = MLXArray([-1.0, 0.0, 2.0] as [Float], [3])
            let canonicalOut = attn.applyFeatureMap(canonical)
            eval(canonicalOut)
            let got = canonicalOut.asArray(Float.self)
            #expect(abs(got[0] - Float(Foundation.exp(-1.0))) < 1e-5)
            #expect(abs(got[1] - 1.0) < 1e-5)
            #expect(abs(got[2] - 3.0) < 1e-5)
        }
    }

    @Test(
        "Parallel causal cumsum matches token-by-token O(1) recurrent step within 1e-4 for both feature maps",
        arguments: LinearAttentionFeatureMap.allCases
    )
    func parallelCausalCumSumMatchesRecurrentStep(featureMap: LinearAttentionFeatureMap) throws {
        let batch = 2
        let seqLen = 10
        let hiddenSize = 24
        let numHeads = 3
        let config = LinearAttentionConfiguration(
            hiddenSize: hiddenSize,
            numHeads: numHeads,
            featureMap: featureMap,
            randomFeatures: 32,
            eps: 1e-6,
            seed: 42
        )
        let attn = try FeatureMapLinearAttention(config: config, bias: true)
        let x = deterministicTensor(shape: [batch, seqLen, hiddenSize], scale: 0.35, phase: 0.71)

        let parallel = attn(x)
        var state: LinearAttentionState?
        var stepOutputs: [MLXArray] = []
        stepOutputs.reserveCapacity(seqLen)
        for t in 0 ..< seqLen {
            let token = x[0..., t ..< (t + 1), 0...]
            let (out, nextState) = attn.step(token, state: state)
            stepOutputs.append(out)
            state = nextState
        }
        let recurrent = concatenated(stepOutputs, axis: 1)
        eval(parallel, recurrent)

        #expect(parallel.shape == [batch, seqLen, hiddenSize])
        #expect(recurrent.shape == [batch, seqLen, hiddenSize])
        let parallelFinite = parallel.asArray(Float.self).allSatisfy { $0.isFinite }
        #expect(parallelFinite)
        let maxAbs = abs(parallel - recurrent).max().item(Float.self)
        #expect(maxAbs < 1e-4)

        let finalState = try #require(state)
        eval(finalState.kvSum, finalState.kSum)
        #expect(finalState.kvSum.shape == [batch, numHeads, config.featureDim, config.headDim])
        #expect(finalState.kSum.shape == [batch, numHeads, config.featureDim])
    }

    @Test("Chunked prefill step followed by single-token and 2D decode matches parallel causal forward")
    func chunkedPrefillAndTwoDimensionalStepMatchParallelForward() throws {
        let config = LinearAttentionConfiguration(
            hiddenSize: 16,
            numHeads: 2,
            featureMap: .favorPlus,
            randomFeatures: 24,
            eps: 1e-6,
            seed: 99
        )
        let attn = try FeatureMapLinearAttention(config: config)
        let x = deterministicTensor(shape: [2, 8, 16], scale: 0.3, phase: 0.43)
        let parallel = attn(x)

        let prefix = x[0..., 0 ..< 4, 0...]
        let (prefixOut, prefixState) = attn.step(prefix, state: nil)
        var state = prefixState
        var pieces = [prefixOut]
        for t in 4 ..< 8 {
            let token2D = x[0..., t, 0...]
            let (out2D, nextState) = attn.step(token2D, state: state)
            #expect(out2D.shape == [2, 16])
            pieces.append(out2D.expandedDimensions(axis: 1))
            state = nextState
        }
        let combined = concatenated(pieces, axis: 1)
        eval(parallel, combined)

        let maxAbs = abs(parallel - combined).max().item(Float.self)
        #expect(maxAbs < 1e-4)
    }
}

extension FeatureMapLinearAttentionTests {
    @Test("Gram-Schmidt orthogonal random features are deterministic and mutually orthogonal within each block")
    func orthogonalRandomFeaturesAreDeterministicAndBlockOrthogonal() throws {
        let headDim = 8
        let numFeatures = 20
        let first = try LinearAttentionCore.orthogonalRandomFeatures(
            numFeatures: numFeatures,
            headDim: headDim,
            seed: 77
        )
        let second = try LinearAttentionCore.orthogonalRandomFeatures(
            numFeatures: numFeatures,
            headDim: headDim,
            seed: 77
        )
        let different = try LinearAttentionCore.orthogonalRandomFeatures(
            numFeatures: numFeatures,
            headDim: headDim,
            seed: 78
        )

        #expect(first.count == numFeatures * headDim)
        #expect(first == second)
        #expect(first != different)
        let firstFinite = first.allSatisfy { $0.isFinite }
        #expect(firstFinite)

        let maxOffDiagonalCosine = maxBlockOffDiagonalCosine(
            matrix: first,
            numFeatures: numFeatures,
            headDim: headDim
        )
        #expect(maxOffDiagonalCosine < 1e-5)
    }

    @Test("FAVOR+ positive kernel approximates exact exp(q dot k / sqrt(d)) with error shrinking as randomFeatures grows")
    func favorPlusKernelApproximationErrorShrinksAndIsUnbiased() throws {
        let headDim = 8
        let count = 8
        let q = deterministicSinCosTensor(rows: count, cols: headDim, useSin: true, freq: 0.73, scale: 0.35)
        let k = deterministicSinCosTensor(rows: count, cols: headDim, useSin: false, freq: 0.59, scale: 0.35)
        let exact = exp(matmul(q, k.transposed()) / Float(headDim).squareRoot())
        eval(exact)

        let err16 = try favorKernelMeanAbsError(q: q, k: k, exact: exact, randomFeatures: 16, seed: 42)
        let err64 = try favorKernelMeanAbsError(q: q, k: k, exact: exact, randomFeatures: 64, seed: 42)
        let err1024 = try favorKernelMeanAbsError(q: q, k: k, exact: exact, randomFeatures: 1024, seed: 42)

        #expect(err64 < err16)
        #expect(err1024 < err64)
        #expect(err1024 < 0.05)

        var seedAverage = MLXArray.zeros([count, count], dtype: .float32)
        let numSeeds = 16
        for offset in 0 ..< numSeeds {
            let config = LinearAttentionConfiguration(
                hiddenSize: headDim,
                numHeads: 1,
                featureMap: .favorPlus,
                randomFeatures: 64,
                eps: 1e-6,
                seed: UInt64(100 + offset)
            )
            let attn = try FeatureMapLinearAttention(config: config)
            let approx = matmul(attn.applyFeatureMap(q), attn.applyFeatureMap(k).transposed())
            seedAverage = seedAverage + approx
        }
        seedAverage = seedAverage / Float(numSeeds)
        let unbiasedError = abs(seedAverage - exact).mean().item(Float.self)
        #expect(unbiasedError < 0.03)
    }

    @Test("Invalid linear attention configurations are refused and valid configs round-trip through Codable")
    func invalidConfigurationsRefusedAndValidConfigsCodable() throws {
        let invalidConfigs: [LinearAttentionConfiguration] = [
            LinearAttentionConfiguration(hiddenSize: 0, numHeads: 2),
            LinearAttentionConfiguration(hiddenSize: -8, numHeads: 2),
            LinearAttentionConfiguration(hiddenSize: 16, numHeads: 0),
            LinearAttentionConfiguration(hiddenSize: 15, numHeads: 4),
            LinearAttentionConfiguration(hiddenSize: 16, numHeads: 2, featureMap: .favorPlus, randomFeatures: 0),
            LinearAttentionConfiguration(hiddenSize: 16, numHeads: 2, featureMap: .eluPlusOne, randomFeatures: -1),
            LinearAttentionConfiguration(hiddenSize: 16, numHeads: 2, eps: 0),
            LinearAttentionConfiguration(hiddenSize: 16, numHeads: 2, eps: -1e-6),
            LinearAttentionConfiguration(hiddenSize: 16, numHeads: 2, eps: .nan),
            LinearAttentionConfiguration(hiddenSize: 16, numHeads: 2, eps: .infinity),
        ]
        for config in invalidConfigs {
            #expect(throws: BasaltError.self) {
                try config.validated()
            }
            #expect(throws: BasaltError.self) {
                _ = try FeatureMapLinearAttention(config: config)
            }
        }
        #expect(throws: BasaltError.self) {
            _ = try LinearAttentionCore.orthogonalRandomFeatures(numFeatures: 0, headDim: 8, seed: 42)
        }
        #expect(throws: BasaltError.self) {
            _ = try LinearAttentionCore.orthogonalRandomFeatures(numFeatures: 8, headDim: 0, seed: 42)
        }

        let valid = LinearAttentionConfiguration(
            hiddenSize: 32,
            numHeads: 4,
            featureMap: .favorPlus,
            randomFeatures: 64,
            eps: 1e-5,
            seed: 123
        )
        let encoded = try JSONEncoder().encode(valid)
        let decoded = try JSONDecoder().decode(LinearAttentionConfiguration.self, from: encoded)
        #expect(decoded == valid)
        #expect(try decoded.validated() == valid)
    }
}

extension FeatureMapLinearAttentionTests {
    private func deterministicTensor(shape: [Int], scale: Float, phase: Double) -> MLXArray {
        let total = shape.reduce(1, *)
        var values: [Float] = []
        values.reserveCapacity(total)
        for i in 0 ..< total {
            let v = Foundation.sin(Double(i + 1) * phase) * Double(scale)
            values.append(Float(v))
        }
        return MLXArray(values, shape)
    }

    private func deterministicSinCosTensor(
        rows: Int,
        cols: Int,
        useSin: Bool,
        freq: Double,
        scale: Double
    ) -> MLXArray {
        var values: [Float] = []
        values.reserveCapacity(rows * cols)
        for r in 0 ..< rows {
            for c in 0 ..< cols {
                let angle = Double(r * cols + c + 1) * freq
                let raw = useSin ? Foundation.sin(angle) : Foundation.cos(angle)
                values.append(Float(raw * scale))
            }
        }
        return MLXArray(values, [rows, cols])
    }

    private func favorKernelMeanAbsError(
        q: MLXArray,
        k: MLXArray,
        exact: MLXArray,
        randomFeatures: Int,
        seed: UInt64
    ) throws -> Float {
        let config = LinearAttentionConfiguration(
            hiddenSize: q.dim(1),
            numHeads: 1,
            featureMap: .favorPlus,
            randomFeatures: randomFeatures,
            eps: 1e-6,
            seed: seed
        )
        let attn = try FeatureMapLinearAttention(config: config)
        let phiQ = attn.applyFeatureMap(q)
        let phiK = attn.applyFeatureMap(k)
        let approx = matmul(phiQ, phiK.transposed())
        let error = abs(approx - exact).mean()
        eval(error)
        return error.item(Float.self)
    }

    private func maxBlockOffDiagonalCosine(
        matrix: [Float],
        numFeatures: Int,
        headDim: Int
    ) -> Double {
        var maxCos = 0.0
        var blockStart = 0
        while blockStart < numFeatures {
            let blockEnd = min(blockStart + headDim, numFeatures)
            for i in blockStart ..< blockEnd {
                let normI = rowNorm(matrix: matrix, row: i, cols: headDim)
                for j in (i + 1) ..< blockEnd {
                    let normJ = rowNorm(matrix: matrix, row: j, cols: headDim)
                    let dot = rowDot(matrix: matrix, rowA: i, rowB: j, cols: headDim)
                    let cos = abs(dot / (normI * normJ))
                    if cos > maxCos { maxCos = cos }
                }
            }
            blockStart += headDim
        }
        return maxCos
    }

    private func rowNorm(matrix: [Float], row: Int, cols: Int) -> Double {
        var sumSq = 0.0
        let base = row * cols
        for c in 0 ..< cols {
            let v = Double(matrix[base + c])
            sumSq += v * v
        }
        return Foundation.sqrt(sumSq)
    }

    private func rowDot(matrix: [Float], rowA: Int, rowB: Int, cols: Int) -> Double {
        var sum = 0.0
        let baseA = rowA * cols
        let baseB = rowB * cols
        for c in 0 ..< cols {
            sum += Double(matrix[baseA + c]) * Double(matrix[baseB + c])
        }
        return sum
    }
}
