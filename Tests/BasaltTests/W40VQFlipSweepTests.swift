import BasaltCore
import MLX
import Testing
@testable import BasaltInference

@Suite("Residual VQ coordinate descent across block boundaries (#1800)", .serialized)
struct W40VQFlipSweepTests {
    private static let columns = 96

    private static func fixture() -> VectorCodebookV2Weights {
        var table = [Float](repeating: 0, count: 2 * 256 * 4)
        for i in 1 ..< 256 {
            table[4 * i] = i == 1 ? 1 : Float(i + 8)
            table[4 * (256 + i)] = i == 1 ? 0.5 : Float(i + 8)
        }
        return VectorCodebookV2Weights(
            codes: MLXArray.zeros([3, 12], dtype: .uint32),
            scales: MLXArray.ones([3, 3], dtype: .float32),
            codebook: MLXArray(table, [2, 256, 4]),
            groupSize: 32, columns: columns, layout: .residual2x8)
    }

    private static func targets() -> MLXArray {
        var values = [Float](repeating: 0, count: 3 * columns)
        values[60] = 1.5
        values[64] = 0.125
        values[92] = 1.5
        values[columns + 60] = 1
        values[2 * columns + 60] = 0.125
        values[2 * columns + 64] = 1.5
        return MLXArray(values, [3, columns])
    }

    private static func hessian() -> MLXArray {
        var values = [Float](repeating: 0, count: columns * columns)
        for i in 0 ..< columns { values[i * columns + i] = 1 }
        values[60 * columns + 64] = 0.5
        values[64 * columns + 60] = 0.5
        return MLXArray(values, [columns, columns])
    }

    @Test("The first 16 vectors feed the last 8 and the next sweep", arguments: [1, 2, 3, 4])
    func residualCarriesAcrossBlocks(sweeps: Int) throws {
        let (weights, result) = try MACaQVQHessianRefiner.flipRefine(
            weight: Self.targets(), hessian: Self.hessian(), initial: Self.fixture(), topK: 256, maxSweeps: sweeps)
        var expected = [UInt32](repeating: 0, count: 36)
        expected[7] = 0x0101_0000
        expected[11] = 0x0101_0000
        expected[12 + 7] = 0x0001_0000
        expected[24 + 7] = [0x0001_0000, 0x0100_0000, 0, 0][sweeps - 1]
        expected[24 + 8] = sweeps == 1 ? 1 : 0x0101
        #expect(weights.codes.asArray(UInt32.self) == expected)
        #expect(result.sweeps == sweeps)
        #expect(result.flips == [7, 10, 11, 11][sweeps - 1])
        #expect(result.lossBefore == 8.15625)
        #expect(result.lossAfter == [0.59375, 0.15625, 0.03125, 0.03125][sweeps - 1])
    }
}
