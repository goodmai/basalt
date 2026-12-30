import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltInference

@Suite("MACaQ 256-centroid assignment (#1800, #228)", .serialized)
struct W52VQAssignmentTests {
    private func data(_ count: Int, phase: Int) -> MLXArray {
        MLXArray((0 ..< count).map { sin(Float($0 * 13 + phase) * 0.017) })
    }

    private func check(_ x: MLXArray, _ cb: MLXArray, _ bias: MLXArray) throws -> MLXArray {
        let codes = try #require(MACaQVectorAssignment.nearest(weighted: x, codebook: cb, penalty: bias))
        let scores = x.ndim == 2 ? bias - Float(2) * matmul(x, cb.T)
            : addMM(bias.expandedDimensions(axis: 0), x, cb.T, alpha: -2)
        let ref = argMin(scores, axis: -1).asType(.int32)
        #expect(codes.shape == ref.shape)
        #expect(codes.dtype == .int32)
        #expect((codes .!= ref).asType(.int32).sum().item(Int32.self) == 0)
        return codes
    }

    @Test(.enabled(if: Device.defaultDevice() == .gpu && !VectorCodebookMetal.envDisabled), arguments: [1, 3, 7, 17, 33, 65, 129])
    func stridedAndWhitened(rows: Int) throws {
        let cb = data(1024, phase: 17).reshaped(4, 256).T
        let x = data(4 * rows, phase: rows).reshaped(4, rows).T
        let sq = (cb * cb).sum(axis: -1).reshaped(1, 256)
        _ = try check(x, cb, sq)
        let v = data(12 * rows, phase: 3).reshaped(4, rows * 3).T.reshaped(rows, 3, 4)
        let h = MLXArray([Float(0.001), 0.01, 1, 10, 0, 0, 0, 0, 10, 1, 0.01, 0.001], [3, 4])
        let ids = try check(v * h, cb, matmul(h, (cb * cb).T))
        #expect(ids[0..., 1].max().item(Int32.self) == 0)
    }

    @Test(.enabled(if: Device.defaultDevice() == .gpu && !VectorCodebookMetal.envDisabled))
    func tinyWeightedAssignment() throws {
        let model = try TinyModel.make(.qwen3)
        model.train(false)
        let flat = model.parameters().flattened()
        let w = try #require(flat.first { $0.1.shape == [64, 64] }?.1)
        let x = w.asType(.float32).reshaped(64, 16, 4)
        let cb = x[0 ..< 16].reshaped(256, 4)
        let h = MLXArray((0 ..< 64).map { Float(($0 % 7) + 1) / 8 }, [16, 4])
        let ids = try check(x * h, cb, matmul(h, (cb * cb).T))
        let actual = MACaQVQHessianRefiner.assignHessianWeighted(vectors: x, codebook: cb, hVec: h)
        #expect(actual.asArray(Int32.self) == ids.asArray(Int32.self))
    }

    @Test(.enabled(if: Device.defaultDevice() == .gpu && !VectorCodebookMetal.envDisabled))
    func boundariesAndGlobalTies() throws {
        let x = MLXArray([Float(65504), -65504, -1e-7, 1e-7], [1, 4])
        let cb = MLXArray.zeros([256, 4])
        for pair in [(3, 4), (7, 8), (31, 32), (127, 128), (250, 255), (255, 255)] {
            var penalties = [Float](repeating: 1, count: 256)
            penalties[pair.0] = -1
            penalties[pair.1] = -1
            let bias = MLXArray(penalties, [1, 256])
            let ids = try check(x, cb, bias)
            #expect(ids.item(Int32.self) == Int32(pair.0))
        }
        let huge = data(1024, phase: 9).reshaped(256, 4) * Float(65504)
        _ = try check(x, huge, (huge * huge).sum(axis: -1).reshaped(1, 256))
    }

    @Test func fallback() {
        let cb = MLXArray.zeros([256, 4])
        let sq = MLXArray.zeros([1, 256])
        let x = MLXArray.ones([19, 4])
        #expect(MACaQVectorAssignment.nearest(weighted: x, codebook: cb[0 ..< 255], penalty: sq) == nil)
        #expect(MACaQVectorAssignment.nearest(weighted: x, codebook: cb, penalty: sq.T) == nil)
        #expect(MACaQVectorAssignment.nearest(weighted: x.asType(.float16), codebook: cb, penalty: sq) == nil)
        #expect(MACaQVectorAssignment.nearest(weighted: x[0 ..< 0], codebook: cb, penalty: sq) == nil)
        Device.withDefaultDevice(.cpu) {
            #expect(MACaQVectorAssignment.nearest(weighted: x, codebook: cb, penalty: sq) == nil)
            let ids = MACaQVQHessianRefiner.assignHessianWeighted(
                vectors: MLXArray.zeros([3, 1, 4]),
                codebook: MLXArray.zeros([256, 4]), hVec: MLXArray.ones([1, 4]))
            #expect(ids.asArray(Int32.self) == [0, 0, 0])
        }
    }
}
