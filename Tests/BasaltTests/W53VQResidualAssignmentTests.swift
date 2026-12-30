import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltInference

@Suite("MACaQ residual LDLQ assignment (#1800, #228)", .serialized)
struct W53VQResidualAssignmentTests {
    private func vectors(rows: Int, phase: Int) -> MLXArray {
        MLXArray((0 ..< rows * 4).map { sin(Float($0 * 13 + phase) * 0.017) }).reshaped(4, rows).T
    }

    private func check(_ x: MLXArray, _ a: MLXArray, _ b: MLXArray) throws -> (MLXArray, MLXArray) {
        let pa = (a * a).sum(axis: -1).reshaped(1, 256)
        let pb = (b * b).sum(axis: -1).reshaped(1, 256)
        let ids = try #require(MACaQVectorAssignment.nearestResidual(
            weighted: x, primary: a, primaryPenalty: pa, secondary: b, secondaryPenalty: pb))
        func nearest(_ z: MLXArray, _ table: MLXArray, _ penalty: MLXArray) -> MLXArray {
            argMin(penalty - Float(2) * matmul(z, table.T), axis: -1).asType(.int32)
        }
        let first = nearest(x, a, pa)
        let second = nearest(x - a.take(first, axis: 0), b, pb)
        let primary = nearest(x - b.take(second, axis: 0), a, pa)
        let secondary = nearest(x - a.take(primary, axis: 0), b, pb)
        for (got, ref) in [(ids.primary, primary), (ids.secondary, secondary)] {
            #expect(got.dtype == .int32)
            #expect(got.shape == [x.dim(0), 1])
            #expect(got.asArray(Int32.self) == ref.asArray(Int32.self))
        }
        return (ids.primary, ids.secondary)
    }

    @Test(.enabled(if: Device.defaultDevice() == .gpu && !VectorCodebookMetal.envDisabled), arguments: [1, 3, 7, 8, 17, 33, 65, 129])
    func stridedAndTailRows(rows: Int) throws {
        let a = vectors(rows: 256, phase: 3)
        let b = vectors(rows: 256, phase: 13) * Float(0.125)
        _ = try check(vectors(rows: rows, phase: rows + 89), a, b)
    }

    @Test(.enabled(if: Device.defaultDevice() == .gpu && !VectorCodebookMetal.envDisabled))
    func tinyWhitened() throws {
        let model = try TinyModel.make(.qwen3)
        model.train(false)
        let w = try #require(model.parameters().flattened().first { $0.1.shape == [64, 64] }?.1)
        let v = w.asType(.float32).reshaped(1024, 4)
        let factor = MLXArray([Float(1), 0.25, 0, 0, 0, 0.5, 0, 0, 0, 0, 0.75, -0.5, 0, 0, 0, 2], [4, 4])
        let a = matmul(v[0 ..< 256], factor)
        let b = matmul(v[256 ..< 512] * Float(0.25), factor)
        _ = try check(matmul(v[512...], factor), a, b)
    }

    @Test(.enabled(if: Device.defaultDevice() == .gpu && !VectorCodebookMetal.envDisabled))
    func bothRefinementsAndLowestIndex() throws {
        let x = MLXArray([Float](repeating: 4, count: 4), [1, 4])
        var a = [Float](repeating: 0, count: 256)
        var b = [Float](repeating: -4, count: 256)
        for k in [127, 128] { a[k] = 10 }
        for k in [7, 8, 255] { b[k] = -6 }
        let ones = MLXArray.ones([1, 4])
        let (p, s) = try check(x, MLXArray(a, [256, 1]) * ones, MLXArray(b, [256, 1]) * ones)
        #expect(p.item(Int32.self) == 127)
        #expect(s.item(Int32.self) == 7)
        let zero = MLXArray.zeros([256, 4])
        let extreme = MLXArray([Float(65504), -65504, -1e-7, 1e-7], [1, 4])
        let (p0, s0) = try check(extreme, zero, zero)
        #expect(p0.item(Int32.self) == 0)
        #expect(s0.item(Int32.self) == 0)
    }

    @Test func fallback() {
        let x = MLXArray.ones([19, 4])
        let cb = MLXArray.zeros([256, 4])
        let sq = MLXArray.zeros([1, 256])
        func declined(_ v: MLXArray, _ a: MLXArray, _ pa: MLXArray, _ b: MLXArray, _ pb: MLXArray) -> Bool {
            MACaQVectorAssignment.nearestResidual(
                weighted: v, primary: a, primaryPenalty: pa, secondary: b, secondaryPenalty: pb) == nil
        }
        #expect(declined(x[0 ..< 0], cb, sq, cb, sq))
        #expect(declined(x.expandedDimensions(axis: 1), cb, sq, cb, sq))
        #expect(declined(x.asType(.float16), cb, sq, cb, sq))
        #expect(declined(x, cb[0 ..< 255], sq, cb, sq))
        #expect(declined(x, cb, sq.T, cb, sq))
        #expect(declined(x, cb, sq, cb.T, sq))
        #expect(declined(x, cb, sq, cb, sq.asType(.float16)))
        Device.withDefaultDevice(.cpu) {
            #expect(declined(x, cb, sq, cb, sq))
        }
    }
}
