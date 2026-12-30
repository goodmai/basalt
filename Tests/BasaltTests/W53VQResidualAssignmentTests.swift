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

    private func check(_ x: MLXArray, _ a: MLXArray, _ b: MLXArray, original: MLXArray? = nil) throws -> MLXArray {
        let pa = (a * a).sum(axis: -1).reshaped(1, 256)
        let pb = (b * b).sum(axis: -1).reshaped(1, 256)
        let codebook = original ?? stacked([a, b], axis: 0)
        let result = try #require(MACaQVectorAssignment.residual(
            weighted: x, primary: a, primaryPenalty: pa, secondary: b, secondaryPenalty: pb, codebook: codebook))
        func nearest(_ z: MLXArray, _ table: MLXArray, _ penalty: MLXArray) -> MLXArray {
            argMin(penalty - Float(2) * matmul(z, table.T), axis: -1).asType(.int32)
        }
        let first = nearest(x, a, pa)
        let second = nearest(x - a.take(first, axis: 0), b, pb)
        let primary = nearest(x - b.take(second, axis: 0), a, pa)
        let secondary = nearest(x - a.take(primary, axis: 0), b, pb)
        let codes = primary.asType(.uint32) | (secondary.asType(.uint32) << UInt32(8))
        let unit = codebook[0].take(primary, axis: 0) + codebook[1].take(secondary, axis: 0)
        #expect(result.codes.dtype == .uint32)
        #expect(result.codes.shape == [x.dim(0), 1])
        #expect(result.codes.asArray(UInt32.self) == codes.asArray(UInt32.self))
        #expect(result.unit.dtype == .float32)
        #expect(result.unit.shape == [x.dim(0), 4])
        #expect(result.unit.asArray(Float.self).map(\.bitPattern) == unit.asArray(Float.self).map(\.bitPattern))
        return result.codes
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
        let original = stacked([v[0 ..< 256], v[256 ..< 512] * Float(0.25)], axis: 0)
        _ = try check(matmul(v[512...], factor), a, b, original: original)
    }

    @Test(.enabled(if: Device.defaultDevice() == .gpu && !VectorCodebookMetal.envDisabled))
    func bothRefinementsAndLowestIndex() throws {
        let x = MLXArray([Float](repeating: 4, count: 4), [1, 4])
        var a = [Float](repeating: 0, count: 256)
        var b = [Float](repeating: -4, count: 256)
        for k in [127, 128] { a[k] = 10 }
        for k in [7, 8, 255] { b[k] = -6 }
        let ones = MLXArray.ones([1, 4])
        let packed = try check(x, MLXArray(a, [256, 1]) * ones, MLXArray(b, [256, 1]) * ones)
        #expect(packed.item(UInt32.self) == 0x077F)
        let zero = MLXArray.zeros([256, 4])
        let extreme = MLXArray([Float(65504), -65504, -1e-7, 1e-7], [1, 4])
        let zeros = try check(extreme, zero, zero)
        #expect(zeros.item(UInt32.self) == 0)
    }

    @Test func fallback() {
        let x = MLXArray.ones([19, 4])
        let cb = MLXArray.zeros([256, 4])
        let sq = MLXArray.zeros([1, 256])
        let tables = stacked([cb, cb], axis: 0)
        func declined(
            _ v: MLXArray, _ a: MLXArray, _ pa: MLXArray, _ b: MLXArray, _ pb: MLXArray, _ raw: MLXArray? = nil
        ) -> Bool {
            MACaQVectorAssignment.residual(
                weighted: v, primary: a, primaryPenalty: pa, secondary: b, secondaryPenalty: pb, codebook: raw ?? tables) == nil
        }
        #expect(declined(x[0 ..< 0], cb, sq, cb, sq))
        #expect(declined(x.expandedDimensions(axis: 1), cb, sq, cb, sq))
        #expect(declined(x.asType(.float16), cb, sq, cb, sq))
        #expect(declined(x, cb[0 ..< 255], sq, cb, sq))
        #expect(declined(x, cb, sq.T, cb, sq))
        #expect(declined(x, cb, sq, cb.T, sq))
        #expect(declined(x, cb, sq, cb, sq.asType(.float16)))
        #expect(declined(x, cb, sq, cb, sq, cb))
        #expect(declined(x, cb, sq, cb, sq, tables.asType(.float16)))
        #expect(declined(x, cb, sq, cb, sq, tables.reshaped(2, 4, 256)))
        Device.withDefaultDevice(.cpu) {
            #expect(declined(x, cb, sq, cb, sq))
        }
    }
}
