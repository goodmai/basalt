import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltInference

@Suite("MACaQ signed LDLQ assignment (#1799, #228)", .serialized)
struct W53VQSignAssignmentTests {
    private func check(_ x: MLXArray, _ cb: MLXArray, _ d: MLXArray) throws -> [UInt32] {
        let result = try #require(MACaQVectorAssignment.signed4(normalized: x, codebook: cb, diagonal: d))
        let penalty = matmul(d.reshaped(1, 4), (cb * cb).T)
        let idx = argMin(penalty - Float(2) * matmul(abs(x) * d, cb.T), axis: -1).asType(.int32)
        let unit = cb.take(idx, axis: 0) * which(x .< Float(0), Float(-1), Float(1))
        let scalars = x.asArray(Float.self)
        var codes = idx.asArray(UInt32.self)
        for i in scalars.indices where scalars[i] < 0 {
            codes[i / 4] |= UInt32(1) << (8 + i % 4)
        }
        try #require(result.codes.dtype == .uint32 && result.unit.dtype == .float32)
        try #require(result.codes.shape == [x.dim(0), 1] && result.unit.shape == x.shape)
        let actual = result.codes.asArray(UInt32.self)
        #expect(actual == codes)
        let bits = result.unit.asArray(Float.self).map(\.bitPattern)
        #expect(bits == unit.asArray(Float.self).map(\.bitPattern))
        return actual
    }

    @Test(.enabled(if: Device.defaultDevice() == .gpu && !VectorCodebookMetal.envDisabled))
    func allSignsAndTies() throws {
        var elements: [Float] = []
        for mask in 0 ..< 16 {
            for lane in 0 ..< 4 {
                elements.append(mask & (1 << lane) == 0 ? 1 : -1)
            }
        }
        elements.append(contentsOf: [-Float(0), 0, -1, 1])
        let d = MLXArray.ones([4])
        let codes = try check(MLXArray(elements, [17, 4]), MLXArray.ones([256, 4]), d)
        let masks = (0 ..< 16).map { UInt32($0) << 8 }
        #expect(codes == masks + [UInt32(4) << 8])
    }

    @Test(.enabled(if: Device.defaultDevice() == .gpu && !VectorCodebookMetal.envDisabled))
    func tinyWeightedSigns() throws {
        let model = try TinyModel.make(.qwen3)
        model.train(false)
        let w = try #require(model.parameters().flattened().first { $0.1.shape == [64, 64] }?.1)
        let x = w.asType(.float32).reshaped(4, 1024).T
        let d = MLXArray([Float(0.25), 2, 0.75, 4])
        for rows in [1, 7, 8, 33, 513] {
            _ = try check(x[256 ..< 256 + rows], abs(x[0 ..< 256]), d)
        }
    }

    @Test func fallback() {
        let x = MLXArray.ones([19, 4])
        let cb = MLXArray.ones([256, 4])
        let d = MLXArray.ones([4])
        func declined(_ v: MLXArray, _ c: MLXArray, _ h: MLXArray) -> Bool {
            MACaQVectorAssignment.signed4(normalized: v, codebook: c, diagonal: h) == nil
        }
        #expect(declined(x[0 ..< 0], cb, d))
        #expect(declined(x.expandedDimensions(axis: 1), cb, d))
        #expect(declined(x.asType(.float16), cb, d))
        #expect(declined(x, cb.T, d))
        #expect(declined(x, cb.asType(.bfloat16), d))
        #expect(declined(x, cb, d.reshaped(1, 4)))
        #expect(declined(x, cb, d.asType(.float16)))
        Device.withDefaultDevice(.cpu) {
            #expect(declined(x, cb, d))
        }
    }
}
