import Foundation
import MLX
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("W49D4S4ReproducibilityTests", .serialized)
struct W49D4S4ReproducibilityTests {
    @Test("All eight weighted sums match a scalar oracle across a partial final block and empty codes")
    func weightedSums() {
        let count = 16_417
        let codes = (0 ..< count).map { Int32($0.isMultiple(of: 3) ? 255 : $0 % 7) }
        let values = (0 ..< count * 8).map { Float(($0 % 37) - 18) / 8 }
        var expected = [Float](repeating: 0, count: 256 * 8)
        for index in codes.indices {
            for lane in 0 ..< 8 {
                expected[Int(codes[index]) * 8 + lane] += values[index * 8 + lane]
            }
        }
        let sums = D4S4HessianEncoder.codebookSums(MLXArray(values, [count, 8]), codes: MLXArray(codes))
        #expect(sums.shape == [256, 8])
        #expect(sums.asArray(Float.self) == expected)
    }

    @Test("The 255 nonzero D4S4 entries fit identically with a fixed seed")
    func denseClustering() throws {
        let points = sampleWeights().reshaped(-1, 4)
        let config = EMeansConfig(clusters: 255, epochs: 2.5, finalizer: .lastEpochMean, seed: 31921)
        let first = try EMeans.fit(points, config: config, denseClusterLimit: 255)
        let second = try EMeans.fit(points, config: config, denseClusterLimit: 255)
        #expect(first.centroids.shape == [255, 4])
        #expect(first.counts.asArray(Float.self).reduce(0, +) == Float(points.dim(0)))
        #expect(first.centroids.asData(access: .copy).data == second.centroids.asData(access: .copy).data)
        #expect(first.counts.asData(access: .copy).data == second.counts.asData(access: .copy).data)
    }

    @Test("Repeated Hessian encoding preserves every serialized byte", arguments: [0, 1])
    func repeatedEncode(emSteps: Int) throws {
        var config = D4S4HessianConfig()
        config.emSteps = emSteps
        let w = sampleWeights()
        let h = eye(w.dim(1)).asType(.float32) + Float(0.0007)
        func encode() throws -> [String: Data] {
            let encoded = try D4S4HessianEncoder.quantizeProjection(
                weight: w, hessian: h, seedKey: "model.layers.26.self_attn.o_proj", config: config)
            #expect(encoded.table.dtype == .int8)
            #expect(encoded.table.shape == [256, 4])
            let tensors = encoded.serialized(base: "fixture")
            return tensors.mapValues { $0.asData(access: .copy).data }
        }
        let first = try encode()
        let second = try encode()
        try #require(first.count == 6)
        for name in first.keys.sorted() {
            let bytes = try #require(first[name])
            let repeated = try #require(second[name])
            #expect(!bytes.isEmpty)
            #expect(bytes == repeated, "Mismatch in \(name)")
        }
    }

    private func sampleWeights() -> MLXArray {
        let values = (0 ..< 32 * 256).map { i in
            Foundation.sin(Float(i) * Float(0.618)) + Foundation.cos(Float(i) * Float(0.0982))
        }
        return MLXArray(values, [32, 256])
    }
}
