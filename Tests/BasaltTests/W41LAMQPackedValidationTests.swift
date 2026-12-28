import Foundation
import MLX
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("LAMQ packed manifest and payload consistency")
struct W41LAMQPackedValidationTests {
    private func fixture() -> LAMQPackedManifest {
        let layer = LAMQLayerEntry(
            shape: [2, 64], method: "rtr", bits: 4, groupSize: 64, rhtBlock: 64,
            seed: 7, hasBias: false, tier: "cold", importanceScore: 1)
        let bucket = LAMQEmbeddingBucketEntry(
            shape: [24, 64], bucketBoundaries: [0, 3, 9, 24], bucketBits: [8, 4, 2], groupSize: 64)
        return LAMQPackedManifest(
            format: LAMQUniversalConverter.formatIdentifier, target: "lamq:rtr4", method: "rtr",
            bits: 4, quantPlan: "uniform", embedBuckets: true, flashSplitHotFraction: nil,
            groupSize: 64, layers: ["linear": layer], embeddingBuckets: ["embed": bucket], splitFile: nil)
    }

    private func decode(_ source: LAMQPackedManifest) throws -> LAMQPackedManifest {
        try LAMQUniversalConverter.packedManifest(JSONEncoder().encode(source), path: "lamq.json")
    }

    @Test
    func rejectsOverflowBeforeBPWAndReshape() throws {
        var source = fixture()
        #expect(try decode(source) == source)
        for shape in [[], [64], [0, 64], [1, -64], [1, 24], [1, 1, 1, 64],
                      [Int.max, 64], [Int(Int32.max), Int(Int32.max), 64], [1, 1, Int.min]] {
            source.layers["linear"]?.shape = shape
            #expect(throws: BasaltError.self) { try decode(source) }
        }
        source.layers["linear"]?.shape = [2, 2, 64]
        #expect(try decode(source) == source)
        source.layers["linear"]?.rhtBlock = 3
        #expect(throws: BasaltError.self) { try decode(source) }
        source = fixture()
        source.layers["linear"]?.bits = 8
        #expect(throws: BasaltError.self) { try decode(source) }
        source = fixture()
        source.target = "lamq:lm4"
        #expect(throws: BasaltError.self) { try decode(source) }
    }

    @Test
    func rejectsInvalidBucketsBeforeSubtraction() throws {
        var source = fixture()
        for boundaries in [[0, Int.min, Int.max, 24], [0, 9, 3, 24], [0, 3, 3, 24], [1, 3, 9, 24], [0, 3, 9, 23]] {
            source.embeddingBuckets?["embed"]?.bucketBoundaries = boundaries
            #expect(throws: BasaltError.self) { try decode(source) }
        }
        source = fixture()
        source.embeddingBuckets?["embed"]?.bucketBits = [8, 4, Int.min]
        #expect(throws: BasaltError.self) { try decode(source) }
        source = fixture()
        source.embeddingBuckets?["linear"] = try #require(fixture().embeddingBuckets?["embed"])
        #expect(throws: BasaltError.self) { try decode(source) }
    }

    @Test
    func exactLinearLayouts() throws {
        var layer = try #require(fixture().layers["linear"])
        let codes = MLXArray.zeros([2, 8, 4], dtype: .uint8)
        let scales = MLXArray.ones([2, 1], dtype: .float16)
        #expect(layer.matches(codes: codes, scales: scales))
        #expect(!layer.matches(codes: codes.reshaped([2, 4, 8]), scales: scales))
        #expect(!layer.matches(codes: codes, scales: scales.asType(.float32)))
        #expect(!layer.matches(codes: codes.asType(.int8), scales: scales))
        layer.method = "nested4"
        #expect(layer.matches(codes: codes.reshaped([2, 4, 8]), scales: scales.reshaped([2])))
        #expect(!layer.matches(codes: codes, scales: scales))
        layer.method = "rtr0p5"
        layer.bits = 0
        let halfBit = MLXArray.zeros([2, 1], dtype: .uint32)
        #expect(layer.matches(codes: halfBit, scales: scales.reshaped([2])))
        #expect(!layer.matches(codes: halfBit, scales: scales))
    }

    @Test
    func requiresAllComponentsExactlyOnceAcrossShards() throws {
        var inventory = LAMQPackedInventory(fixture())
        try inventory.accept(["linear.lamq_scales", "linear.bias", "embed.lamq_bucket_0_codes"], path: "s1")
        #expect(throws: BasaltError.self) { try inventory.finish(path: "lamq.json") }
        for key in ["linear.lamq_scales", "embed.lamq_bucket_0_codes", "linear.weight",
                    "embed.weight", "embed.lamq_bucket_9_codes", "orphan.lamq_scales"] {
            #expect(throws: BasaltError.self) { try inventory.accept([key], path: "s2") }
        }
        try inventory.accept(["linear.lamq_codes", "embed.lamq_bucket_0_scales"], path: "s2")
        for idx in 1 ... 2 {
            try inventory.accept(["embed.lamq_bucket_\(idx)_codes", "embed.lamq_bucket_\(idx)_scales"], path: "s3")
        }
        try inventory.finish(path: "lamq.json")
    }

    @Test
    func canonicalDecodeRejectsTransposedCodesAndKeepsSplitCompanions() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appending(component: UUID().uuidString)
        let input = root.appending(component: "input")
        try fm.createDirectory(at: input, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: root) }
        var source = fixture()
        source.embeddingBuckets = nil
        source.embedBuckets = false
        source.method = "lm"
        source.target = "lamq:lm4"
        source.layers["linear"]?.method = "lm"
        try JSONEncoder().encode(source).write(to: input.appending(component: "lamq.json"))
        try Data("{}".utf8).write(to: input.appending(component: "config.json"))
        let data = input.appending(component: "model-00001-of-00002.safetensors")
        let metadata = input.appending(component: "model-00002-of-00002.safetensors")
        let codes = MLXArray.zeros([2, 8, 4], dtype: .uint8)
        let scales = MLXArray.ones([2, 1], dtype: .float16)
        try MLX.save(arrays: ["linear.lamq_scales": scales], url: metadata)
        try MLX.save(arrays: ["linear.lamq_codes": codes.reshaped([2, 4, 8])], url: data)
        do {
            _ = try LAMQUniversalConverter.exportCanonicalDense(
                from: input, to: root.appending(component: "rejected"), dtype: .float16, onStep: nil)
            Issue.record("Accepted transposed packed codes")
        } catch BasaltError.weightsCorrupted(_, let reason) {
            #expect(reason.contains("linear"))
        }
        try fm.removeItem(at: data)
        try MLX.save(arrays: ["linear.lamq_codes": codes], url: data)
        let summary = try LAMQUniversalConverter.exportCanonicalDense(
            from: input, to: root.appending(component: "accepted"), dtype: .float16, onStep: nil)
        #expect(summary.outputTensors == 1)
        #expect(summary.tensors == 2)
        #expect(summary.bytesAfter == 2 * 64 * 2)
    }
}
