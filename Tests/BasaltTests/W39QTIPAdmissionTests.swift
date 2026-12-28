import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltInference

@Suite("QTIP native projection admission (#1779)")
struct W39QTIPAdmissionTests {
    private typealias QTIP = QTIPNativeLoader

    private static let first = "model.layers.0.self_attn.q_proj"
    private static let second = "model.layers.1.self_attn.q_proj"

    private static var projection: QTIP.LayerEntry {
        QTIP.LayerEntry(outFeatures: 64, inFeatures: 64, hasBias: false, bpw: 3)
    }

    private static var affine: QTIP.AffineLayerEntry {
        QTIP.AffineLayerEntry(
            outFeatures: 64, inFeatures: 64, groupSize: 32, bits: 4, hasBias: false, dtype: "\(DType.bfloat16)"
        )
    }

    private static var mixed: QTIP.Manifest {
        QTIP.Manifest(bpw: 3.5, seed: 1, layers: [first: projection], affineLayers: [second: affine])
    }

    @Test
    func mixedProjectionShapes() throws {
        let model = try TinyModel.make(.qwen3Small)
        try QTIP.install(Self.mixed, in: model)
        let modules = Dictionary(uniqueKeysWithValues: model.namedModules())
        let q = try #require(modules[Self.first] as? QTIPLinear)
        let a = try #require(modules[Self.second] as? QuantizedLinear)
        #expect(q.weight.shape == [4, 96])
        #expect(q.rate == .threeBPW)
        #expect(a.weight.shape == [64, 8])
        #expect(a.scales.shape == [64, 2])
        #expect(a.scales.dtype == .bfloat16)
    }

    @Test
    func mismatchedGeometry() throws {
        var changed = Self.mixed
        changed.layers[Self.first]?.outFeatures = 48
        try expectRejection(changed)
        changed = Self.mixed
        changed.affineLayers?[Self.second]?.inFeatures = 128
        try expectRejection(changed)
    }

    @Test
    func conflictingPathsAndBias() throws {
        var changed = Self.mixed
        changed.affineLayers?[Self.first] = Self.affine
        try expectRejection(changed)
        changed = Self.mixed
        changed.layers[Self.first]?.hasBias = true
        try expectRejection(changed)
        changed = Self.mixed
        changed.affineLayers?[Self.second]?.hasBias = true
        try expectRejection(changed)
    }

    @Test
    func invalidAffineMetadata() throws {
        for size in [0, -32, 1, 128, Int.max] {
            var changed = Self.mixed
            changed.affineLayers?[Self.second]?.groupSize = size
            try expectRejection(changed)
        }
        for bits in [0, -4, 7, Int.max] {
            var changed = Self.mixed
            changed.affineLayers?[Self.second]?.bits = bits
            try expectRejection(changed)
        }
        for type in ["int32", "float64", "unknown"] {
            var changed = Self.mixed
            changed.affineLayers?[Self.second]?.dtype = type
            try expectRejection(changed)
        }
    }

    @Test
    func malformedConfigurationCannotFallThrough() async throws {
        let directory = FileManager.default.temporaryDirectory.appending(component: UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: directory) }
        let config = directory.appending(component: "config.json")
        try Data(#"{"qtip_quantization":{"layers":[]}}"#.utf8).write(to: config)
        await #expect(throws: DecodingError.self) {
            _ = try await QTIP.loadContainer(from: directory, tokenizerLoader: ByteTokenizerLoader())
        }
        try Data("{}".utf8).write(to: config)
        let plain = try await QTIP.loadContainer(from: directory, tokenizerLoader: ByteTokenizerLoader())
        #expect(plain == nil)
    }

    private func expectRejection(_ manifest: QTIP.Manifest) throws {
        let model = try TinyModel.make(.qwen3Small)
        let before = Dictionary(uniqueKeysWithValues: model.namedModules())
        try #require(before[Self.first] is Linear && before[Self.second] is Linear)
        #expect(throws: BasaltError.self) { try QTIP.install(manifest, in: model) }
        let after = Dictionary(uniqueKeysWithValues: model.namedModules())
        #expect(before[Self.first] === after[Self.first])
        #expect(before[Self.second] === after[Self.second])
    }
}

extension W39QTIPAdmissionTests {
    @Test("QTIP budget preserves the packed embedding and unselected affine projections",
          arguments: [TinyModel.Family.qwen35, .qwen3Small])
    func packedSourceRoundTrip(family: TinyModel.Family) async throws {
        let temp = FileManager.default.temporaryDirectory.appending(component: UUID().uuidString)
        let src = temp.appending(component: "src")
        let dst = temp.appending(component: "dst")
        try FileManager.default.createDirectory(at: src, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: temp) }
        var config = try #require(JSONSerialization.jsonObject(with: Data(family.config.utf8)) as? [String: Any])
        if family == .qwen3Small { config["model_type"] = "qwen3" }
        config["quantization"] = ["group_size": 32, "bits": 4]
        try JSONSerialization.data(withJSONObject: config).write(to: src.appending(component: "config.json"))
        try Data("{}".utf8).write(to: src.appending(component: "tokenizer_config.json"))

        let model = try TinyModel.make(family)
        model.train(false)
        MLXNN.quantize(model: model, groupSize: 32, bits: 4, mode: .affine) { path, layer in
            layer is Embedding || path.hasSuffix(".down_proj") || path.hasSuffix("lm_head")
        }
        let modules = Dictionary(uniqueKeysWithValues: model.namedModules())
        let query = try #require(modules.keys.sorted().first { $0.hasSuffix(".q_proj") })
        let linear = try #require(modules[query] as? Linear)
        let layer = QTIP.LayerEntry(
            outFeatures: linear.shape.0, inFeatures: linear.shape.1, hasBias: linear.bias != nil, bpw: 3
        )
        let affine = try #require(modules.keys.sorted().first { $0.hasSuffix(".down_proj") })
        let embed = try #require(modules.first { $0.value is QuantizedEmbedding }?.key)
        try QTIP.install(QTIP.Manifest(bpw: 3, seed: 1, layers: [query: layer]), in: model)
        _ = try QTIP.writeMixedDirectory(
            model: model, achievedBPW: 3.5, seed: 1, source: src, output: dst, affinePaths: [affine]
        )
        let reloaded = try #require(try await QTIP.loadContainer(from: dst, tokenizerLoader: ByteTokenizerLoader()))
        let tokenIDs: [Int32] = [4, 17, 33, 91]
        let expected = model(LMInput.Text(tokens: MLXArray(tokenIDs)[.newAxis]), cache: nil, state: nil)
            .logits.asType(.float32).asArray(Float.self)
        let actual = try await reloaded.perform { context in
            let loaded = Dictionary(uniqueKeysWithValues: context.model.namedModules())
            try #require(loaded[embed] is QuantizedEmbedding)
            try #require(loaded[affine] is QuantizedLinear)
            try #require(loaded[query] is QTIPLinear)
            return context.model(LMInput.Text(tokens: MLXArray(tokenIDs)[.newAxis]), cache: nil, state: nil)
                .logits.asType(.float32).asArray(Float.self)
        }
        #expect(expected == actual)
    }
}
