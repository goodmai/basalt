import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Muse Glimmer MACaQ vocabulary storage", .serialized)
struct GlimmerVocabularyQuantizationTests {
    static func installAffine(in model: Module, from dir: URL) throws {
        let config = try Data(contentsOf: dir.appending(component: "config.json"))
        let json = try #require(JSONSerialization.jsonObject(with: config) as? [String: Any])
        let quantization = try #require(json["quantization"] as? NSDictionary)
        #expect(quantization == (json["quantization_config"] as? NSDictionary))
        let base = try JSONDecoder.json5().decode(BaseConfiguration.self, from: config)
        let summary = BaseConfiguration.PerLayerQuantization.safetensorsHeaderSummary(in: dir)
        let perLayer = try #require(base.perLayerQuantization)
        try perLayer.installUntouchedQuantized(
            in: model, scaleKeys: summary.scaleKeys, globalScaleKeys: summary.globalScaleKeys)
    }

    static func verify(_ model: MuseGlimmerTextModel, weights: [String: MLXArray], prefix: String) throws {
        let embedding = try #require(model.model.embedTokens as? QuantizedEmbedding)
        #expect(embedding.bits == 4 && embedding.groupSize == 64 && embedding.mode == .affine)
        let table = try checkReader(embedding, weights: weights, path: prefix + "model.embed_tokens", bits: 4)
        let ids = MLXArray([Int32(0), 255, 7, 0])
        #expect(arrayEqual(embedding(ids), table[ids]).item(Bool.self))
        let x = MLXArray((0 ..< 64).map { Float($0 - 31) / 128 }, [1, 64])
        if model.configuration.tieWordEmbeddings {
            #expect(model.lmHead == nil)
            #expect(weights.keys.allSatisfy { !$0.hasPrefix(prefix + "lm_head.") })
            try compareProjection(embedding.asLinear(x), x: x, matrix: table)
        } else {
            let head = try #require(model.lmHead as? QuantizedLinear)
            #expect(head.bits == 6 && head.groupSize == 64 && head.mode == .affine)
            let matrix = try checkReader(head, weights: weights, path: prefix + "lm_head", bits: 6)
            try compareProjection(head(x), x: x, matrix: matrix)
        }
    }

    private static func checkReader(
        _ module: Module, weights: [String: MLXArray], path: String, bits: Int
    ) throws -> MLXArray {
        let weight = try #require(weights[path + ".weight"])
        let scales = try #require(weights[path + ".scales"])
        let biases = try #require(weights[path + ".biases"])
        #expect(weight.shape == [256, 2 * bits] && weight.dtype == .uint32)
        #expect(scales.shape == [256, 1] && biases.shape == scales.shape)
        #expect(weights[path + ".pre_scale"] == nil)
        let expected = dequantized(weight, scales: scales, biases: biases, groupSize: 64, bits: bits)
        var handled: Set<String> = []
        let actual = UniversalSourceReader.decodeModule(
            path: path, module: module, dtype: scales.dtype, handledKeys: &handled)
        let decoded = try #require(actual?[path + ".weight"])
        #expect(arrayEqual(decoded, expected).item(Bool.self))
        #expect(handled == Set([".weight", ".scales", ".biases"].map { path + $0 }))
        return expected
    }

    private static func compareProjection(_ actual: MLXArray, x: MLXArray, matrix: MLXArray) throws {
        let reference = matmul(x, matrix.asType(.float32).T)
        try #require(reference.shape == actual.shape)
        #expect(abs(reference - actual.asType(.float32)).max().item(Float.self) < 0.01)
    }

    @Test func tiedEmbeddingKeepsSingleAffineMatrix() async throws {
        let root = FileManager.default.temporaryDirectory.appending(component: UUID().uuidString)
        let src = root.appending(component: "src"), out = root.appending(component: "pack")
        defer { try? FileManager.default.removeItem(at: root) }
        _ = try MuseGlimmerMACaQTests.writeTinyGlimmerCheckpoint(
            family: .museGlimmerText, to: src, extraConfig: ["tie_word_embeddings": true])
        let weights = try await Self.convert(src: src, out: out)
        let cfg = try Data(contentsOf: out.appending(component: "config.json"))
        let model = try #require(try TinyModel.Family.museGlimmerText.model(cfg) as? MuseGlimmerTextModel)
        #expect(model.configuration.tieWordEmbeddings)
        let manifest = try #require(try MACaQNativeLoader.manifest(in: out))
        try MACaQNativeLoader.install(manifest.modules, in: model)
        try Self.installAffine(in: model, from: out)
        try model.update(parameters: ModuleParameters.unflattened(model.sanitize(weights: weights)), verify: [.all])
        try Self.verify(model, weights: weights, prefix: "")
    }

    @Test func matchingAffineVocabularyIsCopiedWithoutRequantization() async throws {
        let root = FileManager.default.temporaryDirectory.appending(component: UUID().uuidString)
        let src = root.appending(component: "src"), out = root.appending(component: "pack")
        defer { try? FileManager.default.removeItem(at: root) }
        let block: [String: Any] = [
            "bits": 4, "group_size": 64, "mode": "affine",
            "lm_head": ["bits": 6, "group_size": 64, "mode": "affine"]]
        var raw = try MuseGlimmerMACaQTests.writeTinyGlimmerCheckpoint(
            family: .museGlimmerText, to: src, extraConfig: ["quantization": block])
        for (base, bits) in [("model.embed_tokens", 4), ("lm_head", 6)] {
            let unpacked = try #require(raw[base + ".weight"])
            let (w, scales, biases) = quantized(unpacked, groupSize: 64, bits: bits)
            raw[base + ".weight"] = w
            raw[base + ".scales"] = scales
            raw[base + ".biases"] = biases
        }
        try MLX.save(arrays: raw, url: src.appending(component: "model.safetensors"))
        let converted = try await Self.convert(src: src, out: out)
        for base in ["model.embed_tokens", "lm_head"] {
            for suffix in [".weight", ".scales", ".biases"] {
                let key = base + suffix
                let before = try #require(raw[key])
                let after = try #require(converted[key])
                #expect(arrayEqual(before, after).item(Bool.self))
            }
        }
    }

    private static func convert(src: URL, out: URL) async throws -> [String: MLXArray] {
        let request = ModelConversionRequest(
            source: src.path, outputId: "local/glimmer-vocab", target: .macaqAffine(bits: 3, groupSize: 64))
        _ = try await UniversalModelConverter.convertToDirectory(request: request, sourceURL: src, outputURL: out) { _ in }
        let files = try FileManager.default.contentsOfDirectory(at: out, includingPropertiesForKeys: nil)
        var weights: [String: MLXArray] = [:]
        for file in files where file.pathExtension == "safetensors" {
            for (key, tensor) in try loadArrays(url: file) {
                try #require(weights.updateValue(tensor, forKey: key) == nil)
            }
        }
        return weights
    }
}
