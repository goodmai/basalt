import Foundation
import BasaltCore
@testable import BasaltInference
import MLX
import MLXLMCommon
import MLXNN
import Testing

extension W49CaleNativeLoaderTests {
    @Test(arguments: ["v2", "descriptor"])
    func diskOnlyCaleEmbeddingsArePlaceholdersBeforeEval(pleMode: String) throws {
        let dir = try W49CaleFixture.makeTempDir(tag: "disk-only-\(pleMode)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let tiny = try #require(try TinyModel.make(.qwen4Moe) as? Qwen4ExpModel)
        _ = try #require(try W49CaleFixture.writeQuantizedCartridgeCheckpoint(in: dir, from: tiny, pleMode: pleMode))
        let reference = try Qwen4ExpModel.loadCale(from: dir)
        defer { reference.payload.close() }
        let layer = try #require(reference.model.model.layers[1].ple as? Qwen4MoePLEBlock)
        try #require(layer.pleEmbedding.ngramEmbedding.allSatisfy { $0.weight.ndim == 2 })
        let prompt = MLXArray([Int32(1), 5, 9, 13]).reshaped(1, 4)
        let expected = reference.model(prompt, cache: try reference.model.newCache(parameters: nil))
        eval(expected)
        try writeDiskOnlyBackbone(tiny, in: dir)
        let loaded = try Qwen4ExpModel.loadCale(from: dir)
        defer { loaded.payload.close() }
        let store = try #require(loaded.payload.pleRowStore)
        let block = try #require(loaded.model.model.layers[1].ple as? Qwen4MoePLEBlock)
        try #require(block.pleEmbedding.hasAttachedRowStore)
        let tables = loaded.model.parameters().flattened().filter { ModelFitAnalyzer.isSSDResidentPLEKey($0.0) }
        try #require(tables.count == block.pleEmbedding.totalHeads && !tables.isEmpty)
        for (_, weight) in tables {
            try #require(weight.shape == [1])
            #expect(weight.dtype == store.index.outputDType)
        }
        eval(loaded.model)
        let actual = loaded.model(prompt, cache: try loaded.model.newCache(parameters: nil))
        eval(actual)
        #expect(actual.shape == expected.shape)
        #expect(abs(actual.asType(.float32) - expected.asType(.float32)).max().item(Float.self) == 0)
    }

    @Test func oneCaleStoreCannotCoverAnotherLayer() throws {
        let dir = try W49CaleFixture.makeTempDir(tag: "unbacked-ple")
        defer { try? FileManager.default.removeItem(at: dir) }
        let tiny = try #require(try TinyModel.make(.qwen4Moe) as? Qwen4ExpModel)
        _ = try #require(try W49CaleFixture.writeQuantizedCartridgeCheckpoint(in: dir, from: tiny, pleMode: "v2"))
        var config = tiny.configuration
        config.pleLayerIds = [2, 3]
        try writeDiskOnlyBackbone(tiny, in: dir, secondLayer: true)
        do {
            let loaded = try Qwen4ExpModel.loadCale(from: dir, configuration: config)
            loaded.payload.close()
            Issue.record("A single disk table cannot supply a second layer's missing embeddings")
        } catch BasaltError.weightsCorrupted(_, let reason) {
            #expect(reason.contains("model.layers.2.ple.ple_embedding.ngram_embedding."))
        }
    }

    private func writeDiskOnlyBackbone(_ tiny: Qwen4ExpModel, in dir: URL, secondLayer: Bool = false) throws {
        var weights = W49CaleFixture.backboneDictionary(from: tiny).filter { !ModelFitAnalyzer.isSSDResidentPLEKey($0.key) }
        if secondLayer {
            for (key, value) in weights where key.hasPrefix("model.layers.1.ple.") {
                weights[key.replacingOccurrences(of: "layers.1.", with: "layers.2.")] = value
            }
        }
        let url = dir.appending(component: "backbone.safetensors")
        try FileManager.default.removeItem(at: url)
        try MLX.save(arrays: weights, url: url)
    }

    @Test(arguments: ["model.embed_tokens.weight", "model.layers.0.mlp.gate.weight"])
    func rejectsPartialBackbone(missing: String) throws {
        let dir = try W49CaleFixture.makeTempDir(tag: "missing-backbone")
        defer { try? FileManager.default.removeItem(at: dir) }
        let json = W49CaleFixture.tinyConfigJSON(
            numHiddenLayers: 3, layerTypes: ["linear_attention", "linear_attention", "indexed_attention"], pleEnabled: false
        )
        let cfg = try JSONDecoder.json5().decode(Qwen4ExpConfiguration.self, from: Data(json.utf8)).validated()
        try W49CaleFixture.writeSyntheticBF16RCMv2Checkpoint(in: dir, refModel: Qwen4ExpModel(cfg), omitting: missing)
        do {
            let result = try Qwen4ExpModel.loadCale(from: dir)
            result.payload.close()
            Issue.record("Loaded a standalone Cale checkpoint without \(missing)")
        } catch BasaltError.weightsCorrupted(_, let reason) {
            #expect(reason.contains(missing))
        }
    }
}
