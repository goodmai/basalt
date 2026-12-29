import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@Suite("W45HYV4FlashDiskEngramTests", .serialized)
struct W45HYV4FlashDiskEngramTests {
    private static let table = "model.layers.1.engram_layer.multi_head_embedding.weight"
    private static let raw = "language_model.layers.1.engram_layer.multi_head_embedding.embedding.weight"
    private static let first = "model-00001-of-00002.safetensors"
    private static let second = "model-00002-of-00002.safetensors"

    @Test
    func exactKeyGrammar() {
        for prefix in ["model.", "language_model.", "language_model.model."] {
            for suffix in ["weight", "embedding.weight"] {
                let key = prefix + "layers.31.engram_layer.multi_head_embedding." + suffix
                #expect(ModelFitAnalyzer.isSSDResidentPLEKey(key))
                #expect(ModelFitAnalyzer.hyV4FlashEngramLayer(for: key) == 31)
            }
        }
        for key in ["aux." + Self.table, Self.raw + ".scales", "model.layers.1.engram_layer.lookup_table",
                    Self.table.replacingOccurrences(of: ".1.", with: ".-1."),
                    Self.raw.replacingOccurrences(of: ".1.", with: ".01.")] {
            #expect(!ModelFitAnalyzer.isSSDResidentPLEKey(key))
        }
        #expect(ModelFitAnalyzer.isSSDResidentPLEKey("model.layers.3.ple.ple_embedding.ngram_embedding.shards.0.weight"))
    }

    private func fixture() throws -> HYV4FlashModel {
        let model = try TinyModel.make(.hyV4Flash)
        model.train(false)
        return try #require(model as? HYV4FlashModel)
    }

    private func write(
        _ model: HYV4FlashModel, in directory: URL, separate: Bool
    ) throws -> (key: String, count: Int) {
        let engram = try #require(model.model.layers[1].engramLayer)
        let gamma = MLXArray.ones(engram.unifiedPerHCScales.shape, dtype: .float32) * 0.1
        try engram.update(parameters: ModuleParameters.unflattened([("unified_per_hc_scales", gamma)]), verify: .noUnusedKeys)
        var weights = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        let removed = weights.removeValue(forKey: Self.table)
        let weight = try #require(removed)
        let key = separate ? Self.table : Self.raw
        var index = weights.mapValues { _ in Self.first }
        index[key] = separate ? Self.second : Self.first
        if separate {
            try MLX.save(arrays: [key: weight], url: directory.appending(component: Self.second))
        } else {
            weights[key] = weight
        }
        try MLX.save(arrays: weights, url: directory.appending(component: Self.first))
        let data = try JSONSerialization.data(withJSONObject: ["weight_map": index])
        try data.write(to: directory.appending(component: "model.safetensors.index.json"))
        return (key, index.count - 1)
    }

    @Test(arguments: [false, true])
    func indexedDiskTableMatchesResidentModel(separate: Bool) throws {
        let directory = FileManager.default.temporaryDirectory.appending(component: UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: directory) }
        let source = try fixture()
        let recorded = try write(source, in: directory, separate: separate)
        let streamed = try fixture()
        let expected = try #require(source.model.layers[1].engramLayer?.multiHeadEmbedding?.weight)
        #expect(ModelFitAnalyzer.ssdResidentBytes(in: directory).rawValue == Int64(expected.nbytes))
        #expect(NGramRowStore.attachedTable(streamed) == nil)
        let result = try NGramRowStore.prepareDiskPLEView(
            for: streamed, in: directory, maxCacheBytes: ByteCount(2_048), bypassOSPageCache: false
        )
        let prepared = try #require(result)
        defer {
            prepared.setup.closeAll()
            try? FileManager.default.removeItem(at: prepared.view)
        }
        let manifest = try SafetensorsIndexResolver.resolve(in: prepared.view)
        #expect(manifest.shardURLs.map(\.lastPathComponent) == [Self.first])
        let keys = try #require(manifest.allowedKeysByShard?[Self.first])
        #expect(keys.count == recorded.count && !keys.contains(recorded.key))
        let arrays = try MLX.loadArrays(url: prepared.view.appending(component: Self.first))
        #expect(Set(arrays.keys) == keys)
        let store = try #require(prepared.setup.stores.first)
        #expect(prepared.setup.stores.count == 1 && store.layerID == 1)
        #expect(NGramRowStore.attachedTable(streamed) == "engram_layer.multi_head_embedding")
        let params = ModuleParameters.unflattened(arrays.map { ($0.key, $0.value) })
        try streamed.update(parameters: params, verify: .all)
        #expect(!streamed.parameters().flattened().contains { $0.0 == Self.table })
        let rows = try store.lookup([0, 144, 289])
        let ref = expected.take(MLXArray([Int32(0), 144, 289]), axis: 0)
        #expect(abs(rows - ref).max().item(Float.self) == 0)
        let misses = store.stats.misses
        compareDecode(source, streamed)
        #expect(store.stats.misses > misses)
        prepared.setup.closeAll()
        #expect(NGramRowStore.attachedTable(streamed) == nil)
    }

    private func compareDecode(_ resident: HYV4FlashModel, _ streamed: HYV4FlashModel) {
        let residentCache = resident.newCache(parameters: nil)
        let streamedCache = streamed.newCache(parameters: nil)
        for ids: [Int32] in [[1, 13, 61, 8], [5], [7]] {
            let input = MLXArray(ids)[.newAxis]
            let a = resident(input, cache: residentCache)
            let b = streamed(input, cache: streamedCache)
            eval(a, b)
            #expect(all(isFinite(b)).item(Bool.self))
            #expect(abs(a - b).max().item(Float.self) <= 1e-5)
            let expected = argMax(a, axis: -1).asType(.int32).asArray(Int32.self)
            let got = argMax(b, axis: -1).asType(.int32).asArray(Int32.self)
            #expect(expected == got)
        }
    }

    @Test(arguments: ["duplicate", "unindexed", "shape", "wrongLayer", "missing"])
    func badTableCannotDetachEmbedding(_ fault: String) throws {
        let directory = FileManager.default.temporaryDirectory.appending(component: UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: directory) }
        let model = try fixture()
        let layer = try #require(model.model.layers[1].engramLayer)
        let original = try #require(layer.multiHeadEmbedding)
        var values = ["model.other": MLXArray.ones([1])]
        let key = fault == "wrongLayer" ? Self.raw.replacingOccurrences(of: ".1.", with: ".2.") : Self.raw
        if fault != "missing" {
            values[key] = fault == "shape" ? MLXArray.zeros([289, 16]) : original.weight
        }
        if fault == "duplicate" { values[Self.table] = original.weight }
        try MLX.save(arrays: values, url: directory.appending(component: Self.first))
        var index = values.mapValues { _ in Self.first }
        if fault == "unindexed" { index.removeValue(forKey: Self.raw) }
        let data = try JSONSerialization.data(withJSONObject: ["weight_map": index])
        try data.write(to: directory.appending(component: "model.safetensors.index.json"))
        #expect(throws: BasaltError.self) {
            _ = try NGramRowStore.prepareDiskPLEView(for: model, in: directory, bypassOSPageCache: false)
        }
        #expect(layer.multiHeadEmbedding === original)
        #expect(layer.rowStore == nil)
    }
}
