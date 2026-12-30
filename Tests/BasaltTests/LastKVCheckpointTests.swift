import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import Testing
@testable import BasaltInference

@Suite("LastKV native checkpoints", .serialized, TrainingScratch())
struct LastKVCheckpointTests {
    private static let directory = ReferenceLogitsTests.fixtures.appending(component: "lastkv")

    private struct Reference: Decodable {
        let tokens: [Int]
        let greedy: [Int]
        let logits: [[Float]]
    }

    @Test("The registered factory reproduces every upstream eager logit across irregular chunk boundaries")
    func reference() async throws {
        let directory = Self.directory
        let data = try Data(contentsOf: directory.appending(component: "reference.json"))
        let reference = try JSONDecoder().decode(Reference.self, from: data)
        try #require(reference.tokens.count == 14 && reference.greedy.count == 14)
        try #require(reference.logits.count == 14 && reference.logits.allSatisfy { $0.count == 256 })
        let type = LastKVModel.modelType
        try ModelCapabilities.refuseIncompleteCheckpoint(at: directory, modelType: type, path: directory.path)
        #expect(await MLXInferenceEngine.loadableModelTypes(among: [type]) == [type])
        let capabilities = try #require(ModelCapabilities.of(modelType: type))
        #expect(capabilities.allows(.promptCacheReuse))
        #expect(capabilities.allows(.kvQuantization))
        let container = try await loadModelContainer(from: directory, using: ByteTokenizerLoader())
        try await container.perform { (context: ModelContext) throws -> Void in
            let model = try #require(context.model as? LastKVModel)
            for cuts in [[14], [1, 2, 4, 7], [5, 6, 3], [Int](repeating: 1, count: 14)] {
                try Self.compare(model, cuts: cuts, reference: reference)
            }
        }
    }

    private static func compare(_ model: LastKVModel, cuts: [Int], reference: Reference) throws {
        let cache = try model.newCache(parameters: nil)
        let sequence = try #require(try model.sequenceCache(cache))
        #expect(!sequence.isDeepQuantized)
        var start = 0
        for length in cuts {
            let end = start + length
            try #require(end <= reference.tokens.count)
            let ids = MLXArray(reference.tokens[start ..< end].map(Int32.init)).reshaped(1, -1)
            let logits = model(ids, cache: cache)
            try #require(logits.shape == [1, length, 256])
            let greedy = argMax(logits, axis: -1).asArray(Int32.self).map(Int.init)
            #expect(greedy == Array(reference.greedy[start ..< end]))
            let expected = MLXArray(reference.logits[start ..< end].flatMap { $0 }, logits.shape)
            let drift = abs(logits - expected).max().item(Float.self)
            #expect(drift <= 1e-4, "Maximum logit drift \(drift) at \(start)..<\(end)")
            start = end
        }
        #expect(start == reference.tokens.count)
    }

    @Test("The expected manifest matches all 42 real tiny parameters including per-head reuse coefficients")
    func geometry() throws {
        let model = try #require(try TinyModel.make(.lastKV) as? LastKVModel)
        let actual = Dictionary(uniqueKeysWithValues: model.parameters().flattened().map { ($0.0, $0.1.shape) })
        #expect(actual.count == 42)
        #expect(LastKVCheckpoint.shapes(for: model.config) == actual)
    }

    @Test("Real safetensors headers reject renamed, duplicate, incorrectly sized and integer parameters",
          arguments: [
              ["prev_chunk_alphas", "next_chunk_alphas"],
              ["q_norm.weight", "k_norm.weight"],
              ["[256,32]", "[128,64]"],
              ["F32", "I32"],
              ["F32", "F16"]
          ])
    func invalidLayout(change: [String]) throws {
        let folder = try makeFolder()
        var data = try Data(contentsOf: Self.directory.appending(component: "model.safetensors"))
        let range = try #require(data.range(of: Data(change[0].utf8)))
        try #require(range.count == change[1].utf8.count)
        data.replaceSubrange(range, with: change[1].utf8)
        try data.write(to: folder.appending(component: "model.safetensors"))
        #expect(throws: BasaltError.self) {
            try ModelCapabilities.refuseIncompleteCheckpoint(at: folder, modelType: LastKVModel.modelType, path: folder.path)
        }
    }

    @Test("An index must agree with the actual checkpoint even when a conventional fallback file exists")
    func index() throws {
        let folder = try makeFolder()
        let weights = folder.appending(component: "model.safetensors")
        let index = folder.appending(component: "model.safetensors.index.json")
        try FileManager.default.copyItem(at: Self.directory.appending(component: weights.lastPathComponent), to: weights)
        let keys = try TensorTopologyScanner().scanShard(at: weights).tensors.map(\.name)
        var map = Dictionary(uniqueKeysWithValues: keys.map { ($0, weights.lastPathComponent) })
        try JSONEncoder().encode(["weight_map": map]).write(to: index)
        try LastKVCheckpoint.preflight(in: folder)
        map["lm_head.weight"] = "missing.safetensors"
        try JSONEncoder().encode(["weight_map": map]).write(to: index)
        #expect(throws: BasaltError.self) { try LastKVCheckpoint.preflight(in: folder) }
        map.removeValue(forKey: "lm_head.weight")
        try JSONEncoder().encode(["weight_map": map]).write(to: index)
        #expect(throws: BasaltError.self) { try LastKVCheckpoint.preflight(in: folder) }
        try Data("{}".utf8).write(to: index)
        #expect(throws: BasaltError.self) { try LastKVCheckpoint.preflight(in: folder) }
    }

    @Test("The Marin guard accepts three-digit runs and rejects Mistral-style single-digit splitting")
    func tokenizer() async throws {
        let config = #"{"tokenizer_class":"PreTrainedTokenizerFast","bos_token":"<|begin_of_text|>","eos_token":"<|end_of_text|>"}"#
        let tokenizer = #"""
            {
              "model":{"type":"BPE",
                "vocab":{"1":16,"2":17,"3":18,"4":19,"5":20,"6":21,"7":22,"8":23,"9":24,"Ġ":220,
                         "12":31,"45":32,"78":33,"98":34,"123":4513,"456":10961,"789":16474,"987":22207,"65":2397},
                "merges":[["1","2"],["12","3"],["4","5"],["45","6"],["7","8"],["78","9"],
                          ["9","8"],["98","7"],["6","5"]]},
              "added_tokens":[{"id":128000,"content":"<|begin_of_text|>","special":true},
                              {"id":128001,"content":"<|end_of_text|>","special":true}],
              "pre_tokenizer":{"type":"Sequence","pretokenizers":[
                {"type":"Split","pattern":{"Regex":"[0-9]{1,3}"},"behavior":"Isolated","invert":false},
                {"type":"ByteLevel","add_prefix_space":false,"use_regex":false}]},
              "post_processor":{"type":"TemplateProcessing","single":[{"SpecialToken":{"id":"<|begin_of_text|>","type_id":0}},
                                {"Sequence":{"id":"A","type_id":0}}],
                                "pair":[{"Sequence":{"id":"A","type_id":0}},{"Sequence":{"id":"B","type_id":1}}]},
              "decoder":{"type":"ByteLevel"}
            }
            """#
        let folder = try makeFolder()
        let url = folder.appending(component: "tokenizer.json")
        try Data(config.utf8).write(to: folder.appending(component: "tokenizer_config.json"))
        try Data(tokenizer.utf8).write(to: url)
        let loaded = try await DefaultTokenizerLoader().load(from: folder)
        #expect(loaded.encode(text: "123456789 98765", addSpecialTokens: true) == [128000, 4513, 10961, 16474, 220, 22207, 2397])
        let changed = tokenizer.replacingOccurrences(of: "{1,3}", with: "{1}")
        try Data(changed.utf8).write(to: url)
        await #expect(throws: BasaltError.self) { _ = try await DefaultTokenizerLoader().load(from: folder) }
    }

    private func makeFolder() throws -> URL {
        let folder = try TrainingScratch.make()
        try FileManager.default.copyItem(
            at: Self.directory.appending(component: "config.json"), to: folder.appending(component: "config.json"))
        return folder
    }
}
