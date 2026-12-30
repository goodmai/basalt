import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import Testing
@testable import BasaltInference

@Suite("Packed CALE engine dispatch (#1819)", .serialized)
struct W54MicroJevContainerTests {
    private func writeDonor(_ directory: URL, end: Int = 255) throws {
        let vocabulary = ["a": 0, "b": 1, "ab": 2, "<|endoftext|>": 253, "<|im_start|>": 254, "<|im_end|>": end]
        let tokenizer: [String: Any] = [
            "version": "1.0", "added_tokens": [],
            "model": ["type": "BPE", "vocab": vocabulary, "merges": ["a b"]],
            "pre_tokenizer": ["type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true],
            "decoder": ["type": "ByteLevel"],
        ]
        let config = ["tokenizer_class": "PreTrainedTokenizerFast", "eos_token": "<|im_end|>"]
        try JSONSerialization.data(withJSONObject: tokenizer).write(to: directory.appending(component: "tokenizer.json"))
        try JSONSerialization.data(withJSONObject: config).write(to: directory.appending(component: "tokenizer_config.json"))
    }

    private func writeCartridge(_ directory: URL) throws {
        let model = try #require(try TinyModel.make(.qwen4Moe) as? Qwen4ExpModel)
        _ = try W49CaleFixture.writeQuantizedCartridgeCheckpoint(in: directory, from: model, pleMode: "v2")
        let old = directory.appending(component: "core_meta.json")
        var object = try #require(try JSONSerialization.jsonObject(with: Data(contentsOf: old)) as? [String: Any])
        object["kind"] = "micro_jev"
        let shell = W54MicroJevCartridgeTests.shell.replacingOccurrences(of: "80898", with: "2")
        object["jev"] = try JSONSerialization.jsonObject(with: Data(shell.utf8))
        try JSONSerialization.data(withJSONObject: object).write(to: directory.appending(component: "cartridge_meta.json"))
        try FileManager.default.removeItem(at: old)
    }

    @Test("Leave stock models and cartridge-only directories to their original paths")
    func admission() async throws {
        let root = try W49CaleFixture.makeTempDir(tag: "stock")
        defer { try? FileManager.default.removeItem(at: root) }
        try Data("{}".utf8).write(to: root.appending(component: "config.json"))
        #expect(try await CaleNativeLoader.loadCheckpointContainer(from: root) == nil)
        try Data("{}".utf8).write(to: root.appending(component: "cartridge_meta.json"))
        #expect(try CaleNativeLoader.packedLayout(at: root) == nil)
        try Data().write(to: root.appending(component: "backbone.safetensors"))
        #expect(throws: BasaltError.self) { try CaleNativeLoader.packedLayout(at: root) }
    }

    @Test("Check all donor vocabulary IDs before handing tokens to the packed backbone")
    func donorBounds() throws {
        let root = try W49CaleFixture.makeTempDir(tag: "packed-donor")
        defer { try? FileManager.default.removeItem(at: root) }
        try writeDonor(root)
        #expect(try CaleNativeLoader.checkDonorFiles(in: root, vocabularySize: 256).isEmpty)
        for id in [-1, 256, Int.max] {
            try writeDonor(root, end: id)
            #expect(throws: BasaltError.self) { try CaleNativeLoader.checkDonorFiles(in: root, vocabularySize: 256) }
        }
    }

    @Test("Engine container retains the full tokenizer, readout, PLE and packed model logits")
    func packedEngine() async throws {
        let root = try W49CaleFixture.makeTempDir(tag: "packed-engine")
        defer { try? FileManager.default.removeItem(at: root) }
        try writeCartridge(root)
        let layout = try #require(try CaleNativeLoader.packedLayout(at: root))
        #expect(layout.pleEnabled)
        let spec = try #require(layout.manifest.microJev)
        await #expect(throws: BasaltError.self) { try await CaleNativeLoader.loadCheckpointContainer(from: root) }
        try writeDonor(root, end: 252)
        await #expect(throws: BasaltError.self) { try await CaleNativeLoader.loadCheckpointContainer(from: root) }
        try writeDonor(root)
        let reference = try Qwen4ExpModel.loadCale(from: root)
        defer { reference.payload.close() }
        reference.model.train(false)
        let input = [Int32(2), 1, 0]
        let expected = reference.model(MLXArray(input).reshaped(1, -1), cache: nil)[0, -1].asType(.float32).asArray(Float.self)
        let container = try await MLXInferenceEngine().loadContainer(from: root)
        let actual = try await MLXInferenceEngine.labRun(container) { context in
            let model = try #require(context.model as? Qwen4ExpModel)
            #expect(model.activeMicroJev == spec)
            #expect(model.attachedCaleLayerIndices == [0, 1, 2, 3])
            #expect(NGramRowStore.attachedTable(model) != nil)
            #expect(!(context.tokenizer is CaleCompactTokenizer))
            #expect(context.tokenizer.encode(text: "ab", addSpecialTokens: false) == [2])
            #expect(context.configuration.eosTokenIds == [253, 255])
            return model(MLXArray(input).reshaped(1, -1), cache: nil)[0, -1].asType(.float32).asArray(Float.self)
        }
        try #require(actual.count == 256 && expected.count == actual.count)
        #expect(zip(expected, actual).allSatisfy { abs($0 - $1) < 1e-5 })
    }
}
