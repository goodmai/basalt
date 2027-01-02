import ArgumentParser
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference

@Suite("Direct Muse Glimmer GGUF serving (#1780)", .serialized)
struct W59GlimmerServeTests {
    private static let chat = "{{ messages[0]['content'] }}"
    private static let generation = #"{"bos_token_id":1,"eos_token_id":[2,3],"pad_token_id":4}"#

    private func writeTemplate(_ root: URL, intermediateSize: Int = 512) throws {
        let config = TinyModel.Family.museGlimmer30BScale.config
        var text = try #require(JSONSerialization.jsonObject(with: Data(config.utf8)) as? [String: Any])
        text["bos_token_id"] = 1
        text["eos_token_id"] = 2
        text["pad_token_id"] = 4
        text["max_position_embeddings"] = 4096
        text["intermediate_size"] = intermediateSize
        let outer: [String: Any] = [
            "model_type": "muse_glimmer", "text_config": text, "vision_config": ["hidden_size": 16],
            "quantization": ["bits": 4, "group_size": 64], "quantization_config": ["bits": 4, "group_size": 64],
        ]
        try JSONSerialization.data(withJSONObject: outer).write(to: root.appending(component: "config.json"))
        try Data(Self.generation.utf8).write(to: root.appending(component: "generation_config.json"))
        try Data(Self.chat.utf8).write(to: root.appending(component: "chat_template.jinja"))
        var words = ["<unk>", "<bos>", "<eos>", "<eot>", "<pad>", "a", "b", "ab"]
        words += (words.count ..< 256).map { "w\($0)" }
        let model: [String: Any] = [
            "type": "BPE", "vocab": Dictionary(uniqueKeysWithValues: zip(words, words.indices)),
            "merges": ["a b"], "unk_token": "<unk>",
        ]
        let tokenizer: [String: Any] = ["model": model, "added_tokens": []]
        let specials = #"{"tokenizer_class":"LlamaTokenizerFast","legacy":false,"bos_token":"<bos>","eos_token":"<eos>","pad_token":"<pad>"}"#
        try Data(specials.utf8).write(to: root.appending(component: "tokenizer_config.json"))
        try JSONSerialization.data(withJSONObject: tokenizer).write(to: root.appending(component: "tokenizer.json"))
    }

    private func metadata(_ root: URL) throws -> [String: GGUFValue] {
        let numbers = [
            "block_count": 4, "embedding_length": 256, "feed_forward_length": 512, "vocab_size": 256,
            "attention.head_count": 32, "attention.head_count_kv": 2, "attention.key_length": 64,
            "attention.value_length": 64, "attention.sliding_window": 16, "context_length": 4096, "rope.dimension_count": 64,
        ]
        var fields: [String: GGUFValue] = ["general.architecture": .string("muse-glimmer")]
        for (k, v) in numbers { fields["muse-glimmer." + k] = .uint(UInt64(v)) }
        fields["muse-glimmer.attention.layer_norm_rms_epsilon"] = .float(Double(Float(1e-5)))
        fields["muse-glimmer.attention.sliding_window_pattern"] = .array([.bool(true), .bool(true), .bool(true), .bool(false)])
        fields["muse-glimmer.rope.freq_base"] = .float(500_000)
        fields["muse-glimmer.rope.freq_base_swa"] = .float(500_000)
        fields["muse-glimmer.logit_scale"] = .float(Double(Float(0.19611613)))
        fields["muse-glimmer.final_logit_softcapping"] = .float(20)
        for (k, v) in try GGUFHFNameMapper.tokenizerMetadata(sourceURL: root) { fields[k] = v }
        fields["tokenizer.ggml.pre"] = .string("inkling2")
        fields["tokenizer.ggml.bos_token_id"] = .uint(1)
        fields["tokenizer.ggml.eos_token_id"] = .uint(2)
        fields["tokenizer.ggml.eot_token_id"] = .uint(3)
        fields["tokenizer.ggml.padding_token_id"] = .uint(4)
        fields["tokenizer.ggml.add_bos_token"] = .bool(true)
        fields["tokenizer.ggml.add_eos_token"] = .bool(false)
        fields["tokenizer.ggml.add_sep_token"] = .bool(false)
        fields["tokenizer.chat_template"] = .string(Self.chat)
        return fields
    }

    private func write(_ url: URL, fields: [String: GGUFValue], tensors: [GGUFImportTests.Tensor]) throws {
        var writer = try GGUFWriterCore()
        for (key, value) in fields { try writer.setMetadata(key, value) }
        for item in tensors {
            try writer.appendTensor(GGUFWriterTensor(
                name: item.name, type: item.type, dims: item.dims, payload: Data(item.bytes)))
        }
        try writer.finalize().write(to: url)
    }

    @Test
    func directLoadMatchesDenseAndPreservesNativeBytes() async throws {
        let root = try BlockFP8TestFixtures.makeTempDirectory("glimmer-direct")
        defer { try? FileManager.default.removeItem(at: root) }
        try writeTemplate(root)
        let model = try #require(try TinyModel.make(.museGlimmer30BScale) as? MuseGlimmerTextModel)
        let (tensors, dense) = try GGUFGlimmerTestHelpers.buildQuantizedMuseGGUF(reference: model)
        let url = root.appending(component: "model.gguf")
        try write(url, fields: metadata(root), tensors: tensors)
        try Data().write(to: root.appending(component: "dflash-model.gguf"))
        var command = try ServeCommand.parse([root.path, "--experimental-dflash"])
        let checkpoint = try #require(try command.prepareGGUF(root.path))
        defer { checkpoint.remove() }
        #expect(command.stagedGGUF)
        #expect(command.experimental.dflashPack == root.path)
        var settings = EngineConfiguration.standard
        settings.dflashPackPath = command.experimental.dflashPack
        let draft = try GlimmerDraftSource.resolve(settings, in: checkpoint.directory, cacheRoot: root)
        guard case .gguf(let sidecar, let directory)? = draft else {
            Issue.record("Expected an adjacent GGUF draft")
            return
        }
        let expectedSidecar = root.appending(component: "dflash-model.gguf")
        #expect(directory == url.deletingLastPathComponent())
        #expect(sidecar.standardizedFileURL == expectedSidecar.standardizedFileURL)
        let config = try Data(contentsOf: checkpoint.directory.appending(component: "config.json"))
        let staged = try #require(JSONSerialization.jsonObject(with: config) as? [String: Any])
        #expect(staged["model_type"] as? String == "muse_glimmer_text")
        for key in ["text_config", "vision_config", "quantization", "quantization_config"] {
            #expect(staged[key] == nil)
        }
        let entries = try #require(GGUFNativeLoader.entries(in: checkpoint.directory))
        #expect(entries.count == 34)
        let gate = try #require(tensors.first { $0.name == "blk.0.ffn_gate.weight" })
        let prompt: [Int32] = [3, 17, 42, 65, 91, 11, 28, 53, 89, 106, 170, 241, 53, 122, 18]
        try #require(prompt.count + 1 == model.configuration.slidingWindow)
        try model.update(parameters: .unflattened(dense), verify: [.all])
        model.train(false)
        try model.prepare()
        let expected = try BlockFP8TestFixtures.runPrefillAndDecode(model: model, prompt: prompt, decodeSteps: 3)
        try #require(expected.greedyTokens.count == 4)
        let engine = MLXInferenceEngine(EngineConfiguration(wiresWorkingSet: false))
        let container = try await engine.loadContainer(from: checkpoint.directory)
        try await container.perform { context in
            let leaves = context.model.leafModules().flattened()
            let module = try #require(leaves.first { $0.0 == "model.layers.0.mlp.gate_proj" }?.1 as? GGUFLinear)
            #expect(module.weight.asArray(UInt8.self) == gate.bytes)
            let actual = try BlockFP8TestFixtures.runPrefillAndDecode(model: context.model, prompt: prompt, decodeSteps: 3)
            #expect(actual.greedyTokens == expected.greedyTokens)
            try #require(actual.decodeFlats.count == 3 && expected.decodeFlats.count == 3)
            let steps = zip([actual.prefillFlat] + actual.decodeFlats, [expected.prefillFlat] + expected.decodeFlats)
            for (serving, reference) in steps {
                try #require(!serving.isEmpty && serving.count == reference.count)
                #expect(serving.allSatisfy { $0.isFinite })
                #expect(reference.allSatisfy { $0.isFinite })
                let difference = try BlockFP8TestFixtures.maxAbsDiff(serving, reference)
                #expect(difference < 0.05)
            }
        }
    }

    @Test
    func rejectsMetadataDisagreementAndMissingOrUnexpectedWeights() throws {
        let root = try BlockFP8TestFixtures.makeTempDirectory("glimmer-inconsistent")
        defer { try? FileManager.default.removeItem(at: root) }
        try writeTemplate(root)
        let model = try #require(try TinyModel.make(.museGlimmer30BScale) as? MuseGlimmerTextModel)
        let (tensors, _) = try GGUFGlimmerTestHelpers.buildQuantizedMuseGGUF(reference: model)
        let url = root.appending(component: "model.gguf")
        let fields = try metadata(root)
        let wrong: [String: GGUFValue] = [
            "muse-glimmer.attention.sliding_window": .uint(32),
            "muse-glimmer.attention.sliding_window_pattern": .array(Array(repeating: .bool(true), count: 4)),
            "muse-glimmer.rope.freq_base_swa": .float(50),
            "tokenizer.ggml.merges": .array([.string("x y")]),
            "tokenizer.ggml.pre": .string("qwen2"),
            "tokenizer.ggml.eot_token_id": .uint(9),
            "tokenizer.chat_template": .string("unrelated"),
        ]
        for (key, bad) in wrong {
            var broken = fields
            broken[key] = bad
            try write(url, fields: broken, tensors: tensors)
            try reject(url, reason: key)
        }
        for name in ["blk.1.attn_q_norm.weight", "blk.2.ffn_up.weight"] {
            try write(url, fields: fields, tensors: tensors.filter { $0.name != name })
            try reject(url, reason: "missing")
        }
        let extra = GGUFImportTests.Tensor(name: "blk.4.attn_norm.weight", type: .f32, dims: [1], bytes: [0, 0, 0, 0])
        try write(url, fields: fields, tensors: tensors + [extra])
        try reject(url, reason: extra.name)
        try write(url, fields: fields, tensors: tensors)
        let generation = root.appending(component: "generation_config.json")
        for invalid in ["true", "-1", "256", "1.5"] {
            let bad = Self.generation.replacingOccurrences(of: "[2,3]", with: "[2,\(invalid)]")
            try Data(bad.utf8).write(to: generation)
            try reject(url, reason: "eot_token_id")
        }
        try FileManager.default.removeItem(at: generation)
        try reject(url, reason: "generation_config.json")
    }

    private func reject(_ url: URL, reason: String) throws {
        do {
            let unexpected = try GGUFServeCheckpoint.stageIfNeeded(url.path)
            unexpected?.remove()
            Issue.record("Invalid Glimmer checkpoint accepted for \(reason)")
        } catch BasaltError.modelConfigurationInvalid(_, let message) {
            #expect(message.contains(reason))
        } catch BasaltError.weightsCorrupted(_, let message) {
            #expect(message.contains(reason))
        }
    }
}

extension W59GlimmerServeTests {
    @Test(arguments: [128, 384])
    func rejectsPartialQ4KRowsEvenWhenTotalBlockCountIsIntegral(_ width: Int) throws {
        let root = try BlockFP8TestFixtures.makeTempDirectory("glimmer-partial-block")
        defer { try? FileManager.default.removeItem(at: root) }
        try writeTemplate(root, intermediateSize: width)
        let url = root.appending(component: "model.gguf")
        var fields = try metadata(root)
        fields["muse-glimmer.feed_forward_length"] = .uint(UInt64(width))
        let block = GGMLType.q4K.block
        let down = GGUFImportTests.Tensor(
            name: "blk.0.ffn_down.weight", type: .q4K, dims: [width, 256],
            bytes: Array(repeating: 0, count: width * 256 / block.elements * block.bytes))
        try write(url, fields: fields, tensors: [down])
        try reject(url, reason: "shape for \(down.name)")
    }

    @Test
    func respectsExplicitGlimmerDraftAndOptIn() throws {
        let root = try BlockFP8TestFixtures.makeTempDirectory("glimmer-explicit")
        defer { try? FileManager.default.removeItem(at: root) }
        try writeTemplate(root)
        let url = root.appending(component: "model.gguf")
        let model = try #require(try TinyModel.make(.museGlimmer30BScale) as? MuseGlimmerTextModel)
        let (tensors, _) = try GGUFGlimmerTestHelpers.buildQuantizedMuseGGUF(reference: model)
        try write(url, fields: metadata(root), tensors: tensors)
        try Data().write(to: root.appending(component: "dflash-model.gguf"))
        for options in [[], ["--experimental-dflash", "--dflash-pack", "chosen"], ["--experimental-dflash", "--mtp-model", "other"]] {
            var command = try ServeCommand.parse([url.path] + options)
            let checkpoint = try #require(try command.prepareGGUF(url.path))
            defer { checkpoint.remove() }
            #expect(command.experimental.dflashPack == (options.contains("--dflash-pack") ? "chosen" : nil))
            #expect(command.speculative.mtpModel == (options.contains("--mtp-model") ? "other" : nil))
        }
        let link = root.appending(component: "dflash-model.gguf")
        try FileManager.default.removeItem(at: link)
        let external = try BlockFP8TestFixtures.makeTempDirectory("glimmer-external")
        defer { try? FileManager.default.removeItem(at: external) }
        let foreign = external.appending(component: "untrusted.gguf")
        try Data().write(to: foreign)
        try FileManager.default.createSymbolicLink(at: link, withDestinationURL: foreign)
        var command = try ServeCommand.parse([root.path, "--experimental-dflash"])
        let checkpoint = try #require(try command.prepareGGUF(root.path))
        defer { checkpoint.remove() }
        #expect(command.experimental.dflashPack == nil)
    }
}
