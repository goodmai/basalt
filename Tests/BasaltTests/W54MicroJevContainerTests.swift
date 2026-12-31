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

extension W54MicroJevContainerTests {
    @Test("Verified live swaps load every shard and composition refuses a partial input before publication")
    func nestedLiveShards() async throws {
        let root = try W49CaleFixture.makeTempDir(tag: "live-shards")
        defer { try? FileManager.default.removeItem(at: root) }
        try writeCartridge(root)
        try nestCartridges(root)
        let pack = try #require(try CaleNativeLoader.cartridgePack(at: root))
        let entry = try #require(pack.catalog.entry(forAlias: "jev"))
        let first = try pack.catalog.verifyCartridgeFile(forAlias: entry.alias, under: root)
        #expect(throws: BasaltError.self) { try CaleNativeLoader.cartridgeLayout(for: first, under: root) }
        let layout = try #require(try CaleNativeLoader.cartridgeLayout(for: first, under: root, entry: entry))
        let payload = try CaleNativeLoader.loadBucketedLayers(from: first.deletingLastPathComponent(), layout: layout, scope: .cartridge)
        defer { payload.close() }
        #expect(payload.bucketedLayers.keys.sorted() == [0, 1, 2, 3])
        #expect(layout.manifest.microJev != nil)
        let manager = try CaleCartridgeManager(catalog: pack.catalog, cartridgeRoot: root)
        let output = root.appending(component: "result")
        do {
            _ = try await manager.compose(
                lhsAlias: entry.alias, rhsAlias: "a_sibling", operation: .add, outputDirectory: output, allowedRoots: [root]
            )
            Issue.record("Partial cartridge composition succeeded")
        } catch {
            guard case .modelConfigurationInvalid(_, let reason) = error else { throw error }
            #expect(reason.contains("single cartridge shard"))
        }
        #expect(!FileManager.default.fileExists(atPath: output.path))
    }
}

extension W54MicroJevContainerTests {
    private func pins(_ root: URL) throws -> Data {
        let paths = try FileManager.default.subpathsOfDirectory(atPath: root.path)
        var lines = ""
        for path in paths.sorted() where path.hasSuffix(".json") || path.hasSuffix(".safetensors") {
            let bytes = try Data(contentsOf: root.appending(path: path))
            lines += CanonicalManifestDigest.sha256Hex(of: bytes) + "  " + path + "\n"
        }
        let data = Data(lines.utf8)
        try data.write(to: root.appending(component: "SHA256SUMS"))
        return data
    }

    private func nestCartridges(_ root: URL) throws {
        let manager = FileManager.default
        let flat = root.appending(component: "cartridge_meta.json")
        let bytes = try Data(contentsOf: flat)
        let object = try #require(try JSONSerialization.jsonObject(with: bytes) as? [String: Any])
        let shards = try #require(object["moe_shards"] as? [String])
        try #require(shards.count == 2)
        var cartridges = [String: [String: String]]()
        let mask = String(repeating: "a", count: 64)
        for alias in ["a_sibling", "jev", "z_missing"] {
            let kind = alias == "jev" ? "micro_jev" : "specialist"
            cartridges[alias] = ["alias": alias, "kind": kind, "mask_sha256": mask]
            guard alias != "z_missing" else { continue }
            let folder = root.appending(path: "cartridges/\(alias)")
            try manager.createDirectory(at: folder, withIntermediateDirectories: true)
            var meta = object
            meta["kind"] = kind
            meta["alias"] = alias
            meta["budget"] = ["mask_sha256": mask]
            if alias != "jev" { meta.removeValue(forKey: "jev") }
            let nested = try JSONSerialization.data(withJSONObject: meta, options: [.sortedKeys])
            try nested.write(to: folder.appending(component: "cartridge_meta.json"))
            for file in shards {
                try manager.copyItem(at: root.appending(component: file), to: folder.appending(component: file))
            }
        }
        for file in shards { try manager.removeItem(at: root.appending(component: file)) }
        try manager.removeItem(at: flat)
        let index: [String: Any] = [
            "format": "cale_cartridge_pack_mlx_v1", "hf_repo_id": "local/test", "cartridges": cartridges,
        ]
        let data = try JSONSerialization.data(withJSONObject: index, options: [.sortedKeys])
        try data.write(to: root.appending(component: "cartridges_manifest.json"))
        _ = try pins(root)
    }
}

extension W54MicroJevContainerTests {
    @Test("Partial v1 checkout preserves explicitly selected Micro-Jev, shared PLE and both MoE shards")
    func selectedCartridge() async throws {
        let root = try W49CaleFixture.makeTempDir(tag: "nested")
        defer { try? FileManager.default.removeItem(at: root) }
        try writeCartridge(root)
        try writeDonor(root)
        let reference = try Qwen4ExpModel.loadCale(from: root)
        defer { reference.payload.close() }
        reference.model.train(false)
        let input = [Int32(2), 1, 0]
        let expected = reference.model(MLXArray(input).reshaped(1, -1), cache: nil)[0, -1].asType(.float32).asArray(Float.self)
        try nestCartridges(root)
        let pack = try #require(try CaleNativeLoader.cartridgePack(at: root))
        #expect(pack.catalog.cartridges.map(\.alias) == ["a_sibling", "jev"])
        #expect(pack.catalog.defaultAlias == "a_sibling")
        let catalog = try CaleCartridgeCatalog.parse(manifestData: pack.catalog.encodeCanonical())
        #expect(catalog == pack.catalog)
        let object = try #require(try JSONSerialization.jsonObject(with: catalog.encodeCanonical()) as? [String: Any])
        let entries = try #require(object["cartridges"] as? [[String: Any]])
        let shards = try #require(entries.first?["packed_shards"] as? [[String: Any]])
        try #require(shards.count == 2)
        #expect(Set(shards[0].keys) == ["relative_path", "size_bytes", "sha256"])
        let parsed = try CaleNativeLoader.inspectLayout(at: root)
        #expect(parsed.manifest.microJev == nil)
        #expect(parsed.weightFileURLs.count == 2)
        #expect(throws: BasaltError.self) { try CaleNativeLoader.inspectPack(pack, initialAlias: "z_missing") }
        let chosen = try CaleNativeLoader.inspectPack(pack, initialAlias: "jev")
        let spec = try #require(chosen.layout.manifest.microJev)
        let result = try await CaleNativeLoader.loadCheckpointContainer(from: root, initialAlias: "jev")
        let container = try #require(result)
        let actual = try await MLXInferenceEngine.labRun(container) { context in
            let model = try #require(context.model as? Qwen4ExpModel)
            #expect(model.activeMicroJev == spec)
            #expect(model.attachedCaleLayerIndices == [0, 1, 2, 3])
            #expect(NGramRowStore.attachedTable(model) != nil)
            #expect(context.tokenizer.encode(text: "ab", addSpecialTokens: false) == [2])
            return model(MLXArray(input).reshaped(1, -1), cache: nil)[0, -1].asType(.float32).asArray(Float.self)
        }
        try #require(expected.count == 256 && actual.count == expected.count)
        #expect(zip(expected, actual).allSatisfy { abs($0 - $1) < 1e-5 })
    }

    @Test("The second expert shard, selected metadata and shared PLE remain bound to the index")
    func modifiedPack() throws {
        let root = try W49CaleFixture.makeTempDir(tag: "nested-changed")
        defer { try? FileManager.default.removeItem(at: root) }
        try writeCartridge(root)
        try nestCartridges(root)
        let index = try #require(try CaleNativeLoader.cartridgePack(at: root))
        let files = try #require(index.catalog.entry(forAlias: "jev")?.packedShards)
        try #require(files.count == 2)
        let second = root.appending(path: files[1].relativePath)
        let original = try Data(contentsOf: second)
        var changed = original
        try #require(!changed.isEmpty)
        changed[changed.endIndex - 1] ^= 1
        try changed.write(to: second)
        #expect(throws: BasaltError.self) { try CaleNativeLoader.inspectPack(index, initialAlias: "jev") }
        try original.write(to: second)
        let metadata = root.appending(path: "cartridges/jev/cartridge_meta.json")
        let saved = try Data(contentsOf: metadata)
        try (saved + Data(" ".utf8)).write(to: metadata)
        #expect(throws: BasaltError.self) { try CaleNativeLoader.inspectPack(index, initialAlias: "jev") }
        try saved.write(to: metadata)
        _ = try CaleNativeLoader.inspectPack(index, initialAlias: "jev")
        try FileManager.default.removeItem(at: root.appending(component: "ple-store.json"))
        #expect(throws: BasaltError.self) { try CaleNativeLoader.inspectPack(index, initialAlias: "jev") }
    }

    @Test("Invalid digest paths, duplicates and cartridge directory symlinks are rejected")
    func invalidPackFiles() throws {
        let root = try W49CaleFixture.makeTempDir(tag: "nested-pins")
        defer { try? FileManager.default.removeItem(at: root) }
        try writeCartridge(root)
        try nestCartridges(root)
        let sums = root.appending(component: "SHA256SUMS")
        let original = try Data(contentsOf: sums)
        let escape = String(repeating: "a", count: 64) + "  ../outside\n"
        for extra in [original, Data(escape.utf8)] {
            try (original + extra).write(to: sums)
            #expect(throws: BasaltError.self) { try CaleNativeLoader.cartridgePack(at: root) }
        }
        try original.write(to: sums)
        let alias = root.appending(path: "cartridges/jev")
        let other = root.appending(component: "outside")
        try FileManager.default.moveItem(at: alias, to: other)
        try FileManager.default.createSymbolicLink(at: alias, withDestinationURL: other)
        #expect(throws: BasaltError.self) { try CaleNativeLoader.cartridgePack(at: root) }
    }
}
