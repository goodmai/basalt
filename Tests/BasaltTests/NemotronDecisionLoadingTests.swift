import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import Testing
@testable import BasaltInference

@Suite("Nemotron Decision strict H1/H2 loading, containment, and config validation (#1685)")
struct NemotronDecisionLoadingTests {
    private static let quantizedPath = "model.layers.0.mlp.down_proj"

    @Test("Valid PV-MACaQ 4-bit bundle loads through NemotronDecisionEngine with verify .all and produces finite decisions")
    func loadsValidPVMACaQBundle() async throws {
        let dir = try Self.makeBundle(quantizeDownProj: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let engine = try await NemotronDecisionEngine(directory: dir)
        let req = SystemOneRequest(
            state: "a b",
            questions: ["ok": SystemOneQuestion(type: .noul, instructions: "a")]
        )
        let resp = try await engine.decide(req)
        #expect(resp.answers["ok"]?.noul != nil)
    }

    @Test("PV-MACaQ bundle fails closed on missing .pre_scale, missing .weight, wrong shape, and missing manifest")
    func rejectsBrokenPVMACaQBundles() async throws {
        let missingPreScale = try Self.makeBundle(quantizeDownProj: true, omitKey: "\(Self.quantizedPath).pre_scale")
        defer { try? FileManager.default.removeItem(at: missingPreScale) }
        await Self.expectWeightsCorrupted(at: missingPreScale)

        let missingWeight = try Self.makeBundle(quantizeDownProj: true, omitKey: "\(Self.quantizedPath).weight")
        defer { try? FileManager.default.removeItem(at: missingWeight) }
        await Self.expectWeightsCorrupted(at: missingWeight)

        let wrongShape = try Self.makeBundle(quantizeDownProj: true, corruptWeightShape: true)
        defer { try? FileManager.default.removeItem(at: wrongShape) }
        await Self.expectWeightsCorrupted(at: wrongShape)

        let missingManifest = try Self.makeBundle(quantizeDownProj: true, includeManifest: false)
        defer { try? FileManager.default.removeItem(at: missingManifest) }
        await Self.expectWeightsCorrupted(at: missingManifest)
    }

    @Test("Malformed index, path traversal, escaping symlink, shard key mismatch, and duplicate keys fail closed while HF blob symlinks load")
    func validatesIndexContainmentAndShards() throws {
        let malformedDir = try Self.makeBundle(quantizeDownProj: false)
        defer { try? FileManager.default.removeItem(at: malformedDir) }
        try Data("{broken".utf8).write(to: malformedDir.appending(component: "model.safetensors.index.json"))
        #expect(throws: BasaltError.self) { _ = try NemotronDecisionEngine.loadSafetensors(in: malformedDir) }

        let traversalDir = try Self.makeIndexedBundle(shardNames: ["../escape.safetensors"])
        defer { try? FileManager.default.removeItem(at: traversalDir) }
        #expect(throws: BasaltError.self) { _ = try NemotronDecisionEngine.loadSafetensors(in: traversalDir) }

        let escapeDir = try Self.makeSymlinkBundle(hubBlob: false)
        defer { try? FileManager.default.removeItem(at: escapeDir.root) }
        #expect(throws: BasaltError.self) { _ = try NemotronDecisionEngine.loadSafetensors(in: escapeDir.snapshot) }

        let hubDir = try Self.makeSymlinkBundle(hubBlob: true)
        defer { try? FileManager.default.removeItem(at: hubDir.root) }
        let hubLoaded = try NemotronDecisionEngine.loadSafetensors(in: hubDir.snapshot)
        #expect(!hubLoaded.weights.isEmpty)
        try JSONSerialization.data(withJSONObject: ["weight_map": ["w": "model.safetensors"]])
            .write(to: hubDir.snapshot.appending(component: "model.safetensors.index.json"))
        let hubIndexedLoaded = try NemotronDecisionEngine.loadSafetensors(in: hubDir.snapshot)
        #expect(hubIndexedLoaded.weights["w"] != nil)

        let dupIndexDir = try Self.makeDuplicateShardBundle()
        defer { try? FileManager.default.removeItem(at: dupIndexDir) }
        try Data(#"{"weight_map":{"dup":"shard-1.safetensors","dup":"shard-2.safetensors"}}"#.utf8)
            .write(to: dupIndexDir.appending(component: "model.safetensors.index.json"))
        #expect(throws: BasaltError.self) { _ = try NemotronDecisionEngine.loadSafetensors(in: dupIndexDir) }

        let mismatchDir = try Self.makeIndexedMismatchBundle()
        defer { try? FileManager.default.removeItem(at: mismatchDir) }
        #expect(throws: BasaltError.self) { _ = try NemotronDecisionEngine.loadSafetensors(in: mismatchDir) }

        let dupDir = try Self.makeDuplicateShardBundle()
        defer { try? FileManager.default.removeItem(at: dupDir) }
        #expect(throws: BasaltError.self) { _ = try NemotronDecisionEngine.loadSafetensors(in: dupDir) }
    }

    @Test("Duplicate label IDs, invalid manifest types, escaping decision.json, and unsafe config bounds fail closed")
    func rejectsDuplicateLabelsBadManifestAndUnsafeConfig() throws {
        let tokenizer = ByteTokenizer()
        let q = SystemOneQuestion(type: .noul, instructions: "ok?")
        let dupIDs = NemotronDecisionManifest(labels: [.noul: [.id(10), .id(10)]])
        #expect(throws: BasaltError.self) {
            _ = try NemotronDecisionEngine.resolveLabelIDs(question: q, manifest: dupIDs, tokenizer: tokenizer, vocabSize: 256, modelID: "m")
        }
        let aTok = try #require(tokenizer.encode(text: "a", addSpecialTokens: false).first)
        let dupAlias = NemotronDecisionManifest(labels: [.noul: [.id(aTok), .text("a")]])
        #expect(throws: BasaltError.self) {
            _ = try NemotronDecisionEngine.resolveLabelIDs(question: q, manifest: dupAlias, tokenizer: tokenizer, vocabSize: 256, modelID: "m")
        }
        #expect(throws: BasaltError.self) {
            _ = try NemotronDecisionManifest.decode(from: Data(#"{"temperature":"hot"}"#.utf8), path: "decision.json")
        }
        #expect(throws: BasaltError.self) {
            _ = try NemotronDecisionManifest.decode(from: Data(#"{"layout":"bogus"}"#.utf8), path: "decision.json")
        }
        let escape = try Self.makeEscapingDecisionSymlink()
        defer { try? FileManager.default.removeItem(at: escape.root) }
        #expect(throws: BasaltError.self) { _ = try NemotronDecisionManifest.load(from: escape.dir) }

        var badLayers = TinyModel.nemotronDecisionConfig
        badLayers.hiddenLayers = 999
        #expect(throws: BasaltError.self) { try badLayers.validate(path: "config.json") }
        var badVocab = TinyModel.nemotronDecisionConfig
        badVocab.vocabSize = 10_000_000
        #expect(throws: BasaltError.self) { try badVocab.validate(path: "config.json") }
        var badTheta = TinyModel.nemotronDecisionConfig
        badTheta.ropeParameters = NemotronRopeParameters(ropeTheta: -1.0)
        #expect(throws: BasaltError.self) { try badTheta.validate(path: "config.json") }
        var badMax = TinyModel.nemotronDecisionConfig
        badMax.modelMaxLength = 0
        #expect(throws: BasaltError.self) { try badMax.validate(path: "config.json") }
    }
}

extension NemotronDecisionLoadingTests {
    private static func expectWeightsCorrupted(at dir: URL) async {
        do {
            _ = try await NemotronDecisionEngine(directory: dir)
            Issue.record("Expected weightsCorrupted error for \(dir.lastPathComponent)")
        } catch let error {
            if case .weightsCorrupted = error {
                return
            }
            Issue.record("Expected weightsCorrupted, got \(error)")
        }
    }

    private static func writeTokenizerAndManifest(to dir: URL) throws {
        try Data(#"{"tokenizer_class":"LlamaTokenizerFast","legacy":false}"#.utf8)
            .write(to: dir.appending(component: "tokenizer_config.json"))
        try Data(#"{"model":{"type":"BPE","vocab":{"<unk>":0,"a":1,"b":2," ":3},"merges":[],"unk_token":"<unk>"},"added_tokens":[]}"#.utf8)
            .write(to: dir.appending(component: "tokenizer.json"))
        try Data(#"{"labels":{"noul":[1,2]}}"#.utf8)
            .write(to: dir.appending(component: "decision.json"))
        let template = """
        {%- if decision_part != 'question' -%}
        {{- 'SYS\\n<|im_start|>user\\n' -}}
        {%- endif -%}
        {{- decision_content -}}
        {%- if decision_part != 'state' -%}
        {{- '<|im_end|>\\n<|im_start|>assistant\\n<think></think><SPECIAL_100>' -}}
        {%- endif -%}
        """
        try Data(template.utf8)
            .write(to: dir.appending(component: "decision_template.jinja"))
    }

    private static func makeBundle(
        quantizeDownProj: Bool,
        includeManifest: Bool = true,
        omitKey: String? = nil,
        corruptWeightShape: Bool = false
    ) throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appending(component: "nd-h1-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let model = try TinyModel.makeNemotronDecision()
        var weights = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        var cfgObj = try #require(JSONSerialization.jsonObject(with: JSONEncoder().encode(model.config)) as? [String: Any])
        if quantizeDownProj {
            let removed = weights.removeValue(forKey: "\(quantizedPath).weight")
            let dense = try #require(removed)
            let (wq, scales, biases) = MLX.quantized(dense, groupSize: 64, bits: 4, mode: .affine)
            weights["\(quantizedPath).weight"] = corruptWeightShape ? wq[0 ..< 32] : wq
            weights["\(quantizedPath).scales"] = scales.asType(.bfloat16)
            weights["\(quantizedPath).biases"] = try #require(biases).asType(.bfloat16)
            weights["\(quantizedPath).pre_scale"] = MLXArray.ones([dense.dim(1)], dtype: .bfloat16)
            if includeManifest {
                cfgObj["macaq_quantization"] = [
                    "version": 1,
                    "alpha": 0.5,
                    "modules": [
                        quantizedPath: [
                            "bits": 4,
                            "group_size": 64,
                            "mode": "affine",
                            "hadamard_block": 64,
                            "scale_dtype": "bfloat16",
                        ]
                    ],
                ]
            }
        }
        if let omitKey { weights.removeValue(forKey: omitKey) }
        try JSONSerialization.data(withJSONObject: cfgObj).write(to: dir.appending(component: "config.json"))
        try save(arrays: weights, url: dir.appending(component: "model.safetensors"))
        try writeTokenizerAndManifest(to: dir)
        return dir
    }

    private static func makeIndexedBundle(shardNames: [String]) throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appending(component: "nd-idx-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let map = ["a": shardNames[0]]
        try JSONSerialization.data(withJSONObject: ["weight_map": map])
            .write(to: dir.appending(component: "model.safetensors.index.json"))
        return dir
    }

    private static func makeSymlinkBundle(hubBlob: Bool) throws -> (root: URL, snapshot: URL) {
        let root = FileManager.default.temporaryDirectory.appending(component: "nd-sym-\(UUID().uuidString)")
        let fm = FileManager.default
        let target: URL
        let snapshot: URL
        if hubBlob {
            let blobs = root.appending(component: "blobs")
            snapshot = root.appending(components: "snapshots", "rev1")
            try fm.createDirectory(at: blobs, withIntermediateDirectories: true)
            try fm.createDirectory(at: snapshot, withIntermediateDirectories: true)
            let staged = blobs.appending(component: "abc123.safetensors")
            target = blobs.appending(component: "abc123")
            try save(arrays: ["w": MLXArray.zeros([2, 2])], url: staged)
            try fm.moveItem(at: staged, to: target)
            try fm.createSymbolicLink(atPath: snapshot.appending(component: "model.safetensors").path, withDestinationPath: "../../blobs/abc123")
        } else {
            snapshot = root.appending(component: "bundle")
            try fm.createDirectory(at: snapshot, withIntermediateDirectories: true)
            target = root.appending(component: "outside.safetensors")
            try save(arrays: ["w": MLXArray.zeros([2, 2])], url: target)
            try fm.createSymbolicLink(atPath: snapshot.appending(component: "model.safetensors").path, withDestinationPath: "../outside.safetensors")
        }
        return (root, snapshot)
    }

    private static func makeIndexedMismatchBundle() throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appending(component: "nd-mis-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try save(arrays: ["a": MLXArray.zeros([2]), "extra": MLXArray.zeros([2])], url: dir.appending(component: "model-00001.safetensors"))
        try JSONSerialization.data(withJSONObject: ["weight_map": ["a": "model-00001.safetensors"]])
            .write(to: dir.appending(component: "model.safetensors.index.json"))
        return dir
    }

    private static func makeDuplicateShardBundle() throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appending(component: "nd-dup-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try save(arrays: ["dup": MLXArray.zeros([2])], url: dir.appending(component: "shard-1.safetensors"))
        try save(arrays: ["dup": MLXArray.ones([2])], url: dir.appending(component: "shard-2.safetensors"))
        return dir
    }

    private static func makeEscapingDecisionSymlink() throws -> (root: URL, dir: URL) {
        let root = FileManager.default.temporaryDirectory.appending(component: "nd-dec-\(UUID().uuidString)")
        let dir = root.appending(component: "bundle")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let outside = root.appending(component: "outside.json")
        try Data("{}".utf8).write(to: outside)
        try FileManager.default.createSymbolicLink(atPath: dir.appending(component: "decision.json").path, withDestinationPath: "../outside.json")
        return (root, dir)
    }
}
