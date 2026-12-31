import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Serve individual GGUF exports (#1779)", .serialized)
struct W39GGUFServeTests {
    private func export(_ preset: GGUFKQuantPreset, source: URL, root: URL) async throws -> URL {
        let directory = root.appending(component: "export")
        let request = ModelConversionRequest(
            source: source.path, outputId: "local/test-file", target: .ggufKQuant(preset), recipe: "rtn")
        _ = try await UniversalModelConverter.convertToDirectory(request: request, sourceURL: source, outputURL: directory) { _ in }
        return directory.appending(component: "model.gguf")
    }

    @Test(arguments: [GGUFKQuantPreset.q4_k_m, .q8_0, .iq4_xs])
    func compressedBytesAndCleanup(_ preset: GGUFKQuantPreset) async throws {
        let root = try BlockFP8TestFixtures.makeTempDirectory("gguf-file")
        defer { try? FileManager.default.removeItem(at: root) }
        let source = root.appending(component: "src")
        try Wave26GGUFKQuantFixtures.writeTinyDenseCheckpoint(at: source)
        let url = try await export(preset, source: source, root: root)
        let sibling = url.deletingLastPathComponent().appending(component: "unrelated")
        try Data([8, 1]).write(to: sibling)
        let stage = try #require(try GGUFServeCheckpoint.stageIfNeeded(url.path))
        defer { stage.remove() }
        let file = try GGUFFile(url: url)
        let q = try #require(file.tensor("blk.0.attn_q.weight"))
        let path = "model.layers.0.self_attn.q_proj"
        let entry = try #require(GGUFNativeLoader.entries(in: stage.directory)?[path])
        #expect(entry.type == q.type.name)
        let shard = try #require(try SafetensorsIndexResolver.resolve(in: stage.directory).shardURLs.first)
        let arrays = try loadArrays(url: shard)
        let bytes = try #require(arrays[path + ".weight"])
        #expect(bytes.dtype == .uint8)
        #expect(Data(bytes.asArray(UInt8.self)) == file.payload(q))
        #expect(!FileManager.default.fileExists(atPath: stage.directory.appending(component: "unrelated").path))
        #expect(!FileManager.default.fileExists(atPath: stage.directory.appending(component: "model.gguf").path))
        stage.remove()
        #expect(!FileManager.default.fileExists(atPath: stage.directory.path))
        #expect(try Data(contentsOf: sibling) == Data([8, 1]))
        #expect(FileManager.default.fileExists(atPath: url.path))
    }

    @Test
    func qwen3FileLoadsNativeLayers() async throws {
        let root = try BlockFP8TestFixtures.makeTempDirectory("gguf-qwen3")
        defer { try? FileManager.default.removeItem(at: root) }
        let source = try PackedCheckpointFixtures.source(.qwen3Small, under: root)
        try Qwen4MoeWave12Fixtures.writeMinimalTokenizer(to: source)
        let config = source.appending(component: "config.json")
        var fields = try #require(try JSONSerialization.jsonObject(with: Data(contentsOf: config)) as? [String: Any])
        fields["max_position_embeddings"] = 512
        try JSONSerialization.data(withJSONObject: fields).write(to: config)
        let url = try await export(.q8_0, source: source, root: root)
        let file = try GGUFFile(url: url)
        let q = try #require(file.tensor("blk.0.attn_q.weight"))
        let stage = try #require(try GGUFServeCheckpoint.stageIfNeeded(url.path))
        defer { stage.remove() }
        let model = try TinyModel.make(.qwen3Small)
        let layout = GGUFQwen3Layout()
        var dense: [String: MLXArray] = [:]
        var packed: [String: MLXArray] = [:]
        for tensor in file.tensors {
            let plan = try #require(layout.plan(tensor))
            let tensorValues = MLXArray(file.floats(tensor), Array(tensor.dims.reversed()))
            dense[plan.target] = tensorValues.asType(.bfloat16)
            if tensor.type == .q8_0 { packed[plan.target] = tensorValues }
        }
        try model.update(parameters: ModuleParameters.unflattened(dense), verify: [.all])
        try W39DenseAccumulation.install(packed, in: model)
        try model.prepare()
        let prompt: [Int32] = [3, 7, 11, 15, 19, 23, 27, 31]
        let reference = try BlockFP8TestFixtures.runPrefillAndDecode(model: model, prompt: prompt, decodeSteps: 3)
        let engine = MLXInferenceEngine(EngineConfiguration(wiresWorkingSet: false))
        let container = try await engine.loadContainer(from: stage.directory)
        try await container.perform { context in
            let leaves = context.model.leafModules().flattened()
            let layer = try #require(leaves.first { $0.0 == "model.layers.0.self_attn.q_proj" }?.1 as? GGUFLinear)
            #expect(Data(layer.weight.asArray(UInt8.self)) == file.payload(q))
            let run = try BlockFP8TestFixtures.runPrefillAndDecode(model: context.model, prompt: prompt, decodeSteps: 3)
            #expect(run.greedyTokens == reference.greedyTokens)
            let prefillMaxDiff = try BlockFP8TestFixtures.maxAbsDiff(run.prefillFlat, reference.prefillFlat)
            #expect(prefillMaxDiff < 0.05)
            let decodeMaxDiff = try BlockFP8TestFixtures.maxDecodeDiff(run.decodeFlats, reference.decodeFlats)
            #expect(decodeMaxDiff < 0.05)
        }
    }

    @Test
    func rejectsMissingMismatchedAndEscapingTemplate() async throws {
        let root = try BlockFP8TestFixtures.makeTempDirectory("gguf-bind")
        defer { try? FileManager.default.removeItem(at: root) }
        let source = root.appending(component: "src")
        try Wave26GGUFKQuantFixtures.writeTinyDenseCheckpoint(at: source)
        let url = try await export(.q8_0, source: source, root: root)
        let template = url.deletingLastPathComponent()
        let tokenizer = template.appending(component: "tokenizer.json")
        let staged = try #require(try GGUFServeCheckpoint.stageIfNeeded(template.path))
        defer { staged.remove() }
        #expect(GGUFNativeLoader.entries(in: staged.directory)?["model.layers.0.self_attn.q_proj"] != nil)
        #expect(try GGUFServeCheckpoint.stageIfNeeded("org/model") == nil)
        let changed = try String(contentsOf: tokenizer, encoding: .utf8).replacingOccurrences(of: "a b", with: "a c")
        try Data(changed.utf8).write(to: tokenizer)
        #expect(throws: BasaltError.self) { _ = try GGUFServeCheckpoint.stageIfNeeded(template.path) }
        #expect(throws: BasaltError.self) { _ = try GGUFServeCheckpoint.stageIfNeeded(url.path) }
        try FileManager.default.removeItem(at: tokenizer)
        #expect(throws: BasaltError.self) { _ = try GGUFServeCheckpoint.stageIfNeeded(url.path) }
        try FileManager.default.createSymbolicLink(at: tokenizer, withDestinationURL: source.appending(component: "tokenizer.json"))
        #expect(throws: BasaltError.self) { _ = try GGUFServeCheckpoint.stageIfNeeded(url.path) }
    }

    @Test
    func directoryFollowsContainedHubBlobs() async throws {
        let root = try BlockFP8TestFixtures.makeTempDirectory("hub-gguf")
        defer { try? FileManager.default.removeItem(at: root) }
        let source = root.appending(component: "src")
        try Wave26GGUFKQuantFixtures.writeTinyDenseCheckpoint(at: source)
        let url = try await export(.q4_k_m, source: source, root: root)
        let snapshot = root.appending(path: "models--local--test/snapshots/abc")
        let blobs = root.appending(path: "models--local--test/blobs")
        let files = FileManager.default
        try files.createDirectory(at: snapshot, withIntermediateDirectories: true)
        try files.createDirectory(at: blobs, withIntermediateDirectories: true)
        for name in ["model.gguf", "config.json", "tokenizer.json"] {
            let item = blobs.appending(component: name)
            try files.moveItem(at: url.deletingLastPathComponent().appending(component: name), to: item)
            try files.createSymbolicLink(at: snapshot.appending(component: name), withDestinationURL: item)
        }
        let stage = try #require(try GGUFServeCheckpoint.stageIfNeeded(snapshot.path))
        defer { stage.remove() }
        #expect(GGUFNativeLoader.entries(in: stage.directory)?["model.layers.0.self_attn.q_proj"] != nil)
    }
}
