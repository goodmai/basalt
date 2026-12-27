import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@Suite("Muse Glimmer DFlash-2 working set and loaded weights (#1780)", .serialized)
struct GlimmerDraftAdmissionTests {
    private func targetDirectory() throws -> URL {
        let raw = FileManager.default.temporaryDirectory.appending(component: UUID().uuidString)
        try FileManager.default.createDirectory(at: raw, withIntermediateDirectories: true)
        let root = HubPathContainment.canonicalPath(raw.path).map { URL(fileURLWithPath: $0) } ?? raw
        let config = ["model_type": MuseGlimmerTextModel.modelType]
        try JSONSerialization.data(withJSONObject: config).write(to: root.appending(component: "config.json"))
        let model = try TinyModel.make(.museGlimmerText)
        try save(arrays: Dictionary(uniqueKeysWithValues: model.parameters().flattened()), url: root.appending(component: "model.safetensors"))
        return root
    }

    private func plan(_ directory: URL, spec: EngineConfiguration, bytes: Int64 = 1 << 30) async -> MTPAssistantPlan {
        await MLXInferenceEngine(spec).mtpAssistantPlan(
            target: directory, source: directory, modelPath: directory.path, root: directory, workingSet: ByteCount(bytes))
    }

    @Test func explicitGGUFAccountsForAffinePackingAndRejectsOneByteShort() async throws {
        let root = try targetDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let url = root.appending(component: "custom.gguf")
        _ = try GlimmerDFlashFixtures.writeTinyGGUFDraft(to: url)
        var spec = EngineConfiguration(mtp: true)
        spec.dflashPackPath = url.path
        let admitted = await plan(root, spec: spec)
        let estimate = try #require(admitted.glimmer)
        #expect(!admitted.skipDrafterLoad)
        #expect(estimate.weights == ByteCount(60_032))
        #expect(estimate.cache == ByteCount(2064 * (8 * 2 * 32 + 2 * 64)))
        #expect(admitted.reserveBytes == estimate.weights + estimate.cache)
        #expect(MLXInferenceEngine.loadedDrafterBytes(drafts: true, admitted) == 60_032)
        #expect(MLXInferenceEngine.loadedDrafterBytes(drafts: false, admitted) == 0)
        let weights = root.appending(component: "model.safetensors")
        let bytes = try #require(try weights.resourceValues(forKeys: [.fileSizeKey]).fileSize)
        let required = Int64(bytes) + admitted.reserveBytes.rawValue + ModelFitAnalyzer.estimatedKVBytes(directory: root).rawValue
        let exact = await plan(root, spec: spec, bytes: required)
        let short = await plan(root, spec: spec, bytes: required - 1)
        #expect(exact == admitted)
        #expect(short.skipDrafterLoad && short.reserveBytes == .zero && short.glimmer == nil)
    }

    @Test func autoSelectionAndExplicitMLXUseThePlannedSource() async throws {
        let root = try targetDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let dir = root.appending(component: "dflash_draft")
        try GlimmerDFlashFixtures.writeTinyMLXDraft(to: dir)
        let spec = EngineConfiguration(mtp: true)
        let mlx = await plan(root, spec: spec)
        let estimate = try #require(mlx.glimmer)
        let weights = dir.appending(component: "model.safetensors")
        let size = try #require(try weights.resourceValues(forKeys: [.fileSizeKey]).fileSize)
        #expect(estimate.weights == ByteCount(Int64(size)))
        #expect(estimate.source == .mlx(dir, root: root))
        let gguf = root.appending(component: "dflash_q4_0.gguf")
        _ = try GlimmerDFlashFixtures.writeTinyGGUFDraft(to: gguf)
        let automatic = await plan(root, spec: spec)
        #expect(automatic.glimmer?.source == .gguf(gguf, root: root))
        var explicit = EngineConfiguration(mtp: true, mtpModel: dir.path)
        let named = await plan(root, spec: explicit)
        #expect(named.reserveBytes == mlx.reserveBytes)
        #expect(named.glimmer?.weights == estimate.weights)
        explicit.dflashPackPath = gguf.path
        let conflict = await plan(root, spec: explicit)
        #expect(conflict.skipDrafterLoad && conflict.glimmer == nil)
        let actual = try #require(try TinyModel.make(.museGlimmerText) as? MuseGlimmerTextModel)
        let attached = MLXInferenceEngine.attachMTPDrafter(
            context: GlimmerDFlashFixtures.makeContext(for: actual), directory: root, modelPath: "tiny",
            plan: mlx, spec: spec, logger: BasaltLogger(module: "GlimmerDraftAdmissionTests"))
        #expect(attached != nil)
        #expect(actual.dflashTapStyle == .output)
    }
}
