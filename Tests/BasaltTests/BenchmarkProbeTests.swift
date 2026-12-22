import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Benchmark evidence follows the loaded weights and admitted generation", .serialized, TrainingScratch())
struct BenchmarkProbeTests {
    private var request: GenerationRequest {
        var value = GenerationRequest(prompt: "ab", maxTokens: 2, temperature: 0, topP: 1)
            .withOrigin(BenchmarkScoring.origin)
        value.isServiceRequest = true
        value.enableThinking = false
        return value
    }

    private func snapshot() throws -> URL {
        let root = try TrainingScratch.make()
        let revision = String(repeating: "a", count: 40)
        let dir = root.appending(path: "models--org--tiny/snapshots/\(revision)/4bit")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let family = TinyModel.Family.qwen3Small
        let config = "{\"model_type\":\"qwen3\"," + family.config.dropFirst()
        try Data(config.utf8).write(to: dir.appending(component: "config.json"))
        try Qwen4MoeWave12Fixtures.writeMinimalTokenizer(to: dir)
        let model = try TinyModel.make(family)
        let tensors = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        try MLX.save(arrays: tensors, url: dir.appending(component: "model.safetensors"))
        return dir
    }

    @Test("The load path binds a checkpoint and unloading invalidates admission")
    func loadCheckpoint() async throws {
        let snapshot = try snapshot()
        let engine = MLXInferenceEngine()
        defer { await withTaskCancellationShield { await engine.unload() } }
        try await engine.load(modelPath: snapshot.path)
        let loaded = try await engine.benchmarkProbe(for: request)
        let record = try #require(loaded?.checkpoint)
        #expect(record.parent == "org/tiny" && record.variant == "4bit")
        #expect(record.modelRevision == String(repeating: "a", count: 40))
        await engine.unload()
        let stale = try await engine.benchmarkProbe(for: request)
        #expect(stale == nil)
    }

    @Test("A real TinyModel generation carries a probe only on admitted fresh requests")
    func generate() async throws {
        let engine = try await TinyModel.engine(promptCacheBytes: 0)
        defer { await withTaskCancellationShield { await engine.unload() } }
        let measured = try await engine.generate(request: request)
        let probe = try #require(measured.benchmarkProbe)
        #expect(probe.checkpoint == nil && probe.adapter == nil)
        #expect(probe.cachePolicy.hasPrefix("fresh:") && probe.parameters.count == 64)
        let other = try await engine.generate(request: request.withOrigin(.unspecified))
        #expect(other.benchmarkProbe == nil)
        var ordinary = request
        ordinary.isServiceRequest = false
        let ineligible = try await engine.generate(request: ordinary)
        #expect(ineligible.benchmarkProbe == nil)
    }

    @Test("Non-serialized request modifiers cannot reuse the scored workload")
    func unsupportedInputs() async throws {
        let engine = try await TinyModel.engine()
        defer { await withTaskCancellationShield { await engine.unload() } }
        var prefixed = request
        prefixed.assistantPrefix = "yes"
        var reserved = request
        reserved.isServiceRequest = false
        reserved = reserved.reservingThinking()
        reserved.isServiceRequest = true
        try #require(reserved.answerTokenLimit != nil)
        var ocr = request
        ocr.ocrMode = OCRMode(resolution: .tiny, grounding: false)
        var visual = request
        visual.imageTokenBudget = 32
        let cases = [
            prefixed, reserved, ocr, visual, request.withDKEOverlays(["a"]), request.withCacheKey("cache"),
            request.withRouting(sessionId: "session", budgetKey: nil), request.withAdapter("missing"),
        ]
        for value in cases {
            let probe = try await engine.benchmarkProbe(for: value)
            #expect(probe == nil)
        }
    }

    @Test("Request parameters and runtime choices affect the canonical fingerprint")
    func settings() async throws {
        var variants = [EngineConfiguration](repeating: .standard, count: 6)
        variants[1].disableMTP = true
        variants[2].speculativeLookup = true
        variants[3].kvZones = .standard
        variants[4].attentionBackend = .moba
        variants[5].kvZones = KVZones.standard.keepingMiddleFullPrecision()
        var hashes = Set<String>()
        for variant in variants {
            let engine = MLXInferenceEngine(variant)
            defer { await withTaskCancellationShield { await engine.unload() } }
            await engine.attach(try TinyModel.container())
            let first = try await engine.benchmarkProbe(for: request)
            let repeatProbe = try await engine.benchmarkProbe(for: request)
            let changed = try await engine.benchmarkProbe(for: request.withMaxTokens(3))
            let hash = try #require(first?.parameters)
            #expect(repeatProbe?.parameters == hash)
            let other = try #require(changed?.parameters)
            #expect(other != hash)
            hashes.insert(hash)
        }
        #expect(hashes.count == variants.count)
    }
}
