@testable import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import Testing

@Suite("DFlash target verification widths (#1784)")
struct DFlashVerificationTelemetryTests {
    @Test("Bucket by actual target width, including trim-to-zero, across requests")
    func requestAggregation() throws {
        var core = TelemetryCore()
        let oldStats = try JSONEncoder().encode(core.snapshot())
        let oldObject = try #require(JSONSerialization.jsonObject(with: oldStats) as? [String: Any])
        #expect(oldObject["dflashVerification"] == nil)
        #expect(try JSONDecoder().decode(ServerTelemetrySnapshot.self, from: oldStats).dflashVerification == nil)

        var first = DFlashVerificationHistogram()
        first.record(requested: 15, verified: 15, accepted: 5)
        first.record(requested: 1, verified: 1, accepted: 1)
        first.record(requested: 3, verified: 0, accepted: 0)
        var second = DFlashVerificationHistogram()
        second.record(requested: 15, verified: 1, accepted: 0)
        second.record(requested: 15, verified: 15, accepted: 15)
        core.recordGeneration(response(first, drafted: 16, accepted: 6))
        core.recordGeneration(response(second, drafted: 16, accepted: 15))
        core.recordGeneration(response(nil, drafted: 7, accepted: 2))

        let encoded = try JSONEncoder().encode(core.snapshot())
        let stats = try JSONDecoder().decode(ServerTelemetrySnapshot.self, from: encoded)
        let bins = try #require(stats.dflashVerification)
        #expect(bins.map(\.targetWidth) == [1, 2, 16])
        #expect(bins.map(\.rounds) == [1, 2, 2])
        #expect(bins.map(\.requestedDraftTokens) == [3, 16, 30])
        #expect(bins.map(\.verifiedDraftTokens) == [0, 2, 30])
        #expect(bins.map(\.acceptedDraftTokens) == [0, 1, 20])
        #expect(bins.map(\.fullyAcceptedRounds) == [0, 1, 1])
        #expect(stats.draftTokens == 39 && stats.acceptedDraftTokens == 23)
    }

    private func response(_ rounds: DFlashVerificationHistogram?, drafted: Int, accepted: Int) -> GenerationResponse {
        var result = GenerationResponse(
            generatedText: "", promptTokens: 3, completionTokens: 20,
            tokensPerSecond: 4, generationTime: 5, timeToFirstToken: 0.1,
            memory: .init(peakBytes: 64, activeBytes: 32, cacheBytes: 0),
            finishReason: .stop, draftTokens: drafted, acceptedDraftTokens: accepted
        )
        result.dflashVerification = rounds
        return result
    }

    @Test("Two concurrent requests do not share counters or mutate previous snapshots")
    func isolatedRecorders() async throws {
        let a = ConfidenceMTPRecorder()
        let b = ConfidenceMTPRecorder()
        await withTaskGroup(of: Void.self) { group in
            for index in 0 ..< 20 {
                let recorder = index.isMultiple(of: 2) ? a : b
                let verified = index.isMultiple(of: 2) ? 1 : 15
                group.addTask { recorder.recordVerification(requested: 15, verified: verified, accepted: 1) }
            }
        }
        let snapshot = a.snapshot()
        a.recordVerification(requested: 15, verified: 15, accepted: 0)
        let early = try #require(snapshot.verification.bins)
        #expect(early.map(\.targetWidth) == [2] && early.first?.rounds == 10)
        #expect(a.snapshot().verification.bins?.map(\.targetWidth) == [2, 16])
        let other = try #require(b.snapshot().verification.bins)
        #expect(other.map(\.targetWidth) == [16] && other.first?.rounds == 10)
    }

    @Test("Glimmer GGUF draft routes actual widths into request-local server telemetry")
    func glimmerWidths() async throws {
        let dir = FileManager.default.temporaryDirectory.appending(component: UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: dir) }
        let gguf = dir.appending(component: "draft.gguf")
        _ = try GlimmerDFlashFixtures.writeTinyGGUFDraft(to: gguf)
        let target = try #require(try TinyModel.make(.museGlimmerText) as? MuseGlimmerTextModel)
        let loaded = try DFlash2GlimmerLoader.loadFromGGUF(url: gguf, rootDir: dir, target: target, useSmallM: true)
        let params = GenerateParameters(maxTokens: 16, temperature: 0)
        let prompt: [Int32] = [3, 17, 42, 88, 19, 7]
        let context = ModelContext(
            configuration: ModelConfiguration(id: "tiny-glimmer"),
            model: target, processor: ByteInputProcessor(), tokenizer: ByteTokenizer()
        )
        let launch = try GenerationLauncher(
            input: LMInput(tokens: MLXArray(prompt)), params: params, components: GenerationComponents(),
            tools: nil, context: context, started: .now
        ).mtp(
            MTPRequest(drafter: loaded.drafter, blockSize: 4, prefix: nil),
            prompt: CachedPrompt(boundary: 0), keepsCache: false
        )
        let recorder = try #require(launch.dflashRecorder)
        var relay = GenerationRelay(.init(request: .init(prompt: "glimmer"), dflashRecorder: recorder))
        for await event in launch.stream { _ = relay.step(event) }
        await launch.task?.value
        let result = relay.response(
            generationTime: 1, timeToFirstToken: 0.1, memory: .init(peakBytes: 64, activeBytes: 32, cacheBytes: 0),
            reasoningTokens: nil, forcedTokens: nil, modelModified: false
        )
        var core = TelemetryCore()
        core.recordGeneration(result)
        let bins = try #require(core.snapshot().dflashVerification)
        #expect(bins.contains { $0.targetWidth == 4 })
        #expect(bins.allSatisfy { (1 ... 4).contains($0.targetWidth) })
        #expect(bins.reduce(0) { $0 + $1.verifiedDraftTokens } == result.draftTokens)
        #expect(bins.reduce(0) { $0 + $1.acceptedDraftTokens } == result.acceptedDraftTokens)
    }
}
