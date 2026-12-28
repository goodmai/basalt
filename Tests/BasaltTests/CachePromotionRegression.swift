import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Qwen4 repeated prompt snapshots", .serialized)
struct CachePromotionRegression {
    @Test("A repeated prompt promotes the template boundary only when hybrid anchors are enabled", arguments: [8, 0])
    func repeatBoundary(hybridAnchors: Int) async throws {
        let engine = MLXInferenceEngine(EngineConfiguration(
            promptCacheBytes: 1 << 26, hybridAnchors: hybridAnchors))
        await engine.setHeadroomProbe { (ByteCount(16 << 30), ByteCount(1 << 30)) }
        await engine.attach(try TinyModel.container(.qwen4Moe, processor: SuffixedInputProcessor()))

        let request = greedy(Conversation.firstTurn, key: "repeat", maxTokens: 3)
        let cold = try await engine.generate(request: request)
        let boundary = cold.promptTokens - SuffixedInputProcessor.suffix.count
        let exact = cold.promptTokens - 1
        try #require(boundary > 0 && boundary < exact)
        #expect(cold.cachedPromptTokens == 0)

        let second = try await engine.generate(request: request)
        #expect(second.cachedPromptTokens == boundary)
        #expect(second.generatedText == cold.generatedText)

        let expected = hybridAnchors > 0 ? exact : boundary
        let report = await engine.promptCacheReport(namespace: nil)
        #expect(report.namespaces.map(\.tokens) == [expected])
        let third = try await engine.generate(request: request)
        #expect(third.cachedPromptTokens == expected)
        #expect(third.generatedText == cold.generatedText)
        await engine.unload()
    }

    @Test("Inherited engine loop defaults suppress repeated-prompt boundary promotion")
    func inheritedLoopSuppressesPromotion() async throws {
        var config = EngineConfiguration(promptCacheBytes: 1 << 26, hybridAnchors: 8)
        config.loopDirectT1 = true
        let engine = MLXInferenceEngine(config)
        await engine.setHeadroomProbe { (ByteCount(16 << 30), ByteCount(1 << 30)) }
        await engine.attach(try TinyModel.container(.qwen4Moe, processor: SuffixedInputProcessor()))

        let request = greedy(Conversation.firstTurn, key: "repeat-loop", maxTokens: 3)
        let cold = try await engine.generate(request: request)
        let boundary = cold.promptTokens - SuffixedInputProcessor.suffix.count
        let exact = cold.promptTokens - 1
        try #require(boundary > 0 && boundary < exact)

        let second = try await engine.generate(request: request)
        #expect(second.cachedPromptTokens == boundary)
        let report = await engine.promptCacheReport(namespace: nil)
        #expect(report.namespaces.map(\.tokens) == [boundary])
        await engine.unload()
    }
}
