import MLXLMCommon
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Completion token logprobs")
struct TokenTelemetryBoundTests {
    @Test("The engine reports only emitted token IDs, indices and logprobs", arguments: [1, 2, 5])
    func lookahead(limit: Int) async throws {
        let engine = try await TinyModel.engine(.qwen3, promptCacheBytes: 0)
        let probe = LogitProbe(topK: 5)
        var request = GenerationRequest(prompt: "ABC", maxTokens: limit, temperature: 0)
        request.logprobs = true
        request.topLogprobs = 3
        request.logitProbe = probe
        let result = try await engine.generate(request: request)
        let entries = try #require(result.tokenTelemetry)
        let ids = ByteTokenizer().encode(text: result.generatedText, addSpecialTokens: false)
        #expect(result.completionTokens == limit)
        #expect(entries.map(\.tokenId) == ids)
        #expect(entries.map(\.index) == Array(0..<limit))
        #expect(entries.allSatisfy { $0.topLogprobs.count == 3 })
        let records = probe.steps.filter { $0.token >= 0 }
        #expect(records.count >= limit)
        #expect(entries.map(\.logprob) == records.prefix(limit).compactMap(\.sampledLogprob))
    }

    @Test("An immediate EOS leaves no output token even with a prefilled iterator")
    func immediateStop() async throws {
        let engine = MLXInferenceEngine(EngineConfiguration(promptCacheBytes: 0))
        let context = ModelContext(
            configuration: ModelConfiguration(id: "tiny-qwen3", eosTokenIds: Set(0..<256)),
            model: try TinyModel.make(.qwen3), processor: ByteInputProcessor(), tokenizer: ByteTokenizer())
        await engine.attach(ModelContainer(context: context))
        var request = GenerationRequest(prompt: "ABC", maxTokens: 7, temperature: 0)
        request.logprobs = true
        let result = try await engine.generate(request: request)
        let entries = try #require(result.tokenTelemetry)
        #expect(result.completionTokens == 0)
        #expect(result.generatedText.isEmpty)
        #expect(entries.isEmpty)
    }
}
