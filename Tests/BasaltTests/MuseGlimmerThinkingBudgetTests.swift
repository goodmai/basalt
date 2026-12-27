import MLX
import MLXLMCommon
import Testing
import BasaltCore
@testable import BasaltInference

@Suite("Muse Glimmer ATEM reasoning budgets", .serialized)
struct MuseGlimmerThinkingBudgetTests {
    private static let opener = [328, 19669, 200023]
    private static let transition = [200007, 200022, 140680, 328, 76976, 200023]

    private var tokenizer: ListTokenizer {
        ListTokenizer(pieces: [
            13: "!", 45: "A", 328: " to", 661: "to", 19669: "=self", 76976: "=user",
            140680: "assistant", 200007: "<|eom|>", 200008: "<|eot|>",
            200022: "<|start|>", 200023: "<|message|>",
        ], eosToken: "<|eot|>", special: [200007, 200008, 200022, 200023])
    }

    @Test("The primed assistant opens with the space-prefixed BPE and switches to the user header", arguments: [0, 2])
    func transitionAtBudget(_ budget: Int) throws {
        let model = try #require(try TinyModel.make(.museGlimmerText) as? MuseGlimmerTextModel)
        let reasoning = try #require(model.reasoningConfig)
        let tokenizer = tokenizer
        #expect(tokenizer.encode(text: reasoning.startDelimiter, addSpecialTokens: false) == Self.opener)
        #expect(tokenizer.encode(text: "to=self<|message|>", addSpecialTokens: false) == [661, 19669, 200023])
        var processor = try ThinkingBudgetProcessor(
            configuration: ThinkingBudgetConfiguration(maximumTokenCount: budget),
            reasoning: reasoning, tokenizer: tokenizer)
        processor.prompt(MLXArray([Int32(200022), 140680]))
        let logits = MLXArray.zeros([1, 200024])
        for token in Self.opener + Array(repeating: 45, count: budget) {
            #expect(processor.process(logits: logits)[0, 13].item(Float.self) == 0)
            processor.didSample(token: MLXArray(Int32(token)))
        }
        for token in Self.transition {
            let forced = processor.process(logits: logits)
            #expect(argMax(forced, axis: -1).item(Int.self) == token)
            #expect(forced[0, 13].item(Float.self) == -Float.greatestFiniteMagnitude)
            processor.didSample(token: MLXArray(Int32(token)))
        }
        #expect(!processor.didStandDown)
        #expect(processor.process(logits: logits)[0, 13].item(Float.self) == 0)
    }

    @Test("The external VLM delimiter resolves to the same budget protocol without changing unrelated profiles")
    func resolvesExternalProtocol() {
        let declared = ReasoningConfig(
            startDelimiter: "to=self<|message|>", endDelimiter: "<|eom|>", promptStrategy: .none, isSpecialToken: true)
        let profile = MuseGlimmerProfile()
        #expect(MLXInferenceEngine.resolvedReasoningProtocol(declared, profile: profile) == .museGlimmer)
        #expect(MLXInferenceEngine.resolvedReasoningProtocol(nil, profile: profile) == .museGlimmer)
        #expect(MLXInferenceEngine.resolvedReasoningProtocol(declared, profile: GemmaProfile()) == declared)
    }

    @Test("Disabled and already-closed turns suppress only the self recipient inside a header", arguments: [false, true])
    func suppressSelfRecipient(_ initiallyClosed: Bool) throws {
        let config = ReasoningConfig.museGlimmer
        let result = GenerationComponents().withThinkingClosedForTheTurn(
            config, tokenizer: tokenizer, initiallyClosed: initiallyClosed)
        try #require(result.attached)
        var guardProcessor = try #require(result.components.logitProcessorFactory?() as? ThinkingReopenGuard)
        let prompt = MLXArray([Int32(200022), 140680])
        let logits = MLXArray.zeros([1, 200024])
        guardProcessor.prompt(prompt)
        #expect(guardProcessor.process(logits: logits)[0, 328].item(Float.self) == 0)
        guardProcessor.didSample(token: MLXArray(Int32(328)))
        if !initiallyClosed {
            #expect(guardProcessor.process(logits: logits)[0, 19669].item(Float.self) == 0)
            for id in [19669, 200023, 45, 200007, 200022, 140680, 328] {
                guardProcessor.didSample(token: MLXArray(Int32(id)))
            }
        }
        let headerScores = guardProcessor.process(logits: logits)
        #expect(headerScores[0, 19669].item(Float.self) == -Float.infinity)
        #expect(headerScores[0, 76976].item(Float.self) == 0)
        for id in [76976, 200023, 328] {
            guardProcessor.didSample(token: MLXArray(Int32(id)))
        }
        #expect(guardProcessor.process(logits: logits)[0, 19669].item(Float.self) == 0)
        guardProcessor.prompt(prompt)
        #expect(guardProcessor.process(logits: logits)[0, 19669].item(Float.self) == 0)
    }
}
