import BasaltCore
import MLX
import MLXLMCommon

struct ThinkingReopenGuard: LogitProcessor {
    let opener: Int
    let closer: Int
    let initiallyClosed: Bool
    private var closed: MLXArray

    init(opener: Int, closer: Int, initiallyClosed: Bool = false) {
        self.opener = opener
        self.closer = closer
        self.initiallyClosed = initiallyClosed
        self.closed = MLXArray(initiallyClosed)
    }

    mutating func prompt(_ prompt: MLXArray) {
        closed = MLXArray(initiallyClosed)
    }

    func process(logits: MLXArray) -> MLXArray {
        guard opener >= 0, opener < logits.dim(-1) else { return logits }
        let index = MLXArray([Int32(opener)]).reshaped(Array(repeating: 1, count: max(0, logits.ndim - 1)) + [1])
        let blocked = MLX.where(closed, MLXArray(-Float.infinity).asType(logits.dtype), takeAlong(logits, index, axis: -1))
        return putAlong(logits, index, values: blocked, axis: -1)
    }

    mutating func didSample(token: MLXArray) {
        closed = closed .|| (token .== MLXArray(Int32(closer))).any()
    }
}

extension GenerationComponents {
    func closingThinkingForTheTurn(
        _ reasoning: ReasoningConfig,
        tokenizer: any MLXLMCommon.Tokenizer,
        initiallyClosed: Bool = false
    ) -> GenerationComponents {
        withThinkingClosedForTheTurn(reasoning, tokenizer: tokenizer, initiallyClosed: initiallyClosed).components
    }

    func withThinkingClosedForTheTurn(
        _ reasoning: ReasoningConfig,
        tokenizer: any MLXLMCommon.Tokenizer,
        initiallyClosed: Bool = false
    ) -> (components: GenerationComponents, attached: Bool) {
        let opener = tokenizer.encode(text: reasoning.startDelimiter, addSpecialTokens: false)
        let closer = tokenizer.encode(text: reasoning.endDelimiter, addSpecialTokens: false)
        guard opener.count == 1, closer.count == 1 else { return (self, false) }
        let ids = (opener: opener[0], closer: closer[0])
        let updated = appendingBasaltProcessor {
            ThinkingReopenGuard(opener: ids.opener, closer: ids.closer, initiallyClosed: initiallyClosed) as any LogitProcessor
        }
        return (updated, true)
    }
}

extension MLXInferenceEngine {
    static func suppressesUnpromptedThinking(policy: ReasoningPolicy, profile: any ModelProfile) -> Bool {
        guard policy == .disabled || policy == .effort("none") else { return false }
        return reasoningProtocol(for: profile)?.promptStrategy == ReasoningPromptStrategy.none
    }

    func budgeted(
        _ components: GenerationComponents, _ request: GenerationRequest, _ policy: ReasoningPolicy,
        params: GenerateParameters, container: ModelContainer
    ) async throws -> (components: GenerationComponents, closesThinking: Bool) {
        let profile = profile
        if Self.suppressesUnpromptedThinking(policy: policy, profile: profile) {
            return await container.perform { context -> (GenerationComponents, Bool) in
                guard let reasoning = context.configuration.reasoningConfig ?? Self.reasoningProtocol(for: profile) else {
                    return (components, false)
                }
                let result = components.withThinkingClosedForTheTurn(reasoning, tokenizer: context.tokenizer, initiallyClosed: true)
                return (result.components, result.attached)
            }
        }
        let threshold = request.reasoningLoopThreshold ?? configuration.reasoningLoopThreshold
        guard policy != .disabled, request.effectiveThinkingBudget != nil || threshold != nil else { return (components, false) }
        return try await container.perform { context in
            try Self.applyingReasoningControls(
                request, loopThreshold: threshold, to: components, parameters: params, context: context, profile: profile)
        }
    }
}
