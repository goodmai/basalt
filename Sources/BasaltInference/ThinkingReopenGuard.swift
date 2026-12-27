import BasaltCore
import MLX
import MLXLMCommon

struct ThinkingReopenGuard: LogitProcessor {
    struct ATEMHeader: Sendable {
        let start: Int32
        let prefix: Int32
        let message: Int32
    }

    private struct HeaderState {
        let ids: ATEMHeader
        var reading = MLXArray(true)
        var afterPrefix = MLXArray(false)

        mutating func didSample(_ token: MLXArray) {
            afterPrefix = reading .&& (token .== ids.prefix).any()
            reading = (reading .|| (token .== ids.start).any()) .&& (token .!= ids.message).all()
        }
    }

    let opener: Int
    let closer: Int
    let initiallyClosed: Bool
    private var closed: MLXArray
    private var header: HeaderState?

    init(opener: Int, closer: Int, initiallyClosed: Bool = false, header: ATEMHeader? = nil) {
        self.opener = opener
        self.closer = closer
        self.initiallyClosed = initiallyClosed
        self.closed = MLXArray(initiallyClosed)
        self.header = header.map { HeaderState(ids: $0) }
    }

    mutating func prompt(_ prompt: MLXArray) {
        closed = MLXArray(initiallyClosed)
        if let header { self.header = HeaderState(ids: header.ids) }
    }

    func process(logits: MLXArray) -> MLXArray {
        guard opener >= 0, opener < logits.dim(-1) else { return logits }
        let index = MLXArray([Int32(opener)]).reshaped(Array(repeating: 1, count: max(0, logits.ndim - 1)) + [1])
        let shouldBlock = header.map { closed .&& $0.afterPrefix } ?? closed
        let blocked = MLX.where(shouldBlock, MLXArray(-Float.infinity).asType(logits.dtype), takeAlong(logits, index, axis: -1))
        return putAlong(logits, index, values: blocked, axis: -1)
    }

    mutating func didSample(token: MLXArray) {
        header?.didSample(token)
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
        guard closer.count == 1, (0...Int(Int32.max)).contains(closer[0]),
              opener.allSatisfy({ (0...Int(Int32.max)).contains($0) }) else { return (self, false) }
        let target: Int
        let header: ThinkingReopenGuard.ATEMHeader?
        if reasoning.startDelimiter == ReasoningConfig.museGlimmer.startDelimiter, opener.count == 3,
           let start = tokenizer.convertTokenToId("<|start|>").flatMap(Int32.init(exactly:)),
           start >= 0, Set(opener + closer + [Int(start)]).count == 5,
           tokenizer.convertTokenToId("<|message|>") == opener[2],
           tokenizer.encode(text: " to", addSpecialTokens: false) == [opener[0]] {
            target = opener[1]
            header = ThinkingReopenGuard.ATEMHeader(start: start, prefix: Int32(opener[0]), message: Int32(opener[2]))
        } else {
            guard opener.count == 1 else { return (self, false) }
            target = opener[0]
            header = nil
        }
        let updated = appendingBasaltProcessor {
            ThinkingReopenGuard(opener: target, closer: closer[0], initiallyClosed: initiallyClosed, header: header) as any LogitProcessor
        }
        return (updated, true)
    }
}

extension MLXInferenceEngine {
    static func suppressesUnpromptedThinking(policy: ReasoningPolicy, profile: any ModelProfile) -> Bool {
        guard policy == .disabled || policy == .effort("none") else { return false }
        return reasoningProtocol(for: profile)?.promptStrategy == ReasoningPromptStrategy.none
    }

    static func keepsThinkingCeiling(
        endsWithThinking: Bool,
        policy: ReasoningPolicy,
        reasoning: ReasoningConfig?,
        suppressedFromStart: Bool
    ) -> Bool {
        if endsWithThinking { return true }
        if suppressedFromStart { return false }
        guard let reasoning else { return false }
        let disabled = policy == .disabled || policy == .effort("none")
        switch reasoning.promptStrategy {
        case .alwaysOn, .none: return true
        case .templateFlag(_, let defaultOn): return policy == .modelDefault ? defaultOn : !disabled
        }
    }

    static func effectiveParameters(
        _ params: GenerateParameters,
        request: GenerationRequest,
        endsWithThinking: Bool,
        policy: ReasoningPolicy,
        reasoning: ReasoningConfig?,
        suppressedFromStart: Bool
    ) -> GenerateParameters {
        guard let answerLimit = request.answerTokenLimit,
              !keepsThinkingCeiling(
                  endsWithThinking: endsWithThinking,
                  policy: policy,
                  reasoning: reasoning,
                  suppressedFromStart: suppressedFromStart)
        else { return params }
        var narrowed = params
        narrowed.maxTokens = answerLimit
        return narrowed
    }

    func budgeted(
        _ components: GenerationComponents, _ request: GenerationRequest, _ policy: ReasoningPolicy,
        endsWithThinking: Bool, params: GenerateParameters, container: ModelContainer
    ) async throws -> (components: GenerationComponents, closesThinking: Bool, params: GenerateParameters) {
        let profile = profile
        if Self.suppressesUnpromptedThinking(policy: policy, profile: profile) {
            return await container.perform { context -> (GenerationComponents, Bool, GenerateParameters) in
                let reasoning = Self.resolvedReasoningProtocol(context.configuration.reasoningConfig, profile: profile)
                guard let reasoning else {
                    return (components, false, Self.effectiveParameters(
                        params, request: request, endsWithThinking: endsWithThinking,
                        policy: policy, reasoning: nil, suppressedFromStart: false))
                }
                let result = components.withThinkingClosedForTheTurn(reasoning, tokenizer: context.tokenizer, initiallyClosed: true)
                let adjusted = Self.effectiveParameters(
                    params, request: request, endsWithThinking: endsWithThinking,
                    policy: policy, reasoning: reasoning, suppressedFromStart: result.attached)
                return (result.components, result.attached, adjusted)
            }
        }
        let loopSettings = ReasoningLoopSettings(
            threshold: request.reasoningLoopThreshold ?? configuration.reasoningLoopThreshold,
            repetitionPenalty: request.reasoningRepetitionPenalty ?? configuration.reasoningRepetitionPenalty
        )
        return try await container.perform { context in
            let reasoning = Self.resolvedReasoningProtocol(context.configuration.reasoningConfig, profile: profile)
            let adjusted = Self.effectiveParameters(
                params, request: request, endsWithThinking: endsWithThinking,
                policy: policy, reasoning: reasoning, suppressedFromStart: false)
            let keepsCeiling = Self.keepsThinkingCeiling(
                endsWithThinking: endsWithThinking, policy: policy, reasoning: reasoning, suppressedFromStart: false)
            guard policy != .disabled, keepsCeiling || request.answerTokenLimit == nil,
                  request.effectiveThinkingBudget != nil || loopSettings.isEnabled
            else { return (components, false, adjusted) }
            let (controlled, closes) = try Self.applyingReasoningControls(
                request, loopSettings: loopSettings, to: components, parameters: adjusted, context: context, profile: profile)
            return (controlled, closes, adjusted)
        }
    }
}
