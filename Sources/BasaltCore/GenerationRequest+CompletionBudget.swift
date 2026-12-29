extension RequestOrigin {
    public static let openAIChat = "openai-chat"
}

extension GenerationRequest {
    private var chatThinkingRoom: Int? {
        guard origin.source == RequestOrigin.openAIChat, answerTokenLimit == nil,
              let total = maxTokens, total > 0 else { return nil }
        return max(0, total - total / 2 - Self.thinkingTransitionHeadroom)
    }

    var respectingCompletionBudget: Self {
        guard chatThinkingRoom == 0 else { return self }
        var bounded = self
        bounded.enableThinking = false
        return bounded
    }

    public var effectiveThinkingBudget: Int? {
        if let room = chatThinkingRoom {
            guard room > 0, !requestDisablesThinking else { return nil }
            return min(thinkingBudget ?? Self.defaultThinkingBudget, room)
        }
        guard let answer = answerTokenLimit, let total = maxTokens else { return thinkingBudget }
        return min(thinkingBudget ?? Int.max, max(0, total - answer - Self.thinkingTransitionHeadroom))
    }
}
