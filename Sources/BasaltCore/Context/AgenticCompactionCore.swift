import Foundation

public struct CompactionConfig: Sendable, Equatable {
    public let contextLimitTokens: TokenCount
    public let softCapRatio: Double
    public let retainedTailRatio: Double
    public let fallbackTailRatio: Double
    public let maxCompactionAttempts: Int

    public init(
        contextLimitTokens: TokenCount = TokenCount(32_768),
        softCapRatio: Double = 0.90,
        retainedTailRatio: Double = 0.10,
        fallbackTailRatio: Double = 0.25,
        maxCompactionAttempts: Int = 3
    ) {
        self.contextLimitTokens = TokenCount(max(64, contextLimitTokens.rawValue))
        self.softCapRatio = min(max(softCapRatio, 0.10), 0.99)
        self.retainedTailRatio = min(max(retainedTailRatio, 0.05), 0.50)
        self.fallbackTailRatio = min(max(fallbackTailRatio, 0.05), 0.75)
        self.maxCompactionAttempts = max(1, maxCompactionAttempts)
    }

    public var softCapTokens: TokenCount {
        TokenCount(max(1, Int(Double(contextLimitTokens.rawValue) * softCapRatio)))
    }
}

public struct CompactionCacheTarget: Sendable, Equatable {
    public let modelId: String
    public let adapterSHA: String?

    public init(modelId: String, adapterSHA: String? = nil) {
        self.modelId = modelId
        self.adapterSHA = adapterSHA
    }
}

public struct CompactionSummaryPayload: Codable, Sendable, Equatable {
    public let summary: String
    public let reflection: String
    public let files: [String]

    public init(summary: String, reflection: String = "", files: [String] = []) {
        self.summary = summary.trimmingCharacters(in: .whitespacesAndNewlines)
        self.reflection = reflection.trimmingCharacters(in: .whitespacesAndNewlines)
        self.files = files.map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }.filter { !$0.isEmpty }
    }

    public var isValid: Bool { !summary.isEmpty }

    public func renderedBlock() -> String {
        var sections = ["<compaction_summary>", "Summary:\n\(summary)"]
        if !reflection.isEmpty {
            sections.append("Reflection:\n\(reflection)")
        }
        if !files.isEmpty {
            sections.append("Files:\n" + files.map { "- \($0)" }.joined(separator: "\n"))
        }
        sections.append("</compaction_summary>")
        return sections.joined(separator: "\n\n")
    }
}

public struct CompactionPlan: Sendable, Equatable {
    public let shouldCompact: Bool
    public let totalTokens: TokenCount
    public let softCapTokens: TokenCount
    public let preservedPrefixCount: Int
    public let compactableRange: Range<Int>
    public let retainedTailRange: Range<Int>
}

public struct CompactionTurnRequest: Sendable, Equatable {
    public let messages: [ChatMessageInput]
    public let compactTool: ToolDefinition
    public let preservedPrefixCount: Int
}

public struct CompactionOutcome: Sendable, Equatable {
    public let messages: [ChatMessageInput]
    public let usedFallbackTail: Bool
    public let attempts: Int
    public let prefixHashBefore: String
    public let prefixHashAfter: String
    public let tokensBefore: TokenCount
    public let tokensAfter: TokenCount

    public var preservedPrefixInvariant: Bool {
        prefixHashBefore == prefixHashAfter
    }
}

public enum CompactionPhase: Sendable, Equatable {
    case idle
    case compacting(epoch: UInt64)
    case deferredPendingSwap(epoch: UInt64, outcome: CompactionOutcome)
}

public struct CompactionState: Sendable, Equatable {
    public private(set) var phase: CompactionPhase = .idle
    public private(set) var epoch: UInt64 = 0
    public private(set) var isTurnActive: Bool = false

    public init() {}

    public mutating func turnStarted() {
        isTurnActive = true
    }

    public mutating func turnFinished() -> CompactionOutcome? {
        isTurnActive = false
        guard case .deferredPendingSwap(let outcomeEpoch, let outcome) = phase,
              outcomeEpoch == epoch else {
            return nil
        }
        phase = .idle
        return outcome
    }

    public mutating func beginCompaction() -> UInt64 {
        epoch &+= 1
        phase = .compacting(epoch: epoch)
        return epoch
    }

    public mutating func finishCompaction(epoch callEpoch: UInt64, outcome: CompactionOutcome) -> CompactionOutcome? {
        guard callEpoch == epoch else { return nil }
        if isTurnActive {
            phase = .deferredPendingSwap(epoch: callEpoch, outcome: outcome)
            return nil
        }
        phase = .idle
        return outcome
    }

    public mutating func cancelIfEpoch(_ callEpoch: UInt64) {
        guard callEpoch == epoch, case .compacting = phase else { return }
        phase = .idle
    }

    public mutating func reset() {
        epoch &+= 1
        isTurnActive = false
        phase = .idle
    }
}

public enum CompactionCore {
    public static let compactToolDefinition = ToolDefinition(
        name: "compact",
        description: "Summarize prior conversation turns while preserving technical state, reflection, and touched files.",
        parametersJSON: #"{"type":"object","properties":{"summary":{"type":"string"},"reflection":{"type":"string"},"files":{"type":"array","items":{"type":"string"}}},"required":["summary"]}"#
    )

    public static func preservedPrefixCount(in messages: [ChatMessageInput]) -> Int {
        guard let firstNonSystem = messages.firstIndex(where: { $0.role != .system }) else {
            return messages.count
        }
        return firstNonSystem + 1
    }

    public static func estimateTokens(_ message: ChatMessageInput) -> TokenCount {
        let toolBytes = (message.toolCalls ?? []).reduce(0) { $0 + $1.name.utf8.count + $1.arguments.utf8.count }
        let contentBytes = message.text.utf8.count + toolBytes
        return TokenCount(max(1, (contentBytes + 3) / 4) + 4)
    }

    public static func estimateTokens(_ messages: [ChatMessageInput]) -> TokenCount {
        messages.reduce(TokenCount.zero) { $0 + estimateTokens($1) }
    }

    public static func prefixHash(
        _ messages: [ChatMessageInput],
        prefixCount: Int,
        target: CompactionCacheTarget
    ) -> String {
        let clamped = max(0, min(prefixCount, messages.count))
        let canonical = messages[0..<clamped].map(CanonicalCacheMessage.init)
        return CanonicalPromptCacheHash.hash(messages: canonical, modelId: target.modelId, adapterSHA: target.adapterSHA)
    }

    public static func plan(messages: [ChatMessageInput], config: CompactionConfig) -> CompactionPlan {
        let total = estimateTokens(messages)
        let softCap = config.softCapTokens
        let prefixCount = preservedPrefixCount(in: messages)
        let bodyCount = messages.count - prefixCount
        guard total >= softCap, bodyCount >= 2 else {
            return CompactionPlan(
                shouldCompact: false,
                totalTokens: total,
                softCapTokens: softCap,
                preservedPrefixCount: prefixCount,
                compactableRange: prefixCount..<prefixCount,
                retainedTailRange: prefixCount..<messages.count
            )
        }
        let tailCount = min(bodyCount - 1, max(1, Int((Double(bodyCount) * config.retainedTailRatio).rounded(.up))))
        var tailStart = messages.count - tailCount
        while tailStart > prefixCount + 1, messages[tailStart].role == .tool {
            tailStart -= 1
        }
        return CompactionPlan(
            shouldCompact: tailStart > prefixCount,
            totalTokens: total,
            softCapTokens: softCap,
            preservedPrefixCount: prefixCount,
            compactableRange: prefixCount..<tailStart,
            retainedTailRange: tailStart..<messages.count
        )
    }

    public static func buildCompactionTurnRequest(
        messages: [ChatMessageInput],
        plan: CompactionPlan
    ) -> CompactionTurnRequest {
        let instruction = ChatMessageInput(
            role: .user,
            text: "Context budget reached (\(plan.totalTokens) / \(plan.softCapTokens) tokens). Call the `compact` tool with a concise technical summary, reflection on open issues, and touched file paths covering messages \(plan.compactableRange.lowerBound)..<\(plan.compactableRange.upperBound)."
        )
        return CompactionTurnRequest(
            messages: messages + [instruction],
            compactTool: compactToolDefinition,
            preservedPrefixCount: plan.preservedPrefixCount
        )
    }

    public static func applySummary(
        messages: [ChatMessageInput],
        plan: CompactionPlan,
        payload: CompactionSummaryPayload,
        target: CompactionCacheTarget,
        attempts: Int
    ) -> CompactionOutcome {
        let prefix = Array(messages[0..<plan.preservedPrefixCount])
        let tail = Array(messages[plan.retainedTailRange])
        let summaryMessage = ChatMessageInput(role: .user, text: payload.renderedBlock())
        let compacted = prefix + [summaryMessage] + tail
        return makeOutcome(
            original: messages,
            compacted: compacted,
            prefixCount: plan.preservedPrefixCount,
            usedFallbackTail: false,
            attempts: attempts,
            target: target
        )
    }

    public static func applyFallbackTail(
        messages: [ChatMessageInput],
        plan: CompactionPlan,
        config: CompactionConfig,
        target: CompactionCacheTarget,
        attempts: Int
    ) -> CompactionOutcome {
        let prefix = Array(messages[0..<plan.preservedPrefixCount])
        let bodyCount = messages.count - plan.preservedPrefixCount
        let keepCount = min(bodyCount, max(1, Int((Double(bodyCount) * config.fallbackTailRatio).rounded(.up))))
        var tailStart = messages.count - keepCount
        while tailStart > plan.preservedPrefixCount, messages[tailStart].role == .tool {
            tailStart -= 1
        }
        let droppedCount = tailStart - plan.preservedPrefixCount
        let tail = Array(messages[tailStart..<messages.count])
        let compacted: [ChatMessageInput]
        if droppedCount > 0 {
            let notice = ChatMessageInput(
                role: .user,
                text: "<compaction_summary>\nFallback compaction retained latest \(tail.count) turns after dropping \(droppedCount) older turns.\n</compaction_summary>"
            )
            compacted = prefix + [notice] + tail
        } else {
            compacted = prefix + tail
        }
        return makeOutcome(
            original: messages,
            compacted: compacted,
            prefixCount: plan.preservedPrefixCount,
            usedFallbackTail: true,
            attempts: attempts,
            target: target
        )
    }

    private static func makeOutcome(
        original: [ChatMessageInput],
        compacted: [ChatMessageInput],
        prefixCount: Int,
        usedFallbackTail: Bool,
        attempts: Int,
        target: CompactionCacheTarget
    ) -> CompactionOutcome {
        CompactionOutcome(
            messages: compacted,
            usedFallbackTail: usedFallbackTail,
            attempts: attempts,
            prefixHashBefore: prefixHash(original, prefixCount: prefixCount, target: target),
            prefixHashAfter: prefixHash(compacted, prefixCount: prefixCount, target: target),
            tokensBefore: estimateTokens(original),
            tokensAfter: estimateTokens(compacted)
        )
    }
}
