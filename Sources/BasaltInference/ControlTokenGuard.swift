import Foundation
import BasaltCore

struct ControlTokenGuard: Sendable, Equatable {
    static let none = ControlTokenGuard(tokens: [])
    static let joiner = "\u{2060}"

    let tokens: [String]
    let activeFamily: ControlTokenFamily
    let entries: [ControlTokenEntry]

    private init(tokens: [String], activeFamily: ControlTokenFamily, entries: [ControlTokenEntry]) {
        self.tokens = tokens
        self.activeFamily = activeFamily
        self.entries = entries
    }

    init(tokens: [String]) {
        let normalized = Self.sortedTokens(Set(tokens.compactMap(Self.normalizedMarkup)))
        let entries = ControlTokenCatalog.sortedEntries(normalized.map { token in
            ControlTokenCatalog.lookup(token) ?? ControlTokenEntry(token: token, family: .generic, kind: .specialControl)
        })
        self.init(tokens: normalized, activeFamily: .generic, entries: entries)
    }

    init(family: ControlTokenFamily, additionalTokens: [String] = []) {
        let merged = Self.mergeCatalog(family: family, rawAddedTokens: additionalTokens)
        let tokens = Self.sortedTokens(Set(merged.filter { !$0.requiresWordBoundary }.map(\.token)))
        self.init(tokens: tokens, activeFamily: family, entries: merged)
    }

    init(modelDirectory: URL) {
        let rawAdded = Self.addedTokens(in: modelDirectory)
        let configModelType = ModelCache.config(at: modelDirectory)?["model_type"] as? String
        let family = ControlTokenFamily.detect(profileName: nil, modelType: configModelType, addedTokens: rawAdded)
        if rawAdded.isEmpty, family != .generic {
            self.init(family: family)
            return
        }
        let normalized = Self.sortedTokens(Set(rawAdded.compactMap(Self.normalizedMarkup)))
        let entries = ControlTokenCatalog.sortedEntries(normalized.map { token in
            ControlTokenCatalog.lookup(token, preferredFamily: family)
                ?? ControlTokenEntry(token: token, family: family, kind: .specialControl)
        })
        self.init(tokens: normalized, activeFamily: family, entries: entries)
    }

    init(modelDirectory: URL, profileName: String?, modelType: String?) {
        let rawAdded = Self.addedTokens(in: modelDirectory)
        let resolvedModelType = modelType ?? (ModelCache.config(at: modelDirectory)?["model_type"] as? String)
        let family = ControlTokenFamily.detect(profileName: profileName, modelType: resolvedModelType, addedTokens: rawAdded)
        self.init(family: family, additionalTokens: rawAdded)
    }

    static func isMarkup(_ token: String) -> Bool {
        normalizedMarkup(token) != nil
    }

    static func normalizedMarkup(_ token: String) -> String? {
        let trimmed = token.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.count >= 3,
              trimmed.contains(where: { "<[|".contains($0) }),
              !trimmed.contains(where: \.isWhitespace) else {
            return nil
        }
        return trimmed
    }

    static func addedTokens(in directory: URL) -> [String] {
        func json(_ name: String) -> [String: Any]? {
            (try? Data(contentsOf: directory.appendingPathComponent(name)))
                .flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] }
        }
        let fromTokenizer = (json("tokenizer.json")?["added_tokens"] as? [[String: Any]] ?? []).compactMap { $0["content"] as? String }
        let fromConfig = (json("tokenizer_config.json")?["added_tokens_decoder"] as? [String: [String: Any]] ?? [:])
            .values.compactMap { $0["content"] as? String }
        return fromTokenizer + fromConfig
    }

    static func neutralizedToken(_ token: String) -> String {
        guard !token.isEmpty else { return token }
        let anchor = token.firstIndex(where: { !$0.isWhitespace }) ?? token.startIndex
        let split = token.index(after: anchor)
        return String(token[..<split]) + Self.joiner + String(token[split...])
    }

    func neutralize(_ text: String) -> String {
        tokens.reduce(text) { text, token in
            guard text.contains(token) else { return text }
            return text.replacingOccurrences(of: token, with: Self.neutralizedToken(token))
        }
    }

    func neutralize(_ messages: [ChatMessageInput]) -> [ChatMessageInput] {
        guard !tokens.isEmpty else { return messages }
        return messages.map { message in
            ChatMessageInput(
                role: message.role, text: neutralize(message.text),
                toolCalls: message.toolCalls?.map { ToolCallOutput(id: $0.id, name: $0.name, arguments: neutralize($0.arguments)) },
                toolCallId: message.toolCallId, toolName: message.toolName, images: message.images
            ).withAudios(message.audios)
        }
    }
}

extension ControlTokenGuard {
    func process(
        _ messages: [ChatMessageInput],
        policy: ControlTokenPolicy = .default
    ) throws(BasaltError) -> (messages: [ChatMessageInput], report: ControlTokenScanReport) {
        let activeEntries = effectiveEntries(for: policy)
        guard !messages.isEmpty, !activeEntries.isEmpty else {
            return (messages, .empty)
        }
        var output: [ChatMessageInput] = []
        output.reserveCapacity(messages.count)
        var detections: [ControlTokenDetection] = []
        var extractedReasoning: ReasoningPolicy? = nil
        for (index, message) in messages.enumerated() {
            let textOutcome = try scanText(
                message.text, role: message.role, messageIndex: index, entries: activeEntries, policy: policy)
            detections.append(contentsOf: textOutcome.detections)
            if let reasoning = textOutcome.extractedReasoning {
                extractedReasoning = reasoning
            }
            let calls = try scanToolCalls(
                message.toolCalls, role: message.role, messageIndex: index, entries: activeEntries, policy: policy,
                detections: &detections)
            output.append(ChatMessageInput(
                role: message.role, text: textOutcome.text, toolCalls: calls,
                toolCallId: message.toolCallId, toolName: message.toolName, images: message.images
            ).withAudios(message.audios))
        }
        return (output, ControlTokenScanReport(detections: detections, extractedReasoningPolicy: extractedReasoning))
    }

    func process(
        prompt: String,
        role: ChatMessageRole = .user,
        policy: ControlTokenPolicy = .default
    ) throws(BasaltError) -> (text: String, report: ControlTokenScanReport) {
        let activeEntries = effectiveEntries(for: policy)
        guard !prompt.isEmpty, !activeEntries.isEmpty else {
            return (prompt, .empty)
        }
        let outcome = try scanText(prompt, role: role, messageIndex: 0, entries: activeEntries, policy: policy)
        return (outcome.text, ControlTokenScanReport(detections: outcome.detections, extractedReasoningPolicy: outcome.extractedReasoning))
    }

    private func effectiveEntries(for policy: ControlTokenPolicy) -> [ControlTokenEntry] {
        guard !policy.families.isEmpty else { return entries }
        var byToken: [String: ControlTokenEntry] = [:]
        for entry in ControlTokenCatalog.entries(for: policy.families, preferredFamily: activeFamily) {
            byToken[entry.token] = entry
        }
        for entry in entries where byToken[entry.token] == nil {
            byToken[entry.token] = entry
        }
        return ControlTokenCatalog.sortedEntries(Array(byToken.values))
    }

    private func scanToolCalls(
        _ toolCalls: [ToolCallOutput]?,
        role: ChatMessageRole,
        messageIndex: Int,
        entries: [ControlTokenEntry],
        policy: ControlTokenPolicy,
        detections: inout [ControlTokenDetection]
    ) throws(BasaltError) -> [ToolCallOutput]? {
        guard let toolCalls else { return nil }
        var callPolicy = policy
        callPolicy.recognizeThinkingDirectives = false
        var updated: [ToolCallOutput] = []
        updated.reserveCapacity(toolCalls.count)
        for call in toolCalls {
            let outcome = try scanText(call.arguments, role: role, messageIndex: messageIndex, entries: entries, policy: callPolicy)
            detections.append(contentsOf: outcome.detections)
            updated.append(ToolCallOutput(id: call.id, name: call.name, arguments: outcome.text))
        }
        return updated
    }

    private func scanText(
        _ text: String,
        role: ChatMessageRole,
        messageIndex: Int,
        entries: [ControlTokenEntry],
        policy: ControlTokenPolicy
    ) throws(BasaltError) -> (text: String, detections: [ControlTokenDetection], extractedReasoning: ReasoningPolicy?) {
        guard !text.isEmpty else { return (text, [], nil) }
        let roleAction = policy.action(for: role)
        let allowDirective = policy.recognizeThinkingDirectives && (role == .system || role == .user) && roleAction != .reject
        let extractedReasoning = allowDirective ? Self.lastDirectivePolicy(in: text, entries: entries) : nil
        var current = text
        var detections: [ControlTokenDetection] = []
        var pass = 0
        while pass < 8 {
            let before = current
            for entry in entries {
                let matches = Self.matchingRanges(of: entry, in: current)
                guard !matches.isEmpty else { continue }
                let action = try Self.resolveAction(
                    entry: entry, roleAction: roleAction, allowDirective: allowDirective, role: role, messageIndex: messageIndex)
                for _ in matches {
                    detections.append(ControlTokenDetection(
                        role: role, messageIndex: messageIndex, token: entry.token,
                        family: entry.family, kind: entry.kind, actionTaken: action))
                }
                current = Self.applyAction(action, entry: entry, matches: matches, to: current)
            }
            guard roleAction == .strip, current != before else { break }
            pass += 1
        }
        return (current, detections, extractedReasoning)
    }
}

extension ControlTokenGuard {
    private static func sortedTokens(_ tokens: Set<String>) -> [String] {
        tokens.sorted { lhs, rhs in
            if lhs.count != rhs.count { return lhs.count > rhs.count }
            return lhs < rhs
        }
    }

    private static func mergeCatalog(family: ControlTokenFamily, rawAddedTokens: [String]) -> [ControlTokenEntry] {
        var byToken: [String: ControlTokenEntry] = [:]
        for entry in ControlTokenCatalog.entries(for: family) {
            byToken[entry.token] = entry
        }
        for raw in rawAddedTokens {
            guard let token = normalizedMarkup(raw), byToken[token] == nil else { continue }
            byToken[token] = ControlTokenCatalog.lookup(token, preferredFamily: family)
                ?? ControlTokenEntry(token: token, family: family, kind: .specialControl)
        }
        return ControlTokenCatalog.sortedEntries(Array(byToken.values))
    }

    private static func resolveAction(
        entry: ControlTokenEntry,
        roleAction: ControlTokenAction,
        allowDirective: Bool,
        role: ChatMessageRole,
        messageIndex: Int
    ) throws(BasaltError) -> ControlTokenAction {
        if roleAction == .reject {
            throw .invalidRequestStructure(
                details: "Rejected control token '\(entry.token)' (family: \(entry.family.rawValue), kind: \(entry.kind.rawValue)) in \(role.rawValue) message \(messageIndex)"
            )
        }
        if allowDirective, entry.reasoningDirective != nil {
            return roleAction == .allow ? .allow : .strip
        }
        return roleAction
    }

    private static func lastDirectivePolicy(in text: String, entries: [ControlTokenEntry]) -> ReasoningPolicy? {
        var bestIndex: String.Index? = nil
        var bestPolicy: ReasoningPolicy? = nil
        for entry in entries {
            guard let directive = entry.reasoningDirective else { continue }
            for range in matchingRanges(of: entry, in: text) {
                if bestIndex == nil || range.upperBound > bestIndex! {
                    bestIndex = range.upperBound
                    bestPolicy = directive
                }
            }
        }
        return bestPolicy
    }

    private static func matchingRanges(of entry: ControlTokenEntry, in text: String) -> [Range<String.Index>] {
        guard !entry.token.isEmpty, text.contains(entry.token) else { return [] }
        var ranges: [Range<String.Index>] = []
        var cursor = text.startIndex
        while cursor < text.endIndex, let range = text.range(of: entry.token, range: cursor ..< text.endIndex) {
            if !entry.requiresWordBoundary || isStandaloneWord(range, in: text) {
                ranges.append(range)
                cursor = range.upperBound
            } else {
                cursor = text.index(after: range.lowerBound)
            }
        }
        return ranges
    }

    private static func isStandaloneWord(_ range: Range<String.Index>, in text: String) -> Bool {
        let leftOk = range.lowerBound == text.startIndex || text[text.index(before: range.lowerBound)].isWhitespace
        let rightOk = range.upperBound == text.endIndex || text[range.upperBound].isWhitespace
        return leftOk && rightOk
    }

    private static func applyAction(
        _ action: ControlTokenAction,
        entry: ControlTokenEntry,
        matches: [Range<String.Index>],
        to text: String
    ) -> String {
        switch action {
        case .allow, .reject:
            return text
        case .neutralize:
            return replaceRanges(matches, in: text, with: neutralizedToken(entry.token))
        case .strip:
            return entry.requiresWordBoundary
                ? stripWordBoundaryToken(entry, in: text)
                : replaceRanges(matches, in: text, with: "")
        }
    }

    private static func replaceRanges(
        _ ranges: [Range<String.Index>],
        in text: String,
        with replacement: String
    ) -> String {
        var result = ""
        result.reserveCapacity(text.utf8.count)
        var cursor = text.startIndex
        for range in ranges {
            result += text[cursor ..< range.lowerBound]
            result += replacement
            cursor = range.upperBound
        }
        result += text[cursor ..< text.endIndex]
        return result
    }

    private static func firstMatchingRange(of entry: ControlTokenEntry, in text: String) -> Range<String.Index>? {
        var cursor = text.startIndex
        while cursor < text.endIndex, let range = text.range(of: entry.token, range: cursor ..< text.endIndex) {
            if !entry.requiresWordBoundary || isStandaloneWord(range, in: text) {
                return range
            }
            cursor = text.index(after: range.lowerBound)
        }
        return nil
    }

    private static func stripWordBoundaryToken(_ entry: ControlTokenEntry, in text: String) -> String {
        var result = text
        while let range = firstMatchingRange(of: entry, in: result) {
            result.removeSubrange(expandedWordRemovalRange(range, in: result))
        }
        return result
    }

    private static func expandedWordRemovalRange(
        _ range: Range<String.Index>,
        in text: String
    ) -> Range<String.Index> {
        let before = range.lowerBound > text.startIndex ? text[text.index(before: range.lowerBound)] : nil
        let after = range.upperBound < text.endIndex ? text[range.upperBound] : nil
        if let after, dropsTrailingSeparator(before: before, after: after) {
            return range.lowerBound ..< text.index(after: range.upperBound)
        }
        if let before, dropsLeadingSeparator(before: before, after: after) {
            return text.index(before: range.lowerBound) ..< range.upperBound
        }
        return range
    }

    private static func dropsTrailingSeparator(before: Character?, after: Character) -> Bool {
        guard let before else { return after.isWhitespace }
        if before == " " && after == " " { return true }
        return before.isNewline && (after.isNewline || after == " ")
    }

    private static func dropsLeadingSeparator(before: Character, after: Character?) -> Bool {
        guard let after else { return before.isWhitespace }
        return before == " " && after.isNewline
    }
}
