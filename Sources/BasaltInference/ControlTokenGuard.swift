import Foundation
import BasaltCore

struct ControlTokenGuard: Sendable, Equatable {
    static let none = ControlTokenGuard(tokens: [])
    static let joiner = "\u{2060}"

    let tokens: [String]
    let activeFamily: ControlTokenFamily
    let entries: [ControlTokenEntry]
    let resolvedCatalog: ResolvedControlTokenCatalog

    private init(
        tokens: [String],
        activeFamily: ControlTokenFamily,
        entries: [ControlTokenEntry],
        resolvedCatalog: ResolvedControlTokenCatalog
    ) {
        self.tokens = tokens
        self.activeFamily = activeFamily
        self.entries = entries
        self.resolvedCatalog = resolvedCatalog
    }

    init(catalog: ResolvedControlTokenCatalog) {
        let catalogEntries = catalog.entries.map(\.catalogEntry)
        let guardTokens = Self.sortedTokens(Set(catalogEntries.filter { !$0.requiresWordBoundary }.map(\.token)))
        self.init(tokens: guardTokens, activeFamily: catalog.activeFamily, entries: catalogEntries, resolvedCatalog: catalog)
    }

    init(tokens: [String]) {
        let discovered = tokens.compactMap { raw -> DiscoveredControlToken? in
            ControlTokenCatalog.normalizedMarkup(raw).map { DiscoveredControlToken(token: $0) }
        }
        let catalog = ResolvedControlTokenCatalog.resolve(family: .generic, discoveredTokens: discovered)
        self.init(catalog: catalog)
    }

    init(family: ControlTokenFamily, additionalTokens: [String] = []) {
        let discovered = additionalTokens.compactMap { raw -> DiscoveredControlToken? in
            ControlTokenCatalog.normalizedMarkup(raw).map { DiscoveredControlToken(token: $0) }
        }
        let catalog = ResolvedControlTokenCatalog.resolve(family: family, discoveredTokens: discovered)
        self.init(catalog: catalog)
    }

    init(modelDirectory: URL) {
        let discovered = TokenizerControlTokenExtractor.extract(from: modelDirectory)
        let configModelType = TokenizerControlTokenExtractor.readConfigModelType(in: modelDirectory)
        let family = ControlTokenFamily.detect(
            modelType: configModelType,
            modelID: modelDirectory.lastPathComponent,
            profileName: nil,
            addedTokens: discovered.map(\.token)
        )
        if discovered.isEmpty, family != .generic {
            self.init(family: family)
            return
        }
        let resolvedEntries = Self.resolvedEntries(from: discovered, preferredFamily: family)
        let guardEntries = resolvedEntries.map(\.catalogEntry)
        let guardTokens = Self.sortedTokens(Set(guardEntries.filter { !$0.requiresWordBoundary }.map(\.token)))
        let tokenSet = Set(guardEntries.map(\.token))
        let counts = ControlTokenCatalogCounts(
            staticTokenCount: 0,
            dynamicTokenCount: resolvedEntries.count,
            dynamicDiscoveredOnlyCount: resolvedEntries.filter { $0.kind == .reservedControl }.count
        )
        let catalog = ResolvedControlTokenCatalog(
            activeFamily: family,
            families: [family],
            entries: resolvedEntries,
            counts: counts,
            fimTriplet: ControlTokenCatalog.fimTriplet(for: family) ?? ControlTokenCatalog.fimTriplet(in: tokenSet),
            reasoningMode: ControlTokenCatalog.reasoningMode(for: family, tokens: tokenSet)
        )
        self.init(tokens: guardTokens, activeFamily: family, entries: guardEntries, resolvedCatalog: catalog)
    }

    init(modelDirectory: URL, profileName: String?, modelType: String?, modelID: String? = nil) {
        let catalog = ResolvedControlTokenCatalog.resolve(
            modelDirectory: modelDirectory,
            profileName: profileName,
            modelType: modelType,
            modelID: modelID
        )
        self.init(catalog: catalog)
    }

    static func isMarkup(_ token: String) -> Bool {
        normalizedMarkup(token) != nil
    }

    static func normalizedMarkup(_ token: String) -> String? {
        ControlTokenCatalog.normalizedMarkup(token)
    }

    static func addedTokens(in directory: URL) -> [String] {
        TokenizerControlTokenExtractor.extract(from: directory).map(\.token)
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
        let result = evaluate(messages, policy: policy)
        if let rejection = result.rejection { throw rejection }
        return (result.messages, result.report)
    }

    func process(
        prompt: String,
        role: ChatMessageRole = .user,
        policy: ControlTokenPolicy = .default
    ) throws(BasaltError) -> (text: String, report: ControlTokenScanReport) {
        let result = evaluate(prompt: prompt, role: role, policy: policy)
        if let rejection = result.rejection { throw rejection }
        return (result.text, result.report)
    }

    func evaluate(
        _ messages: [ChatMessageInput],
        policy: ControlTokenPolicy = .default
    ) -> (messages: [ChatMessageInput], report: ControlTokenScanReport, rejection: BasaltError?) {
        let activeEntries = effectiveEntries(for: policy)
        guard !messages.isEmpty, !activeEntries.isEmpty else {
            return (messages, .empty, nil)
        }
        var output: [ChatMessageInput] = []
        output.reserveCapacity(messages.count)
        var detections: [ControlTokenDetection] = []
        var extractedReasoning: ReasoningPolicy? = nil
        for (index, message) in messages.enumerated() {
            let textOutcome = scanText(
                message.text, role: message.role, messageIndex: index, entries: activeEntries, policy: policy)
            detections.append(contentsOf: textOutcome.detections)
            if let rejection = textOutcome.rejection {
                return (messages, ControlTokenScanReport(detections: detections, extractedReasoningPolicy: extractedReasoning), rejection)
            }
            if let reasoning = textOutcome.extractedReasoning {
                extractedReasoning = reasoning
            }
            let callsOutcome = scanToolCalls(
                message.toolCalls, role: message.role, messageIndex: index, entries: activeEntries, policy: policy,
                detections: &detections)
            if let rejection = callsOutcome.rejection {
                return (messages, ControlTokenScanReport(detections: detections, extractedReasoningPolicy: extractedReasoning), rejection)
            }
            output.append(ChatMessageInput(
                role: message.role, text: textOutcome.text, toolCalls: callsOutcome.calls,
                toolCallId: message.toolCallId, toolName: message.toolName, images: message.images
            ).withAudios(message.audios))
        }
        return (output, ControlTokenScanReport(detections: detections, extractedReasoningPolicy: extractedReasoning), nil)
    }

    func evaluate(
        prompt: String,
        role: ChatMessageRole = .user,
        policy: ControlTokenPolicy = .default
    ) -> (text: String, report: ControlTokenScanReport, rejection: BasaltError?) {
        let activeEntries = effectiveEntries(for: policy)
        guard !prompt.isEmpty, !activeEntries.isEmpty else {
            return (prompt, .empty, nil)
        }
        let outcome = scanText(prompt, role: role, messageIndex: 0, entries: activeEntries, policy: policy)
        let report = ControlTokenScanReport(detections: outcome.detections, extractedReasoningPolicy: outcome.extractedReasoning)
        return (outcome.text, report, outcome.rejection)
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
    ) -> (calls: [ToolCallOutput]?, rejection: BasaltError?) {
        guard let toolCalls else { return (nil, nil) }
        var callPolicy = policy
        callPolicy.recognizeThinkingDirectives = false
        var updated: [ToolCallOutput] = []
        updated.reserveCapacity(toolCalls.count)
        for call in toolCalls {
            let outcome = scanText(call.arguments, role: role, messageIndex: messageIndex, entries: entries, policy: callPolicy)
            detections.append(contentsOf: outcome.detections)
            if let rejection = outcome.rejection {
                return (nil, rejection)
            }
            updated.append(ToolCallOutput(id: call.id, name: call.name, arguments: outcome.text))
        }
        return (updated, nil)
    }

    private func scanText(
        _ text: String,
        role: ChatMessageRole,
        messageIndex: Int,
        entries: [ControlTokenEntry],
        policy: ControlTokenPolicy
    ) -> (text: String, detections: [ControlTokenDetection], extractedReasoning: ReasoningPolicy?, rejection: BasaltError?) {
        guard !text.isEmpty else { return (text, [], nil, nil) }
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
                if roleAction == .reject {
                    detections.append(ControlTokenDetection(
                        role: role, messageIndex: messageIndex, token: entry.token,
                        family: entry.family, kind: entry.kind, actionTaken: .reject))
                    return (text, detections, nil, Self.rejectionError(entry: entry, role: role, messageIndex: messageIndex))
                }
                let action = Self.resolveAction(entry: entry, roleAction: roleAction, allowDirective: allowDirective)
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
        return (current, detections, extractedReasoning, nil)
    }
}

extension ControlTokenGuard {
    private static func sortedTokens(_ tokens: Set<String>) -> [String] {
        tokens.sorted { lhs, rhs in
            if lhs.count != rhs.count { return lhs.count > rhs.count }
            return lhs < rhs
        }
    }

    private static func resolvedEntries(
        from discovered: [DiscoveredControlToken],
        preferredFamily: ControlTokenFamily
    ) -> [ResolvedControlTokenEntry] {
        discovered.map { item in
            let known = ControlTokenCatalog.lookup(item.token, preferredFamily: preferredFamily)
            let entry = ControlTokenEntry(
                token: item.token,
                family: known?.family ?? preferredFamily,
                kind: known?.kind ?? .reservedControl,
                requiresWordBoundary: known?.requiresWordBoundary ?? false
            )
            return ResolvedControlTokenEntry(entry, tokenId: item.tokenId, source: .dynamicTokenizer)
        }
    }

    private static func rejectionError(
        entry: ControlTokenEntry,
        role: ChatMessageRole,
        messageIndex: Int
    ) -> BasaltError {
        .invalidRequestStructure(
            details: "Rejected control token '\(entry.token)' (family: \(entry.family.rawValue), kind: \(entry.kind.rawValue)) in \(role.rawValue) message \(messageIndex)"
        )
    }

    private static func resolveAction(
        entry: ControlTokenEntry,
        roleAction: ControlTokenAction,
        allowDirective: Bool
    ) -> ControlTokenAction {
        if allowDirective, entry.isWordBoundaryDirective {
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
}

extension ControlTokenGuard {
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
