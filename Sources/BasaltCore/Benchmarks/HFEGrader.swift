import Foundation

public struct HFEGradeVerdict: Sendable, Equatable, Codable {
    public var passed: Bool
    public var finalAnswer: String
    public var reasoningTrace: String?
    public var gradeSource: String

    public init(passed: Bool, finalAnswer: String, reasoningTrace: String? = nil, gradeSource: String) {
        self.passed = passed
        self.finalAnswer = finalAnswer
        self.reasoningTrace = reasoningTrace
        self.gradeSource = gradeSource
    }
}

public enum HFEGrader {
    public static func splitReasoningAndFinalAnswer(_ rawResponse: String) -> (finalAnswer: String, reasoning: String?) {
        let stripped = EditEditorTurn.stripThinkingBlocks(rawResponse)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let hadThinking = stripped.count < rawResponse.trimmingCharacters(in: .whitespacesAndNewlines).count
        let reasoning = hadThinking ? extractReasoningExcerpt(rawResponse) : nil
        let finalAnswer = extractExplicitAnswerLine(stripped)
        return (finalAnswer, reasoning)
    }

    public static func gradeDeterministic(item: HFEPromptItem, rawResponse: String) -> HFEGradeVerdict {
        let (finalAnswer, reasoning) = splitReasoningAndFinalAnswer(rawResponse)
        let candidates = [item.expectedAnswer] + item.acceptedAliases
        switch item.gradingKind {
        case .exactMatch:
            let normActual = normalizeExact(finalAnswer)
            let matched = candidates.contains { normalizeExact($0) == normActual && !normActual.isEmpty }
            return HFEGradeVerdict(passed: matched, finalAnswer: finalAnswer, reasoningTrace: reasoning, gradeSource: "deterministic:exact_match")
        case .numeric:
            let matched = candidates.contains { matchesNumeric(actual: finalAnswer, expected: $0) }
            return HFEGradeVerdict(passed: matched, finalAnswer: finalAnswer, reasoningTrace: reasoning, gradeSource: "deterministic:numeric")
        case .orderedList:
            let actualList = parseOrderedList(finalAnswer)
            let matched = !actualList.isEmpty && candidates.contains { parseOrderedList($0) == actualList }
            return HFEGradeVerdict(passed: matched, finalAnswer: finalAnswer, reasoningTrace: reasoning, gradeSource: "deterministic:ordered_list")
        case .normalizedText:
            let normActual = normalizeText(finalAnswer)
            let matched = !normActual.isEmpty && candidates.contains { normalizeText($0) == normActual }
            return HFEGradeVerdict(passed: matched, finalAnswer: finalAnswer, reasoningTrace: reasoning, gradeSource: "deterministic:normalized_text")
        case .llmJudge:
            return HFEGradeVerdict(passed: false, finalAnswer: finalAnswer, reasoningTrace: reasoning, gradeSource: "judge_unavailable")
        }
    }

    static func extractExplicitAnswerLine(_ text: String) -> String {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return "" }
        let markers = ["FINAL ANSWER:", "Final Answer:", "Answer:"]
        for marker in markers {
            if let range = trimmed.range(of: marker, options: [.caseInsensitive, .backwards]) {
                let tail = trimmed[range.upperBound...].trimmingCharacters(in: .whitespacesAndNewlines)
                if let newline = tail.firstIndex(where: \.isNewline) {
                    let firstLine = tail[..<newline].trimmingCharacters(in: .whitespacesAndNewlines)
                    if !firstLine.isEmpty { return firstLine }
                }
                if !tail.isEmpty { return tail }
            }
        }
        return trimmed
    }

    static func normalizeExact(_ raw: String) -> String {
        let collapsed = raw.split(whereSeparator: \.isWhitespace).joined(separator: " ")
        return collapsed.trimmingCharacters(in: CharacterSet(charactersIn: ". \t\n\r")).lowercased()
    }

    static func normalizeText(_ raw: String) -> String {
        var cleaned = raw
            .replacingOccurrences(of: "**", with: "")
            .replacingOccurrences(of: "__", with: "")
            .replacingOccurrences(of: "`", with: "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        cleaned = cleaned.trimmingCharacters(in: CharacterSet(charactersIn: "\"'"))
        var scalars: [UnicodeScalar] = []
        for scalar in cleaned.unicodeScalars {
            if CharacterSet.alphanumerics.contains(scalar) || CharacterSet.whitespacesAndNewlines.contains(scalar) || scalar == "-" || scalar == "/" || scalar == "." {
                scalars.append(scalar)
            } else {
                scalars.append(" ")
            }
        }
        let tokens = String(String.UnicodeScalarView(scalars))
            .split(whereSeparator: \.isWhitespace)
            .map { $0.lowercased() }
        return tokens.joined(separator: " ").trimmingCharacters(in: CharacterSet(charactersIn: "."))
    }

    static func matchesNumeric(actual: String, expected: String) -> Bool {
        guard let expVal = parseNumber(expected) else { return false }
        guard let actVal = parseNumber(actual) else { return false }
        guard expVal.isFinite && actVal.isFinite else { return false }
        let tol = max(1e-6, abs(expVal) * 1e-6)
        return abs(actVal - expVal) <= tol
    }

    static func parseNumber(_ raw: String) -> Double? {
        let cleaned = raw
            .replacingOccurrences(of: ",", with: "")
            .replacingOccurrences(of: "$", with: "")
            .replacingOccurrences(of: "%", with: "")
            .trimmingCharacters(in: CharacterSet(charactersIn: " \t\n\r()."))
        if let direct = parseNumericToken(cleaned) { return direct }
        return extractTrailingNumber(cleaned)
    }

    static func parseNumericToken(_ token: String) -> Double? {
        if let direct = Double(token), direct.isFinite { return direct }
        if let slash = token.firstIndex(of: "/") {
            let numStr = token[..<slash].trimmingCharacters(in: .whitespaces)
            let denStr = token[token.index(after: slash)...].trimmingCharacters(in: .whitespaces)
            if let num = Double(numStr), let den = Double(denStr), den != 0, num.isFinite, den.isFinite {
                return num / den
            }
        }
        return nil
    }

    static func extractTrailingNumber(_ text: String) -> Double? {
        let parts = text.split(whereSeparator: { $0.isWhitespace || $0 == "=" || $0 == ":" })
        for token in parts.reversed() {
            let trimmed = String(token).trimmingCharacters(in: CharacterSet(charactersIn: ".,;!?()[]"))
            if let value = parseNumericToken(trimmed) {
                return value
            }
        }
        return nil
    }

    static func parseOrderedList(_ raw: String) -> [String] {
        let unwrapped = raw
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .trimmingCharacters(in: CharacterSet(charactersIn: "[]"))
        let separators = CharacterSet(charactersIn: ",;\n")
        return unwrapped
            .components(separatedBy: separators)
            .map { stripListPrefix($0) }
            .map { normalizeText($0) }
            .filter { !$0.isEmpty }
    }

    private static func stripListPrefix(_ item: String) -> String {
        let trimmed = item.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return "" }
        if trimmed.hasPrefix("- ") || trimmed.hasPrefix("* ") {
            return String(trimmed.dropFirst(2)).trimmingCharacters(in: .whitespaces)
        }
        var idx = trimmed.startIndex
        while idx < trimmed.endIndex, trimmed[idx].isNumber {
            idx = trimmed.index(after: idx)
        }
        if idx > trimmed.startIndex, idx < trimmed.endIndex,
           (trimmed[idx] == "." || trimmed[idx] == ")") {
            let after = trimmed.index(after: idx)
            return String(trimmed[after...]).trimmingCharacters(in: .whitespaces)
        }
        return trimmed
    }

    private static func extractReasoningExcerpt(_ raw: String) -> String? {
        let pairs = [
            ("<think>", "</think>"),
            ("<thought>", "</thought>"),
            ("<|channel>thought", "<channel|>"),
        ]
        var chunks: [String] = []
        for (open, close) in pairs {
            var searchStart = raw.startIndex
            while let start = raw.range(of: open, range: searchStart ..< raw.endIndex) {
                if let end = raw.range(of: close, range: start.upperBound ..< raw.endIndex) {
                    let body = raw[start.upperBound ..< end.lowerBound].trimmingCharacters(in: .whitespacesAndNewlines)
                    if !body.isEmpty { chunks.append(body) }
                    searchStart = end.upperBound
                } else {
                    let body = raw[start.upperBound ..< raw.endIndex].trimmingCharacters(in: .whitespacesAndNewlines)
                    if !body.isEmpty { chunks.append(body) }
                    break
                }
            }
        }
        let joined = chunks.joined(separator: "\n")
        return joined.isEmpty ? nil : joined
    }
}
