import Foundation

public struct ExtractedToolCallEnvelope: Sendable, Equatable {
    public let reasoning: String?
    public let content: String
    public let toolCalls: [ToolCallOutput]
    public let finishReason: String
    public let hadToolCallInsideThink: Bool
}

public enum ThinkAwareToolCallExtractor {
    private static let thinkOpen = "<think>"
    private static let thinkClose = "</think>"
    private static let toolOpen = "<tool_call>"
    private static let toolClose = "</tool_call>"

    public static func extract(
        rawOutput: String,
        requestedFinishReason: String = "stop"
    ) -> ExtractedToolCallEnvelope {
        var reasoningParts: [String] = []
        var visibleParts: [String] = []
        var foundCalls: [ToolCallOutput] = []
        var insideThinkHit = false

        var cursor = rawOutput.startIndex
        while cursor < rawOutput.endIndex {
            if let openRange = rawOutput.range(of: thinkOpen, range: cursor ..< rawOutput.endIndex) {
                let before = String(rawOutput[cursor ..< openRange.lowerBound])
                let outsideParsed = extractToolTags(from: before)
                if !outsideParsed.cleaned.isEmpty { visibleParts.append(outsideParsed.cleaned) }
                foundCalls.append(contentsOf: outsideParsed.calls)

                if let closeRange = rawOutput.range(of: thinkClose, range: openRange.upperBound ..< rawOutput.endIndex) {
                    let thinkBody = String(rawOutput[openRange.upperBound ..< closeRange.lowerBound])
                    let insideParsed = extractToolTags(from: thinkBody)
                    if !insideParsed.calls.isEmpty { insideThinkHit = true }
                    foundCalls.append(contentsOf: insideParsed.calls)
                    if !insideParsed.cleaned.isEmpty { reasoningParts.append(insideParsed.cleaned) }
                    cursor = closeRange.upperBound
                } else {
                    let unclosedBody = String(rawOutput[openRange.upperBound...])
                    let insideParsed = extractToolTags(from: unclosedBody)
                    if !insideParsed.calls.isEmpty { insideThinkHit = true }
                    foundCalls.append(contentsOf: insideParsed.calls)
                    if !insideParsed.cleaned.isEmpty { reasoningParts.append(insideParsed.cleaned) }
                    cursor = rawOutput.endIndex
                }
            } else {
                let rest = String(rawOutput[cursor...])
                let outsideParsed = extractToolTags(from: rest)
                if !outsideParsed.cleaned.isEmpty { visibleParts.append(outsideParsed.cleaned) }
                foundCalls.append(contentsOf: outsideParsed.calls)
                cursor = rawOutput.endIndex
            }
        }

        let validCalls = foundCalls.filter { !$0.name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }
        let finishReason = resolveFinishReason(requested: requestedFinishReason, validToolCount: validCalls.count)
        let reasoningText = reasoningParts.joined(separator: "\n").trimmingCharacters(in: .whitespacesAndNewlines)
        let contentText = visibleParts.joined().trimmingCharacters(in: .whitespacesAndNewlines)
        return ExtractedToolCallEnvelope(
            reasoning: reasoningText.isEmpty ? nil : reasoningText,
            content: contentText,
            toolCalls: validCalls,
            finishReason: finishReason,
            hadToolCallInsideThink: insideThinkHit
        )
    }

    public static func resolveFinishReason(requested: String, validToolCount: Int) -> String {
        if validToolCount > 0 { return "tool_calls" }
        if requested == "tool_calls" { return "stop" }
        return requested
    }

    private static func extractToolTags(from text: String) -> (cleaned: String, calls: [ToolCallOutput]) {
        var cleaned = ""
        var calls: [ToolCallOutput] = []
        var cursor = text.startIndex
        while let open = text.range(of: toolOpen, range: cursor ..< text.endIndex) {
            cleaned += text[cursor ..< open.lowerBound]
            guard let close = text.range(of: toolClose, range: open.upperBound ..< text.endIndex) else {
                cleaned += text[open.lowerBound...]
                cursor = text.endIndex
                break
            }
            let body = String(text[open.upperBound ..< close.lowerBound]).trimmingCharacters(in: .whitespacesAndNewlines)
            if let parsed = parseToolJSON(body) {
                calls.append(parsed)
            } else {
                cleaned += text[open.lowerBound ..< close.upperBound]
            }
            cursor = close.upperBound
        }
        if cursor < text.endIndex {
            cleaned += text[cursor...]
        }
        return (cleaned, calls)
    }

    private static func parseToolJSON(_ body: String) -> ToolCallOutput? {
        guard let data = body.data(using: .utf8),
              let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let name = object["name"] as? String,
              !name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            return nil
        }
        let argsString: String
        if let argsDict = object["arguments"] as? [String: Any],
           let encoded = try? JSONSerialization.data(withJSONObject: argsDict, options: [.sortedKeys, .withoutEscapingSlashes]) {
            argsString = String(decoding: encoded, as: UTF8.self)
        } else if let rawArgs = object["arguments"] as? String {
            argsString = rawArgs
        } else {
            argsString = "{}"
        }
        let id = (object["id"] as? String).flatMap { $0.isEmpty ? nil : $0 } ?? "call_\(UUID().uuidString.prefix(16))"
        return ToolCallOutput(id: id, name: name, arguments: argsString)
    }
}

public enum ReasoningWatchdogAction: Sendable, Equatable {
    case continueReasoning
    case forceCloseThink(reason: String)
    case abortDegenerate(reason: String)
}

public struct DegenerateReasoningWatchdog: Sendable, Equatable {
    public let maxReasoningTokens: Int
    public let ngramSize: Int
    public let repeatTriggerCount: Int
    public private(set) var seenTokens = 0
    private var recentWindow: [Int] = []
    private var ngramCounts: [[Int]: Int] = [:]

    public init(maxReasoningTokens: Int = 4096, ngramSize: Int = 4, repeatTriggerCount: Int = 5) {
        self.maxReasoningTokens = max(1, maxReasoningTokens)
        self.ngramSize = max(2, ngramSize)
        self.repeatTriggerCount = max(2, repeatTriggerCount)
    }

    public mutating func observe(tokenId: Int) -> ReasoningWatchdogAction {
        seenTokens += 1
        if seenTokens >= maxReasoningTokens {
            return .forceCloseThink(reason: "reasoning token budget \(maxReasoningTokens) exhausted")
        }
        recentWindow.append(tokenId)
        if recentWindow.count > 512 {
            recentWindow.removeFirst(recentWindow.count - 512)
        }
        if recentWindow.count >= ngramSize {
            let gram = Array(recentWindow.suffix(ngramSize))
            let count = (ngramCounts[gram] ?? 0) + 1
            ngramCounts[gram] = count
            if count >= repeatTriggerCount {
                return .abortDegenerate(reason: "degenerate \(ngramSize)-gram reasoning loop repeated \(count) times")
            }
        }
        return .continueReasoning
    }

    public static func safeUTF8Prefix(_ text: String, maxUTF8Bytes: Int) -> String {
        guard maxUTF8Bytes > 0 else { return "" }
        let utf8 = text.utf8
        guard utf8.count > maxUTF8Bytes else { return text }
        var count = 0
        var end = text.startIndex
        for idx in text.unicodeScalars.indices {
            let scalarLen = text.unicodeScalars[idx].utf8.count
            if count + scalarLen > maxUTF8Bytes { break }
            count += scalarLen
            end = text.unicodeScalars.index(after: idx)
        }
        return String(text[..<end])
    }
}
