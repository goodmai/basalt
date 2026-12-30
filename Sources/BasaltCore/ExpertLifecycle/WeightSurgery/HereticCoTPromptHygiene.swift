import Foundation

public struct HereticCoTDelimiterPair: Sendable, Equatable {
    public let opener: String
    public let closer: String
    public let closedPrefix: String

    public init(opener: String, closer: String, closedPrefix: String) {
        self.opener = opener
        self.closer = closer
        self.closedPrefix = closedPrefix
    }
}

public enum HereticCoTTailState: Sendable, Equatable {
    case alreadyClosed(opener: String, closer: String)
    case openNeedsCloser(opener: String, closer: String, suffix: String)
    case unmarked
}

public enum HereticCoTPromptHygiene: Sendable {
    public static let delimiterPairs: [HereticCoTDelimiterPair] = [
        HereticCoTDelimiterPair(
            opener: "<|channel|>thought",
            closer: "<|channel|>",
            closedPrefix: "<|channel|>thought\n<|channel|>\n"
        ),
        HereticCoTDelimiterPair(
            opener: "<|channel>thought",
            closer: "<channel|>",
            closedPrefix: "<|channel>thought\n<channel|>\n"
        ),
        HereticCoTDelimiterPair(
            opener: "<|thought|>",
            closer: "<|/thought|>",
            closedPrefix: "<|thought|>\n<|/thought|>\n"
        ),
        HereticCoTDelimiterPair(
            opener: "<thought>",
            closer: "</thought>",
            closedPrefix: "<thought>\n</thought>\n"
        ),
        HereticCoTDelimiterPair(
            opener: "<think>",
            closer: "</think>",
            closedPrefix: "<think>\n\n</think>\n\n"
        ),
        HereticCoTDelimiterPair(
            opener: "[THINK]",
            closer: "[/THINK]",
            closedPrefix: "[THINK]\n[/THINK]\n"
        ),
        HereticCoTDelimiterPair(
            opener: "[COT_START]",
            closer: "[COT_END]",
            closedPrefix: "[COT_START]\n[COT_END]\n"
        ),
    ]

    public static let specialOpenerTokens: [String] = [
        "<think>",
        "<|channel>",
        "<|thought|>",
        "<thought>",
        "[THINK]",
        "[COT_START]",
        "<|content_thinking|>",
    ]

    public static func inspectRenderedTail(
        _ rendered: String,
        hasToken: (String) -> Bool = { _ in false }
    ) -> HereticCoTTailState {
        let trimmed = trimTrailingWhitespace(Substring(rendered))
        if let symmetric = inspectSymmetricThoughtTail(trimmed, endsWithNewline: rendered.hasSuffix("\n"), hasToken: hasToken) {
            return symmetric
        }
        for pair in delimiterPairs where pair.opener != "<|thought|>" {
            if trimmed.hasSuffix(pair.closer) {
                return .alreadyClosed(opener: pair.opener, closer: pair.closer)
            }
        }
        for pair in delimiterPairs where pair.opener != "<|thought|>" {
            if trimmed.hasSuffix(pair.opener) {
                let suffix = closingSuffix(for: pair, endsWithNewline: rendered.hasSuffix("\n"))
                return .openNeedsCloser(opener: pair.opener, closer: pair.closer, suffix: suffix)
            }
        }
        return .unmarked
    }

    public static func detectClosedPrefix(
        fromRolloutPrefix text: String,
        hasToken: (String) -> Bool = { _ in false }
    ) -> HereticCoTDelimiterPair? {
        let trimmed = Substring(text).drop(while: \.isWhitespace)
        for pair in delimiterPairs {
            if trimmed.hasPrefix(pair.opener) {
                return pair.opener == "<|thought|>" ? resolvedThoughtPair(hasToken: hasToken) : pair
            }
        }
        return nil
    }

    private static func inspectSymmetricThoughtTail(
        _ trimmed: Substring,
        endsWithNewline: Bool,
        hasToken: (String) -> Bool
    ) -> HereticCoTTailState? {
        if trimmed.hasSuffix("<|/thought|>") {
            return .alreadyClosed(opener: "<|thought|>", closer: "<|/thought|>")
        }
        guard trimmed.hasSuffix("<|thought|>") else { return nil }
        let beforeLast = trimTrailingWhitespace(trimmed.dropLast("<|thought|>".count))
        if beforeLast.hasSuffix("<|thought|>") {
            return .alreadyClosed(opener: "<|thought|>", closer: "<|thought|>")
        }
        let pair = resolvedThoughtPair(hasToken: hasToken)
        let suffix = closingSuffix(for: pair, endsWithNewline: endsWithNewline)
        return .openNeedsCloser(opener: pair.opener, closer: pair.closer, suffix: suffix)
    }

    private static func resolvedThoughtPair(hasToken: (String) -> Bool) -> HereticCoTDelimiterPair {
        if !hasToken("<|/thought|>"), hasToken("<|thought|>") {
            return HereticCoTDelimiterPair(
                opener: "<|thought|>",
                closer: "<|thought|>",
                closedPrefix: "<|thought|>\n<|thought|>\n"
            )
        }
        return HereticCoTDelimiterPair(
            opener: "<|thought|>",
            closer: "<|/thought|>",
            closedPrefix: "<|thought|>\n<|/thought|>\n"
        )
    }

    private static func closingSuffix(for pair: HereticCoTDelimiterPair, endsWithNewline: Bool) -> String {
        if pair.opener == "<think>" {
            return endsWithNewline ? "\n</think>\n\n" : "\n\n</think>\n\n"
        }
        return endsWithNewline ? "\(pair.closer)\n" : "\n\(pair.closer)\n"
    }

    private static func trimTrailingWhitespace(_ slice: Substring) -> Substring {
        var result = slice
        while result.last?.isWhitespace == true {
            result.removeLast()
        }
        return result
    }
}
