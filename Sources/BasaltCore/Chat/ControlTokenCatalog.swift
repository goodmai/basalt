import Foundation

public struct ControlTokenEntry: Sendable, Equatable, Hashable {
    public let token: String
    public let family: ControlTokenFamily
    public let kind: ControlTokenKind
    public let requiresWordBoundary: Bool

    public init(
        token: String,
        family: ControlTokenFamily,
        kind: ControlTokenKind,
        requiresWordBoundary: Bool = false
    ) {
        self.token = token
        self.family = family
        self.kind = kind
        self.requiresWordBoundary = requiresWordBoundary
    }

    public var reasoningDirective: ReasoningPolicy? {
        guard kind == .thinkingDirective, requiresWordBoundary else { return nil }
        switch token {
        case "/think":
            return .effort("medium")
        case "/no_think":
            return .disabled
        default:
            return nil
        }
    }
}

public enum ControlTokenCatalog {
    public static let gemma: [ControlTokenEntry] = [
        ControlTokenEntry(token: "<start_of_turn>", family: .gemma, kind: .turnDelimiter),
        ControlTokenEntry(token: "<end_of_turn>", family: .gemma, kind: .turnDelimiter),
        ControlTokenEntry(token: "<|turn>", family: .gemma, kind: .turnDelimiter),
        ControlTokenEntry(token: "<turn|>", family: .gemma, kind: .turnDelimiter),
        ControlTokenEntry(token: "<|turn|>", family: .gemma, kind: .turnDelimiter),
        ControlTokenEntry(token: "<|thought|>", family: .gemma, kind: .thinkingDirective),
        ControlTokenEntry(token: "<|channel>", family: .gemma, kind: .thinkingDirective),
        ControlTokenEntry(token: "<channel|>", family: .gemma, kind: .thinkingDirective),
        ControlTokenEntry(token: "<|channel|>", family: .gemma, kind: .thinkingDirective),
        ControlTokenEntry(token: "<|think|>", family: .gemma, kind: .thinkingDirective),
        ControlTokenEntry(token: "<bos>", family: .gemma, kind: .specialControl),
        ControlTokenEntry(token: "<eos>", family: .gemma, kind: .specialControl),
        ControlTokenEntry(token: "<pad>", family: .gemma, kind: .specialControl),
        ControlTokenEntry(token: "<start_of_image>", family: .gemma, kind: .mediaPlaceholder),
        ControlTokenEntry(token: "<end_of_image>", family: .gemma, kind: .mediaPlaceholder),
        ControlTokenEntry(token: "<start_of_audio>", family: .gemma, kind: .mediaPlaceholder),
        ControlTokenEntry(token: "<end_of_audio>", family: .gemma, kind: .mediaPlaceholder),
        ControlTokenEntry(token: "<call|>", family: .gemma, kind: .toolMarkup),
        ControlTokenEntry(token: "<response|>", family: .gemma, kind: .toolMarkup),
        ControlTokenEntry(token: "<|call>", family: .gemma, kind: .toolMarkup),
        ControlTokenEntry(token: "<|response>", family: .gemma, kind: .toolMarkup),
    ]

    public static let qwen: [ControlTokenEntry] = [
        ControlTokenEntry(token: "<|im_start|>", family: .qwen, kind: .turnDelimiter),
        ControlTokenEntry(token: "<|im_end|>", family: .qwen, kind: .turnDelimiter),
        ControlTokenEntry(token: "<|endoftext|>", family: .qwen, kind: .turnDelimiter),
        ControlTokenEntry(token: "<think>", family: .qwen, kind: .thinkingDirective),
        ControlTokenEntry(token: "</think>", family: .qwen, kind: .thinkingDirective),
        ControlTokenEntry(token: "/no_think", family: .qwen, kind: .thinkingDirective, requiresWordBoundary: true),
        ControlTokenEntry(token: "/think", family: .qwen, kind: .thinkingDirective, requiresWordBoundary: true),
        ControlTokenEntry(token: "<tool_call>", family: .qwen, kind: .toolMarkup),
        ControlTokenEntry(token: "</tool_call>", family: .qwen, kind: .toolMarkup),
        ControlTokenEntry(token: "<tool_response>", family: .qwen, kind: .toolMarkup),
        ControlTokenEntry(token: "</tool_response>", family: .qwen, kind: .toolMarkup),
        ControlTokenEntry(token: "<|vision_start|>", family: .qwen, kind: .mediaPlaceholder),
        ControlTokenEntry(token: "<|vision_end|>", family: .qwen, kind: .mediaPlaceholder),
        ControlTokenEntry(token: "<|image_pad|>", family: .qwen, kind: .mediaPlaceholder),
        ControlTokenEntry(token: "<|video_pad|>", family: .qwen, kind: .mediaPlaceholder),
        ControlTokenEntry(token: "<|object_ref_start|>", family: .qwen, kind: .mediaPlaceholder),
        ControlTokenEntry(token: "<|object_ref_end|>", family: .qwen, kind: .mediaPlaceholder),
    ]

    public static let alice: [ControlTokenEntry] = [
        ControlTokenEntry(token: "<s>", family: .alice, kind: .turnDelimiter),
        ControlTokenEntry(token: "</s>", family: .alice, kind: .turnDelimiter),
        ControlTokenEntry(token: "[SEP]", family: .alice, kind: .turnDelimiter),
        ControlTokenEntry(token: "[CLS]", family: .alice, kind: .turnDelimiter),
        ControlTokenEntry(token: "[BOS]", family: .alice, kind: .turnDelimiter),
        ControlTokenEntry(token: "[EOS]", family: .alice, kind: .turnDelimiter),
        ControlTokenEntry(token: "\n\n user:", family: .alice, kind: .turnDelimiter),
        ControlTokenEntry(token: "\n\n assistant:", family: .alice, kind: .turnDelimiter),
        ControlTokenEntry(token: "[COT_START]", family: .alice, kind: .thinkingDirective),
        ControlTokenEntry(token: "[COT_END]", family: .alice, kind: .thinkingDirective),
        ControlTokenEntry(token: "[TOOL_CALL_START]", family: .alice, kind: .toolMarkup),
        ControlTokenEntry(token: "[TOOL_CALL_END]", family: .alice, kind: .toolMarkup),
        ControlTokenEntry(token: "[TOOL_RESULT_START]", family: .alice, kind: .toolMarkup),
        ControlTokenEntry(token: "[TOOL_RESULT_END]", family: .alice, kind: .toolMarkup),
    ]

    public static let gigaChat: [ControlTokenEntry] = [
        ControlTokenEntry(token: "<|role_sep|>", family: .gigaChat, kind: .turnDelimiter),
        ControlTokenEntry(token: "<|message_sep|>", family: .gigaChat, kind: .turnDelimiter),
        ControlTokenEntry(token: "<|system|>", family: .gigaChat, kind: .turnDelimiter),
        ControlTokenEntry(token: "<|user|>", family: .gigaChat, kind: .turnDelimiter),
        ControlTokenEntry(token: "<|assistant|>", family: .gigaChat, kind: .turnDelimiter),
        ControlTokenEntry(token: "<|im_start|>", family: .gigaChat, kind: .turnDelimiter),
        ControlTokenEntry(token: "<|im_end|>", family: .gigaChat, kind: .turnDelimiter),
        ControlTokenEntry(token: "<s>", family: .gigaChat, kind: .turnDelimiter),
        ControlTokenEntry(token: "</s>", family: .gigaChat, kind: .turnDelimiter),
        ControlTokenEntry(token: "<think>", family: .gigaChat, kind: .thinkingDirective),
        ControlTokenEntry(token: "</think>", family: .gigaChat, kind: .thinkingDirective),
        ControlTokenEntry(token: "<|function_call|>", family: .gigaChat, kind: .toolMarkup),
        ControlTokenEntry(token: "<|function_result|>", family: .gigaChat, kind: .toolMarkup),
        ControlTokenEntry(token: "<|audio|>", family: .gigaChat, kind: .mediaPlaceholder),
        ControlTokenEntry(token: "<|image|>", family: .gigaChat, kind: .mediaPlaceholder),
    ]

    public static func entries(for family: ControlTokenFamily) -> [ControlTokenEntry] {
        switch family {
        case .gemma:
            return sortedEntries(gemma)
        case .qwen:
            return sortedEntries(qwen)
        case .alice:
            return sortedEntries(alice)
        case .gigaChat:
            return sortedEntries(gigaChat)
        case .generic:
            return []
        }
    }

    public static func entries(
        for families: Set<ControlTokenFamily>,
        preferredFamily: ControlTokenFamily? = nil
    ) -> [ControlTokenEntry] {
        var orderedFamilies: [ControlTokenFamily] = []
        if let preferredFamily, families.contains(preferredFamily) {
            orderedFamilies.append(preferredFamily)
        }
        for family in ControlTokenFamily.allCases where families.contains(family) && family != preferredFamily {
            orderedFamilies.append(family)
        }
        var byToken: [String: ControlTokenEntry] = [:]
        for family in orderedFamilies {
            for entry in entries(for: family) where byToken[entry.token] == nil {
                byToken[entry.token] = entry
            }
        }
        return sortedEntries(Array(byToken.values))
    }

    public static func lookup(
        _ token: String,
        preferredFamily: ControlTokenFamily? = nil
    ) -> ControlTokenEntry? {
        if let preferredFamily,
           let match = entries(for: preferredFamily).first(where: { $0.token == token }) {
            return match
        }
        for family in ControlTokenFamily.allCases where family != preferredFamily && family != .generic {
            if let match = entries(for: family).first(where: { $0.token == token }) {
                return match
            }
        }
        return nil
    }

    public static func sortedEntries(_ entries: [ControlTokenEntry]) -> [ControlTokenEntry] {
        entries.sorted { lhs, rhs in
            if lhs.token.count != rhs.token.count {
                return lhs.token.count > rhs.token.count
            }
            return lhs.token < rhs.token
        }
    }
}
