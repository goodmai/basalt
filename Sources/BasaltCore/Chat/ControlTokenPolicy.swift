import Foundation

public typealias ChatMessageRole = ChatMessageInput.Role

public enum ControlTokenFamily: String, Sendable, Equatable, Hashable, CaseIterable, Codable {
    case gemma
    case qwen
    case alice
    case gigaChat = "gigachat"
    case generic

    public static let allKnown: Set<ControlTokenFamily> = [.gemma, .qwen, .alice, .gigaChat]

    public static func detect(
        profileName: String?,
        modelType: String?,
        addedTokens: [String] = []
    ) -> ControlTokenFamily {
        if let fromProfile = detectIdentifier(profileName) {
            return fromProfile
        }
        if let fromModelType = detectIdentifier(modelType) {
            return fromModelType
        }
        return detectAddedTokens(addedTokens)
    }

    private static func detectIdentifier(_ raw: String?) -> ControlTokenFamily? {
        guard let normalized = raw?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
              !normalized.isEmpty, normalized != "generic" else {
            return nil
        }
        if normalized.contains("gemma") { return .gemma }
        if normalized.contains("qwen") { return .qwen }
        if normalized.contains("alice") || normalized.contains("yandex") { return .alice }
        if normalized.contains("gigachat") { return .gigaChat }
        return nil
    }

    private static func detectAddedTokens(_ addedTokens: [String]) -> ControlTokenFamily {
        let normalized = Set(addedTokens.map { $0.trimmingCharacters(in: .whitespacesAndNewlines) })
        if !normalized.isDisjoint(with: ["<start_of_turn>", "<end_of_turn>", "<|turn>", "<turn|>", "<|channel>"]) {
            return .gemma
        }
        if !normalized.isDisjoint(with: ["<|role_sep|>", "<|message_sep|>", "<|function_call|>", "<|function_result|>"]) {
            return .gigaChat
        }
        if !normalized.isDisjoint(with: ["[COT_START]", "[COT_END]", "[TOOL_CALL_START]", "[TOOL_RESULT_START]"]) {
            return .alice
        }
        if !normalized.isDisjoint(with: ["<|im_start|>", "<|im_end|>"]) {
            return .qwen
        }
        return .generic
    }
}

public enum ControlTokenKind: String, Sendable, Equatable, Hashable, Codable {
    case turnDelimiter = "turn_delimiter"
    case thinkingDirective = "thinking_directive"
    case toolMarkup = "tool_markup"
    case mediaPlaceholder = "media_placeholder"
    case specialControl = "special_control"
}

public enum ControlTokenAction: String, Sendable, Equatable, Hashable, CaseIterable, Codable {
    case neutralize
    case strip
    case reject
    case allow
}

public struct ControlTokenPolicy: Sendable, Equatable, Codable {
    public var userAction: ControlTokenAction
    public var systemAction: ControlTokenAction
    public var recognizeThinkingDirectives: Bool
    public var families: Set<ControlTokenFamily>

    public static let `default` = ControlTokenPolicy()

    public init(
        userAction: ControlTokenAction = .neutralize,
        systemAction: ControlTokenAction = .neutralize,
        recognizeThinkingDirectives: Bool = true,
        families: Set<ControlTokenFamily> = []
    ) {
        self.userAction = userAction
        self.systemAction = systemAction
        self.recognizeThinkingDirectives = recognizeThinkingDirectives
        self.families = families
    }

    public func action(for role: ChatMessageRole) -> ControlTokenAction {
        switch role {
        case .system:
            return systemAction
        case .user, .assistant, .tool:
            return userAction
        }
    }

    public static func parseAction(_ raw: String, field: String) throws(BasaltError) -> ControlTokenAction {
        let normalized = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard let action = ControlTokenAction(rawValue: normalized) else {
            let valid = ControlTokenAction.allCases.map(\.rawValue).joined(separator: ", ")
            throw .invalidRequestStructure(details: "\(field) must be one of \(valid); got '\(raw)'")
        }
        return action
    }

    public static func parseREST(user: String?, system: String?) throws(BasaltError) -> ControlTokenPolicy? {
        guard user != nil || system != nil else { return nil }
        let userAction: ControlTokenAction = if let user {
            try parseAction(user, field: "control_tokens_policy")
        } else {
            .neutralize
        }
        let systemAction: ControlTokenAction = if let system {
            try parseAction(system, field: "system_control_tokens_policy")
        } else {
            .neutralize
        }
        return ControlTokenPolicy(userAction: userAction, systemAction: systemAction)
    }
}

public struct ControlTokenDetection: Sendable, Equatable, Codable {
    public let role: ChatMessageRole
    public let messageIndex: Int
    public let token: String
    public let family: ControlTokenFamily
    public let kind: ControlTokenKind
    public let actionTaken: ControlTokenAction

    public init(
        role: ChatMessageRole,
        messageIndex: Int,
        token: String,
        family: ControlTokenFamily,
        kind: ControlTokenKind,
        actionTaken: ControlTokenAction
    ) {
        self.role = role
        self.messageIndex = messageIndex
        self.token = token
        self.family = family
        self.kind = kind
        self.actionTaken = actionTaken
    }
}

public struct ControlTokenScanReport: Sendable, Equatable {
    public let detections: [ControlTokenDetection]
    public let extractedReasoningPolicy: ReasoningPolicy?

    public static let empty = ControlTokenScanReport(detections: [], extractedReasoningPolicy: nil)

    public init(detections: [ControlTokenDetection], extractedReasoningPolicy: ReasoningPolicy? = nil) {
        self.detections = detections
        self.extractedReasoningPolicy = extractedReasoningPolicy
    }

    public var hasDetections: Bool { !detections.isEmpty }

    public var summary: String {
        guard !detections.isEmpty else { return "" }
        let items = detections.prefix(8).map {
            let display = $0.token.replacingOccurrences(of: "\n", with: "\\n")
            return "\($0.role.rawValue)[\($0.messageIndex)]:\(display)(\($0.family.rawValue)/\($0.kind.rawValue)->\($0.actionTaken.rawValue))"
        }
        let suffix = detections.count > 8 ? ", +\(detections.count - 8) more" : ""
        return "\(detections.count) control token(s): \(items.joined(separator: ", "))\(suffix)"
    }
}
