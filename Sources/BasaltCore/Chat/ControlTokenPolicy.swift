import Foundation

public typealias ChatMessageRole = ChatMessageInput.Role

public enum ControlTokenFamily: String, Sendable, Equatable, Hashable, CaseIterable, Codable {
    case gemma
    case qwen
    case alice
    case gigaChat = "gigachat"
    case harmony
    case deepseek
    case glm
    case llama
    case mistral
    case cohere
    case granite
    case nemotron
    case multimodalSpeech = "multimodal_speech"
    case generic

    public static let allKnown: Set<ControlTokenFamily> = Set(Self.allCases.filter { $0 != .generic })

    public static func detect(
        profileName: String?,
        modelType: String?,
        addedTokens: [String] = []
    ) -> ControlTokenFamily {
        detect(modelType: modelType, modelID: nil, profileName: profileName, addedTokens: addedTokens)
    }

    public static func detect(
        modelType: String?,
        modelID: String? = nil,
        profileName: String? = nil,
        addedTokens: [String] = []
    ) -> ControlTokenFamily {
        if let fromProfile = detectIdentifier(profileName) {
            return fromProfile
        }
        if let fromModelType = detectIdentifier(modelType) {
            return fromModelType
        }
        if let fromModelID = detectIdentifier(modelID) {
            return fromModelID
        }
        return detectAddedTokens(addedTokens)
    }

    private static let identifierRules: [(substrings: [String], wordPrefixes: [String], family: ControlTokenFamily)] = [
        (["gemma"], [], .gemma),
        (["qwen_omni", "qwen2_5_omni", "qwen3_omni", "qwen-omni", "qwen2.5-omni", "qwen3-omni"], [], .multimodalSpeech),
        (["qwen"], [], .qwen),
        (["alice", "yandex"], [], .alice),
        (["gigachat"], [], .gigaChat),
        (["gpt_oss", "gpt-oss", "harmony"], [], .harmony),
        (["deepseek", "kimi", "moonshot"], [], .deepseek),
        (["chatglm", "glm"], [], .glm),
        (["cohere_asr", "cohere-asr", "flung", "llada", "diffucoder", "whisper", "parakeet", "moshi", "mimi", "modernbert", "siglip", "sam3"], [], .multimodalSpeech),
        (["cohere", "command"], ["aya"], .cohere),
        (["granite"], [], .granite),
        (["llama", "minicpm", "nanbeige", "lumine", "slonik", "inkling"], [], .llama),
        (["mistral", "devstral", "mixtral", "ministral", "codestral", "pixtral"], [], .mistral),
        (["nemotron", "lfm2", "lfm3", "phi4", "phi-4", "hunyuan", "baichuan", "internlm", "stepfun", "bailing"], ["ling", "step"], .nemotron),
    ]

    private static let addedTokenRules: [(markers: Set<String>, family: ControlTokenFamily)] = [
        (["<start_of_turn>", "<end_of_turn>", "<|turn>", "<turn|>", "<|channel>"], .gemma),
        (["<|role_sep|>", "<|message_sep|>", "<|function_call|>", "<|function_result|>"], .gigaChat),
        (["[COT_START]", "[COT_END]", "[TOOL_CALL_START]", "[TOOL_RESULT_START]"], .alice),
        (["<|constrain|>", "<|message|>", "<|return|>"], .harmony),
        (["<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<｜User｜>", "<｜Assistant｜>", "<｜fim▁begin｜>", "<|im_middle|>", "<|tool_calls_section_begin|>"], .deepseek),
        (["[gMASK]", "<sop>", "<|observation|>", "<|begin_of_box|>"], .glm),
        (["<|begin_of_text|>", "<|start_header_id|>", "<|eot_id|>", "<|header_start|>", "<|python_tag|>"], .llama),
        (["[INST]", "[/INST]", "[TOOL_CALLS]", "[THINK]"], .mistral),
        (["<|START_OF_TURN_TOKEN|>", "<|END_OF_TURN_TOKEN|>", "<|START_THINKING|>", "<|START_ACTION|>"], .cohere),
        (["<|start_of_role|>", "<|end_of_role|>", "<doctag>"], .granite),
        (["<|mdm_mask|>", "<|startoftranscript|>", "<|transcribe|>", "<|audio_bos|>", "<|pnc|>", "<|itn|>"], .multimodalSpeech),
        (["<extra_id_0>", "<extra_id_1>", "<|tool_call_start|>", "<|tool_call_end|>"], .nemotron),
        (["<|im_start|>", "<|im_end|>"], .qwen),
    ]

    private static func detectIdentifier(_ raw: String?) -> ControlTokenFamily? {
        guard let normalized = raw?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
              !normalized.isEmpty, normalized != "generic" else {
            return nil
        }
        let components = normalized.split(whereSeparator: { !$0.isLetter && !$0.isNumber }).map(String.init)
        for rule in identifierRules {
            if rule.substrings.contains(where: { normalized.contains($0) }) {
                return rule.family
            }
            if matchesWordPrefix(rule.wordPrefixes, components: components) {
                return rule.family
            }
        }
        return nil
    }

    private static func matchesWordPrefix(_ prefixes: [String], components: [String]) -> Bool {
        for prefix in prefixes {
            for component in components {
                if component == prefix { return true }
                if component.hasPrefix(prefix), component.dropFirst(prefix.count).first?.isNumber == true {
                    return true
                }
            }
        }
        return false
    }

    private static func detectAddedTokens(_ addedTokens: [String]) -> ControlTokenFamily {
        let normalized = Set(addedTokens.map { $0.trimmingCharacters(in: .whitespacesAndNewlines) })
        for rule in addedTokenRules where !normalized.isDisjoint(with: rule.markers) {
            return rule.family
        }
        return .generic
    }
}

public enum ControlTokenKind: String, Sendable, Equatable, Hashable, CaseIterable, Codable {
    case turnDelimiter = "turn_delimiter"
    case thinkingDirective = "thinking_directive"
    case toolMarkup = "tool_markup"
    case mediaPlaceholder = "media_placeholder"
    case specialControl = "special_control"
    case fimInfill = "fim_infill"
    case diffusionMask = "diffusion_mask"
    case audioControl = "audio_control"
    case reservedControl = "reserved_control"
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
