import Foundation

public enum WebAdminScope: String, Codable, Sendable, CaseIterable, Equatable {
    case preset
    case global
    case model
}

public enum WebAdminReasoningEffort: String, Codable, Sendable, CaseIterable, Equatable {
    case none
    case low
    case medium
    case high
}

public enum WebAdminTheme: String, Codable, Sendable, CaseIterable, Equatable {
    case system
    case light
    case dark
}

public struct WebAdminFieldError: Codable, Sendable, Equatable {
    public let field: String
    public let message: String

    public init(field: String, message: String) {
        self.field = field
        self.message = message
    }
}

public struct WebAdminModelPin: Codable, Sendable, Equatable {
    public var modelId: String
    public var pinned: Bool
    public var ttlSeconds: Int
    public var exposeAsModel: String?

    public init(modelId: String, pinned: Bool = false, ttlSeconds: Int = 1800, exposeAsModel: String? = nil) {
        self.modelId = modelId
        self.pinned = pinned
        self.ttlSeconds = ttlSeconds
        self.exposeAsModel = exposeAsModel
    }

    enum CodingKeys: String, CodingKey {
        case modelId = "model_id"
        case pinned
        case ttlSeconds = "ttl_seconds"
        case exposeAsModel = "expose_as_model"
    }
}

public struct WebAdminSettings: Codable, Sendable, Equatable {
    public static let supportedLocales: Set<String> = [
        "en", "ru", "zh", "es", "fr", "ja", "de", "ko", "id", "ar", "sw", "pt"
    ]
    public static let maxAllowedTokens = 1_048_576
    public static let maxAllowedMemoryMB = 4_194_304
    public static let maxAllowedTTLSeconds = 604_800
    public static let maxToolResultTokens = 262_144

    public var scope: WebAdminScope = .global
    public var activeProfile: String = "balanced"
    public var reasoningEffort: WebAdminReasoningEffort = .medium
    public var maxTokens: Int = 8192
    public var thinkingBudget: Int = 2048
    public var limitToolResultTokens: Int = 16384
    public var hotRAMLimitMB: Int = 4096
    public var coldSSDLimitMB: Int = 16384
    public var kvQuantBits: Int = 8
    public var preferFusedKernels: Bool = true
    public var adaptiveThinkingBudget: Bool = false
    public var enableWebSearch: Bool = false
    public var enableMCPTools: Bool = true
    public var exposeAsModel: String?
    public var defaultModelTTLSeconds: Int = 1800
    public var modelPins: [WebAdminModelPin] = []
    public var theme: WebAdminTheme = .system
    public var locale: String = "en"

    public init() {}

    public static func optimal(physicalMemoryBytes: Int64) -> WebAdminSettings {
        let totalMB = max(4096, Int(physicalMemoryBytes / (1024 * 1024)))
        let hotBudget = min(32768, max(1024, totalMB / 6))
        var settings = WebAdminSettings()
        settings.scope = .preset
        settings.activeProfile = "optimal"
        settings.maxTokens = 16384
        settings.thinkingBudget = 4096
        settings.limitToolResultTokens = 24576
        settings.hotRAMLimitMB = hotBudget
        settings.coldSSDLimitMB = hotBudget * 4
        settings.adaptiveThinkingBudget = true
        settings.defaultModelTTLSeconds = 3600
        return settings
    }

    public func validate() -> [WebAdminFieldError] {
        var errors: [WebAdminFieldError] = []
        validateProfileAndTokens(&errors)
        validateMemoryAndAcceleration(&errors)
        validateAliasesAndPins(&errors)
        if !Self.supportedLocales.contains(locale) {
            errors.append(WebAdminFieldError(field: "locale", message: "unsupported locale '\(locale)'"))
        }
        return errors
    }

    private func validateProfileAndTokens(_ errors: inout [WebAdminFieldError]) {
        let trimmedProfile = activeProfile.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmedProfile.isEmpty || trimmedProfile.count > 64 || !Self.isSafeSlug(trimmedProfile) {
            errors.append(WebAdminFieldError(field: "active_profile", message: "active_profile must be a 1..64 char slug"))
        }
        if maxTokens < 1 || maxTokens > Self.maxAllowedTokens {
            errors.append(WebAdminFieldError(field: "max_tokens", message: "max_tokens must be in 1...\(Self.maxAllowedTokens)"))
        }
        if thinkingBudget < 0 || thinkingBudget > Self.maxAllowedTokens {
            errors.append(WebAdminFieldError(field: "thinking_budget", message: "thinking_budget must be in 0...\(Self.maxAllowedTokens)"))
        } else if thinkingBudget > maxTokens {
            errors.append(WebAdminFieldError(field: "thinking_budget", message: "thinking_budget must not exceed max_tokens"))
        }
        if limitToolResultTokens < 256 || limitToolResultTokens > Self.maxToolResultTokens {
            errors.append(WebAdminFieldError(field: "limit_tool_result_tokens", message: "limit_tool_result_tokens must be in 256...\(Self.maxToolResultTokens)"))
        }
    }

    private func validateMemoryAndAcceleration(_ errors: inout [WebAdminFieldError]) {
        if hotRAMLimitMB < 0 || hotRAMLimitMB > Self.maxAllowedMemoryMB {
            errors.append(WebAdminFieldError(field: "hot_ram_limit_mb", message: "hot_ram_limit_mb must be in 0...\(Self.maxAllowedMemoryMB)"))
        }
        if coldSSDLimitMB < 0 || coldSSDLimitMB > Self.maxAllowedMemoryMB {
            errors.append(WebAdminFieldError(field: "cold_ssd_limit_mb", message: "cold_ssd_limit_mb must be in 0...\(Self.maxAllowedMemoryMB)"))
        }
        if ![4, 8, 16].contains(kvQuantBits) {
            errors.append(WebAdminFieldError(field: "kv_quant_bits", message: "kv_quant_bits must be 4, 8, or 16"))
        }
        if defaultModelTTLSeconds < 0 || defaultModelTTLSeconds > Self.maxAllowedTTLSeconds {
            errors.append(WebAdminFieldError(field: "default_model_ttl_seconds", message: "default_model_ttl_seconds must be in 0...\(Self.maxAllowedTTLSeconds)"))
        }
    }

    private func validateAliasesAndPins(_ errors: inout [WebAdminFieldError]) {
        if let alias = exposeAsModel, !alias.isEmpty, !Self.isSafeModelAlias(alias) {
            errors.append(WebAdminFieldError(field: "expose_as_model", message: "expose_as_model contains invalid characters"))
        }
        if modelPins.count > 128 {
            errors.append(WebAdminFieldError(field: "model_pins", message: "model_pins must contain at most 128 entries"))
        }
        var seenIds: Set<String> = []
        for (idx, pin) in modelPins.enumerated() {
            if pin.modelId.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || pin.modelId.count > 160 {
                errors.append(WebAdminFieldError(field: "model_pins[\(idx)].model_id", message: "model_id must be 1..160 characters"))
            } else if !seenIds.insert(pin.modelId).inserted {
                errors.append(WebAdminFieldError(field: "model_pins[\(idx)].model_id", message: "duplicate model_id '\(pin.modelId)'"))
            }
            if pin.ttlSeconds < 0 || pin.ttlSeconds > Self.maxAllowedTTLSeconds {
                errors.append(WebAdminFieldError(field: "model_pins[\(idx)].ttl_seconds", message: "ttl_seconds must be in 0...\(Self.maxAllowedTTLSeconds)"))
            }
            if let alias = pin.exposeAsModel, !alias.isEmpty, !Self.isSafeModelAlias(alias) {
                errors.append(WebAdminFieldError(field: "model_pins[\(idx)].expose_as_model", message: "expose_as_model contains invalid characters"))
            }
        }
    }

    private static func isSafeSlug(_ value: String) -> Bool {
        value.unicodeScalars.allSatisfy { scalar in
            (scalar >= "a" && scalar <= "z")
                || (scalar >= "A" && scalar <= "Z")
                || (scalar >= "0" && scalar <= "9")
                || scalar == "-" || scalar == "_" || scalar == "."
        }
    }

    private static func isSafeModelAlias(_ value: String) -> Bool {
        guard value.count <= 128, !value.contains("..") else { return false }
        return value.unicodeScalars.allSatisfy { scalar in
            (scalar >= "a" && scalar <= "z")
                || (scalar >= "A" && scalar <= "Z")
                || (scalar >= "0" && scalar <= "9")
                || scalar == "-" || scalar == "_" || scalar == "." || scalar == "/" || scalar == ":"
        }
    }

    enum CodingKeys: String, CodingKey {
        case scope
        case activeProfile = "active_profile"
        case reasoningEffort = "reasoning_effort"
        case maxTokens = "max_tokens"
        case thinkingBudget = "thinking_budget"
        case limitToolResultTokens = "limit_tool_result_tokens"
        case hotRAMLimitMB = "hot_ram_limit_mb"
        case coldSSDLimitMB = "cold_ssd_limit_mb"
        case kvQuantBits = "kv_quant_bits"
        case preferFusedKernels = "prefer_fused_kernels"
        case adaptiveThinkingBudget = "adaptive_thinking_budget"
        case enableWebSearch = "enable_web_search"
        case enableMCPTools = "enable_mcp_tools"
        case exposeAsModel = "expose_as_model"
        case defaultModelTTLSeconds = "default_model_ttl_seconds"
        case modelPins = "model_pins"
        case theme
        case locale
    }
}
