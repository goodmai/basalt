import Foundation

public enum BasaltEnvironmentKey: String, Sendable, CaseIterable, Hashable {
    case apiKey = "BASALT_API_KEY"
    case strictNonHealthAuth = "BASALT_STRICT_AUTH"
    case hfToken = "HF_TOKEN"
    case hfHubToken = "HUGGING_FACE_HUB_TOKEN"
    case hfEndpoint = "HF_ENDPOINT"
    case msToken = "MODELSCOPE_API_TOKEN"
    case msEndpoint = "MODELSCOPE_ENDPOINT"
    case modelDirs = "BASALT_MODEL_DIRS"
    case tlsPort = "BASALT_TLS_PORT"
    case tlsCertPath = "BASALT_TLS_CERT"
    case tlsKeyPath = "BASALT_TLS_KEY"
    case tlsClientCAPath = "BASALT_TLS_CLIENT_CA"
    case tlsRequireClientCert = "BASALT_TLS_REQUIRE_CLIENT_CERT"
    case memoryGuardCeiling = "BASALT_MEMORY_GUARD_CEILING"
    case maxTopK = "BASALT_MAX_TOP_K"
    case maxLogprobs = "BASALT_MAX_LOGPROBS"
    case maxChoices = "BASALT_MAX_CHOICES"
    case grammarTimeoutMs = "BASALT_GRAMMAR_TIMEOUT_MS"
    case grammarMaxDepth = "BASALT_GRAMMAR_MAX_DEPTH"
    case grammarMaxDFAStates = "BASALT_GRAMMAR_MAX_DFA_STATES"
    case metricsCacheTTLMs = "BASALT_METRICS_CACHE_TTL_MS"
    case launchHost = "BASALT_LAUNCH_HOST"
    case launchPort = "BASALT_LAUNCH_PORT"
    case allowPrivateMultimodalURLs = "BASALT_ALLOW_PRIVATE_MULTIMODAL_URLS"
    case strictUnreadCheck = "BASALT_STRICT_UNREAD_CHECK"
    case postizBaseURL = "BASALT_POSTIZ_BASE_URL"
    case playStrategyTokenLower = "ps_token"
    case playStrategyTokenUpper = "PS_TOKEN"
    case playStrategyTokenFull = "PLAYSTRATEGY_TOKEN"

    public var isSecret: Bool {
        switch self {
        case .apiKey, .hfToken, .hfHubToken, .msToken,
             .playStrategyTokenLower, .playStrategyTokenUpper, .playStrategyTokenFull:
            true
        case .strictNonHealthAuth, .hfEndpoint, .msEndpoint, .modelDirs,
             .tlsPort, .tlsCertPath, .tlsKeyPath, .tlsClientCAPath, .tlsRequireClientCert,
             .memoryGuardCeiling, .maxTopK, .maxLogprobs, .maxChoices,
             .grammarTimeoutMs, .grammarMaxDepth, .grammarMaxDFAStates,
             .metricsCacheTTLMs, .launchHost, .launchPort, .allowPrivateMultimodalURLs, .strictUnreadCheck, .postizBaseURL:
            false
        }
    }
}

public struct BasaltEnvironment: Sendable, Equatable {
    private let values: [String: String]

    public static var processValues: [String: String] { ProcessInfo.processInfo.environment }

    public init(_ values: [String: String] = BasaltEnvironment.processValues) {
        self.values = values
    }

    public static var live: BasaltEnvironment {
        BasaltEnvironment()
    }

    public func string(_ key: BasaltEnvironmentKey) -> String? {
        guard let raw = values[key.rawValue] else { return nil }
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? nil : trimmed
    }

    public func int(_ key: BasaltEnvironmentKey, default fallback: Int, clamping bounds: ClosedRange<Int>) -> Int {
        guard let raw = string(key), let parsed = Int(raw) else { return fallback }
        return min(bounds.upperBound, max(bounds.lowerBound, parsed))
    }

    public func optionalInt(_ key: BasaltEnvironmentKey, in bounds: ClosedRange<Int>) -> Int? {
        guard let raw = string(key), let parsed = Int(raw), bounds.contains(parsed) else { return nil }
        return parsed
    }

    public func double(_ key: BasaltEnvironmentKey, default fallback: Double, clamping bounds: ClosedRange<Double>) -> Double {
        guard let raw = string(key), let parsed = Double(raw), parsed.isFinite else { return fallback }
        return min(bounds.upperBound, max(bounds.lowerBound, parsed))
    }

    public func bool(_ key: BasaltEnvironmentKey, default fallback: Bool = false) -> Bool {
        guard let raw = string(key)?.lowercased() else { return fallback }
        switch raw {
        case "1", "true", "yes", "on": return true
        case "0", "false", "no", "off": return false
        default: return fallback
        }
    }

    public func paths(_ key: BasaltEnvironmentKey) -> [String] {
        guard let raw = string(key) else { return [] }
        return raw.split(separator: ":").map {
            String($0).trimmingCharacters(in: .whitespacesAndNewlines)
        }.filter { !$0.isEmpty }
    }

    public func filtered(keys: Set<String>) -> [String: String] {
        values.filter { keys.contains($0.key) && !$0.value.isEmpty }
    }

    public var apiKey: String? { string(.apiKey) }
    public var strictNonHealthAuth: Bool { bool(.strictNonHealthAuth, default: false) }
    public var hfEndpoint: String? { string(.hfEndpoint) }
    public var msEndpoint: String? { string(.msEndpoint) }
    public var msToken: String? { string(.msToken) }
    public var playStrategyToken: String? {
        string(.playStrategyTokenLower) ?? string(.playStrategyTokenUpper) ?? string(.playStrategyTokenFull)
    }
    public var modelDirectories: [String] { paths(.modelDirs) }
    public var tlsPort: Int? { optionalInt(.tlsPort, in: 1 ... 65_535) }
    public var tlsCertPath: String? { string(.tlsCertPath) }
    public var tlsKeyPath: String? { string(.tlsKeyPath) }
    public var tlsClientCAPath: String? { string(.tlsClientCAPath) }
    public var tlsRequireClientCert: Bool { bool(.tlsRequireClientCert, default: false) }
    public var memoryGuardCeiling: Double { double(.memoryGuardCeiling, default: 0.80, clamping: 0.25 ... 0.80) }
    public var maxTopK: Int { int(.maxTopK, default: 1000, clamping: 1 ... 10_000) }
    public var maxLogprobs: Int { int(.maxLogprobs, default: 20, clamping: 0 ... 20) }
    public var maxChoices: Int { int(.maxChoices, default: 16, clamping: 1 ... 16) }
    public var grammarTimeoutMs: Int { int(.grammarTimeoutMs, default: 2_000, clamping: 50 ... 30_000) }
    public var grammarMaxDepth: Int { int(.grammarMaxDepth, default: 64, clamping: 8 ... 128) }
    public var grammarMaxDFAStates: Int { int(.grammarMaxDFAStates, default: 65_536, clamping: 256 ... 262_144) }
    public var metricsCacheTTLMs: Int { int(.metricsCacheTTLMs, default: 250, clamping: 0 ... 60_000) }
    public var strictUnreadCheck: Bool { bool(.strictUnreadCheck, default: true) }
    public var postizBaseURL: String? { string(.postizBaseURL) }

    public func redactedSummary() -> [String: String] {
        var summary: [String: String] = [:]
        for key in BasaltEnvironmentKey.allCases {
            guard let val = string(key) else { continue }
            summary[key.rawValue] = key.isSecret ? "[REDACTED]" : val
        }
        return summary
    }
}
