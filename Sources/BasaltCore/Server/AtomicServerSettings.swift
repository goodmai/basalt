import Foundation

public struct RuntimeServerSettings: Sendable, Equatable, Codable {
    public var host: String = "127.0.0.1"
    public var port: Int = 8080
    public var allowedOrigins: [String] = []
    public var modelDirs: [String] = []
    public var hfMirrorURL: String? = nil
    public var msMirrorURL: String? = nil
    public var memoryGuardCeiling: Double = IOGPUMemoryGuard.maxWiredFraction
    public var includeOllamaDiscovery: Bool = false
    public var includeLMStudioDiscovery: Bool = false
    public var strictNonHealthAuth: Bool = false

    public init(host: String = "127.0.0.1", port: Int = 8080, modelDirs: [String] = []) {
        self.host = host
        self.port = port
        self.modelDirs = modelDirs
    }
}

public struct SettingsPatch: Sendable, Equatable, Codable {
    public var host: String? = nil
    public var port: Int? = nil
    public var allowedOrigins: [String]? = nil
    public var modelDirs: [String]? = nil
    public var hfMirrorURL: String? = nil
    public var msMirrorURL: String? = nil
    public var memoryGuardCeiling: Double? = nil
    public var includeOllamaDiscovery: Bool? = nil
    public var includeLMStudioDiscovery: Bool? = nil
    public var strictNonHealthAuth: Bool? = nil

    enum CodingKeys: String, CodingKey {
        case host, port
        case allowedOrigins = "allowed_origins"
        case modelDirs = "model_dirs"
        case hfMirrorURL = "hf_mirror_url"
        case msMirrorURL = "ms_mirror_url"
        case memoryGuardCeiling = "memory_guard_ceiling"
        case includeOllamaDiscovery = "include_ollama_discovery"
        case includeLMStudioDiscovery = "include_lmstudio_discovery"
        case strictNonHealthAuth = "strict_non_health_auth"
    }

    public init(host: String? = nil, port: Int? = nil, memoryGuardCeiling: Double? = nil) {
        self.host = host
        self.port = port
        self.memoryGuardCeiling = memoryGuardCeiling
    }
}

public enum SettingsValidationError: Error, Sendable, Equatable, LocalizedError {
    case invalidField(field: String, reason: String)

    public var errorDescription: String? {
        switch self {
        case .invalidField(let field, let reason):
            "Invalid setting '\(field)': \(reason)"
        }
    }
}

public enum SettingsValidator {
    public static func validate(_ candidate: RuntimeServerSettings) throws(SettingsValidationError) {
        let host = candidate.host.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !host.isEmpty, !host.contains(where: \.isWhitespace) else {
            throw .invalidField(field: "host", reason: "must be a non-empty hostname or IP")
        }
        guard (1 ... 65_535).contains(candidate.port) else {
            throw .invalidField(field: "port", reason: "must be in 1...65535")
        }
        guard candidate.memoryGuardCeiling.isFinite,
              (0.25 ... IOGPUMemoryGuard.maxWiredFraction).contains(candidate.memoryGuardCeiling) else {
            throw .invalidField(field: "memory_guard_ceiling", reason: "must be in 0.25...0.80")
        }
        for origin in candidate.allowedOrigins {
            guard isValidOrigin(origin) else {
                throw .invalidField(field: "allowed_origins", reason: "invalid origin '\(origin)'")
            }
        }
        for dir in candidate.modelDirs {
            guard !dir.isEmpty, !dir.contains("\0"), !dir.split(separator: "/").contains("..") else {
                throw .invalidField(field: "model_dirs", reason: "invalid directory path '\(dir)'")
            }
        }
        if let hf = candidate.hfMirrorURL, !hf.isEmpty, !isValidHTTPURL(hf) {
            throw .invalidField(field: "hf_mirror_url", reason: "must be an http:// or https:// URL")
        }
        if let ms = candidate.msMirrorURL, !ms.isEmpty, !isValidHTTPURL(ms) {
            throw .invalidField(field: "ms_mirror_url", reason: "must be an http:// or https:// URL")
        }
    }

    public static func apply(
        patch: SettingsPatch,
        to current: RuntimeServerSettings
    ) throws(SettingsValidationError) -> RuntimeServerSettings {
        var candidate = current
        if let host = patch.host { candidate.host = host }
        if let port = patch.port { candidate.port = port }
        if let origins = patch.allowedOrigins { candidate.allowedOrigins = origins }
        if let dirs = patch.modelDirs { candidate.modelDirs = dirs }
        if let hf = patch.hfMirrorURL { candidate.hfMirrorURL = hf.isEmpty ? nil : hf }
        if let ms = patch.msMirrorURL { candidate.msMirrorURL = ms.isEmpty ? nil : ms }
        if let ceiling = patch.memoryGuardCeiling { candidate.memoryGuardCeiling = ceiling }
        if let ollama = patch.includeOllamaDiscovery { candidate.includeOllamaDiscovery = ollama }
        if let lmStudio = patch.includeLMStudioDiscovery { candidate.includeLMStudioDiscovery = lmStudio }
        if let strict = patch.strictNonHealthAuth { candidate.strictNonHealthAuth = strict }
        try validate(candidate)
        return candidate
    }

    private static func isValidOrigin(_ raw: String) -> Bool {
        guard !raw.contains("*"),
              let components = URLComponents(string: raw),
              let scheme = components.scheme?.lowercased(),
              scheme == "http" || scheme == "https",
              let host = components.host, !host.isEmpty,
              components.path.isEmpty, components.query == nil, components.fragment == nil else {
            return false
        }
        return true
    }

    private static func isValidHTTPURL(_ raw: String) -> Bool {
        guard let url = URL(string: raw),
              let scheme = url.scheme?.lowercased(),
              scheme == "http" || scheme == "https",
              let host = url.host, !host.isEmpty else {
            return false
        }
        return true
    }
}

public actor AtomicServerSettingsStore {
    private var settings: RuntimeServerSettings
    private var version: UInt64 = 0

    public init(initial: RuntimeServerSettings = RuntimeServerSettings()) {
        self.settings = initial
    }

    public var current: RuntimeServerSettings { settings }
    public var currentVersion: UInt64 { version }

    @discardableResult
    public func update(_ patch: SettingsPatch) throws(SettingsValidationError) -> RuntimeServerSettings {
        let validated = try SettingsValidator.apply(patch: patch, to: settings)
        settings = validated
        version &+= 1
        return validated
    }
}
