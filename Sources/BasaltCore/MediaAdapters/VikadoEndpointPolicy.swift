import Foundation

public struct VikadoProxyAuth: Sendable, Equatable {
    public let headerName: String
    public let headerValue: String

    public init(headerName: String, headerValue: String) {
        self.headerName = headerName.trimmingCharacters(in: .whitespacesAndNewlines)
        self.headerValue = headerValue.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    public var isValid: Bool {
        guard !headerName.isEmpty, !headerValue.isEmpty else { return false }
        let nameValid = headerName.unicodeScalars.allSatisfy { scalar in
            (0x21 ... 0x7E).contains(scalar.value) && scalar != ":" && scalar != " "
        }
        let valueValid = headerValue.unicodeScalars.allSatisfy { scalar in
            scalar.value >= 0x20 && scalar.value != 0x7F && scalar != "\r" && scalar != "\n"
        }
        return nameValid && valueValid
    }

    public var redactedSummary: String {
        isValid ? "\(headerName):[REDACTED]" : "unconfigured"
    }
}

public struct VikadoConfigDefaults: Sendable, Equatable {
    public let quality: VikadoRenderQuality
    public let preset: VikadoRenderPreset
    public let cancelTimeoutSeconds: Double
    public let stagingDirectory: URL?

    public init(
        quality: VikadoRenderQuality = .standard,
        preset: VikadoRenderPreset = .landscape16x9,
        cancelTimeoutSeconds: Double = VikadoConfig.defaultCancelTimeoutSeconds,
        stagingDirectory: URL? = nil
    ) {
        self.quality = quality
        self.preset = preset
        self.cancelTimeoutSeconds = cancelTimeoutSeconds.isFinite
            ? min(max(cancelTimeoutSeconds, 0.1), VikadoConfig.maxCancelTimeoutSeconds)
            : VikadoConfig.defaultCancelTimeoutSeconds
        self.stagingDirectory = stagingDirectory
    }
}

public struct VikadoConfig: Sendable, Equatable {
    public static let defaultMaxUploadBytes: Int64 = 512 * 1024 * 1024
    public static let defaultCancelTimeoutSeconds: Double = 5.0
    public static let maxCancelTimeoutSeconds: Double = 5.0

    public let baseURL: URL
    public let proxyAuth: VikadoProxyAuth?
    public let maxUploadBytes: Int64
    public let maxDownloadBytes: Int64
    public let compatibility: VikadoCompatibilityPolicy
    public let defaultQuality: VikadoRenderQuality
    public let defaultPreset: VikadoRenderPreset
    public let cancelTimeoutSeconds: Double
    public let stagingDirectory: URL?

    public init(
        baseURL: URL = URL(string: "http://127.0.0.1:8787")!,
        proxyAuth: VikadoProxyAuth? = nil,
        maxUploadBytes: Int64 = VikadoConfig.defaultMaxUploadBytes,
        compatibility: VikadoCompatibilityPolicy = .current,
        defaults: VikadoConfigDefaults = .init(),
        maxDownloadBytes: Int64 = VikadoConfig.defaultMaxUploadBytes
    ) {
        self.baseURL = baseURL
        self.proxyAuth = proxyAuth
        self.maxUploadBytes = max(1, maxUploadBytes)
        self.maxDownloadBytes = max(1, maxDownloadBytes)
        self.compatibility = compatibility
        self.defaultQuality = defaults.quality
        self.defaultPreset = defaults.preset
        self.cancelTimeoutSeconds = defaults.cancelTimeoutSeconds
        self.stagingDirectory = defaults.stagingDirectory
    }

    public static func fromEnvironment(
        _ environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> VikadoConfig {
        let rawURL = environment["VIKADO_BASE_URL"]?.trimmingCharacters(in: .whitespacesAndNewlines)
        let url = rawURL.flatMap(URL.init(string:)) ?? URL(string: "http://127.0.0.1:8787")!
        let maxUpload = environment["VIKADO_MAX_UPLOAD_BYTES"].flatMap(Int64.init) ?? defaultMaxUploadBytes
        let proxyAuth = parseAuthHeader(environment["VIKADO_AUTH_HEADER"])
        return VikadoConfig(baseURL: url, proxyAuth: proxyAuth, maxUploadBytes: maxUpload)
    }

    public static func parseAuthHeader(_ raw: String?) -> VikadoProxyAuth? {
        guard let raw else { return nil }
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let colon = trimmed.firstIndex(of: ":") else { return nil }
        let name = String(trimmed[..<colon])
        let value = String(trimmed[trimmed.index(after: colon)...])
        let auth = VikadoProxyAuth(headerName: name, headerValue: value)
        return auth.isValid ? auth : nil
    }
}

public enum VikadoEndpointPolicy: Sendable {
    public struct ValidatedEndpoint: Sendable, Equatable {
        public let baseURL: URL
        public let isLoopback: Bool
        public let redactedHost: String

        public init(baseURL: URL, isLoopback: Bool, redactedHost: String) {
            self.baseURL = baseURL
            self.isLoopback = isLoopback
            self.redactedHost = redactedHost
        }
    }

    public static func validate(
        baseURL: URL,
        proxyAuth: VikadoProxyAuth?
    ) throws(VikadoError) -> ValidatedEndpoint {
        guard let components = URLComponents(url: baseURL, resolvingAgainstBaseURL: false),
              let rawScheme = components.scheme?.lowercased(),
              rawScheme == "http" || rawScheme == "https" else {
            throw .endpointRejected(reason: "only http loopback or https authenticated proxy schemes are permitted")
        }
        guard components.user == nil, components.password == nil,
              components.query == nil, components.fragment == nil else {
            throw .endpointRejected(reason: "base URL must not embed credentials, query, or fragment")
        }
        guard let rawHost = components.host, !rawHost.isEmpty else {
            throw .endpointRejected(reason: "base URL is missing a host")
        }
        if let port = components.port, !(1 ... 65535).contains(port) {
            throw .endpointRejected(reason: "port must be in 1...65535")
        }
        let host = normalizeHost(rawHost)
        if isLoopbackHost(host) {
            return ValidatedEndpoint(
                baseURL: normalizedBaseURL(components),
                isLoopback: true,
                redactedHost: formatRedactedHost(scheme: rawScheme, host: host, port: components.port)
            )
        }
        if isBlockedPrivateOrLinkLocal(host) {
            throw .endpointRejected(reason: "private, link-local, or cloud metadata hosts are forbidden")
        }
        guard rawScheme == "https" else {
            throw .endpointRejected(reason: "non-loopback Vikado endpoints require https://")
        }
        guard let proxyAuth, proxyAuth.isValid else {
            throw .endpointRejected(reason: "non-loopback Vikado endpoints require an authenticated proxy header")
        }
        return ValidatedEndpoint(
            baseURL: normalizedBaseURL(components),
            isLoopback: false,
            redactedHost: formatRedactedHost(scheme: rawScheme, host: host, port: components.port)
        )
    }

    public static func redactedHost(of url: URL) -> String {
        guard let components = URLComponents(url: url, resolvingAgainstBaseURL: false),
              let scheme = components.scheme?.lowercased(),
              let host = components.host, !host.isEmpty else {
            return "unconfigured"
        }
        return formatRedactedHost(scheme: scheme, host: normalizeHost(host), port: components.port)
    }

    private static func normalizeHost(_ raw: String) -> String {
        var host = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if host.hasPrefix("["), host.hasSuffix("]") {
            host = String(host.dropFirst().dropLast())
        }
        if let zone = host.firstIndex(of: "%") {
            host = String(host[..<zone])
        }
        return host
    }

    private static func isLoopbackHost(_ host: String) -> Bool {
        host == "127.0.0.1" || host == "localhost" || host == "::1"
    }

    private static func isBlockedPrivateOrLinkLocal(_ host: String) -> Bool {
        if host == "0.0.0.0" || host == "::" || host.hasSuffix(".local") || host.hasSuffix(".internal") {
            return true
        }
        if let ipv4 = parseIPv4(host) {
            return isBlockedIPv4(ipv4)
        }
        if host.contains(":") {
            return isBlockedIPv6(host)
        }
        return false
    }

    private static func parseIPv4(_ host: String) -> (UInt8, UInt8, UInt8, UInt8)? {
        let parts = host.split(separator: ".", omittingEmptySubsequences: false)
        guard parts.count == 4 else { return nil }
        guard let a = UInt8(parts[0]), let b = UInt8(parts[1]),
              let c = UInt8(parts[2]), let d = UInt8(parts[3]) else { return nil }
        return (a, b, c, d)
    }

    private static func isBlockedIPv4(_ ip: (UInt8, UInt8, UInt8, UInt8)) -> Bool {
        switch ip.0 {
        case 0, 10, 127: return true
        case 100: return (64 ... 127).contains(ip.1)
        case 169: return ip.1 == 254
        case 172: return (16 ... 31).contains(ip.1)
        case 192: return ip.1 == 168
        default: return false
        }
    }

    private static func isBlockedIPv6(_ host: String) -> Bool {
        if host.hasPrefix("::ffff:") {
            let tail = String(host.dropFirst(7))
            if let mapped = parseIPv4(tail) { return isBlockedIPv4(mapped) }
            if let hexMapped = parseHexMappedIPv4(tail) { return isBlockedIPv4(hexMapped) }
            return true
        }
        let firstSegment = host.split(separator: ":", omittingEmptySubsequences: false).first.map(String.init) ?? ""
        guard let word = UInt16(firstSegment, radix: 16) else { return true }
        let isULA = (word & 0xFE00) == 0xFC00
        let isLinkLocal = (word & 0xFFC0) == 0xFE80
        return isULA || isLinkLocal
    }

    private static func parseHexMappedIPv4(_ tail: String) -> (UInt8, UInt8, UInt8, UInt8)? {
        let parts = tail.split(separator: ":")
        guard parts.count == 2,
              let hi = UInt16(parts[0], radix: 16),
              let lo = UInt16(parts[1], radix: 16) else { return nil }
        return (UInt8(hi >> 8), UInt8(hi & 0xFF), UInt8(lo >> 8), UInt8(lo & 0xFF))
    }

    private static func formatRedactedHost(scheme: String, host: String, port: Int?) -> String {
        let displayHost = host.contains(":") ? "[\(host)]" : host
        if let port {
            return "\(scheme)://\(displayHost):\(port)"
        }
        return "\(scheme)://\(displayHost)"
    }

    private static func normalizedBaseURL(_ components: URLComponents) -> URL {
        var clean = components
        if clean.path.hasSuffix("/") && clean.path.count > 1 {
            clean.path.removeLast()
        }
        return clean.url ?? URL(string: "http://127.0.0.1:8787")!
    }
}
