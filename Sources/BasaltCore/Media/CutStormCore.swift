import Darwin
import Foundation

public enum CutStormError: Error, Sendable, Equatable, LocalizedError {
    case endpointRejected(reason: String)
    case invalidRequest(reason: String)
    case uploadTooLarge(byteCount: Int64, maxBytes: Int64)
    case responseTooLarge(maxBytes: Int64)
    case invalidResponse(reason: String)
    case providerUnavailable(reason: String)
    case providerFailed(status: Int, reason: String)
    case cancelled

    public var httpStatusCode: Int {
        switch self {
        case .invalidRequest: 400
        case .cancelled: 409
        case .uploadTooLarge: 413
        case .endpointRejected: 422
        case .invalidResponse, .responseTooLarge, .providerFailed: 502
        case .providerUnavailable: 503
        }
    }

    public var errorCode: String {
        switch self {
        case .endpointRejected: "endpoint_rejected"
        case .invalidRequest: "invalid_request"
        case .uploadTooLarge: "upload_too_large"
        case .responseTooLarge: "response_too_large"
        case .invalidResponse: "invalid_response"
        case .providerUnavailable: "provider_unavailable"
        case .providerFailed: "provider_failed"
        case .cancelled: "cancelled"
        }
    }

    public var errorDescription: String? {
        switch self {
        case .endpointRejected(let reason):
            "Cut/Storm endpoint rejected: \(SecretRedactor.redact(reason))"
        case .invalidRequest(let reason):
            "Invalid Cut/Storm request: \(SecretRedactor.redact(reason))"
        case .uploadTooLarge(let byteCount, let maxBytes):
            "Cut/Storm upload size \(byteCount) exceeds limit \(maxBytes)."
        case .responseTooLarge(let maxBytes):
            "Cut/Storm response exceeded \(maxBytes) bytes."
        case .invalidResponse(let reason):
            "Invalid Cut/Storm response: \(SecretRedactor.redact(reason))"
        case .providerUnavailable(let reason):
            "Cut/Storm unavailable: \(SecretRedactor.redact(reason))"
        case .providerFailed(let status, let reason):
            "Cut/Storm provider error (\(status)): \(SecretRedactor.redact(reason))"
        case .cancelled:
            "Cut/Storm request was cancelled."
        }
    }
}

public struct CutStormConfig: Sendable, Equatable {
    public static let defaultBaseURL = URL(string: "http://127.0.0.1:8000")!
    public static let defaultPreset = "shorts"
    public static let defaultMaxUploadBytes: Int64 = 2 * 1024 * 1024 * 1024
    public static let defaultMaxControlBytes: Int64 = 2 * 1024 * 1024
    public static let defaultTimeoutSeconds: Double = 30.0
    public static let maxTimeoutSeconds: Double = 300.0

    public let baseURL: URL
    public let defaultPreset: String
    public let allowPrivateHost: Bool
    public let allowedHosts: Set<String>
    public let maxUploadBytes: Int64
    public let timeoutSeconds: Double

    public init(
        baseURL: URL = CutStormConfig.defaultBaseURL,
        defaultPreset: String = CutStormConfig.defaultPreset,
        allowPrivateHost: Bool = false,
        allowedHosts: Set<String> = [],
        maxUploadBytes: Int64 = CutStormConfig.defaultMaxUploadBytes,
        timeoutSeconds: Double = CutStormConfig.defaultTimeoutSeconds
    ) {
        self.baseURL = baseURL
        let trimmedPreset = defaultPreset.trimmingCharacters(in: .whitespacesAndNewlines)
        self.defaultPreset = trimmedPreset.isEmpty ? Self.defaultPreset : trimmedPreset
        self.allowPrivateHost = allowPrivateHost
        self.allowedHosts = Set(allowedHosts.map { CutStormEndpointPolicy.normalizeHost($0) }.filter { !$0.isEmpty })
        self.maxUploadBytes = max(1, maxUploadBytes)
        self.timeoutSeconds = timeoutSeconds.isFinite
            ? min(max(timeoutSeconds, 0.5), Self.maxTimeoutSeconds)
            : Self.defaultTimeoutSeconds
    }

    public static func fromEnvironment(
        _ environment: [String: String] = BasaltEnvironment.processValues
    ) -> CutStormConfig {
        let rawURL = environment["CUTSTORM_BASE_URL"]?.trimmingCharacters(in: .whitespacesAndNewlines)
        let url = rawURL.flatMap(URL.init(string:)) ?? defaultBaseURL
        let preset = environment["CUTSTORM_PRESET"] ?? defaultPreset
        let allowPrivate = parseBool(environment["CUTSTORM_ALLOW_PRIVATE_HOST"])
        let rawHosts = environment["CUTSTORM_ALLOWED_HOSTS"] ?? ""
        let hosts = Set(rawHosts.split(separator: ",").map { String($0) })
        let maxUpload = environment["CUTSTORM_MAX_UPLOAD_BYTES"].flatMap(Int64.init) ?? defaultMaxUploadBytes
        let timeout = environment["CUTSTORM_TIMEOUT_SECONDS"].flatMap(Double.init) ?? defaultTimeoutSeconds
        return CutStormConfig(
            baseURL: url,
            defaultPreset: preset,
            allowPrivateHost: allowPrivate,
            allowedHosts: hosts,
            maxUploadBytes: maxUpload,
            timeoutSeconds: timeout
        )
    }

    private static func parseBool(_ raw: String?) -> Bool {
        guard let raw else { return false }
        let value = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return value == "1" || value == "true" || value == "yes"
    }
}

public enum CutStormTrackRole: String, Sendable, Codable, Equatable, CaseIterable {
    case voice
    case music
    case effects
}

public enum CutStormSubtitleSource: String, Sendable, Codable, Equatable, CaseIterable {
    case source
    case voice
}

public enum CutStormExportFormat: String, Sendable, Codable, Equatable, CaseIterable {
    case mp4
    case gif
}

public struct CutStormAudioTrackSpec: Sendable, Codable, Equatable {
    public let role: CutStormTrackRole
    public let volume: Double

    public init(role: CutStormTrackRole, volume: Double = 1.0) {
        self.role = role
        self.volume = volume
    }
}

public struct CutStormWordTiming: Sendable, Codable, Equatable {
    public let start: Double
    public let end: Double
    public let text: String

    public init(start: Double, end: Double, text: String) {
        self.start = start
        self.end = end
        self.text = text
    }
}

public struct CutStormSegment: Sendable, Codable, Equatable {
    public let start: Double
    public let end: Double
    public let text: String
    public let words: [CutStormWordTiming]

    public init(start: Double, end: Double, text: String, words: [CutStormWordTiming] = []) {
        self.start = start
        self.end = end
        self.text = text
        self.words = words
    }
}

public struct CutStormAudioMix: Sendable, Codable, Equatable {
    public let subtitles: CutStormSubtitleSource?
    public let sourceVolume: Double
    public let tracks: [CutStormAudioTrackSpec]

    public init(
        subtitles: CutStormSubtitleSource? = .source,
        sourceVolume: Double = 1.0,
        tracks: [CutStormAudioTrackSpec] = []
    ) {
        self.subtitles = subtitles
        self.sourceVolume = sourceVolume
        self.tracks = tracks
    }
}

public struct CutStormProjectManifest: Sendable, Codable, Equatable {
    public let name: String
    public let preset: String
    public let language: String?
    public let subtitles: CutStormSubtitleSource?
    public let sourceVolume: Double
    public let tracks: [CutStormAudioTrackSpec]
    public let segments: [CutStormSegment]?

    public init(
        name: String,
        preset: String = CutStormConfig.defaultPreset,
        language: String? = nil,
        audio: CutStormAudioMix = .init(),
        segments: [CutStormSegment]? = nil
    ) {
        self.name = name
        self.preset = preset
        self.language = language
        self.subtitles = audio.subtitles
        self.sourceVolume = audio.sourceVolume
        self.tracks = audio.tracks
        self.segments = segments
    }

    enum CodingKeys: String, CodingKey {
        case name, preset, language, subtitles, tracks, segments
        case sourceVolume = "source_volume"
    }
}

public struct CutStormManifestRequest: Sendable, Codable, Equatable {
    public let name: String
    public let preset: String?
    public let language: String?
    public let subtitles: CutStormSubtitleSource?
    public let sourceVolume: Double?
    public let tracks: [CutStormAudioTrackSpec]
    public let trackFileCount: Int
    public let segments: [CutStormSegment]?

    public init(
        name: String,
        preset: String? = nil,
        language: String? = nil,
        audio: CutStormAudioMix = .init(),
        trackFileCount: Int = 0,
        segments: [CutStormSegment]? = nil
    ) {
        self.name = name
        self.preset = preset
        self.language = language
        self.subtitles = audio.subtitles
        self.sourceVolume = audio.sourceVolume
        self.tracks = audio.tracks
        self.trackFileCount = trackFileCount
        self.segments = segments
    }
}

public struct CutStormPreset: Sendable, Codable, Equatable {
    public let id: String
    public let name: String
    public let aspectRatio: String?
    public let description: String?

    public init(id: String, name: String, aspectRatio: String? = nil, description: String? = nil) {
        self.id = id
        self.name = name
        self.aspectRatio = aspectRatio
        self.description = description
    }

    enum CodingKeys: String, CodingKey {
        case id, name, description
        case aspectRatio = "aspect_ratio"
    }
}

public struct CutStormHealthResponse: Sendable, Codable, Equatable {
    public let status: String
    public let version: String?

    public init(status: String, version: String? = nil) {
        self.status = status
        self.version = version
    }
}

public struct CutStormProjectResult: Sendable, Codable, Equatable {
    public let videoID: String
    public let url: String
    public let editorURL: String

    public init(videoID: String, url: String, editorURL: String) {
        self.videoID = videoID
        self.url = url
        self.editorURL = editorURL
    }

    enum CodingKeys: String, CodingKey {
        case videoID = "video_id"
        case url
        case editorURL = "editor_url"
    }
}

public struct CutStormExportRequest: Sendable, Codable, Equatable {
    public let videoID: String
    public let format: CutStormExportFormat
    public let preset: String?
    public let quality: String?

    public init(
        videoID: String,
        format: CutStormExportFormat = .mp4,
        preset: String? = nil,
        quality: String? = nil
    ) {
        self.videoID = videoID
        self.format = format
        self.preset = preset
        self.quality = quality
    }

    enum CodingKeys: String, CodingKey {
        case videoID = "video_id"
        case format, preset, quality
    }
}

public struct CutStormExportResponse: Sendable, Codable, Equatable {
    public let jobID: String
    public let videoID: String
    public let status: String?

    public init(jobID: String, videoID: String, status: String? = nil) {
        self.jobID = jobID
        self.videoID = videoID
        self.status = status
    }

    enum CodingKeys: String, CodingKey {
        case jobID = "job_id"
        case videoID = "video_id"
        case status
    }
}

public struct CutStormProgressEvent: Sendable, Codable, Equatable {
    public let phase: String
    public let percent: Double

    public init(phase: String, percent: Double) {
        self.phase = phase
        self.percent = percent
    }
}

public struct CutStormStatusSnapshot: Sendable, Codable, Equatable {
    public let configured: Bool
    public let reachable: Bool
    public let redactedHost: String
    public let version: String?
    public let errorCode: String?

    public init(
        configured: Bool,
        reachable: Bool,
        redactedHost: String,
        version: String? = nil,
        errorCode: String? = nil
    ) {
        self.configured = configured
        self.reachable = reachable
        self.redactedHost = redactedHost
        self.version = version
        self.errorCode = errorCode
    }
}

public enum CutStormEndpointPolicy: Sendable {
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

    public static func validateBaseURL(_ config: CutStormConfig) throws(CutStormError) -> ValidatedEndpoint {
        let components = try validateHTTPComponents(config.baseURL, allowQueryOrFragment: false)
        let scheme = components.scheme!.lowercased()
        let host = normalizeHost(components.host!)
        if isAlwaysBlockedHost(host) {
            throw .endpointRejected(reason: "metadata, link-local, and unspecified hosts are forbidden")
        }
        let cleanURL = normalizedBaseURL(components)
        let redacted = formatRedactedHost(scheme: scheme, host: host, port: components.port)
        if isLoopbackHost(host) {
            return ValidatedEndpoint(baseURL: cleanURL, isLoopback: true, redactedHost: redacted)
        }
        if config.allowedHosts.contains(host) {
            if scheme == "https" || config.allowPrivateHost {
                return ValidatedEndpoint(baseURL: cleanURL, isLoopback: false, redactedHost: redacted)
            }
            throw .endpointRejected(reason: "allowlisted non-loopback endpoints require https://")
        }
        if MultimodalURLGuard.isPrivateOrLoopbackHost(host) {
            guard config.allowPrivateHost else {
                throw .endpointRejected(reason: "private hosts require explicit allowPrivateHost opt-in")
            }
            return ValidatedEndpoint(baseURL: cleanURL, isLoopback: false, redactedHost: redacted)
        }
        throw .endpointRejected(reason: "non-loopback Cut/Storm host must be explicitly allowlisted")
    }

    public static func validateFetchURL(_ rawURL: String, allowPrivateHost: Bool = false) throws(CutStormError) -> URL {
        let trimmed = rawURL.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, !trimmed.contains("\0") else {
            throw .endpointRejected(reason: "fetch URL must be non-empty")
        }
        if trimmed.hasPrefix("/") || trimmed.hasPrefix("./") || trimmed.hasPrefix("../") || trimmed.hasPrefix("~") {
            throw .endpointRejected(reason: "filesystem paths are forbidden")
        }
        guard let url = URL(string: trimmed) else {
            throw .endpointRejected(reason: "malformed fetch URL")
        }
        let components = try validateHTTPComponents(url, allowQueryOrFragment: true)
        let host = normalizeHost(components.host!)
        if isAlwaysBlockedHost(host) {
            throw .endpointRejected(reason: "metadata, link-local, and unspecified fetch hosts are forbidden")
        }
        if MultimodalURLGuard.isPrivateOrLoopbackHost(host), !allowPrivateHost {
            throw .endpointRejected(reason: "private or loopback fetch targets are forbidden")
        }
        guard let validated = components.url else {
            throw .endpointRejected(reason: "malformed fetch URL")
        }
        return validated
    }

    public static func projectEditorURL(baseURL: URL, videoID: String) throws(CutStormError) -> URL {
        let cleanID = try CutStormManifestBuilder.validateIdentifier(videoID, field: "video_id")
        guard var components = URLComponents(url: baseURL, resolvingAgainstBaseURL: false) else {
            throw .endpointRejected(reason: "invalid base URL")
        }
        components.path = "/"
        components.queryItems = [URLQueryItem(name: "project", value: cleanID)]
        components.fragment = nil
        guard let url = components.url else {
            throw .endpointRejected(reason: "failed to construct project editor URL")
        }
        return url
    }

    public static func redactedHost(of url: URL) -> String {
        guard let components = URLComponents(url: url, resolvingAgainstBaseURL: false),
              let scheme = components.scheme?.lowercased(),
              let rawHost = components.host, !rawHost.isEmpty else {
            return "unconfigured"
        }
        return formatRedactedHost(scheme: scheme, host: normalizeHost(rawHost), port: components.port)
    }

    static func normalizeHost(_ raw: String) -> String {
        var host = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if host.hasPrefix("["), host.hasSuffix("]") {
            host = String(host.dropFirst().dropLast())
        }
        if let zone = host.firstIndex(of: "%") {
            host = String(host[..<zone])
        }
        return host
    }
}

private extension CutStormEndpointPolicy {
    static func validateHTTPComponents(_ url: URL, allowQueryOrFragment: Bool) throws(CutStormError) -> URLComponents {
        guard let components = URLComponents(url: url, resolvingAgainstBaseURL: false),
              let scheme = components.scheme?.lowercased(),
              scheme == "http" || scheme == "https" else {
            throw .endpointRejected(reason: "only http and https schemes are permitted")
        }
        guard components.user == nil, components.password == nil else {
            throw .endpointRejected(reason: "URLs must not embed credentials")
        }
        if !allowQueryOrFragment, (components.query != nil || components.fragment != nil) {
            throw .endpointRejected(reason: "base URL must not contain query or fragment")
        }
        guard let host = components.host, !host.isEmpty else {
            throw .endpointRejected(reason: "URL is missing a host")
        }
        if let port = components.port, !(1 ... 65535).contains(port) {
            throw .endpointRejected(reason: "port must be in 1...65535")
        }
        return components
    }

    static func isLoopbackHost(_ host: String) -> Bool {
        host == "127.0.0.1" || host == "localhost" || host == "::1"
    }

    static func isAlwaysBlockedHost(_ host: String) -> Bool {
        if host == "metadata.google.internal" || host == "metadata" {
            return true
        }
        var addr4 = in_addr()
        if host.withCString({ inet_pton(AF_INET, $0, &addr4) == 1 || inet_aton($0, &addr4) != 0 }) {
            let ip = UInt32(bigEndian: addr4.s_addr)
            return isBlockedIPv4(ip)
        }
        var addr6 = in6_addr()
        if host.withCString({ inet_pton(AF_INET6, $0, &addr6) == 1 }) {
            let bytes = withUnsafeBytes(of: &addr6) { Array($0) }
            return isBlockedIPv6(bytes)
        }
        return false
    }

    static func isBlockedIPv4(_ ip: UInt32) -> Bool {
        let a = (ip >> 24) & 0xFF
        let b = (ip >> 16) & 0xFF
        return a == 0 || (a == 169 && b == 254)
    }

    static func isBlockedIPv6(_ bytes: [UInt8]) -> Bool {
        guard bytes.count == 16 else { return true }
        let loopback: [UInt8] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]
        if bytes == loopback { return false }
        let allZero = bytes.allSatisfy { $0 == 0 }
        let isLinkLocal = bytes[0] == 0xFE && (bytes[1] & 0xC0) == 0x80
        if allZero || isLinkLocal { return true }
        let zeroPrefix = bytes[0 ..< 10].allSatisfy { $0 == 0 }
        let isMapped = zeroPrefix && bytes[10] == 0xFF && bytes[11] == 0xFF
        let isCompat = zeroPrefix && bytes[10] == 0 && bytes[11] == 0
        if isMapped || isCompat {
            let v4 = (UInt32(bytes[12]) << 24) | (UInt32(bytes[13]) << 16) | (UInt32(bytes[14]) << 8) | UInt32(bytes[15])
            return isBlockedIPv4(v4)
        }
        return false
    }

    static func formatRedactedHost(scheme: String, host: String, port: Int?) -> String {
        let displayHost = host.contains(":") ? "[\(host)]" : host
        if let port {
            return "\(scheme)://\(displayHost):\(port)"
        }
        return "\(scheme)://\(displayHost)"
    }

    static func normalizedBaseURL(_ components: URLComponents) -> URL {
        var clean = components
        while clean.path.hasSuffix("/") && clean.path.count > 1 {
            clean.path.removeLast()
        }
        if clean.path == "/" {
            clean.path = ""
        }
        return clean.url ?? CutStormConfig.defaultBaseURL
    }
}
