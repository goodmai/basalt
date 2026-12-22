import Foundation
import Security

public enum PostizProviderSettings: Sendable, Equatable {
    case linkedin(postAsImagesCarousel: Bool?, carouselName: String?, url: String?)
    case linkedinPage(postAsImagesCarousel: Bool?, carouselName: String?, url: String?)
    case x(whoCanReplyPost: String?, community: String?, madeWithAI: Bool?, paidPartnership: Bool?)
    case telegram
    case bluesky
    case youtube(title: String, visibility: String, selfDeclaredMadeForKids: String, tags: [String]?, madeWithAI: Bool?)
    case instagram(postType: String, madeWithAI: Bool?, collaborators: [String]?)
    case tiktok(
        privacyLevel: String,
        contentPostingMethod: String,
        duet: Bool,
        stitch: Bool,
        comment: Bool,
        autoAddMusic: Bool,
        brandContentToggle: Bool,
        brandOrganicToggle: Bool,
        videoMadeWithAI: Bool
    )
    case generic(type: String, extra: [String: String])

    public var providerType: String {
        switch self {
        case .linkedin: "linkedin"
        case .linkedinPage: "linkedin-page"
        case .x: "x"
        case .telegram: "telegram"
        case .bluesky: "bluesky"
        case .youtube: "youtube"
        case .instagram: "instagram"
        case .tiktok: "tiktok"
        case .generic(let type, _): type
        }
    }

    public func validate() throws(PostizError) {
        switch self {
        case .youtube(let title, let visibility, let kids, _, _):
            let trimmed = title.trimmingCharacters(in: .whitespacesAndNewlines)
            guard (2 ... 100).contains(trimmed.count) else {
                throw .invalidRequest(reason: "youtube title must be 2 to 100 characters")
            }
            guard ["public", "unlisted", "private"].contains(visibility) else {
                throw .invalidRequest(reason: "youtube type must be public, unlisted, or private")
            }
            guard ["yes", "no"].contains(kids) else {
                throw .invalidRequest(reason: "youtube selfDeclaredMadeForKids must be yes or no")
            }
        case .instagram(let postType, _, _):
            guard ["post", "story"].contains(postType) else {
                throw .invalidRequest(reason: "instagram post_type must be post or story")
            }
        case .tiktok(_, let method, _, _, _, _, _, _, _):
            guard ["DIRECT_POST", "UPLOAD"].contains(method) else {
                throw .invalidRequest(reason: "tiktok content_posting_method must be DIRECT_POST or UPLOAD")
            }
        case .generic(let type, _):
            let trimmed = type.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else {
                throw .invalidRequest(reason: "generic provider __type must not be empty")
            }
            guard trimmed.lowercased() != "generic" else {
                throw .invalidRequest(reason: "provider __type must be a real platform identifier, not 'generic'")
            }
        case .linkedin, .linkedinPage, .x, .telegram, .bluesky:
            break
        }
    }
}

extension PostizProviderSettings: Codable {
    private struct DynamicKey: CodingKey {
        var stringValue: String
        var intValue: Int?
        init?(stringValue: String) { self.stringValue = stringValue; self.intValue = nil }
        init?(intValue: Int) { self.stringValue = String(intValue); self.intValue = intValue }
        static func make(_ key: String) -> DynamicKey { DynamicKey(stringValue: key)! }
    }

    public func encode(to encoder: any Encoder) throws {
        var container = encoder.container(keyedBy: DynamicKey.self)
        try container.encode(providerType, forKey: .make("__type"))
        switch self {
        case .linkedin(let carousel, let name, let url), .linkedinPage(let carousel, let name, let url):
            try encodeIfPresent(carousel, key: "post_as_images_carousel", in: &container)
            try encodeIfPresent(name, key: "carousel_name", in: &container)
            try encodeIfPresent(url, key: "url", in: &container)
        case .x(let reply, let community, let ai, let paid):
            try encodeIfPresent(reply, key: "who_can_reply_post", in: &container)
            try encodeIfPresent(community, key: "community", in: &container)
            try encodeIfPresent(ai, key: "made_with_ai", in: &container)
            try encodeIfPresent(paid, key: "paid_partnership", in: &container)
        case .telegram, .bluesky:
            break
        case .youtube(let title, let visibility, let kids, let tags, let ai):
            try container.encode(title, forKey: .make("title"))
            try container.encode(visibility, forKey: .make("type"))
            try container.encode(kids, forKey: .make("selfDeclaredMadeForKids"))
            try encodeIfPresent(tags, key: "tags", in: &container)
            try encodeIfPresent(ai, key: "made_with_ai", in: &container)
        case .instagram(let postType, let ai, let collaborators):
            try container.encode(postType, forKey: .make("post_type"))
            try encodeIfPresent(ai, key: "made_with_ai", in: &container)
            try encodeIfPresent(collaborators, key: "collaborators", in: &container)
        case .tiktok(let privacy, let method, let duet, let stitch, let comment, let music, let brand, let organic, let ai):
            try container.encode(privacy, forKey: .make("privacy_level"))
            try container.encode(method, forKey: .make("content_posting_method"))
            try container.encode(duet, forKey: .make("duet"))
            try container.encode(stitch, forKey: .make("stitch"))
            try container.encode(comment, forKey: .make("comment"))
            try container.encode(music, forKey: .make("autoAddMusic"))
            try container.encode(brand, forKey: .make("brand_content_toggle"))
            try container.encode(organic, forKey: .make("brand_organic_toggle"))
            try container.encode(ai, forKey: .make("video_made_with_ai"))
        case .generic(_, let extra):
            for key in extra.keys.sorted() where key != "__type" {
                try container.encode(extra[key]!, forKey: .make(key))
            }
        }
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: DynamicKey.self)
        let type = try container.decode(String.self, forKey: .make("__type"))
        switch type {
        case "linkedin":
            self = .linkedin(
                postAsImagesCarousel: try container.decodeIfPresent(Bool.self, forKey: .make("post_as_images_carousel")),
                carouselName: try container.decodeIfPresent(String.self, forKey: .make("carousel_name")),
                url: try container.decodeIfPresent(String.self, forKey: .make("url"))
            )
        case "linkedin-page":
            self = .linkedinPage(
                postAsImagesCarousel: try container.decodeIfPresent(Bool.self, forKey: .make("post_as_images_carousel")),
                carouselName: try container.decodeIfPresent(String.self, forKey: .make("carousel_name")),
                url: try container.decodeIfPresent(String.self, forKey: .make("url"))
            )
        case "x":
            self = .x(
                whoCanReplyPost: try container.decodeIfPresent(String.self, forKey: .make("who_can_reply_post")),
                community: try container.decodeIfPresent(String.self, forKey: .make("community")),
                madeWithAI: try container.decodeIfPresent(Bool.self, forKey: .make("made_with_ai")),
                paidPartnership: try container.decodeIfPresent(Bool.self, forKey: .make("paid_partnership"))
            )
        case "telegram": self = .telegram
        case "bluesky": self = .bluesky
        case "youtube":
            self = .youtube(
                title: try container.decode(String.self, forKey: .make("title")),
                visibility: try container.decode(String.self, forKey: .make("type")),
                selfDeclaredMadeForKids: try container.decode(String.self, forKey: .make("selfDeclaredMadeForKids")),
                tags: try container.decodeIfPresent([String].self, forKey: .make("tags")),
                madeWithAI: try container.decodeIfPresent(Bool.self, forKey: .make("made_with_ai"))
            )
        case "instagram":
            self = .instagram(
                postType: try container.decode(String.self, forKey: .make("post_type")),
                madeWithAI: try container.decodeIfPresent(Bool.self, forKey: .make("made_with_ai")),
                collaborators: try container.decodeIfPresent([String].self, forKey: .make("collaborators"))
            )
        case "tiktok":
            self = .tiktok(
                privacyLevel: try container.decode(String.self, forKey: .make("privacy_level")),
                contentPostingMethod: try container.decode(String.self, forKey: .make("content_posting_method")),
                duet: try container.decode(Bool.self, forKey: .make("duet")),
                stitch: try container.decode(Bool.self, forKey: .make("stitch")),
                comment: try container.decode(Bool.self, forKey: .make("comment")),
                autoAddMusic: try container.decode(Bool.self, forKey: .make("autoAddMusic")),
                brandContentToggle: try container.decode(Bool.self, forKey: .make("brand_content_toggle")),
                brandOrganicToggle: try container.decode(Bool.self, forKey: .make("brand_organic_toggle")),
                videoMadeWithAI: try container.decode(Bool.self, forKey: .make("video_made_with_ai"))
            )
        default:
            var extra: [String: String] = [:]
            for key in container.allKeys where key.stringValue != "__type" {
                if let value = try? container.decode(String.self, forKey: key) {
                    extra[key.stringValue] = value
                }
            }
            self = .generic(type: type, extra: extra)
        }
    }

    private func encodeIfPresent<T: Encodable>(
        _ value: T?,
        key: String,
        in container: inout KeyedEncodingContainer<DynamicKey>
    ) throws {
        if let value { try container.encode(value, forKey: .make(key)) }
    }
}

public enum PostizEndpointPolicy {
    public static let cloudDefaultURL = URL(string: "https://api.postiz.com/public/v1")!
    private static let loopbackHosts: Set<String> = ["localhost", "127.0.0.1", "::1", "[::1]"]

    public static func validatePinnedBaseURL(_ raw: String) throws(PostizError) -> URL {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let components = URLComponents(string: trimmed),
              let scheme = components.scheme?.lowercased(),
              let rawHost = components.host, !rawHost.isEmpty,
              components.user == nil, components.password == nil,
              components.query == nil, components.fragment == nil,
              let url = components.url else {
            throw .invalidEndpoint(reason: "base URL must be a valid origin without credentials, query, or fragment")
        }
        let host = rawHost.lowercased()
        let isLoopback = loopbackHosts.contains(host)
        if isLoopback {
            guard scheme == "http" || scheme == "https" else {
                throw .invalidEndpoint(reason: "loopback Postiz endpoint requires http or https")
            }
            return url
        }
        guard scheme == "https" else {
            throw .invalidEndpoint(reason: "non-loopback Postiz endpoint requires https")
        }
        guard !isBlockedHost(host) else {
            throw .invalidEndpoint(reason: "endpoint host is blocked by SSRF policy")
        }
        return url
    }

    public static func validateUploadFromURL(_ raw: String) throws(PostizError) -> URL {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let components = URLComponents(string: trimmed),
              components.scheme?.lowercased() == "https",
              let rawHost = components.host, !rawHost.isEmpty,
              components.user == nil, components.password == nil,
              let url = components.url else {
            throw .invalidEndpoint(reason: "upload-from-url requires a public https URL")
        }
        let host = rawHost.lowercased()
        guard !loopbackHosts.contains(host), !isBlockedHost(host) else {
            throw .invalidEndpoint(reason: "upload-from-url target is blocked by SSRF policy")
        }
        return url
    }

    public static func isSameOrigin(_ lhs: URL, _ rhs: URL) -> Bool {
        let lhsScheme = lhs.scheme?.lowercased()
        let rhsScheme = rhs.scheme?.lowercased()
        let lhsHost = lhs.host?.lowercased()
        let rhsHost = rhs.host?.lowercased()
        guard lhsScheme == rhsScheme, lhsHost == rhsHost, let scheme = lhsScheme else { return false }
        let defaultPort = scheme == "https" ? 443 : 80
        return (lhs.port ?? defaultPort) == (rhs.port ?? defaultPort)
    }

    public static func sanitizeRedirectRequest(_ proposed: URLRequest, originalOrigin: URL) -> URLRequest? {
        guard let targetURL = proposed.url else { return nil }
        guard (try? validatePinnedBaseURL(stripQueryAndFragment(targetURL))) != nil else { return nil }
        var next = proposed
        if !isSameOrigin(targetURL, originalOrigin) {
            next.setValue(nil, forHTTPHeaderField: "Authorization")
            next.setValue(nil, forHTTPHeaderField: "Cookie")
        }
        return next
    }

    public static func redactedHostDisplay(_ url: URL) -> String {
        let scheme = url.scheme?.lowercased() ?? "https"
        let host = url.host?.lowercased() ?? "unknown"
        if let port = url.port {
            return "\(scheme)://\(host):\(port)"
        }
        return "\(scheme)://\(host)"
    }

    private static func stripQueryAndFragment(_ url: URL) -> String {
        guard var components = URLComponents(url: url, resolvingAgainstBaseURL: true) else {
            return url.absoluteString
        }
        components.query = nil
        components.fragment = nil
        return components.string ?? url.absoluteString
    }

    private static func isBlockedHost(_ host: String) -> Bool {
        let unbracketed = host.hasPrefix("[") && host.hasSuffix("]")
            ? String(host.dropFirst().dropLast())
            : host
        if unbracketed == "metadata.google.internal" || unbracketed.hasSuffix(".internal") || unbracketed.hasSuffix(".local") {
            return true
        }
        if let ipv4 = parseIPv4(unbracketed) {
            return isBlockedIPv4(ipv4)
        }
        if unbracketed.contains(":") {
            return isBlockedIPv6(unbracketed)
        }
        return false
    }

    private static func parseIPv4(_ host: String) -> (UInt8, UInt8, UInt8, UInt8)? {
        let parts = host.split(separator: ".", omittingEmptySubsequences: false)
        guard parts.count == 4 else { return nil }
        var octets: [UInt8] = []
        for part in parts {
            guard let byte = UInt8(part) else { return nil }
            octets.append(byte)
        }
        return (octets[0], octets[1], octets[2], octets[3])
    }

    private static func isBlockedIPv4(_ ip: (UInt8, UInt8, UInt8, UInt8)) -> Bool {
        if ip.0 == 0 || ip.0 == 10 || ip.0 == 127 { return true }
        if ip.0 == 169 && ip.1 == 254 { return true }
        if ip.0 == 172 && (16 ... 31).contains(ip.1) { return true }
        if ip.0 == 192 && ip.1 == 168 { return true }
        if ip.0 == 100 && (64 ... 127).contains(ip.1) { return true }
        if ip.0 >= 224 { return true }
        return false
    }

    private static func isBlockedIPv6(_ host: String) -> Bool {
        let lower = host.lowercased()
        if lower == "::" || lower == "::1" || lower.hasPrefix("fe8") || lower.hasPrefix("fe9")
            || lower.hasPrefix("fea") || lower.hasPrefix("feb")
            || lower.hasPrefix("fc") || lower.hasPrefix("fd")
            || lower.hasPrefix("ff") {
            return true
        }
        if lower.hasPrefix("::ffff:") {
            let suffix = String(lower.dropFirst("::ffff:".count))
            if let ipv4 = parseIPv4(suffix) { return isBlockedIPv4(ipv4) }
            return true
        }
        return false
    }
}

public protocol PostizSecretProvider: Sendable {
    func readAPIKey() -> String?
}

public struct PostizEnvironmentSecretProvider: PostizSecretProvider {
    public static let envKey = "POSTIZ_API_KEY"
    private let values: [String: String]?

    public init(environment: [String: String]? = nil) {
        self.values = environment
    }

    public func readAPIKey() -> String? {
        let source = values ?? BasaltEnvironment.processValues
        guard let raw = source[Self.envKey] else { return nil }
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? nil : trimmed
    }
}

public struct PostizKeychainSecretProvider: PostizSecretProvider {
    public static let service = "com.basalt.postiz"
    public static let account = "POSTIZ_API_KEY"
    private let fallback: PostizEnvironmentSecretProvider

    public init(environment: [String: String]? = nil) {
        self.fallback = PostizEnvironmentSecretProvider(environment: environment)
    }

    public func readAPIKey() -> String? {
        if let envKey = fallback.readAPIKey() { return envKey }
        let query: [CFString: Any] = [
            kSecClass: kSecClassGenericPassword,
            kSecAttrService: Self.service,
            kSecAttrAccount: Self.account,
            kSecReturnData: true,
            kSecMatchLimit: kSecMatchLimitOne,
        ]
        var result: CFTypeRef?
        let status = SecItemCopyMatching(query as CFDictionary, &result)
        guard status == errSecSuccess, let data = result as? Data,
              let value = String(data: data, encoding: .utf8) else { return nil }
        let trimmed = value.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? nil : trimmed
    }
}

public struct PostizConfiguration: Sendable, Equatable {
    public let pinnedBaseURL: URL
    public let defaultMode: PostizPublishMode
    public let allowImmediateMCPPublish: Bool
    public let maxUploadBytes: Int
    public let maxRetryAfterSeconds: Int
    public let minCadenceMinutes: Int
    public let ledgerURL: URL

    public static func defaultLedgerURL() -> URL {
        FileManager.default.homeDirectoryForCurrentUser
            .appending(path: ".basalt", directoryHint: .isDirectory)
            .appending(path: "postiz-ledger.jsonl", directoryHint: .notDirectory)
    }

    public init(
        pinnedBaseURLString: String = PostizEndpointPolicy.cloudDefaultURL.absoluteString,
        allowImmediateMCPPublish: Bool = false,
        maxUploadBytes: Int = PostizPayloadBuilder.defaultMaxUploadBytes,
        maxRetryAfterSeconds: Int = 120,
        minCadenceMinutes: Int = 0,
        ledgerURL: URL? = nil
    ) throws(PostizError) {
        self.pinnedBaseURL = try PostizEndpointPolicy.validatePinnedBaseURL(pinnedBaseURLString)
        self.defaultMode = .draft
        self.allowImmediateMCPPublish = allowImmediateMCPPublish
        self.maxUploadBytes = min(max(1024, maxUploadBytes), PostizPayloadBuilder.hardPostizUploadLimitBytes)
        self.maxRetryAfterSeconds = min(max(1, maxRetryAfterSeconds), 3600)
        self.minCadenceMinutes = min(max(0, minCadenceMinutes), PostizPayloadBuilder.maxCadenceMinutes)
        self.ledgerURL = ledgerURL ?? Self.defaultLedgerURL()
    }
}
