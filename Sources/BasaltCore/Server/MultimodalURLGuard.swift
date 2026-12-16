import Darwin
import Foundation

public enum MultimodalURLValidationError: Error, Sendable, Equatable, LocalizedError {
    case disallowedScheme(String)
    case fileURLForbidden
    case privateOrLoopbackHost(String)
    case malformedURL

    public var errorDescription: String? {
        switch self {
        case .disallowedScheme(let scheme):
            "Multimodal URL scheme '\(scheme)' is disallowed; send a data: URI"
        case .fileURLForbidden:
            "Multimodal file:// URLs and filesystem paths are forbidden (SSRF protection)"
        case .privateOrLoopbackHost(let host):
            "Multimodal URL host '\(host)' resolves to a private, loopback, or link-local network (SSRF protection)"
        case .malformedURL:
            "Multimodal URL is malformed"
        }
    }

    public var asBasaltError: BasaltError {
        .invalidRequestStructure(details: errorDescription ?? "Multimodal URL rejected")
    }
}

public enum MultimodalURLGuard {
    public static func validate(
        _ rawURL: String,
        allowPublicHTTPS: Bool = false
    ) throws(MultimodalURLValidationError) {
        let trimmed = rawURL.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, !trimmed.contains("\0") else {
            throw .malformedURL
        }
        if trimmed.hasPrefix("/") || trimmed.hasPrefix("./") || trimmed.hasPrefix("../") || trimmed.hasPrefix("~") {
            throw .fileURLForbidden
        }
        let scheme = String(trimmed.prefix(while: { $0 != ":" })).lowercased()
        if scheme == "file" {
            throw .fileURLForbidden
        }
        if scheme == "data" {
            return
        }
        guard scheme == "http" || scheme == "https" else {
            throw .disallowedScheme(scheme.isEmpty ? "<none>" : scheme)
        }
        guard let components = URLComponents(string: trimmed),
              let host = components.host?.lowercased(),
              !host.isEmpty else {
            throw .malformedURL
        }
        if isPrivateOrLoopbackHost(host) {
            throw .privateOrLoopbackHost(host)
        }
        guard allowPublicHTTPS && scheme == "https" else {
            throw .disallowedScheme(scheme)
        }
    }

    public static func isPrivateOrLoopbackHost(_ rawHost: String) -> Bool {
        var host = rawHost.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if host.hasPrefix("["), host.hasSuffix("]") {
            host = String(host.dropFirst().dropLast())
        }
        if let zone = host.firstIndex(of: "%") {
            host = String(host[..<zone])
        }
        if host == "localhost" || host.hasSuffix(".localhost") || host.hasSuffix(".local") || host.hasSuffix(".internal") {
            return true
        }
        if let ipv4 = parseIPv4(host) {
            return isPrivateIPv4(ipv4)
        }
        if let ipv6 = parseIPv6(host) {
            return isPrivateIPv6(ipv6)
        }
        return false
    }

    private static func parseIPv4(_ host: String) -> UInt32? {
        var addr = in_addr()
        let parsed = host.withCString { inet_pton(AF_INET, $0, &addr) == 1 || inet_aton($0, &addr) != 0 }
        guard parsed else {
            return nil
        }
        return UInt32(bigEndian: addr.s_addr)
    }

    private static func isPrivateIPv4(_ ip: UInt32) -> Bool {
        let a = (ip >> 24) & 0xFF
        let b = (ip >> 16) & 0xFF
        if a == 0 || a == 10 || a == 127 { return true }
        if a == 100 && (64 ... 127).contains(b) { return true }
        if a == 169 && b == 254 { return true }
        if a == 172 && (16 ... 31).contains(b) { return true }
        if a == 192 && b == 168 { return true }
        if a >= 224 { return true }
        return false
    }

    private static func parseIPv6(_ host: String) -> [UInt8]? {
        var addr = in6_addr()
        guard host.withCString({ inet_pton(AF_INET6, $0, &addr) }) == 1 else {
            return nil
        }
        return withUnsafeBytes(of: &addr) { Array($0) }
    }

    private static func isPrivateIPv6(_ bytes: [UInt8]) -> Bool {
        guard bytes.count == 16 else { return true }
        let allZero = bytes.allSatisfy { $0 == 0 }
        let isLoopback = bytes[0 ..< 15].allSatisfy { $0 == 0 } && bytes[15] == 1
        let isULA = (bytes[0] & 0xFE) == 0xFC
        let isLinkLocal = bytes[0] == 0xFE && (bytes[1] & 0xC0) == 0x80
        let isMulticast = bytes[0] == 0xFF
        if allZero || isLoopback || isULA || isLinkLocal || isMulticast { return true }
        if let v4 = embeddedIPv4(bytes) { return isPrivateIPv4(v4) }
        return false
    }

    private static func embeddedIPv4(_ bytes: [UInt8]) -> UInt32? {
        let prefixZero10 = bytes[0 ..< 10].allSatisfy { $0 == 0 }
        let isMapped = prefixZero10 && bytes[10] == 0xFF && bytes[11] == 0xFF
        let isCompat = prefixZero10 && bytes[10] == 0 && bytes[11] == 0
        let isNAT64 = bytes[0] == 0x00 && bytes[1] == 0x64 && bytes[2] == 0xFF && bytes[3] == 0x9B && bytes[4 ..< 12].allSatisfy { $0 == 0 }
        guard isMapped || isCompat || isNAT64 else { return nil }
        return (UInt32(bytes[12]) << 24) | (UInt32(bytes[13]) << 16) | (UInt32(bytes[14]) << 8) | UInt32(bytes[15])
    }
}
