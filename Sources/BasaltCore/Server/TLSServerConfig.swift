import Darwin
import Foundation

public enum TLSProtocolVersion: String, Sendable, Equatable, Codable, CaseIterable {
    case tls12 = "1.2"
    case tls13 = "1.3"
}

public enum TLSConfigError: Error, Sendable, Equatable, LocalizedError {
    case invalidPort(Int)
    case missingPath(field: String)
    case unreadableFile(field: String, path: String, reason: String)
    case invalidPEM(field: String, path: String, expectedHeader: String)
    case missingClientCAForMTLS
    case insecureKeyPermissions(path: String, mode: UInt16)

    public var errorDescription: String? {
        switch self {
        case .invalidPort(let port):
            "TLS port must be in 1...65535, got \(port)"
        case .missingPath(let field):
            "TLS \(field) path must not be empty"
        case .unreadableFile(let field, let path, let reason):
            "TLS \(field) file '\(path)' cannot be read: \(reason)"
        case .invalidPEM(let field, let path, let expectedHeader):
            "TLS \(field) file '\(path)' is missing PEM block \(expectedHeader)"
        case .missingClientCAForMTLS:
            "mTLS (--tls-require-client-cert) requires --tls-client-ca"
        case .insecureKeyPermissions(let path, let mode):
            "TLS private key '\(path)' has overly broad permissions (0o\(String(mode, radix: 8))); restrict to 0600 or 0400"
        }
    }
}

public struct TLSServerConfig: Sendable, Equatable, Codable {
    public let port: Int
    public let certPath: String
    public let keyPath: String
    public let clientCAPath: String?
    public let requireClientCert: Bool
    public let minimumVersion: TLSProtocolVersion
    public var enforceStrictKeyPermissions: Bool = true

    public init(
        port: Int = 8443,
        certPath: String,
        keyPath: String,
        clientCAPath: String? = nil,
        requireClientCert: Bool = false,
        minimumVersion: TLSProtocolVersion = .tls13
    ) {
        self.port = port
        self.certPath = certPath
        self.keyPath = keyPath
        self.clientCAPath = clientCAPath
        self.requireClientCert = requireClientCert
        self.minimumVersion = minimumVersion
    }

    public var isMTLS: Bool {
        requireClientCert && !(clientCAPath?.isEmpty ?? true)
    }

    public func validate() throws(TLSConfigError) {
        guard (1 ... 65_535).contains(port) else {
            throw .invalidPort(port)
        }
        let cert = certPath.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cert.isEmpty else { throw .missingPath(field: "certificate") }
        let key = keyPath.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !key.isEmpty else { throw .missingPath(field: "private key") }
        let certData = try Self.readRegularFile(path: cert, field: "certificate", checkPrivateMode: false)
        try Self.requirePEM(certData, markers: ["-----BEGIN CERTIFICATE-----"], field: "certificate", path: cert)
        let keyData = try Self.readRegularFile(path: key, field: "private key", checkPrivateMode: enforceStrictKeyPermissions)
        let dashes = String(repeating: "-", count: 5)
        try Self.requirePEM(
            keyData,
            markers: ["PRIVATE KEY", "RSA PRIVATE KEY", "EC PRIVATE KEY"].map { "\(dashes)BEGIN \($0)\(dashes)" },
            field: "private key",
            path: key
        )
        if requireClientCert {
            guard let ca = clientCAPath?.trimmingCharacters(in: .whitespacesAndNewlines), !ca.isEmpty else {
                throw .missingClientCAForMTLS
            }
            let caData = try Self.readRegularFile(path: ca, field: "client CA", checkPrivateMode: false)
            try Self.requirePEM(caData, markers: ["-----BEGIN CERTIFICATE-----"], field: "client CA", path: ca)
        } else if let ca = clientCAPath?.trimmingCharacters(in: .whitespacesAndNewlines), !ca.isEmpty {
            let caData = try Self.readRegularFile(path: ca, field: "client CA", checkPrivateMode: false)
            try Self.requirePEM(caData, markers: ["-----BEGIN CERTIFICATE-----"], field: "client CA", path: ca)
        }
    }

    private static func readRegularFile(
        path: String,
        field: String,
        checkPrivateMode: Bool
    ) throws(TLSConfigError) -> Data {
        guard !path.contains("\0") else {
            throw .unreadableFile(field: field, path: path, reason: "contains NUL byte")
        }
        let expanded = (path as NSString).expandingTildeInPath
        let fd = Darwin.open(expanded, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
        guard fd >= 0 else {
            throw .unreadableFile(field: field, path: path, reason: String(cString: strerror(errno)))
        }
        defer { _ = Darwin.close(fd) }
        var st = stat()
        guard Darwin.fstat(fd, &st) == 0, (st.st_mode & S_IFMT) == S_IFREG else {
            throw .unreadableFile(field: field, path: path, reason: "must be a regular file (symlinks disallowed)")
        }
        if checkPrivateMode {
            let perms = UInt16(st.st_mode & 0o777)
            if (perms & 0o077) != 0 {
                throw .insecureKeyPermissions(path: path, mode: perms)
            }
        }
        guard st.st_size > 0, st.st_size <= 4 * 1024 * 1024 else {
            throw .unreadableFile(field: field, path: path, reason: "file size out of bounds (1 B ... 4 MiB)")
        }
        do {
            return try FileHandle(fileDescriptor: fd, closeOnDealloc: false).read(upToCount: 4 * 1024 * 1024) ?? Data()
        } catch {
            throw .unreadableFile(field: field, path: path, reason: error.localizedDescription)
        }
    }

    private static func requirePEM(
        _ data: Data,
        markers: [String],
        field: String,
        path: String
    ) throws(TLSConfigError) {
        let text = String(decoding: data, as: UTF8.self)
        guard markers.contains(where: { text.contains($0) }) else {
            throw .invalidPEM(field: field, path: path, expectedHeader: markers[0])
        }
    }
}
