import BasaltCore
import CryptoKit
import Foundation

public actor ToolMediaCache {
    public static let maxImagesPerCall = 4
    public static let maxBase64Chars = 24_000_000
    public static let maxDecodedBytes = 18 * 1024 * 1024
    public static let referencePrefix = "basalt-tool-media:"
    public static let allowedMIMEs: [String: String] = [
        "image/png": "png",
        "image/jpeg": "jpg",
        "image/webp": "webp",
    ]

    public let rootDirectory: URL
    public let imageResultsEnabled: Bool

    public init(rootDirectory: URL, imageResultsEnabled: Bool = true) {
        self.rootDirectory = rootDirectory
        self.imageResultsEnabled = imageResultsEnabled
    }

    public static func isValidBasename(_ basename: String) -> Bool {
        let parts = basename.split(separator: ".", maxSplits: 2, omittingEmptySubsequences: false)
        guard parts.count == 2 else { return false }
        let hex = parts[0]
        let ext = parts[1]
        guard hex.count == 64,
              hex.unicodeScalars.allSatisfy({ ($0 >= "0" && $0 <= "9") || ($0 >= "a" && $0 <= "f") }),
              ext == "png" || ext == "jpg" || ext == "webp" else {
            return false
        }
        return true
    }

    public static func mimeType(forBasename basename: String) -> String {
        if basename.hasSuffix(".png") { return "image/png" }
        if basename.hasSuffix(".jpg") { return "image/jpeg" }
        return "image/webp"
    }

    public func store(base64: String, mime: String) throws(BasaltError) -> String {
        guard imageResultsEnabled else {
            throw .invalidRequestStructure(details: "tool image_results is disabled")
        }
        let normalizedMime = mime.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard let ext = Self.allowedMIMEs[normalizedMime] else {
            throw .invalidRequestStructure(details: "unsupported tool media MIME '\(mime)'")
        }
        guard base64.count <= Self.maxBase64Chars else {
            throw .invalidRequestStructure(details: "tool media base64 payload exceeds \(Self.maxBase64Chars) chars")
        }
        guard let data = Data(base64Encoded: base64, options: .ignoreUnknownCharacters),
              !data.isEmpty,
              data.count <= Self.maxDecodedBytes else {
            throw .invalidRequestStructure(details: "tool media payload invalid or exceeds \(Self.maxDecodedBytes) bytes")
        }
        let sha = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
        let basename = "\(sha).\(ext)"
        do {
            try FileManager.default.createDirectory(
                at: rootDirectory,
                withIntermediateDirectories: true,
                attributes: [.posixPermissions: 0o700]
            )
            let fileURL = rootDirectory.appendingPathComponent(basename)
            if !FileManager.default.fileExists(atPath: fileURL.path) {
                try data.write(to: fileURL, options: .atomic)
            }
        } catch {
            throw .invalidRequestStructure(details: "failed to write tool media: \(error.localizedDescription)")
        }
        return "\(Self.referencePrefix)\(basename)"
    }

    public func storeBatch(_ items: [(base64: String, mime: String)]) throws(BasaltError) -> [String] {
        guard items.count <= Self.maxImagesPerCall else {
            throw .invalidRequestStructure(details: "at most \(Self.maxImagesPerCall) tool media images allowed per call")
        }
        var refs: [String] = []
        refs.reserveCapacity(items.count)
        for item in items {
            refs.append(try store(base64: item.base64, mime: item.mime))
        }
        return refs
    }

    public func resolve(reference: String) -> URL? {
        guard imageResultsEnabled, reference.hasPrefix(Self.referencePrefix) else { return nil }
        let basename = String(reference.dropFirst(Self.referencePrefix.count))
        return resolveBasename(basename)
    }

    public func resolveBasename(_ basename: String) -> URL? {
        guard imageResultsEnabled, Self.isValidBasename(basename) else { return nil }
        let url = rootDirectory.appendingPathComponent(basename)
        return FileManager.default.fileExists(atPath: url.path) ? url : nil
    }
}
