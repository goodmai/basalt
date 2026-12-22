import BasaltCore
import CryptoKit
import Darwin
import Foundation
import MLX

public enum AdapterContentDigest {
    private static let readChunkSize = 1 << 20
    private static let relevantExtensions: Set<String> = ["safetensors", "json", "bin", "gguf"]

    public static func directorySHA256(at directory: URL) -> String {
        digest(at: directory, continuing: { true }).hex
    }

    package static func verifiedSHA256(at directory: URL, continuing: @Sendable () -> Bool) -> String? {
        let result = digest(at: directory, continuing: continuing)
        return result.complete && continuing() ? result.hex : nil
    }

    private static func digest(at directory: URL, continuing: @Sendable () -> Bool) -> (hex: String, complete: Bool) {
        let path = HubPathContainment.canonicalPath(directory.path) ?? directory.path
        let root = URL(fileURLWithPath: path, isDirectory: true)
        let rootPrefix = root.path.hasSuffix("/") ? root.path : root.path + "/"
        var hasher = SHA256()
        hasher.update(data: Data("adapter-content-sha256-v1\0".utf8))
        let found = collectRelevantFiles(under: root, rootPrefix: rootPrefix, continuing: continuing)
        var complete = found.valid && !found.files.isEmpty
        for (relative, url) in found.files {
            guard continuing() else { return ("", false) }
            hasher.update(data: Data("\(relative)\0".utf8))
            let source = root.appending(path: relative)
            if !hashRegularFile(at: url, source: source, into: &hasher, continuing: continuing) { complete = false }
        }
        return (hasher.finalize().map { String(format: "%02x", $0) }.joined(), complete)
    }

    public static func tensorDictionarySHA256(_ tensors: [String: MLXArray]) -> String {
        var hasher = SHA256()
        hasher.update(data: Data("adapter-tensors-sha256-v1\0".utf8))
        for key in tensors.keys.sorted() {
            guard let array = tensors[key] else { continue }
            let flat = contiguous(array)
            eval(flat)
            hasher.update(data: Data("\(key)\0\(flat.dtype)\0\(flat.shape)\0".utf8))
            hasher.update(data: flat.asData().data)
        }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }

    public static func namespaceTag(name: String, sha256: String) -> String {
        "\(name)@sha256:\(sha256)"
    }

    private static func collectRelevantFiles(
        under root: URL, rootPrefix: String, continuing: @Sendable () -> Bool
    ) -> (files: [(String, URL)], valid: Bool) {
        guard let enumerator = FileManager.default.enumerator(
            at: root,
            includingPropertiesForKeys: [.isRegularFileKey, .isSymbolicLinkKey],
            options: [.skipsHiddenFiles]
        ) else { return ([], false) }
        var found: [(String, URL)] = []
        var valid = true
        while let item = enumerator.nextObject() as? URL {
            guard continuing() else { return ([], false) }
            let ext = item.pathExtension.lowercased()
            guard relevantExtensions.contains(ext) else { continue }
            guard item.path.hasPrefix(rootPrefix), let target = HubPathContainment.canonicalPath(item.path),
                  target.hasPrefix(rootPrefix) || HubPathContainment.isUnderHubBlobs(canonicalPath: target, directory: root)
            else {
                valid = false
                continue
            }
            let relative = String(item.path.dropFirst(rootPrefix.count))
            found.append((relative, URL(fileURLWithPath: target, isDirectory: false)))
        }
        found.sort { $0.0 < $1.0 }
        return (found, valid)
    }

    private static func hashRegularFile(
        at url: URL, source: URL, into hasher: inout SHA256, continuing: @Sendable () -> Bool
    ) -> Bool {
        let fd = open(url.path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
        guard fd >= 0 else {
            hasher.update(data: Data("unreadable\0".utf8))
            return false
        }
        defer { _ = close(fd) }
        var st = stat()
        guard fstat(fd, &st) == 0, (st.st_mode & S_IFMT) == S_IFREG else {
            hasher.update(data: Data("nonregular\0".utf8))
            return false
        }
        guard let stamp = try? StreamingShardStamp(fd) else { return false }
        var buffer = [UInt8](repeating: 0, count: readChunkSize)
        var total: UInt64 = 0
        while continuing() {
            let count = buffer.withUnsafeMutableBytes { ptr -> Int in
                guard let base = ptr.baseAddress else { return -1 }
                return read(fd, base, readChunkSize)
            }
            if count > 0 {
                total += UInt64(count)
                buffer.withUnsafeBytes { ptr in
                    hasher.update(bufferPointer: UnsafeRawBufferPointer(start: ptr.baseAddress, count: count))
                }
            } else if count == 0 {
                break
            } else if errno == EINTR {
                continue
            } else {
                return false
            }
        }
        hasher.update(data: Data("\(total)\0".utf8))
        guard continuing(), let current = PosixIO.fileStatus(path: source.path) else { return false }
        return UInt64(exactly: st.st_size) == total && (try? StreamingShardStamp(fd)) == stamp
            && current.st_ino == st.st_ino && current.st_dev == st.st_dev
    }
}
