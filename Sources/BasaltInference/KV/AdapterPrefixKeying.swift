import BasaltCore
import CryptoKit
import Darwin
import Foundation
import MLX

public enum AdapterContentDigest {
    private static let readChunkSize = 1 << 20
    private static let relevantExtensions: Set<String> = ["safetensors", "json", "bin", "gguf"]

    public static func directorySHA256(at directory: URL) -> String {
        let root = directory.resolvingSymlinksInPath().standardizedFileURL
        let rootPrefix = root.path.hasSuffix("/") ? root.path : root.path + "/"
        var hasher = SHA256()
        hasher.update(data: Data("adapter-content-sha256-v1\0".utf8))
        let files = collectRelevantFiles(under: root, rootPrefix: rootPrefix)
        for (relative, url) in files {
            hasher.update(data: Data("\(relative)\0".utf8))
            hashRegularFile(at: url, into: &hasher)
        }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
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

    private static func collectRelevantFiles(under root: URL, rootPrefix: String) -> [(String, URL)] {
        guard let enumerator = FileManager.default.enumerator(
            at: root,
            includingPropertiesForKeys: [.isRegularFileKey, .isSymbolicLinkKey],
            options: [.skipsHiddenFiles]
        ) else { return [] }
        var found: [(String, URL)] = []
        while let item = enumerator.nextObject() as? URL {
            let ext = item.pathExtension.lowercased()
            guard relevantExtensions.contains(ext) else { continue }
            let resolved = item.resolvingSymlinksInPath().standardizedFileURL
            guard resolved.path.hasPrefix(rootPrefix) else { continue }
            let relative = String(resolved.path.dropFirst(rootPrefix.count))
            found.append((relative, resolved))
        }
        found.sort { $0.0 < $1.0 }
        return found
    }

    private static func hashRegularFile(at url: URL, into hasher: inout SHA256) {
        let fd = open(url.path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
        guard fd >= 0 else {
            hasher.update(data: Data("unreadable\0".utf8))
            return
        }
        defer { _ = close(fd) }
        var st = stat()
        guard fstat(fd, &st) == 0, (st.st_mode & S_IFMT) == S_IFREG else {
            hasher.update(data: Data("nonregular\0".utf8))
            return
        }
        var buffer = [UInt8](repeating: 0, count: readChunkSize)
        var total: UInt64 = 0
        while true {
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
                break
            }
        }
        hasher.update(data: Data("\(total)\0".utf8))
    }
}
