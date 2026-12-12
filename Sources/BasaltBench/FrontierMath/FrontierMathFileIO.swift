import Foundation

public enum FrontierMathFileIO {
    public static let maxArtifactBytes = 32 * 1024 * 1024

    public static func readRegularFile(
        at fileURL: URL,
        under root: URL? = nil,
        maxBytes: Int = maxArtifactBytes
    ) throws -> Data {
        try HFEFileGuard.readRegularFileNoFollow(at: fileURL, under: root, maxBytes: maxBytes)
    }

    public static func readUTF8(
        at fileURL: URL,
        under root: URL? = nil,
        maxBytes: Int = maxArtifactBytes
    ) throws -> String {
        let data = try readRegularFile(at: fileURL, under: root, maxBytes: maxBytes)
        return String(decoding: data, as: UTF8.self)
    }

    public static func isRegularFileNoFollow(at url: URL) -> Bool {
        var st = stat()
        return Darwin.lstat(url.path, &st) == 0 && (st.st_mode & S_IFMT) == S_IFREG
    }

    public static func isDirectoryNoFollow(at url: URL) -> Bool {
        var st = stat()
        return Darwin.lstat(url.path, &st) == 0 && (st.st_mode & S_IFMT) == S_IFDIR
    }

    public static func listRegularFiles(
        in directory: URL,
        under root: URL,
        extensions: Set<String>,
        maxCount: Int = 2048
    ) throws -> [URL] {
        guard isDirectoryNoFollow(at: directory) else { return [] }
        if directory.standardizedFileURL.path != root.standardizedFileURL.path {
            try HFEFileGuard.verifyContainedNoSymlink(fileURL: directory, under: root)
        }
        var results: [URL] = []
        try collectRegularFiles(
            in: directory,
            under: root,
            extensions: extensions,
            maxCount: maxCount,
            into: &results
        )
        return results.sorted { $0.path < $1.path }
    }

    private static func collectRegularFiles(
        in directory: URL,
        under root: URL,
        extensions: Set<String>,
        maxCount: Int,
        into results: inout [URL]
    ) throws {
        guard results.count < maxCount else { return }
        let names = try FileManager.default.contentsOfDirectory(atPath: directory.path).sorted()
        for name in names {
            if results.count >= maxCount { break }
            if name.hasPrefix(".") { continue }
            let child = directory.appendingPathComponent(name)
            var st = stat()
            guard Darwin.lstat(child.path, &st) == 0 else { continue }
            let kind = st.st_mode & S_IFMT
            if kind == S_IFLNK { continue }
            if kind == S_IFDIR {
                try HFEFileGuard.verifyContainedNoSymlink(fileURL: child, under: root)
                try collectRegularFiles(in: child, under: root, extensions: extensions, maxCount: maxCount, into: &results)
            } else if kind == S_IFREG {
                let ext = child.pathExtension.lowercased()
                if extensions.isEmpty || extensions.contains(ext) {
                    try HFEFileGuard.verifyContainedNoSymlink(fileURL: child, under: root)
                    results.append(child)
                }
            }
        }
    }

    public static func writePrivateRegularFile(_ data: Data, to fileURL: URL) throws {
        let rawPath = fileURL.path
        guard !rawPath.isEmpty, !rawPath.contains("\0"),
              !rawPath.split(separator: "/", omittingEmptySubsequences: false).contains("..") else {
            throw BenchmarkError.invalidResponse("unsafe output path '\(rawPath)'")
        }
        let parent = fileURL.deletingLastPathComponent()
        try FileManager.default.createDirectory(
            at: parent,
            withIntermediateDirectories: true,
            attributes: [.posixPermissions: 0o700]
        )
        let fd = Darwin.open(rawPath, O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW | O_CLOEXEC, 0o600)
        if fd < 0 {
            let code = errno
            let detail = code == ELOOP ? "symbolic links are not permitted" : String(cString: strerror(code))
            throw BenchmarkError.invalidResponse("failed to write '\(rawPath)': \(detail)")
        }
        var closed = false
        defer { if !closed { _ = Darwin.close(fd) } }
        try validateAndWriteAll(fd: fd, data: data, path: rawPath)
        closed = true
        guard Darwin.close(fd) == 0 else {
            throw BenchmarkError.invalidResponse("failed to close '\(rawPath)': \(String(cString: strerror(errno)))")
        }
    }

    private static func validateAndWriteAll(fd: Int32, data: Data, path: String) throws {
        var st = stat()
        guard Darwin.fstat(fd, &st) == 0, (st.st_mode & S_IFMT) == S_IFREG else {
            throw BenchmarkError.invalidResponse("destination '\(path)' must be a regular file")
        }
        guard Darwin.fchmod(fd, 0o600) == 0 else {
            throw BenchmarkError.invalidResponse("failed to set 0600 permissions on '\(path)'")
        }
        var writeErr: Int32?
        data.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            var written = 0
            while written < raw.count {
                let n = Darwin.write(fd, base.advanced(by: written), raw.count - written)
                if n < 0 {
                    if errno == EINTR { continue }
                    writeErr = errno
                    return
                }
                written += n
            }
        }
        if let writeErr {
            throw BenchmarkError.invalidResponse("write failed for '\(path)': \(String(cString: strerror(writeErr)))")
        }
        guard Darwin.fsync(fd) == 0 else {
            throw BenchmarkError.invalidResponse("fsync failed for '\(path)': \(String(cString: strerror(errno)))")
        }
    }

    public static func parseJSONObject(_ data: Data, label: String) throws -> [String: Any] {
        let parsed: Any
        do {
            parsed = try JSONSerialization.jsonObject(with: data, options: [])
        } catch {
            throw BenchmarkError.invalidResponse("\(label): malformed JSON (\(error.localizedDescription))")
        }
        guard let object = parsed as? [String: Any] else {
            throw BenchmarkError.invalidResponse("\(label): expected JSON object")
        }
        return object
    }

    public static func makeEncoder() -> JSONEncoder {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        encoder.nonConformingFloatEncodingStrategy = .convertToString(
            positiveInfinity: "inf",
            negativeInfinity: "-inf",
            nan: "nan"
        )
        return encoder
    }
}

public extension FrontierMathFileIO {
    static func parseCSVRows(_ text: String) -> [[String]] {
        var rows: [[String]] = []
        var row: [String] = []
        var field = ""
        var inQuotes = false
        let chars = Array(text)
        var idx = 0
        while idx < chars.count {
            let ch = chars[idx]
            if inQuotes {
                if ch == "\"" {
                    if idx + 1 < chars.count && chars[idx + 1] == "\"" {
                        field.append("\"")
                        idx += 1
                    } else {
                        inQuotes = false
                    }
                } else {
                    field.append(ch)
                }
            } else if ch == "\"" {
                inQuotes = true
            } else if ch == "," {
                row.append(field)
                field = ""
            } else if ch == "\n" || ch == "\r" {
                if ch == "\r" && idx + 1 < chars.count && chars[idx + 1] == "\n" { idx += 1 }
                row.append(field)
                rows.append(row)
                row = []
                field = ""
            } else {
                field.append(ch)
            }
            idx += 1
        }
        if !field.isEmpty || !row.isEmpty {
            row.append(field)
            rows.append(row)
        }
        return rows
    }
}
