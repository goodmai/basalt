import Darwin
import Foundation

public enum SessionFileError: Error, Sendable, Equatable, LocalizedError {
    case invalidPath(String)
    case pathEscapesRoot(String)
    case symlinkBlocked(String)
    case notRegularFile(String)
    case fileTooLarge(path: String, maxBytes: Int64)
    case fileNotFound(String)
    case ioFailure(String)

    public var errorDescription: String? {
        switch self {
        case .invalidPath(let path):
            "Invalid path '\(path)'"
        case .pathEscapesRoot(let path):
            "Path escapes root directory: '\(path)'"
        case .symlinkBlocked(let path):
            "Symbolic link blocked by O_NOFOLLOW: '\(path)'"
        case .notRegularFile(let path):
            "Path is not a regular file: '\(path)'"
        case .fileTooLarge(let path, let maxBytes):
            "File '\(path)' exceeds \(maxBytes) byte limit"
        case .fileNotFound(let path):
            "File not found: '\(path)'"
        case .ioFailure(let reason):
            "Session file I/O failed: \(reason)"
        }
    }
}

public enum SessionSecureFileIO {
    public static func isSafeRelativePath(_ relativePath: String) -> Bool {
        guard !relativePath.isEmpty,
              !relativePath.hasPrefix("/"),
              !relativePath.contains("\0") else {
            return false
        }
        let segments = relativePath.split(separator: "/", omittingEmptySubsequences: false)
        guard !segments.isEmpty else { return false }
        return !segments.contains { $0.isEmpty || $0 == "." || $0 == ".." }
    }

    public static func normalizeRelativeSegments(
        _ rawRelative: String
    ) throws(SessionFileError) -> [String] {
        guard !rawRelative.contains("\0") else {
            throw .invalidPath(rawRelative)
        }
        var stack: [String] = []
        for part in rawRelative.split(separator: "/", omittingEmptySubsequences: false) {
            if part.isEmpty || part == "." { continue }
            if part == ".." {
                if stack.isEmpty {
                    throw .pathEscapesRoot(rawRelative)
                }
                stack.removeLast()
            } else {
                stack.append(String(part))
            }
        }
        return stack
    }

    public static func ensureDirectory(
        at url: URL,
        permissions: Int = 0o700
    ) throws(SessionFileError) -> URL {
        let rawPath = stripTrailingSlashes(url.path)
        guard !rawPath.isEmpty,
              !rawPath.contains("\0"),
              !rawPath.split(separator: "/").contains("..") else {
            throw .invalidPath(url.path)
        }
        var existingStat = stat()
        if Darwin.lstat(rawPath, &existingStat) == 0 {
            if (existingStat.st_mode & S_IFMT) == S_IFLNK {
                throw .symlinkBlocked(rawPath)
            }
            if (existingStat.st_mode & S_IFMT) != S_IFDIR {
                throw .ioFailure("Expected directory at '\(rawPath)'")
            }
        } else {
            do {
                try FileManager.default.createDirectory(
                    at: URL(fileURLWithPath: rawPath),
                    withIntermediateDirectories: true,
                    attributes: [.posixPermissions: permissions]
                )
            } catch {
                throw .ioFailure("Cannot create directory '\(rawPath)': \(error.localizedDescription)")
            }
        }
        guard let resolved = canonicalPath(rawPath) else {
            throw .ioFailure("Cannot resolve canonical directory path '\(rawPath)'")
        }
        var verifiedStat = stat()
        guard Darwin.lstat(resolved, &verifiedStat) == 0,
              (verifiedStat.st_mode & S_IFMT) == S_IFDIR else {
            throw .symlinkBlocked(resolved)
        }
        let dirFD = Darwin.open(resolved, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
        guard dirFD >= 0 else {
            throw .symlinkBlocked(resolved)
        }
        defer { _ = Darwin.close(dirFD) }
        _ = Darwin.fchmod(dirFD, mode_t(permissions))
        return URL(fileURLWithPath: resolved, isDirectory: true)
    }

    public static func canonicalExistingDirectory(
        at url: URL
    ) throws(SessionFileError) -> URL {
        let rawPath = stripTrailingSlashes(url.path)
        guard !rawPath.isEmpty, !rawPath.contains("\0") else {
            throw .invalidPath(url.path)
        }
        var st = stat()
        guard Darwin.lstat(rawPath, &st) == 0 else {
            throw .fileNotFound(rawPath)
        }
        if (st.st_mode & S_IFMT) == S_IFLNK {
            throw .symlinkBlocked(rawPath)
        }
        guard (st.st_mode & S_IFMT) == S_IFDIR,
              let resolved = canonicalPath(rawPath) else {
            throw .ioFailure("Not a directory: '\(rawPath)'")
        }
        return URL(fileURLWithPath: resolved, isDirectory: true)
    }

    public static func canonicalPath(_ path: String) -> String? {
        guard let ptr = Darwin.realpath(path, nil) else { return nil }
        defer { Darwin.free(ptr) }
        return String(cString: ptr)
    }
}

public extension SessionSecureFileIO {
    static func readRegularFile(
        root: URL,
        relativePath: String,
        maxBytes: Int64
    ) throws(SessionFileError) -> Data {
        let opened = try openContainedRegularFile(root: root, relativePath: relativePath)
        guard opened.size >= 0, opened.size <= maxBytes else {
            throw .fileTooLarge(path: relativePath, maxBytes: maxBytes)
        }
        let readLimit = maxBytes >= Int64(Int.max) ? Int.max : Int(maxBytes) + 1
        do {
            let data = try opened.handle.read(upToCount: readLimit) ?? Data()
            guard Int64(data.count) <= maxBytes else {
                throw SessionFileError.fileTooLarge(path: relativePath, maxBytes: maxBytes)
            }
            return data
        } catch let error as SessionFileError {
            throw error
        } catch {
            throw .ioFailure("Failed reading '\(relativePath)': \(error.localizedDescription)")
        }
    }

    static func readBoundedPrefix(
        root: URL,
        relativePath: String,
        maxBytes: Int
    ) throws(SessionFileError) -> (data: Data, truncated: Bool) {
        let cap = max(0, maxBytes)
        let opened = try openContainedRegularFile(root: root, relativePath: relativePath)
        let readLimit = cap == Int.max ? cap : cap + 1
        do {
            let raw = try opened.handle.read(upToCount: readLimit) ?? Data()
            if raw.count > cap {
                return (Data(raw.prefix(cap)), true)
            }
            return (raw, false)
        } catch {
            throw .ioFailure("Failed reading '\(relativePath)': \(error.localizedDescription)")
        }
    }
}

extension SessionSecureFileIO {
    static func openContainedRegularFile(
        root: URL,
        relativePath: String
    ) throws(SessionFileError) -> (handle: FileHandle, size: Int64) {
        guard isSafeRelativePath(relativePath) else {
            throw .invalidPath(relativePath)
        }
        let segments = relativePath.split(separator: "/").map(String.init)
        let dirFD = try walkDirectoryFD(
            root: root,
            directorySegments: Array(segments.dropLast()),
            createMissing: false
        )
        defer { _ = Darwin.close(dirFD) }
        let leaf = segments[segments.count - 1]
        let fd = Darwin.openat(dirFD, leaf, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC, 0)
        guard fd >= 0 else {
            throw mapOpenError(errno, path: relativePath)
        }
        let handle = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
        var st = stat()
        guard Darwin.fstat(fd, &st) == 0 else {
            throw .ioFailure("fstat failed for '\(relativePath)': \(posixMessage(errno))")
        }
        guard (st.st_mode & S_IFMT) == S_IFREG else {
            throw .notRegularFile(relativePath)
        }
        return (handle, Int64(st.st_size))
    }

    static func stripTrailingSlashes(_ path: String) -> String {
        var out = path
        while out.count > 1, out.hasSuffix("/") { out.removeLast() }
        return out
    }

    static func walkDirectoryFD(
        root: URL,
        directorySegments: [String],
        createMissing: Bool
    ) throws(SessionFileError) -> Int32 {
        var currentFD = Darwin.open(
            root.path,
            O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC
        )
        guard currentFD >= 0 else {
            throw mapOpenError(errno, path: root.path)
        }
        do {
            for segment in directorySegments {
                let nextFD = try stepDirectorySegment(
                    parentFD: currentFD,
                    segment: segment,
                    createMissing: createMissing
                )
                _ = Darwin.close(currentFD)
                currentFD = nextFD
            }
        } catch {
            _ = Darwin.close(currentFD)
            throw error
        }
        return currentFD
    }

    static func stepDirectorySegment(
        parentFD: Int32,
        segment: String,
        createMissing: Bool
    ) throws(SessionFileError) -> Int32 {
        let flags = O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC
        let first = Darwin.openat(parentFD, segment, flags, 0)
        if first >= 0 { return first }
        if errno == ENOENT, createMissing {
            if Darwin.mkdirat(parentFD, segment, S_IRWXU) != 0, errno != EEXIST {
                throw .ioFailure("mkdirat '\(segment)' failed: \(posixMessage(errno))")
            }
            let retry = Darwin.openat(parentFD, segment, flags, 0)
            if retry >= 0 { return retry }
        }
        throw mapOpenError(errno, path: segment)
    }

    static func mapOpenError(_ code: Int32, path: String) -> SessionFileError {
        switch code {
        case ELOOP: .symlinkBlocked(path)
        case ENOENT: .fileNotFound(path)
        case ENOTDIR: .invalidPath(path)
        default: .ioFailure("Cannot open '\(path)': \(posixMessage(code))")
        }
    }

    static func posixMessage(_ code: Int32) -> String {
        String(cString: strerror(code))
    }
}
