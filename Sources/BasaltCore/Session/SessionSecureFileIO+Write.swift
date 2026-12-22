import Darwin
import Foundation

public extension SessionSecureFileIO {
    static func readFileStats(
        root: URL,
        relativePath: String
    ) throws(SessionFileError) -> (exists: Bool, permissions: Int, size: Int64) {
        guard isSafeRelativePath(relativePath) else {
            throw .invalidPath(relativePath)
        }
        let segments = relativePath.split(separator: "/").map(String.init)
        let dirFD: Int32
        do {
            dirFD = try walkDirectoryFD(
                root: root,
                directorySegments: Array(segments.dropLast()),
                createMissing: false
            )
        } catch .fileNotFound {
            return (false, 0o644, 0)
        }
        defer { _ = Darwin.close(dirFD) }
        var st = stat()
        let leaf = segments[segments.count - 1]
        if Darwin.fstatat(dirFD, leaf, &st, AT_SYMLINK_NOFOLLOW) != 0 {
            if errno == ENOENT { return (false, 0o644, 0) }
            throw .ioFailure("fstatat failed for '\(relativePath)': \(posixMessage(errno))")
        }
        if (st.st_mode & S_IFMT) == S_IFLNK {
            throw .symlinkBlocked(relativePath)
        }
        guard (st.st_mode & S_IFMT) == S_IFREG else {
            throw .notRegularFile(relativePath)
        }
        return (true, Int(st.st_mode & 0o777), Int64(st.st_size))
    }

    static func writeAtomicFile(
        root: URL,
        relativePath: String,
        data: Data,
        permissions: mode_t = S_IRUSR | S_IWUSR
    ) throws(SessionFileError) {
        try withTaskCancellationShield { () throws(SessionFileError) in
            guard isSafeRelativePath(relativePath) else {
                throw .invalidPath(relativePath)
            }
            let segments = relativePath.split(separator: "/").map(String.init)
            let dirFD = try walkDirectoryFD(
                root: root,
                directorySegments: Array(segments.dropLast()),
                createMissing: true
            )
            defer { _ = Darwin.close(dirFD) }
            let leaf = segments[segments.count - 1]
            try ensureNotSymlinkOrDirectory(dirFD: dirFD, leaf: leaf, relativePath: relativePath)
            try writeTempAndRename(dirFD: dirFD, leaf: leaf, data: data, permissions: permissions)
        }
    }

    static func openNewLogFile(
        root: URL,
        relativePath: String,
        permissions: mode_t = S_IRUSR | S_IWUSR
    ) throws(SessionFileError) -> FileHandle {
        guard isSafeRelativePath(relativePath) else {
            throw .invalidPath(relativePath)
        }
        let segments = relativePath.split(separator: "/").map(String.init)
        let dirFD = try walkDirectoryFD(
            root: root,
            directorySegments: Array(segments.dropLast()),
            createMissing: true
        )
        defer { _ = Darwin.close(dirFD) }
        let leaf = segments[segments.count - 1]
        let fd = Darwin.openat(
            dirFD,
            leaf,
            O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC,
            permissions
        )
        guard fd >= 0 else {
            throw mapOpenError(errno, path: relativePath)
        }
        return FileHandle(fileDescriptor: fd, closeOnDealloc: true)
    }

    static func removeContainedFile(
        root: URL,
        relativePath: String
    ) throws(SessionFileError) {
        try withTaskCancellationShield { () throws(SessionFileError) in
            try removeContainedFileBody(root: root, relativePath: relativePath)
        }
    }
}

extension SessionSecureFileIO {
    package static func writeAtomicFile(
        directory: borrowing PosixFileDescriptor, leaf: String, data: Data
    ) throws(SessionFileError) {
        guard !leaf.contains("/"), isSafeRelativePath(leaf) else { throw .invalidPath(leaf) }
        let fd = directory.rawValue
        try ensureNotSymlinkOrDirectory(dirFD: fd, leaf: leaf, relativePath: leaf)
        try writeTempAndRename(dirFD: fd, leaf: leaf, data: data, permissions: S_IRUSR | S_IWUSR)
    }
}

private extension SessionSecureFileIO {
    static func removeContainedFileBody(
        root: URL,
        relativePath: String
    ) throws(SessionFileError) {
        guard isSafeRelativePath(relativePath) else {
            throw .invalidPath(relativePath)
        }
        let segments = relativePath.split(separator: "/").map(String.init)
        let dirFD: Int32
        do {
            dirFD = try walkDirectoryFD(
                root: root,
                directorySegments: Array(segments.dropLast()),
                createMissing: false
            )
        } catch .fileNotFound {
            return
        }
        defer { _ = Darwin.close(dirFD) }
        let leaf = segments[segments.count - 1]
        var st = stat()
        if Darwin.fstatat(dirFD, leaf, &st, AT_SYMLINK_NOFOLLOW) != 0 {
            if errno == ENOENT { return }
            throw .ioFailure("fstatat failed for '\(relativePath)': \(posixMessage(errno))")
        }
        if (st.st_mode & S_IFMT) == S_IFLNK {
            throw .symlinkBlocked(relativePath)
        }
        guard (st.st_mode & S_IFMT) == S_IFREG else {
            throw .notRegularFile(relativePath)
        }
        if Darwin.unlinkat(dirFD, leaf, 0) != 0, errno != ENOENT {
            throw .ioFailure("unlinkat failed for '\(relativePath)': \(posixMessage(errno))")
        }
    }

    static func ensureNotSymlinkOrDirectory(
        dirFD: Int32,
        leaf: String,
        relativePath: String
    ) throws(SessionFileError) {
        var st = stat()
        guard Darwin.fstatat(dirFD, leaf, &st, AT_SYMLINK_NOFOLLOW) == 0 else { return }
        let kind = st.st_mode & S_IFMT
        if kind == S_IFLNK { throw .symlinkBlocked(relativePath) }
        if kind != S_IFREG { throw .notRegularFile(relativePath) }
    }

    static func writeTempAndRename(
        dirFD: Int32,
        leaf: String,
        data: Data,
        permissions: mode_t
    ) throws(SessionFileError) {
        let tempName = ".\(leaf).tmp.\(UUID().uuidString)"
        let tempFD = Darwin.openat(
            dirFD,
            tempName,
            O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC,
            permissions
        )
        guard tempFD >= 0 else {
            throw mapOpenError(errno, path: tempName)
        }
        do {
            try writeAllBytes(fd: tempFD, data: data, label: tempName)
            guard Darwin.fsync(tempFD) == 0 else {
                throw SessionFileError.ioFailure("fsync failed for '\(tempName)': \(posixMessage(errno))")
            }
            _ = Darwin.close(tempFD)
        } catch let error as SessionFileError {
            _ = Darwin.close(tempFD)
            _ = Darwin.unlinkat(dirFD, tempName, 0)
            throw error
        } catch {
            _ = Darwin.close(tempFD)
            _ = Darwin.unlinkat(dirFD, tempName, 0)
            throw .ioFailure(error.localizedDescription)
        }
        guard Darwin.renameat(dirFD, tempName, dirFD, leaf) == 0 else {
            _ = Darwin.unlinkat(dirFD, tempName, 0)
            throw .ioFailure("renameat failed for '\(leaf)': \(posixMessage(errno))")
        }
        _ = Darwin.fsync(dirFD)
    }

    static func writeAllBytes(
        fd: Int32,
        data: Data,
        label: String
    ) throws(SessionFileError) {
        var offset = 0
        while offset < data.count {
            let written: Int = data.withUnsafeBytes { raw in
                guard let base = raw.baseAddress else { return 0 }
                return Darwin.write(fd, base.advanced(by: offset), data.count - offset)
            }
            if written < 0 {
                if errno == EINTR { continue }
                throw .ioFailure("write failed for '\(label)': \(posixMessage(errno))")
            }
            if written == 0 {
                throw .ioFailure("write returned zero bytes for '\(label)'")
            }
            offset += written
        }
    }
}
