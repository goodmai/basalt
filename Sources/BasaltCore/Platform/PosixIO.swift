import Darwin
import Foundation

public struct PosixFileDescriptor: ~Copyable, Sendable {
    public private(set) var rawValue: Int32

    public init(rawValue: Int32) {
        self.rawValue = rawValue
    }

    deinit {
        if rawValue >= 0 {
            _ = Darwin.close(rawValue)
        }
    }

    public consuming func close() {
        let fd = rawValue
        rawValue = -1
        if fd >= 0 {
            _ = Darwin.close(fd)
        }
    }

    public borrowing func stat() throws(BasaltError) -> Darwin.stat {
        guard rawValue >= 0 else {
            throw .invalidRequestStructure(details: "posix: closed file descriptor")
        }
        var info = Darwin.stat()
        guard Darwin.fstat(rawValue, &info) == 0 else {
            throw .invalidRequestStructure(details: "posix: fstat failed (\(PosixIO.errnoMessage()))")
        }
        return info
    }

    public borrowing func readAll(maxBytes: Int, path: String = "<fd>") throws(BasaltError) -> Data {
        let info = try stat()
        guard (info.st_mode & S_IFMT) == S_IFREG else {
            throw .invalidRequestStructure(details: "posix: \(path) must be a regular file")
        }
        guard info.st_size >= 0, info.st_size <= Int64(maxBytes) else {
            throw .invalidRequestStructure(details: "posix: \(path) exceeds \(maxBytes) byte limit")
        }
        let expected = Int(info.st_size)
        guard expected > 0 else { return Data() }
        var bytes = [UInt8](repeating: 0, count: expected)
        var offset = 0
        while offset < expected {
            let chunk = bytes.withUnsafeMutableBytes { raw -> Int in
                guard let base = raw.baseAddress else { return -1 }
                return Darwin.read(rawValue, base + offset, expected - offset)
            }
            if chunk < 0, errno == EINTR { continue }
            guard chunk > 0 else {
                throw .invalidRequestStructure(details: "posix: short read on \(path)")
            }
            offset += chunk
        }
        return Data(bytes)
    }

    public borrowing func writeAll(_ data: Data, path: String = "<fd>") throws(BasaltError) {
        guard rawValue >= 0 else {
            throw .invalidRequestStructure(details: "posix: closed file descriptor")
        }
        var offset = 0
        while offset < data.count {
            let written = data.withUnsafeBytes { raw -> Int in
                guard let base = raw.baseAddress else { return -1 }
                return Darwin.write(rawValue, base.advanced(by: offset), data.count - offset)
            }
            if written < 0, errno == EINTR { continue }
            guard written > 0 else {
                throw .invalidRequestStructure(details: "posix: write failed on \(path) (\(PosixIO.errnoMessage()))")
            }
            offset += written
        }
    }
}

public enum PosixIO {
    public static func errnoMessage(_ code: Int32 = errno) -> String {
        String(cString: strerror(code))
    }

    public static func fileStatus(path: String) -> Darwin.stat? {
        var info = Darwin.stat()
        return Darwin.fstatat(AT_FDCWD, path, &info, 0) == 0 ? info : nil
    }

    public static func lstat(path: String) -> Darwin.stat? {
        var info = Darwin.stat()
        return Darwin.lstat(path, &info) == 0 ? info : nil
    }

    public static func isRegularFile(path: String) -> Bool {
        guard let info = fileStatus(path: path) else { return false }
        return (info.st_mode & S_IFMT) == S_IFREG
    }

    public static func isDirectory(path: String) -> Bool {
        guard let info = fileStatus(path: path) else { return false }
        return (info.st_mode & S_IFMT) == S_IFDIR
    }

    public static func isSymlink(path: String) -> Bool {
        guard let info = lstat(path: path) else { return false }
        return (info.st_mode & S_IFMT) == S_IFLNK
    }

    public static func isDirectoryNoFollow(path: String) -> Bool {
        guard let info = lstat(path: path) else { return false }
        return (info.st_mode & S_IFMT) == S_IFDIR
    }

    public static func realpath(_ path: String) -> String? {
        guard let ptr = Darwin.realpath(path, nil) else { return nil }
        defer { Darwin.free(ptr) }
        return String(cString: ptr)
    }

    public static func openRegularReadOnly(
        path: String,
        allowSymlinks: Bool = false
    ) throws(BasaltError) -> PosixFileDescriptor {
        var flags = O_RDONLY | O_NONBLOCK | O_CLOEXEC
        if !allowSymlinks {
            flags |= O_NOFOLLOW
        }
        let fd = Darwin.open(path, flags)
        guard fd >= 0 else {
            let code = errno
            let reason = code == ELOOP ? "symbolic links are not permitted" : errnoMessage(code)
            throw .invalidRequestStructure(details: "posix: cannot open \(path): \(reason)")
        }
        let descriptor = PosixFileDescriptor(rawValue: fd)
        let info = try descriptor.stat()
        guard (info.st_mode & S_IFMT) == S_IFREG else {
            descriptor.close()
            throw .invalidRequestStructure(details: "posix: \(path) must be a regular file")
        }
        return descriptor
    }

    public static func openDirectory(path: String, allowSymlinks: Bool = false) throws(BasaltError) -> PosixFileDescriptor {
        var flags = O_RDONLY | O_DIRECTORY | O_NONBLOCK | O_CLOEXEC
        if !allowSymlinks {
            flags |= O_NOFOLLOW
        }
        let fd = Darwin.open(path, flags)
        guard fd >= 0 else {
            throw .invalidRequestStructure(details: "posix: cannot open directory \(path): \(errnoMessage())")
        }
        return PosixFileDescriptor(rawValue: fd)
    }

    public static func openAt(
        directory: borrowing PosixFileDescriptor,
        name: String,
        flags: Int32,
        mode: mode_t = 0
    ) throws(BasaltError) -> PosixFileDescriptor {
        let fd = Darwin.openat(directory.rawValue, name, flags | O_NOFOLLOW | O_CLOEXEC, mode)
        guard fd >= 0 else {
            throw .invalidRequestStructure(details: "posix: openat(\(name)) failed: \(errnoMessage())")
        }
        return PosixFileDescriptor(rawValue: fd)
    }

    public static func openAppend(path: String, mode: mode_t = S_IRUSR | S_IWUSR) throws(BasaltError) -> PosixFileDescriptor {
        let fd = Darwin.open(path, O_WRONLY | O_CREAT | O_APPEND | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC, mode)
        guard fd >= 0 else {
            throw .invalidRequestStructure(details: "posix: cannot open \(path) for append: \(errnoMessage())")
        }
        let descriptor = PosixFileDescriptor(rawValue: fd)
        var st = stat()
        guard Darwin.fstat(descriptor.rawValue, &st) == 0 else {
            throw .invalidRequestStructure(details: "posix: fstat failed for \(path): \(errnoMessage())")
        }
        guard (st.st_mode & S_IFMT) == S_IFREG else {
            throw .invalidRequestStructure(details: "posix: \(path) is not a regular file")
        }
        return descriptor
    }

    public static func readRegularFile(
        path: String,
        maxBytes: Int,
        allowSymlinks: Bool = false
    ) throws(BasaltError) -> Data {
        let descriptor = try openRegularReadOnly(path: path, allowSymlinks: allowSymlinks)
        return try descriptor.readAll(maxBytes: maxBytes, path: path)
    }

    public static func writeAtomic(data: Data, to url: URL, mode: mode_t = S_IRUSR | S_IWUSR) throws(BasaltError) {
        let directoryURL = url.deletingLastPathComponent()
        do {
            try FileManager.default.createDirectory(at: directoryURL, withIntermediateDirectories: true)
        } catch {
            throw .invalidRequestStructure(details: "posix: cannot create directory \(directoryURL.path): \(error.localizedDescription)")
        }
        let dirFD = try openDirectory(path: directoryURL.path, allowSymlinks: true)
        let tempName = ".tmp-\(UUID().uuidString)"
        let tempFD = try openAt(
            directory: dirFD,
            name: tempName,
            flags: O_WRONLY | O_CREAT | O_EXCL | O_NONBLOCK,
            mode: mode
        )
        do throws(BasaltError) {
            try tempFD.writeAll(data, path: tempName)
            guard Darwin.fsync(tempFD.rawValue) == 0 else {
                throw .invalidRequestStructure(details: "posix: fsync failed on \(tempName): \(errnoMessage())")
            }
            tempFD.close()
        } catch {
            tempFD.close()
            _ = Darwin.unlinkat(dirFD.rawValue, tempName, 0)
            throw error
        }
        guard Darwin.renameat(dirFD.rawValue, tempName, dirFD.rawValue, url.lastPathComponent) == 0 else {
            _ = Darwin.unlinkat(dirFD.rawValue, tempName, 0)
            throw .invalidRequestStructure(details: "posix: renameat failed for \(url.lastPathComponent): \(errnoMessage())")
        }
        _ = Darwin.fsync(dirFD.rawValue)
    }
}

extension PosixIO {
    public static func writeExclusive(data: Data, to url: URL, mode: mode_t = S_IRUSR | S_IWUSR) throws(BasaltError) {
        let destName = url.lastPathComponent
        guard !destName.isEmpty, destName != ".", destName != ".." else {
            throw .invalidRequestStructure(details: "posix: invalid destination filename '\(url.path)'")
        }
        let directoryURL = url.deletingLastPathComponent()
        do {
            try FileManager.default.createDirectory(at: directoryURL, withIntermediateDirectories: true)
        } catch {
            throw .invalidRequestStructure(details: "posix: cannot create directory \(directoryURL.path): \(error.localizedDescription)")
        }
        let dirFD = try openDirectory(path: directoryURL.path, allowSymlinks: true)
        let tempName = ".tmp-\(UUID().uuidString)"
        let tempFD = try openAt(
            directory: dirFD,
            name: tempName,
            flags: O_WRONLY | O_CREAT | O_EXCL | O_NONBLOCK,
            mode: mode
        )
        defer { _ = Darwin.unlinkat(dirFD.rawValue, tempName, 0) }
        do throws(BasaltError) {
            try tempFD.writeAll(data, path: tempName)
            guard Darwin.fsync(tempFD.rawValue) == 0 else {
                throw .invalidRequestStructure(details: "posix: fsync failed on \(tempName): \(errnoMessage())")
            }
            tempFD.close()
        } catch {
            tempFD.close()
            throw error
        }
        guard Darwin.linkat(dirFD.rawValue, tempName, dirFD.rawValue, destName, 0) == 0 else {
            throw .invalidRequestStructure(details: "posix: exclusive publish failed for \(url.path): \(errnoMessage())")
        }
        _ = Darwin.fsync(dirFD.rawValue)
    }

    package static func openLockFile(path: String) throws(BasaltError) -> PosixFileDescriptor {
        let flags = O_RDONLY | O_NONBLOCK | O_NOFOLLOW | O_CLOEXEC | O_CREAT
        let fd = Darwin.open(path, flags, 0o644)
        guard fd >= 0 else {
            throw .invalidRequestStructure(details: "posix: cannot open lock file (\(errnoMessage()))")
        }
        let file = PosixFileDescriptor(rawValue: fd)
        guard try file.stat().st_mode & S_IFMT == S_IFREG else {
            throw .invalidRequestStructure(details: "posix: lock must be a regular file")
        }
        return file
    }

    package static func lockOwner(path: String) -> String? {
        guard let data = try? readRegularFile(path: path, maxBytes: 128) else { return nil }
        return String(data: data, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines)
    }
}
