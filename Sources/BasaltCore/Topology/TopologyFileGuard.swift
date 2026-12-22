import Darwin
import Foundation

enum TopologyFileGuard {
    static func validateDirectory(_ directory: URL) throws(BasaltError) -> URL {
        let rawPath = directory.path
        guard !rawPath.isEmpty, !rawPath.contains("\0") else {
            throw .modelConfigurationInvalid(path: rawPath, reason: "checkpoint directory path is empty")
        }
        guard !rawPath.split(separator: "/", omittingEmptySubsequences: false).contains("..") else {
            throw .modelConfigurationInvalid(path: rawPath, reason: "path traversal '..' is not permitted")
        }
        var st = stat()
        guard Darwin.lstat(rawPath, &st) == 0 else { throw .modelNotFound(identifier: rawPath) }
        guard (st.st_mode & S_IFMT) != S_IFLNK else {
            throw .modelConfigurationInvalid(path: rawPath, reason: "symbolic links are not permitted for checkpoint directories")
        }
        guard (st.st_mode & S_IFMT) == S_IFDIR else {
            throw .modelConfigurationInvalid(path: rawPath, reason: "checkpoint path is not a directory")
        }
        return directory.standardizedFileURL
    }

    static func validateSafeChildName(_ name: String, directoryPath: String) throws(BasaltError) {
        guard !name.isEmpty, !name.contains("\0"), !name.contains("/"), !name.contains("\\"),
              !name.hasPrefix("~"), name != ".", name != ".." else {
            throw .modelConfigurationInvalid(path: directoryPath, reason: "unsafe shard filename '\(name)'")
        }
    }

    static func openRegularFileNoFollow(
        at fileURL: URL, under rootDirectory: URL?, allowMissing: Bool
    ) throws(BasaltError) -> (fd: Int32, fileSize: Int64)? {
        let rawPath = fileURL.path
        guard !rawPath.isEmpty, !rawPath.contains("\0"),
              !rawPath.split(separator: "/", omittingEmptySubsequences: false).contains("..") else {
            throw .modelConfigurationInvalid(path: rawPath, reason: "path traversal '..' is not permitted")
        }
        let openPath: String
        if let rootDirectory {
            guard let resolved = try resolveContainedPath(fileURL: fileURL, under: rootDirectory, allowMissing: allowMissing) else {
                return nil
            }
            openPath = resolved
        } else {
            openPath = rawPath
        }
        let fd = Darwin.open(openPath, O_RDONLY | O_NONBLOCK | O_NOFOLLOW | O_CLOEXEC)
        if fd < 0 {
            let code = errno
            if allowMissing && code == ENOENT { return nil }
            let reason = code == ELOOP ? "symbolic links are not permitted" : String(cString: strerror(code))
            throw .weightsCorrupted(path: rawPath, reason: reason)
        }
        var st = stat()
        guard Darwin.fstat(fd, &st) == 0, (st.st_mode & S_IFMT) == S_IFREG else {
            _ = Darwin.close(fd)
            throw .weightsCorrupted(path: rawPath, reason: "target must be a regular file")
        }
        return (fd, Int64(st.st_size))
    }

    private static func resolveContainedPath(fileURL: URL, under root: URL, allowMissing: Bool) throws(BasaltError) -> String? {
        let rootStd = root.standardizedFileURL
        let fileStd = fileURL.standardizedFileURL
        let prefix = rootStd.path.hasSuffix("/") ? rootStd.path : rootStd.path + "/"
        guard fileStd.path.hasPrefix(prefix) else {
            throw .modelConfigurationInvalid(path: fileURL.path, reason: "file escapes checkpoint directory")
        }
        let components = String(fileStd.path.dropFirst(prefix.count)).split(separator: "/")
        var cursor = rootStd
        for (idx, component) in components.enumerated() {
            cursor = cursor.appending(component: String(component))
            var st = stat()
            if Darwin.lstat(cursor.path, &st) != 0 {
                if allowMissing && errno == ENOENT { return nil }
                throw .weightsCorrupted(path: cursor.path, reason: String(cString: strerror(errno)))
            }
            if (st.st_mode & S_IFMT) == S_IFLNK {
                guard idx == components.count - 1,
                      let target = HubPathContainment.canonicalPath(cursor.path),
                      HubPathContainment.isUnderHubBlobs(canonicalPath: target, directory: root) else {
                    throw .weightsCorrupted(path: cursor.path, reason: "symbolic links are not permitted")
                }
                return target
            }
        }
        return fileURL.path
    }

    static func readChildFileNoFollow(at fileURL: URL, under rootDirectory: URL, maxBytes: Int, allowMissing: Bool) throws(BasaltError) -> Data? {
        guard let opened = try openRegularFileNoFollow(at: fileURL, under: rootDirectory, allowMissing: allowMissing) else { return nil }
        return try readOpenedFile(fd: opened.fd, fileSize: opened.fileSize, maxBytes: maxBytes, path: fileURL.path)
    }

    static func readStandaloneFileNoFollow(at fileURL: URL, maxBytes: Int) throws(BasaltError) -> Data {
        guard let opened = try openRegularFileNoFollow(at: fileURL, under: nil, allowMissing: false) else {
            throw .modelNotFound(identifier: fileURL.path)
        }
        return try readOpenedFile(fd: opened.fd, fileSize: opened.fileSize, maxBytes: maxBytes, path: fileURL.path)
    }

    private static func readOpenedFile(fd: Int32, fileSize: Int64, maxBytes: Int, path: String) throws(BasaltError) -> Data {
        defer { _ = Darwin.close(fd) }
        guard fileSize >= 0, fileSize <= Int64(maxBytes) else {
            throw .modelConfigurationInvalid(path: path, reason: "file exceeds \(maxBytes) byte limit")
        }
        let initial = try StreamingShardStamp(fd)
        let file = FileHandle(fileDescriptor: fd, closeOnDealloc: false)
        let bytes = fileSize == 0 ? Data() : (try? file.read(upToCount: Int(fileSize)))
        guard initial.size == fileSize, let data = bytes,
              data.count == fileSize, try StreamingShardStamp(fd) == initial else {
            throw .modelConfigurationInvalid(path: path, reason: "incomplete or changing metadata file")
        }
        return data
    }
}
