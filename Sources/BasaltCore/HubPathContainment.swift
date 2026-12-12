import Darwin
import Foundation

public enum HubPathContainment {
    public static func canonicalPath(_ path: String) -> String? {
        guard let ptr = Darwin.realpath(path, nil) else { return nil }
        defer { Darwin.free(ptr) }
        return String(cString: ptr)
    }

    public static func hubBlobsDirectory(for directory: URL) -> URL? {
        hubBlobsDirectories(for: directory).first
    }

    public static func hubBlobsDirectories(for directory: URL) -> [URL] {
        var current = directory.standardizedFileURL
        for _ in 0 ..< 2 {
            let parent = current.deletingLastPathComponent()
            if parent.lastPathComponent == "snapshots" {
                let repoRoot = parent.deletingLastPathComponent()
                var dirs: [URL] = []
                if let repoBlobs = verifiedBlobsDirectory(under: repoRoot) {
                    dirs.append(repoBlobs)
                }
                if repoRoot.lastPathComponent.hasPrefix("models--"),
                   let sharedBlobs = verifiedBlobsDirectory(under: repoRoot.deletingLastPathComponent()) {
                    dirs.append(sharedBlobs)
                }
                return dirs
            }
            if parent.path == current.path { break }
            current = parent
        }
        return []
    }

    private static func verifiedBlobsDirectory(under root: URL) -> URL? {
        let blobs = root.appending(component: "blobs")
        var st = stat()
        guard Darwin.lstat(blobs.path, &st) == 0,
              (st.st_mode & S_IFMT) == S_IFDIR,
              let resolved = canonicalPath(blobs.path) else {
            return nil
        }
        return URL(fileURLWithPath: resolved)
    }

    public static func hasRealIntermediateDirectories(_ fileURL: URL, under directory: URL) -> Bool {
        guard !fileURL.path.isEmpty,
              !fileURL.path.contains("\0"),
              !fileURL.path.split(separator: "/", omittingEmptySubsequences: false).contains("..") else {
            return false
        }
        let rootStd = directory.standardizedFileURL.path
        let fileStd = fileURL.standardizedFileURL.path
        let lexicalPrefix = rootStd.hasSuffix("/") ? rootStd : rootStd + "/"
        guard fileStd.hasPrefix(lexicalPrefix) else { return false }
        let relative = String(fileStd.dropFirst(lexicalPrefix.count))
        let components = relative.split(separator: "/")
        guard !components.isEmpty else { return false }
        var cursor = directory.standardizedFileURL
        for component in components.dropLast() {
            cursor = cursor.appending(component: String(component))
            var st = stat()
            guard Darwin.lstat(cursor.path, &st) == 0, (st.st_mode & S_IFMT) == S_IFDIR else {
                return false
            }
        }
        return true
    }

    public static func isContainedOrHubBlob(_ fileURL: URL, under directory: URL) -> Bool {
        guard hasRealIntermediateDirectories(fileURL, under: directory),
              let resolvedFile = canonicalPath(fileURL.path),
              let resolvedRoot = canonicalPath(directory.path) else {
            return false
        }
        let resolvedPrefix = resolvedRoot.hasSuffix("/") ? resolvedRoot : resolvedRoot + "/"
        if resolvedFile.hasPrefix(resolvedPrefix) { return true }
        return isUnderHubBlobs(canonicalPath: resolvedFile, directory: directory)
    }

    public static func isUnderHubBlobs(canonicalPath resolvedFile: String, directory: URL) -> Bool {
        for blobsDir in hubBlobsDirectories(for: directory) {
            let blobsPrefix = blobsDir.path.hasSuffix("/") ? blobsDir.path : blobsDir.path + "/"
            if resolvedFile.hasPrefix(blobsPrefix) { return true }
        }
        return false
    }

    public static func readContainedFile(
        _ fileURL: URL,
        under directory: URL,
        maxBytes: Int = 16_777_216
    ) throws(BasaltError) -> Data {
        guard isContainedOrHubBlob(fileURL, under: directory),
              let resolvedPath = canonicalPath(fileURL.path) else {
            throw .modelConfigurationInvalid(path: fileURL.path, reason: "config path escapes model directory")
        }
        let fd = Darwin.open(resolvedPath, O_RDONLY | O_NONBLOCK | O_NOFOLLOW | O_CLOEXEC)
        guard fd >= 0 else {
            throw .modelConfigurationInvalid(path: fileURL.path, reason: String(cString: strerror(errno)))
        }
        defer { _ = Darwin.close(fd) }
        var st = stat()
        guard Darwin.fstat(fd, &st) == 0, (st.st_mode & S_IFMT) == S_IFREG else {
            throw .modelConfigurationInvalid(path: fileURL.path, reason: "config path must be a regular file")
        }
        guard st.st_size >= 0, st.st_size <= Int64(maxBytes) else {
            throw .modelConfigurationInvalid(path: fileURL.path, reason: "config file exceeds \(maxBytes) byte limit")
        }
        do {
            return try FileHandle(fileDescriptor: fd, closeOnDealloc: false).read(upToCount: maxBytes + 1) ?? Data()
        } catch {
            throw .modelConfigurationInvalid(path: fileURL.path, reason: error.localizedDescription)
        }
    }
}
