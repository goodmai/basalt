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
        containedPath(fileURL, under: directory) != nil
    }

    package static func containedPath(_ fileURL: URL, under directory: URL) -> String? {
        guard hasRealIntermediateDirectories(fileURL, under: directory),
              let resolvedFile = canonicalPath(fileURL.path),
              let resolvedRoot = canonicalPath(directory.path) else { return nil }
        let resolvedPrefix = resolvedRoot.hasSuffix("/") ? resolvedRoot : resolvedRoot + "/"
        guard resolvedFile.hasPrefix(resolvedPrefix)
            || isUnderHubBlobs(canonicalPath: resolvedFile, directory: directory) else { return nil }
        return resolvedFile
    }

    public static func isUnderHubBlobs(canonicalPath resolvedFile: String, directory: URL) -> Bool {
        for blobsDir in hubBlobsDirectories(for: directory) {
            let blobsPrefix = blobsDir.path.hasSuffix("/") ? blobsDir.path : blobsDir.path + "/"
            if resolvedFile.hasPrefix(blobsPrefix) { return true }
        }
        return false
    }

    public static func isSafePathComponent(_ value: String) -> Bool {
        !value.isEmpty && value != "." && value != ".."
            && !value.contains("/") && !value.contains("\\") && !value.contains("\0")
    }

    public static func readContainedFile(
        _ fileURL: URL,
        under directory: URL,
        maxBytes: Int = 16_777_216
    ) throws(BasaltError) -> Data {
        guard let resolvedPath = containedPath(fileURL, under: directory) else {
            throw .modelConfigurationInvalid(path: fileURL.path, reason: "config path escapes model directory")
        }
        do throws(BasaltError) {
            return try PosixIO.readRegularFile(path: resolvedPath, maxBytes: maxBytes)
        } catch {
            throw .modelConfigurationInvalid(path: fileURL.path, reason: error.localizedDescription)
        }
    }
}

extension HubPathContainment {
    public enum RefRevisionRead: Sendable, Equatable {
        case missing
        case valid(String)
        case invalid
    }

    public static func isContainedDirectory(_ dir: URL, under parent: URL) -> Bool {
        guard !dir.path.isEmpty,
              !dir.path.contains("\0"),
              !dir.path.split(separator: "/", omittingEmptySubsequences: false).contains("..") else {
            return false
        }
        let parentStd = parent.standardizedFileURL.path
        let dirStd = dir.standardizedFileURL.path
        let lexicalPrefix = parentStd.hasSuffix("/") ? parentStd : parentStd + "/"
        guard dirStd == parentStd || dirStd.hasPrefix(lexicalPrefix) else { return false }
        var st = stat()
        guard Darwin.lstat(parentStd, &st) == 0, (st.st_mode & S_IFMT) == S_IFDIR else { return false }
        if dirStd != parentStd {
            let relative = String(dirStd.dropFirst(lexicalPrefix.count))
            var cursor = parent.standardizedFileURL
            for component in relative.split(separator: "/") {
                cursor = cursor.appending(component: String(component))
                var curStat = stat()
                guard Darwin.lstat(cursor.path, &curStat) == 0, (curStat.st_mode & S_IFMT) == S_IFDIR else {
                    return false
                }
            }
        }
        guard let canonicalDir = canonicalPath(dirStd), let canonicalParent = canonicalPath(parentStd) else {
            return false
        }
        let canonicalPrefix = canonicalParent.hasSuffix("/") ? canonicalParent : canonicalParent + "/"
        return canonicalDir == canonicalParent || canonicalDir.hasPrefix(canonicalPrefix)
    }

    public static func readRefRevision(
        at refsFile: URL,
        under repoRoot: URL,
        maxBytes: Int = 4096
    ) -> RefRevisionRead {
        guard isContainedDirectory(repoRoot, under: repoRoot) else { return .invalid }
        let refsDir = refsFile.deletingLastPathComponent()
        var dirStat = stat()
        if Darwin.lstat(refsDir.path, &dirStat) != 0 {
            return errno == ENOENT ? .missing : .invalid
        }
        guard (dirStat.st_mode & S_IFMT) == S_IFDIR,
              hasRealIntermediateDirectories(refsFile, under: repoRoot) else {
            return .invalid
        }
        var fileStat = stat()
        if Darwin.lstat(refsFile.path, &fileStat) != 0 {
            return errno == ENOENT ? .missing : .invalid
        }
        guard (fileStat.st_mode & S_IFMT) == S_IFREG,
              let canonicalRef = canonicalPath(refsFile.path),
              let canonicalRoot = canonicalPath(repoRoot.path) else {
            return .invalid
        }
        let prefix = canonicalRoot.hasSuffix("/") ? canonicalRoot : canonicalRoot + "/"
        guard canonicalRef.hasPrefix(prefix),
              let data = try? PosixIO.readRegularFile(path: canonicalRef, maxBytes: maxBytes),
              let text = String(data: data, encoding: .utf8) else {
            return .invalid
        }
        let revision = text.trimmingCharacters(in: .whitespacesAndNewlines)
        return isSafePathComponent(revision) ? .valid(revision) : .invalid
    }

    public static func readBoundedRefRevision(
        at refsFile: URL,
        under repoRoot: URL,
        maxBytes: Int = 4096
    ) -> String? {
        if case .valid(let revision) = readRefRevision(at: refsFile, under: repoRoot, maxBytes: maxBytes) {
            return revision
        }
        return nil
    }

    public static func validatedSnapshotDirectory(forModelRoot modelRoot: URL, under root: URL) -> URL? {
        let snapshotsDir = modelRoot.appendingPathComponent("snapshots")
        guard isContainedDirectory(modelRoot, under: root),
              isContainedDirectory(snapshotsDir, under: modelRoot) else {
            return nil
        }
        let revision: String
        switch readRefRevision(at: modelRoot.appendingPathComponent("refs/main"), under: modelRoot) {
        case .valid(let rev): revision = rev
        case .missing: revision = "main"
        case .invalid: return nil
        }
        let snapshot = snapshotsDir.appendingPathComponent(revision)
        return isContainedDirectory(snapshot, under: snapshotsDir) ? snapshot : nil
    }
}
