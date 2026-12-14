import Darwin
import Foundation

public enum CheckedOffset64 {
    public static func add(_ lhs: UInt64, _ rhs: UInt64, context: String = "offset") throws(BasaltError) -> UInt64 {
        let (sum, overflow) = lhs.addingReportingOverflow(rhs)
        guard !overflow else {
            throw .inferenceError("\(context): 64-bit byte offset overflow (\(lhs) + \(rhs))")
        }
        return sum
    }

    public static func byteOffset(
        base: UInt64,
        index: Int,
        strideBytes: Int,
        context: String = "offset"
    ) throws(BasaltError) -> UInt64 {
        guard index >= 0, strideBytes >= 0 else {
            throw .inferenceError("\(context): negative index \(index) or stride \(strideBytes)")
        }
        let (delta, mulOverflow) = UInt64(index).multipliedReportingOverflow(by: UInt64(strideBytes))
        guard !mulOverflow else {
            throw .inferenceError("\(context): 64-bit stride overflow (\(index) * \(strideBytes))")
        }
        return try add(base, delta, context: context)
    }

    public static func toInt64(_ offset: UInt64, context: String = "offset") throws(BasaltError) -> Int64 {
        guard offset <= UInt64(Int64.max) else {
            throw .inferenceError("\(context): offset \(offset) exceeds Int64.max")
        }
        return Int64(offset)
    }

    public static func toOffT(_ offset: UInt64, context: String = "offset") throws(BasaltError) -> off_t {
        guard offset <= UInt64(off_t.max) else {
            throw .inferenceError("\(context): offset \(offset) exceeds off_t.max")
        }
        return off_t(offset)
    }

    public static func parseDataOffsets(
        from entry: [String: Any],
        headerBytes: UInt64,
        fileSize: UInt64
    ) -> (offset: UInt64, length: UInt64)? {
        guard let raw = entry["data_offsets"] as? [NSNumber], raw.count == 2 else { return nil }
        guard raw[0].int64Value >= 0, raw[1].int64Value >= 0 else { return nil }
        let begin = raw[0].uint64Value
        let end = raw[1].uint64Value
        guard begin <= end else { return nil }
        let (base, ov1) = UInt64(8).addingReportingOverflow(headerBytes)
        let (start, ov2) = base.addingReportingOverflow(begin)
        let length = end - begin
        let (finish, ov3) = start.addingReportingOverflow(length)
        guard !ov1, !ov2, !ov3, finish <= fileSize else { return nil }
        return (start, length)
    }
}

public struct SafetensorsIndexManifest: Sendable, Equatable {
    public let indexURL: URL?
    public let shardURLs: [URL]
    public let shardNames: Set<String>
    public let weightMap: [String: String]?

    public init(indexURL: URL?, shardURLs: [URL], weightMap: [String: String]?) {
        self.indexURL = indexURL
        self.shardURLs = shardURLs
        self.shardNames = Set(shardURLs.map(\.lastPathComponent))
        self.weightMap = weightMap
    }

    public var isIndexDriven: Bool { indexURL != nil && weightMap != nil }

    public func allowedKeys(forShard filename: String) -> Set<String>? {
        guard let weightMap else { return nil }
        var keys: Set<String> = []
        for (tensorKey, shardName) in weightMap where shardName == filename {
            keys.insert(tensorKey)
        }
        return keys
    }

    public var allowedKeysByShard: [String: Set<String>]? {
        guard let weightMap else { return nil }
        var grouped: [String: Set<String>] = [:]
        for (tensorKey, shardName) in weightMap {
            grouped[shardName, default: []].insert(tensorKey)
        }
        return grouped
    }
}

public enum SafetensorsIndexResolver {
    public static let indexFilename = "model.safetensors.index.json"
    public static let maxIndexBytes = 64 * 1_048_576

    public static func resolve(in directory: URL) throws(BasaltError) -> SafetensorsIndexManifest {
        let indexURL = directory.appending(component: indexFilename)
        if let indexData = try readContainedFileIfExists(at: indexURL, under: directory, maxBytes: maxIndexBytes) {
            return try resolveStrictIndex(data: indexData, indexURL: indexURL, directory: directory)
        }
        let entries: [URL]
        do {
            entries = try FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
        } catch {
            throw .modelConfigurationInvalid(path: directory.path, reason: "cannot list checkpoint directory")
        }
        let sorted = entries
            .filter { $0.pathExtension == "safetensors" }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
        let primary = sorted.filter { !ModelFitAnalyzer.isSidecarSafetensorsName($0.lastPathComponent) }
        let chosen = primary.isEmpty ? sorted : primary
        guard !chosen.isEmpty else {
            throw .modelConfigurationInvalid(path: directory.path, reason: "no .safetensors shards found")
        }
        for url in chosen {
            try verifyContainedRegularShard(at: url, under: directory)
        }
        return SafetensorsIndexManifest(indexURL: nil, shardURLs: chosen, weightMap: nil)
    }

    private static func resolveStrictIndex(
        data: Data,
        indexURL: URL,
        directory: URL
    ) throws(BasaltError) -> SafetensorsIndexManifest {
        guard let root = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              let weightMap = root["weight_map"] as? [String: String],
              !weightMap.isEmpty else {
            throw .modelConfigurationInvalid(
                path: indexURL.path,
                reason: "model.safetensors.index.json has missing or malformed weight_map"
            )
        }
        let names = Set(weightMap.values).sorted()
        var urls: [URL] = []
        urls.reserveCapacity(names.count)
        for name in names {
            guard isStrictSafeShardName(name) else {
                throw .modelConfigurationInvalid(
                    path: indexURL.path,
                    reason: "model.safetensors.index.json references unsafe shard name '\(name)'"
                )
            }
            let shardURL = directory.appending(component: name)
            try verifyContainedRegularShard(at: shardURL, under: directory)
            urls.append(shardURL)
        }
        return SafetensorsIndexManifest(indexURL: indexURL, shardURLs: urls, weightMap: weightMap)
    }

    public static func isStrictSafeShardName(_ name: String) -> Bool {
        ModelFitAnalyzer.isSafeShardName(name)
            && !name.contains("\\")
            && !name.contains("\0")
            && name.hasSuffix(".safetensors")
    }

    private static func readContainedFileIfExists(
        at url: URL,
        under root: URL,
        maxBytes: Int
    ) throws(BasaltError) -> Data? {
        var lstatInfo = Darwin.stat()
        guard Darwin.lstat(url.path, &lstatInfo) == 0 else {
            if errno == ENOENT { return nil }
            throw .modelConfigurationInvalid(path: url.path, reason: "cannot stat \(url.lastPathComponent)")
        }
        try verifyContainedPath(url, under: root)
        let fd = Darwin.open(url.path, O_RDONLY | O_NONBLOCK | O_CLOEXEC)
        guard fd >= 0 else {
            throw .modelConfigurationInvalid(path: url.path, reason: "cannot open \(url.lastPathComponent)")
        }
        defer { _ = Darwin.close(fd) }
        var info = Darwin.stat()
        guard Darwin.fstat(fd, &info) == 0, (info.st_mode & S_IFMT) == S_IFREG else {
            throw .modelConfigurationInvalid(path: url.path, reason: "\(url.lastPathComponent) is not a regular file")
        }
        guard info.st_size >= 0, info.st_size <= Int64(maxBytes) else {
            throw .modelConfigurationInvalid(path: url.path, reason: "\(url.lastPathComponent) exceeds size cap")
        }
        let count = Int(info.st_size)
        guard count > 0 else { return Data() }
        var bytes = [UInt8](repeating: 0, count: count)
        var offset = 0
        while offset < count {
            let n = bytes.withUnsafeMutableBytes { raw -> Int in
                guard let base = raw.baseAddress else { return -1 }
                return Darwin.read(fd, base + offset, count - offset)
            }
            if n < 0, errno == EINTR { continue }
            guard n > 0 else {
                throw .modelConfigurationInvalid(path: url.path, reason: "short read on \(url.lastPathComponent)")
            }
            offset += n
        }
        return Data(bytes)
    }

    private static func verifyContainedRegularShard(at url: URL, under root: URL) throws(BasaltError) {
        try verifyContainedPath(url, under: root)
        let fd = Darwin.open(url.path, O_RDONLY | O_NONBLOCK | O_CLOEXEC)
        guard fd >= 0 else {
            throw .modelConfigurationInvalid(path: url.path, reason: "indexed shard '\(url.lastPathComponent)' is missing or unreadable")
        }
        defer { _ = Darwin.close(fd) }
        var info = Darwin.stat()
        guard Darwin.fstat(fd, &info) == 0, (info.st_mode & S_IFMT) == S_IFREG else {
            throw .modelConfigurationInvalid(path: url.path, reason: "indexed shard '\(url.lastPathComponent)' is not a regular file")
        }
    }

    private static func verifyContainedPath(_ url: URL, under root: URL) throws(BasaltError) {
        let rootResolved = root.resolvingSymlinksInPath().standardizedFileURL.path
        let targetResolved = url.resolvingSymlinksInPath().standardizedFileURL.path
        let rootPrefix = rootResolved.hasSuffix("/") ? rootResolved : rootResolved + "/"
        if targetResolved.hasPrefix(rootPrefix) { return }
        let resolvedRootURL = root.resolvingSymlinksInPath().standardizedFileURL
        let snapshotsDir = resolvedRootURL.deletingLastPathComponent()
        let repoHub = snapshotsDir.deletingLastPathComponent()
        let blobsDir = repoHub.appending(component: "blobs").standardizedFileURL.path + "/"
        if targetResolved.hasPrefix(blobsDir) { return }
        if snapshotsDir.lastPathComponent == "snapshots",
           repoHub.lastPathComponent.hasPrefix("models--") {
            let sharedHubBlobs = repoHub
                .deletingLastPathComponent()
                .appending(component: "blobs")
                .standardizedFileURL.path + "/"
            if targetResolved.hasPrefix(sharedHubBlobs) { return }
        }
        throw .modelConfigurationInvalid(
            path: url.path,
            reason: "shard path escapes checkpoint root '\(root.lastPathComponent)'"
        )
    }
}
