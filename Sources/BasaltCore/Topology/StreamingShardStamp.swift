import Darwin
import Foundation

package struct StreamingShardStamp: Sendable, Equatable {
    private let device: dev_t
    private let inode: ino_t
    let size: off_t
    private let modified: Int
    private let modifiedNS: Int
    private let changed: Int
    private let changedNS: Int

    package init(_ fd: Int32) throws(BasaltError) {
        var info = Darwin.stat()
        guard Darwin.fstat(fd, &info) == 0, info.st_mode & S_IFMT == S_IFREG else {
            throw .invalidRequestStructure(details: "Expected a regular streaming checkpoint shard")
        }
        device = info.st_dev
        inode = info.st_ino
        size = info.st_size
        modified = info.st_mtimespec.tv_sec
        modifiedNS = info.st_mtimespec.tv_nsec
        changed = info.st_ctimespec.tv_sec
        changedNS = info.st_ctimespec.tv_nsec
    }

    package static func open(_ name: String, in directory: URL) throws(BasaltError) -> PosixFileDescriptor {
        try TopologyFileGuard.validateSafeChildName(name, directoryPath: directory.path)
        guard let opened = try TopologyFileGuard.openRegularFileNoFollow(
            at: directory.appending(component: name), under: directory, allowMissing: false
        ) else {
            throw .weightsCorrupted(path: name, reason: "Missing streaming checkpoint shard")
        }
        return PosixFileDescriptor(rawValue: opened.fd)
    }

    package static func validMetadata(_ data: Data, depthLimit: Int = JSONSchemaGate.depthLimit) -> Bool {
        let bytes = data.span
        guard !JSONNesting.containsZero(bytes), JSONNesting.depth(of: bytes) <= depthLimit,
              (try? UTF8Span(validating: bytes)) != nil else { return false }
        let bom = bytes.count >= 3 && bytes[0] == 0xEF && bytes[1] == 0xBB && bytes[2] == 0xBF
        var cursor = OrderedJSON.Cursor(index: bom ? 3 : 0, rejectDuplicateKeys: true)
        guard (try? OrderedJSON.readValue(in: bytes, cursor: &cursor, discarding: true)) != nil else { return false }
        OrderedJSON.skipWhitespace(in: bytes, at: &cursor.index)
        return cursor.index == bytes.count
    }

    package static func scan(
        directory: URL
    ) throws(BasaltError) -> (topology: CheckpointTopology, stamps: [String: Self]) {
        var stamps: [String: Self] = [:]
        let topology = try TensorTopologyScanner().scanWithOverrides(
            directory: directory, overrides: [:]
        ) { (name, fd) throws(BasaltError) in
            if Task.isCancelled { throw .cancelled }
            stamps[name] = try Self(fd)
        }
        return (topology, stamps)
    }
}
