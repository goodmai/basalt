import BasaltCore
import Darwin
import Foundation

struct StudioArtifactIO: Sendable {
    private let queue = OperationQueue()

    init() {
        queue.maxConcurrentOperationCount = 1
    }

    private func perform<T: Sendable>(_ operation: @escaping @Sendable () -> T) async -> T {
        await withCheckedContinuation { result in
            queue.addOperation { result.resume(returning: operation()) }
        }
    }

    func prepare(root: URL) async -> StudioArtifact? {
        await perform {
            do { return try StudioArtifact(root: root) }
            catch { return nil }
        }
    }

    func publish(_ artifact: StudioArtifact) async -> Bool {
        await perform {
            do {
                try artifact.publish()
                return true
            } catch {
                return false
            }
        }
    }

    func discardStaging(_ artifact: StudioArtifact, published: Bool) async {
        await perform { artifact.discardStaging(published: published) }
    }
}

final class StudioArtifact: Sendable {
    private static let required: Set<String> = ["adapters.safetensors", "adapter_config.json"]
    private static let allowed = required.union(["adapter_provenance.json"])
    private static let directoryFlags = O_RDONLY | O_DIRECTORY | O_NONBLOCK
    private static let failure = BasaltError.inferenceError("studio_storage")
    private let root: PosixFileDescriptor
    private let container: PosixFileDescriptor
    private let name: String
    private let base: URL
    let staging: URL
    let artifactID = UUID().uuidString

    init(root base: URL) throws(BasaltError) {
        let home = try Self.openBase(base, create: true)
        if Darwin.mkdirat(home.rawValue, "studio", 0o700) != 0, errno != EEXIST { throw Self.failure }
        let root = try PosixIO.openAt(directory: home, name: "studio", flags: Self.directoryFlags)
        try Self.requirePrivate(root)
        let name = ".staging-\(UUID().uuidString)"
        guard Darwin.mkdirat(root.rawValue, name, 0o700) == 0 else { throw Self.failure }
        do throws(BasaltError) {
            let directory = try PosixIO.openAt(directory: root, name: name, flags: Self.directoryFlags)
            try Self.requirePrivate(directory)
            self.container = directory
        } catch {
            _ = Darwin.unlinkat(root.rawValue, name, AT_REMOVEDIR)
            throw error
        }
        self.root = root
        self.name = name
        self.base = base
        self.staging = base.appending(component: "studio").appending(component: name).appending(component: "adapter")
    }

    private static func openBase(_ base: URL, create: Bool) throws(BasaltError) -> PosixFileDescriptor {
        let parent = try PosixIO.openDirectory(path: base.deletingLastPathComponent().path)
        let leaf = base.lastPathComponent
        if create, leaf == ".basalt", Darwin.mkdirat(parent.rawValue, leaf, 0o700) != 0, errno != EEXIST {
            throw failure
        }
        let home = try PosixIO.openAt(directory: parent, name: leaf, flags: directoryFlags)
        let owner = try home.stat()
        guard owner.st_uid == geteuid(), owner.st_mode & 0o022 == 0 else { throw failure }
        return home
    }

    private static func requirePrivate(_ directory: borrowing PosixFileDescriptor) throws(BasaltError) {
        let info = try directory.stat()
        guard info.st_mode & S_IFMT == S_IFDIR, info.st_uid == geteuid(), info.st_mode & 0o7777 == 0o700 else {
            throw failure
        }
    }

    private static func matches(
        _ descriptor: borrowing PosixFileDescriptor, in parent: borrowing PosixFileDescriptor, name: String
    ) -> Bool {
        var entry = Darwin.stat()
        guard Darwin.fstatat(parent.rawValue, name, &entry, AT_SYMLINK_NOFOLLOW) == 0,
              let info = try? descriptor.stat() else { return false }
        return entry.st_dev == info.st_dev && entry.st_ino == info.st_ino
    }

    private func checkLocation() throws(BasaltError) {
        let home = try Self.openBase(base, create: false)
        try Self.requirePrivate(root)
        try Self.requirePrivate(container)
        guard Self.matches(root, in: home, name: "studio"), Self.matches(container, in: root, name: name) else {
            throw Self.failure
        }
    }

    private static func contents(of directory: borrowing PosixFileDescriptor) throws(BasaltError) -> Set<String> {
        let duplicate = Darwin.fcntl(directory.rawValue, F_DUPFD_CLOEXEC, 0)
        guard duplicate >= 0 else { throw failure }
        guard let stream = Darwin.fdopendir(duplicate) else {
            _ = Darwin.close(duplicate)
            throw failure
        }
        defer { _ = Darwin.closedir(stream) }
        var names = Set<String>()
        while true {
            errno = 0
            guard let entry = Darwin.readdir(stream) else {
                guard errno == 0, required.isSubset(of: names) else { throw failure }
                return names
            }
            let length = Int(entry.pointee.d_namlen)
            let name = withUnsafeBytes(of: &entry.pointee.d_name) {
                String(decoding: $0.prefix(length), as: UTF8.self)
            }
            if name == "." || name == ".." { continue }
            guard allowed.contains(name), names.insert(name).inserted else { throw failure }
        }
    }

    private static func synchronize(_ name: String, in directory: borrowing PosixFileDescriptor) throws(BasaltError) {
        let file = try PosixIO.openAt(directory: directory, name: name, flags: O_RDONLY | O_NONBLOCK)
        let info = try file.stat()
        guard info.st_mode & S_IFMT == S_IFREG, info.st_uid == geteuid(), info.st_nlink == 1, info.st_size > 0,
              Darwin.fchmod(file.rawValue, 0o600) == 0, Darwin.fsync(file.rawValue) == 0,
              matches(file, in: directory, name: name) else { throw failure }
    }

    func publish() throws(BasaltError) {
        try checkLocation()
        let adapter = try PosixIO.openAt(directory: container, name: "adapter", flags: Self.directoryFlags)
        try Self.requirePrivate(adapter)
        let before = try adapter.stat()
        for item in try Self.contents(of: adapter) { try Self.synchronize(item, in: adapter) }
        guard Darwin.fsync(adapter.rawValue) == 0 else { throw Self.failure }
        try checkLocation()
        let after = try adapter.stat()
        guard before.st_ctimespec.tv_sec == after.st_ctimespec.tv_sec,
              before.st_ctimespec.tv_nsec == after.st_ctimespec.tv_nsec,
              Self.matches(adapter, in: container, name: "adapter"),
              Darwin.renameatx_np(container.rawValue, "adapter", root.rawValue, artifactID, UInt32(RENAME_EXCL)) == 0 else {
            throw Self.failure
        }
        if Darwin.fsync(root.rawValue) != 0 {
            BasaltLogger(module: "Studio").error("Could not synchronize the published directory")
        }
    }

    func discardStaging(published: Bool = false) {
        guard Self.matches(container, in: root, name: name) else { return }
        if !published, Darwin.removefileat(container.rawValue, "adapter", nil, UInt32(REMOVEFILE_RECURSIVE)) != 0, errno != ENOENT {
            BasaltLogger(module: "Studio").error("Could not remove unpublished adapter")
        }
        if Self.matches(container, in: root, name: name), Darwin.unlinkat(root.rawValue, name, AT_REMOVEDIR) != 0 {
            BasaltLogger(module: "Studio").error("Could not remove empty staging directory")
        }
    }
}
