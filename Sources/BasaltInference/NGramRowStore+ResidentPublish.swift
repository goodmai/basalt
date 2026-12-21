import BasaltCore
import Darwin
import Foundation

struct ResidentShardPublication: ~Copyable {
    private struct Version: Equatable {
        let device: dev_t
        let inode: ino_t
        let size: off_t
        let modified: timespec
        let changed: timespec

        init(_ value: Darwin.stat) {
            device = value.st_dev
            inode = value.st_ino
            size = value.st_size
            modified = value.st_mtimespec
            changed = value.st_ctimespec
        }

        func aliases(_ other: Version) -> Bool {
            device == other.device && inode == other.inode
        }

        static func == (lhs: Version, rhs: Version) -> Bool {
            lhs.aliases(rhs) && lhs.size == rhs.size
                && lhs.modified.tv_sec == rhs.modified.tv_sec && lhs.modified.tv_nsec == rhs.modified.tv_nsec
                && lhs.changed.tv_sec == rhs.changed.tv_sec && lhs.changed.tv_nsec == rhs.changed.tv_nsec
        }
    }

    private let input: PosixFileDescriptor
    private let directory: PosixFileDescriptor
    private let source: Version
    private let prior: Version?
    private let name: String
    private let header: Data
    private let dropped: Set<String>

    init(from url: URL, to destination: URL) throws(BasaltError) {
        let leaf = destination.lastPathComponent
        guard url.isFileURL, destination.isFileURL, !destination.hasDirectoryPath,
              !url.path.utf8.contains(0), !destination.path.utf8.contains(0),
              !leaf.isEmpty, leaf != ".", leaf != "..", !leaf.contains("/") else {
            throw .inferenceError("ngram row store: invalid file path")
        }
        let input = try PosixIO.openRegularReadOnly(path: url.path, allowSymlinks: true)
        let source = Version(try input.stat())
        let directory = try PosixIO.openDirectory(path: destination.deletingLastPathComponent().path, allowSymlinks: true)
        let prior = try Self.version(in: directory, name: leaf)
        guard prior?.aliases(source) != true else {
            throw .inferenceError("ngram row store: destination aliases the input shard")
        }
        let reader = FileHandle(fileDescriptor: input.rawValue, closeOnDealloc: false)
        let shard = try SafetensorsShard(url: url, handle: reader, size: source.size, checkPayload: true)
        let dropped = Set(shard.entries.keys.filter { ModelFitAnalyzer.isSSDResidentPLEKey($0) })
        let header = try shard.header(placeholders: [:], dropping: dropped)
        guard header.count == shard.headerLength, header.count <= source.size - 8 else {
            throw .inferenceError("ngram row store: invalid resident header size")
        }
        self.header = header
        self.dropped = dropped
        self.input = input
        self.directory = directory
        self.source = source
        self.prior = prior
        name = leaf
    }

    private static func version(in directory: borrowing PosixFileDescriptor, name: String) throws(BasaltError) -> Version? {
        var info = Darwin.stat()
        if Darwin.fstatat(directory.rawValue, name, &info, AT_SYMLINK_NOFOLLOW) != 0 {
            if errno == ENOENT { return nil }
            throw .inferenceError("ngram row store: cannot inspect destination")
        }
        guard info.st_mode & S_IFMT == S_IFREG else {
            throw .inferenceError("ngram row store: destination must be a regular file")
        }
        return Version(info)
    }

    func publish() throws(BasaltError) -> Set<String> {
        let staging = ".basalt-ple-\(UUID().uuidString)"
        guard Darwin.mkdirat(directory.rawValue, staging, 0o700) == 0 else {
            throw .inferenceError("ngram row store: cannot create staging directory")
        }
        defer { _ = Darwin.unlinkat(directory.rawValue, staging, AT_REMOVEDIR) }
        let folder = try PosixIO.openAt(directory: directory, name: staging, flags: O_RDONLY | O_DIRECTORY | O_NONBLOCK)
        let payload = "payload"
        defer { _ = Darwin.unlinkat(folder.rawValue, payload, 0) }
        let file = try stage(in: folder, name: payload)
        let info = try file.stat()
        guard info.st_mode & S_IFMT == S_IFREG, info.st_size == source.size,
              !Version(info).aliases(source), Darwin.lseek(file.rawValue, 8, SEEK_SET) == 8 else {
            throw .inferenceError("ngram row store: invalid staged shard")
        }
        try file.writeAll(header, path: name)
        guard Darwin.fsync(file.rawValue) == 0, try Version(input.stat()) == source,
              try Self.version(in: folder, name: payload) == Version(file.stat()),
              try Self.version(in: directory, name: name) == prior else {
            throw .inferenceError("ngram row store: failed to sync or file changed during publication")
        }
        let status = prior == nil
            ? Darwin.linkat(folder.rawValue, payload, directory.rawValue, name, 0)
            : Darwin.renameat(folder.rawValue, payload, directory.rawValue, name)
        guard status == 0 else { throw .inferenceError("ngram row store: cannot publish resident shard") }
        return dropped
    }

    private func stage(in folder: borrowing PosixFileDescriptor, name: String) throws(BasaltError) -> PosixFileDescriptor {
        if Darwin.fclonefileat(input.rawValue, folder.rawValue, name, UInt32(CLONE_NOOWNERCOPY)) == 0 {
            guard Darwin.fchmodat(folder.rawValue, name, 0o600, AT_SYMLINK_NOFOLLOW) == 0 else {
                throw .inferenceError("ngram row store: cannot set private permissions on cloned shard")
            }
            return try PosixIO.openAt(directory: folder, name: name, flags: O_RDWR | O_NONBLOCK)
        }
        let code = errno
        guard code == EXDEV || code == ENOTSUP || code == ENOSYS else {
            throw .inferenceError("ngram row store: cannot clone shard (\(PosixIO.errnoMessage(code)))")
        }
        return try Self.copyData(from: input, into: folder, name: name)
    }

    static func copyData(
        from input: borrowing PosixFileDescriptor, into folder: borrowing PosixFileDescriptor, name: String
    ) throws(BasaltError) -> PosixFileDescriptor {
        let file = try PosixIO.openAt(directory: folder, name: name, flags: O_RDWR | O_CREAT | O_EXCL | O_NONBLOCK, mode: 0o600)
        guard Darwin.lseek(input.rawValue, 0, SEEK_SET) == 0,
              Darwin.fcopyfile(input.rawValue, file.rawValue, nil, copyfile_flags_t(COPYFILE_DATA)) == 0,
              Darwin.fchmod(file.rawValue, 0o600) == 0 else {
            throw .inferenceError("ngram row store: cannot copy shard data")
        }
        return file
    }
}
