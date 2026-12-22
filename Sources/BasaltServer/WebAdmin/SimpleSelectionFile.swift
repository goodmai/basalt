import BasaltCore
import Darwin
import Foundation

struct SimpleSelectionFile: Sendable {
    let root: URL
    let account: String

    init(root: URL, key: String) {
        self.root = root
        account = BasaltProvenance.sha256Hex("simple-selection-v1\0" + key)
    }

    private var name: String { "\(account).json" }
    var path: String { "simple/\(name)" }

    private static let empty = SimpleSelectionState(version: "empty", current: nil, previous: nil, canRollback: false)

    func read() throws(SimpleSelectionFailure) -> SimpleSelectionState {
        do {
            guard try exists() else { return Self.empty }
            let home = try openHome()
            guard try contains("simple", in: home) else { return Self.empty }
            let directory = try store(in: home)
            return try read(in: directory)
        } catch {
            throw .storage
        }
    }

    private func exists() throws(SimpleSelectionFailure) -> Bool {
        guard root.isFileURL, !root.path.utf8.contains(0) else { throw .storage }
        var info = Darwin.stat()
        if Darwin.lstat(root.path, &info) == 0 { return true }
        guard errno == ENOENT else { throw .storage }
        return false
    }

    private func openHome() throws -> PosixFileDescriptor {
        let home = try PosixIO.openDirectory(path: root.path)
        let info = try home.stat()
        guard info.st_uid == geteuid(), info.st_mode & 0o022 == 0 else { throw SimpleSelectionFailure.storage }
        return home
    }

    private func store(in home: borrowing PosixFileDescriptor) throws -> PosixFileDescriptor {
        let directory = try PosixIO.openAt(directory: home, name: "simple", flags: O_RDONLY | O_NONBLOCK | O_DIRECTORY)
        let info = try directory.stat()
        guard info.st_uid == geteuid(), info.st_mode & 0o077 == 0 else { throw SimpleSelectionFailure.storage }
        return directory
    }

    private func contains(_ item: String, in directory: borrowing PosixFileDescriptor) throws(SimpleSelectionFailure) -> Bool {
        var info = Darwin.stat()
        if Darwin.fstatat(directory.rawValue, item, &info, AT_SYMLINK_NOFOLLOW) == 0 { return true }
        guard errno == ENOENT else { throw .storage }
        return false
    }

    private func read(in directory: borrowing PosixFileDescriptor) throws -> SimpleSelectionState {
        guard try contains(name, in: directory) else { return Self.empty }
        let fd = try PosixIO.openAt(directory: directory, name: name, flags: O_RDONLY | O_NONBLOCK)
        let info = try fd.stat()
        guard info.st_mode & S_IFMT == S_IFREG, info.st_uid == geteuid(), info.st_nlink == 1,
              info.st_mode & 0o077 == 0 else { throw SimpleSelectionFailure.storage }
        let stamp = try StreamingShardStamp(fd.rawValue)
        let data = try fd.readAll(maxBytes: 16_384)
        guard try StreamingShardStamp(fd.rawValue) == stamp else { throw SimpleSelectionFailure.storage }
        return try Self.decode(data)
    }

    private static func decode(_ data: Data) throws(SimpleSelectionFailure) -> SimpleSelectionState {
        guard let state = try? JSONDecoder().decode(SimpleSelectionState.self, from: data),
              state.version != "empty", state.hasValidHistory,
              (try? CanonicalManifestDigest.canonicalJSONData(state)) == data else { throw .storage }
        return state
    }

    func commit(
        _ ticket: SimpleSelectionBook.Ticket, admitted: () -> Bool = { !Task.isCancelled }
    ) throws(SimpleSelectionFailure) -> SimpleSelectionState {
        guard admitted() else { throw .stale }
        let next = ticket.successor
        do {
            let bytes = try CanonicalManifestDigest.canonicalJSONData(next)
            if try !exists(), Darwin.mkdir(root.path, 0o700) != 0, errno != EEXIST {
                throw SimpleSelectionFailure.storage
            }
            let home = try openHome()
            let lock = try locked(home)
            defer { withExtendedLifetime(lock) {} }
            if Darwin.mkdirat(home.rawValue, "simple", 0o700) != 0, errno != EEXIST {
                throw SimpleSelectionFailure.storage
            }
            let directory = try store(in: home)
            guard try read(in: directory) == ticket.base, admitted() else { throw SimpleSelectionFailure.stale }
            try SessionSecureFileIO.writeAtomicFile(directory: directory, leaf: name, data: bytes)
            return next
        } catch let failure as SimpleSelectionFailure {
            throw failure
        } catch {
            throw .storage
        }
    }

    private func locked(_ home: borrowing PosixFileDescriptor) throws -> PosixFileDescriptor {
        let lock = try PosixIO.openAt(directory: home, name: ".simple.lock", flags: O_RDONLY | O_NONBLOCK | O_CREAT, mode: 0o600)
        let info = try lock.stat()
        guard info.st_mode & S_IFMT == S_IFREG, info.st_uid == geteuid(), info.st_nlink == 1,
              info.st_mode & 0o077 == 0 else { throw SimpleSelectionFailure.storage }
        while flock(lock.rawValue, LOCK_EX | LOCK_NB) != 0 {
            let code = errno
            if code == EINTR { continue }
            if code == EWOULDBLOCK || code == EAGAIN { throw SimpleSelectionFailure.stale }
            throw SimpleSelectionFailure.storage
        }
        return lock
    }
}
