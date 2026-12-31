import Darwin
import Foundation

struct CalePackChecksums: Sendable {
    let root: String
    private let expected: [String: String]

    init(under directory: URL) throws(BasaltError) {
        guard directory.isFileURL, PosixIO.isDirectoryNoFollow(path: directory.path),
              let path = HubPathContainment.canonicalPath(directory.path) else {
            throw CalePackIndex.invalid(directory.path)
        }
        let fd = try CaleCartridgeCatalog.openContainedFileDescriptor(relativePath: "SHA256SUMS", canonicalRoot: path)
        let data = try fd.readAll(maxBytes: 1 << 20, path: "SHA256SUMS")
        guard let text = String(data: data, encoding: .utf8) else { throw CalePackIndex.invalid("SHA256SUMS") }
        var pins: [String: String] = [:]
        for line in text.split(whereSeparator: \.isNewline) {
            let hash = String(line.prefix(64)), key = String(line.dropFirst(66))
            guard CaleCartridgeCatalog.isValidSHA256Hex(hash), line.dropFirst(64).hasPrefix("  "),
                  pins.updateValue(hash.lowercased(), forKey: key) == nil else { throw CalePackIndex.invalid("SHA256SUMS") }
            try CaleCartridgeCatalog.validateRelativePath(key, label: "SHA256SUMS")
        }
        root = path
        expected = pins
    }

    func cartridgeDirectory() throws(BasaltError) -> PosixFileDescriptor {
        let directory = try PosixIO.openDirectory(path: root, allowSymlinks: false)
        return try PosixIO.openAt(directory: directory, name: "cartridges", flags: O_RDONLY | O_DIRECTORY | O_NONBLOCK)
    }

    func hasCartridge(_ alias: String, in directory: borrowing PosixFileDescriptor) throws(BasaltError) -> Bool {
        var st = Darwin.stat()
        if Darwin.fstatat(directory.rawValue, alias, &st, AT_SYMLINK_NOFOLLOW) != 0 {
            if errno == ENOENT { return false }
            throw CalePackIndex.invalid(alias)
        }
        guard (st.st_mode & S_IFMT) == S_IFDIR else { throw CalePackIndex.invalid(alias) }
        return true
    }

    func verify(_ data: Data, named path: String) throws(BasaltError) {
        guard expected[path] == CanonicalManifestDigest.sha256Hex(of: data) else {
            throw .weightsCorrupted(path: path, reason: "cale: SHA-256 mismatch or missing checksum")
        }
    }

    func read(_ path: String, limit: Int) throws(BasaltError) -> Data {
        try CaleCartridgeCatalog.validateRelativePath(path, label: "cale")
        let fd = try CaleCartridgeCatalog.openContainedFileDescriptor(relativePath: path, canonicalRoot: root)
        let data = try fd.readAll(maxBytes: limit, path: path)
        try verify(data, named: path)
        return data
    }

    func file(_ path: String) throws(BasaltError) -> CalePackFile {
        try CaleCartridgeCatalog.validateRelativePath(path, label: "cale")
        guard let sha = expected[path] else { throw CalePackIndex.invalid(path) }
        let fd = try CaleCartridgeCatalog.openContainedFileDescriptor(relativePath: path, canonicalRoot: root)
        let st = try fd.stat()
        guard (st.st_mode & S_IFMT) == S_IFREG, st.st_size > 0, st.st_size <= CaleCartridgeCatalog.maxCartridgeBytes else {
            throw .weightsCorrupted(path: path, reason: "cale: expected a nonempty regular file within the shard size limit")
        }
        return CalePackFile(relativePath: path, sha256: sha, sizeBytes: st.st_size)
    }

    func contains(_ path: String) -> Bool { expected[path] != nil }

    func verifyFile(_ path: String) throws(BasaltError) -> URL {
        let item = try file(path)
        return try CaleCartridgeCatalog.verifyShard(item, canonicalRoot: root)
    }
}
