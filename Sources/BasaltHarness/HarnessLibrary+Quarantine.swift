import Foundation
import BasaltCore

extension HarnessExperienceLibrary {
    public var stagedURL: URL { rootDirectory.appendingPathComponent("staged.json") }

    @discardableResult
    public func promote(id: String) async throws -> HarnessKnowledgeEntry {
        try await transitionStatus(.promoted, for: id)
    }

    @discardableResult
    public func demote(id: String) async throws -> HarnessKnowledgeEntry {
        try await transitionStatus(.staged, for: id)
    }

    @discardableResult
    public func discard(id: String) async throws -> HarnessKnowledgeEntry {
        try await onWriterQueue { try withLock {
            var state = try loadCombinedEntries(quarantineCorrupt: false)
            let all = state.promoted + state.staged
            let index = try Self.entryIndex(for: id, in: all)
            let target = all[index]
            guard target.status == .staged else {
                throw HarnessLibraryError.invalidArgument("entry '\(id)' is promoted; demote before discarding")
            }
            state.staged.removeAll { $0.domain == target.domain && $0.slug == target.slug }
            try writeOwnerOnlyAtomic(try Self.encoder.encode(state.staged), to: stagedURL)
            if state.hadLegacyStagedInEntries {
                try writeOwnerOnlyAtomic(try Self.encoder.encode(state.promoted), to: entriesURL)
            }
            let taskDir = rootDirectory.appendingPathComponent("\(target.domain)/harnesses/\(target.slug)", isDirectory: true)
            try assertNoSymlinkInsideRoot(taskDir)
            if FileManager.default.fileExists(atPath: taskDir.path) {
                try? FileManager.default.removeItem(at: taskDir)
            }
            return target
        } }
    }

    static func entryIndex(for rawId: String, in entries: [HarnessKnowledgeEntry]) throws -> Int {
        let id = rawId.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !id.isEmpty else { throw HarnessLibraryError.invalidArgument("entry id must not be empty") }
        let matches = id.contains("/")
            ? entries.indices.filter { "\(entries[$0].domain)/\(entries[$0].slug)" == id }
            : entries.indices.filter { entries[$0].slug == id }
        if matches.isEmpty { throw HarnessLibraryError.notFound("entry '\(id)' not found") }
        if matches.count > 1 { throw HarnessLibraryError.invalidArgument("ambiguous entry id '\(id)'; qualify as <domain>/<slug>") }
        return matches[0]
    }

    private func transitionStatus(_ status: HarnessKnowledgeStatus, for id: String) async throws -> HarnessKnowledgeEntry {
        try await onWriterQueue { try withLock {
            var state = try loadCombinedEntries(quarantineCorrupt: false)
            let all = state.promoted + state.staged
            let index = try Self.entryIndex(for: id, in: all)
            var updated = all[index]
            let alreadySettled = updated.status == status && !state.hadLegacyStagedInEntries
            if alreadySettled { return updated }
            updated.status = status
            state.promoted.removeAll { $0.domain == updated.domain && $0.slug == updated.slug }
            state.staged.removeAll { $0.domain == updated.domain && $0.slug == updated.slug }
            if status == .promoted {
                state.promoted.append(updated)
            } else {
                state.staged.append(updated)
            }
            try persistTransition(promoted: state.promoted, staged: state.staged, updated: updated)
            return updated
        } }
    }

    private func persistTransition(
        promoted: [HarnessKnowledgeEntry], staged: [HarnessKnowledgeEntry], updated: HarnessKnowledgeEntry
    ) throws {
        let encodedPromoted = try Self.encoder.encode(promoted)
        let encodedStaged = try Self.encoder.encode(staged)
        guard encodedPromoted.count + encodedStaged.count <= limits.maxLibraryBytes else {
            throw HarnessLibraryError.full("library would exceed \(limits.maxLibraryBytes) bytes")
        }
        let domainDir = rootDirectory.appendingPathComponent(updated.domain, isDirectory: true)
        let taskDir = domainDir.appendingPathComponent("harnesses/\(updated.slug)", isDirectory: true)
        try writeOwnerOnlyAtomic(encodedPromoted, to: entriesURL)
        try writeOwnerOnlyAtomic(encodedStaged, to: stagedURL)
        if FileManager.default.fileExists(atPath: taskDir.path) {
            try writeOwnerOnlyAtomic(
                Data(Self.renderExperience(updated).utf8),
                to: taskDir.appendingPathComponent("EXPERIENCE.md")
            )
        }
        let domainIndex = Self.renderIndex(domain: updated.domain, entries: promoted.filter { $0.domain == updated.domain })
        if FileManager.default.fileExists(atPath: domainDir.path) {
            do {
                try writeOwnerOnlyAtomic(Data(domainIndex.utf8), to: domainDir.appendingPathComponent("INDEX.md"))
            } catch {
                logger.warn("INDEX.md for \(updated.domain) not updated: \(error.localizedDescription)")
            }
        }
    }
}

extension HarnessExperienceLibrary {
    struct LibraryState: Sendable {
        var promoted: [HarnessKnowledgeEntry]
        var staged: [HarnessKnowledgeEntry]
        var hadLegacyStagedInEntries: Bool
    }

    func loadCombinedEntries(quarantineCorrupt: Bool) throws -> LibraryState {
        let liveRaw = try loadEntriesFile(at: entriesURL, quarantineCorrupt: quarantineCorrupt)
        let stagedRaw = try loadEntriesFile(at: stagedURL, quarantineCorrupt: quarantineCorrupt)
        var promoted: [HarnessKnowledgeEntry] = []
        var staged: [HarnessKnowledgeEntry] = []
        var seen: Set<String> = []
        var hadLegacyStaged = false
        for entry in liveRaw {
            let key = "\(entry.domain)/\(entry.slug)"
            guard seen.insert(key).inserted else { continue }
            if entry.status == .promoted {
                promoted.append(entry)
            } else {
                hadLegacyStaged = true
                staged.append(entry)
            }
        }
        for entry in stagedRaw {
            let key = "\(entry.domain)/\(entry.slug)"
            guard seen.insert(key).inserted else { continue }
            var stagedEntry = entry
            stagedEntry.status = .staged
            staged.append(stagedEntry)
        }
        return LibraryState(promoted: promoted, staged: staged, hadLegacyStagedInEntries: hadLegacyStaged)
    }

    func loadEntriesFile(at url: URL, quarantineCorrupt: Bool) throws -> [HarnessKnowledgeEntry] {
        try assertNoSymlinkInsideRoot(url)
        guard FileManager.default.fileExists(atPath: url.path) else { return [] }
        let data: Data
        do {
            data = try Data(contentsOf: url)
        } catch {
            throw HarnessLibraryError.io("cannot read \(url.path): \(error.localizedDescription)")
        }
        if let entries = try? JSONDecoder().decode([HarnessKnowledgeEntry].self, from: data) {
            return entries
        }
        guard quarantineCorrupt else {
            throw HarnessLibraryError.io("\(url.path) is not a valid entry list; the next write moves it aside")
        }
        let quarantineName = "\(url.lastPathComponent).corrupt-\(Int(Date().timeIntervalSince1970))-\(UUID().uuidString.prefix(8))"
        let quarantine = rootDirectory.appendingPathComponent(quarantineName)
        do {
            try FileManager.default.moveItem(at: url, to: quarantine)
        } catch {
            throw HarnessLibraryError.io("\(url.path) is corrupt and cannot be moved aside: \(error.localizedDescription)")
        }
        logger.warn("\(url.path) is not a valid entry list; moved to \(quarantine.lastPathComponent), starting clean")
        return []
    }
}

extension HarnessExperienceLibrary {
    static func isSymlink(atPath path: String) -> Bool {
        var info = stat()
        guard Darwin.lstat(path, &info) == 0 else { return false }
        return (info.st_mode & S_IFMT) == S_IFLNK
    }

    func assertNoSymlinkInsideRoot(_ target: URL) throws {
        let rootPath = rootDirectory.standardizedFileURL.path
        let targetPath = target.standardizedFileURL.path
        guard targetPath == rootPath || targetPath.hasPrefix(rootPath + "/") else {
            throw HarnessLibraryError.io("path \(target.path) escapes library root")
        }
        if targetPath != rootPath {
            let relative = String(targetPath.dropFirst(rootPath.count + 1))
            var cursor = rootDirectory.standardizedFileURL
            for component in relative.split(separator: "/") {
                cursor.appendPathComponent(String(component))
                if Self.isSymlink(atPath: cursor.path) {
                    throw HarnessLibraryError.io("refusing symlink inside library at \(cursor.path)")
                }
            }
        }
        let canonicalRoot = rootDirectory.resolvingSymlinksInPath().standardizedFileURL.path
        let canonicalTarget = target.resolvingSymlinksInPath().standardizedFileURL.path
        guard canonicalTarget == canonicalRoot || canonicalTarget.hasPrefix(canonicalRoot + "/") else {
            throw HarnessLibraryError.io("resolved path \(canonicalTarget) escapes library root")
        }
    }

    func ensureOwnerOnlyDirectory(_ directory: URL) throws {
        try assertNoSymlinkInsideRoot(directory)
        do {
            try FileManager.default.createDirectory(
                at: directory,
                withIntermediateDirectories: true,
                attributes: [.posixPermissions: 0o700]
            )
            try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: directory.path)
        } catch {
            throw HarnessLibraryError.io("cannot create \(directory.path): \(error.localizedDescription)")
        }
    }

    func writeOwnerOnlyAtomic(_ data: Data, to url: URL) throws {
        let dir = url.deletingLastPathComponent()
        try ensureOwnerOnlyDirectory(dir)
        try assertNoSymlinkInsideRoot(url)
        let tempURL = dir.appendingPathComponent(".\(url.lastPathComponent).\(UUID().uuidString).tmp")
        let fd = Darwin.open(tempURL.path, O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC, 0o600)
        guard fd >= 0 else {
            throw HarnessLibraryError.io("cannot create \(url.path): errno \(errno)")
        }
        if let message = Self.writeAndRename(data, fd: fd, tempPath: tempURL.path, targetPath: url.path) {
            throw HarnessLibraryError.io(message)
        }
    }

    private static func writeAndRename(_ data: Data, fd: Int32, tempPath: String, targetPath: String) -> String? {
        func fail(_ message: String) -> String {
            _ = Darwin.unlink(tempPath)
            return message
        }
        var writeErr: Int32?
        data.withUnsafeBytes { rawBuffer in
            guard let base = rawBuffer.baseAddress else { return }
            var total = 0
            while total < rawBuffer.count {
                let wrote = Darwin.write(fd, base.advanced(by: total), rawBuffer.count - total)
                if wrote < 0 {
                    if errno == EINTR { continue }
                    writeErr = errno
                    return
                }
                total += wrote
            }
        }
        let chmodOK = Darwin.fchmod(fd, 0o600) == 0
        let syncOK = Darwin.fsync(fd) == 0
        let closeOK = Darwin.close(fd) == 0
        if let code = writeErr { return fail("cannot write \(targetPath): errno \(code)") }
        guard chmodOK, syncOK, closeOK else { return fail("cannot finalize \(targetPath): errno \(errno)") }
        guard Darwin.rename(tempPath, targetPath) == 0 else { return fail("cannot move \(targetPath): errno \(errno)") }
        return nil
    }
}
