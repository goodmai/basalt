import Darwin
import Foundation

public actor SPRTCheckpointLedger {
    public let rootDirectory: URL
    public let ledgerURL: URL

    public init(rootDirectory: URL, ledgerFileName: String = "solver-generations.jsonl") {
        let canonical = rootDirectory.standardizedFileURL.resolvingSymlinksInPath()
        self.rootDirectory = canonical
        self.ledgerURL = canonical.appendingPathComponent(ledgerFileName)
    }

    public func activeSymlinkURL(for domain: SolverReplayDomain) -> URL {
        rootDirectory.appendingPathComponent("active_adapter_\(domain.rawValue).safetensors")
    }

    public func installInitialIncumbent(
        generationId: String,
        domain: SolverReplayDomain,
        artifactRelativePath: String
    ) throws(ShadowGateError) -> SolverGenerationRecord {
        try SPRTShadowGate.validateGenerationId(generationId)
        let url = try SPRTShadowGate.resolveContainedURL(relativePath: artifactRelativePath, under: rootDirectory)
        let sha = try SPRTShadowGate.sha256Hex(ofFile: url)
        let record = SolverGenerationRecord(
            generationId: generationId,
            domain: domain,
            parentSHA256: sha,
            candidateSHA256: sha,
            artifactRelativePath: artifactRelativePath,
            replayPositions: 0,
            puzzleAccuracy: 1.0,
            h2hWinScore: 0.5,
            eloDelta: 0.0,
            sprtStatus: .continueRunning,
            promoted: true,
            rejectionReason: nil
        )
        try promoteAtomic(record: record)
        return record
    }

    public func appendRecord(_ record: SolverGenerationRecord) throws(ShadowGateError) {
        try withTaskCancellationShield { () throws(ShadowGateError) in
            try writeLedgerLine(record)
        }
    }

    public func promoteAtomic(record: SolverGenerationRecord) throws(ShadowGateError) {
        let targetURL = try SPRTShadowGate.resolveContainedURL(
            relativePath: record.artifactRelativePath,
            under: rootDirectory
        )
        let actualSHA = try SPRTShadowGate.sha256Hex(ofFile: targetURL)
        guard actualSHA == record.candidateSHA256 else {
            throw .sha256Mismatch(expected: record.candidateSHA256, actual: actualSHA)
        }
        let linkURL = activeSymlinkURL(for: record.domain)
        try withTaskCancellationShield { () throws(ShadowGateError) in
            try Self.atomicReplaceSymlink(linkURL: linkURL, destination: targetURL.path)
            try writeLedgerLine(record)
        }
    }

    public func rollback(
        domain: SolverReplayDomain,
        to generationId: String
    ) throws(ShadowGateError) -> RollbackVerification {
        let history = try readHistory()
        guard let target = history.last(where: { $0.domain == domain && $0.generationId == generationId && $0.promoted }) else {
            throw .generationNotFound(generationId)
        }
        let targetURL = try SPRTShadowGate.resolveContainedURL(
            relativePath: target.artifactRelativePath,
            under: rootDirectory
        )
        let actualSHA = try SPRTShadowGate.sha256Hex(ofFile: targetURL)
        guard actualSHA == target.candidateSHA256 else {
            throw .sha256Mismatch(expected: target.candidateSHA256, actual: actualSHA)
        }
        let linkURL = activeSymlinkURL(for: domain)
        try withTaskCancellationShield { () throws(ShadowGateError) in
            try Self.atomicReplaceSymlink(linkURL: linkURL, destination: targetURL.path)
        }
        return RollbackVerification(
            generationId: target.generationId,
            domain: domain,
            restoredArtifactPath: targetURL.path,
            verifiedSHA256: actualSHA
        )
    }

    public func activeArtifactSHA256(for domain: SolverReplayDomain) throws(ShadowGateError) -> String {
        let linkURL = activeSymlinkURL(for: domain)
        return try SPRTShadowGate.sha256Hex(ofFile: linkURL)
    }

    public func readHistory() throws(ShadowGateError) -> [SolverGenerationRecord] {
        guard FileManager.default.fileExists(atPath: ledgerURL.path) else { return [] }
        let data: Data
        do {
            data = try Data(contentsOf: ledgerURL)
        } catch {
            throw .ioFailure(error.localizedDescription)
        }
        guard let text = String(data: data, encoding: .utf8) else {
            throw .ioFailure("Generation ledger is not valid UTF-8")
        }
        let decoder = JSONDecoder()
        var out: [SolverGenerationRecord] = []
        for rawLine in text.split(whereSeparator: \.isNewline) {
            let trimmed = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty, let lineData = trimmed.data(using: .utf8) else { continue }
            do {
                out.append(try decoder.decode(SolverGenerationRecord.self, from: lineData))
            } catch {
                throw .ioFailure(error.localizedDescription)
            }
        }
        return out
    }

    private func writeLedgerLine(_ record: SolverGenerationRecord) throws(ShadowGateError) {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        do {
            try FileManager.default.createDirectory(at: rootDirectory, withIntermediateDirectories: true)
            var payload = try encoder.encode(record)
            payload.append(0x0A)
            if FileManager.default.fileExists(atPath: ledgerURL.path) {
                let handle = try FileHandle(forWritingTo: ledgerURL)
                defer { try? handle.close() }
                try handle.seekToEnd()
                try handle.write(contentsOf: payload)
            } else {
                try payload.write(to: ledgerURL, options: [.atomic])
            }
        } catch {
            throw .ioFailure(error.localizedDescription)
        }
    }

    private static func atomicReplaceSymlink(linkURL: URL, destination: String) throws(ShadowGateError) {
        let dir = linkURL.deletingLastPathComponent()
        do {
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        } catch {
            throw .ioFailure(error.localizedDescription)
        }
        let tmpName = ".\(linkURL.lastPathComponent).tmp.\(UUID().uuidString)"
        let tmpURL = dir.appendingPathComponent(tmpName)
        guard Darwin.symlink(destination, tmpURL.path) == 0 else {
            throw .ioFailure("symlink failed with errno \(errno)")
        }
        if Darwin.rename(tmpURL.path, linkURL.path) != 0 {
            let err = errno
            _ = Darwin.unlink(tmpURL.path)
            throw .ioFailure("atomic rename failed with errno \(err)")
        }
    }
}
