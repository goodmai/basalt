import BasaltCore
import CryptoKit
import Darwin
import Foundation

public actor ShadowCheckpointStore {
    public let sessionID: String
    public let workspaceRoot: URL
    public let sessionDirectory: URL
    public let maxFileBytes: Int64

    private static let manifestFileName = "manifest.json"

    public static func defaultCheckpointsRoot() -> URL {
        FileManager.default.homeDirectoryForCurrentUser
            .appending(component: ".basalt")
            .appending(component: "checkpoints")
    }

    public init(
        sessionID: String,
        workspaceRoot: URL,
        checkpointsRoot: URL = ShadowCheckpointStore.defaultCheckpointsRoot(),
        maxFileBytes: Int64 = 16_777_216
    ) throws(ShadowCheckpointError) {
        guard SessionSecureFileIO.isSafeRelativePath(sessionID), !sessionID.contains("/") else {
            throw .invalidSessionID(sessionID)
        }
        self.sessionID = sessionID
        self.maxFileBytes = max(1024, maxFileBytes)
        do {
            self.workspaceRoot = try SessionSecureFileIO.canonicalExistingDirectory(at: workspaceRoot)
            let baseRoot = try SessionSecureFileIO.ensureDirectory(at: checkpointsRoot)
            let targetSessionDir = baseRoot.appending(component: sessionID, directoryHint: .isDirectory)
            self.sessionDirectory = try SessionSecureFileIO.ensureDirectory(at: targetSessionDir)
        } catch {
            throw .ioFailure(error)
        }
    }

    public func loadManifest() throws(ShadowCheckpointError) -> ShadowCheckpointManifest {
        do {
            let data = try SessionSecureFileIO.readRegularFile(
                root: sessionDirectory,
                relativePath: Self.manifestFileName,
                maxBytes: 16 * 1024 * 1024
            )
            return try JSONDecoder().decode(ShadowCheckpointManifest.self, from: data)
        } catch SessionFileError.fileNotFound {
            return ShadowCheckpointManifest(sessionID: sessionID)
        } catch let error as SessionFileError {
            throw .ioFailure(error)
        } catch {
            throw .ioFailure(.ioFailure("Failed decoding checkpoint manifest: \(error.localizedDescription)"))
        }
    }

    public func snapshotPreTurn(
        turnID: String,
        relativePaths: [String],
        timestamp: Date = Date(),
        markerHMS: String? = nil
    ) throws(ShadowCheckpointError) -> ShadowCheckpointTurn {
        let normalizedPaths = try normalizeAndValidatePaths(relativePaths)
        var manifest = try loadManifest()
        var records: [ShadowTurnFileRecord] = []
        for path in normalizedPaths {
            let state = try captureFileState(relativePath: path)
            records.append(ShadowTurnFileRecord(relativePath: path, preTurnState: state))
        }
        let effectiveHMS = markerHMS ?? ShadowCheckpointCore.formatHMS(timestamp)
        let turn = ShadowCheckpointTurn(
            turnIndex: manifest.nextTurnIndex,
            turnID: turnID,
            timestampEpochSeconds: timestamp.timeIntervalSince1970,
            markerHMS: effectiveHMS,
            files: records
        )
        manifest.nextTurnIndex += 1
        manifest.turns.append(turn)
        try writeManifest(manifest)
        return turn
    }

    public func rollback(
        since: ShadowRollbackSince,
        glob: String? = nil
    ) throws(ShadowCheckpointError) -> ShadowRollbackReport {
        var manifest = try loadManifest()
        let plan = try ShadowCheckpointCore.planRollback(manifest: manifest, since: since, glob: glob)
        let preloadedBlobs = try preloadBlobs(for: plan)
        var restored: [String] = []
        var deleted: [String] = []
        var skipped: [String] = []
        for path in plan.orderedPaths {
            guard let target = plan.targetByPath[path] else { continue }
            if ShadowCheckpointCore.isProtectedVCSPath(path) {
                skipped.append(path)
                continue
            }
            switch target {
            case .present(let sha256, _, let permissions):
                guard let payload = preloadedBlobs[sha256] else {
                    throw .missingSnapshotBlob(sha256)
                }
                do {
                    try SessionSecureFileIO.writeAtomicFile(
                        root: workspaceRoot,
                        relativePath: path,
                        data: payload,
                        permissions: mode_t(permissions)
                    )
                } catch {
                    throw .ioFailure(error)
                }
                restored.append(path)
            case .absent:
                do {
                    try SessionSecureFileIO.removeContainedFile(root: workspaceRoot, relativePath: path)
                } catch {
                    throw .ioFailure(error)
                }
                deleted.append(path)
            }
        }
        manifest.turns = plan.remainingTurns
        try writeManifest(manifest)
        return ShadowRollbackReport(
            restoredPaths: restored,
            deletedPaths: deleted,
            skippedPaths: skipped,
            revertedTurnIDs: plan.revertedTurnIDs
        )
    }
}

private extension ShadowCheckpointStore {
    func normalizeAndValidatePaths(_ rawPaths: [String]) throws(ShadowCheckpointError) -> [String] {
        var seen: Set<String> = []
        var result: [String] = []
        for raw in rawPaths {
            let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty, !trimmed.hasPrefix("/") else {
                throw .invalidPath(raw)
            }
            let segments: [String]
            do {
                segments = try SessionSecureFileIO.normalizeRelativeSegments(trimmed)
            } catch {
                throw .ioFailure(error)
            }
            let normalized = segments.joined(separator: "/")
            guard !normalized.isEmpty else {
                throw .invalidPath(raw)
            }
            if ShadowCheckpointCore.isProtectedVCSPath(normalized) {
                throw .protectedVCSPath(normalized)
            }
            if seen.insert(normalized).inserted {
                result.append(normalized)
            }
        }
        return result
    }

    func captureFileState(relativePath: String) throws(ShadowCheckpointError) -> ShadowFileState {
        do {
            let stats = try SessionSecureFileIO.readFileStats(root: workspaceRoot, relativePath: relativePath)
            guard stats.exists else { return .absent }
            let data = try SessionSecureFileIO.readRegularFile(
                root: workspaceRoot,
                relativePath: relativePath,
                maxBytes: maxFileBytes
            )
            let digest = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
            try persistBlobIfNeeded(sha256: digest, data: data)
            return .present(sha256: digest, byteCount: data.count, permissions: stats.permissions)
        } catch {
            throw .ioFailure(error)
        }
    }

    func persistBlobIfNeeded(sha256: String, data: Data) throws(SessionFileError) {
        let blobRel = "blobs/\(sha256)"
        let stats = try SessionSecureFileIO.readFileStats(root: sessionDirectory, relativePath: blobRel)
        if stats.exists { return }
        try SessionSecureFileIO.writeAtomicFile(
            root: sessionDirectory,
            relativePath: blobRel,
            data: data,
            permissions: S_IRUSR | S_IWUSR
        )
    }

    func preloadBlobs(for plan: ShadowRollbackPlan) throws(ShadowCheckpointError) -> [String: Data] {
        var loaded: [String: Data] = [:]
        for path in plan.orderedPaths {
            guard case .present(let sha256, _, _) = plan.targetByPath[path] else { continue }
            if loaded[sha256] != nil { continue }
            do {
                loaded[sha256] = try SessionSecureFileIO.readRegularFile(
                    root: sessionDirectory,
                    relativePath: "blobs/\(sha256)",
                    maxBytes: maxFileBytes
                )
            } catch SessionFileError.fileNotFound {
                throw .missingSnapshotBlob(sha256)
            } catch {
                throw .ioFailure(error)
            }
        }
        return loaded
    }

    func writeManifest(_ manifest: ShadowCheckpointManifest) throws(ShadowCheckpointError) {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let data: Data
        do {
            data = try encoder.encode(manifest)
        } catch {
            throw .ioFailure(.ioFailure("Failed encoding checkpoint manifest: \(error.localizedDescription)"))
        }
        do {
            try SessionSecureFileIO.writeAtomicFile(
                root: sessionDirectory,
                relativePath: Self.manifestFileName,
                data: data,
                permissions: S_IRUSR | S_IWUSR
            )
        } catch {
            throw .ioFailure(error)
        }
    }
}
