import ColabTrainerCore
import Foundation
#if canImport(Darwin)
import Darwin
#elseif canImport(Glibc)
import Glibc
#elseif canImport(Musl)
import Musl
#endif

public actor AtomicFileCheckpointStore: CheckpointStoreAdapter {
    public nonisolated let name = "atomic-fs"
    private static let maxMetadataBytes = 65_536
    private static let maxStepNumber = 10_000_000
    private let baseDirectory: URL
    private let minImprovement: Double
    private let maxPayloadBytes: Int
    private var championsByRun: [String: ChampionGuard] = [:]

    public init(directory: String, minImprovement: Double = 0.0, maxPayloadBytes: Int = 67_108_864) throws(ColabTrainerError) {
        self.baseDirectory = URL(fileURLWithPath: directory)
        _ = try ChampionGuard(minImprovement: minImprovement)
        guard maxPayloadBytes >= 1 else { throw .invalidConfiguration("maxPayloadBytes must be positive") }
        self.minImprovement = minImprovement
        self.maxPayloadBytes = maxPayloadBytes
    }

    public func save(runID: String, generationID: String, progress: CheckpointProgress, payload: Data) async throws -> CheckpointRecord {
        guard payload.count <= maxPayloadBytes else {
            throw ColabTrainerError.spoolLimitExceeded("checkpoint payload exceeds maxPayloadBytes")
        }
        let runFD = try openAnchoredRunDir(runID: runID, create: true)
        guard let runFD else { throw ColabTrainerError.ioFailure("failed to create run directory \(runID)") }
        defer { _ = close(runFD) }
        let uniqueName = "step-\(progress.step)-e\(progress.epoch)-\(UUID().uuidString.prefix(8)).bin"
        try AtomicFileOps.writeAtomic(inDirFD: runFD, filename: uniqueName, data: payload)
        var guardState = try loadOrCreateChampionGuard(runID: runID, runFD: runFD)
        let isChampion = guardState.shouldPromote(loss: progress.loss, step: progress.step, path: uniqueName)
        championsByRun[runID] = guardState
        let digest = CheckpointDigest(sha256Hex: PureCrypto.sha256Hex(payload), filename: uniqueName, isChampion: isChampion, payloadBytes: payload.count)
        let record = CheckpointRecord(runID: runID, generationID: generationID, progress: progress, digest: digest)
        let metaData = try JSONEncoder().encode(record)
        try AtomicFileOps.writeAtomic(inDirFD: runFD, filename: "step-\(progress.step)-e\(progress.epoch).meta.json", data: metaData)
        try AtomicFileOps.writeAtomic(inDirFD: runFD, filename: "latest.meta.json", data: metaData)
        if isChampion {
            try AtomicFileOps.writeAtomic(inDirFD: runFD, filename: "champion.meta.json", data: metaData)
        }
        return record
    }

    public func loadLatest(runID: String) async throws -> (record: CheckpointRecord, payload: Data)? {
        guard let runFD = try openAnchoredRunDir(runID: runID, create: false) else { return nil }
        defer { _ = close(runFD) }
        var st = stat()
        guard fstatat(runFD, "latest.meta.json", &st, AT_SYMLINK_NOFOLLOW) == 0 else { return nil }
        let metaData = try AtomicFileOps.readBoundedRegularFile(inDirFD: runFD, relativeFilename: "latest.meta.json", maxBytes: Self.maxMetadataBytes)
        let record = try JSONDecoder().decode(CheckpointRecord.self, from: metaData)
        try validateRecord(record, expectedRunID: runID)
        let payload = try AtomicFileOps.readBoundedRegularFile(inDirFD: runFD, relativeFilename: record.digest.filename, maxBytes: maxPayloadBytes)
        guard payload.count == record.digest.payloadBytes else {
            throw ColabTrainerError.checkpointCorrupted("payload size mismatch for \(record.digest.filename)")
        }
        let actualDigest = PureCrypto.sha256Hex(payload)
        guard PureCrypto.constantTimeEqual(actualDigest, record.digest.sha256Hex) else {
            throw ColabTrainerError.checkpointCorrupted("checksum mismatch at \(record.digest.filename)")
        }
        return (record, payload)
    }

    private func loadOrCreateChampionGuard(runID: String, runFD: Int32) throws -> ChampionGuard {
        if let cached = championsByRun[runID] { return cached }
        var guardState = try ChampionGuard(minImprovement: minImprovement)
        var st = stat()
        if fstatat(runFD, "champion.meta.json", &st, AT_SYMLINK_NOFOLLOW) == 0,
           let data = try? AtomicFileOps.readBoundedRegularFile(inDirFD: runFD, relativeFilename: "champion.meta.json", maxBytes: Self.maxMetadataBytes),
           let record = try? JSONDecoder().decode(CheckpointRecord.self, from: data),
           (try? validateRecord(record, expectedRunID: runID)) != nil
        {
            _ = guardState.shouldPromote(loss: record.progress.loss, step: record.progress.step, path: record.digest.filename)
        }
        return guardState
    }

    private func validateRecord(_ record: CheckpointRecord, expectedRunID: String) throws(ColabTrainerError) {
        guard record.runID == expectedRunID else {
            throw .checkpointCorrupted("checkpoint runID mismatch: expected \(expectedRunID), got \(record.runID)")
        }
        guard !record.generationID.isEmpty, RunIdentityConfig.isValidRunID(record.generationID) else {
            throw .checkpointCorrupted("checkpoint generationID invalid")
        }
        guard (0 ... Self.maxStepNumber).contains(record.progress.step),
              record.progress.loss.isFinite, record.progress.loss >= 0.0,
              record.progress.learningRate.isFinite, record.progress.learningRate > 0.0,
              record.progress.bestLoss.map({ $0.isFinite && $0 >= 0.0 }) ?? true
        else {
            throw .checkpointCorrupted("checkpoint progress fields invalid")
        }
        guard AtomicFileOps.isValidBasename(record.digest.filename) else {
            throw .checkpointCorrupted("checkpoint filename escapes run directory: \(record.digest.filename)")
        }
        guard record.digest.payloadBytes >= 0, record.digest.payloadBytes <= maxPayloadBytes else {
            throw .checkpointCorrupted("checkpoint payloadBytes out of bounds")
        }
    }

    private func openAnchoredRunDir(runID: String, create: Bool) throws(ColabTrainerError) -> Int32? {
        guard RunIdentityConfig.isValidRunID(runID) else {
            throw .checkpointCorrupted("runID invalid or escapes checkpoint root: \(runID)")
        }
        if create {
            do { try FileManager.default.createDirectory(at: baseDirectory, withIntermediateDirectories: true) }
            catch { throw .ioFailure("createDirectory failed: \(error)") }
        }
        let baseFD = open(baseDirectory.path, O_RDONLY | O_DIRECTORY)
        guard baseFD >= 0 else {
            if !create && errno == ENOENT { return nil }
            throw .ioFailure("open base directory failed for \(baseDirectory.path)")
        }
        defer { _ = close(baseFD) }
        if create && mkdirat(baseFD, runID, 0o700) != 0 && errno != EEXIST {
            throw .ioFailure("mkdirat failed for runID \(runID)")
        }
        let runFD = openat(baseFD, runID, O_RDONLY | O_DIRECTORY | O_NOFOLLOW)
        if runFD < 0 {
            if !create && errno == ENOENT { return nil }
            throw .checkpointCorrupted("openat refused for runID \(runID)")
        }
        return runFD
    }
}

public actor InMemoryCheckpointStore: CheckpointStoreAdapter {
    public nonisolated let name = "in-memory"
    private var latest: [String: (record: CheckpointRecord, payload: Data)] = [:]

    public init() {}

    public func save(runID: String, generationID: String, progress: CheckpointProgress, payload: Data) async throws -> CheckpointRecord {
        let digest = CheckpointDigest(sha256Hex: PureCrypto.sha256Hex(payload), filename: "mem-\(progress.step).bin", isChampion: true, payloadBytes: payload.count)
        let record = CheckpointRecord(runID: runID, generationID: generationID, progress: progress, digest: digest)
        latest[runID] = (record, payload)
        return record
    }

    public func loadLatest(runID: String) async throws -> (record: CheckpointRecord, payload: Data)? {
        latest[runID]
    }
}
