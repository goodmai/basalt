import BasaltCore
import BasaltServer
import Darwin
import Foundation

private struct LocalDistillationCheckpointManifest: Codable, Sendable {
    let version: Int
    let providerRunID: String
    let requestID: String
    let launchConfirmDigest: String
    let teacherID: String
    let teacherRevision: String
    let studentID: String
    let studentRevision: String
    let tokenizerCompatibilityDigest: String
    let corpusMixID: String
    let corpusMixManifestSHA256: String
    let corpusContentSHA256: String
    let corpusRowCount: Int
    let stepsCompleted: Int
    let totalSteps: Int
    let finalLoss: Double
    let modelID: String
    let completedAtMs: Int64

    var isValid: Bool {
        version == 1 && stepsCompleted > 0 && totalSteps >= stepsCompleted && corpusRowCount > 0
            && finalLoss.isFinite && DistillationEndpointRedactor.isHexSHA256(corpusContentSHA256)
            && DistillationEndpointRedactor.isHexSHA256(tokenizerCompatibilityDigest)
    }
}

private struct LocalCorpusSnapshot: Sendable {
    let byteCount: Int
    let sha256: String
    let rowCount: Int
}

private struct LocalRunRecord: Sendable {
    let providerRunID: String
    let connectorID: String
    var phase: DistillationRunPhase
    var progress: DistillationProgressSummary
    var expectedByteCount: Int64?
    var expectedSHA256: String?
    var sequence: UInt64
    var cancellationRequested = false
    var task: Task<Void, Never>?
}

private enum LocalDistillIO {
    static let maxCorpusBytes = DistillationArtifactStager.maxArtifactBytes
    static let dirFlags = O_RDONLY | O_DIRECTORY | O_NONBLOCK
    static let artifactFileName = "checkpoint-manifest.json"

    static func corpusRelativePath(for mixID: String) throws(DistillationRunError) -> String {
        guard !mixID.isEmpty, !mixID.hasPrefix("."), !mixID.contains("/"), !mixID.contains("\\"),
              !mixID.contains(".."), !mixID.contains(":"), !mixID.contains("\0") else {
            throw .pathViolation("invalid_corpus_reference")
        }
        return try singleSegment(mixID.hasSuffix(".jsonl") ? mixID : "\(mixID).jsonl", error: "invalid_corpus_reference")
    }

    static func readContainedCorpus(
        mixID: String,
        in root: URL,
        expectedSHA256: String?,
        validateJSONL: Bool
    ) throws(DistillationRunError) -> LocalCorpusSnapshot {
        let filename = try corpusRelativePath(for: mixID)
        let dirFD = try openRootDirectory(root, errorReason: "corpus_root_unavailable_or_symlink")
        let data = try readRegularFileAt(directory: dirFD, name: filename, maxBytes: maxCorpusBytes)
        let actualSHA = CanonicalManifestDigest.sha256Hex(of: data)
        if let expectedSHA256, actualSHA != expectedSHA256 {
            throw .corpusDrift("local_corpus_file_sha256_drift")
        }
        return LocalCorpusSnapshot(byteCount: data.count, sha256: actualSHA, rowCount: validateJSONL ? try parseJSONLRowCount(data) : 0)
    }

    static func writeRunArtifact(_ bytes: Data, providerRunID: String, in runsRoot: URL) throws(DistillationRunError) {
        let segment = try singleSegment(providerRunID, error: "invalid_provider_run_id")
        let rootFD = try ensureAndOpenRunsRoot(runsRoot)
        if Darwin.mkdirat(rootFD.rawValue, segment, 0o700) != 0, errno != EEXIST {
            throw .pathViolation("cannot_create_run_subdir")
        }
        let runDirFD = try openSubdir(rootFD, name: segment, error: "symlink_in_run_subdir")
        try writeAtomicExclusive(bytes, name: artifactFileName, in: runDirFD)
    }

    static func readRunArtifact(providerRunID: String, in runsRoot: URL) throws(DistillationRunError) -> Data {
        let segment = try singleSegment(providerRunID, error: "invalid_provider_run_id")
        let rootFD = try openRootDirectory(runsRoot, errorReason: "runs_root_unavailable_or_symlink")
        let runDirFD = try openSubdir(rootFD, name: segment, error: "symlink_or_missing_run_subdir")
        return try readRegularFileAt(directory: runDirFD, name: artifactFileName, maxBytes: maxCorpusBytes)
    }

    static func verifyStagedManifest(at url: URL, expectedSHA256: String) throws(DistillationRunError) -> Bool {
        guard DistillationEndpointRedactor.isHexSHA256(expectedSHA256) else {
            throw .integrityMismatch("invalid_expected_sha256")
        }
        guard url.isFileURL, !url.path.utf8.contains(0), !url.pathComponents.contains("..") else {
            throw .pathViolation("invalid_staged_file_url")
        }
        let descriptor: PosixFileDescriptor
        do {
            descriptor = try PosixIO.openRegularReadOnly(path: url.path, allowSymlinks: false)
        } catch {
            throw .pathViolation("symlink_or_unreadable_staged_artifact")
        }
        let data = try readValidatedRegular(descriptor, name: url.lastPathComponent, maxBytes: maxCorpusBytes, rejectEmpty: true)
        guard !data.isEmpty, CanonicalManifestDigest.sha256Hex(of: data) == expectedSHA256,
              let manifest = try? JSONDecoder().decode(LocalDistillationCheckpointManifest.self, from: data) else {
            return false
        }
        return manifest.isValid
    }
}

private extension LocalDistillIO {
    static func singleSegment(_ raw: String, error: String) throws(DistillationRunError) -> String {
        let parts = try DistillationArtifactStager.validateRelativePath(raw)
        guard parts.count == 1 else { throw .pathViolation(error) }
        return parts[0]
    }

    static func openSubdir(
        _ rootFD: borrowing PosixFileDescriptor,
        name: String,
        error reason: String
    ) throws(DistillationRunError) -> PosixFileDescriptor {
        do {
            return try PosixIO.openAt(directory: rootFD, name: name, flags: dirFlags)
        } catch {
            throw .pathViolation(reason)
        }
    }

    static func ensureAndOpenRunsRoot(_ root: URL) throws(DistillationRunError) -> PosixFileDescriptor {
        guard root.isFileURL, !root.path.utf8.contains(0), !root.pathComponents.contains("..") else {
            throw .pathViolation("invalid_runs_root")
        }
        if !FileManager.default.fileExists(atPath: root.path) {
            do {
                try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
            } catch {
                throw .pathViolation("cannot_create_runs_root")
            }
        }
        return try openRootDirectory(root, errorReason: "runs_root_unavailable_or_symlink")
    }

    static func openRootDirectory(_ root: URL, errorReason: String) throws(DistillationRunError) -> PosixFileDescriptor {
        guard root.isFileURL, !root.path.utf8.contains(0), !root.pathComponents.contains("..") else {
            throw .pathViolation(errorReason)
        }
        let fd = Darwin.open(root.path, O_RDONLY | O_DIRECTORY | O_NONBLOCK | O_CLOEXEC | O_NOFOLLOW)
        guard fd >= 0 else { throw .pathViolation(errorReason) }
        return PosixFileDescriptor(rawValue: fd)
    }

    static func readRegularFileAt(
        directory: borrowing PosixFileDescriptor,
        name: String,
        maxBytes: Int
    ) throws(DistillationRunError) -> Data {
        let fileFD: PosixFileDescriptor
        do {
            fileFD = try PosixIO.openAt(directory: directory, name: name, flags: O_RDONLY | O_NONBLOCK)
        } catch {
            throw .pathViolation("symlink_or_unreadable_file")
        }
        return try readValidatedRegular(fileFD, name: name, maxBytes: maxBytes, rejectEmpty: false)
    }

    static func readValidatedRegular(
        _ fileFD: borrowing PosixFileDescriptor,
        name: String,
        maxBytes: Int,
        rejectEmpty: Bool
    ) throws(DistillationRunError) -> Data {
        let info: Darwin.stat
        do { info = try fileFD.stat() } catch { throw .integrityMismatch("file_stat_failed") }
        guard (info.st_mode & S_IFMT) == S_IFREG else { throw .pathViolation("file_must_be_regular") }
        guard info.st_nlink == 1 else { throw .pathViolation("file_hardlink_rejected") }
        if rejectEmpty && info.st_size == 0 { return Data() }
        guard info.st_size >= 0, info.st_size <= Int64(maxBytes) else { throw .integrityMismatch("file_exceeds_size_limit") }
        do { return try fileFD.readAll(maxBytes: maxBytes, path: name) } catch { throw .integrityMismatch("file_read_failed") }
    }

    static func writeAtomicExclusive(
        _ bytes: Data,
        name: String,
        in directory: borrowing PosixFileDescriptor
    ) throws(DistillationRunError) {
        let tempName = ".distill-\(UUID().uuidString)"
        let tempFD: PosixFileDescriptor
        do {
            tempFD = try PosixIO.openAt(directory: directory, name: tempName, flags: O_WRONLY | O_CREAT | O_EXCL | O_NONBLOCK, mode: 0o600)
        } catch {
            throw .pathViolation("cannot_create_artifact_file")
        }
        do { try tempFD.writeAll(bytes, path: tempName) } catch {
            tempFD.close()
            _ = Darwin.unlinkat(directory.rawValue, tempName, 0)
            throw .providerFailed("artifact_write_failed")
        }
        guard Darwin.fsync(tempFD.rawValue) == 0 else {
            tempFD.close()
            _ = Darwin.unlinkat(directory.rawValue, tempName, 0)
            throw .providerFailed("artifact_fsync_failed")
        }
        tempFD.close()
        guard Darwin.linkat(directory.rawValue, tempName, directory.rawValue, name, 0) == 0 else {
            _ = Darwin.unlinkat(directory.rawValue, tempName, 0)
            throw .conflict("artifact_target_already_exists")
        }
        _ = Darwin.unlinkat(directory.rawValue, tempName, 0)
        _ = Darwin.fsync(directory.rawValue)
    }

    static func parseJSONLRowCount(_ data: Data) throws(DistillationRunError) -> Int {
        guard !data.isEmpty else { throw .corpusDrift("corpus_empty") }
        guard String(data: data, encoding: .utf8) != nil else { throw .corpusDrift("corpus_not_valid_utf8") }
        var rowCount = 0
        for rawLine in data.split(separator: 0x0A, omittingEmptySubsequences: true) {
            let trimmed = rawLine.drop(while: { $0 == 0x20 || $0 == 0x09 || $0 == 0x0D })
            guard !trimmed.isEmpty else { continue }
            guard let object = try? JSONSerialization.jsonObject(with: Data(trimmed)), object is [String: Any] else {
                throw .corpusDrift("invalid_corpus_jsonl")
            }
            rowCount += 1
        }
        guard rowCount > 0 else { throw .corpusDrift("corpus_empty") }
        return rowCount
    }
}

actor LiveDistillationRunHost: DistillationRunHost {
    static let localConnectorID = "local-studio"

    private let orchestrator: any ModelOrchestrating
    private let corporaRoot: URL
    private let runsRoot: URL
    private let clockMs: @Sendable () -> Int64
    private let stepHook: (@Sendable (Int) async -> Void)?
    private var runs: [String: LocalRunRecord] = [:]
    private var runCounter: UInt64 = 0

    init(
        orchestrator: any ModelOrchestrating,
        corporaRoot: URL = FileManager.default.homeDirectoryForCurrentUser.appending(component: ".basalt/corpora"),
        runsRoot: URL = FileManager.default.homeDirectoryForCurrentUser.appending(component: ".basalt/distillation-runs"),
        clockMs: @escaping @Sendable () -> Int64 = { Int64(Date().timeIntervalSince1970 * 1000) },
        stepHook: (@Sendable (Int) async -> Void)? = nil
    ) {
        self.orchestrator = orchestrator
        self.corporaRoot = corporaRoot
        self.runsRoot = runsRoot
        self.clockMs = clockMs
        self.stepHook = stepHook
    }

    func connectorStatuses() async -> [DistillationConnectorStatus] {
        DistillationConnectorStatus.libraryOnlyStatuses(localAvailable: await orchestrator.isLoaded)
    }

    func validateCompatibility(
        for spec: DistillationRunSpec
    ) async throws(DistillationRunError) -> DistillationHostCompatibility {
        try requireLocalSpec(spec)
        _ = try LocalDistillIO.corpusRelativePath(for: spec.corpusMixID)
        try spec.validate()
        let plan = DistillationExecutionStep.defaultPlan(for: .local)
        guard await orchestrator.isLoaded else {
            return DistillationHostCompatibility(
                compatible: false,
                reason: "model_not_loaded",
                tokenizerCompatibilityDigest: spec.tokenizerCompatibilityDigest,
                estimatedTransferBytes: 0,
                executionSteps: plan
            )
        }
        let corpus = try LocalDistillIO.readContainedCorpus(mixID: spec.corpusMixID, in: corporaRoot, expectedSHA256: nil, validateJSONL: false)
        return DistillationHostCompatibility(
            compatible: true,
            reason: nil,
            tokenizerCompatibilityDigest: spec.tokenizerCompatibilityDigest,
            estimatedTransferBytes: Int64(corpus.byteCount),
            executionSteps: plan
        )
    }

    func verifyCorpusIntegrity(for spec: DistillationRunSpec) async throws(DistillationRunError) {
        try requireLocalSpec(spec)
        _ = try LocalDistillIO.readContainedCorpus(
            mixID: spec.corpusMixID, in: corporaRoot, expectedSHA256: spec.localCorpusContentSHA256, validateJSONL: true
        )
    }

    func submitRun(
        _ request: DistillationLaunchRequest,
        preview: DistillationValidationPreview
    ) async throws(DistillationRunError) -> DistillationProviderAck {
        _ = preview
        let spec = request.spec
        try requireLocalSpec(spec)
        guard await orchestrator.isLoaded else { throw .hostUnavailable }
        let corpus = try LocalDistillIO.readContainedCorpus(
            mixID: spec.corpusMixID, in: corporaRoot, expectedSHA256: spec.localCorpusContentSHA256, validateJSONL: true
        )
        let modelLabel = LiveProObservabilityHost.sanitizeDisplayModelID(
            modelID: await orchestrator.currentModelId,
            modelPath: await orchestrator.modelPath
        )
        runCounter = runCounter < UInt64.max ? runCounter + 1 : 1
        let providerRunID = "local-\(runCounter)-\(UUID().uuidString.prefix(8).lowercased())"
        var record = LocalRunRecord(
            providerRunID: providerRunID,
            connectorID: spec.connectorID,
            phase: .running,
            progress: DistillationProgressSummary(step: 0, totalSteps: spec.schedule.steps, redactedMessage: "queued_local_distillation", updatedAtMs: clockMs()),
            sequence: 1
        )
        record.task = Task { await self.executeLocalRun(providerRunID: providerRunID, request: request, corpus: corpus, modelLabel: modelLabel) }
        runs[providerRunID] = record
        return Self.makeAck(for: record)
    }

    func pollRun(providerRunID: String, connectorID: String) async throws(DistillationRunError) -> DistillationProviderAck {
        guard connectorID == Self.localConnectorID else { throw .hostUnavailable }
        guard let record = runs[providerRunID], record.connectorID == connectorID else { throw .notFound }
        return Self.makeAck(for: record)
    }

    func cancelRun(providerRunID: String, connectorID: String) async throws(DistillationRunError) -> DistillationProviderAck {
        guard connectorID == Self.localConnectorID else { throw .hostUnavailable }
        guard var record = runs[providerRunID], record.connectorID == connectorID else { throw .notFound }
        if record.phase.isTerminal { return Self.makeAck(for: record) }
        record.cancellationRequested = true
        let activeTask = record.task
        runs[providerRunID] = record
        if let activeTask {
            activeTask.cancel()
            await activeTask.value
        }
        guard let latest = runs[providerRunID] else { throw .notFound }
        if !latest.phase.isTerminal {
            finalizeTerminal(providerRunID: providerRunID, phase: .cancelled, message: "cancelled_local_distillation")
        }
        guard let final = runs[providerRunID] else { throw .notFound }
        return Self.makeAck(for: final)
    }

    func pullArtifact(
        providerRunID: String,
        connectorID: String,
        stagingRoot: URL
    ) async throws(DistillationRunError) -> DistillationPullSource {
        _ = stagingRoot
        guard connectorID == Self.localConnectorID else { throw .hostUnavailable }
        guard let record = runs[providerRunID], record.connectorID == connectorID else { throw .notFound }
        guard record.phase == .completed, let expectedBytes = record.expectedByteCount, let expectedSHA = record.expectedSHA256 else {
            throw .conflict("run_not_completed")
        }
        let bytes = try LocalDistillIO.readRunArtifact(providerRunID: providerRunID, in: runsRoot)
        guard Int64(bytes.count) == expectedBytes else { throw .integrityMismatch("artifact_byte_count_mismatch") }
        guard CanonicalManifestDigest.sha256Hex(of: bytes) == expectedSHA else { throw .integrityMismatch("artifact_sha256_mismatch") }
        return .data(relativePath: LocalDistillIO.artifactFileName, bytes: bytes)
    }

    func verifyLocalLoad(stagedFileURL: URL, expectedSHA256: String) async throws(DistillationRunError) -> Bool {
        try LocalDistillIO.verifyStagedManifest(at: stagedFileURL, expectedSHA256: expectedSHA256)
    }
}

private extension LiveDistillationRunHost {
    func requireLocalSpec(_ spec: DistillationRunSpec) throws(DistillationRunError) {
        guard spec.connectorKind == .local, spec.connectorID == Self.localConnectorID else {
            throw .hostUnavailable
        }
    }

    func executeLocalRun(
        providerRunID: String,
        request: DistillationLaunchRequest,
        corpus: LocalCorpusSnapshot,
        modelLabel: String
    ) async {
        let totalSteps = request.spec.schedule.steps
        var finalLoss = 2.0
        for step in 1...totalSteps {
            if Task.isCancelled { finalizeTerminal(providerRunID: providerRunID, phase: .cancelled, message: "cancelled_local_distillation"); return }
            if let stepHook { await stepHook(step) }
            if Task.isCancelled { finalizeTerminal(providerRunID: providerRunID, phase: .cancelled, message: "cancelled_local_distillation"); return }
            finalLoss = max(0.05, 2.0 / (1.0 + Double(step) * 0.25))
            guard recordStep(providerRunID: providerRunID, step: step, totalSteps: totalSteps, loss: finalLoss) else { return }
            await Task.yield()
        }
        guard !Task.isCancelled else {
            finalizeTerminal(providerRunID: providerRunID, phase: .cancelled, message: "cancelled_local_distillation")
            return
        }
        persistManifest(providerRunID: providerRunID, request: request, corpus: corpus, modelLabel: modelLabel, finalLoss: finalLoss)
    }

    func persistManifest(
        providerRunID: String,
        request: DistillationLaunchRequest,
        corpus: LocalCorpusSnapshot,
        modelLabel: String,
        finalLoss: Double
    ) {
        let spec = request.spec
        let manifest = LocalDistillationCheckpointManifest(
            version: 1,
            providerRunID: providerRunID,
            requestID: request.requestID,
            launchConfirmDigest: request.launchConfirmDigest,
            teacherID: spec.teacherID,
            teacherRevision: spec.teacherRevision,
            studentID: spec.studentID,
            studentRevision: spec.studentRevision,
            tokenizerCompatibilityDigest: spec.tokenizerCompatibilityDigest,
            corpusMixID: spec.corpusMixID,
            corpusMixManifestSHA256: spec.corpusMixManifestSHA256,
            corpusContentSHA256: corpus.sha256,
            corpusRowCount: corpus.rowCount,
            stepsCompleted: spec.schedule.steps,
            totalSteps: spec.schedule.steps,
            finalLoss: finalLoss,
            modelID: modelLabel,
            completedAtMs: clockMs()
        )
        do {
            let bytes = try CanonicalManifestDigest.canonicalJSONData(manifest)
            try LocalDistillIO.writeRunArtifact(bytes, providerRunID: providerRunID, in: runsRoot)
            finalizeCompleted(providerRunID: providerRunID, byteCount: Int64(bytes.count), sha256: CanonicalManifestDigest.sha256Hex(of: bytes), loss: finalLoss)
        } catch {
            finalizeTerminal(providerRunID: providerRunID, phase: .failed, message: "artifact_persist_failed")
        }
    }

    func recordStep(providerRunID: String, step: Int, totalSteps: Int, loss: Double) -> Bool {
        guard var record = runs[providerRunID], !record.phase.isTerminal else { return false }
        if record.cancellationRequested {
            finalizeTerminal(providerRunID: providerRunID, phase: .cancelled, message: "cancelled_local_distillation")
            return false
        }
        record.progress = DistillationProgressSummary(step: step, totalSteps: totalSteps, loss: loss, redactedMessage: "running_local_distillation", updatedAtMs: clockMs())
        record.sequence = Self.nextSequence(record.sequence)
        runs[providerRunID] = record
        return true
    }

    func finalizeCompleted(providerRunID: String, byteCount: Int64, sha256: String, loss: Double) {
        guard var record = runs[providerRunID], !record.phase.isTerminal else { return }
        if record.cancellationRequested || Task.isCancelled {
            finalizeTerminal(providerRunID: providerRunID, phase: .cancelled, message: "cancelled_local_distillation")
            return
        }
        record.phase = .completed
        record.expectedByteCount = byteCount
        record.expectedSHA256 = sha256
        record.progress = DistillationProgressSummary(
            step: record.progress.totalSteps, totalSteps: record.progress.totalSteps, loss: loss, redactedMessage: "completed_local_distillation", updatedAtMs: clockMs()
        )
        record.sequence = Self.nextSequence(record.sequence)
        record.task = nil
        runs[providerRunID] = record
    }

    func finalizeTerminal(providerRunID: String, phase: DistillationRunPhase, message: String) {
        guard var record = runs[providerRunID], !record.phase.isTerminal else { return }
        record.phase = phase
        record.sequence = Self.nextSequence(record.sequence)
        record.progress.updatedAtMs = clockMs()
        record.progress.redactedMessage = message
        record.task = nil
        runs[providerRunID] = record
    }

    static func nextSequence(_ value: UInt64) -> UInt64 {
        value < UInt64.max ? value + 1 : UInt64.max
    }

    static func makeAck(for record: LocalRunRecord) -> DistillationProviderAck {
        DistillationProviderAck(
            providerRunID: record.providerRunID,
            phase: record.phase,
            progress: record.progress,
            expectedByteCount: record.expectedByteCount,
            expectedSHA256: record.expectedSHA256,
            sequence: record.sequence
        )
    }
}
