import BasaltCore
import Darwin
import Foundation

enum LiveLocalDistillationExecutor {
    private static let maxLocalIterations = 10_000
    private static let maxLocalBatchSize = 64
    private static let minCorpusRows = 2
    private static let maxCorpusRows = 50_000
    private static let runsContainerName = "local-exec"
    private static let snapshotFileName = "corpus.jsonl"
    private static let adapterFileName = "adapters.safetensors"
    private static let manifestFileName = "manifest.json"
    private static let stepMessage = "local_adapter_training_step"
    private static let completeMessage = "local_adapter_training_complete"
    private static let dirFlags = O_RDONLY | O_DIRECTORY | O_NONBLOCK

    static func make(
        orchestrator: any ModelOrchestrating,
        corporaRoot: URL,
        stagingRoot: URL
    ) -> LocalDistillationExecutor {
        { request, preview, onProgress async throws(DistillationRunError) -> LocalDistillationRunResult in
            try await execute(
                request: request,
                preview: preview,
                context: ExecutionContext(
                    orchestrator: orchestrator,
                    corporaRoot: corporaRoot,
                    stagingRoot: stagingRoot
                ),
                onProgress: onProgress
            )
        }
    }
}

private struct ExecutionContext: Sendable {
    let orchestrator: any ModelOrchestrating
    let corporaRoot: URL
    let stagingRoot: URL
}

private struct RunStagingArea: Sendable {
    let runLeaf: String
    let snapshotURL: URL
    let adapterDirURL: URL
    let adapterRelativePath: String

    init(stagingRoot: URL, runLeaf: String) {
        self.runLeaf = runLeaf
        let base = "local-exec/\(runLeaf)"
        self.snapshotURL = stagingRoot.appending(path: "\(base)/corpus.jsonl")
        self.adapterDirURL = stagingRoot.appending(path: "\(base)/adapter")
        self.adapterRelativePath = "\(base)/adapter/adapters.safetensors"
    }

    func adapterURL(in stagingRoot: URL) -> URL {
        stagingRoot.appending(path: adapterRelativePath)
    }
}

private struct VerifiedRunOutput: Sendable {
    let report: CorpusTrainReport
    let observedSteps: Int
}

private actor ObservedStepTracker {
    private var highestStep = 0

    func record(_ step: Int) {
        if step > highestStep {
            highestStep = step
        }
    }

    func highest() -> Int {
        highestStep
    }
}

private extension LiveLocalDistillationExecutor {
    static func execute(
        request: DistillationLaunchRequest,
        preview: DistillationValidationPreview,
        context: ExecutionContext,
        onProgress: @escaping LocalDistillationProgressHandler
    ) async throws(DistillationRunError) -> LocalDistillationRunResult {
        try checkNotCancelled()
        try validateLaunch(request: request, preview: preview)
        let binding = await context.orchestrator.activeModelBinding()
        guard binding.modelId == request.spec.studentID else { throw .incompatibleRecipe("loaded_student_model_mismatch") }
        let (corpusBytes, rowCount) = try loadValidatedCorpus(spec: request.spec, in: context.corporaRoot)
        try checkNotCancelled()
        let area = try prepareStagingArea(
            requestID: request.requestID,
            corpusBytes: corpusBytes,
            in: context.stagingRoot
        )
        var committed = false
        defer {
            removeSnapshot(stagingRoot: context.stagingRoot, runLeaf: area.runLeaf)
            if !committed {
                removeRunDirectory(stagingRoot: context.stagingRoot, runLeaf: area.runLeaf)
            }
        }
        let corpusRequest = makeCorpusRequest(
            snapshotURL: area.snapshotURL,
            adapterDirURL: area.adapterDirURL,
            rowCount: rowCount,
            schedule: request.spec.schedule
        )
        let output = try await runTraining(
            orchestrator: context.orchestrator,
            expectedBinding: binding,
            corpusRequest: corpusRequest,
            totalSteps: request.spec.schedule.steps,
            onProgress: onProgress
        )
        try checkNotCancelled()
        guard await context.orchestrator.activeModelBinding() == binding else { throw .conflict("loaded_student_model_changed") }
        let stepsCompleted = try validateReport(
            output.report,
            observedSteps: output.observedSteps,
            expectedAdapterDir: area.adapterDirURL,
            totalSteps: request.spec.schedule.steps
        )
        let weightsData = try readVerifiedWeights(area: area, in: context.stagingRoot)
        try writeManifest(
            requestID: request.requestID,
            runLeaf: area.runLeaf,
            weightsData: weightsData,
            stepsCompleted: stepsCompleted,
            totalSteps: request.spec.schedule.steps,
            in: context.stagingRoot
        )
        try checkNotCancelled()
        committed = true
        return LocalDistillationRunResult(
            artifactFileURL: area.adapterURL(in: context.stagingRoot),
            artifactFileName: adapterFileName,
            finalLoss: output.report.losses.last.map(Double.init),
            stepsCompleted: stepsCompleted,
            totalSteps: request.spec.schedule.steps,
            message: completeMessage
        )
    }

    static func validateLaunch(
        request: DistillationLaunchRequest,
        preview: DistillationValidationPreview
    ) throws(DistillationRunError) {
        guard request.spec.connectorKind == .local,
              request.spec.connectorID == LiveDistillationRunHost.localConnectorID else {
            throw .hostUnavailable
        }
        let digest = try request.validate()
        guard preview.launchConfirmDigest == digest else {
            throw .confirmationRequired("launch_confirm_digest_mismatch")
        }
        let schedule = request.spec.schedule
        guard schedule.steps >= 1, schedule.steps <= maxLocalIterations else {
            throw .incompatibleRecipe("steps_out_of_range")
        }
        guard (1 ... maxLocalBatchSize).contains(schedule.batchSize) else {
            throw .incompatibleRecipe("batch_size_unsupported_locally")
        }
        guard schedule.dilocoInnerSteps == nil else {
            throw .incompatibleRecipe("diloco_unsupported_locally")
        }
        guard request.spec.teacherID == request.spec.studentID,
              request.spec.teacherRevision == request.spec.studentRevision else {
            throw .incompatibleRecipe("teacher_student_distill_unsupported_locally")
        }
    }

    static func loadValidatedCorpus(
        spec: DistillationRunSpec,
        in corporaRoot: URL
    ) throws(DistillationRunError) -> (Data, Int) {
        let filename = try LocalDistillIO.corpusRelativePath(for: spec.corpusMixID)
        let data = try LocalDistillIO.readContainedFile(
            relativePath: filename,
            in: corporaRoot,
            maxBytes: LocalDistillIO.maxCorpusBytes,
            rootErrorReason: "corpus_root_unavailable_or_symlink"
        )
        let actualSHA = CanonicalManifestDigest.sha256Hex(of: data)
        if let expectedSHA = spec.localCorpusContentSHA256, actualSHA != expectedSHA {
            throw .corpusDrift("local_corpus_file_sha256_drift")
        }
        try LocalDistillIO.validateJSONLRows(data)
        try checkNotCancelled()
        let rowCount = try countJSONLRows(data)
        guard rowCount >= minCorpusRows else { throw .corpusDrift("corpus_insufficient_rows") }
        guard rowCount <= maxCorpusRows else { throw .corpusDrift("corpus_too_many_rows") }
        return (data, rowCount)
    }

    static func countJSONLRows(_ data: Data) throws(DistillationRunError) -> Int {
        var rows = 0
        for rawLine in data.split(separator: 0x0A, omittingEmptySubsequences: true) {
            try checkNotCancelled()
            let trimmed = rawLine.drop { $0 == 0x20 || $0 == 0x09 || $0 == 0x0D }
            if !trimmed.isEmpty {
                rows += 1
            }
        }
        return rows
    }

    static func makeCorpusRequest(
        snapshotURL: URL,
        adapterDirURL: URL,
        rowCount: Int,
        schedule: DistillationSchedule
    ) -> CorpusTrainRequest {
        var source = CorpusSourceSpec(
            source: snapshotURL.path,
            maxRows: min(max(rowCount, minCorpusRows), maxCorpusRows),
            includeReasoning: true
        )
        source.seed = 42
        var request = CorpusTrainRequest(corpus: source)
        request.iterations = schedule.steps
        request.batchSize = schedule.batchSize
        request.learningRate = Float(schedule.learningRate)
        request.checkpointEvery = 0
        request.resume = false
        request.applyOverlay = false
        request.output = adapterDirURL.path
        return request
    }
}

private extension LiveLocalDistillationExecutor {
    static func runTraining(
        orchestrator: any ModelOrchestrating,
        expectedBinding: ModelBindingSnapshot,
        corpusRequest: CorpusTrainRequest,
        totalSteps: Int,
        onProgress: @escaping LocalDistillationProgressHandler
    ) async throws(DistillationRunError) -> VerifiedRunOutput {
        let tracker = ObservedStepTracker()
        do throws(BasaltError) {
            return try await orchestrator.preemptibly(expectedBinding: expectedBinding) { lab, lease throws(BasaltError) in
                let observedLease = lease.reporting { step, loss in
                    guard !Task.isCancelled else { return }
                    let clamped = max(0, min(step, totalSteps))
                    await tracker.record(clamped)
                    await onProgress(
                        DistillationProgressSummary(
                            step: clamped,
                            totalSteps: totalSteps,
                            loss: loss.isFinite ? loss : nil,
                            redactedMessage: stepMessage,
                            updatedAtMs: nowMs()
                        )
                    )
                }
                let report = try await lab.trainCorpus(corpusRequest, lease: observedLease)
                let observed = await tracker.highest()
                return VerifiedRunOutput(report: report, observedSteps: observed)
            }
        } catch {
            throw mapBasaltError(error)
        }
    }

    static func validateReport(
        _ report: CorpusTrainReport,
        observedSteps: Int,
        expectedAdapterDir: URL,
        totalSteps: Int
    ) throws(DistillationRunError) -> Int {
        guard let returnedDir = report.adapterDirectory, !returnedDir.isEmpty else {
            throw .providerFailed("missing_adapter_artifact")
        }
        guard returnedDir == expectedAdapterDir.path
            || returnedDir == expectedAdapterDir.standardizedFileURL.path else {
            throw .pathViolation("unexpected_adapter_directory")
        }
        guard report.keptRows >= 1 else {
            throw .providerFailed("local_training_no_kept_rows")
        }
        guard !report.losses.isEmpty, report.losses.allSatisfy(\.isFinite) else {
            throw .providerFailed("local_training_invalid_loss")
        }
        if let before = report.nllBefore, !before.isFinite {
            throw .providerFailed("local_training_invalid_loss")
        }
        if let after = report.nllAfter, !after.isFinite {
            throw .providerFailed("local_training_invalid_loss")
        }
        return try resolvedStepsCompleted(
            report: report,
            observedSteps: observedSteps,
            totalSteps: totalSteps
        )
    }

    static func resolvedStepsCompleted(
        report: CorpusTrainReport,
        observedSteps: Int,
        totalSteps: Int
    ) throws(DistillationRunError) -> Int {
        if let provenanceSteps = report.provenance?.iterations {
            guard provenanceSteps >= 1, provenanceSteps <= totalSteps else {
                throw .providerFailed("local_training_incomplete")
            }
            return provenanceSteps
        }
        if observedSteps >= 1 {
            return min(observedSteps, totalSteps)
        }
        return min(report.losses.count, totalSteps)
    }

    static func readVerifiedWeights(
        area: RunStagingArea,
        in stagingRoot: URL
    ) throws(DistillationRunError) -> Data {
        let data = try LocalDistillIO.readContainedFile(
            relativePath: area.adapterRelativePath,
            in: stagingRoot,
            maxBytes: DistillationArtifactStager.maxArtifactBytes,
            rootErrorReason: "staging_root_unavailable_or_symlink"
        )
        guard !data.isEmpty,
              LocalDistillIO.verifyPayloadFormat(data: data, fileExtension: "safetensors") else {
            throw .integrityMismatch("invalid_adapter_safetensors")
        }
        return data
    }

    static func mapBasaltError(_ error: BasaltError) -> DistillationRunError {
        if Task.isCancelled {
            return .conflict("cancelled")
        }
        switch error {
        case .modelNotLoaded:
            return .hostUnavailable
        case .modelSwitching:
            return .conflict("loaded_student_model_changed")
        case .serverBusy:
            return .conflict("server_busy")
        case .invalidRequestStructure:
            return .incompatibleRecipe("local_training_request_rejected")
        case .inferenceError(let detail) where detail == "Cancelled":
            return .conflict("cancelled")
        default:
            return .providerFailed("local_training_failed")
        }
    }

    static func checkNotCancelled() throws(DistillationRunError) {
        if Task.isCancelled {
            throw .conflict("cancelled")
        }
    }

    static func nowMs() -> Int64 {
        Int64(Date().timeIntervalSince1970 * 1000)
    }
}

private extension LiveLocalDistillationExecutor {
    static func prepareStagingArea(
        requestID: String,
        corpusBytes: Data,
        in stagingRoot: URL
    ) throws(DistillationRunError) -> RunStagingArea {
        let rootFD = try openStagingRoot(stagingRoot)
        let containerFD = try openOrCreateSubdir(parent: rootFD, name: runsContainerName)
        let runLeaf = "\(requestID)-\(UUID().uuidString)"
        _ = try DistillationArtifactStager.validateRelativePath("\(runsContainerName)/\(runLeaf)/\(snapshotFileName)")
        let runFD = try createExclusiveSubdir(parent: containerFD, name: runLeaf)
        do {
            try writeNewRegularFile(in: runFD, name: snapshotFileName, data: corpusBytes)
        } catch let failure {
            _ = Darwin.unlinkat(containerFD.rawValue, runLeaf, AT_REMOVEDIR)
            throw failure
        }
        return RunStagingArea(stagingRoot: stagingRoot, runLeaf: runLeaf)
    }

    static func writeManifest(
        requestID: String,
        runLeaf: String,
        weightsData: Data,
        stepsCompleted: Int,
        totalSteps: Int,
        in stagingRoot: URL
    ) throws(DistillationRunError) {
        let manifest = DistillationCheckpointManifest(
            version: DistillationCheckpointManifest.expectedVersion,
            format: DistillationCheckpointManifest.expectedFormat,
            runID: requestID,
            weightsSHA256: CanonicalManifestDigest.sha256Hex(of: weightsData),
            byteCount: Int64(weightsData.count),
            stepsCompleted: stepsCompleted,
            totalSteps: totalSteps
        )
        guard manifest.isValid else {
            throw .integrityMismatch("invalid_checkpoint_manifest")
        }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let payload: Data
        do {
            payload = try encoder.encode(manifest)
        } catch {
            throw .integrityMismatch("invalid_checkpoint_manifest")
        }
        let rootFD = try openStagingRoot(stagingRoot)
        let containerFD = try openExistingSubdir(parent: rootFD, name: runsContainerName)
        let runFD = try openExistingSubdir(parent: containerFD, name: runLeaf)
        try writeNewRegularFile(in: runFD, name: manifestFileName, data: payload)
    }

    static func removeSnapshot(stagingRoot: URL, runLeaf: String) {
        guard let rootFD = try? openStagingRoot(stagingRoot),
              let containerFD = try? openExistingSubdir(parent: rootFD, name: runsContainerName),
              let runFD = try? openExistingSubdir(parent: containerFD, name: runLeaf) else {
            return
        }
        _ = Darwin.unlinkat(runFD.rawValue, snapshotFileName, 0)
    }

    static func removeRunDirectory(stagingRoot: URL, runLeaf: String) {
        let dirURL = stagingRoot.appending(path: "\(runsContainerName)/\(runLeaf)")
        try? FileManager.default.removeItem(at: dirURL)
    }

    static func openStagingRoot(_ root: URL) throws(DistillationRunError) -> PosixFileDescriptor {
        guard root.isFileURL, !root.path.utf8.contains(0), !root.pathComponents.contains("..") else {
            throw .pathViolation("staging_root_unavailable_or_symlink")
        }
        var statBuf = stat()
        if Darwin.lstat(root.path, &statBuf) != 0, errno == ENOENT {
            try? FileManager.default.createDirectory(at: root, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        }
        let fd = Darwin.open(root.path, O_RDONLY | O_DIRECTORY | O_NONBLOCK | O_CLOEXEC | O_NOFOLLOW)
        guard fd >= 0 else {
            throw .pathViolation("staging_root_unavailable_or_symlink")
        }
        return PosixFileDescriptor(rawValue: fd)
    }

    static func openOrCreateSubdir(
        parent: borrowing PosixFileDescriptor,
        name: String
    ) throws(DistillationRunError) -> PosixFileDescriptor {
        if Darwin.mkdirat(parent.rawValue, name, 0o700) != 0, errno != EEXIST {
            throw .pathViolation("cannot_create_staging_subdir")
        }
        return try openExistingSubdir(parent: parent, name: name)
    }

    static func createExclusiveSubdir(
        parent: borrowing PosixFileDescriptor,
        name: String
    ) throws(DistillationRunError) -> PosixFileDescriptor {
        guard Darwin.mkdirat(parent.rawValue, name, 0o700) == 0 else {
            throw .pathViolation("cannot_create_run_staging_dir")
        }
        return try openExistingSubdir(parent: parent, name: name)
    }

    static func openExistingSubdir(
        parent: borrowing PosixFileDescriptor,
        name: String
    ) throws(DistillationRunError) -> PosixFileDescriptor {
        do {
            return try PosixIO.openAt(directory: parent, name: name, flags: dirFlags)
        } catch {
            throw .pathViolation("staging_root_unavailable_or_symlink")
        }
    }

    static func writeNewRegularFile(
        in dir: borrowing PosixFileDescriptor,
        name: String,
        data: Data
    ) throws(DistillationRunError) {
        let fd: PosixFileDescriptor
        do {
            fd = try PosixIO.openAt(
                directory: dir,
                name: name,
                flags: O_WRONLY | O_CREAT | O_EXCL | O_NONBLOCK,
                mode: 0o600
            )
        } catch {
            throw .pathViolation("cannot_create_staging_file")
        }
        do {
            try fd.writeAll(data, path: name)
        } catch {
            fd.close()
            _ = Darwin.unlinkat(dir.rawValue, name, 0)
            throw .integrityMismatch("staging_write_failed")
        }
        guard Darwin.fsync(fd.rawValue) == 0 else {
            fd.close()
            _ = Darwin.unlinkat(dir.rawValue, name, 0)
            throw .integrityMismatch("staging_fsync_failed")
        }
        fd.close()
    }
}
