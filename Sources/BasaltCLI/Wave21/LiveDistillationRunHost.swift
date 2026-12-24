import BasaltCore
import Foundation

private struct LocalRunRecord: Sendable {
    let providerRunID: String
    let connectorID: String
    let epoch: UInt64
    var phase: DistillationRunPhase
    var progress: DistillationProgressSummary
    var sequence: UInt64
    var artifactURL: URL?
    var artifactName: String?
    var expectedByteCount: Int64?
    var expectedSHA256: String?
    var stagedRelativePath: String?
    var cancelled: Bool

    func ack() -> DistillationProviderAck {
        DistillationProviderAck(
            providerRunID: providerRunID,
            phase: phase,
            progress: progress,
            expectedByteCount: expectedByteCount,
            expectedSHA256: expectedSHA256,
            sequence: sequence
        )
    }

    mutating func advance(phase: DistillationRunPhase, progress: DistillationProgressSummary? = nil) {
        self.phase = phase
        if let progress {
            self.progress = progress
        }
        sequence = sequence < UInt64.max ? sequence + 1 : UInt64.max
    }
}

actor LiveDistillationRunHost: DistillationRunHost {
    static let localConnectorID = "local-studio"
    static let trainerUnavailableReason = "distillation_trainer_not_wired"
    static let maxTrackedRuns = 256

    private let orchestrator: any ModelOrchestrating
    private let corporaRoot: URL
    private let localExecutor: LocalDistillationExecutor?
    private let connectorsConfigURL: URL
    private let remoteProbe: RemoteConnectorProbe

    private var runs: [String: LocalRunRecord] = [:]
    private var runOrder: [String] = []
    private var runTasks: [String: Task<Void, Never>] = [:]
    private var cancellingTasks: [String: Task<Void, Never>] = [:]
    private var stagingRoots: [String: URL] = [:]
    private var epochCounter: UInt64 = 0

    init(
        orchestrator: any ModelOrchestrating,
        corporaRoot: URL = FileManager.default.homeDirectoryForCurrentUser.appending(component: ".basalt/corpora"),
        localExecutor: LocalDistillationExecutor? = nil,
        connectorsConfigURL: URL? = nil,
        remoteProbe: RemoteConnectorProbe? = nil
    ) {
        self.orchestrator = orchestrator
        self.corporaRoot = corporaRoot
        self.localExecutor = localExecutor
        self.connectorsConfigURL = connectorsConfigURL ?? RemoteConnectorLoader.defaultConfigURL(corporaRoot: corporaRoot)
        self.remoteProbe = remoteProbe ?? RemoteConnectorLoader.liveProbe
    }

    func connectorStatuses() async -> [DistillationConnectorStatus] {
        let modelLoaded = await orchestrator.isLoaded
        let localStatus = makeLocalStatus(modelLoaded: modelLoaded)
        let configured = RemoteConnectorLoader.load(from: connectorsConfigURL)
        let colabStatus = await makeRemoteStatus(
            connectorID: RemoteConnectorLoader.colabConnectorID,
            kind: .colab,
            resolved: configured[.colab]
        )
        let dilocoStatus = await makeRemoteStatus(
            connectorID: RemoteConnectorLoader.dilocoConnectorID,
            kind: .diloco,
            resolved: configured[.diloco]
        )
        return [localStatus, colabStatus, dilocoStatus]
    }

    func validateCompatibility(
        for spec: DistillationRunSpec
    ) async throws(DistillationRunError) -> DistillationHostCompatibility {
        if spec.connectorKind == .local {
            return try await validateLocalCompatibility(for: spec)
        }
        return try await validateRemoteCompatibility(for: spec)
    }

    func verifyCorpusIntegrity(for spec: DistillationRunSpec) async throws(DistillationRunError) {
        try await requireAvailableConnector(for: spec)
        _ = try LocalDistillIO.readContainedCorpusByteCount(
            mixID: spec.corpusMixID,
            in: corporaRoot,
            expectedSHA256: spec.localCorpusContentSHA256,
            validateJSONL: true
        )
    }
}

extension LiveDistillationRunHost {
    func submitRun(
        _ request: DistillationLaunchRequest,
        preview: DistillationValidationPreview
    ) async throws(DistillationRunError) -> DistillationProviderAck {
        guard request.spec.connectorKind == .local,
              request.spec.connectorID == Self.localConnectorID,
              let executor = localExecutor else {
            throw .hostUnavailable
        }
        let digest = try request.validate()
        guard preview.launchConfirmDigest == digest else {
            throw .confirmationRequired("launch_confirm_digest_mismatch")
        }
        guard await orchestrator.isLoaded else {
            throw .hostUnavailable
        }
        guard !Task.isCancelled else {
            throw .conflict("submit_cancelled")
        }
        _ = try LocalDistillIO.readContainedCorpusByteCount(
            mixID: request.spec.corpusMixID,
            in: corporaRoot,
            expectedSHA256: request.spec.localCorpusContentSHA256,
            validateJSONL: true
        )
        pruneTerminalRunsIfNeeded()
        guard runs.count < Self.maxTrackedRuns else {
            throw .conflict("max_concurrent_runs_reached")
        }
        let epoch = nextEpoch()
        let providerRunID = "local-\(epoch)"
        let initialProgress = DistillationProgressSummary(
            step: 0,
            totalSteps: request.spec.schedule.steps,
            updatedAtMs: Self.nowMs()
        )
        let record = LocalRunRecord(
            providerRunID: providerRunID,
            connectorID: Self.localConnectorID,
            epoch: epoch,
            phase: .running,
            progress: initialProgress,
            sequence: 1,
            cancelled: false
        )
        runs[providerRunID] = record
        runOrder.append(providerRunID)
        runTasks[providerRunID] = spawnRunTask(
            providerRunID: providerRunID,
            epoch: epoch,
            request: request,
            preview: preview,
            executor: executor
        )
        return record.ack()
    }

    func pollRun(
        providerRunID: String,
        connectorID: String
    ) async throws(DistillationRunError) -> DistillationProviderAck {
        try requireLocalExecutor(connectorID: connectorID)
        guard let record = runs[providerRunID] else { throw .notFound }
        return record.ack()
    }

    func cancelRun(
        providerRunID: String,
        connectorID: String
    ) async throws(DistillationRunError) -> DistillationProviderAck {
        try requireLocalExecutor(connectorID: connectorID)
        guard var record = runs[providerRunID] else { throw .notFound }
        if let activeTeardown = cancellingTasks[providerRunID] {
            await withTaskCancellationShield { await activeTeardown.value }
            return runs[providerRunID]?.ack() ?? record.ack()
        }
        if record.phase.isTerminal {
            return record.ack()
        }
        record.cancelled = true
        var progress = record.progress
        progress.redactedMessage = "cancelled"
        progress.updatedAtMs = Self.nowMs()
        record.advance(phase: .cancelled, progress: progress)
        runs[providerRunID] = record
        if let task = runTasks.removeValue(forKey: providerRunID) {
            cancellingTasks[providerRunID] = task
            await withTaskCancellationShield {
                task.cancel()
                await task.value
            }
            cancellingTasks.removeValue(forKey: providerRunID)
        }
        return runs[providerRunID]?.ack() ?? record.ack()
    }
}

extension LiveDistillationRunHost {
    func pullArtifact(
        providerRunID: String,
        connectorID: String,
        stagingRoot: URL
    ) async throws(DistillationRunError) -> DistillationPullSource {
        try requireLocalExecutor(connectorID: connectorID)
        guard let record = runs[providerRunID] else { throw .notFound }
        guard record.phase == .completed,
              let artifactURL = record.artifactURL,
              let expectedBytes = record.expectedByteCount,
              let expectedSHA = record.expectedSHA256,
              expectedBytes > 0,
              DistillationEndpointRedactor.isHexSHA256(expectedSHA) else {
            throw .conflict("run_not_completed")
        }
        if let existingRel = record.stagedRelativePath {
            let existing = try LocalDistillIO.readContainedFile(
                relativePath: existingRel,
                in: stagingRoot,
                maxBytes: DistillationArtifactStager.maxArtifactBytes,
                rootErrorReason: "staging_root_unavailable_or_symlink"
            )
            guard Int64(existing.count) == expectedBytes,
                  CanonicalManifestDigest.sha256Hex(of: existing) == expectedSHA else {
                throw .integrityMismatch("staged_artifact_drift")
            }
            return .file(relativePath: existingRel)
        }
        let leaf = try LocalDistillIO.safeArtifactLeafName(record.artifactName ?? artifactURL.lastPathComponent)
        let bytes = try LocalDistillIO.readRegularFileNoFollow(
            at: artifactURL,
            maxBytes: DistillationArtifactStager.maxArtifactBytes
        )
        guard Int64(bytes.count) == expectedBytes else {
            throw .integrityMismatch("byte_count_mismatch")
        }
        guard CanonicalManifestDigest.sha256Hex(of: bytes) == expectedSHA else {
            throw .integrityMismatch("sha256_mismatch")
        }
        let staged = try DistillationArtifactStager.verifyAndStage(
            source: .data(relativePath: leaf, bytes: bytes),
            in: stagingRoot,
            expectedByteCount: expectedBytes,
            expectedSHA256: expectedSHA,
            isolationPrefix: "host-pull/\(providerRunID)"
        )
        runs[providerRunID]?.stagedRelativePath = staged.relativePath
        stagingRoots[providerRunID] = stagingRoot.standardizedFileURL
        return .file(relativePath: staged.relativePath)
    }

    func verifyLocalLoad(stagedFileURL: URL, expectedSHA256: String) async throws(DistillationRunError) -> Bool {
        guard DistillationEndpointRedactor.isHexSHA256(expectedSHA256) else { return false }
        let target = stagedFileURL.standardizedFileURL
        guard let matched = runs.values.first(where: { record in
            guard let root = stagingRoots[record.providerRunID],
                  let rel = record.stagedRelativePath,
                  record.expectedSHA256 == expectedSHA256 else { return false }
            let expectedURL = root.appending(path: rel).standardizedFileURL
            if expectedURL == target {
                return true
            }
            let runsPrefix = root.appending(path: "runs").standardizedFileURL.path + "/"
            return target.path.hasPrefix(runsPrefix) && target.lastPathComponent == expectedURL.lastPathComponent
        }) else {
            return false
        }
        guard let data = try? LocalDistillIO.readRegularFileNoFollow(
            at: target,
            maxBytes: DistillationArtifactStager.maxArtifactBytes
        ), !data.isEmpty else {
            return false
        }
        guard CanonicalManifestDigest.sha256Hex(of: data) == expectedSHA256 else {
            return false
        }
        return LocalDistillIO.verifyPayloadFormat(
            data: data,
            fileExtension: target.pathExtension,
            expectedRunID: matched.providerRunID
        )
    }
}

private extension LiveDistillationRunHost {
    func makeLocalStatus(modelLoaded: Bool) -> DistillationConnectorStatus {
        guard localExecutor != nil else {
            return DistillationConnectorStatus(
                connectorID: Self.localConnectorID,
                kind: .local,
                available: false,
                unavailableReason: Self.trainerUnavailableReason,
                redactedEndpoint: "local"
            )
        }
        return DistillationConnectorStatus(
            connectorID: Self.localConnectorID,
            kind: .local,
            available: modelLoaded,
            unavailableReason: modelLoaded ? nil : "model_not_loaded",
            redactedEndpoint: "local"
        )
    }

    func makeRemoteStatus(
        connectorID: String,
        kind: DistillationConnectorKind,
        resolved: ResolvedRemoteConnector?
    ) async -> DistillationConnectorStatus {
        guard let resolved else {
            return DistillationConnectorStatus(
                connectorID: connectorID,
                kind: kind,
                available: false,
                unavailableReason: RemoteConnectorLoader.remoteUnavailableReason,
                redactedEndpoint: nil
            )
        }
        let reachable = await remoteProbe(kind, resolved.endpointURL)
        return DistillationConnectorStatus(
            connectorID: resolved.connectorID,
            kind: kind,
            available: reachable,
            unavailableReason: reachable ? nil : RemoteConnectorLoader.remoteUnavailableReason,
            redactedEndpoint: resolved.redactedEndpoint
        )
    }

    func validateLocalCompatibility(
        for spec: DistillationRunSpec
    ) async throws(DistillationRunError) -> DistillationHostCompatibility {
        guard spec.connectorID == Self.localConnectorID else { throw .hostUnavailable }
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
        let byteCount = try LocalDistillIO.readContainedCorpusByteCount(
            mixID: spec.corpusMixID,
            in: corporaRoot,
            expectedSHA256: nil,
            validateJSONL: false
        )
        let ready = localExecutor != nil
        return DistillationHostCompatibility(
            compatible: ready,
            reason: ready ? nil : Self.trainerUnavailableReason,
            tokenizerCompatibilityDigest: spec.tokenizerCompatibilityDigest,
            estimatedTransferBytes: Int64(byteCount),
            executionSteps: plan
        )
    }

    func validateRemoteCompatibility(
        for spec: DistillationRunSpec
    ) async throws(DistillationRunError) -> DistillationHostCompatibility {
        let resolved = try await requireAvailableRemote(for: spec)
        _ = try LocalDistillIO.corpusRelativePath(for: spec.corpusMixID)
        try spec.validate()
        let plan = DistillationExecutionStep.defaultPlan(for: spec.connectorKind)
        guard DistillationEndpointRedactor.redact(spec.destinationEndpoint) == resolved.redactedEndpoint else {
            return DistillationHostCompatibility(
                compatible: false,
                reason: "remote_endpoint_mismatch",
                tokenizerCompatibilityDigest: spec.tokenizerCompatibilityDigest,
                estimatedTransferBytes: 0,
                executionSteps: plan
            )
        }
        let byteCount = try LocalDistillIO.readContainedCorpusByteCount(
            mixID: spec.corpusMixID,
            in: corporaRoot,
            expectedSHA256: nil,
            validateJSONL: false
        )
        return DistillationHostCompatibility(
            compatible: true,
            reason: nil,
            tokenizerCompatibilityDigest: spec.tokenizerCompatibilityDigest,
            estimatedTransferBytes: Int64(byteCount),
            executionSteps: plan
        )
    }

    func requireLocalExecutor(connectorID: String) throws(DistillationRunError) {
        guard connectorID == Self.localConnectorID, localExecutor != nil else {
            throw .hostUnavailable
        }
    }

    func requireAvailableConnector(for spec: DistillationRunSpec) async throws(DistillationRunError) {
        if spec.connectorKind == .local {
            guard spec.connectorID == Self.localConnectorID else { throw .hostUnavailable }
            return
        }
        _ = try await requireAvailableRemote(for: spec)
    }

    func requireAvailableRemote(for spec: DistillationRunSpec) async throws(DistillationRunError) -> ResolvedRemoteConnector {
        let configured = RemoteConnectorLoader.load(from: connectorsConfigURL)
        guard let resolved = configured[spec.connectorKind],
              resolved.connectorID == spec.connectorID,
              await remoteProbe(spec.connectorKind, resolved.endpointURL) else {
            throw .hostUnavailable
        }
        return resolved
    }
}

private extension LiveDistillationRunHost {
    func spawnRunTask(
        providerRunID: String,
        epoch: UInt64,
        request: DistillationLaunchRequest,
        preview: DistillationValidationPreview,
        executor: @escaping LocalDistillationExecutor
    ) -> Task<Void, Never> {
        Task { [weak self] in
            do throws(DistillationRunError) {
                let result = try await executor(request, preview) { [weak self] summary in
                    await self?.recordProgress(providerRunID: providerRunID, epoch: epoch, summary: summary)
                }
                if Task.isCancelled {
                    await self?.finishCancelled(providerRunID: providerRunID, epoch: epoch)
                    return
                }
                await self?.finishSuccess(providerRunID: providerRunID, epoch: epoch, result: result)
            } catch {
                if Task.isCancelled {
                    await self?.finishCancelled(providerRunID: providerRunID, epoch: epoch)
                    return
                }
                await self?.finishFailure(providerRunID: providerRunID, epoch: epoch, errorCode: error.errorCode)
            }
        }
    }

    func recordProgress(providerRunID: String, epoch: UInt64, summary: DistillationProgressSummary) {
        guard var record = runs[providerRunID], record.epoch == epoch, !record.cancelled, !record.phase.isTerminal else {
            return
        }
        var updated = summary
        updated.step = max(record.progress.step, min(summary.step, record.progress.totalSteps))
        updated.totalSteps = record.progress.totalSteps
        updated.updatedAtMs = summary.updatedAtMs > 0 ? summary.updatedAtMs : Self.nowMs()
        record.advance(phase: .running, progress: updated)
        runs[providerRunID] = record
    }

    func finishSuccess(providerRunID: String, epoch: UInt64, result: LocalDistillationRunResult) {
        guard var record = runs[providerRunID], record.epoch == epoch else { return }
        runTasks.removeValue(forKey: providerRunID)
        guard !record.cancelled, !record.phase.isTerminal else { return }
        guard result.totalSteps >= 1, result.stepsCompleted >= 1, result.stepsCompleted <= result.totalSteps,
              result.finalLoss?.isFinite ?? true,
              let leaf = try? LocalDistillIO.safeArtifactLeafName(result.artifactFileName ?? result.artifactFileURL.lastPathComponent),
              let bytes = try? LocalDistillIO.readRegularFileNoFollow(
                  at: result.artifactFileURL,
                  maxBytes: DistillationArtifactStager.maxArtifactBytes
              ),
              !bytes.isEmpty,
              LocalDistillIO.verifyPayloadFormat(data: bytes, fileExtension: URL(fileURLWithPath: leaf).pathExtension) else {
            finishFailure(providerRunID: providerRunID, epoch: epoch, errorCode: "artifact_validation_failed")
            return
        }
        record.artifactURL = result.artifactFileURL
        record.artifactName = leaf
        record.expectedByteCount = Int64(bytes.count)
        record.expectedSHA256 = CanonicalManifestDigest.sha256Hex(of: bytes)
        let summary = DistillationProgressSummary(
            step: result.stepsCompleted,
            totalSteps: result.totalSteps,
            loss: result.finalLoss,
            redactedMessage: result.message,
            updatedAtMs: Self.nowMs()
        )
        record.advance(phase: .completed, progress: summary)
        runs[providerRunID] = record
    }

    func finishCancelled(providerRunID: String, epoch: UInt64) {
        guard var record = runs[providerRunID], record.epoch == epoch else { return }
        runTasks.removeValue(forKey: providerRunID)
        guard !record.phase.isTerminal else { return }
        record.cancelled = true
        var progress = record.progress
        progress.redactedMessage = "cancelled"
        progress.updatedAtMs = Self.nowMs()
        record.advance(phase: .cancelled, progress: progress)
        runs[providerRunID] = record
    }

    func finishFailure(providerRunID: String, epoch: UInt64, errorCode: String) {
        guard var record = runs[providerRunID], record.epoch == epoch else { return }
        runTasks.removeValue(forKey: providerRunID)
        guard !record.cancelled, !record.phase.isTerminal else { return }
        var progress = record.progress
        progress.redactedMessage = errorCode
        progress.updatedAtMs = Self.nowMs()
        record.advance(phase: .failed, progress: progress)
        runs[providerRunID] = record
    }

    func pruneTerminalRunsIfNeeded() {
        guard runs.count >= Self.maxTrackedRuns else { return }
        var remaining: [String] = []
        remaining.reserveCapacity(runOrder.count)
        for id in runOrder {
            if runs.count >= Self.maxTrackedRuns,
               runs[id]?.phase.isTerminal == true,
               cancellingTasks[id] == nil {
                runs.removeValue(forKey: id)
                runTasks.removeValue(forKey: id)
                stagingRoots.removeValue(forKey: id)
            } else {
                remaining.append(id)
            }
        }
        runOrder = remaining
    }

    func nextEpoch() -> UInt64 {
        epochCounter += 1
        return epochCounter
    }

    static func nowMs() -> Int64 {
        Int64(Date().timeIntervalSince1970 * 1000)
    }
}
