import Foundation

public struct DistillationHostCompatibility: Sendable, Codable, Equatable {
    public var compatible: Bool
    public var reason: String?
    public var tokenizerCompatibilityDigest: String
    public var estimatedTransferBytes: Int64
    public var executionSteps: [DistillationExecutionStep]

    public init(
        compatible: Bool,
        reason: String? = nil,
        tokenizerCompatibilityDigest: String,
        estimatedTransferBytes: Int64,
        executionSteps: [DistillationExecutionStep] = []
    ) {
        self.compatible = compatible
        self.reason = reason
        self.tokenizerCompatibilityDigest = tokenizerCompatibilityDigest
        self.estimatedTransferBytes = estimatedTransferBytes
        self.executionSteps = executionSteps
    }
}

public struct DistillationProviderAck: Sendable, Codable, Equatable {
    public var providerRunID: String
    public var phase: DistillationRunPhase
    public var progress: DistillationProgressSummary?
    public var expectedByteCount: Int64?
    public var expectedSHA256: String?
    public var sequence: UInt64?

    public init(
        providerRunID: String,
        phase: DistillationRunPhase,
        progress: DistillationProgressSummary? = nil,
        expectedByteCount: Int64? = nil,
        expectedSHA256: String? = nil,
        sequence: UInt64? = nil
    ) {
        self.providerRunID = providerRunID
        self.phase = phase
        self.progress = progress
        self.expectedByteCount = expectedByteCount
        self.expectedSHA256 = expectedSHA256
        self.sequence = sequence
    }
}

public protocol DistillationRunHost: Sendable {
    func connectorStatuses() async -> [DistillationConnectorStatus]

    func validateCompatibility(
        for spec: DistillationRunSpec
    ) async throws(DistillationRunError) -> DistillationHostCompatibility

    func verifyCorpusIntegrity(
        for spec: DistillationRunSpec
    ) async throws(DistillationRunError)

    func submitRun(
        _ request: DistillationLaunchRequest,
        preview: DistillationValidationPreview
    ) async throws(DistillationRunError) -> DistillationProviderAck

    func pollRun(
        providerRunID: String,
        connectorID: String
    ) async throws(DistillationRunError) -> DistillationProviderAck

    func cancelRun(
        providerRunID: String,
        connectorID: String
    ) async throws(DistillationRunError) -> DistillationProviderAck

    func pullArtifact(
        providerRunID: String,
        connectorID: String,
        stagingRoot: URL
    ) async throws(DistillationRunError) -> DistillationPullSource

    func verifyLocalLoad(
        stagedFileURL: URL,
        expectedSHA256: String
    ) async throws(DistillationRunError) -> Bool
}

public struct UnavailableDistillationRunHost: DistillationRunHost {
    public init() {}

    public func connectorStatuses() async -> [DistillationConnectorStatus] {
        DistillationConnectorStatus.libraryOnlyStatuses(localAvailable: false)
    }

    public func validateCompatibility(
        for spec: DistillationRunSpec
    ) async throws(DistillationRunError) -> DistillationHostCompatibility {
        throw .hostUnavailable
    }

    public func verifyCorpusIntegrity(
        for spec: DistillationRunSpec
    ) async throws(DistillationRunError) {
        throw .hostUnavailable
    }

    public func submitRun(
        _ request: DistillationLaunchRequest,
        preview: DistillationValidationPreview
    ) async throws(DistillationRunError) -> DistillationProviderAck {
        throw .hostUnavailable
    }

    public func pollRun(
        providerRunID: String,
        connectorID: String
    ) async throws(DistillationRunError) -> DistillationProviderAck {
        throw .hostUnavailable
    }

    public func cancelRun(
        providerRunID: String,
        connectorID: String
    ) async throws(DistillationRunError) -> DistillationProviderAck {
        throw .hostUnavailable
    }

    public func pullArtifact(
        providerRunID: String,
        connectorID: String,
        stagingRoot: URL
    ) async throws(DistillationRunError) -> DistillationPullSource {
        throw .hostUnavailable
    }

    public func verifyLocalLoad(
        stagedFileURL: URL,
        expectedSHA256: String
    ) async throws(DistillationRunError) -> Bool {
        throw .hostUnavailable
    }
}

public actor DistillationRunRegistryActor {
    let host: any DistillationRunHost
    let stagingRoot: URL
    let receiptStore: DistillationReceiptStore?
    let clock: @Sendable () -> Int64
    var runs: [String: DistillationRunReceipt] = [:]
    var requestRecords: [String: DistillationRequestRecord] = [:]
    var recoveredRunIDs: Set<String> = []
    var activeCheckpoints: [String: String] = [:]
    var defaultCheckpoint: String?
    var inFlightRequests: Set<String> = []
    var activeCancels: [String: Task<Result<DistillationProviderAck, DistillationRunError>, Never>] = [:]
    var cancelWaiterCounts: [String: Int] = [:]
    var tokenCounter: UInt64 = 0
    var publicationCounter: UInt64 = 0

    public init(
        host: any DistillationRunHost = UnavailableDistillationRunHost(),
        stagingRoot: URL,
        receiptStore: DistillationReceiptStore? = nil,
        initialCheckpointSHA256: String? = nil,
        clock: @escaping @Sendable () -> Int64 = { Int64(Date().timeIntervalSince1970 * 1000) }
    ) {
        self.host = host
        self.stagingRoot = stagingRoot
        self.receiptStore = receiptStore
        self.defaultCheckpoint = initialCheckpointSHA256
        self.clock = clock
        if let store = receiptStore {
            var latestByPrincipal: [String: (order: UInt64, updatedAt: Int64, sha: String)] = [:]
            for raw in store.loadAll() {
                let receipt = Self.sanitizeRestoredReceipt(raw)
                runs[receipt.runID] = receipt
                recoveredRunIDs.insert(receipt.runID)
                requestRecords[receipt.requestID] = DistillationRequestRecord(
                    payloadDigest: receipt.launchConfirmDigest,
                    runID: receipt.runID,
                    owner: receipt.owner
                )
                publicationCounter = max(publicationCounter, receipt.metadata.publicationOrder)
                if let published = receipt.publishedCheckpointSHA256 {
                    let order = receipt.metadata.publicationOrder
                    let updatedAt = receipt.metadata.updatedAtMs
                    let existing = latestByPrincipal[receipt.owner.principalID]
                    if existing == nil || order > existing!.order || (order == existing!.order && updatedAt >= existing!.updatedAt) {
                        latestByPrincipal[receipt.owner.principalID] = (order, updatedAt, published)
                    }
                }
            }
            for (principalID, entry) in latestByPrincipal {
                activeCheckpoints[principalID] = entry.sha
            }
        }
    }

    public func activeCheckpointSHA256(for principalID: String) -> String? {
        activeCheckpoints[principalID] ?? defaultCheckpoint
    }

    package func cancelWaiterCount(for runID: String) -> Int {
        cancelWaiterCounts[runID, default: 0]
    }

    public func connectors() async -> [DistillationConnectorStatus] {
        await host.connectorStatuses()
    }

    public func validate(_ spec: DistillationRunSpec) async throws(DistillationRunError) -> DistillationValidationPreview {
        try spec.validate()
        let statuses = await host.connectorStatuses()
        guard let connector = statuses.first(where: { $0.connectorID == spec.connectorID && $0.kind == spec.connectorKind }),
              connector.available else {
            throw .hostUnavailable
        }
        let compatibility = try await host.validateCompatibility(for: spec)
        guard compatibility.compatible else {
            throw .incompatibleRecipe(compatibility.reason ?? "incompatible_recipe")
        }
        guard compatibility.tokenizerCompatibilityDigest == spec.tokenizerCompatibilityDigest else {
            throw .incompatibleRecipe("tokenizer_digest_mismatch")
        }
        try await host.verifyCorpusIntegrity(for: spec)
        var resolved = spec
        resolved.resourceEnvelope.estimatedTransferBytes = compatibility.estimatedTransferBytes
        let steps = compatibility.executionSteps.isEmpty
            ? DistillationExecutionStep.defaultPlan(for: spec.connectorKind)
            : compatibility.executionSteps
        return try DistillationValidationPreview.make(spec: resolved, executionSteps: steps)
    }

    public func launch(
        _ request: DistillationLaunchRequest,
        owner: DistillationRunOwner
    ) async throws(DistillationRunError) -> DistillationRunReceipt {
        try owner.validate()
        let digest = try request.validate()
        if let replay = try existingLaunch(requestID: request.requestID, digest: digest, owner: owner) {
            return replay
        }
        let preview = try await validate(request.spec)
        guard preview.launchConfirmDigest == digest else {
            throw .confirmationRequired("launch_confirm_digest_mismatch")
        }
        if let replay = try existingLaunch(requestID: request.requestID, digest: digest, owner: owner) {
            return replay
        }
        return try await dispatchNewRun(request, digest: digest, preview: preview, owner: owner)
    }
}

extension DistillationRunRegistryActor {
    public func status(
        runID: String,
        owner: DistillationRunOwner
    ) async throws(DistillationRunError) -> DistillationRunReceipt {
        try owner.validate()
        guard DistillationLaunchRequest.isValidRequestID(runID) else {
            throw .invalidRequest("invalid_run_id")
        }
        _ = try resolveOwnedReceipt(runID: runID, owner: owner)
        let base = try reauthorizeRecoveredIfNeeded(runID: runID, owner: owner)
        guard !base.isTerminalForPolling else { return base }
        let lookupID = base.providerRunID ?? base.requestID
        do {
            let ack = try await host.pollRun(providerRunID: lookupID, connectorID: base.connectorID)
            return try applyAck(ack, to: runID)
        } catch .hostUnavailable {
            throw .hostUnavailable
        } catch .conflict(let reason) where reason == "receipt_persist_failed" {
            throw .conflict(reason)
        } catch {
            return runs[runID] ?? base
        }
    }

    public func lookupByRequest(
        requestID: String,
        launchConfirmDigest: String,
        owner: DistillationRunOwner
    ) throws(DistillationRunError) -> DistillationRunReceipt {
        try owner.validate()
        guard DistillationLaunchRequest.isValidRequestID(requestID) else {
            throw .invalidRequest("invalid_request_id")
        }
        guard DistillationEndpointRedactor.isHexSHA256(launchConfirmDigest) else {
            throw .invalidRequest("invalid_launch_confirm_digest")
        }
        if let record = requestRecords[requestID] {
            guard isAuthorized(receiptOwner: record.owner, runID: record.runID, caller: owner) else {
                throw .forbiddenOwnership
            }
            guard record.payloadDigest == launchConfirmDigest else { throw .duplicateRequestMismatch }
            guard let receipt = runs[record.runID] else { throw .notFound }
            return receipt
        }
        if let raw = receiptStore?.loadAll().first(where: { $0.requestID == requestID }) {
            let receipt = Self.sanitizeRestoredReceipt(raw)
            runs[receipt.runID] = receipt
            recoveredRunIDs.insert(receipt.runID)
            requestRecords[receipt.requestID] = DistillationRequestRecord(
                payloadDigest: receipt.launchConfirmDigest, runID: receipt.runID, owner: receipt.owner
            )
            guard isAuthorized(receiptOwner: receipt.owner, runID: receipt.runID, caller: owner) else {
                throw .forbiddenOwnership
            }
            guard receipt.launchConfirmDigest == launchConfirmDigest else { throw .duplicateRequestMismatch }
            return receipt
        }
        throw .notFound
    }

    public func cancel(
        runID: String,
        owner: DistillationRunOwner
    ) async throws(DistillationRunError) -> DistillationRunReceipt {
        try owner.validate()
        guard DistillationLaunchRequest.isValidRequestID(runID) else {
            throw .invalidRequest("invalid_run_id")
        }
        let base = try resolveOwnedReceipt(runID: runID, owner: owner)
        if base.phase.isTerminal { return base }
        let lookupID = base.providerRunID ?? base.requestID
        let ack = try await shieldedCancel(runID: runID, providerRunID: lookupID, connectorID: base.connectorID)
        return try applyAck(ack, to: runID)
    }
}

extension DistillationRunRegistryActor {
    public func pull(
        _ confirmation: DistillationPullConfirmation,
        owner: DistillationRunOwner
    ) async throws(DistillationRunError) -> DistillationRunReceipt {
        try owner.validate()
        try confirmation.validate()
        let base = try resolveOwnedReceipt(runID: confirmation.runID, owner: owner)
        guard base.phase == .completed else { throw .conflict("run_not_completed") }
        guard base.checkpoints.hasValidExpectedManifest else {
            throw .integrityMismatch("pull_manifest_incomplete")
        }
        guard let token = base.pullConfirmToken, !token.isEmpty, token == confirmation.pullConfirmToken else {
            throw .confirmationRequired("pull_confirm_token_mismatch")
        }
        guard base.expectedByteCount == confirmation.expectedByteCount,
              base.expectedSHA256 == confirmation.expectedSHA256 else {
            throw .integrityMismatch("pull_manifest_mismatch")
        }
        if let existing = base.stagedArtifact,
           existing.byteCount == confirmation.expectedByteCount,
           existing.sha256 == confirmation.expectedSHA256 {
            try DistillationArtifactStager.verifyStagedBytes(
                relativePath: existing.relativePath, in: stagingRoot, expectedByteCount: existing.byteCount, expectedSHA256: existing.sha256
            )
            return base
        }
        let expectedSequence = base.metadata.sequence
        let source = try await host.pullArtifact(providerRunID: base.providerRunID ?? base.runID, connectorID: base.connectorID, stagingRoot: stagingRoot)
        let prefix = "runs/\(confirmation.runID)/a\(expectedSequence)-\(UUID().uuidString.prefix(8))"
        let staged = try DistillationArtifactStager.verifyAndStage(
            source: source, in: stagingRoot, expectedByteCount: confirmation.expectedByteCount,
            expectedSHA256: confirmation.expectedSHA256, isolationPrefix: prefix
        )
        return try await verifyAndCommitPull(DistillationPendingPull(
            runID: confirmation.runID, owner: owner, expectedSequence: expectedSequence, isolationPrefix: prefix,
            relativePath: staged.relativePath, stagedURL: staged.stagedURL, byteCount: staged.byteCount, sha256: staged.sha256
        ))
    }

    public func publish(
        _ confirmation: DistillationPublishConfirmation,
        owner: DistillationRunOwner
    ) async throws(DistillationRunError) -> DistillationRunReceipt {
        try owner.validate()
        try confirmation.validate()
        var current = try resolveOwnedReceipt(runID: confirmation.runID, owner: owner)
        guard let staged = current.stagedArtifact else { throw .conflict("no_staged_artifact") }
        guard !staged.publishConfirmToken.isEmpty,
              confirmation.publishConfirmToken == staged.publishConfirmToken,
              confirmation.publishConfirmToken != current.pullConfirmToken else {
            throw .confirmationRequired("publish_confirm_token_mismatch")
        }
        guard staged.verifiedReceipt.owner == owner,
              confirmation.verifiedReceipt == staged.verifiedReceipt,
              staged.verifiedReceipt.localLoadPassed else {
            throw .confirmationRequired("verified_staged_receipt_mismatch")
        }
        if current.publishedCheckpointSHA256 == staged.sha256 {
            return current
        }
        try DistillationArtifactStager.verifyStagedBytes(
            relativePath: staged.relativePath,
            in: stagingRoot,
            expectedByteCount: staged.byteCount,
            expectedSHA256: staged.sha256
        )
        current.checkpoints.priorCheckpointSHA256 = activeCheckpointSHA256(for: owner.principalID)
        current.checkpoints.publishedCheckpointSHA256 = staged.sha256
        publicationCounter = nextSequence(publicationCounter)
        current.metadata.publicationOrder = publicationCounter
        current.metadata.sequence = nextSequence(current.metadata.sequence)
        current.metadata.updatedAtMs = clock()
        try persist(current)
        activeCheckpoints[owner.principalID] = staged.sha256
        runs[current.runID] = current
        return current
    }
}
