import Foundation

package struct DistillationPendingPull: Sendable {
    let runID: String
    let owner: DistillationRunOwner
    let expectedSequence: UInt64
    let isolationPrefix: String
    let relativePath: String
    let stagedURL: URL
    let byteCount: Int64
    let sha256: String
}

package struct DistillationRequestRecord: Sendable {
    let payloadDigest: String
    let runID: String
    let owner: DistillationRunOwner
}

extension DistillationRunRegistryActor {
    static func sanitizeRestoredReceipt(_ receipt: DistillationRunReceipt) -> DistillationRunReceipt {
        var copy = receipt
        copy.checkpoints.pullConfirmToken = nil
        if var staged = copy.checkpoints.stagedArtifact {
            staged.publishConfirmToken = ""
            copy.checkpoints.stagedArtifact = staged
        }
        return copy
    }

    func isAuthorized(
        receiptOwner: DistillationRunOwner,
        runID: String,
        caller: DistillationRunOwner
    ) -> Bool {
        if receiptOwner == caller { return true }
        return recoveredRunIDs.contains(runID) && receiptOwner.principalID == caller.principalID
    }

    func existingLaunch(
        requestID: String,
        digest: String,
        owner: DistillationRunOwner
    ) throws(DistillationRunError) -> DistillationRunReceipt? {
        guard let existing = requestRecords[requestID] else { return nil }
        guard isAuthorized(receiptOwner: existing.owner, runID: existing.runID, caller: owner) else {
            throw .forbiddenOwnership
        }
        guard existing.payloadDigest == digest else { throw .duplicateRequestMismatch }
        guard let receipt = runs[existing.runID] else { throw .conflict("run_state_unavailable") }
        return receipt
    }

    func dispatchNewRun(
        _ request: DistillationLaunchRequest,
        digest: String,
        preview: DistillationValidationPreview,
        owner: DistillationRunOwner
    ) async throws(DistillationRunError) -> DistillationRunReceipt {
        let runID = "distill-\(UUID().uuidString)"
        let initial = DistillationRunReceipt(
            identity: DistillationRunIdentity(
                runID: runID,
                providerRunID: nil,
                requestID: request.requestID,
                launchConfirmDigest: digest,
                connector: DistillationConnectorRef(
                    connectorID: request.spec.connectorID,
                    connectorKind: request.spec.connectorKind
                ),
                owner: owner
            ),
            redactedDestination: preview.redactedDestination,
            phase: .queued,
            progress: DistillationProgressSummary(step: 0, totalSteps: request.spec.schedule.steps, updatedAtMs: clock()),
            checkpoints: DistillationCheckpointState(priorCheckpointSHA256: activeCheckpointSHA256(for: owner.principalID)),
            metadata: DistillationReceiptMetadata(sequence: 1, updatedAtMs: clock())
        )
        try persist(initial)
        requestRecords[request.requestID] = DistillationRequestRecord(payloadDigest: digest, runID: runID, owner: owner)
        inFlightRequests.insert(request.requestID)
        runs[runID] = initial
        defer { inFlightRequests.remove(request.requestID) }
        return try await submitAndRecord(request, preview: preview, runID: runID, initial: initial)
    }

    private func submitAndRecord(
        _ request: DistillationLaunchRequest,
        preview: DistillationValidationPreview,
        runID: String,
        initial: DistillationRunReceipt
    ) async throws(DistillationRunError) -> DistillationRunReceipt {
        do {
            let ack = try await host.submitRun(request, preview: preview)
            return try applyAck(ack, to: runID)
        } catch .hostUnavailable {
            try markRejected(runID: runID, errorCode: "host_unavailable")
            throw .hostUnavailable
        } catch .incompatibleRecipe(let reason) {
            try markRejected(runID: runID, errorCode: reason)
            throw .incompatibleRecipe(reason)
        } catch .corpusDrift(let reason) {
            try markRejected(runID: runID, errorCode: reason)
            throw .corpusDrift(reason)
        } catch .conflict(let reason) where reason == "receipt_persist_failed" {
            throw .conflict(reason)
        } catch {
            if let existing = runs[runID], existing.phase.isTerminal {
                return existing
            }
            var uncertain = runs[runID] ?? initial
            uncertain.phase = .uncertain
            uncertain.metadata.sequence = nextSequence(uncertain.metadata.sequence)
            uncertain.metadata.updatedAtMs = clock()
            uncertain.metadata.errorCode = "uncertain_reconcile_required"
            try persist(uncertain)
            runs[runID] = uncertain
            return uncertain
        }
    }

    func markRejected(runID: String, errorCode: String) throws(DistillationRunError) {
        guard var current = runs[runID], !current.phase.isTerminal else { return }
        current.phase = .failed
        current.metadata.sequence = nextSequence(current.metadata.sequence)
        current.metadata.updatedAtMs = clock()
        current.metadata.errorCode = errorCode
        try persist(current)
        runs[runID] = current
    }
}

extension DistillationRunRegistryActor {
    func resolveOwnedReceipt(
        runID: String,
        owner: DistillationRunOwner
    ) throws(DistillationRunError) -> DistillationRunReceipt {
        let receipt: DistillationRunReceipt
        if let existing = runs[runID] {
            receipt = existing
        } else if let raw = receiptStore?.load(runID: runID) {
            let restored = Self.sanitizeRestoredReceipt(raw)
            runs[runID] = restored
            recoveredRunIDs.insert(restored.runID)
            requestRecords[restored.requestID] = DistillationRequestRecord(
                payloadDigest: restored.launchConfirmDigest,
                runID: restored.runID,
                owner: restored.owner
            )
            receipt = restored
        } else {
            throw .notFound
        }
        guard isAuthorized(receiptOwner: receipt.owner, runID: receipt.runID, caller: owner) else {
            throw .forbiddenOwnership
        }
        return receipt
    }

    func reauthorizeRecoveredIfNeeded(
        runID: String,
        owner: DistillationRunOwner
    ) throws(DistillationRunError) -> DistillationRunReceipt {
        guard var rebound = runs[runID] else { throw .notFound }
        guard recoveredRunIDs.contains(runID) else { return rebound }
        var stagedRecord: DistillationRequestRecord?
        var changed = false
        if rebound.identity.owner != owner {
            rebound.identity.owner = owner
            stagedRecord = DistillationRequestRecord(
                payloadDigest: rebound.launchConfirmDigest,
                runID: rebound.runID,
                owner: owner
            )
            changed = true
        }
        if issuePullTokenIfReady(&rebound) {
            changed = true
        }
        if try reauthorizeStagedTokenIfNeeded(&rebound, owner: owner) {
            changed = true
        }
        if changed {
            rebound.metadata.sequence = nextSequence(rebound.metadata.sequence)
            rebound.metadata.updatedAtMs = clock()
            try persist(rebound)
            if let stagedRecord {
                requestRecords[rebound.requestID] = stagedRecord
            }
            runs[runID] = rebound
        }
        recoveredRunIDs.remove(runID)
        return rebound
    }
}

extension DistillationRunRegistryActor {
    func reauthorizeStagedTokenIfNeeded(
        _ current: inout DistillationRunReceipt,
        owner: DistillationRunOwner
    ) throws(DistillationRunError) -> Bool {
        guard var staged = current.checkpoints.stagedArtifact,
              staged.publishConfirmToken.isEmpty,
              staged.verifiedReceipt.localLoadPassed else {
            return false
        }
        try DistillationArtifactStager.verifyStagedBytes(
            relativePath: staged.relativePath,
            in: stagingRoot,
            expectedByteCount: staged.byteCount,
            expectedSHA256: staged.sha256
        )
        staged.verifiedReceipt.owner = owner
        staged.publishConfirmToken = issueToken(prefix: "pub", runID: current.runID, digest: staged.sha256)
        current.checkpoints.stagedArtifact = staged
        return true
    }

    func shieldedCancel(
        runID: String,
        providerRunID: String,
        connectorID: String
    ) async throws(DistillationRunError) -> DistillationProviderAck {
        cancelWaiterCounts[runID, default: 0] += 1
        defer {
            let remaining = (cancelWaiterCounts[runID] ?? 1) - 1
            cancelWaiterCounts[runID] = remaining > 0 ? remaining : nil
        }
        if let existingTask = activeCancels[runID] {
            return try await existingTask.value.get()
        }
        let hostRef = host
        let task = Task<Result<DistillationProviderAck, DistillationRunError>, Never> {
            await withTaskCancellationShield {
                do throws(DistillationRunError) {
                    let ack = try await hostRef.cancelRun(providerRunID: providerRunID, connectorID: connectorID)
                    return .success(ack)
                } catch {
                    return .failure(error)
                }
            }
        }
        activeCancels[runID] = task
        defer { activeCancels.removeValue(forKey: runID) }
        return try await task.value.get()
    }

    func verifyAndCommitPull(_ pending: DistillationPendingPull) async throws(DistillationRunError) -> DistillationRunReceipt {
        try await verifyStagedLoad(
            stagedURL: pending.stagedURL, relativePath: pending.relativePath, sha256: pending.sha256, isolationPrefix: pending.isolationPrefix
        )
        do throws(DistillationRunError) {
            try DistillationArtifactStager.verifyStagedBytes(
                relativePath: pending.relativePath, in: stagingRoot, expectedByteCount: pending.byteCount, expectedSHA256: pending.sha256
            )
            let result = try commitStagedArtifact(pending)
            if !result.committed {
                await cleanupOnFailure(relativePath: pending.relativePath, isolationPrefix: pending.isolationPrefix)
            }
            return result.receipt
        } catch {
            await cleanupOnFailure(relativePath: pending.relativePath, isolationPrefix: pending.isolationPrefix)
            throw error
        }
    }

    func verifyStagedLoad(
        stagedURL: URL,
        relativePath: String,
        sha256: String,
        isolationPrefix: String
    ) async throws(DistillationRunError) {
        let loaded: Bool
        do {
            loaded = try await host.verifyLocalLoad(stagedFileURL: stagedURL, expectedSHA256: sha256)
        } catch {
            await cleanupOnFailure(relativePath: relativePath, isolationPrefix: isolationPrefix)
            throw error
        }
        guard loaded else {
            await cleanupOnFailure(relativePath: relativePath, isolationPrefix: isolationPrefix)
            throw .integrityMismatch("local_load_verification_failed")
        }
    }
}

extension DistillationRunRegistryActor {
    func applyAck(
        _ ack: DistillationProviderAck,
        to runID: String
    ) throws(DistillationRunError) -> DistillationRunReceipt {
        guard var current = runs[runID] else { throw .notFound }
        if current.isTerminalForPolling { return current }
        if current.phase == .completed, ack.phase != .completed, ack.phase != .cancelled, ack.phase != .failed {
            return current
        }
        if let existingProviderID = current.identity.providerRunID, existingProviderID != ack.providerRunID {
            return current
        }
        if let ackSeq = ack.sequence {
            if let prevSeq = current.metadata.providerSequence {
                guard ackSeq > prevSeq else { return current }
            }
            current.metadata.providerSequence = ackSeq
        } else if current.metadata.providerSequence != nil {
            return current
        }
        current.identity.providerRunID = ack.providerRunID
        current.phase = ack.phase
        if let progress = ack.progress, progress.step >= current.progress.step {
            current.progress = progress
        }
        if let bytes = ack.expectedByteCount, let sha = ack.expectedSHA256,
           bytes > 0, DistillationEndpointRedactor.isHexSHA256(sha) {
            current.checkpoints.expectedByteCount = bytes
            current.checkpoints.expectedSHA256 = sha
        }
        _ = issuePullTokenIfReady(&current)
        current.metadata.sequence = nextSequence(current.metadata.sequence)
        current.metadata.updatedAtMs = clock()
        if current.phase != .uncertain {
            current.metadata.errorCode = nil
        }
        try persist(current)
        runs[runID] = current
        return current
    }

    func issuePullTokenIfReady(_ current: inout DistillationRunReceipt) -> Bool {
        guard current.phase == .completed,
              current.checkpoints.pullConfirmToken == nil,
              current.checkpoints.stagedArtifact == nil,
              current.checkpoints.hasValidExpectedManifest,
              let sha = current.checkpoints.expectedSHA256 else {
            return false
        }
        current.checkpoints.pullConfirmToken = issueToken(prefix: "pull", runID: current.runID, digest: sha)
        return true
    }

    func commitStagedArtifact(_ pending: DistillationPendingPull) throws(DistillationRunError) -> (receipt: DistillationRunReceipt, committed: Bool) {
        guard var current = runs[pending.runID], current.owner == pending.owner else {
            throw .forbiddenOwnership
        }
        if let existing = current.checkpoints.stagedArtifact {
            guard existing.byteCount == pending.byteCount, existing.sha256 == pending.sha256 else {
                throw .conflict("staged_artifact_already_committed")
            }
            return (current, false)
        }
        guard current.metadata.sequence == pending.expectedSequence,
              current.phase == .completed,
              current.expectedByteCount == pending.byteCount,
              current.expectedSHA256 == pending.sha256 else {
            throw .conflict("run_state_changed_during_pull")
        }
        let verifiedReceipt = VerifiedStagedCheckpointReceipt(
            runID: pending.runID, owner: pending.owner, stagedSHA256: pending.sha256, byteCount: pending.byteCount, localLoadPassed: true, issuedAtMs: clock()
        )
        let publishToken = issueToken(prefix: "pub", runID: pending.runID, digest: pending.sha256)
        current.checkpoints.stagedArtifact = DistillationStagedArtifact(
            relativePath: pending.relativePath, verifiedReceipt: verifiedReceipt, publishConfirmToken: publishToken
        )
        current.metadata.sequence = nextSequence(current.metadata.sequence)
        current.metadata.updatedAtMs = clock()
        try persist(current)
        runs[pending.runID] = current
        return (current, true)
    }

    func cleanupOnFailure(relativePath: String, isolationPrefix: String) async {
        withTaskCancellationShield {
            guard relativePath.hasPrefix("\(isolationPrefix)/") else { return }
            DistillationArtifactStager.cleanupStagedFile(relativePath: relativePath, in: stagingRoot)
        }
    }

    func nextSequence(_ value: UInt64) -> UInt64 {
        value < UInt64.max ? value + 1 : UInt64.max
    }

    func issueToken(prefix: String, runID: String, digest: String) -> String {
        tokenCounter = tokenCounter < UInt64.max ? tokenCounter + 1 : 1
        let raw = "\(prefix):\(runID):\(digest):\(tokenCounter):\(UUID().uuidString)"
        let hash = CanonicalManifestDigest.sha256Hex(of: Data(raw.utf8))
        return "\(prefix)_\(hash.prefix(32))"
    }

    func persist(_ receipt: DistillationRunReceipt) throws(DistillationRunError) {
        try receiptStore?.save(receipt)
    }
}
