import Foundation

public actor ProSurgeryOwnerActor {
    private struct CanonicalSurgeryOperation: Encodable {
        let kind: SurgeryOperationKind
        let target: String
        let scale: Double
        let note: String
        let modelID: String
        let modelGeneration: UInt64
        let baseWeightRevision: String
        let expectedCurrentOverlayID: UInt64?
    }

    private struct PlanRecord {
        let token: SurgeryPlanToken
        let draft: SurgeryDraft
        var state: SurgeryPlanState
        var appliedOverlayID: UInt64?
        var gate: SurgeryGateOutcome?
        var lastErrorCode: String?
        var mutationGeneration: UInt64 = 0
    }

    private let backend: any ProSurgeryBackend
    private let clockMs: @Sendable () -> Int64
    private let defaultTTLMs: Int64
    private let maxRetainedPlans: Int
    private var plans: [String: PlanRecord] = [:]
    private var insertionOrder: [String] = []
    private var inFlightKey: String?

    public init(
        backend: any ProSurgeryBackend,
        defaultTTLMs: Int64 = 60_000,
        maxRetainedPlans: Int = 128,
        clockMs: @escaping @Sendable () -> Int64 = { Int64(Date().timeIntervalSince1970 * 1000.0) }
    ) {
        self.backend = backend
        self.defaultTTLMs = max(1_000, min(defaultTTLMs, 300_000))
        self.maxRetainedPlans = max(1, maxRetainedPlans)
        self.clockMs = clockMs
    }

    public var retainedPlanCount: Int { plans.count }

    public func plannedToolName(planID: String, sessionID: String) -> String? {
        guard let record = plans[planID], record.token.sessionID == sessionID else { return nil }
        return record.draft.kind.mcpToolName
    }

    public func createPlan(_ request: SurgeryPlanRequest) async throws(ProSurgeryError) -> SurgeryPlanToken {
        let session = request.sessionID.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !session.isEmpty else { throw .invalidRequest("invalid_session_id") }
        let draft = request.draft
        if let validation = SurgeryOverlayLedger.validate(draft) {
            throw .invalidRequest(validation.errorKey)
        }
        let live = try await backend.liveEngineState()
        guard live.modelLoaded, !live.modelID.isEmpty, !live.baseWeightRevision.isEmpty else {
            throw .invalidRequest("model_not_loaded")
        }
        let nowMs = clockMs()
        try ensureRetentionCapacity(nowMs: nowMs)
        let ttl = max(1_000, min(request.ttlMs ?? defaultTTLMs, 300_000))
        let token = try Self.makePlanToken(session: session, draft: draft, live: live, ttl: ttl, nowMs: nowMs)
        plans[token.planID] = PlanRecord(token: token, draft: draft, state: .planned)
        insertionOrder.append(token.planID)
        return token
    }

    public func applyPlan(_ request: SurgeryApplyRequest) async throws(ProSurgeryError) -> SurgeryReconciledStatus {
        guard request.confirmApply else { throw .invalidRequest("explicit_confirmation_required") }
        guard inFlightKey == nil else { throw .busy }
        let record = try claimPlanForApply(request)
        inFlightKey = request.planID
        defer { if inFlightKey == request.planID { inFlightKey = nil } }

        let liveBefore: ProObservabilityEngineState
        do throws(ProSurgeryError) {
            liveBefore = try await backend.liveEngineState()
        } catch let failure {
            updatePlan(request.planID) { $0.state = .rejected; $0.lastErrorCode = failure.wireCode }
            throw failure
        }
        try verifyLiveModelIdentity(liveBefore, token: record.token, planID: request.planID)
        guard liveBefore.currentOverlayID == record.token.expectedCurrentOverlayID else {
            _ = markDrift(planID: request.planID, live: liveBefore, code: "stale_overlay")
            throw .overlayMismatch(expected: record.token.expectedCurrentOverlayID, actual: liveBefore.currentOverlayID)
        }
        let pre = Self.makePrecondition(token: record.token, expectedOverlayID: record.token.expectedCurrentOverlayID)
        let applied: SurgeryOverlayEntry
        do throws(ProSurgeryError) {
            applied = try await backend.applyOverlay(plan: record.token, draft: record.draft, precondition: pre)
        } catch let failure {
            let reconciled = await reconcileAfterApplyFailure(planID: request.planID, error: failure)
            if case .uncertainReconcileRequired = failure { throw .uncertainReconcileRequired(planID: request.planID) }
            if Self.isReversibleState(reconciled.state) { return reconciled }
            throw failure
        }
        let liveAfter: ProObservabilityEngineState
        do throws(ProSurgeryError) {
            liveAfter = try await backend.liveEngineState()
        } catch let failure {
            updatePlan(request.planID) { $0.appliedOverlayID = applied.id; $0.state = .uncertainReconcileRequired; $0.lastErrorCode = failure.wireCode }
            throw .uncertainReconcileRequired(planID: request.planID)
        }
        return try finalizeApply(planID: request.planID, record: record, applied: applied, liveAfter: liveAfter)
    }

    public func runGate(_ request: SurgeryGateRequest) async throws(ProSurgeryError) -> SurgeryReconciledStatus {
        let record = try validateGateRequest(request)
        inFlightKey = "gate:\(request.planID)"
        defer { if inFlightKey == "gate:\(request.planID)" { inFlightKey = nil } }

        let liveBefore = try await backend.liveEngineState()
        try verifyLiveOverlay(liveBefore, record: record, overlayID: request.overlayID)
        let pre = Self.makePrecondition(token: record.token, expectedOverlayID: request.overlayID)
        let outcome: SurgeryGateOutcome
        do throws(ProSurgeryError) {
            outcome = try await backend.runGateCheck(precondition: pre, thresholdKL: request.maxKLThreshold)
        } catch let failure {
            await reconcileAfterGateFailure(planID: request.planID)
            throw failure
        }
        let liveAfter = try await backend.liveEngineState()
        return try finalizeGate(planID: request.planID, record: record, overlayID: request.overlayID, outcome: outcome, liveAfter: liveAfter)
    }

    public func undo(_ request: SurgeryUndoRequest) async throws(ProSurgeryError) -> SurgeryReconciledStatus {
        guard inFlightKey == nil else { throw .busy }
        inFlightKey = "undo:\(request.overlayID)"
        defer { if inFlightKey == "undo:\(request.overlayID)" { inFlightKey = nil } }

        let liveBefore = try await backend.liveEngineState()
        let owned = try validateUndoTarget(request, liveBefore: liveBefore)
        let pre = Self.makePrecondition(token: owned.token, expectedOverlayID: request.overlayID)
        let liveAfter = try await backend.undoOverlay(precondition: pre)
        return try finalizeUndo(planID: owned.token.planID, record: owned, overlayID: request.overlayID, liveAfter: liveAfter)
    }

    public func status(planID: String, sessionID: String) async throws(ProSurgeryError) -> SurgeryReconciledStatus {
        guard let initial = plans[planID] else { throw .planNotFound(planID) }
        guard initial.token.sessionID == sessionID else { throw .sessionMismatch }
        for _ in 0 ..< 3 {
            guard let before = plans[planID] else { throw .planNotFound(planID) }
            let capturedGen = before.mutationGeneration
            let live = try await backend.liveEngineState()
            guard let after = plans[planID] else { throw .planNotFound(planID) }
            if after.mutationGeneration == capturedGen {
                reconcileReadOnlyRecord(planID: planID, live: live, isStatusRead: true)
                return makeStatus(for: planID, live: live)
            }
        }
        throw .uncertainReconcileRequired(planID: planID)
    }
}

extension ProSurgeryOwnerActor {
    private func ensureRetentionCapacity(nowMs: Int64) throws(ProSurgeryError) {
        if plans.count < maxRetainedPlans { return }
        var kept: [String] = []
        kept.reserveCapacity(insertionOrder.count)
        for id in insertionOrder {
            guard let record = plans[id] else { continue }
            if plans.count >= maxRetainedPlans, Self.isEvictable(record, nowMs: nowMs) {
                plans.removeValue(forKey: id)
            } else {
                kept.append(id)
            }
        }
        insertionOrder = kept
        guard plans.count < maxRetainedPlans else { throw .planCapacityExceeded }
    }

    private static func isEvictable(_ record: PlanRecord, nowMs: Int64) -> Bool {
        switch record.state {
        case .undone, .expired, .rejected, .reconciledDrift: true
        case .planned: nowMs > record.token.expiresAtMs
        case .applying, .appliedPendingGate, .gatePassed, .gateFailedReversible, .uncertainReconcileRequired: false
        }
    }

    private static func saturatingAdd(_ lhs: Int64, _ rhs: Int64) -> Int64 {
        let (sum, overflow) = lhs.addingReportingOverflow(rhs)
        return overflow ? (rhs >= 0 ? Int64.max : Int64.min) : sum
    }

    private static func makePlanToken(
        session: String,
        draft: SurgeryDraft,
        live: ProObservabilityEngineState,
        ttl: Int64,
        nowMs: Int64
    ) throws(ProSurgeryError) -> SurgeryPlanToken {
        let canonical = CanonicalSurgeryOperation(
            kind: draft.kind,
            target: draft.target.trimmingCharacters(in: .whitespacesAndNewlines),
            scale: draft.scale,
            note: draft.note.trimmingCharacters(in: .whitespacesAndNewlines),
            modelID: live.modelID,
            modelGeneration: live.modelGeneration,
            baseWeightRevision: live.baseWeightRevision,
            expectedCurrentOverlayID: live.currentOverlayID
        )
        let digest: String
        do { digest = try CanonicalManifestDigest.sha256Hex(of: canonical) }
        catch { throw .invalidRequest("canonical_digest_failed") }
        let binding = SurgeryModelBinding(
            modelID: live.modelID,
            modelGeneration: live.modelGeneration,
            baseWeightRevision: live.baseWeightRevision,
            expectedCurrentOverlayID: live.currentOverlayID
        )
        return SurgeryPlanToken(
            planID: UUID().uuidString,
            sessionID: session,
            binding: binding,
            canonicalOperationDigest: digest,
            expiresAtMs: saturatingAdd(nowMs, ttl)
        )
    }

    private static func makePrecondition(token: SurgeryPlanToken, expectedOverlayID: UInt64?) -> SurgeryMutationPrecondition {
        SurgeryMutationPrecondition(
            modelID: token.modelID,
            modelGeneration: token.modelGeneration,
            baseWeightRevision: token.baseWeightRevision,
            ownerSessionID: token.sessionID,
            planID: token.planID,
            expectedOverlayID: expectedOverlayID
        )
    }

    private func claimPlanForApply(_ request: SurgeryApplyRequest) throws(ProSurgeryError) -> PlanRecord {
        guard var record = plans[request.planID] else { throw .planNotFound(request.planID) }
        guard record.token.sessionID == request.sessionID else { throw .sessionMismatch }
        guard record.token.canonicalOperationDigest == request.canonicalOperationDigest else { throw .digestMismatch }
        if record.state == .expired { throw .planExpired(request.planID) }
        guard record.state == .planned else { throw .planAlreadyConsumed(request.planID) }
        if clockMs() > record.token.expiresAtMs {
            record.state = .expired
            record.lastErrorCode = "plan_expired"
            record.mutationGeneration &+= 1
            plans[request.planID] = record
            throw .planExpired(request.planID)
        }
        record.state = .applying
        record.mutationGeneration &+= 1
        plans[request.planID] = record
        return record
    }
}

extension ProSurgeryOwnerActor {
    private func verifyLiveModelIdentity(
        _ live: ProObservabilityEngineState,
        token: SurgeryPlanToken,
        planID: String
    ) throws(ProSurgeryError) {
        guard live.modelLoaded else {
            _ = markDrift(planID: planID, live: live, code: "model_not_loaded")
            throw .invalidRequest("model_not_loaded")
        }
        guard live.modelGeneration == token.modelGeneration, live.modelID == token.modelID else {
            _ = markDrift(planID: planID, live: live, code: "stale_generation")
            throw .generationMismatch(expected: token.modelGeneration, actual: live.modelGeneration)
        }
        guard live.baseWeightRevision == token.baseWeightRevision else {
            _ = markDrift(planID: planID, live: live, code: "revision_mismatch")
            throw .revisionMismatch(expected: token.baseWeightRevision, actual: live.baseWeightRevision)
        }
    }

    private func verifyLiveOverlay(
        _ live: ProObservabilityEngineState,
        record: PlanRecord,
        overlayID: UInt64
    ) throws(ProSurgeryError) {
        try verifyLiveModelIdentity(live, token: record.token, planID: record.token.planID)
        guard let liveEntry = live.activeOverlays.first(where: { $0.id == overlayID }),
              Self.matchesCommit(live, overlayID: overlayID, token: record.token),
              Self.entryMatchesDraft(liveEntry, draft: record.draft) else {
            _ = markDrift(planID: record.token.planID, live: live, code: "stale_overlay")
            throw .overlayMismatch(expected: overlayID, actual: live.currentOverlayID)
        }
        guard live.currentOverlayID == overlayID else {
            throw .overlayMismatch(expected: overlayID, actual: live.currentOverlayID)
        }
    }

    private func finalizeApply(
        planID: String,
        record: PlanRecord,
        applied: SurgeryOverlayEntry,
        liveAfter: ProObservabilityEngineState
    ) throws(ProSurgeryError) -> SurgeryReconciledStatus {
        try verifyLiveModelIdentity(liveAfter, token: record.token, planID: planID)
        guard Self.entryMatchesDraft(applied, draft: record.draft),
              liveAfter.currentOverlayID == applied.id,
              let liveEntry = liveAfter.activeOverlays.first(where: { $0.id == applied.id }),
              Self.entryMatchesDraft(liveEntry, draft: record.draft),
              Self.matchesCommit(liveAfter, overlayID: applied.id, token: record.token) else {
            updatePlan(planID) { $0.appliedOverlayID = nil }
            _ = markDrift(planID: planID, live: liveAfter, code: "stale_overlay")
            throw .overlayMismatch(expected: record.token.expectedCurrentOverlayID, actual: liveAfter.currentOverlayID)
        }
        updatePlan(planID) {
            $0.appliedOverlayID = applied.id; $0.state = .appliedPendingGate; $0.lastErrorCode = nil
            Self.syncGateOutcome(liveEntry.gate, into: &$0)
        }
        return makeStatus(for: planID, live: liveAfter)
    }

    private func finalizeGate(
        planID: String,
        record: PlanRecord,
        overlayID: UInt64,
        outcome: SurgeryGateOutcome,
        liveAfter: ProObservabilityEngineState
    ) throws(ProSurgeryError) -> SurgeryReconciledStatus {
        try verifyLiveOverlay(liveAfter, record: record, overlayID: overlayID)
        if let liveEntry = liveAfter.activeOverlays.first(where: { $0.id == overlayID }) {
            if liveEntry.gate.status == .pending {
                updatePlan(planID) { $0.gate = nil; $0.state = .appliedPendingGate; $0.lastErrorCode = "gate_pending_reconciliation" }
                return makeStatus(for: planID, live: liveAfter)
            }
            if liveEntry.gate != outcome {
                _ = markDrift(planID: planID, live: liveAfter, code: "gate_mismatch")
                throw .overlayMismatch(expected: overlayID, actual: liveAfter.currentOverlayID)
            }
        }
        updatePlan(planID) {
            $0.gate = outcome
            $0.state = outcome.status == .passed ? .gatePassed : .gateFailedReversible
            $0.lastErrorCode = outcome.status == .passed ? nil : "gate_failed_reversible"
        }
        return makeStatus(for: planID, live: liveAfter)
    }

    private func validateUndoTarget(
        _ request: SurgeryUndoRequest,
        liveBefore: ProObservabilityEngineState
    ) throws(ProSurgeryError) -> PlanRecord {
        guard liveBefore.modelLoaded else { throw .invalidRequest("model_not_loaded") }
        guard liveBefore.modelGeneration == request.expectedModelGeneration else {
            throw .generationMismatch(expected: request.expectedModelGeneration, actual: liveBefore.modelGeneration)
        }
        guard liveBefore.baseWeightRevision == request.expectedBaseWeightRevision else {
            throw .revisionMismatch(expected: request.expectedBaseWeightRevision, actual: liveBefore.baseWeightRevision)
        }
        guard liveBefore.currentOverlayID == request.overlayID else {
            throw .staleUndo(expected: liveBefore.currentOverlayID, requested: request.overlayID)
        }
        let matching = plans.values.filter {
            $0.appliedOverlayID == request.overlayID
                && Self.isReversibleState($0.state)
                && Self.sameBoundModel(liveBefore, token: $0.token)
        }
        guard !matching.isEmpty else { throw .staleUndo(expected: nil, requested: request.overlayID) }
        guard let owned = matching.first(where: { $0.token.sessionID == request.sessionID }) else {
            throw .sessionMismatch
        }
        guard let liveEntry = liveBefore.activeOverlays.first(where: { $0.id == request.overlayID }),
              Self.entryMatchesDraft(liveEntry, draft: owned.draft),
              Self.matchesCommit(liveBefore, overlayID: request.overlayID, token: owned.token) else {
            _ = markDrift(planID: owned.token.planID, live: liveBefore, code: "stale_overlay")
            throw .overlayMismatch(expected: request.overlayID, actual: liveBefore.currentOverlayID)
        }
        return owned
    }

    private func finalizeUndo(
        planID: String,
        record: PlanRecord,
        overlayID: UInt64,
        liveAfter: ProObservabilityEngineState
    ) throws(ProSurgeryError) -> SurgeryReconciledStatus {
        try verifyLiveModelIdentity(liveAfter, token: record.token, planID: planID)
        let stillActive = liveAfter.currentOverlayID == overlayID
            || liveAfter.activeOverlays.contains(where: { $0.id == overlayID })
        guard !stillActive else {
            updatePlan(planID) { $0.lastErrorCode = "undo_not_applied" }
            throw .staleUndo(expected: liveAfter.currentOverlayID, requested: overlayID)
        }
        updatePlan(planID) { $0.state = .undone; $0.lastErrorCode = nil }
        return makeStatus(for: planID, live: liveAfter)
    }
}

extension ProSurgeryOwnerActor {
    private func validateGateRequest(_ request: SurgeryGateRequest) throws(ProSurgeryError) -> PlanRecord {
        guard request.maxKLThreshold.isFinite, request.maxKLThreshold > 0 else {
            throw .invalidRequest("invalid_gate_threshold")
        }
        guard inFlightKey == nil else { throw .busy }
        guard let record = plans[request.planID] else { throw .planNotFound(request.planID) }
        guard record.token.sessionID == request.sessionID else { throw .sessionMismatch }
        let eligible = record.state == .appliedPendingGate || record.state == .gateFailedReversible
        guard record.appliedOverlayID == request.overlayID, eligible else {
            throw .overlayMismatch(expected: record.appliedOverlayID, actual: request.overlayID)
        }
        return record
    }

    private func reconcileAfterApplyFailure(planID: String, error: ProSurgeryError) async -> SurgeryReconciledStatus {
        let live: ProObservabilityEngineState? = await withTaskCancellationShield { try? await backend.liveEngineState() }
        guard let live else {
            updatePlan(planID) { $0.state = .uncertainReconcileRequired; $0.lastErrorCode = error.wireCode }
            return fallbackStatus(planID: planID, code: error.wireCode)
        }
        reconcileReadOnlyRecord(planID: planID, live: live, failure: error, isStatusRead: false)
        return makeStatus(for: planID, live: live)
    }

    private func reconcileAfterGateFailure(planID: String) async {
        let live: ProObservabilityEngineState? = await withTaskCancellationShield { try? await backend.liveEngineState() }
        guard let live else { return }
        reconcileReadOnlyRecord(planID: planID, live: live, isStatusRead: true)
    }

    private func reconcileReadOnlyRecord(
        planID: String, live: ProObservabilityEngineState, failure: ProSurgeryError? = nil, isStatusRead: Bool
    ) {
        guard var record = plans[planID] else { return }
        let before = (record.state, record.appliedOverlayID, record.gate, record.lastErrorCode)
        let sameModel = Self.sameBoundModel(live, token: record.token)
        switch record.state {
        case .planned: reconcilePlannedRecord(&record, live: live, sameModel: sameModel)
        case .applying, .uncertainReconcileRequired:
            reconcileInFlightRecord(&record, live: live, sameModel: sameModel, failure: failure, isStatusRead: isStatusRead)
        case .appliedPendingGate, .gatePassed, .gateFailedReversible:
            reconcileAppliedRecord(&record, live: live, sameModel: sameModel)
        case .undone, .expired, .rejected, .reconciledDrift: break
        }
        let after = (record.state, record.appliedOverlayID, record.gate, record.lastErrorCode)
        if before != after { record.mutationGeneration &+= 1; plans[planID] = record }
    }

    private func reconcilePlannedRecord(_ record: inout PlanRecord, live: ProObservabilityEngineState, sameModel: Bool) {
        if clockMs() > record.token.expiresAtMs {
            record.state = .expired
            record.lastErrorCode = "plan_expired"
        } else if !sameModel || live.currentOverlayID != record.token.expectedCurrentOverlayID {
            record.state = .reconciledDrift
            record.lastErrorCode = sameModel ? "stale_overlay" : "stale_generation"
        }
    }

    private func reconcileInFlightRecord(
        _ record: inout PlanRecord,
        live: ProObservabilityEngineState,
        sameModel: Bool,
        failure: ProSurgeryError?,
        isStatusRead: Bool
    ) {
        if !sameModel {
            record.state = .reconciledDrift
            record.lastErrorCode = "stale_generation"
            return
        }
        if let matched = Self.matchingOverlay(for: record, in: live) {
            record.appliedOverlayID = matched.id
            record.state = .appliedPendingGate
            record.lastErrorCode = nil
            Self.syncGateOutcome(matched.gate, into: &record)
            return
        }
        if isStatusRead && record.state == .applying { return }
        let definiteRejection = Self.isDefinitePreCommitRejection(failure)
            && live.currentOverlayID == record.token.expectedCurrentOverlayID
        record.state = definiteRejection ? .rejected : .uncertainReconcileRequired
        record.lastErrorCode = failure?.wireCode ?? record.lastErrorCode
    }

    private func reconcileAppliedRecord(_ record: inout PlanRecord, live: ProObservabilityEngineState, sameModel: Bool) {
        if !sameModel {
            record.state = .reconciledDrift
            record.lastErrorCode = "stale_generation"
            return
        }
        guard let applied = record.appliedOverlayID else { return }
        guard let entry = live.activeOverlays.first(where: { $0.id == applied }) else {
            record.state = .undone
            record.lastErrorCode = nil
            return
        }
        guard Self.matchesCommit(live, overlayID: applied, token: record.token),
              Self.entryMatchesDraft(entry, draft: record.draft) else {
            record.state = .reconciledDrift
            record.lastErrorCode = "stale_overlay"
            return
        }
        Self.syncGateOutcome(entry.gate, into: &record)
    }

    private static func isDefinitePreCommitRejection(_ error: ProSurgeryError?) -> Bool {
        switch error {
        case .invalidRequest, .generationMismatch, .revisionMismatch,
             .overlayMismatch, .staleUndo, .digestMismatch, .sessionMismatch:
            true
        case .none, .hostUnavailable, .researchToolsDisabled, .planNotFound,
             .planExpired, .planAlreadyConsumed, .busy, .planCapacityExceeded,
             .uncertainReconcileRequired, .backendFailed:
            false
        }
    }
}

extension ProSurgeryOwnerActor {
    private static func sameBoundModel(_ live: ProObservabilityEngineState, token: SurgeryPlanToken) -> Bool {
        live.modelLoaded && live.modelID == token.modelID
            && live.modelGeneration == token.modelGeneration && live.baseWeightRevision == token.baseWeightRevision
    }

    private static func isReversibleState(_ state: SurgeryPlanState) -> Bool {
        state == .appliedPendingGate || state == .gatePassed || state == .gateFailedReversible
    }

    private static func entryMatchesDraft(_ entry: SurgeryOverlayEntry, draft: SurgeryDraft) -> Bool {
        entry.kind == draft.kind
            && entry.target == draft.target.trimmingCharacters(in: .whitespacesAndNewlines)
            && entry.scale == draft.scale
            && entry.note == draft.note.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private static func matchesCommit(_ live: ProObservabilityEngineState, overlayID: UInt64, token: SurgeryPlanToken) -> Bool {
        guard let commit = live.overlayCommits[overlayID] else { return false }
        return commit.planID == token.planID && commit.ownerSessionID == token.sessionID
    }

    private static func matchingOverlay(for record: PlanRecord, in live: ProObservabilityEngineState) -> SurgeryOverlayEntry? {
        for (overlayID, commit) in live.overlayCommits where commit.planID == record.token.planID {
            guard commit.ownerSessionID == record.token.sessionID,
                  let entry = live.activeOverlays.first(where: { $0.id == overlayID }),
                  entryMatchesDraft(entry, draft: record.draft)
            else { return nil }
            return entry
        }
        return nil
    }

    private static func syncGateOutcome(_ gate: SurgeryGateOutcome, into record: inout PlanRecord) {
        switch gate.status {
        case .pending:
            if record.gate != nil {
                record.gate = nil
                record.state = .appliedPendingGate
                record.lastErrorCode = "gate_pending_reconciliation"
            }
        case .passed:
            record.gate = gate; record.state = .gatePassed; record.lastErrorCode = nil
        case .failed:
            record.gate = gate; record.state = .gateFailedReversible; record.lastErrorCode = "gate_failed_reversible"
        }
    }

    private func updatePlan(_ planID: String, _ mutate: (inout PlanRecord) -> Void) {
        guard var record = plans[planID] else { return }
        mutate(&record)
        record.mutationGeneration &+= 1
        plans[planID] = record
    }

    private func markDrift(planID: String, live: ProObservabilityEngineState, code: String) -> SurgeryReconciledStatus {
        updatePlan(planID) { $0.state = .reconciledDrift; $0.lastErrorCode = code }
        return makeStatus(for: planID, live: live)
    }

    private func makeStatus(for planID: String, live: ProObservabilityEngineState) -> SurgeryReconciledStatus {
        guard let record = plans[planID] else { return fallbackStatus(planID: planID, code: "plan_not_found") }
        let reversible = Self.sameBoundModel(live, token: record.token)
            && record.appliedOverlayID != nil && live.currentOverlayID == record.appliedOverlayID
            && Self.isReversibleState(record.state)
        return SurgeryReconciledStatus(
            target: SurgeryStatusTarget(planID: record.token.planID, sessionID: record.token.sessionID, state: record.state, modelID: record.token.modelID, reconciledAtMs: clockMs()),
            revisions: SurgeryRevisionPair(modelGeneration: record.token.modelGeneration, liveModelGeneration: live.modelGeneration, baseWeightRevision: record.token.baseWeightRevision, liveBaseWeightRevision: live.baseWeightRevision),
            overlay: SurgeryOverlayStatus(appliedOverlayID: record.appliedOverlayID, liveCurrentOverlayID: live.currentOverlayID, reversible: reversible, gate: record.gate, errorCode: record.lastErrorCode)
        )
    }

    private func fallbackStatus(planID: String, code: String) -> SurgeryReconciledStatus {
        let token = plans[planID]?.token
        return SurgeryReconciledStatus(
            target: SurgeryStatusTarget(planID: planID, sessionID: token?.sessionID ?? "", state: .uncertainReconcileRequired, modelID: token?.modelID ?? "", reconciledAtMs: clockMs()),
            revisions: SurgeryRevisionPair(modelGeneration: token?.modelGeneration ?? 0, liveModelGeneration: 0, baseWeightRevision: token?.baseWeightRevision ?? "", liveBaseWeightRevision: ""),
            overlay: SurgeryOverlayStatus(appliedOverlayID: plans[planID]?.appliedOverlayID, liveCurrentOverlayID: nil, reversible: false, gate: plans[planID]?.gate, errorCode: code)
        )
    }
}
