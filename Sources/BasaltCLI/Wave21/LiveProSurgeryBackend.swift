import BasaltCore
import Foundation

enum LiveProSurgeryCore {
    static let defaultGatePrompt = "The capital of France is"
    static let defaultGateMaxTokens = 8

    struct ModelIdentity: Equatable, Sendable {
        let modelID: String
        let modelPath: String
        let modelEpoch: Int
        let modelInfo: String
        let loaded: Bool
        let adapterNames: [String]
        let dkeOverlayNames: [String]
    }

    struct OverlayRecord: Sendable {
        var entry: SurgeryOverlayEntry
        let commit: SurgeryOverlayCommit
    }

    static func baseWeightRevision(
        displayModelID: String,
        modelPath: String,
        modelEpoch: Int,
        loaded: Bool
    ) -> String {
        guard loaded else { return "" }
        return CanonicalManifestDigest.sha256Hex(
            of: Data("\(displayModelID)::\(modelPath)::\(modelEpoch)".utf8)
        )
    }

    static func makeWeightDelta(draft: SurgeryDraft) throws(ProSurgeryError) -> WeightDelta {
        guard draft.kind == .weightsDelta else {
            throw .invalidRequest("unsupported_operation")
        }
        let target = draft.target.trimmingCharacters(in: .whitespacesAndNewlines)
        return WeightDelta(tensor: target, values: [1.0], scale: Float(draft.scale))
    }

    static func verifyPrecondition(
        _ precondition: SurgeryMutationPrecondition,
        live: ProObservabilityEngineState
    ) throws(ProSurgeryError) {
        guard live.modelLoaded else {
            throw .invalidRequest("model_not_loaded")
        }
        guard live.modelGeneration == precondition.modelGeneration, live.modelID == precondition.modelID else {
            throw .generationMismatch(expected: precondition.modelGeneration, actual: live.modelGeneration)
        }
        guard live.baseWeightRevision == precondition.baseWeightRevision else {
            throw .revisionMismatch(expected: precondition.baseWeightRevision, actual: live.baseWeightRevision)
        }
        guard live.currentOverlayID == precondition.expectedOverlayID else {
            throw .overlayMismatch(expected: precondition.expectedOverlayID, actual: live.currentOverlayID)
        }
    }

    static func computeGateOutcome(report: CompareReport, thresholdKL: Double) -> SurgeryGateOutcome {
        let kls = report.rows.map { Double($0.klDivergence) }
        guard !kls.isEmpty, kls.allSatisfy({ $0.isFinite && $0 >= 0 }) else {
            return SurgeryGateOutcome(
                status: .failed,
                maxKL: nil,
                summary: kls.isEmpty ? "no_compare_rows" : "non_finite_kl"
            )
        }
        let maxKL = kls.max() ?? 0
        let status: SurgeryGateStatus = maxKL <= thresholdKL ? .passed : .failed
        let summary = String(format: "max_kl=%.6f threshold=%.6f rows=%d", maxKL, thresholdKL, kls.count)
        return SurgeryGateOutcome(status: status, maxKL: maxKL, summary: summary)
    }

    static func mapError(_ error: BasaltError) -> ProSurgeryError {
        switch error {
        case .modelNotLoaded:
            .invalidRequest("model_not_loaded")
        case .serverBusy:
            .busy
        case .invalidRequestStructure(let details):
            .invalidRequest(details)
        default:
            .backendFailed(error.localizedDescription)
        }
    }
}

actor LiveProSurgeryBackend: ProSurgeryBackend {
    private let orchestrator: any ModelOrchestrating
    private var lastIdentity: LiveProSurgeryCore.ModelIdentity?
    private var modelGeneration: UInt64 = 0
    private var overlayRecords: [UInt64: LiveProSurgeryCore.OverlayRecord] = [:]

    init(orchestrator: any ModelOrchestrating) {
        self.orchestrator = orchestrator
    }

    func liveEngineState() async throws(ProSurgeryError) -> ProObservabilityEngineState {
        guard let coherent = await readCoherentState() else {
            throw .generationMismatch(expected: modelGeneration, actual: modelGeneration &+ 1)
        }
        let displayModelID = LiveProObservabilityHost.sanitizeDisplayModelID(
            modelID: coherent.identity.modelID,
            modelPath: coherent.identity.modelPath
        )
        let revision = LiveProSurgeryCore.baseWeightRevision(
            displayModelID: displayModelID,
            modelPath: coherent.identity.modelPath,
            modelEpoch: coherent.identity.modelEpoch,
            loaded: coherent.identity.loaded
        )
        let projected = reconcileOverlays(coherent.overlays)
        return ProObservabilityEngineState(
            modelID: displayModelID,
            modelLoaded: coherent.identity.loaded,
            modelGeneration: coherent.generation,
            baseWeightRevision: revision,
            currentOverlayID: projected.currentID,
            activeOverlays: projected.entries
        ).withOverlayCommits(projected.commits)
    }

    func applyOverlay(
        plan: SurgeryPlanToken,
        draft: SurgeryDraft,
        precondition: SurgeryMutationPrecondition
    ) async throws(ProSurgeryError) -> SurgeryOverlayEntry {
        let liveBefore = try await liveEngineState()
        try LiveProSurgeryCore.verifyPrecondition(precondition, live: liveBefore)
        let delta = try LiveProSurgeryCore.makeWeightDelta(draft: draft)
        let info: OverlayInfo
        do throws(BasaltError) {
            info = try await orchestrator.researchIfIdle { (model: any ModelResearch) async throws(BasaltError) -> OverlayInfo in
                try await model.applyDelta(delta)
            }
        } catch let failure {
            throw LiveProSurgeryCore.mapError(failure)
        }
        guard let overlayID = UInt64(exactly: info.id.rawValue) else {
            throw .backendFailed("invalid_overlay_id")
        }
        guard modelGeneration == precondition.modelGeneration else {
            throw .uncertainReconcileRequired(planID: plan.planID)
        }
        let entry = SurgeryOverlayEntry(
            id: overlayID,
            kind: draft.kind,
            target: draft.target.trimmingCharacters(in: .whitespacesAndNewlines),
            scale: draft.scale,
            note: draft.note.trimmingCharacters(in: .whitespacesAndNewlines),
            gate: SurgeryGateOutcome()
        )
        let commit = SurgeryOverlayCommit(planID: plan.planID, ownerSessionID: plan.sessionID)
        overlayRecords[overlayID] = LiveProSurgeryCore.OverlayRecord(entry: entry, commit: commit)
        return entry
    }

    func runGateCheck(
        precondition: SurgeryMutationPrecondition,
        thresholdKL: Double
    ) async throws(ProSurgeryError) -> SurgeryGateOutcome {
        guard thresholdKL.isFinite, thresholdKL > 0 else {
            throw .invalidRequest("invalid_gate_threshold")
        }
        let liveBefore = try await liveEngineState()
        try LiveProSurgeryCore.verifyPrecondition(precondition, live: liveBefore)
        guard let overlayID = precondition.expectedOverlayID else {
            throw .overlayMismatch(expected: nil, actual: liveBefore.currentOverlayID)
        }
        guard let rawID = Int(exactly: overlayID) else {
            throw .invalidRequest("invalid_overlay_id")
        }
        let request = CompareRequest(
            prompts: [LiveProSurgeryCore.defaultGatePrompt],
            overlays: [OverlayID(rawValue: rawID)],
            maxTokens: LiveProSurgeryCore.defaultGateMaxTokens
        )
        let report: CompareReport
        do throws(BasaltError) {
            report = try await orchestrator.researchIfIdle { (model: any ModelResearch) async throws(BasaltError) -> CompareReport in
                try await model.compare(request)
            }
        } catch let failure {
            throw LiveProSurgeryCore.mapError(failure)
        }
        guard modelGeneration == precondition.modelGeneration else {
            throw .generationMismatch(expected: precondition.modelGeneration, actual: modelGeneration)
        }
        let outcome = LiveProSurgeryCore.computeGateOutcome(report: report, thresholdKL: thresholdKL)
        if var record = overlayRecords[overlayID] {
            record.entry.gate = outcome
            overlayRecords[overlayID] = record
        }
        return outcome
    }

    func undoOverlay(
        precondition: SurgeryMutationPrecondition
    ) async throws(ProSurgeryError) -> ProObservabilityEngineState {
        let liveBefore = try await liveEngineState()
        try LiveProSurgeryCore.verifyPrecondition(precondition, live: liveBefore)
        guard let overlayID = precondition.expectedOverlayID else {
            throw .staleUndo(expected: liveBefore.currentOverlayID, requested: 0)
        }
        guard let rawID = Int(exactly: overlayID) else {
            throw .invalidRequest("invalid_overlay_id")
        }
        let targetID = OverlayID(rawValue: rawID)
        do throws(BasaltError) {
            try await orchestrator.researchIfIdle { (model: any ModelResearch) async throws(BasaltError) -> Void in
                try await model.undo(targetID)
            }
        } catch let failure {
            throw LiveProSurgeryCore.mapError(failure)
        }
        if modelGeneration == precondition.modelGeneration {
            overlayRecords.removeValue(forKey: overlayID)
        }
        return try await liveEngineState()
    }
}

extension LiveProSurgeryBackend {
    private func captureIdentity() async -> LiveProSurgeryCore.ModelIdentity {
        let modelID = await orchestrator.currentModelId
        let modelPath = await orchestrator.modelPath
        let modelEpoch = await orchestrator.modelEpoch
        let modelInfo = await orchestrator.modelInfo
        let loaded = await orchestrator.isLoaded
        let adapters = await orchestrator.adapterNames
        let dkeOverlays = await orchestrator.dkeOverlayNames
        return LiveProSurgeryCore.ModelIdentity(
            modelID: modelID,
            modelPath: modelPath,
            modelEpoch: modelEpoch,
            modelInfo: modelInfo,
            loaded: loaded,
            adapterNames: adapters,
            dkeOverlayNames: dkeOverlays
        )
    }

    private func readLiveOverlays(loaded: Bool) async -> [OverlayInfo] {
        guard loaded else { return [] }
        do throws(BasaltError) {
            return try await orchestrator.research { (model: any ModelResearch) async throws(BasaltError) -> [OverlayInfo] in
                await model.overlays()
            }
        } catch {
            return []
        }
    }

    private func readCoherentState() async -> (
        identity: LiveProSurgeryCore.ModelIdentity,
        overlays: [OverlayInfo],
        generation: UInt64
    )? {
        for _ in 0 ..< 3 {
            let before = await captureIdentity()
            let overlays = await readLiveOverlays(loaded: before.loaded)
            let after = await captureIdentity()
            if before == after {
                if lastIdentity != after {
                    lastIdentity = after
                    modelGeneration &+= 1
                    overlayRecords.removeAll()
                }
                return (after, overlays, modelGeneration)
            }
        }
        return nil
    }

    private func reconcileOverlays(_ liveOverlays: [OverlayInfo]) -> (
        currentID: UInt64?,
        entries: [SurgeryOverlayEntry],
        commits: [UInt64: SurgeryOverlayCommit]
    ) {
        var liveIDs: Set<UInt64> = []
        var entries: [SurgeryOverlayEntry] = []
        var commits: [UInt64: SurgeryOverlayCommit] = [:]
        var currentID: UInt64?
        for info in liveOverlays {
            guard let id = UInt64(exactly: info.id.rawValue) else { continue }
            liveIDs.insert(id)
            currentID = id
            if let record = overlayRecords[id] {
                entries.append(record.entry)
                commits[id] = record.commit
            }
        }
        overlayRecords = overlayRecords.filter { liveIDs.contains($0.key) }
        return (currentID, entries, commits)
    }
}
