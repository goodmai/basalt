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
        if let validation = SurgeryOverlayLedger.validate(draft) {
            throw .invalidRequest(validation.errorKey)
        }
        let scale = Float(draft.scale)
        guard scale.isFinite, scale != 0 else {
            throw .invalidRequest(SurgeryValidationError.invalidScale.errorKey)
        }
        let target = draft.target.trimmingCharacters(in: .whitespacesAndNewlines)
        return WeightDelta(tensor: target, values: [1.0], scale: scale)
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

    static func makeGateRequest(thresholdKL: Double) throws(ProSurgeryError) -> GateRequest {
        guard thresholdKL.isFinite, thresholdKL > 0 else {
            throw .invalidRequest("invalid_gate_threshold")
        }
        let capped = min(thresholdKL, Double(Float.greatestFiniteMagnitude))
        return GateRequest(heldOut: [defaultGatePrompt], maxKL: Float(capped))
    }

    static func computeGateOutcome(report: GateReport, thresholdKL: Double) -> SurgeryGateOutcome {
        guard let compare = report.compare, !compare.rows.isEmpty else {
            return SurgeryGateOutcome(
                status: .failed,
                maxKL: nil,
                summary: "no_compare_rows"
            )
        }
        return computeGateOutcome(report: compare, thresholdKL: thresholdKL)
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
    private let researchTools: Bool
    private var lastIdentity: LiveProSurgeryCore.ModelIdentity?
    private var modelGeneration: UInt64 = 0
    private var overlayRecords: [UInt64: LiveProSurgeryCore.OverlayRecord] = [:]

    init(orchestrator: any ModelOrchestrating, researchTools: Bool = true) {
        self.orchestrator = orchestrator
        self.researchTools = researchTools
    }

    func liveEngineState() async throws(ProSurgeryError) -> ProObservabilityEngineState {
        guard let coherent = try await readCoherentState() else {
            throw .generationMismatch(expected: modelGeneration, actual: modelGeneration &+ 1)
        }
        return buildEngineState(from: coherent)
    }

    func applyOverlay(
        plan: SurgeryPlanToken,
        draft: SurgeryDraft,
        precondition: SurgeryMutationPrecondition
    ) async throws(ProSurgeryError) -> SurgeryOverlayEntry {
        guard researchTools else {
            throw .researchToolsDisabled(tool: draft.kind.mcpToolName)
        }
        let liveBefore = try await liveEngineState()
        try LiveProSurgeryCore.verifyPrecondition(precondition, live: liveBefore)
        let delta = try LiveProSurgeryCore.makeWeightDelta(draft: draft)
        let info: OverlayInfo = try await runExclusive { (model: any ModelResearch) async throws(BasaltError) -> Result<OverlayInfo, ProSurgeryError> in
            do throws(ProSurgeryError) {
                _ = try await self.verifyExclusivePrecondition(model: model, precondition: precondition)
            } catch let failure {
                return .failure(failure)
            }
            return .success(try await model.applyDelta(delta))
        }
        guard let overlayID = UInt64(exactly: info.id.rawValue) else {
            throw .uncertainReconcileRequired(planID: plan.planID)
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
        guard researchTools else {
            throw .researchToolsDisabled(tool: "gate_check")
        }
        let request = try LiveProSurgeryCore.makeGateRequest(thresholdKL: thresholdKL)
        let liveBefore = try await liveEngineState()
        try LiveProSurgeryCore.verifyPrecondition(precondition, live: liveBefore)
        guard let overlayID = precondition.expectedOverlayID else {
            throw .overlayMismatch(expected: nil, actual: liveBefore.currentOverlayID)
        }
        guard Int(exactly: overlayID) != nil else {
            throw .invalidRequest("invalid_overlay_id")
        }
        let report: GateReport = try await runExclusive { (model: any ModelResearch) async throws(BasaltError) -> Result<GateReport, ProSurgeryError> in
            do throws(ProSurgeryError) {
                _ = try await self.verifyExclusivePrecondition(model: model, precondition: precondition)
            } catch let failure {
                return .failure(failure)
            }
            guard let lab = model as? any ModelLab else {
                return .failure(.invalidRequest("quality gate is not available on this engine"))
            }
            return .success(try await lab.gate(request))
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
        guard researchTools else {
            throw .researchToolsDisabled(tool: "overlay_undo")
        }
        let liveBefore = try await liveEngineState()
        try LiveProSurgeryCore.verifyPrecondition(precondition, live: liveBefore)
        guard let overlayID = precondition.expectedOverlayID else {
            throw .staleUndo(expected: liveBefore.currentOverlayID, requested: 0)
        }
        guard let rawID = Int(exactly: overlayID) else {
            throw .invalidRequest("invalid_overlay_id")
        }
        let targetID = OverlayID(rawValue: rawID)
        _ = try await runExclusive { (model: any ModelResearch) async throws(BasaltError) -> Result<Bool, ProSurgeryError> in
            do throws(ProSurgeryError) {
                _ = try await self.verifyExclusivePrecondition(model: model, precondition: precondition)
            } catch let failure {
                return .failure(failure)
            }
            try await model.undo(targetID)
            return .success(true)
        }
        if modelGeneration == precondition.modelGeneration {
            overlayRecords.removeValue(forKey: overlayID)
        }
        return try await liveEngineState()
    }
}

extension LiveProSurgeryBackend {
    private func runExclusive<T: Sendable>(
        _ body: @Sendable (any ModelResearch) async throws(BasaltError) -> Result<T, ProSurgeryError>
    ) async throws(ProSurgeryError) -> T {
        let result: Result<T, ProSurgeryError>
        do throws(BasaltError) {
            result = try await orchestrator.researchIfIdle(body)
        } catch let failure {
            throw LiveProSurgeryCore.mapError(failure)
        }
        switch result {
        case .success(let value):
            return value
        case .failure(let failure):
            throw failure
        }
    }

    private func verifyExclusivePrecondition(
        model: any ModelResearch,
        precondition: SurgeryMutationPrecondition
    ) async throws(ProSurgeryError) -> ProObservabilityEngineState {
        guard let coherent = try await readCoherentState(directModel: model) else {
            throw .generationMismatch(expected: modelGeneration, actual: modelGeneration &+ 1)
        }
        let live = buildEngineState(from: coherent)
        try LiveProSurgeryCore.verifyPrecondition(precondition, live: live)
        return live
    }

    private func buildEngineState(
        from coherent: (
            identity: LiveProSurgeryCore.ModelIdentity,
            overlays: [OverlayInfo],
            generation: UInt64
        )
    ) -> ProObservabilityEngineState {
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

    private func readLiveOverlays(loaded: Bool) async throws(ProSurgeryError) -> [OverlayInfo] {
        guard loaded, researchTools, await orchestrator.supportsResearchTools else { return [] }
        do throws(BasaltError) {
            return try await orchestrator.research { (model: any ModelResearch) async throws(BasaltError) -> [OverlayInfo] in
                await model.overlays()
            }
        } catch let failure {
            throw LiveProSurgeryCore.mapError(failure)
        }
    }

    private func readCoherentState(
        directModel: (any ModelResearch)? = nil
    ) async throws(ProSurgeryError) -> (
        identity: LiveProSurgeryCore.ModelIdentity,
        overlays: [OverlayInfo],
        generation: UInt64
    )? {
        for _ in 0 ..< 3 {
            let before = await captureIdentity()
            let overlays: [OverlayInfo]
            if let directModel {
                overlays = before.loaded ? await directModel.overlays() : []
            } else {
                overlays = try await readLiveOverlays(loaded: before.loaded)
            }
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
