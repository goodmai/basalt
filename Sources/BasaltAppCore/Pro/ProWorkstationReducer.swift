import BasaltCore
import Foundation

public enum ProWorkstationSection: String, CaseIterable, Sendable, Equatable, Hashable, Identifiable {
    case weightSurgery
    case observability
    case rawCompose
    case auditCenter

    public var id: String { rawValue }

    public var titleKey: String {
        switch self {
        case .weightSurgery: "Weight Surgery"
        case .observability: "Observability"
        case .rawCompose: "Raw YAML IDE"
        case .auditCenter: "Audit Center"
        }
    }
}

public struct ProWorkstationState: Sendable, Equatable {
    public var mode: UIExperienceMode
    public var selectedSection: ProWorkstationSection
    public var ledger: SurgeryOverlayLedger
    public var draft: SurgeryDraft
    public var compose: RawComposeEditorState
    public var auditRecords: [AuditMethodRecord]
    public var auditFilter: AuditCenterFilter
    public var gateThresholdKL: Double
    public var remoteOperationsAvailable: Bool
    public var isBusy: Bool
    public var requestGeneration: UInt64
    public var activeRequestGeneration: UInt64? {
        didSet { if activeRequestGeneration != oldValue { pendingUndoID = nil } }
    }
    var pendingUndoID: UInt64?
    public var activeComposeGeneration: UInt64?
    public var statusKey: String?
    public var statusDetail: String?
    public var problemKey: String?

    public init(
        mode: UIExperienceMode = .simple,
        selectedSection: ProWorkstationSection = .weightSurgery,
        ledger: SurgeryOverlayLedger = SurgeryOverlayLedger(),
        draft: SurgeryDraft = SurgeryDraft(),
        compose: RawComposeEditorState = RawComposeEditorState(),
        auditRecords: [AuditMethodRecord] = AuditMethodCatalog.all
    ) {
        self.mode = mode
        self.selectedSection = selectedSection
        self.ledger = ledger
        self.draft = draft
        self.compose = compose
        self.auditRecords = auditRecords
        self.auditFilter = AuditCenterFilter()
        self.gateThresholdKL = 0.05
        self.remoteOperationsAvailable = true
        self.isBusy = false
        self.requestGeneration = 0
        self.activeRequestGeneration = nil
        self.activeComposeGeneration = nil
        self.statusKey = nil
        self.statusDetail = nil
        self.problemKey = nil
    }

    public var canInspectSurgery: Bool { mode.policy.allows(.inspector) }
    public var canEditRawCompose: Bool { mode.policy.allows(.rawCompose) }
    public var canAccessWorkstation: Bool { canInspectSurgery && canEditRawCompose }
    public var auditSummary: AuditCenterSummary { AuditCenterSummary(records: auditRecords, filter: auditFilter) }
}

public enum ProWorkstationAction: Sendable, Equatable {
    case setMode(UIExperienceMode)
    case selectSection(ProWorkstationSection)
    case updateDraft(SurgeryDraft)
    case applySurgery
    case overlaySubmitted(SurgeryDraft, generation: UInt64)
    case requestGateCheck(id: UInt64)
    case gateCheckCompleted(id: UInt64, maxKL: Double, summary: String, generation: UInt64)
    case undoTopOverlay
    case undoOverlay(id: UInt64)
    case overlayUndone(id: UInt64, generation: UInt64)
    case updateComposeBuffer(String)
    case updateComposeProfilePath(String)
    case updateComposeModelName(String)
    case applyCompose
    case composeApplied(path: String, content: String, generation: UInt64)
    case revertCompose
    case updateAuditFilter(AuditCenterFilter)
    case loadAudits([AuditMethodRecord])
    case setAuditVerdict(methodID: String, verdict: AuditVerdict)
    case operationFailed(errorKey: String, generation: UInt64)

    public static func loadAudits(
        from audits: [AggregateAudit],
        base: [AuditMethodRecord] = AuditMethodCatalog.all,
        verdicts: [String: AuditVerdict] = [:]
    ) -> ProWorkstationAction {
        .loadAudits(AuditCenterSummary.applying(audits, to: base, verdicts: verdicts))
    }
}

public enum ProWorkstationEffect: Sendable, Equatable {
    case submitOverlay(SurgeryDraft, generation: UInt64)
    case runGateCheck(id: UInt64, thresholdKL: Double, generation: UInt64)
    case undoOverlay(id: UInt64, generation: UInt64)
    case applyComposeYAML(path: String, content: String, generation: UInt64)
    case refreshAudits
}

public struct ProWorkstationClient: Sendable {
    public typealias SubmitOverlayFn = @Sendable (SurgeryDraft) async throws -> Void
    public typealias GateCheckFn = @Sendable (UInt64, Double) async throws -> (maxKL: Double, summary: String)
    public typealias UndoOverlayFn = @Sendable (UInt64) async throws -> Void
    public typealias ApplyComposeFn = @Sendable (String, String) async throws -> Void

    public var submitOverlay: SubmitOverlayFn
    public var runGateCheck: GateCheckFn
    public var undoOverlay: UndoOverlayFn
    public var applyComposeYAML: ApplyComposeFn

    public init(
        submitOverlay: @escaping SubmitOverlayFn,
        runGateCheck: @escaping GateCheckFn,
        undoOverlay: @escaping UndoOverlayFn,
        applyComposeYAML: @escaping ApplyComposeFn
    ) {
        self.submitOverlay = submitOverlay
        self.runGateCheck = runGateCheck
        self.undoOverlay = undoOverlay
        self.applyComposeYAML = applyComposeYAML
    }
}

public enum ProWorkstationReducer {
    private static let modeDeniedKey = "pro.error.mode_required"

    public static func handler(
        client: ProWorkstationClient
    ) -> @Sendable (ProWorkstationEffect) -> EffectRun<ProWorkstationAction> {
        { effect in
            switch effect {
            case .submitOverlay(let draft, let generation):
                runEffect(id: "pro-submit-overlay", generation: generation) {
                    try await client.submitOverlay(draft)
                    return .overlaySubmitted(draft, generation: generation)
                }
            case .runGateCheck(let id, let thresholdKL, let generation):
                runEffect(id: "pro-gate-check", generation: generation) {
                    let outcome = try await client.runGateCheck(id, thresholdKL)
                    return .gateCheckCompleted(id: id, maxKL: outcome.maxKL, summary: outcome.summary, generation: generation)
                }
            case .undoOverlay(let id, let generation):
                runEffect(id: "pro-undo-overlay", generation: generation) {
                    try await client.undoOverlay(id)
                    return .overlayUndone(id: id, generation: generation)
                }
            case .applyComposeYAML(let path, let content, let generation):
                runEffect(id: "pro-apply-compose", generation: generation) {
                    try await client.applyComposeYAML(path, content)
                    return .composeApplied(path: path, content: content, generation: generation)
                }
            case .refreshAudits:
                .none
            }
        }
    }

    private static func runEffect(
        id: String,
        generation: UInt64,
        operation: @escaping @Sendable () async throws -> ProWorkstationAction
    ) -> EffectRun<ProWorkstationAction> {
        .run(id: id) { send in
            do {
                let action = try await operation()
                if !Task.isCancelled { await send(action) }
            } catch {
                if !Task.isCancelled { await send(.operationFailed(errorKey: "pro.error.operation_failed", generation: generation)) }
            }
        }
    }

    public static func reduce(_ state: inout ProWorkstationState, _ action: ProWorkstationAction) -> [ProWorkstationEffect] {
        switch action {
        case .setMode(let mode):
            state.mode = mode
            state.requestGeneration &+= 1
            state.activeRequestGeneration = nil
            state.activeComposeGeneration = nil
            state.isBusy = false
            if state.canAccessWorkstation, state.problemKey == modeDeniedKey { state.problemKey = nil }
            return []
        case .selectSection(let section):
            let capability: ModeCapabilityPolicy.Capability = section == .rawCompose ? .rawCompose : .inspector
            guard requireCapability(capability, state: &state) else { return [] }
            state.selectedSection = section
            return []
        case .updateDraft, .applySurgery, .overlaySubmitted, .requestGateCheck, .gateCheckCompleted, .undoTopOverlay, .undoOverlay, .overlayUndone:
            guard requireCapability(.inspector, state: &state) else { return [] }
            return reduceSurgery(&state, action)
        case .updateComposeBuffer, .updateComposeProfilePath, .updateComposeModelName, .applyCompose, .composeApplied, .revertCompose:
            guard requireCapability(.rawCompose, state: &state) else { return [] }
            return reduceCompose(&state, action)
        case .updateAuditFilter, .loadAudits, .setAuditVerdict:
            guard requireCapability(.inspector, state: &state) else { return [] }
            return reduceAudit(&state, action)
        case .operationFailed(let errorKey, let generation):
            guard state.activeRequestGeneration == generation else { return [] }
            state.isBusy = false
            state.activeRequestGeneration = nil
            state.activeComposeGeneration = nil
            state.statusKey = nil
            state.statusDetail = nil
            state.problemKey = errorKey
            return []
        }
    }
}

private extension ProWorkstationReducer {
    static func requireCapability(_ capability: ModeCapabilityPolicy.Capability, state: inout ProWorkstationState) -> Bool {
        guard state.mode.policy.allows(capability) else {
            state.isBusy = false
            state.activeRequestGeneration = nil
            state.activeComposeGeneration = nil
            state.problemKey = modeDeniedKey
            state.statusKey = nil
            return false
        }
        return true
    }

    static func beginRequest(_ state: inout ProWorkstationState, statusKey: String, isCompose: Bool = false) -> UInt64 {
        state.requestGeneration &+= 1
        let generation = state.requestGeneration
        state.activeRequestGeneration = generation
        state.activeComposeGeneration = isCompose ? generation : nil
        state.isBusy = true
        state.problemKey = nil
        state.statusKey = statusKey
        state.statusDetail = nil
        return generation
    }

    static func invalidateActiveComposeIfNeeded(_ state: inout ProWorkstationState) {
        guard let composeGen = state.activeComposeGeneration,
              state.activeRequestGeneration == composeGen else { return }
        state.requestGeneration &+= 1
        state.activeRequestGeneration = nil
        state.activeComposeGeneration = nil
        state.isBusy = false
        state.statusKey = nil
        state.statusDetail = nil
    }
}

private extension ProWorkstationReducer {
    static func reduceSurgery(_ state: inout ProWorkstationState, _ action: ProWorkstationAction) -> [ProWorkstationEffect] {
        switch action {
        case .updateDraft(let draft):
            state.draft = draft
            state.problemKey = nil
            return []
        case .applySurgery:
            guard state.remoteOperationsAvailable else { state.problemKey = "pro.error.backend_unavailable"; return [] }
            if let error = SurgeryOverlayLedger.validate(state.draft) { state.problemKey = error.errorKey; return [] }
            let gen = beginRequest(&state, statusKey: "pro.status.submitting")
            return [.submitOverlay(state.draft, generation: gen)]
        case .overlaySubmitted(let draft, let generation):
            return handleOverlaySubmitted(&state, draft: draft, generation: generation)
        case .requestGateCheck(let id):
            return handleGateRequest(&state, id: id)
        case .gateCheckCompleted(let id, let maxKL, let summary, let generation):
            return handleGateCompletion(&state, id: id, maxKL: maxKL, summary: summary, generation: generation)
        case .undoTopOverlay:
            return handleUndoRequest(&state, id: state.ledger.top?.id)
        case .undoOverlay(let id):
            return handleUndoRequest(&state, id: id)
        case .overlayUndone(let id, let generation):
            return handleOverlayUndone(&state, id: id, generation: generation)
        default:
            return []
        }
    }

    static func handleOverlaySubmitted(_ state: inout ProWorkstationState, draft: SurgeryDraft, generation: UInt64) -> [ProWorkstationEffect] {
        guard state.activeRequestGeneration == generation else { return [] }
        state.activeRequestGeneration = nil
        state.isBusy = false
        do {
            let entry = try state.ledger.apply(draft)
            state.problemKey = nil
            state.statusKey = "pro.status.overlay_applied"
            state.statusDetail = "#\(entry.id)"
        } catch {
            state.problemKey = error.errorKey
            state.statusKey = nil
        }
        return []
    }

    static func handleGateRequest(_ state: inout ProWorkstationState, id: UInt64) -> [ProWorkstationEffect] {
        guard state.remoteOperationsAvailable else { state.problemKey = "pro.error.backend_unavailable"; return [] }
        guard state.ledger.entries.contains(where: { $0.id == id }) else {
            state.problemKey = SurgeryValidationError.missingOverlay(id).errorKey
            return []
        }
        let gen = beginRequest(&state, statusKey: "pro.status.checking_gate")
        return [.runGateCheck(id: id, thresholdKL: state.gateThresholdKL, generation: gen)]
    }

    static func handleOverlayUndone(_ state: inout ProWorkstationState, id: UInt64, generation: UInt64) -> [ProWorkstationEffect] {
        guard state.activeRequestGeneration == generation, state.pendingUndoID == id else { return [] }
        state.activeRequestGeneration = nil
        state.isBusy = false
        do {
            let removed = try state.ledger.undo(id: id)
            let rolledBack = removed.gate.status == .failed
            state.problemKey = rolledBack ? "pro.error.gate_failed_rolled_back" : nil
            state.statusKey = rolledBack ? nil : "pro.status.overlay_undone"
            state.statusDetail = "#\(removed.id)"
        } catch {
            state.problemKey = error.errorKey
        }
        return []
    }

    static func handleGateCompletion(
        _ state: inout ProWorkstationState,
        id: UInt64,
        maxKL: Double,
        summary: String,
        generation: UInt64
    ) -> [ProWorkstationEffect] {
        guard state.activeRequestGeneration == generation else { return [] }
        state.activeRequestGeneration = nil
        state.isBusy = false
        do {
            let entry = try state.ledger.recordGateCheck(id: id, maxKL: maxKL, threshold: state.gateThresholdKL, summary: summary)
            if entry.gate.status == .passed {
                state.problemKey = nil
                state.statusKey = "pro.status.gate_passed"
                state.statusDetail = "#\(id)"
                return []
            }
            if state.ledger.top?.id == id {
                return handleUndoRequest(&state, id: id)
            }
            state.problemKey = "pro.error.gate_failed_unwind_first"
            state.statusDetail = "#\(id)"
            return []
        } catch {
            state.problemKey = error.errorKey
            return []
        }
    }

    static func handleUndoRequest(_ state: inout ProWorkstationState, id: UInt64?) -> [ProWorkstationEffect] {
        guard state.remoteOperationsAvailable else { state.problemKey = "pro.error.backend_unavailable"; return [] }
        guard let last = state.ledger.top else { state.problemKey = SurgeryValidationError.emptyUndoStack.errorKey; return [] }
        let targetID = id ?? last.id
        guard last.id == targetID else {
            state.problemKey = SurgeryValidationError.nonTopOverlay(expected: last.id, requested: targetID).errorKey
            return []
        }
        let gen = beginRequest(&state, statusKey: "pro.status.submitting")
        state.pendingUndoID = targetID
        state.statusDetail = "#\(targetID)"
        return [.undoOverlay(id: targetID, generation: gen)]
    }
}

private extension ProWorkstationReducer {
    static func reduceCompose(_ state: inout ProWorkstationState, _ action: ProWorkstationAction) -> [ProWorkstationEffect] {
        switch action {
        case .updateComposeBuffer(let buffer):
            state.compose.buffer = buffer
            state.problemKey = nil
            invalidateActiveComposeIfNeeded(&state)
            return []
        case .updateComposeProfilePath(let path):
            state.compose.profilePath = path
            invalidateActiveComposeIfNeeded(&state)
            return []
        case .updateComposeModelName(let model):
            state.compose.modelName = model
            return []
        case .applyCompose:
            guard state.remoteOperationsAvailable else { state.problemKey = "pro.error.backend_unavailable"; return [] }
            guard !state.compose.hasErrors else { state.problemKey = "pro.error.yaml_invalid"; return [] }
            let gen = beginRequest(&state, statusKey: "pro.status.applying_compose", isCompose: true)
            return [.applyComposeYAML(path: state.compose.profilePath, content: state.compose.buffer, generation: gen)]
        case .composeApplied(let path, let content, let generation):
            guard state.activeComposeGeneration == generation,
                  state.activeRequestGeneration == generation,
                  state.compose.profilePath == path,
                  state.compose.buffer == content else { return [] }
            state.activeRequestGeneration = nil
            state.activeComposeGeneration = nil
            state.isBusy = false
            guard state.compose.markApplied() else {
                state.problemKey = "pro.error.yaml_invalid"
                state.statusKey = nil
                return []
            }
            state.problemKey = nil
            state.statusKey = "pro.status.compose_applied"
            state.statusDetail = nil
            return []
        case .revertCompose:
            invalidateActiveComposeIfNeeded(&state)
            state.compose.revertToApplied()
            state.problemKey = nil
            state.statusKey = "pro.status.compose_reverted"
            state.statusDetail = nil
            return []
        default:
            return []
        }
    }

    static func reduceAudit(_ state: inout ProWorkstationState, _ action: ProWorkstationAction) -> [ProWorkstationEffect] {
        switch action {
        case .updateAuditFilter(let filter):
            state.auditFilter = filter
            return []
        case .loadAudits(let records):
            state.auditRecords = records
            state.isBusy = false
            state.problemKey = nil
            return []
        case .setAuditVerdict(let methodID, let verdict):
            guard let index = state.auditRecords.firstIndex(where: { $0.id == methodID }) else { return [] }
            state.auditRecords[index].verdict = verdict
            return []
        default:
            return []
        }
    }
}
