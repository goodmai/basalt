import Foundation

public struct SurgeryModelBinding: Sendable, Codable, Equatable {
    public let modelID: String
    public let modelGeneration: UInt64
    public let baseWeightRevision: String
    public let expectedCurrentOverlayID: UInt64?

    public init(
        modelID: String,
        modelGeneration: UInt64,
        baseWeightRevision: String,
        expectedCurrentOverlayID: UInt64?
    ) {
        self.modelID = modelID
        self.modelGeneration = modelGeneration
        self.baseWeightRevision = baseWeightRevision
        self.expectedCurrentOverlayID = expectedCurrentOverlayID
    }
}

public struct SurgeryPlanToken: Sendable, Codable, Equatable {
    public let planID: String
    public let sessionID: String
    public let modelID: String
    public let modelGeneration: UInt64
    public let baseWeightRevision: String
    public let canonicalOperationDigest: String
    public let expectedCurrentOverlayID: UInt64?
    public let expiresAtMs: Int64

    public init(
        planID: String,
        sessionID: String,
        binding: SurgeryModelBinding,
        canonicalOperationDigest: String,
        expiresAtMs: Int64
    ) {
        self.planID = planID
        self.sessionID = sessionID
        self.modelID = binding.modelID
        self.modelGeneration = binding.modelGeneration
        self.baseWeightRevision = binding.baseWeightRevision
        self.canonicalOperationDigest = canonicalOperationDigest
        self.expectedCurrentOverlayID = binding.expectedCurrentOverlayID
        self.expiresAtMs = expiresAtMs
    }
}

public struct SurgeryPlanRequest: Sendable, Codable, Equatable {
    public let sessionID: String
    public let kind: SurgeryOperationKind
    public let target: String
    public let scale: Double
    public let note: String
    public let ttlMs: Int64?

    public init(
        sessionID: String,
        kind: SurgeryOperationKind,
        target: String,
        scale: Double,
        note: String = "",
        ttlMs: Int64? = nil
    ) {
        self.sessionID = sessionID
        self.kind = kind
        self.target = target
        self.scale = scale
        self.note = note
        self.ttlMs = ttlMs
    }

    public var draft: SurgeryDraft {
        SurgeryDraft(kind: kind, target: target, scale: scale, note: note)
    }
}

public struct SurgeryApplyRequest: Sendable, Codable, Equatable {
    public let planID: String
    public let sessionID: String
    public let canonicalOperationDigest: String
    public let confirmApply: Bool

    public init(
        planID: String,
        sessionID: String,
        canonicalOperationDigest: String,
        confirmApply: Bool
    ) {
        self.planID = planID
        self.sessionID = sessionID
        self.canonicalOperationDigest = canonicalOperationDigest
        self.confirmApply = confirmApply
    }
}

public struct SurgeryGateRequest: Sendable, Codable, Equatable {
    public let planID: String
    public let sessionID: String
    public let overlayID: UInt64
    public let maxKLThreshold: Double

    public init(
        planID: String,
        sessionID: String,
        overlayID: UInt64,
        maxKLThreshold: Double = 0.05
    ) {
        self.planID = planID
        self.sessionID = sessionID
        self.overlayID = overlayID
        self.maxKLThreshold = maxKLThreshold
    }
}

public struct SurgeryUndoRequest: Sendable, Codable, Equatable {
    public let sessionID: String
    public let overlayID: UInt64
    public let expectedModelGeneration: UInt64
    public let expectedBaseWeightRevision: String

    public init(
        sessionID: String,
        overlayID: UInt64,
        expectedModelGeneration: UInt64,
        expectedBaseWeightRevision: String
    ) {
        self.sessionID = sessionID
        self.overlayID = overlayID
        self.expectedModelGeneration = expectedModelGeneration
        self.expectedBaseWeightRevision = expectedBaseWeightRevision
    }
}

public enum SurgeryPlanState: String, Sendable, Codable, Equatable {
    case planned
    case applying
    case appliedPendingGate = "applied_pending_gate"
    case gatePassed = "gate_passed"
    case gateFailedReversible = "gate_failed_reversible"
    case undone
    case expired
    case rejected
    case reconciledDrift = "reconciled_drift"
    case uncertainReconcileRequired = "uncertain_reconcile_required"
}

public struct SurgeryStatusTarget: Sendable, Codable, Equatable {
    public let planID: String
    public let sessionID: String
    public let state: SurgeryPlanState
    public let modelID: String
    public let reconciledAtMs: Int64

    public init(
        planID: String,
        sessionID: String,
        state: SurgeryPlanState,
        modelID: String,
        reconciledAtMs: Int64
    ) {
        self.planID = planID
        self.sessionID = sessionID
        self.state = state
        self.modelID = modelID
        self.reconciledAtMs = reconciledAtMs
    }
}

public struct SurgeryRevisionPair: Sendable, Codable, Equatable {
    public let modelGeneration: UInt64
    public let liveModelGeneration: UInt64
    public let baseWeightRevision: String
    public let liveBaseWeightRevision: String

    public init(
        modelGeneration: UInt64,
        liveModelGeneration: UInt64,
        baseWeightRevision: String,
        liveBaseWeightRevision: String
    ) {
        self.modelGeneration = modelGeneration
        self.liveModelGeneration = liveModelGeneration
        self.baseWeightRevision = baseWeightRevision
        self.liveBaseWeightRevision = liveBaseWeightRevision
    }
}

public struct SurgeryOverlayStatus: Sendable, Codable, Equatable {
    public let appliedOverlayID: UInt64?
    public let liveCurrentOverlayID: UInt64?
    public let reversible: Bool
    public let gate: SurgeryGateOutcome?
    public let errorCode: String?

    public init(
        appliedOverlayID: UInt64?,
        liveCurrentOverlayID: UInt64?,
        reversible: Bool,
        gate: SurgeryGateOutcome? = nil,
        errorCode: String? = nil
    ) {
        self.appliedOverlayID = appliedOverlayID
        self.liveCurrentOverlayID = liveCurrentOverlayID
        self.reversible = reversible
        self.gate = gate
        self.errorCode = errorCode
    }
}

public struct SurgeryReconciledStatus: Sendable, Codable, Equatable {
    public let planID: String
    public let sessionID: String
    public let state: SurgeryPlanState
    public let modelID: String
    public let modelGeneration: UInt64
    public let liveModelGeneration: UInt64
    public let baseWeightRevision: String
    public let liveBaseWeightRevision: String
    public let appliedOverlayID: UInt64?
    public let liveCurrentOverlayID: UInt64?
    public let reversible: Bool
    public let gate: SurgeryGateOutcome?
    public let errorCode: String?
    public let reconciledAtMs: Int64

    public init(
        target: SurgeryStatusTarget,
        revisions: SurgeryRevisionPair,
        overlay: SurgeryOverlayStatus
    ) {
        self.planID = target.planID
        self.sessionID = target.sessionID
        self.state = target.state
        self.modelID = target.modelID
        self.modelGeneration = revisions.modelGeneration
        self.liveModelGeneration = revisions.liveModelGeneration
        self.baseWeightRevision = revisions.baseWeightRevision
        self.liveBaseWeightRevision = revisions.liveBaseWeightRevision
        self.appliedOverlayID = overlay.appliedOverlayID
        self.liveCurrentOverlayID = overlay.liveCurrentOverlayID
        self.reversible = overlay.reversible
        self.gate = overlay.gate
        self.errorCode = overlay.errorCode
        self.reconciledAtMs = target.reconciledAtMs
    }
}

public enum ProSurgeryError: Error, Sendable, Equatable {
    case hostUnavailable
    case researchToolsDisabled(tool: String)
    case invalidRequest(String)
    case planNotFound(String)
    case planExpired(String)
    case planAlreadyConsumed(String)
    case generationMismatch(expected: UInt64, actual: UInt64)
    case revisionMismatch(expected: String, actual: String)
    case overlayMismatch(expected: UInt64?, actual: UInt64?)
    case staleUndo(expected: UInt64?, requested: UInt64)
    case digestMismatch
    case sessionMismatch
    case busy
    case planCapacityExceeded
    case uncertainReconcileRequired(planID: String)
    case backendFailed(String)

    public var wireCode: String {
        switch self {
        case .hostUnavailable: "host_unavailable"
        case .researchToolsDisabled: "research_tools_disabled"
        case .invalidRequest(let detail): detail
        case .planNotFound: "plan_not_found"
        case .planExpired: "plan_expired"
        case .planAlreadyConsumed: "plan_already_consumed"
        case .generationMismatch: "stale_generation"
        case .revisionMismatch: "revision_mismatch"
        case .overlayMismatch: "stale_overlay"
        case .staleUndo: "stale_undo"
        case .digestMismatch: "digest_mismatch"
        case .sessionMismatch: "session_mismatch"
        case .busy: "busy"
        case .planCapacityExceeded: "plan_capacity_exceeded"
        case .uncertainReconcileRequired: "uncertain_reconcile_required"
        case .backendFailed: "backend_failed"
        }
    }
}

public struct SurgeryMutationPrecondition: Sendable, Codable, Equatable {
    public let modelID: String
    public let modelGeneration: UInt64
    public let baseWeightRevision: String
    public let ownerSessionID: String
    public let planID: String
    public let expectedOverlayID: UInt64?

    public init(
        modelID: String,
        modelGeneration: UInt64,
        baseWeightRevision: String,
        ownerSessionID: String,
        planID: String,
        expectedOverlayID: UInt64?
    ) {
        self.modelID = modelID
        self.modelGeneration = modelGeneration
        self.baseWeightRevision = baseWeightRevision
        self.ownerSessionID = ownerSessionID
        self.planID = planID
        self.expectedOverlayID = expectedOverlayID
    }
}

public struct SurgeryOverlayCommit: Sendable, Codable, Equatable {
    public let planID: String
    public let ownerSessionID: String

    public init(planID: String, ownerSessionID: String) {
        self.planID = planID
        self.ownerSessionID = ownerSessionID
    }
}

public struct ProObservabilityEngineState: Sendable, Codable, Equatable {
    public let modelID: String
    public let modelLoaded: Bool
    public let modelGeneration: UInt64
    public let baseWeightRevision: String
    public let currentOverlayID: UInt64?
    public let activeOverlays: [SurgeryOverlayEntry]
    public private(set) var overlayCommits: [UInt64: SurgeryOverlayCommit]

    public init(
        modelID: String,
        modelLoaded: Bool,
        modelGeneration: UInt64,
        baseWeightRevision: String,
        currentOverlayID: UInt64?,
        activeOverlays: [SurgeryOverlayEntry]
    ) {
        self.modelID = modelID
        self.modelLoaded = modelLoaded
        self.modelGeneration = modelGeneration
        self.baseWeightRevision = baseWeightRevision
        self.currentOverlayID = currentOverlayID
        self.activeOverlays = activeOverlays
        self.overlayCommits = [:]
    }

    public func withOverlayCommits(_ commits: [UInt64: SurgeryOverlayCommit]) -> Self {
        var copy = self
        copy.overlayCommits = commits
        return copy
    }
}

public protocol ProSurgeryBackend: Sendable {
    func liveEngineState() async throws(ProSurgeryError) -> ProObservabilityEngineState
    func applyOverlay(
        plan: SurgeryPlanToken,
        draft: SurgeryDraft,
        precondition: SurgeryMutationPrecondition
    ) async throws(ProSurgeryError) -> SurgeryOverlayEntry
    func runGateCheck(
        precondition: SurgeryMutationPrecondition,
        thresholdKL: Double
    ) async throws(ProSurgeryError) -> SurgeryGateOutcome
    func undoOverlay(
        precondition: SurgeryMutationPrecondition
    ) async throws(ProSurgeryError) -> ProObservabilityEngineState
}

public struct ProObservabilitySubscription: Sendable {
    public let observerID: UUID
    public let events: AsyncStream<ProObservabilityStreamEvent>
    public let release: @Sendable () async -> Void

    public init(
        observerID: UUID = UUID(),
        events: AsyncStream<ProObservabilityStreamEvent>,
        release: @escaping @Sendable () async -> Void
    ) {
        self.observerID = observerID
        self.events = events
        self.release = release
    }
}

public protocol ProObservabilityHost: Sendable {
    func snapshot(sessionID: String) async throws(ProSurgeryError) -> ProObservabilitySnapshot
    func subscribe(sessionID: String) async throws(ProSurgeryError) -> ProObservabilitySubscription
    func planSurgery(_ request: SurgeryPlanRequest) async throws(ProSurgeryError) -> SurgeryPlanToken
    func plannedToolName(planID: String, sessionID: String) async -> String?
    func applySurgery(_ request: SurgeryApplyRequest) async throws(ProSurgeryError) -> SurgeryReconciledStatus
    func gateSurgery(_ request: SurgeryGateRequest) async throws(ProSurgeryError) -> SurgeryReconciledStatus
    func undoSurgery(_ request: SurgeryUndoRequest) async throws(ProSurgeryError) -> SurgeryReconciledStatus
    func surgeryStatus(planID: String, sessionID: String) async throws(ProSurgeryError) -> SurgeryReconciledStatus
}

public struct UnavailableProObservabilityHost: ProObservabilityHost {
    public init() {}

    public func snapshot(sessionID: String) async throws(ProSurgeryError) -> ProObservabilitySnapshot {
        throw .hostUnavailable
    }

    public func subscribe(sessionID: String) async throws(ProSurgeryError) -> ProObservabilitySubscription {
        throw .hostUnavailable
    }

    public func planSurgery(_ request: SurgeryPlanRequest) async throws(ProSurgeryError) -> SurgeryPlanToken {
        throw .hostUnavailable
    }

    public func plannedToolName(planID: String, sessionID: String) async -> String? { nil }

    public func applySurgery(_ request: SurgeryApplyRequest) async throws(ProSurgeryError) -> SurgeryReconciledStatus {
        throw .hostUnavailable
    }

    public func gateSurgery(_ request: SurgeryGateRequest) async throws(ProSurgeryError) -> SurgeryReconciledStatus {
        throw .hostUnavailable
    }

    public func undoSurgery(_ request: SurgeryUndoRequest) async throws(ProSurgeryError) -> SurgeryReconciledStatus {
        throw .hostUnavailable
    }

    public func surgeryStatus(planID: String, sessionID: String) async throws(ProSurgeryError) -> SurgeryReconciledStatus {
        throw .hostUnavailable
    }
}
