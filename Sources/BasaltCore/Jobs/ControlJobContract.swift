import Foundation

public enum ControlJobKind: String, Sendable, Codable, Equatable {
    case studioTraining
    case distillation
    case audit
    case labsArena
    case mediaRender
}

public enum ControlJobPhase: String, Sendable, Codable, Equatable {
    case queued
    case running
    case unavailable
    case interrupted
    case cancelled
    case completed
    case failed
    case uncertain
}

public enum ControlJobErrorCode: String, Sendable, Codable, Equatable {
    case hostUnavailable
    case unauthorized
    case forbidden
    case principalUnavailable
    case accountRevoked
    case invalidRequest
    case incompatibleRecipe
    case corpusDrift
    case duplicateRequestMismatch
    case staleGeneration
    case staleOverlay
    case busy
    case cancelled
    case integrityMismatch
    case schemaDrift
    case providerFailed
    case uncertainReconcileRequired
}

public struct ControlJobOwner: Sendable, Codable, Equatable {
    public let principalID: String
    public let serverSessionID: String
    public let requestID: String
    public let modelID: String
    public let modelGeneration: UInt64

    public init(
        principalID: String,
        serverSessionID: String,
        requestID: String,
        modelID: String,
        modelGeneration: UInt64
    ) {
        self.principalID = principalID
        self.serverSessionID = serverSessionID
        self.requestID = requestID
        self.modelID = modelID
        self.modelGeneration = modelGeneration
    }
}

public struct ControlJobStatus: Sendable, Codable, Equatable {
    public let phase: ControlJobPhase
    public let createdAtMs: Int64
    public let finishedAtMs: Int64?
    public let errorCode: ControlJobErrorCode?

    public init(
        phase: ControlJobPhase,
        createdAtMs: Int64,
        finishedAtMs: Int64? = nil,
        errorCode: ControlJobErrorCode? = nil
    ) {
        self.phase = phase
        self.createdAtMs = createdAtMs
        self.finishedAtMs = finishedAtMs
        self.errorCode = errorCode
    }
}

public struct ControlJobReceipt: Sendable, Codable, Equatable {
    public let jobID: String
    public let kind: ControlJobKind
    public let owner: ControlJobOwner
    public let status: ControlJobStatus

    public init(
        jobID: String,
        kind: ControlJobKind,
        owner: ControlJobOwner,
        status: ControlJobStatus
    ) {
        self.jobID = jobID
        self.kind = kind
        self.owner = owner
        self.status = status
    }
}
