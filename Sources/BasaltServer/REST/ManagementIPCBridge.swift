import BasaltCore
import Foundation

public struct ManagementIPCResponse: Codable, Sendable, Equatable {
    public let schemaVersion: Int
    public let ok: Bool
    public let action: String?
    public let planToken: String?
    public let preconditions: ManagementPreconditions?
    public let job: ManagementJobReceipt?
    public let error: String?
    public let exitCode: Int32

    enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case ok, action
        case planToken = "plan_token"
        case preconditions, job, error
        case exitCode = "exit_code"
    }
}

public actor ManagementIPCBridge {
    private let store: ManagementJobReceiptStore
    private var identity: ManagementOwnerIdentity

    public init(
        receiptDirectory: URL,
        identity: ManagementOwnerIdentity
    ) {
        self.store = ManagementJobReceiptStore(rootDirectory: receiptDirectory)
        self.identity = identity
    }

    public func updateIdentity(_ next: ManagementOwnerIdentity) {
        identity = next
    }

    public func handle(requestData: Data, nowEpoch: Double = Date().timeIntervalSince1970) async -> ManagementIPCResponse {
        let req: ManagementIPCRequest
        do {
            req = try ManagementIPCRequest.parseStrict(data: requestData)
        } catch {
            return failureResponse(action: nil, error: error)
        }
        do {
            return try await dispatch(req, nowEpoch: nowEpoch)
        } catch let err as ManagementIPCError {
            return failureResponse(action: req.action.rawValue, error: err)
        } catch {
            return ManagementIPCResponse(
                schemaVersion: 1, ok: false, action: req.action.rawValue,
                planToken: nil, preconditions: nil, job: nil,
                error: error.localizedDescription, exitCode: 1
            )
        }
    }

    private func dispatch(
        _ req: ManagementIPCRequest,
        nowEpoch: Double
    ) async throws -> ManagementIPCResponse {
        let currentPreconditions = ManagementPreconditions(
            ifProfileRevision: identity.profileRevision,
            ifSourceSHA256: identity.sourceSHA256,
            ifOwnerID: identity.ownerID,
            ifInstanceID: identity.instanceID
        )
        switch req.action {
        case .runtimeStatus, .profileInspect, .calibrationPlan, .runtimeStartPlan,
             .runtimeRestartPlan, .runtimeVerifyPlan, .runtimeStopPlan, .profileChangePlan, .benchRunPlan:
            let token = await store.issuePlanToken(identity: identity)
            return ManagementIPCResponse(
                schemaVersion: 1, ok: true, action: req.action.rawValue,
                planToken: token, preconditions: currentPreconditions, job: nil,
                error: nil, exitCode: 0
            )
        case .benchJobCreate, .calibrationJobCreate:
            return try await handleJobCreate(req, nowEpoch: nowEpoch)
        case .benchJob, .calibrationJob:
            let jobID = req.params["job_id"]?.stringValue ?? ""
            let leaseActive = req.params["lease_active"]?.boolValue ?? false
            let receipt = try await store.readReceipt(jobID: jobID, leaseActive: leaseActive, nowEpoch: nowEpoch)
            return ManagementIPCResponse(
                schemaVersion: 1, ok: receipt != nil, action: req.action.rawValue,
                planToken: nil, preconditions: currentPreconditions, job: receipt,
                error: receipt == nil ? "job receipt not found" : nil, exitCode: receipt == nil ? 4 : 0
            )
        case .runtimeStart, .runtimeRestart, .runtimeVerify, .runtimeStop, .profileChange, .benchRun, .calibrationMeasure:
            return try await handleMutatingExecute(req, currentPreconditions: currentPreconditions)
        }
    }

    private func handleJobCreate(
        _ req: ManagementIPCRequest,
        nowEpoch: Double
    ) async throws -> ManagementIPCResponse {
        let pre = req.preconditions()
        try identity.verify(pre)
        let jobID = req.params["job_id"]?.stringValue ?? UUID().uuidString.replacingOccurrences(of: "-", with: "").lowercased()
        let targetPath = req.params["path"]?.stringValue ?? ""
        let receipt = ManagementJobReceipt(
            jobID: jobID,
            action: req.action.rawValue,
            profile: req.profile ?? "default",
            targetPath: targetPath,
            preconditions: pre,
            nowEpoch: nowEpoch
        )
        try await store.writeReceipt(receipt)
        return ManagementIPCResponse(
            schemaVersion: 1, ok: true, action: req.action.rawValue,
            planToken: nil, preconditions: pre, job: receipt,
            error: nil, exitCode: 0
        )
    }

    private func handleMutatingExecute(
        _ req: ManagementIPCRequest,
        currentPreconditions: ManagementPreconditions
    ) async throws -> ManagementIPCResponse {
        let pre = req.preconditions()
        if let token = req.params["plan_token"]?.stringValue {
            try await store.consumePlanToken(token, currentIdentity: identity, preconditions: pre)
        } else {
            try identity.verify(pre)
        }
        return ManagementIPCResponse(
            schemaVersion: 1, ok: true, action: req.action.rawValue,
            planToken: nil, preconditions: currentPreconditions, job: nil,
            error: nil, exitCode: 0
        )
    }

    private func failureResponse(action: String?, error: ManagementIPCError) -> ManagementIPCResponse {
        ManagementIPCResponse(
            schemaVersion: 1, ok: false, action: action,
            planToken: nil, preconditions: nil, job: nil,
            error: error.description, exitCode: error.exitCode
        )
    }
}
