import BasaltCore
import Foundation
import Observation

public enum DistillationClientError: Error, Sendable, Equatable {
    case unauthorized
    case forbidden
    case hostUnavailable
    case invalidRequest
    case incompatibleRecipe
    case confirmationRequired
    case duplicateRequestMismatch
    case corpusDrift
    case notFound
    case conflict
    case integrityMismatch
    case transportLostAck
    case malformedResponse
    case unavailable

    public var isAuthLoss: Bool {
        self == .unauthorized || self == .forbidden
    }

    public var localizationKey: String {
        switch self {
        case .unauthorized: "studio.distill.error.unauthorized"
        case .forbidden: "studio.distill.error.forbidden"
        case .hostUnavailable: "studio.distill.error.host_unavailable"
        case .invalidRequest: "studio.distill.error.invalid_request"
        case .incompatibleRecipe: "studio.distill.error.incompatible_recipe"
        case .confirmationRequired: "studio.distill.error.confirmation_required"
        case .duplicateRequestMismatch: "studio.distill.error.duplicate_mismatch"
        case .corpusDrift: "studio.distill.error.corpus_drift"
        case .notFound: "studio.distill.error.not_found"
        case .conflict: "studio.distill.error.conflict"
        case .integrityMismatch: "studio.distill.error.integrity_mismatch"
        case .transportLostAck: "studio.distill.error.lost_ack"
        case .malformedResponse: "studio.distill.error.malformed"
        case .unavailable: "studio.distill.error.unavailable"
        }
    }
}

public protocol DistillationRunTransport: Sendable {
    func fetchConnectors() async throws(DistillationClientError) -> [DistillationConnectorStatus]
    func validate(_ spec: DistillationRunSpec) async throws(DistillationClientError) -> DistillationValidationPreview
    func launch(_ request: DistillationLaunchRequest) async throws(DistillationClientError) -> DistillationRunReceipt
    func lookupLaunch(requestID: String, launchConfirmDigest: String) async throws(DistillationClientError) -> DistillationRunReceipt
    func fetchRun(runID: String) async throws(DistillationClientError) -> DistillationRunReceipt
    func cancelRun(runID: String) async throws(DistillationClientError) -> DistillationRunReceipt
    func pullRun(_ confirmation: DistillationPullConfirmation) async throws(DistillationClientError) -> DistillationRunReceipt
    func publishRun(_ confirmation: DistillationPublishConfirmation) async throws(DistillationClientError) -> DistillationRunReceipt
}

public struct HTTPDistillationRunTransport: DistillationRunTransport {
    private static let maxResponseBytes = 256 * 1024
    private static let basePath = "admin/api/studio/distillation"

    private let endpoint: EngineEndpoint
    private let session: URLSession

    public init(endpoint: EngineEndpoint, session: URLSession = .engine) {
        self.endpoint = endpoint
        self.session = session
    }

    public func fetchConnectors() async throws(DistillationClientError) -> [DistillationConnectorStatus] {
        let data = try await send(path: "\(Self.basePath)/connectors", method: "GET", body: nil, isLaunch: false)
        guard let decoded = try? JSONDecoder().decode(DistillationConnectorListResponse.self, from: data) else {
            throw .malformedResponse
        }
        return decoded.connectors
    }

    public func validate(_ spec: DistillationRunSpec) async throws(DistillationClientError) -> DistillationValidationPreview {
        let body = try encodePayload(spec)
        let data = try await send(path: "\(Self.basePath)/validate", method: "POST", body: body, isLaunch: false)
        guard let decoded = try? JSONDecoder().decode(DistillationValidationPreview.self, from: data) else {
            throw .malformedResponse
        }
        return decoded
    }

    public func launch(_ request: DistillationLaunchRequest) async throws(DistillationClientError) -> DistillationRunReceipt {
        let body = try encodePayload(request)
        let data = try await send(path: "\(Self.basePath)/runs", method: "POST", body: body, isLaunch: true)
        guard let decoded = try? JSONDecoder().decode(DistillationRunReceipt.self, from: data) else {
            throw .malformedResponse
        }
        return decoded
    }

    public func lookupLaunch(
        requestID: String,
        launchConfirmDigest: String
    ) async throws(DistillationClientError) -> DistillationRunReceipt {
        guard DistillationLaunchRequest.isValidRequestID(requestID),
              DistillationEndpointRedactor.isHexSHA256(launchConfirmDigest) else {
            throw .invalidRequest
        }
        let data = try await send(
            path: "\(Self.basePath)/requests/\(requestID)/digest/\(launchConfirmDigest)",
            method: "GET",
            body: nil,
            isLaunch: false
        )
        guard let decoded = try? JSONDecoder().decode(DistillationRunReceipt.self, from: data) else {
            throw .malformedResponse
        }
        return decoded
    }

    public func fetchRun(runID: String) async throws(DistillationClientError) -> DistillationRunReceipt {
        guard DistillationLaunchRequest.isValidRequestID(runID) else { throw .invalidRequest }
        let data = try await send(path: "\(Self.basePath)/runs/\(runID)", method: "GET", body: nil, isLaunch: false)
        guard let decoded = try? JSONDecoder().decode(DistillationRunReceipt.self, from: data) else {
            throw .malformedResponse
        }
        return decoded
    }

    public func cancelRun(runID: String) async throws(DistillationClientError) -> DistillationRunReceipt {
        guard DistillationLaunchRequest.isValidRequestID(runID) else { throw .invalidRequest }
        let data = try await send(
            path: "\(Self.basePath)/runs/\(runID)/cancel",
            method: "POST",
            body: Data("{}".utf8),
            isLaunch: false
        )
        guard let decoded = try? JSONDecoder().decode(DistillationRunReceipt.self, from: data) else {
            throw .malformedResponse
        }
        return decoded
    }

    public func pullRun(_ confirmation: DistillationPullConfirmation) async throws(DistillationClientError) -> DistillationRunReceipt {
        guard DistillationLaunchRequest.isValidRequestID(confirmation.runID) else { throw .invalidRequest }
        let body = try encodePayload(confirmation)
        let data = try await send(
            path: "\(Self.basePath)/runs/\(confirmation.runID)/pull",
            method: "POST",
            body: body,
            isLaunch: false
        )
        guard let decoded = try? JSONDecoder().decode(DistillationRunReceipt.self, from: data) else {
            throw .malformedResponse
        }
        return decoded
    }

    public func publishRun(_ confirmation: DistillationPublishConfirmation) async throws(DistillationClientError) -> DistillationRunReceipt {
        guard DistillationLaunchRequest.isValidRequestID(confirmation.runID) else { throw .invalidRequest }
        let body = try encodePayload(confirmation)
        let data = try await send(
            path: "\(Self.basePath)/runs/\(confirmation.runID)/publish",
            method: "POST",
            body: body,
            isLaunch: false
        )
        guard let decoded = try? JSONDecoder().decode(DistillationRunReceipt.self, from: data) else {
            throw .malformedResponse
        }
        return decoded
    }

    private func encodePayload<T: Encodable>(_ value: T) throws(DistillationClientError) -> Data {
        do {
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.sortedKeys]
            return try encoder.encode(value)
        } catch {
            throw .invalidRequest
        }
    }

    private func send(
        path: String,
        method: String,
        body: Data?,
        isLaunch: Bool
    ) async throws(DistillationClientError) -> Data {
        guard endpoint.localAdminToken != nil else { throw .unauthorized }
        var request = endpoint.request(path, method: method, body: body)
        request.timeoutInterval = isLaunch ? 120 : 30
        request.cachePolicy = .reloadIgnoringLocalCacheData
        request.setValue("no-store", forHTTPHeaderField: "Cache-Control")
        request.setValue("application/json", forHTTPHeaderField: "Accept")
        let responseBytes: Data
        let response: URLResponse
        do {
            (responseBytes, response) = try await session.data(for: request, delegate: NoRedirects())
        } catch {
            throw isLaunch ? .transportLostAck : .unavailable
        }
        guard let http = response as? HTTPURLResponse,
              http.url == request.url,
              responseBytes.count <= Self.maxResponseBytes else {
            throw .malformedResponse
        }
        try Self.mapStatus(http.statusCode, body: responseBytes)
        guard http.value(forHTTPHeaderField: "Cache-Control") == "no-store" else {
            throw .malformedResponse
        }
        return responseBytes
    }

    private static func mapStatus(_ statusCode: Int, body: Data) throws(DistillationClientError) {
        switch statusCode {
        case 200, 202:
            return
        case 401:
            throw .unauthorized
        case 403:
            throw .forbidden
        case 400:
            throw .invalidRequest
        case 404:
            throw .notFound
        case 409:
            let message = extractErrorCode(from: body)
            if message == "duplicate_request_mismatch" {
                throw .duplicateRequestMismatch
            }
            if message == "corpus_drift" {
                throw .corpusDrift
            }
            throw .conflict
        case 422:
            let message = extractErrorCode(from: body)
            if message == "integrity_mismatch" || message == "path_violation" {
                throw .integrityMismatch
            }
            if message == "confirmation_required" {
                throw .confirmationRequired
            }
            throw .incompatibleRecipe
        case 503:
            throw .hostUnavailable
        default:
            throw .unavailable
        }
    }

    private static func extractErrorCode(from data: Data) -> String? {
        guard let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return nil
        }
        return object["error"] as? String
    }
}

@Observable
@MainActor
public final class DistillationRunViewModel {
    public private(set) var mode: UIExperienceMode
    public private(set) var connectors: [DistillationConnectorStatus] = []
    public private(set) var spec: DistillationRunSpec
    public private(set) var preview: DistillationValidationPreview?
    public private(set) var activeRun: DistillationRunReceipt?
    public private(set) var pendingRequestID: String?
    public private(set) var pendingLaunchDigest: String?
    public private(set) var lastError: DistillationClientError?
    public private(set) var isWorking = false

    private let transport: any DistillationRunTransport
    private let requestIDFactory: @Sendable () -> String
    private var epoch: UInt64 = 0
    private var draftGeneration: UInt64 = 0
    private var previewDraftGeneration: UInt64?

    public init(
        mode: UIExperienceMode = .advanced,
        spec: DistillationRunSpec,
        transport: any DistillationRunTransport,
        requestIDFactory: @escaping @Sendable () -> String = { "req-\(UUID().uuidString)" }
    ) {
        self.mode = mode
        self.spec = spec
        self.transport = transport
        self.requestIDFactory = requestIDFactory
    }

    public var canLaunch: Bool {
        guard preview != nil, previewDraftGeneration == draftGeneration, !isWorking else { return false }
        if let activeRun, activeRun.phase == .uncertain { return false }
        return true
    }

    public var canReconnect: Bool {
        guard let run = activeRun, !isWorking else { return false }
        return !run.isTerminalForPolling
    }

    public var canCancel: Bool {
        guard let run = activeRun, !isWorking, !run.phase.isTerminal else { return false }
        return !(run.phase == .uncertain && run.runID == pendingRequestID)
    }

    public var canPull: Bool {
        guard let run = activeRun, !isWorking,
              let token = run.pullConfirmToken, !token.isEmpty else { return false }
        return run.phase == .completed && run.checkpoints.hasValidExpectedManifest && run.stagedArtifact == nil
    }

    public var canPublish: Bool {
        guard let run = activeRun, let staged = run.stagedArtifact, !isWorking else { return false }
        return staged.localLoadVerified && run.publishedCheckpointSHA256 != staged.sha256
    }

    public func switchMode(_ next: UIExperienceMode) {
        mode = next
    }

    public func updateSpec(_ updated: DistillationRunSpec) {
        guard updated != spec else { return }
        spec = updated
        draftGeneration &+= 1
        previewDraftGeneration = nil
        preview = nil
        lastError = nil
    }

    public func loadConnectors() async {
        let token = beginWork()
        do {
            let list = try await transport.fetchConnectors()
            guard epoch == token else { return }
            connectors = list
            isWorking = false
        } catch {
            handleError(error, token: token)
        }
    }

    public func validate() async {
        let token = beginWork()
        let currentSpec = spec
        let sourceGeneration = draftGeneration
        do {
            let result = try await transport.validate(currentSpec)
            guard epoch == token else { return }
            guard draftGeneration == sourceGeneration else {
                isWorking = false
                return
            }
            preview = result
            previewDraftGeneration = sourceGeneration
            isWorking = false
        } catch {
            guard epoch == token else { return }
            if error.isAuthLoss {
                clearOnAuthLoss(error)
                return
            }
            guard draftGeneration == sourceGeneration else {
                isWorking = false
                return
            }
            handleError(error, token: token)
        }
    }

    public func confirmAndLaunch(confirmLaunch: Bool, expectedDigest: String? = nil) async {
        guard confirmLaunch,
              let currentPreview = preview,
              previewDraftGeneration == draftGeneration else {
            lastError = .confirmationRequired
            return
        }
        if let expectedDigest, expectedDigest != currentPreview.launchConfirmDigest {
            lastError = .confirmationRequired
            return
        }
        if let existing = activeRun, existing.phase == .uncertain {
            lastError = .conflict
            return
        }
        let token = beginWork()
        let requestID = pendingRequestID ?? requestIDFactory()
        pendingRequestID = requestID
        pendingLaunchDigest = currentPreview.launchConfirmDigest
        let launchRequest = DistillationLaunchRequest(
            requestID: requestID,
            spec: currentPreview.spec,
            launchConfirmDigest: currentPreview.launchConfirmDigest,
            confirmLaunch: true
        )
        do {
            let receipt = try await transport.launch(launchRequest)
            guard epoch == token else { return }
            activeRun = receipt
            if receipt.phase != .uncertain {
                pendingRequestID = nil
                pendingLaunchDigest = nil
            }
            isWorking = false
        } catch .transportLostAck {
            guard epoch == token else { return }
            activeRun = makeUncertainReceipt(requestID: requestID, preview: currentPreview)
            lastError = .transportLostAck
            isWorking = false
        } catch {
            handleError(error, token: token)
        }
    }
}

extension DistillationRunViewModel {
    public func reconnect() async {
        guard let currentRun = activeRun else { return }
        let token = beginWork()
        let needsLookup = currentRun.phase == .uncertain
            && pendingRequestID == currentRun.runID
            && pendingLaunchDigest != nil
        do {
            let receipt: DistillationRunReceipt
            if needsLookup, let requestID = pendingRequestID, let digest = pendingLaunchDigest {
                receipt = try await transport.lookupLaunch(requestID: requestID, launchConfirmDigest: digest)
            } else {
                receipt = try await transport.fetchRun(runID: currentRun.runID)
            }
            guard epoch == token else { return }
            if needsLookup {
                guard receipt.requestID == pendingRequestID,
                      receipt.launchConfirmDigest == pendingLaunchDigest else {
                    lastError = .malformedResponse
                    isWorking = false
                    return
                }
                activeRun = receipt
                if receipt.phase != .uncertain {
                    pendingRequestID = nil
                    pendingLaunchDigest = nil
                }
                isWorking = false
                return
            }
            if receipt.sequence >= currentRun.sequence {
                activeRun = receipt
                if receipt.phase != .uncertain {
                    pendingRequestID = nil
                    pendingLaunchDigest = nil
                }
            }
            isWorking = false
        } catch {
            handleError(error, token: token)
        }
    }

    public func cancelActiveRun() async {
        guard let currentRun = activeRun else { return }
        if currentRun.phase == .uncertain, currentRun.runID == pendingRequestID {
            lastError = .conflict
            return
        }
        let token = beginWork()
        do {
            let receipt = try await transport.cancelRun(runID: currentRun.runID)
            guard epoch == token else { return }
            activeRun = receipt
            isWorking = false
        } catch {
            handleError(error, token: token)
        }
    }

    public func confirmAndPull(token pullToken: String, expectedByteCount: Int64, expectedSHA256: String) async {
        guard let currentRun = activeRun, currentRun.phase == .completed, !pullToken.isEmpty else {
            lastError = .confirmationRequired
            return
        }
        let opToken = beginWork()
        let confirmation = DistillationPullConfirmation(
            pullConfirmToken: pullToken,
            runID: currentRun.runID,
            expectedByteCount: expectedByteCount,
            expectedSHA256: expectedSHA256
        )
        do {
            let receipt = try await transport.pullRun(confirmation)
            guard epoch == opToken else { return }
            activeRun = receipt
            isWorking = false
        } catch {
            handleError(error, token: opToken)
        }
    }

    public func confirmAndPublish(token publishToken: String, verifiedReceipt: VerifiedStagedCheckpointReceipt) async {
        guard let currentRun = activeRun,
              let staged = currentRun.stagedArtifact,
              staged.verifiedReceipt.localLoadPassed,
              verifiedReceipt == staged.verifiedReceipt,
              publishToken == staged.publishConfirmToken else {
            lastError = .confirmationRequired
            return
        }
        let opToken = beginWork()
        let confirmation = DistillationPublishConfirmation(
            publishConfirmToken: publishToken,
            runID: currentRun.runID,
            verifiedReceipt: verifiedReceipt
        )
        do {
            let receipt = try await transport.publishRun(confirmation)
            guard epoch == opToken else { return }
            activeRun = receipt
            isWorking = false
        } catch {
            handleError(error, token: opToken)
        }
    }
}

private extension DistillationRunViewModel {
    func beginWork() -> UInt64 {
        epoch &+= 1
        lastError = nil
        isWorking = true
        return epoch
    }

    func handleError(_ error: DistillationClientError, token: UInt64) {
        guard epoch == token else { return }
        if error.isAuthLoss {
            clearOnAuthLoss(error)
            return
        }
        lastError = error
        isWorking = false
    }

    func clearOnAuthLoss(_ error: DistillationClientError) {
        epoch &+= 1
        connectors = []
        preview = nil
        previewDraftGeneration = nil
        activeRun = nil
        pendingRequestID = nil
        pendingLaunchDigest = nil
        isWorking = false
        lastError = error
    }

    func makeUncertainReceipt(
        requestID: String,
        preview: DistillationValidationPreview
    ) -> DistillationRunReceipt {
        DistillationRunReceipt(
            identity: DistillationRunIdentity(
                runID: requestID,
                providerRunID: nil,
                requestID: requestID,
                launchConfirmDigest: preview.launchConfirmDigest,
                connector: DistillationConnectorRef(
                    connectorID: preview.spec.connectorID,
                    connectorKind: preview.spec.connectorKind
                ),
                owner: DistillationRunOwner(
                    principalID: "pending-principal",
                    serverSessionID: "pending-session"
                )
            ),
            redactedDestination: preview.redactedDestination,
            phase: .uncertain,
            progress: DistillationProgressSummary(step: 0, totalSteps: preview.spec.schedule.steps),
            checkpoints: DistillationCheckpointState(
                priorCheckpointSHA256: activeRun?.publishedCheckpointSHA256 ?? activeRun?.priorCheckpointSHA256
            ),
            metadata: DistillationReceiptMetadata(sequence: 1, errorCode: "uncertain_reconcile_required")
        )
    }
}
