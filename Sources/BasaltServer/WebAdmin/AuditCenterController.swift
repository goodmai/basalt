import BasaltCore
import Foundation
import HTTPTypes
import Hummingbird

public struct AuditServerPrincipal: Equatable, Sendable {
    public let principalID: String
    public let serverSessionID: String

    public init(principalID: String, serverSessionID: String) {
        self.principalID = principalID
        self.serverSessionID = serverSessionID
    }
}

public struct AuditAccessPolicy: Sendable {
    public let configured: Bool
    public let allowedOrigins: Set<String>
    public let resolvePrincipal: @Sendable (Request) -> AuditServerPrincipal?
    public let isAccountActive: @Sendable (String) async -> Bool

    public init(
        configured: Bool,
        allowedOrigins: [String] = [],
        resolvePrincipal: @escaping @Sendable (Request) -> AuditServerPrincipal? = { _ in
            AuditServerPrincipal(principalID: "local-admin", serverSessionID: "server-session-local")
        },
        isAccountActive: @escaping @Sendable (String) async -> Bool = { _ in true }
    ) {
        self.configured = configured
        self.allowedOrigins = Set(allowedOrigins.compactMap { RequestGuardMiddleware.parseOrigin($0)?.origin })
        self.resolvePrincipal = resolvePrincipal
        self.isAccountActive = isAccountActive
    }
}

public struct AuditCenterController: Sendable {
    private struct ExportBlockResponse: Codable, Sendable {
        let error: String
        let code: Int
        let exportAvailable: Bool
        let signingAvailable: Bool
        let conformanceStatus: String

        enum CodingKeys: String, CodingKey {
            case error, code
            case exportAvailable = "export_available"
            case signingAvailable = "signing_available"
            case conformanceStatus = "conformance_status"
        }
    }

    public let registry: AuditJobRegistry
    public let host: any AuditExecutionHost
    public let inventory: AuditCapabilityInventory
    public let accessPolicy: AuditAccessPolicy

    public init(
        registry: AuditJobRegistry = AuditJobRegistry(),
        host: any AuditExecutionHost = OfflineAuditExecutionHost(),
        inventory: AuditCapabilityInventory = .current,
        accessPolicy: AuditAccessPolicy
    ) {
        self.registry = registry
        self.host = host
        self.inventory = inventory
        self.accessPolicy = accessPolicy
    }

    public func add(to group: RouterGroup<BasicRequestContext>) {
        group.get("/pro/audit/capabilities") { request, _ in await self.getCapabilities(request) }
        group.post("/pro/audit/runs") { request, _ in await self.createRun(request) }
        group.get("/pro/audit/runs/:id") { request, context in await self.getRun(request, context: context) }
        group.post("/pro/audit/runs/:id/cancel") { request, context in await self.cancelRun(request, context: context) }
        group.get("/pro/audit/runs/:id/display-copy") { request, context in await self.getDisplayCopy(request, context: context) }
        group.post("/pro/audit/export") { request, _ in await self.exportReport(request) }
    }

    private enum GuardOutcome {
        case success(AuditServerPrincipal)
        case failure(Response)
    }

    private func guardRequest(_ request: Request) async -> GuardOutcome {
        let rateKey = request.headers[APIKeyAuthenticator<BasicRequestContext>.rateKeyHeader]
        if let rateKey, rateKey.hasPrefix("vk:") || rateKey == "telemetry" {
            return .failure(Self.errorResponse(.forbidden, "forbidden"))
        }
        guard accessPolicy.configured, rateKey == "master" else {
            return .failure(Self.errorResponse(.unauthorized, "unauthorized"))
        }
        guard RequestGuardMiddleware.allowsBrowser(request), allowsOrigin(request) else {
            return .failure(Self.errorResponse(.forbidden, "forbidden"))
        }
        guard let principal = accessPolicy.resolvePrincipal(request),
              !principal.principalID.isEmpty,
              !principal.serverSessionID.isEmpty else {
            return .failure(Self.errorResponse(.unauthorized, "unauthorized"))
        }
        guard await accessPolicy.isAccountActive(principal.principalID) else {
            return .failure(Self.errorResponse(.forbidden, "account_revoked"))
        }
        return .success(principal)
    }

    private func allowsOrigin(_ request: Request) -> Bool {
        let origins = request.headers[values: .origin]
        guard !origins.isEmpty else { return true }
        guard origins.count == 1, let parsed = RequestGuardMiddleware.parseOrigin(origins[0]) else { return false }
        return RequestGuardMiddleware.loopbackHosts.contains(parsed.host) || accessPolicy.allowedOrigins.contains(parsed.origin)
    }

    private func createRun(_ request: Request) async -> Response {
        let principal: AuditServerPrincipal
        switch await guardRequest(request) {
        case .failure(let denied): return denied
        case .success(let resolved): principal = resolved
        }
        guard request.uri.query == nil else { return Self.errorResponse(.badRequest, "invalid_query") }
        guard RequestGuardMiddleware.has(.applicationJson, request) else {
            return Self.errorResponse(.unsupportedMediaType, "json_required")
        }
        let data: Data
        do {
            let buffer = try await request.body.collect(upTo: min(inventory.maxEvidenceBytes, AuditRecords.maxBytes))
            data = Data(buffer.readableBytesView)
        } catch let httpErr as any HTTPResponseError where httpErr.status == .contentTooLarge {
            return Self.errorResponse(.contentTooLarge, "payload_too_large")
        } catch {
            return Self.errorResponse(.badRequest, "invalid_body")
        }
        guard let decoded = try? JSONDecoder().decode(AuditRunRequest.self, from: data) else {
            return Self.errorResponse(.badRequest, "invalid_json")
        }
        guard (decoded.principalID.isEmpty || decoded.principalID == principal.principalID),
              (decoded.serverSessionID.isEmpty || decoded.serverSessionID == principal.serverSessionID) else {
            return Self.errorResponse(.forbidden, "owner_mismatch")
        }
        let serverBound = decoded.bindingOwner(AuditJobOwner(
            principalID: principal.principalID,
            serverSessionID: principal.serverSessionID,
            requestID: decoded.requestID
        ))
        switch AuditRunValidator.validate(serverBound, inventory: inventory) {
        case .failure(let failure):
            return Self.failureResponse(failure)
        case .success(let validated):
            do throws(AuditCenterFailure) {
                let job = try await registry.start(validated, host: host)
                return Self.jsonOrError(.accepted, job)
            } catch {
                return Self.failureResponse(error)
            }
        }
    }

    private func getRun(_ request: Request, context: BasicRequestContext) async -> Response {
        let principal: AuditServerPrincipal
        switch await guardRequest(request) {
        case .failure(let denied): return denied
        case .success(let resolved): principal = resolved
        }
        guard let id = context.parameters.get("id"), !id.isEmpty else {
            return Self.errorResponse(.badRequest, "missing_run_id")
        }
        do throws(AuditCenterFailure) {
            let job = try await registry.state(jobID: id, principalID: principal.principalID, serverSessionID: principal.serverSessionID)
            return Self.jsonOrError(.ok, job)
        } catch {
            return Self.failureResponse(error)
        }
    }

    private func cancelRun(_ request: Request, context: BasicRequestContext) async -> Response {
        let principal: AuditServerPrincipal
        switch await guardRequest(request) {
        case .failure(let denied): return denied
        case .success(let resolved): principal = resolved
        }
        guard let id = context.parameters.get("id"), !id.isEmpty else {
            return Self.errorResponse(.badRequest, "missing_run_id")
        }
        let result: Result<AuditJobState, AuditCenterFailure> = await withTaskCancellationShield {
            do throws(AuditCenterFailure) {
                return .success(try await registry.cancel(jobID: id, principalID: principal.principalID, serverSessionID: principal.serverSessionID))
            } catch {
                return .failure(error)
            }
        }
        switch result {
        case .success(let job): return Self.jsonOrError(.ok, job)
        case .failure(let error): return Self.failureResponse(error)
        }
    }

    private func getDisplayCopy(_ request: Request, context: BasicRequestContext) async -> Response {
        let principal: AuditServerPrincipal
        switch await guardRequest(request) {
        case .failure(let denied): return denied
        case .success(let resolved): principal = resolved
        }
        guard let id = context.parameters.get("id"), !id.isEmpty else {
            return Self.errorResponse(.badRequest, "missing_run_id")
        }
        do throws(AuditCenterFailure) {
            let copy = try await registry.displayCopy(jobID: id, principalID: principal.principalID, serverSessionID: principal.serverSessionID)
            return Self.jsonOrError(.ok, copy)
        } catch {
            return Self.failureResponse(error)
        }
    }

    private func exportReport(_ request: Request) async -> Response {
        if case .failure(let denied) = await guardRequest(request) { return denied }
        let caps = AuditCenterCapabilitiesResponse.fromInventory(inventory)
        let reason = (!caps.exportAvailable || inventory != .current)
            ? "report_only_export_blocked"
            : "signing_unavailable_no_approved_signer"
        let envelope = ExportBlockResponse(
            error: reason,
            code: HTTPResponse.Status.unprocessableContent.code,
            exportAvailable: false,
            signingAvailable: caps.signingAvailable,
            conformanceStatus: inventory.conformanceStatus
        )
        return Self.jsonOrError(.unprocessableContent, envelope)
    }
}

extension AuditCenterController {
    private func getCapabilities(_ request: Request) async -> Response {
        if case .failure(let denied) = await guardRequest(request) { return denied }
        guard request.uri.query == nil else {
            return Self.errorResponse(.badRequest, "invalid_query")
        }
        do {
            let body = try await request.body.collect(upTo: 1)
            guard body.readableBytes == 0 else {
                return Self.errorResponse(.badRequest, "unexpected_body")
            }
        } catch {
            return Self.errorResponse(.badRequest, "unexpected_body")
        }
        return Self.jsonOrError(.ok, AuditCenterCapabilitiesResponse.fromInventory(inventory))
    }

    private static func jsonOrError<T: Encodable>(_ status: HTTPResponse.Status, _ payload: T) -> Response {
        do {
            return try WebAdminController.jsonResponse(status, payload, cacheControl: "no-store")
        } catch {
            return errorResponse(.internalServerError, "encoding_error")
        }
    }

    private static func errorResponse(_ status: HTTPResponse.Status, _ code: String) -> Response {
        var response = ProviderErrorResponse.response(status: status, message: code, shape: .native)
        response.headers[.cacheControl] = "no-store"
        return response
    }

    private static func failureResponse(_ failure: AuditCenterFailure) -> Response {
        let status: HTTPResponse.Status = switch failure {
        case .unauthorized: .unauthorized
        case .forbidden, .accountRevoked: .forbidden
        case .invalidRequest, .missingAuditFlag, .invalidFlags, .invalidEvidence: .badRequest
        case .unsupportedMethod, .blockedAction: .unprocessableContent
        case .duplicateRequestMismatch, .busy, .cancelled: .conflict
        case .hostUnavailable: .serviceUnavailable
        case .notFound: .notFound
        case .executionFailed: .internalServerError
        }
        return errorResponse(status, failure.errorCode)
    }
}
