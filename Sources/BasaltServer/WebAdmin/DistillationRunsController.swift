import BasaltCore
import Foundation
import HTTPTypes
import Hummingbird

package struct DistillationRunsController: Sendable {
    fileprivate enum Action {
        case connectors
        case validate
        case launch
        case lookupRequest
        case status
        case cancel
        case pull
        case publish
    }

    private struct EmptyBody: Codable, Sendable {}

    package let registry: DistillationRunRegistryActor
    package let configured: Bool
    package let serverSessionID: String
    package let resolvePrincipal: @Sendable (Request) -> String?
    package let accountActive: @Sendable (String) async -> Bool

    package init(
        registry: DistillationRunRegistryActor,
        configured: Bool,
        serverSessionID: String = "studio-session-\(UUID().uuidString)",
        resolvePrincipal: @escaping @Sendable (Request) -> String? = DistillationRunsController.defaultPrincipal,
        accountActive: @escaping @Sendable (String) async -> Bool = { _ in true }
    ) {
        self.registry = registry
        self.configured = configured
        self.serverSessionID = serverSessionID
        self.resolvePrincipal = resolvePrincipal
        self.accountActive = accountActive
    }

    package static func defaultPrincipal(_ request: Request) -> String? {
        if let auth = request.headers[.authorization] {
            let parts = auth.split(separator: " ", maxSplits: 1)
            if parts.count == 2, parts[0].lowercased() == "bearer", !parts[1].isEmpty {
                let hash = CanonicalManifestDigest.sha256Hex(of: Data(parts[1].utf8))
                return "principal-\(hash.prefix(24))"
            }
        }
        if let header = HTTPField.Name("x-api-key"),
           let key = request.headers[values: header].first, !key.isEmpty {
            let hash = CanonicalManifestDigest.sha256Hex(of: Data(key.utf8))
            return "principal-\(hash.prefix(24))"
        }
        return nil
    }

    package func add(to group: RouterGroup<BasicRequestContext>) {
        group.get("/studio/distillation/connectors") { await handle(.connectors, $0, $1) }
        group.post("/studio/distillation/validate") { await handle(.validate, $0, $1) }
        group.post("/studio/distillation/runs") { await handle(.launch, $0, $1) }
        group.get("/studio/distillation/requests/{requestID}/digest/{digest}") { await handle(.lookupRequest, $0, $1) }
        group.get("/studio/distillation/runs/{id}") { await handle(.status, $0, $1) }
        group.post("/studio/distillation/runs/{id}/cancel") { await handle(.cancel, $0, $1) }
        group.post("/studio/distillation/runs/{id}/pull") { await handle(.pull, $0, $1) }
        group.post("/studio/distillation/runs/{id}/publish") { await handle(.publish, $0, $1) }
    }

    private enum GuardOutcome {
        case allowed(DistillationRunOwner)
        case rejected(Response)
    }

    private func handle(
        _ action: Action,
        _ request: Request,
        _ context: BasicRequestContext
    ) async -> Response {
        let owner: DistillationRunOwner
        switch await guardAccess(request) {
        case .allowed(let resolved):
            owner = resolved
        case .rejected(let response):
            return response
        }
        guard request.uri.query == nil else {
            return Self.errorResponse(.badRequest, "invalid_request")
        }
        do {
            if request.method == .post {
                guard RequestGuardMiddleware.has(.applicationJson, request) else {
                    return Self.errorResponse(.unsupportedMediaType, "json_required")
                }
                let data = try await WebAdminController.collectJSONBody(request)
                return try await handlePost(action, data: data, owner: owner, context: context)
            }
            return try await handleGet(action, owner: owner, context: context)
        } catch let error as DistillationRunError {
            return Self.errorResponse(error.httpStatus, error.errorCode)
        } catch let error as WebAdminController.WebAdminBodyFailure {
            var response = error.response(path: request.uri.path)
            response.headers[.cacheControl] = "no-store"
            return response
        } catch {
            return Self.errorResponse(.internalServerError, "server_error")
        }
    }

    private func guardAccess(_ request: Request) async -> GuardOutcome {
        guard configured else {
            return .rejected(Self.errorResponse(.unauthorized, "unauthorized"))
        }
        let rateKey = request.headers[APIKeyAuthenticator<BasicRequestContext>.rateKeyHeader]
        if let rateKey, rateKey == "telemetry" || rateKey.hasPrefix("vk:") {
            return .rejected(Self.errorResponse(.forbidden, "forbidden"))
        }
        guard rateKey == "master" else {
            return .rejected(Self.errorResponse(.unauthorized, "unauthorized"))
        }
        guard RequestGuardMiddleware.allowsBrowser(request) else {
            return .rejected(Self.errorResponse(.forbidden, "forbidden"))
        }
        guard let principalID = resolvePrincipal(request),
              DistillationLaunchRequest.isValidRequestID(principalID),
              DistillationLaunchRequest.isValidRequestID(serverSessionID) else {
            return .rejected(Self.errorResponse(.unauthorized, "unauthorized"))
        }
        guard await accountActive(principalID) else {
            return .rejected(Self.errorResponse(.forbidden, "account_revoked"))
        }
        return .allowed(DistillationRunOwner(principalID: principalID, serverSessionID: serverSessionID))
    }
}

private extension DistillationRunsController {
    func handleGet(
        _ action: Action,
        owner: DistillationRunOwner,
        context: BasicRequestContext
    ) async throws -> Response {
        switch action {
        case .connectors:
            let payload = DistillationConnectorListResponse(connectors: await registry.connectors())
            return try Self.jsonResponse(.ok, payload)
        case .lookupRequest:
            let requestID = try Self.extractPathParam("requestID", context: context, errorCode: "invalid_request_id")
            let digest = try Self.extractDigest(context)
            let receipt = try await registry.lookupByRequest(requestID: requestID, launchConfirmDigest: digest, owner: owner)
            return try Self.jsonResponse(.ok, receipt)
        case .status:
            let runID = try Self.extractRunID(context)
            let receipt = try await registry.status(runID: runID, owner: owner)
            return try Self.jsonResponse(.ok, receipt)
        case .validate, .launch, .cancel, .pull, .publish:
            throw DistillationRunError.invalidRequest("invalid_method")
        }
    }

    func handlePost(
        _ action: Action,
        data: Data,
        owner: DistillationRunOwner,
        context: BasicRequestContext
    ) async throws -> Response {
        switch action {
        case .validate:
            let spec = try Self.decodeStrict(DistillationRunSpec.self, from: data)
            let preview = try await registry.validate(spec)
            return try Self.jsonResponse(.ok, preview)
        case .launch:
            let launch = try Self.decodeStrict(DistillationLaunchRequest.self, from: data)
            let receipt = try await registry.launch(launch, owner: owner)
            return try Self.jsonResponse(.accepted, receipt)
        case .cancel:
            _ = try Self.decodeStrict(EmptyBody.self, from: data)
            let runID = try Self.extractRunID(context)
            let receipt = try await registry.cancel(runID: runID, owner: owner)
            return try Self.jsonResponse(.ok, receipt)
        case .pull:
            let runID = try Self.extractRunID(context)
            let confirm = try Self.decodeStrict(DistillationPullConfirmation.self, from: data)
            guard confirm.runID == runID else {
                throw DistillationRunError.invalidRequest("run_id_mismatch")
            }
            let receipt = try await registry.pull(confirm, owner: owner)
            return try Self.jsonResponse(.ok, receipt)
        case .publish:
            let runID = try Self.extractRunID(context)
            let confirm = try Self.decodeStrict(DistillationPublishConfirmation.self, from: data)
            guard confirm.runID == runID else {
                throw DistillationRunError.invalidRequest("run_id_mismatch")
            }
            let receipt = try await registry.publish(confirm, owner: owner)
            return try Self.jsonResponse(.ok, receipt)
        case .connectors, .lookupRequest, .status:
            throw DistillationRunError.invalidRequest("invalid_method")
        }
    }

    static func extractRunID(_ context: BasicRequestContext) throws(DistillationRunError) -> String {
        try extractPathParam("id", context: context, errorCode: "invalid_run_id")
    }

    static func extractPathParam(
        _ name: String,
        context: BasicRequestContext,
        errorCode: String
    ) throws(DistillationRunError) -> String {
        guard let raw = context.parameters.get(name),
              DistillationLaunchRequest.isValidRequestID(raw) else {
            throw .invalidRequest(errorCode)
        }
        return raw
    }

    static func extractDigest(_ context: BasicRequestContext) throws(DistillationRunError) -> String {
        guard let raw = context.parameters.get("digest"),
              DistillationEndpointRedactor.isHexSHA256(raw) else {
            throw .invalidRequest("invalid_launch_confirm_digest")
        }
        return raw
    }

    static func decodeStrict<T: Codable>(
        _ type: T.Type,
        from data: Data
    ) throws(DistillationRunError) -> T {
        guard let value = OrderedJSON.decodeExact(type, from: data, allowingNull: { _, _ in true }) else {
            throw .invalidRequest("invalid_json_payload")
        }
        return value
    }

    static func jsonResponse<T: Encodable>(
        _ status: HTTPResponse.Status,
        _ value: T
    ) throws -> Response {
        try WebAdminController.jsonResponse(status, value, cacheControl: "no-store")
    }

    static func errorResponse(_ status: HTTPResponse.Status, _ code: String) -> Response {
        var response = ProviderErrorResponse.response(status: status, message: code, shape: .native)
        response.headers[.cacheControl] = "no-store"
        return response
    }
}

private extension DistillationRunError {
    var httpStatus: HTTPResponse.Status {
        switch self {
        case .hostUnavailable: .serviceUnavailable
        case .forbiddenOwnership: .forbidden
        case .invalidRequest: .badRequest
        case .incompatibleRecipe, .confirmationRequired, .integrityMismatch, .pathViolation: .unprocessableContent
        case .duplicateRequestMismatch, .corpusDrift, .conflict: .conflict
        case .notFound: .notFound
        case .providerFailed: .badGateway
        }
    }
}
