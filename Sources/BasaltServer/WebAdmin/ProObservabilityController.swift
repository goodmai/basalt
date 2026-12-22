import BasaltCore
import Foundation
import HTTPTypes
import Hummingbird
import NIOCore

package struct ProObservabilityAccessConfig: Sendable {
    package let configured: Bool
    package let researchTools: Bool
    package let toolFilter: MCPToolFilter
    package let serverSessionID: String
    package let masterKeyDigest: String

    package init(
        configured: Bool,
        researchTools: Bool = false,
        toolFilter: MCPToolFilter = .standard,
        serverSessionID: String = UUID().uuidString,
        masterKeyDigest: String = ""
    ) {
        self.configured = configured
        self.researchTools = researchTools
        self.toolFilter = toolFilter
        self.serverSessionID = serverSessionID
        self.masterKeyDigest = masterKeyDigest
    }
}

package struct ProObservabilityController: Sendable {
    static let bodyLimit = 64 * 1024

    let host: any ProObservabilityHost
    let access: ProObservabilityAccessConfig
    let principalResolver: @Sendable (Request) async -> TrustedPrincipal?
    let principalRegistry: ProPrincipalRegistry?

    package init(
        host: any ProObservabilityHost = UnavailableProObservabilityHost(),
        access: ProObservabilityAccessConfig,
        principalRegistry: ProPrincipalRegistry? = nil,
        principalResolver: (@Sendable (Request) async -> TrustedPrincipal?)? = nil
    ) {
        self.host = host
        self.access = access
        self.principalRegistry = principalRegistry
        if let principalResolver {
            self.principalResolver = principalResolver
        } else {
            let derivedID = access.masterKeyDigest.isEmpty
                ? CanonicalManifestDigest.sha256Hex(of: Data("master:\(access.serverSessionID)".utf8))
                : access.masterKeyDigest
            let sessionID = access.serverSessionID
            let registry = principalRegistry
            self.principalResolver = { _ in
                if let registry {
                    return await registry.principal(for: derivedID)
                }
                return TrustedPrincipal(principalID: derivedID, serverSessionID: sessionID, isActive: true)
            }
        }
    }

    package func add(to group: RouterGroup<BasicRequestContext>) {
        group.get("/pro/observability/snapshot") { request, _ in
            await handleSnapshot(request)
        }
        group.get("/pro/observability/stream") { request, _ in
            await handleStream(request)
        }
        group.post("/pro/surgery/plan") { request, _ in
            await handlePlan(request)
        }
        group.post("/pro/surgery/apply") { request, _ in
            await handleApply(request)
        }
        group.post("/pro/surgery/gate") { request, _ in
            await handleGate(request)
        }
        group.post("/pro/surgery/undo") { request, _ in
            await handleUndo(request)
        }
        group.get("/pro/surgery/status/{planId}") { request, context in
            await handleStatus(request, context: context)
        }
    }

    private func handleSnapshot(_ request: Request) async -> Response {
        let principal: TrustedPrincipal
        switch await authorize(request, requiredTool: "trace_run") {
        case .success(let resolved): principal = resolved
        case .failure(let rejected): return rejected
        }
        do {
            let snapshot = try await host.snapshot(sessionID: principal.scopedSessionID)
            return try Self.json(.ok, snapshot)
        } catch let error as ProSurgeryError {
            return Self.errorResponse(for: error)
        } catch {
            return Self.error(.internalServerError, "server_error")
        }
    }

    private func handleStream(_ request: Request) async -> Response {
        let principal: TrustedPrincipal
        switch await authorize(request, requiredTool: "trace_run") {
        case .success(let resolved): principal = resolved
        case .failure(let rejected): return rejected
        }
        do throws(ProSurgeryError) {
            let subscription = try await host.subscribe(sessionID: principal.scopedSessionID)
            return sseResponse(subscription, principal: principal)
        } catch {
            return Self.errorResponse(for: error)
        }
    }
}

extension ProObservabilityController {
    private func handlePlan(_ request: Request) async -> Response {
        let principal: TrustedPrincipal
        switch await authorize(request) {
        case .success(let resolved): principal = resolved
        case .failure(let rejected): return rejected
        }
        guard anySurgeryOperationAllowed else {
            return Self.error(.forbidden, "research_tools_disabled")
        }
        do {
            let raw: SurgeryPlanRequest = try await decodeJSONBody(request)
            guard access.toolFilter.allows(raw.kind.mcpToolName, researchTools: access.researchTools) else {
                return Self.error(.forbidden, "research_tools_disabled")
            }
            let bound = SurgeryPlanRequest(
                sessionID: principal.scopedSessionID,
                kind: raw.kind,
                target: raw.target,
                scale: raw.scale,
                note: raw.note,
                ttlMs: raw.ttlMs
            )
            let token = try await host.planSurgery(bound)
            return try Self.json(.ok, token)
        } catch let error as ProSurgeryError {
            return Self.errorResponse(for: error)
        } catch let error as RequestBodyFailure {
            return error.response
        } catch {
            return Self.error(.internalServerError, "server_error")
        }
    }

    private func handleApply(_ request: Request) async -> Response {
        let principal: TrustedPrincipal
        switch await authorize(request) {
        case .success(let resolved): principal = resolved
        case .failure(let rejected): return rejected
        }
        guard anySurgeryOperationAllowed else {
            return Self.error(.forbidden, "research_tools_disabled")
        }
        do {
            let raw: SurgeryApplyRequest = try await decodeJSONBody(request)
            let bound = SurgeryApplyRequest(
                planID: raw.planID,
                sessionID: principal.scopedSessionID,
                canonicalOperationDigest: raw.canonicalOperationDigest,
                confirmApply: raw.confirmApply
            )
            guard let tool = await host.plannedToolName(planID: bound.planID, sessionID: bound.sessionID) else {
                _ = try await host.surgeryStatus(planID: bound.planID, sessionID: bound.sessionID)
                return Self.error(.forbidden, "research_tools_disabled")
            }
            guard access.toolFilter.allows(tool, researchTools: access.researchTools) else {
                return Self.error(.forbidden, "research_tools_disabled")
            }
            let status = try await host.applySurgery(bound)
            return try Self.json(.ok, status)
        } catch let error as ProSurgeryError {
            return Self.errorResponse(for: error)
        } catch let error as RequestBodyFailure {
            return error.response
        } catch {
            return Self.error(.internalServerError, "server_error")
        }
    }

    private func handleGate(_ request: Request) async -> Response {
        let principal: TrustedPrincipal
        switch await authorize(request, requiredTool: "gate_check") {
        case .success(let resolved): principal = resolved
        case .failure(let rejected): return rejected
        }
        do {
            let raw: SurgeryGateRequest = try await decodeJSONBody(request)
            let bound = SurgeryGateRequest(
                planID: raw.planID,
                sessionID: principal.scopedSessionID,
                overlayID: raw.overlayID,
                maxKLThreshold: raw.maxKLThreshold
            )
            let status = try await host.gateSurgery(bound)
            return try Self.json(.ok, status)
        } catch let error as ProSurgeryError {
            return Self.errorResponse(for: error)
        } catch let error as RequestBodyFailure {
            return error.response
        } catch {
            return Self.error(.internalServerError, "server_error")
        }
    }

    private func handleUndo(_ request: Request) async -> Response {
        let principal: TrustedPrincipal
        switch await authorize(request, requiredTool: "overlay_undo") {
        case .success(let resolved): principal = resolved
        case .failure(let rejected): return rejected
        }
        do {
            let raw: SurgeryUndoRequest = try await decodeJSONBody(request)
            let bound = SurgeryUndoRequest(
                sessionID: principal.scopedSessionID,
                overlayID: raw.overlayID,
                expectedModelGeneration: raw.expectedModelGeneration,
                expectedBaseWeightRevision: raw.expectedBaseWeightRevision
            )
            let status = try await host.undoSurgery(bound)
            return try Self.json(.ok, status)
        } catch let error as ProSurgeryError {
            return Self.errorResponse(for: error)
        } catch let error as RequestBodyFailure {
            return error.response
        } catch {
            return Self.error(.internalServerError, "server_error")
        }
    }

    private func handleStatus(_ request: Request, context: BasicRequestContext) async -> Response {
        let principal: TrustedPrincipal
        switch await authorize(request, requiredTool: "overlays_list") {
        case .success(let resolved): principal = resolved
        case .failure(let rejected): return rejected
        }
        guard let planID = context.parameters.get("planId"), !planID.isEmpty else {
            return Self.error(.badRequest, "invalid_plan_id")
        }
        do {
            let status = try await host.surgeryStatus(planID: planID, sessionID: principal.scopedSessionID)
            return try Self.json(.ok, status)
        } catch let error as ProSurgeryError {
            return Self.errorResponse(for: error)
        } catch {
            return Self.error(.internalServerError, "server_error")
        }
    }
}

extension ProObservabilityController {
    private enum AuthOutcome {
        case success(TrustedPrincipal)
        case failure(Response)
    }

    private enum RequestBodyFailure: Error {
        case unsupportedMediaType
        case tooLarge
        case invalidJSON

        var response: Response {
            switch self {
            case .unsupportedMediaType: ProObservabilityController.error(.unsupportedMediaType, "json_required")
            case .tooLarge: ProObservabilityController.error(.contentTooLarge, "too_large")
            case .invalidJSON: ProObservabilityController.error(.badRequest, "invalid_json")
            }
        }
    }

    private var anySurgeryOperationAllowed: Bool {
        SurgeryOperationKind.allCases.contains { access.toolFilter.allows($0.mcpToolName, researchTools: access.researchTools) }
    }

    private func authorize(_ request: Request, requiredTool: String? = nil) async -> AuthOutcome {
        guard access.configured else { return .failure(Self.error(.unauthorized, "unauthorized")) }
        let rateKey = request.headers[APIKeyAuthenticator<BasicRequestContext>.rateKeyHeader]
        if let rateKey, rateKey.hasPrefix("vk:") || rateKey == "telemetry" {
            return .failure(Self.error(.forbidden, "forbidden"))
        }
        guard rateKey == "master" else { return .failure(Self.error(.unauthorized, "unauthorized")) }
        guard RequestGuardMiddleware.allowsBrowser(request) else {
            return .failure(Self.error(.forbidden, "forbidden"))
        }
        guard let principal = await principalResolver(request),
              !principal.principalID.isEmpty,
              !principal.serverSessionID.isEmpty else {
            return .failure(Self.error(.forbidden, "principal_unavailable"))
        }
        guard principal.isActive else {
            return .failure(Self.error(.forbidden, "account_revoked"))
        }
        if let registry = principalRegistry, !(await registry.isActive(principal.principalID)) {
            return .failure(Self.error(.forbidden, "account_revoked"))
        }
        if let requiredTool, !access.toolFilter.allows(requiredTool, researchTools: access.researchTools) {
            return .failure(Self.error(.forbidden, "research_tools_disabled"))
        }
        return .success(principal)
    }

    private func decodeJSONBody<T: Decodable>(_ request: Request) async throws(RequestBodyFailure) -> T {
        guard RequestGuardMiddleware.has(.applicationJson, request) else {
            throw .unsupportedMediaType
        }
        let buffer: ByteBuffer
        do {
            buffer = try await request.body.collect(upTo: Self.bodyLimit)
        } catch let error as any HTTPResponseError where error.status == .contentTooLarge {
            throw .tooLarge
        } catch {
            throw .invalidJSON
        }
        do {
            return try JSONDecoder().decode(T.self, from: Data(buffer.readableBytesView))
        } catch {
            throw .invalidJSON
        }
    }

    private func sseResponse(
        _ subscription: ProObservabilitySubscription,
        principal: TrustedPrincipal
    ) -> Response {
        let headers: HTTPFields = [
            .contentType: "text/event-stream",
            .cacheControl: "no-store",
        ]
        let registry = principalRegistry
        let principalID = principal.principalID
        let body = ResponseBody { writer in
            let watcher = await registry?.subscribeRevocation(principalID: principalID)
            let (merged, continuation) = AsyncStream<ProObservabilityStreamEvent>.makeStream(bufferingPolicy: .bufferingNewest(32))
            let forwarder = Task {
                for await event in subscription.events {
                    if let registry, !(await registry.isActive(principalID)) { break }
                    continuation.yield(event)
                }
                continuation.finish()
            }
            let revoker = Task {
                guard let watcher else { return }
                for await _ in watcher.stream {
                    forwarder.cancel()
                    continuation.finish()
                    break
                }
            }
            defer {
                forwarder.cancel()
                revoker.cancel()
                continuation.finish()
                await withTaskCancellationShield {
                    if let watcher, let registry {
                        await registry.unsubscribeRevocation(principalID: principalID, id: watcher.id)
                    }
                    await subscription.release()
                }
            }
            for await event in merged {
                try Task.checkCancellation()
                if let registry, !(await registry.isActive(principalID)) { break }
                let data = try WebAdminController.encodedJSON(event)
                let line = "event: \(event.eventName)\ndata: \(String(decoding: data, as: UTF8.self))\n\n"
                try await writer.write(ByteBuffer(string: line))
            }
            try await writer.finish(nil)
        }
        return Response(status: .ok, headers: headers, body: body)
    }

    private static func json<T: Encodable>(_ status: HTTPResponse.Status, _ value: T) throws -> Response {
        try WebAdminController.jsonResponse(status, value, cacheControl: "no-store")
    }

    private static func error(_ status: HTTPResponse.Status, _ code: String) -> Response {
        var response = ProviderErrorResponse.response(status: status, message: code, shape: .native)
        response.headers[.cacheControl] = "no-store"
        return response
    }

    private static func errorResponse(for failure: ProSurgeryError) -> Response {
        let status: HTTPResponse.Status = switch failure {
        case .hostUnavailable: .serviceUnavailable
        case .researchToolsDisabled, .sessionMismatch: .forbidden
        case .invalidRequest: .badRequest
        case .planNotFound: .notFound
        case .planExpired, .planAlreadyConsumed, .generationMismatch, .revisionMismatch,
             .overlayMismatch, .staleUndo, .digestMismatch, .busy, .planCapacityExceeded, .uncertainReconcileRequired:
            .conflict
        case .backendFailed: .internalServerError
        }
        return error(status, failure.wireCode)
    }
}
