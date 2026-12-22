import BasaltCore
import Foundation
import HTTPTypes
import Hummingbird

package struct LabsCampaignsController: Sendable {
    package static let bodyLimit = 16_384

    private let state: LabsCampaignStateActor
    private let configuredMasterKey: String?
    private let serverSessionID: String
    private let isAccountActive: @Sendable (String) async -> Bool
    private let principalIDResolver: (@Sendable (Request) -> String?)?

    package init(
        state: LabsCampaignStateActor,
        configuredMasterKey: String?,
        serverSessionID: String = UUID().uuidString,
        isAccountActive: @escaping @Sendable (String) async -> Bool = { _ in true },
        principalIDResolver: (@Sendable (Request) -> String?)? = nil
    ) {
        self.state = state
        self.configuredMasterKey = configuredMasterKey
        self.serverSessionID = serverSessionID
        self.isAccountActive = isAccountActive
        self.principalIDResolver = principalIDResolver
    }

    package func add(to group: RouterGroup<BasicRequestContext>) {
        group.get("/labs/campaigns/state") { request, _ in await handleState(request) }
        group.post("/labs/campaigns/board/move") { request, _ in await handleBoardMove(request) }
        group.post("/labs/campaigns/arena/run") { request, _ in await handleArenaRun(request) }
        group.post("/labs/campaigns/steps/record") { request, _ in await handleStepRecord(request) }
    }

    private func handleState(_ request: Request) async -> Response {
        switch await authorize(request) {
        case .failure(let response):
            return response
        case .success(let principal):
            guard request.uri.query == nil else { return Self.error(.badRequest, "invalid_query") }
            do {
                let snapshot = await state.snapshot(principal: principal)
                return try WebAdminController.jsonResponse(.ok, snapshot, cacheControl: "no-store")
            } catch {
                return Self.error(.internalServerError, "server_error")
            }
        }
    }

    private func handleBoardMove(_ request: Request) async -> Response {
        await handleMutation(request, allowedKeys: LabsBoardMoveRequest.allowedJSONKeys, decode: LabsBoardMoveRequest.self) { body, principal throws(LabsCampaignError) in
            try await state.applyBoardMove(body, principal: principal)
        }
    }

    private func handleArenaRun(_ request: Request) async -> Response {
        await handleMutation(request, allowedKeys: LabsArenaRunRequest.allowedJSONKeys, decode: LabsArenaRunRequest.self) { body, principal throws(LabsCampaignError) in
            try await state.runArena(body, principal: principal)
        }
    }

    private func handleStepRecord(_ request: Request) async -> Response {
        await handleMutation(
            request,
            allowedKeys: LabsStepRecordRequest.allowedJSONKeys,
            decode: LabsStepRecordRequest.self,
            extraKeyMessage: "client_progress_fields_forbidden"
        ) { body, principal throws(LabsCampaignError) in
            try await state.recordVerifiedStep(body, principal: principal)
        }
    }

    private func handleMutation<Body: Decodable & Sendable, ResultValue: Encodable & Sendable>(
        _ request: Request,
        allowedKeys: Set<String>,
        decode type: Body.Type,
        extraKeyMessage: String = "unknown_fields_not_allowed",
        execute: (Body, LabsServerPrincipal) async throws(LabsCampaignError) -> ResultValue
    ) async -> Response {
        let principal: LabsServerPrincipal
        switch await authorize(request) {
        case .failure(let response): return response
        case .success(let verified): principal = verified
        }
        guard request.uri.query == nil else { return Self.error(.badRequest, "invalid_query") }
        guard RequestGuardMiddleware.has(.applicationJson, request) else { return Self.error(.unsupportedMediaType, "json_required") }
        let data: Data
        do {
            let buffer = try await request.body.collect(upTo: Self.bodyLimit)
            data = Data(buffer.readableBytesView)
        } catch let httpError as any HTTPResponseError where httpError.status == .contentTooLarge {
            return Self.error(.contentTooLarge, "too_large")
        } catch {
            return Self.error(.badRequest, "invalid_body")
        }
        guard Self.hasStrictObjectKeys(data, allowed: allowedKeys) else {
            return Self.error(.badRequest, extraKeyMessage)
        }
        guard let decoded = try? JSONDecoder().decode(type, from: data) else {
            return Self.error(.badRequest, "invalid_json")
        }
        do {
            let result = try await execute(decoded, principal)
            return try WebAdminController.jsonResponse(.ok, result, cacheControl: "no-store")
        } catch let failure as LabsCampaignError {
            return Self.mapError(failure)
        } catch {
            return Self.error(.internalServerError, "server_error")
        }
    }

    private enum AuthOutcome {
        case success(LabsServerPrincipal)
        case failure(Response)
    }

    private func authorize(_ request: Request) async -> AuthOutcome {
        guard let configuredMasterKey, !configuredMasterKey.isEmpty else {
            return .failure(Self.error(.unauthorized, "unauthorized"))
        }
        let rateKey = request.headers[APIKeyAuthenticator<BasicRequestContext>.rateKeyHeader]
        if let rateKey, rateKey.hasPrefix("vk:") || rateKey == "telemetry" {
            return .failure(Self.error(.forbidden, "forbidden"))
        }
        guard rateKey == "master" else {
            return .failure(Self.error(.unauthorized, "unauthorized"))
        }
        guard RequestGuardMiddleware.allowsBrowser(request) else {
            return .failure(Self.error(.forbidden, "forbidden"))
        }
        guard let resolver = principalIDResolver,
              let derivedID = resolver(request),
              !derivedID.isEmpty else {
            return .failure(Self.error(.forbidden, "principal_unavailable"))
        }
        guard await isAccountActive(derivedID) else {
            return .failure(Self.error(.forbidden, "account_revoked"))
        }
        return .success(LabsServerPrincipal(principalID: derivedID, serverSessionID: serverSessionID))
    }

    private static func hasStrictObjectKeys(_ data: Data, allowed: Set<String>) -> Bool {
        guard case .object(let members)? = OrderedJSON.parse(data) else { return false }
        var seen: Set<String> = []
        for member in members {
            guard allowed.contains(member.key), seen.insert(member.key).inserted else { return false }
        }
        return true
    }

    private static func mapError(_ error: LabsCampaignError) -> Response {
        switch error {
        case .hostUnavailable: Self.error(.serviceUnavailable, "host_unavailable")
        case .unknownStep: Self.error(.badRequest, "unknown_step")
        case .invalidRequest: Self.error(.badRequest, "invalid_request")
        case .prerequisiteNotMet: Self.error(.unprocessableContent, "prerequisite_not_met")
        case .accountRevoked: Self.error(.forbidden, "account_revoked")
        case .receiptRejected(let status):
            switch status {
            case .stale: Self.error(.conflict, "stale_receipt")
            case .unavailable: Self.error(.serviceUnavailable, "host_unavailable")
            case .cancelled, .failed, .mismatched, .succeeded: Self.error(.unprocessableContent, "receipt_rejected")
            }
        case .boardFailure(let boardError):
            switch boardError {
            case .staleSession: Self.error(.conflict, "stale_session")
            case .illegalMove, .gameAlreadyFinished, .invalidBoard, .invalidReplayIndex, .emptyJournalField:
                Self.error(.unprocessableContent, "illegal_move")
            }
        }
    }

    private static func error(_ status: HTTPResponse.Status, _ code: String) -> Response {
        let message = status == .internalServerError ? "server_error" : code
        var response = ProviderErrorResponse.response(status: status, message: message, shape: .native)
        response.headers[.cacheControl] = "no-store"
        return response
    }
}
