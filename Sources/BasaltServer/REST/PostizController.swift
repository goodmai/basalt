import BasaltCore
import Foundation
import HTTPTypes
import Hummingbird

public struct PostizController: Sendable {
    public static let pathPrefix = "/api/v1/publish/postiz"
    static let jsonBodyLimit = 256 * 1024
    private static let forbiddenOverrideKeys: Set<String> = [
        "baseURL", "base_url", "endpoint", "providerBaseURL",
        "path", "filePath", "file_path", "localPath", "local_path", "url", "base64", "data",
    ]

    private let client: PostizClientActor
    private let serverPrincipalID: String?
    private let serverSessionID: String
    private let allowedOrigins: Set<String>
    private let isPrincipalActive: @Sendable (String) async -> Bool

    public init(
        client: PostizClientActor,
        masterKey: String?,
        serverSessionID: String = "default",
        allowedOrigins: [String] = [],
        isPrincipalActive: @escaping @Sendable (String) async -> Bool = { !$0.isEmpty }
    ) {
        self.client = client
        let trimmedKey = masterKey?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        self.serverPrincipalID = trimmedKey.isEmpty
            ? nil
            : CanonicalManifestDigest.sha256Hex(of: Data(trimmedKey.utf8))
        self.serverSessionID = serverSessionID
        self.allowedOrigins = Set(allowedOrigins.compactMap { RequestGuardMiddleware.parseOrigin($0)?.origin })
        self.isPrincipalActive = isPrincipalActive
    }

    public static func principalID(forMasterKey masterKey: String) -> String {
        CanonicalManifestDigest.sha256Hex(of: Data(masterKey.trimmingCharacters(in: .whitespacesAndNewlines).utf8))
    }

    public func add(to group: RouterGroup<BasicRequestContext>) {
        let postiz = group.group("/publish/postiz")
        postiz.get("/status", use: status)
        postiz.get("/integrations", use: integrations)
        postiz.post("/media", use: uploadMedia)
        postiz.post("/posts", use: createPost)
        postiz.get("/posts", use: listPosts)
        postiz.post("/reconcile/:reservationId", use: reconcile)
        postiz.delete("/posts/:id", use: deletePost)
        postiz.get("/analytics/:integrationId", use: analytics)
    }

    @Sendable
    func status(request: Request, context: BasicRequestContext) async -> Response {
        if let denied = await guardAccess(request) { return denied }
        return encodeResponse(.ok, await client.status())
    }

    @Sendable
    func integrations(request: Request, context: BasicRequestContext) async -> Response {
        if let denied = await guardAccess(request) { return denied }
        do throws(PostizError) {
            return encodeResponse(.ok, try await client.listIntegrations())
        } catch {
            return errorResponse(error)
        }
    }

    @Sendable
    func uploadMedia(request: Request, context: BasicRequestContext) async -> Response {
        let principalID: String
        switch await verifyAccessAndPrincipal(request) {
        case .failure(let response): return response
        case .success(let id): principalID = id
        }
        let body: Data
        switch await collectAndValidateJSONBody(request) {
        case .failure(let response): return response
        case .success(let data): body = data
        }
        let decoded: PostizMediaArtifactUploadRequest
        do {
            decoded = try JSONDecoder().decode(PostizMediaArtifactUploadRequest.self, from: body)
        } catch {
            return errorResponse(.invalidRequest(reason: "invalid artifact upload request payload"))
        }
        do throws(PostizError) {
            return encodeResponse(.ok, try await client.uploadAuthorizedArtifact(decoded, principalID: principalID))
        } catch {
            return errorResponse(error)
        }
    }

    @Sendable
    func createPost(request: Request, context: BasicRequestContext) async -> Response {
        let principalID: String
        switch await verifyAccessAndPrincipal(request) {
        case .failure(let response): return response
        case .success(let id): principalID = id
        }
        let body: Data
        switch await collectAndValidateJSONBody(request) {
        case .failure(let response): return response
        case .success(let data): body = data
        }
        var decoded: PostizPublishRequest
        do {
            decoded = try JSONDecoder().decode(PostizPublishRequest.self, from: body)
        } catch {
            return errorResponse(.invalidRequest(reason: "invalid postiz publish payload"))
        }
        decoded.accountID = principalID
        decoded.serverSessionID = serverSessionID
        do throws(PostizError) {
            return encodeResponse(.ok, try await client.publish(decoded))
        } catch {
            return errorResponse(error)
        }
    }

    @Sendable
    func listPosts(request: Request, context: BasicRequestContext) async -> Response {
        if let denied = await guardAccess(request) { return denied }
        let query = request.uri.queryParameters
        do throws(PostizError) {
            let start = query.get("startDate").map { String($0) }
            let end = query.get("endDate").map { String($0) }
            return encodeResponse(.ok, try await client.listPosts(startDate: start, endDate: end))
        } catch {
            return errorResponse(error)
        }
    }

    @Sendable
    func reconcile(request: Request, context: BasicRequestContext) async -> Response {
        let principalID: String
        switch await verifyAccessAndPrincipal(request) {
        case .failure(let response): return response
        case .success(let id): principalID = id
        }
        guard let reservationID = context.parameters.get("reservationId"), !reservationID.isEmpty else {
            return errorResponse(.invalidRequest(reason: "missing reservationId"))
        }
        do throws(PostizError) {
            let updated = try await client.reconcile(
                reservationID: reservationID,
                principalID: principalID,
                serverSessionID: serverSessionID
            )
            return encodeResponse(.ok, updated)
        } catch {
            return errorResponse(error)
        }
    }

    @Sendable
    func deletePost(request: Request, context: BasicRequestContext) async -> Response {
        if let denied = await guardAccess(request) { return denied }
        guard let postID = context.parameters.get("id"), !postID.isEmpty else {
            return errorResponse(.invalidRequest(reason: "missing post id"))
        }
        do throws(PostizError) {
            try await client.deletePost(id: postID)
            return encodeResponse(.ok, DeleteEnvelope(deleted: true, id: postID))
        } catch {
            return errorResponse(error)
        }
    }

    @Sendable
    func analytics(request: Request, context: BasicRequestContext) async -> Response {
        if let denied = await guardAccess(request) { return denied }
        guard let integrationID = context.parameters.get("integrationId"), !integrationID.isEmpty else {
            return errorResponse(.invalidRequest(reason: "missing integrationId"))
        }
        let days = request.uri.queryParameters.get("date").flatMap { Int($0) } ?? 7
        do throws(PostizError) {
            return encodeResponse(.ok, try await client.analytics(integrationID: integrationID, days: days))
        } catch {
            return errorResponse(error)
        }
    }
}

extension PostizController {
    private struct DeleteEnvelope: Encodable {
        let deleted: Bool
        let id: String
    }

    private enum AccessResult {
        case success(String)
        case failure(Response)
    }

    private func guardAccess(_ request: Request) async -> Response? {
        if case .failure(let response) = await verifyAccessAndPrincipal(request) {
            return response
        }
        return nil
    }

    private func verifyAccessAndPrincipal(_ request: Request) async -> AccessResult {
        let rateKey = request.headers[APIKeyAuthenticator<BasicRequestContext>.rateKeyHeader]
        if let rateKey, rateKey.hasPrefix("vk:") || rateKey == "telemetry" {
            return .failure(Self.plainError(.forbidden, "forbidden"))
        }
        guard let principalID = serverPrincipalID, rateKey == "master" else {
            return .failure(Self.plainError(.unauthorized, "unauthorized"))
        }
        guard RequestGuardMiddleware.allowsBrowser(request), allowsOriginHeader(request) else {
            return .failure(Self.plainError(.forbidden, "forbidden_origin"))
        }
        guard await isPrincipalActive(principalID) else {
            return .failure(Self.plainError(.forbidden, "account_revoked"))
        }
        return .success(principalID)
    }

    private func allowsOriginHeader(_ request: Request) -> Bool {
        let origins = request.headers[values: .origin]
        guard !origins.isEmpty else { return true }
        guard origins.count == 1, let parsed = RequestGuardMiddleware.parseOrigin(origins[0]) else {
            return false
        }
        return allowedOrigins.contains(parsed.origin)
    }

    private enum BodyResult {
        case success(Data)
        case failure(Response)
    }

    private func collectAndValidateJSONBody(_ request: Request) async -> BodyResult {
        guard RequestGuardMiddleware.has(.applicationJson, request) else {
            return .failure(errorResponse(.unsupportedMediaType("application/json required")))
        }
        let body: Data
        do {
            let buffer = try await request.body.collect(upTo: Self.jsonBodyLimit)
            body = Data(buffer.readableBytesView)
        } catch {
            return .failure(errorResponse(.mediaTooLarge(bytes: Self.jsonBodyLimit + 1, limitBytes: Self.jsonBodyLimit)))
        }
        if hasForbiddenKey(body) {
            return .failure(errorResponse(.invalidRequest(reason: "raw paths, URLs, inline base64, and origin overrides are forbidden")))
        }
        return .success(body)
    }

    private func hasForbiddenKey(_ data: Data) -> Bool {
        guard let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return false }
        return obj.keys.contains { Self.forbiddenOverrideKeys.contains($0) }
    }

    private func encodeResponse<T: Encodable>(_ status: HTTPResponse.Status, _ value: T) -> Response {
        do {
            return try WebAdminController.jsonResponse(status, value, cacheControl: "no-store")
        } catch {
            return Self.plainError(.internalServerError, "encode_error")
        }
    }

    private func errorResponse(_ error: PostizError) -> Response {
        let retryAfter: String?
        if case .rateLimited(let seconds) = error {
            retryAfter = String(seconds)
        } else {
            retryAfter = nil
        }
        var response = ProviderErrorResponse.response(
            status: HTTPResponse.Status(code: error.httpStatus),
            message: error.redactedCode,
            shape: .native,
            retryAfter: retryAfter
        )
        response.headers[.cacheControl] = "no-store"
        return response
    }

    private static func plainError(_ status: HTTPResponse.Status, _ code: String) -> Response {
        var response = ProviderErrorResponse.response(status: status, message: code, shape: .native)
        response.headers[.cacheControl] = "no-store"
        return response
    }
}
