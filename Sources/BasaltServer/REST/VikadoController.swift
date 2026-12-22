import BasaltCore
import Foundation
import HTTPTypes
import Hummingbird
import NIOCore

public struct VikadoRenderSubmissionRequest: Sendable, Codable, Equatable {
    public struct AssetInput: Sendable, Codable, Equatable {
        public let assetID: String
        public let filename: String
        public let contentType: String?
        public let base64Data: String
        public let expectedSHA256: String?
        public let expectedStoredName: String?

        public init(
            assetID: String,
            filename: String,
            contentType: String? = nil,
            base64Data: String,
            expectedSHA256: String? = nil,
            expectedStoredName: String? = nil
        ) {
            self.assetID = assetID
            self.filename = filename
            self.contentType = contentType
            self.base64Data = base64Data
            self.expectedSHA256 = expectedSHA256
            self.expectedStoredName = expectedStoredName
        }
    }

    public let project: VikadoProjectDocument
    public let assets: [AssetInput]
    public let requestID: String?
    public let sessionID: String?

    public init(
        project: VikadoProjectDocument,
        assets: [AssetInput],
        requestID: String? = nil,
        sessionID: String? = nil
    ) {
        self.project = project
        self.assets = assets
        self.requestID = requestID
        self.sessionID = sessionID
    }
}

public struct VikadoProjectExportRequest: Sendable, Codable, Equatable {
    public let id: String
    public let name: String
    public let preset: VikadoRenderPreset
    public let quality: VikadoRenderQuality
    public let assets: [VikadoAssetRef]
    public let srtContent: String?

    public init(
        id: String,
        name: String,
        preset: VikadoRenderPreset = .landscape16x9,
        quality: VikadoRenderQuality = .standard,
        assets: [VikadoAssetRef],
        srtContent: String? = nil
    ) {
        self.id = id
        self.name = name
        self.preset = preset
        self.quality = quality
        self.assets = assets
        self.srtContent = srtContent
    }
}

public struct VikadoTrustedPrincipal: Sendable, Equatable {
    public let principalID: String
    public let serverSessionID: String

    public init(principalID: String, serverSessionID: String) {
        self.principalID = principalID
        self.serverSessionID = serverSessionID
    }
}

public struct VikadoProjectExportResponse: Sendable, Codable, Equatable {
    public let schemaVersion: Int
    public let sha256Hex: String
    public let byteCount: Int
    public let projectJSON: String

    public init(schemaVersion: Int, sha256Hex: String, byteCount: Int, projectJSON: String) {
        self.schemaVersion = schemaVersion
        self.sha256Hex = sha256Hex
        self.byteCount = byteCount
        self.projectJSON = projectJSON
    }
}

public struct VikadoController: Sendable {
    public static let bodyLimit = 32 * 1024 * 1024
    public static let maxRawAssetBytes = 20 * 1024 * 1024
    static let expectedSHAHeader = HTTPField.Name("x-vikado-expected-sha256")!
    static let expectedBytesHeader = HTTPField.Name("x-vikado-expected-bytes")!

    private let client: VikadoClientActor
    private let hasMasterKey: Bool
    private let allowedOrigins: Set<String>
    private let loopbackPort: Int?
    private let principalResolver: @Sendable (Request) async -> VikadoTrustedPrincipal?
    private let accountValidator: @Sendable (String) async -> Bool
    private var principalRegistry: ProPrincipalRegistry?

    public init(
        client: VikadoClientActor,
        masterKeyConfigured: Bool,
        allowedOrigins: [String] = [],
        loopbackPort: Int? = nil,
        principalResolver: (@Sendable (Request) async -> VikadoTrustedPrincipal?)? = nil,
        accountValidator: @escaping @Sendable (String) async -> Bool = { _ in true }
    ) {
        self.client = client
        self.hasMasterKey = masterKeyConfigured
        self.allowedOrigins = Set(allowedOrigins.compactMap { RequestGuardMiddleware.parseOrigin($0)?.origin })
        self.loopbackPort = loopbackPort
        self.principalResolver = principalResolver ?? { request in
            Self.deriveServerPrincipal(from: request)
        }
        self.accountValidator = accountValidator
        self.principalRegistry = nil
    }

    package func withPrincipalRegistry(_ registry: ProPrincipalRegistry?) -> VikadoController {
        var copy = self
        copy.principalRegistry = registry
        return copy
    }

    public func add(to group: RouterGroup<BasicRequestContext>) {
        group.get("/adapters/vikado/status") { req, _ in await status(req) }
        group.post("/adapters/vikado/jobs/render") { req, _ in await submitRender(req) }
        group.get("/adapters/vikado/jobs/{id}") { req, ctx in await getJob(req, ctx) }
        group.get("/adapters/vikado/jobs/{id}/events") { req, ctx in await streamEvents(req, ctx) }
        group.delete("/adapters/vikado/jobs/{id}") { req, ctx in await cancelJob(req, ctx) }
        group.get("/adapters/vikado/jobs/{id}/download") { req, ctx in await downloadJob(req, ctx) }
        group.post("/adapters/vikado/projects/export") { req, _ in await exportProject(req) }
    }
}

private extension VikadoController {
    func status(_ request: Request) async -> Response {
        switch await authorize(request) {
        case .failure(let rejected): return rejected
        case .success: break
        }
        let snapshot = await client.checkStatus()
        return jsonResponse(.ok, snapshot)
    }

    func exportProject(_ request: Request) async -> Response {
        switch await authorize(request, requireJSON: true) {
        case .failure(let rejected): return rejected
        case .success: break
        }
        do {
            let body = try await collectBody(request)
            let payload = try JSONDecoder().decode(VikadoProjectExportRequest.self, from: body)
            let document = try VikadoProjectBuilder.buildProject(
                id: payload.id,
                name: payload.name,
                preset: payload.preset,
                quality: payload.quality,
                assets: payload.assets,
                srtContent: payload.srtContent
            )
            let jsonBytes = try VikadoProjectBuilder.exportLocalProjectJSON(document)
            let response = VikadoProjectExportResponse(
                schemaVersion: document.schemaVersion,
                sha256Hex: CanonicalManifestDigest.sha256Hex(of: jsonBytes),
                byteCount: jsonBytes.count,
                projectJSON: String(decoding: jsonBytes, as: UTF8.self)
            )
            return jsonResponse(.ok, response)
        } catch let error as VikadoError {
            return errorResponse(status: HTTPResponse.Status(code: error.httpStatusCode), code: error.errorCode)
        } catch {
            return errorResponse(status: .badRequest, code: "invalid_request")
        }
    }

    func submitRender(_ request: Request) async -> Response {
        let principal: VikadoTrustedPrincipal
        switch await authorize(request, requireJSON: true) {
        case .failure(let rejected): return rejected
        case .success(let resolved): principal = resolved
        }
        do {
            let body = try await collectBody(request)
            let submission = try JSONDecoder().decode(VikadoRenderSubmissionRequest.self, from: body)
            let assets = try decodeUploadAssets(submission.assets)
            let owner = VikadoJobOwner(
                accountID: principal.principalID,
                sessionID: principal.serverSessionID,
                requestID: submission.requestID ?? UUID().uuidString
            )
            let summary = try await client.submitRender(project: submission.project, assets: assets, owner: owner)
            return jsonResponse(.accepted, summary)
        } catch let error as VikadoError {
            return errorResponse(status: HTTPResponse.Status(code: error.httpStatusCode), code: error.errorCode)
        } catch let error as any HTTPResponseError where error.status == .contentTooLarge {
            return errorResponse(status: .contentTooLarge, code: "too_large")
        } catch {
            return errorResponse(status: .badRequest, code: "invalid_request")
        }
    }

    func getJob(_ request: Request, _ context: BasicRequestContext) async -> Response {
        let principal: VikadoTrustedPrincipal
        switch await authorize(request) {
        case .failure(let rejected): return rejected
        case .success(let resolved): principal = resolved
        }
        guard let jobID = validJobID(context) else {
            return errorResponse(status: .badRequest, code: "invalid_job_id")
        }
        do throws(VikadoError) {
            let summary = try await client.jobSummary(
                jobID: jobID,
                accountID: principal.principalID,
                serverSessionID: principal.serverSessionID
            )
            return jsonResponse(.ok, summary)
        } catch {
            return errorResponse(status: HTTPResponse.Status(code: error.httpStatusCode), code: error.errorCode)
        }
    }
}

private extension VikadoController {
    func streamEvents(_ request: Request, _ context: BasicRequestContext) async -> Response {
        let principal: VikadoTrustedPrincipal
        switch await authorize(request) {
        case .failure(let rejected): return rejected
        case .success(let resolved): principal = resolved
        }
        guard let jobID = validJobID(context) else {
            return errorResponse(status: .badRequest, code: "invalid_job_id")
        }
        let stream: AsyncStream<VikadoProgressEvent>
        do throws(VikadoError) {
            stream = try await client.subscribe(
                jobID: jobID,
                accountID: principal.principalID,
                serverSessionID: principal.serverSessionID
            )
        } catch {
            return errorResponse(status: HTTPResponse.Status(code: error.httpStatusCode), code: error.errorCode)
        }
        let headers: HTTPFields = [
            .contentType: "text/event-stream",
            .cacheControl: "no-store",
        ]
        return makeSSEResponse(stream: stream, principalID: principal.principalID, headers: headers)
    }

    func makeSSEResponse(
        stream: AsyncStream<VikadoProgressEvent>,
        principalID: String,
        headers: HTTPFields
    ) -> Response {
        let validator = accountValidator
        let registry = principalRegistry
        let body = ResponseBody { writer in
            let watcher = await registry?.subscribeRevocation(principalID: principalID)
            let (merged, continuation) = AsyncStream<VikadoProgressEvent>.makeStream(bufferingPolicy: .bufferingNewest(32))
            let forwarder = Task {
                for await event in stream {
                    guard await validator(principalID) else { break }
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
                }
            }
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.sortedKeys]
            for await event in merged {
                try Task.checkCancellation()
                guard await validator(principalID) else { break }
                guard let encoded = try? encoder.encode(event) else { continue }
                let line = "event: progress\ndata: \(String(decoding: encoded, as: UTF8.self))\n\n"
                try await writer.write(ByteBuffer(string: line))
            }
            try await writer.finish(nil)
        }
        return Response(status: .ok, headers: headers, body: body)
    }

    func cancelJob(_ request: Request, _ context: BasicRequestContext) async -> Response {
        let principal: VikadoTrustedPrincipal
        switch await authorize(request) {
        case .failure(let rejected): return rejected
        case .success(let resolved): principal = resolved
        }
        guard let jobID = validJobID(context) else {
            return errorResponse(status: .badRequest, code: "invalid_job_id")
        }
        do throws(VikadoError) {
            let summary = try await client.cancelJob(
                id: jobID,
                accountID: principal.principalID,
                sessionID: principal.serverSessionID
            )
            return jsonResponse(.ok, summary)
        } catch {
            return errorResponse(status: HTTPResponse.Status(code: error.httpStatusCode), code: error.errorCode)
        }
    }

    func downloadJob(_ request: Request, _ context: BasicRequestContext) async -> Response {
        let principal: VikadoTrustedPrincipal
        switch await authorize(request) {
        case .failure(let rejected): return rejected
        case .success(let resolved): principal = resolved
        }
        guard let jobID = validJobID(context) else {
            return errorResponse(status: .badRequest, code: "invalid_job_id")
        }
        let manifest: VikadoTrustedManifest?
        switch parseTrustedManifest(request) {
        case .success(let parsed): manifest = parsed
        case .failure(let error):
            return errorResponse(status: HTTPResponse.Status(code: error.httpStatusCode), code: error.errorCode)
        }
        do throws(VikadoError) {
            let (bytes, receipt) = try await client.downloadVerifiedOutput(
                jobID: jobID,
                accountID: principal.principalID,
                trustedManifest: manifest
            )
            var headers: HTTPFields = [
                .contentType: "video/mp4",
                .cacheControl: "no-store",
            ]
            if let shaHeader = HTTPField.Name("x-vikado-local-sha256") {
                headers[shaHeader] = receipt.localSHA256
            }
            if let manifestHeader = HTTPField.Name("x-vikado-manifest-verified") {
                headers[manifestHeader] = receipt.isReferenceVerified ? "verified" : "not_provided_by_server"
            }
            var buffer = ByteBuffer()
            buffer.writeBytes(bytes)
            return Response(status: .ok, headers: headers, body: ResponseBody(byteBuffer: buffer))
        } catch {
            return errorResponse(status: HTTPResponse.Status(code: error.httpStatusCode), code: error.errorCode)
        }
    }
}

package extension VikadoController {
    static func deriveServerPrincipal(
        from request: Request,
        serverSessionID: String = "default",
        masterKeyDigest: String = ""
    ) -> VikadoTrustedPrincipal? {
        guard request.headers[APIKeyAuthenticator<BasicRequestContext>.rateKeyHeader] == "master",
              !masterKeyDigest.isEmpty else {
            return nil
        }
        return VikadoTrustedPrincipal(
            principalID: masterKeyDigest,
            serverSessionID: serverSessionID
        )
    }
}

private extension VikadoController {
    enum AuthOutcome {
        case success(VikadoTrustedPrincipal)
        case failure(Response)
    }

    func authorize(_ request: Request, requireJSON: Bool = false) async -> AuthOutcome {
        guard hasMasterKey else {
            return .failure(errorResponse(status: .unauthorized, code: "unauthorized"))
        }
        let rateKey = request.headers[APIKeyAuthenticator<BasicRequestContext>.rateKeyHeader]
        guard rateKey == "master" else {
            if let rateKey, rateKey.hasPrefix("vk:") || rateKey == "telemetry" {
                return .failure(errorResponse(status: .forbidden, code: "forbidden"))
            }
            return .failure(errorResponse(status: .unauthorized, code: "unauthorized"))
        }
        guard RequestGuardMiddleware.allowsBrowser(request), allowsOriginHeader(request) else {
            return .failure(errorResponse(status: .forbidden, code: "forbidden"))
        }
        guard let principal = await principalResolver(request),
              !principal.principalID.isEmpty, !principal.serverSessionID.isEmpty else {
            return .failure(errorResponse(status: .unauthorized, code: "unauthorized"))
        }
        guard await accountValidator(principal.principalID) else {
            return .failure(errorResponse(status: .forbidden, code: "account_revoked"))
        }
        if requireJSON, !RequestGuardMiddleware.has(.applicationJson, request) {
            return .failure(errorResponse(status: .unsupportedMediaType, code: "json_required"))
        }
        return .success(principal)
    }

    func allowsOriginHeader(_ request: Request) -> Bool {
        let origins = request.headers[values: .origin]
        guard !origins.isEmpty else { return true }
        guard origins.count == 1, let parsed = RequestGuardMiddleware.parseOrigin(origins[0]) else { return false }
        if allowedOrigins.contains(parsed.origin) { return true }
        if let loopbackPort, RequestGuardMiddleware.loopbackHosts.contains(parsed.host), parsed.port == loopbackPort {
            return true
        }
        return false
    }

    func validJobID(_ context: BasicRequestContext) -> String? {
        guard let raw = context.parameters.get("id")?.trimmingCharacters(in: .whitespacesAndNewlines),
              !raw.isEmpty, raw.count <= 128, !raw.contains(".."), !raw.contains("/") else { return nil }
        return raw
    }

    func collectBody(_ request: Request) async throws -> Data {
        let buffer = try await request.body.collect(upTo: Self.bodyLimit)
        return Data(buffer.readableBytesView)
    }

    func decodeUploadAssets(_ inputs: [VikadoRenderSubmissionRequest.AssetInput]) throws(VikadoError) -> [VikadoUploadAsset] {
        var out: [VikadoUploadAsset] = []
        var seenIDs: Set<String> = []
        for input in inputs {
            let trimmedID = input.assetID.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmedID.isEmpty else {
                throw .invalidRequest(reason: "asset ID must be non-empty")
            }
            guard seenIDs.insert(trimmedID).inserted else {
                throw .invalidRequest(reason: "duplicate asset ID '\(trimmedID)'")
            }
            guard let data = Data(base64Encoded: input.base64Data) else {
                throw .invalidRequest(reason: "asset '\(trimmedID)' base64 payload is invalid")
            }
            guard data.count <= Self.maxRawAssetBytes else {
                throw .uploadTooLarge(byteCount: Int64(data.count), maxBytes: Int64(Self.maxRawAssetBytes))
            }
            out.append(VikadoUploadAsset(
                assetID: trimmedID,
                filename: input.filename,
                contentType: input.contentType ?? "application/octet-stream",
                data: data,
                expectedSHA256: input.expectedSHA256,
                expectedStoredName: input.expectedStoredName
            ))
        }
        return out
    }

    func parseTrustedManifest(_ request: Request) -> Result<VikadoTrustedManifest?, VikadoError> {
        let shaValues = request.headers[values: Self.expectedSHAHeader]
        let bytesValues = request.headers[values: Self.expectedBytesHeader]
        if shaValues.isEmpty && bytesValues.isEmpty {
            return .success(nil)
        }
        guard shaValues.count == 1, bytesValues.count == 1 else {
            return .failure(.invalidRequest(reason: "expected manifest headers must both be provided once or both absent"))
        }
        let sha = shaValues[0].trimmingCharacters(in: .whitespacesAndNewlines)
        let bytesText = bytesValues[0].trimmingCharacters(in: .whitespacesAndNewlines)
        guard !sha.isEmpty, !bytesText.isEmpty,
              let bytes = Int64(bytesText), bytes > 0,
              VikadoProjectBuilder.isValidSHA256Hex(sha) else {
            return .failure(.invalidRequest(reason: "expected manifest headers must both be valid or both absent"))
        }
        return .success(VikadoTrustedManifest(expectedSHA256: sha, expectedByteCount: bytes))
    }

    func jsonResponse<T: Encodable>(_ status: HTTPResponse.Status, _ value: T) -> Response {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        do {
            let bytes = try encoder.encode(value)
            return Response(
                status: status,
                headers: [.contentType: "application/json; charset=utf-8", .cacheControl: "no-store"],
                body: ResponseBody(byteBuffer: ByteBuffer(bytes: bytes))
            )
        } catch {
            return errorResponse(status: .internalServerError, code: "encoding_failed")
        }
    }

    func errorResponse(status: HTTPResponse.Status, code: String) -> Response {
        var response = ProviderErrorResponse.response(status: status, message: code, shape: .native)
        response.headers[.cacheControl] = "no-store"
        return response
    }
}
