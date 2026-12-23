import BasaltCore
import Foundation
import HTTPTypes
import Hummingbird
import NIOCore

public struct CutStormProjectSubmission: Sendable, Codable, Equatable {
    public struct FileInput: Sendable, Codable, Equatable {
        public let filename: String
        public let contentType: String?
        public let base64Data: String

        public init(filename: String, contentType: String? = nil, base64Data: String) {
            self.filename = filename
            self.contentType = contentType
            self.base64Data = base64Data
        }
    }

    public let manifest: CutStormManifestRequest
    public let video: FileInput
    public let tracks: [FileInput]

    public init(manifest: CutStormManifestRequest, video: FileInput, tracks: [FileInput] = []) {
        self.manifest = manifest
        self.video = video
        self.tracks = tracks
    }
}

public struct CutStormTranscriptUpdate: Sendable, Codable, Equatable {
    public let segments: [CutStormSegment]

    public init(segments: [CutStormSegment]) {
        self.segments = segments
    }
}

public struct CutStormController: Sendable {
    public static let pathPrefix = "/api/v1/adapters/cutstorm"
    public static let bodyLimit = 32 * 1024 * 1024
    public static let maxRawFileBytes = 20 * 1024 * 1024
    public static let maxDownloadBytes: Int64 = 128 * 1024 * 1024
    private static let forbiddenOverrideKeys: Set<String> = [
        "baseURL", "base_url", "endpoint", "providerBaseURL",
    ]

    private let client: any CutStormClientProtocol
    private let config: CutStormConfig
    private let hasMasterKey: Bool
    private let allowedOrigins: Set<String>
    private let loopbackPort: Int?

    public init(
        client: any CutStormClientProtocol,
        config: CutStormConfig = .init(),
        masterKeyConfigured: Bool,
        allowedOrigins: [String] = [],
        loopbackPort: Int? = nil
    ) {
        self.client = client
        self.config = config
        self.hasMasterKey = masterKeyConfigured
        self.allowedOrigins = Set(allowedOrigins.compactMap { RequestGuardMiddleware.parseOrigin($0)?.origin })
        self.loopbackPort = loopbackPort
    }

    public func add(to group: RouterGroup<BasicRequestContext>) {
        group.get("/adapters/cutstorm/status") { req, _ in await status(req) }
        group.get("/adapters/cutstorm/presets") { req, _ in await presets(req) }
        group.post("/adapters/cutstorm/projects") { req, _ in await createProject(req) }
        group.put("/adapters/cutstorm/transcripts/{videoId}") { req, ctx in await updateTranscript(req, ctx) }
        group.post("/adapters/cutstorm/export") { req, _ in await exportShort(req) }
        group.post("/adapters/cutstorm/export/{videoId}/cancel") { req, ctx in await cancelExport(req, ctx) }
        group.get("/adapters/cutstorm/download/{videoId}") { req, ctx in await download(req, ctx) }
    }
}

private extension CutStormController {
    func status(_ request: Request) async -> Response {
        if let denied = authorize(request) { return denied }
        let redacted = CutStormEndpointPolicy.redactedHost(of: config.baseURL)
        do throws(CutStormError) {
            _ = try CutStormEndpointPolicy.validateBaseURL(config)
            let health = try await client.health()
            return jsonResponse(.ok, CutStormStatusSnapshot(
                configured: true,
                reachable: true,
                redactedHost: redacted,
                version: health.version
            ))
        } catch {
            return jsonResponse(.ok, CutStormStatusSnapshot(
                configured: true,
                reachable: false,
                redactedHost: redacted,
                errorCode: error.errorCode
            ))
        }
    }

    func presets(_ request: Request) async -> Response {
        if let denied = authorize(request) { return denied }
        do throws(CutStormError) {
            let list = try await client.listPresets()
            return jsonResponse(.ok, list)
        } catch {
            return errorResponse(error)
        }
    }

    func createProject(_ request: Request) async -> Response {
        if let denied = authorize(request, requireJSON: true) { return denied }
        let body: Data
        switch await collectJSONBody(request) {
        case .failure(let response): return response
        case .success(let data): body = data
        }
        do {
            let submission = try JSONDecoder().decode(CutStormProjectSubmission.self, from: body)
            let payload = try buildProjectPayload(submission)
            let created = try await client.createProject(payload)
            return jsonResponse(.created, created)
        } catch let error as CutStormError {
            return errorResponse(error)
        } catch {
            return errorResponse(.invalidRequest(reason: "invalid project submission payload"))
        }
    }

    func updateTranscript(_ request: Request, _ context: BasicRequestContext) async -> Response {
        if let denied = authorize(request, requireJSON: true) { return denied }
        let videoID: String
        do throws(CutStormError) {
            videoID = try resolveVideoID(context)
        } catch {
            return errorResponse(error)
        }
        let body: Data
        switch await collectJSONBody(request) {
        case .failure(let response): return response
        case .success(let data): body = data
        }
        do {
            let update = try JSONDecoder().decode(CutStormTranscriptUpdate.self, from: body)
            let validated = try CutStormManifestBuilder.validateSegments(update.segments)
            try await client.updateTranscript(videoID: videoID, segments: validated)
            return jsonResponse(.ok, ["video_id": videoID, "segments": String(validated.count)])
        } catch let error as CutStormError {
            return errorResponse(error)
        } catch {
            return errorResponse(.invalidRequest(reason: "invalid transcript payload"))
        }
    }

    func exportShort(_ request: Request) async -> Response {
        if let denied = authorize(request, requireJSON: true) { return denied }
        let body: Data
        switch await collectJSONBody(request) {
        case .failure(let response): return response
        case .success(let data): body = data
        }
        do {
            let decoded = try JSONDecoder().decode(CutStormExportRequest.self, from: body)
            _ = try CutStormManifestBuilder.validateIdentifier(decoded.videoID, field: "video_id")
            if let preset = decoded.preset {
                _ = try CutStormManifestBuilder.validateIdentifier(preset, field: "preset")
            }
            let result = try await client.export(request: decoded)
            return jsonResponse(.accepted, result)
        } catch let error as CutStormError {
            return errorResponse(error)
        } catch {
            return errorResponse(.invalidRequest(reason: "invalid export request payload"))
        }
    }

    func cancelExport(_ request: Request, _ context: BasicRequestContext) async -> Response {
        if let denied = authorize(request) { return denied }
        let videoID: String
        do throws(CutStormError) {
            videoID = try resolveVideoID(context)
        } catch {
            return errorResponse(error)
        }
        do throws(CutStormError) {
            try await client.cancelExport(videoID: videoID)
            return jsonResponse(.ok, ["video_id": videoID, "status": "cancelled"])
        } catch {
            return errorResponse(error)
        }
    }

    func download(_ request: Request, _ context: BasicRequestContext) async -> Response {
        if let denied = authorize(request) { return denied }
        let videoID: String
        do throws(CutStormError) {
            videoID = try resolveVideoID(context)
        } catch {
            return errorResponse(error)
        }
        do throws(CutStormError) {
            let bytes = try await client.download(videoID: videoID, maxBytes: Self.maxDownloadBytes)
            let headers: HTTPFields = [
                .contentType: "application/octet-stream",
                .cacheControl: "no-store",
            ]
            var buffer = ByteBuffer()
            buffer.writeBytes(bytes)
            return Response(status: .ok, headers: headers, body: ResponseBody(byteBuffer: buffer))
        } catch {
            return errorResponse(error)
        }
    }
}

private extension CutStormController {
    enum BodyOutcome {
        case success(Data)
        case failure(Response)
    }

    func authorize(_ request: Request, requireJSON: Bool = false) -> Response? {
        guard hasMasterKey else {
            return plainError(.unauthorized, "unauthorized")
        }
        let rateKey = request.headers[APIKeyAuthenticator<BasicRequestContext>.rateKeyHeader]
        guard rateKey == "master" else {
            if let rateKey, rateKey.hasPrefix("vk:") || rateKey == "telemetry" {
                return plainError(.forbidden, "forbidden")
            }
            return plainError(.unauthorized, "unauthorized")
        }
        guard RequestGuardMiddleware.allowsBrowser(request), allowsOriginHeader(request) else {
            return plainError(.forbidden, "forbidden_origin")
        }
        if requireJSON, !RequestGuardMiddleware.has(.applicationJson, request) {
            return plainError(.unsupportedMediaType, "json_required")
        }
        return nil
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

    func collectJSONBody(_ request: Request) async -> BodyOutcome {
        let body: Data
        do {
            let buffer = try await request.body.collect(upTo: Self.bodyLimit)
            body = Data(buffer.readableBytesView)
        } catch {
            return .failure(errorResponse(.uploadTooLarge(byteCount: Int64(Self.bodyLimit) + 1, maxBytes: Int64(Self.bodyLimit))))
        }
        if let obj = try? JSONSerialization.jsonObject(with: body) as? [String: Any],
           obj.keys.contains(where: { Self.forbiddenOverrideKeys.contains($0) }) {
            return .failure(errorResponse(.invalidRequest(reason: "endpoint override keys are forbidden")))
        }
        return .success(body)
    }

    func resolveVideoID(_ context: BasicRequestContext) throws(CutStormError) -> String {
        let raw = context.parameters.get("videoId") ?? ""
        return try CutStormManifestBuilder.validateIdentifier(raw, field: "video_id")
    }

    func buildProjectPayload(_ submission: CutStormProjectSubmission) throws(CutStormError) -> CutStormCreateProjectPayload {
        guard submission.tracks.count == submission.manifest.tracks.count else {
            throw .invalidRequest(reason: "track file count must match manifest tracks")
        }
        let videoFile = try decodeFile(submission.video, fieldName: "video", defaultType: "video/mp4")
        var trackFiles: [CutStormUploadFile] = []
        trackFiles.reserveCapacity(submission.tracks.count)
        for track in submission.tracks {
            trackFiles.append(try decodeFile(track, fieldName: "tracks", defaultType: "audio/mpeg"))
        }
        let manifestRequest = CutStormManifestRequest(
            name: submission.manifest.name,
            preset: submission.manifest.preset,
            language: submission.manifest.language,
            audio: CutStormAudioMix(
                subtitles: submission.manifest.subtitles,
                sourceVolume: submission.manifest.sourceVolume ?? 1.0,
                tracks: submission.manifest.tracks
            ),
            trackFileCount: trackFiles.count,
            segments: submission.manifest.segments
        )
        let manifest = try CutStormManifestBuilder.buildManifest(manifestRequest, defaultPreset: config.defaultPreset)
        return CutStormCreateProjectPayload(video: videoFile, tracks: trackFiles, manifest: manifest)
    }

    func decodeFile(
        _ input: CutStormProjectSubmission.FileInput,
        fieldName: String,
        defaultType: String
    ) throws(CutStormError) -> CutStormUploadFile {
        guard let data = Data(base64Encoded: input.base64Data) else {
            throw .invalidRequest(reason: "invalid base64 payload for '\(fieldName)'")
        }
        guard data.count <= Self.maxRawFileBytes else {
            throw .uploadTooLarge(byteCount: Int64(data.count), maxBytes: Int64(Self.maxRawFileBytes))
        }
        return CutStormUploadFile(
            fieldName: fieldName,
            filename: input.filename,
            contentType: input.contentType ?? defaultType,
            data: data
        )
    }

    func jsonResponse<T: Encodable>(_ status: HTTPResponse.Status, _ value: T) -> Response {
        do {
            return try WebAdminController.jsonResponse(status, value, cacheControl: "no-store")
        } catch {
            return plainError(.internalServerError, "encoding_failed")
        }
    }

    func errorResponse(_ error: CutStormError) -> Response {
        plainError(HTTPResponse.Status(code: error.httpStatusCode), error.errorCode)
    }

    func plainError(_ status: HTTPResponse.Status, _ code: String) -> Response {
        var response = ProviderErrorResponse.response(status: status, message: code, shape: .native)
        response.headers[.cacheControl] = "no-store"
        return response
    }
}
