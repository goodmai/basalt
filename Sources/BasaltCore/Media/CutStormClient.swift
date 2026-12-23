import Foundation

public struct CutStormUploadFile: Sendable, Equatable {
    public let fieldName: String
    public let filename: String
    public let contentType: String
    public let data: Data

    public init(fieldName: String, filename: String, contentType: String, data: Data) {
        self.fieldName = fieldName
        self.filename = filename
        self.contentType = contentType
        self.data = data
    }
}

public struct CutStormCreateProjectPayload: Sendable, Equatable {
    public let video: CutStormUploadFile
    public let tracks: [CutStormUploadFile]
    public let manifest: CutStormProjectManifest

    public init(video: CutStormUploadFile, tracks: [CutStormUploadFile] = [], manifest: CutStormProjectManifest) {
        self.video = video
        self.tracks = tracks
        self.manifest = manifest
    }
}

public protocol CutStormClientProtocol: Sendable {
    func health() async throws(CutStormError) -> CutStormHealthResponse
    func listPresets() async throws(CutStormError) -> [CutStormPreset]
    func createProject(_ payload: CutStormCreateProjectPayload) async throws(CutStormError) -> CutStormProjectResult
    func updateTranscript(videoID: String, segments: [CutStormSegment]) async throws(CutStormError)
    func export(request: CutStormExportRequest) async throws(CutStormError) -> CutStormExportResponse
    func cancelExport(videoID: String) async throws(CutStormError)
    func download(videoID: String, maxBytes: Int64) async throws(CutStormError) -> Data
}

public struct URLSessionCutStormClient: CutStormClientProtocol {
    public let config: CutStormConfig
    private let session: URLSession

    public init(config: CutStormConfig = .init(), session: URLSession? = nil) {
        self.config = config
        if let session {
            self.session = session
        } else {
            let cfg = URLSessionConfiguration.ephemeral
            cfg.urlCache = nil
            cfg.httpCookieStorage = nil
            cfg.timeoutIntervalForRequest = config.timeoutSeconds
            cfg.timeoutIntervalForResource = config.timeoutSeconds
            self.session = URLSession(configuration: cfg)
        }
    }

    public func health() async throws(CutStormError) -> CutStormHealthResponse {
        let endpoint = try CutStormEndpointPolicy.validateBaseURL(config)
        let req = makeRequest(endpoint: endpoint, path: "/health", method: "GET")
        let (data, status) = try await perform(req, maxBytes: CutStormConfig.defaultMaxControlBytes)
        guard status == 200 else {
            throw .providerFailed(status: status, reason: "GET /health failed")
        }
        return try CutStormResponseParser.parseHealth(data)
    }

    public func listPresets() async throws(CutStormError) -> [CutStormPreset] {
        let endpoint = try CutStormEndpointPolicy.validateBaseURL(config)
        let req = makeRequest(endpoint: endpoint, path: "/api/presets", method: "GET")
        let (data, status) = try await perform(req, maxBytes: CutStormConfig.defaultMaxControlBytes)
        guard status == 200 else {
            throw .providerFailed(status: status, reason: "GET /api/presets failed")
        }
        return try CutStormResponseParser.parsePresets(data)
    }

    public func createProject(_ payload: CutStormCreateProjectPayload) async throws(CutStormError) -> CutStormProjectResult {
        let endpoint = try CutStormEndpointPolicy.validateBaseURL(config)
        guard payload.tracks.count == payload.manifest.tracks.count else {
            throw .invalidRequest(reason: "track file count must match manifest tracks")
        }
        let totalBytes = payload.tracks.reduce(Int64(payload.video.data.count)) { $0 + Int64($1.data.count) }
        guard totalBytes <= config.maxUploadBytes else {
            throw .uploadTooLarge(byteCount: totalBytes, maxBytes: config.maxUploadBytes)
        }
        let boundary = "basalt-cutstorm-\(UUID().uuidString)"
        let body = try Self.makeMultipartBody(boundary: boundary, payload: payload)
        let req = makeRequest(
            endpoint: endpoint,
            path: "/api/projects",
            method: "POST",
            body: body,
            contentType: "multipart/form-data; boundary=\(boundary)"
        )
        let (data, status) = try await perform(req, maxBytes: CutStormConfig.defaultMaxControlBytes)
        guard (200 ... 202).contains(status) else {
            throw .providerFailed(status: status, reason: "POST /api/projects failed")
        }
        return try CutStormResponseParser.parseProjectCreated(data, baseURL: endpoint.baseURL)
    }

    public func updateTranscript(videoID: String, segments: [CutStormSegment]) async throws(CutStormError) {
        let endpoint = try CutStormEndpointPolicy.validateBaseURL(config)
        let cleanID = try CutStormManifestBuilder.validateIdentifier(videoID, field: "video_id")
        let validated = try CutStormManifestBuilder.validateSegments(segments)
        let body = try encodeJSON(["segments": validated])
        let req = makeRequest(endpoint: endpoint, path: "/api/transcripts/\(cleanID)", method: "PUT", body: body)
        let (_, status) = try await perform(req, maxBytes: CutStormConfig.defaultMaxControlBytes)
        guard (200 ... 204).contains(status) else {
            throw .providerFailed(status: status, reason: "PUT /api/transcripts/\(cleanID) failed")
        }
    }

    public func export(request: CutStormExportRequest) async throws(CutStormError) -> CutStormExportResponse {
        let endpoint = try CutStormEndpointPolicy.validateBaseURL(config)
        let cleanID = try CutStormManifestBuilder.validateIdentifier(request.videoID, field: "video_id")
        let cleanPreset: String?
        if let preset = request.preset {
            cleanPreset = try CutStormManifestBuilder.validateIdentifier(preset, field: "preset")
        } else {
            cleanPreset = nil
        }
        let body = try encodeJSON(CutStormExportRequest(
            videoID: cleanID,
            format: request.format,
            preset: cleanPreset,
            quality: request.quality
        ))
        let req = makeRequest(endpoint: endpoint, path: "/api/export", method: "POST", body: body)
        let (data, status) = try await perform(req, maxBytes: CutStormConfig.defaultMaxControlBytes)
        guard (200 ... 202).contains(status) else {
            throw .providerFailed(status: status, reason: "POST /api/export failed")
        }
        return try CutStormResponseParser.parseExportResponse(data)
    }

    public func cancelExport(videoID: String) async throws(CutStormError) {
        let endpoint = try CutStormEndpointPolicy.validateBaseURL(config)
        let cleanID = try CutStormManifestBuilder.validateIdentifier(videoID, field: "video_id")
        let req = makeRequest(endpoint: endpoint, path: "/api/export/\(cleanID)/cancel", method: "POST")
        let result = try await withTaskCancellationShield { () async throws(CutStormError) in
            try await perform(req, maxBytes: CutStormConfig.defaultMaxControlBytes)
        }
        guard (200 ... 204).contains(result.1) else {
            throw .providerFailed(status: result.1, reason: "POST /api/export/\(cleanID)/cancel failed")
        }
    }

    public func download(videoID: String, maxBytes: Int64) async throws(CutStormError) -> Data {
        let endpoint = try CutStormEndpointPolicy.validateBaseURL(config)
        let cleanID = try CutStormManifestBuilder.validateIdentifier(videoID, field: "video_id")
        let limit = max(1, min(maxBytes, config.maxUploadBytes))
        let req = makeRequest(endpoint: endpoint, path: "/api/download/\(cleanID)", method: "GET")
        let (data, status) = try await perform(req, maxBytes: limit)
        guard status == 200 else {
            throw .providerFailed(status: status, reason: "GET /api/download/\(cleanID) failed")
        }
        return data
    }
}

package extension URLSessionCutStormClient {
    static func makeMultipartBody(
        boundary: String,
        payload: CutStormCreateProjectPayload
    ) throws(CutStormError) -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let manifestData: Data
        do {
            manifestData = try encoder.encode(payload.manifest)
        } catch {
            throw .invalidRequest(reason: "failed to encode project manifest")
        }
        var body = Data()
        appendTextField(to: &body, boundary: boundary, name: "manifest", contentType: "application/json", value: manifestData)
        appendFileField(to: &body, boundary: boundary, file: payload.video, fieldName: "video")
        for track in payload.tracks {
            appendFileField(to: &body, boundary: boundary, file: track, fieldName: "tracks")
        }
        body.append(Data("--\(boundary)--\r\n".utf8))
        return body
    }

    static func sanitizeMultipartToken(_ raw: String, fallback: String) -> String {
        var view = String.UnicodeScalarView()
        for scalar in raw.unicodeScalars {
            if scalar.value >= 0x20 && scalar.value != 0x7F && scalar != "\"" && scalar != "\\" && scalar != "\r" && scalar != "\n" {
                view.append(scalar)
            }
        }
        let cleaned = String(view).trimmingCharacters(in: .whitespacesAndNewlines)
        return cleaned.isEmpty ? fallback : cleaned
    }
}

private extension URLSessionCutStormClient {
    static func appendTextField(to body: inout Data, boundary: String, name: String, contentType: String, value: Data) {
        body.append(Data("--\(boundary)\r\n".utf8))
        body.append(Data("Content-Disposition: form-data; name=\"\(name)\"\r\n".utf8))
        body.append(Data("Content-Type: \(contentType)\r\n\r\n".utf8))
        body.append(value)
        body.append(Data("\r\n".utf8))
    }

    static func appendFileField(to body: inout Data, boundary: String, file: CutStormUploadFile, fieldName: String) {
        let baseName = URL(fileURLWithPath: file.filename).lastPathComponent
        let safeFile = sanitizeMultipartToken(baseName, fallback: "media.bin")
        let safeType = sanitizeMultipartToken(file.contentType, fallback: "application/octet-stream")
        body.append(Data("--\(boundary)\r\n".utf8))
        body.append(Data("Content-Disposition: form-data; name=\"\(fieldName)\"; filename=\"\(safeFile)\"\r\n".utf8))
        body.append(Data("Content-Type: \(safeType)\r\n\r\n".utf8))
        body.append(file.data)
        body.append(Data("\r\n".utf8))
    }

    func makeRequest(
        endpoint: CutStormEndpointPolicy.ValidatedEndpoint,
        path: String,
        method: String,
        body: Data? = nil,
        contentType: String = "application/json"
    ) -> URLRequest {
        var req = URLRequest(url: endpoint.baseURL.appending(path: path))
        req.httpMethod = method
        req.httpBody = body
        req.cachePolicy = .reloadIgnoringLocalCacheData
        req.timeoutInterval = config.timeoutSeconds
        if body != nil {
            req.setValue(contentType, forHTTPHeaderField: "Content-Type")
        }
        return req
    }

    func encodeJSON<T: Encodable>(_ value: T) throws(CutStormError) -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        do {
            return try encoder.encode(value)
        } catch {
            throw .invalidRequest(reason: "failed to encode request payload")
        }
    }

    func perform(_ request: URLRequest, maxBytes: Int64) async throws(CutStormError) -> (Data, Int) {
        let (bytes, response): (URLSession.AsyncBytes, URLResponse)
        do {
            (bytes, response) = try await session.bytes(for: request, delegate: NoRedirects())
        } catch is CancellationError {
            throw .cancelled
        } catch {
            throw .providerUnavailable(reason: error.localizedDescription)
        }
        guard let http = response as? HTTPURLResponse else {
            throw .invalidResponse(reason: "non-HTTP response")
        }
        if http.expectedContentLength > maxBytes {
            throw .responseTooLarge(maxBytes: maxBytes)
        }
        var data = Data()
        do {
            for try await byte in bytes {
                try Task.checkCancellation()
                guard Int64(data.count) < maxBytes else {
                    throw CutStormError.responseTooLarge(maxBytes: maxBytes)
                }
                data.append(byte)
            }
        } catch is CancellationError {
            throw .cancelled
        } catch let err as CutStormError {
            throw err
        } catch {
            throw .providerUnavailable(reason: error.localizedDescription)
        }
        return (data, http.statusCode)
    }
}
