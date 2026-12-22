import BasaltCore
import Foundation

public struct VikadoVersionInfo: Sendable, Codable, Equatable {
    public let packageVersion: String
    public let projectSchemaVersion: Int

    public init(packageVersion: String, projectSchemaVersion: Int) {
        self.packageVersion = packageVersion
        self.projectSchemaVersion = projectSchemaVersion
    }

    enum CodingKeys: String, CodingKey {
        case packageVersion = "version"
        case projectSchemaVersion = "project_schema_version"
    }
}

public struct VikadoUploadAsset: Sendable, Equatable {
    public let assetID: String
    public let filename: String
    public let contentType: String
    public let data: Data
    public let expectedSHA256: String?
    public let expectedStoredName: String

    public init(
        assetID: String,
        filename: String,
        contentType: String = "application/octet-stream",
        data: Data,
        expectedSHA256: String? = nil,
        expectedStoredName: String? = nil
    ) {
        self.assetID = assetID
        self.filename = filename
        self.contentType = contentType
        self.data = data
        self.expectedSHA256 = expectedSHA256
        self.expectedStoredName = expectedStoredName ?? filename
    }
}

public struct VikadoRemoteJobResponse: Sendable, Codable, Equatable {
    public let jobID: String
    public let phase: String
    public let progress: Double
    public let error: String?

    public init(jobID: String, phase: String, progress: Double = 0, error: String? = nil) {
        self.jobID = jobID
        self.phase = phase
        self.progress = progress
        self.error = error
    }

    enum CodingKeys: String, CodingKey {
        case jobID = "job_id"
        case phase, progress, error
    }
}

public struct VikadoProgressEvent: Sendable, Codable, Equatable {
    public let jobID: String
    public let phase: VikadoJobPhase
    public let progress: Double
    public let message: String?
    public let timestampMs: Int64

    public init(
        jobID: String,
        phase: VikadoJobPhase,
        progress: Double,
        message: String? = nil,
        timestampMs: Int64 = Int64(Date().timeIntervalSince1970 * 1000)
    ) {
        self.jobID = jobID
        self.phase = phase
        self.progress = progress
        self.message = message
        self.timestampMs = timestampMs
    }
}

public struct VikadoDownloadPayload: Sendable, Equatable {
    public let jobID: String
    public let data: Data
    public let serverManifest: VikadoTrustedManifest?

    public init(jobID: String, data: Data, serverManifest: VikadoTrustedManifest? = nil) {
        self.jobID = jobID
        self.data = data
        self.serverManifest = serverManifest
    }
}

public struct VikadoStatusSnapshot: Sendable, Codable, Equatable {
    public let configured: Bool
    public let reachable: Bool
    public let compatible: Bool
    public let redactedHost: String
    public let serverVersion: String?
    public let projectSchemaVersion: Int?
    public let incompatibleReason: String?

    public init(
        configured: Bool,
        reachable: Bool,
        compatible: Bool,
        redactedHost: String,
        details: VikadoVersionDetails = .init()
    ) {
        self.configured = configured
        self.reachable = reachable
        self.compatible = compatible
        self.redactedHost = redactedHost
        self.serverVersion = details.serverVersion
        self.projectSchemaVersion = details.projectSchemaVersion
        self.incompatibleReason = details.incompatibleReason
    }
}

public struct VikadoJobSummary: Sendable, Codable, Equatable {
    public let jobID: String
    public let accountID: String
    public let sessionID: String
    public let phase: VikadoJobPhase
    public let progress: Double
    public let uploadedArtifacts: [VikadoArtifactIntegrity]
    public let localDownloadReceipt: VikadoLocalDownloadReceipt?
    public let remoteCancelSent: Bool
    public let activeObserverCount: Int
    public let errorCode: String?
    public let errorMessage: String?

    public init(
        jobID: String,
        owner: VikadoJobOwner,
        phase: VikadoJobPhase,
        progress: Double,
        artifacts: VikadoJobArtifacts = .init(),
        diagnostics: VikadoJobDiagnostics = .init()
    ) {
        self.jobID = jobID
        self.accountID = owner.accountID
        self.sessionID = owner.sessionID
        self.phase = phase
        self.progress = progress
        self.uploadedArtifacts = artifacts.uploadedArtifacts
        self.localDownloadReceipt = artifacts.localDownloadReceipt
        self.remoteCancelSent = diagnostics.remoteCancelSent
        self.activeObserverCount = diagnostics.activeObserverCount
        self.errorCode = diagnostics.errorCode
        self.errorMessage = diagnostics.errorMessage
    }
}

public protocol VikadoHTTPTransport: Sendable {
    func healthz(
        endpoint: VikadoEndpointPolicy.ValidatedEndpoint,
        auth: VikadoProxyAuth?
    ) async throws(VikadoError) -> Bool
    func version(
        endpoint: VikadoEndpointPolicy.ValidatedEndpoint,
        auth: VikadoProxyAuth?
    ) async throws(VikadoError) -> VikadoVersionInfo
    func createJob(
        endpoint: VikadoEndpointPolicy.ValidatedEndpoint,
        auth: VikadoProxyAuth?,
        project: VikadoProjectDocument
    ) async throws(VikadoError) -> String
    func uploadAsset(
        endpoint: VikadoEndpointPolicy.ValidatedEndpoint,
        auth: VikadoProxyAuth?,
        jobID: String,
        asset: VikadoUploadAsset,
        sha256Hex: String
    ) async throws(VikadoError) -> VikadoUploadConfirmation
    func startRender(
        endpoint: VikadoEndpointPolicy.ValidatedEndpoint,
        auth: VikadoProxyAuth?,
        jobID: String,
        project: VikadoProjectDocument
    ) async throws(VikadoError) -> VikadoRemoteJobResponse
    func jobStatus(
        endpoint: VikadoEndpointPolicy.ValidatedEndpoint,
        auth: VikadoProxyAuth?,
        jobID: String
    ) async throws(VikadoError) -> VikadoRemoteJobResponse
    func jobEvents(
        endpoint: VikadoEndpointPolicy.ValidatedEndpoint,
        auth: VikadoProxyAuth?,
        jobID: String
    ) async throws(VikadoError) -> AsyncThrowingStream<VikadoProgressEvent, any Error>
    func cancelJob(
        endpoint: VikadoEndpointPolicy.ValidatedEndpoint,
        auth: VikadoProxyAuth?,
        jobID: String
    ) async throws(VikadoError) -> VikadoRemoteJobResponse
    func downloadOutput(
        endpoint: VikadoEndpointPolicy.ValidatedEndpoint,
        auth: VikadoProxyAuth?,
        jobID: String,
        maxDownloadBytes: Int64
    ) async throws(VikadoError) -> VikadoDownloadPayload
}

private struct StockJobCreated: Decodable, Sendable {
    let jobID: String

    enum CodingKeys: String, CodingKey {
        case jobID = "job_id"
    }
}

private struct StockStoredAssetsResponse: Decodable, Sendable {
    let stored: [String]
}

public struct URLSessionVikadoTransport: VikadoHTTPTransport {
    public static let maxControlResponseBytes: Int64 = 1 * 1024 * 1024
    public static let maxSSELineBytes: Int = 64 * 1024
    let session: URLSession

    public init(session: URLSession? = nil) {
        if let session {
            self.session = session
        } else {
            let cfg = URLSessionConfiguration.ephemeral
            cfg.urlCache = nil
            cfg.httpCookieStorage = nil
            cfg.timeoutIntervalForRequest = 30
            self.session = URLSession(configuration: cfg)
        }
    }

    public func healthz(
        endpoint: VikadoEndpointPolicy.ValidatedEndpoint,
        auth: VikadoProxyAuth?
    ) async throws(VikadoError) -> Bool {
        let req = makeRequest(endpoint: endpoint, path: "/api/v1/healthz", method: "GET", auth: auth)
        let (data, status) = try await perform(req)
        guard status == 200 else { return false }
        let body = String(decoding: data, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return body == "ok" || body == "\"ok\""
    }

    public func version(
        endpoint: VikadoEndpointPolicy.ValidatedEndpoint,
        auth: VikadoProxyAuth?
    ) async throws(VikadoError) -> VikadoVersionInfo {
        let req = makeRequest(endpoint: endpoint, path: "/api/v1/version", method: "GET", auth: auth)
        let (data, status) = try await perform(req)
        guard status == 200 else {
            throw .providerFailed(status: status, reason: "GET /api/v1/version failed")
        }
        return try Self.parseVersionResponse(data)
    }

    public func createJob(
        endpoint: VikadoEndpointPolicy.ValidatedEndpoint,
        auth: VikadoProxyAuth?,
        project: VikadoProjectDocument
    ) async throws(VikadoError) -> String {
        _ = project
        let req = makeRequest(endpoint: endpoint, path: "/api/v1/jobs", method: "POST", auth: auth)
        let (data, status) = try await perform(req)
        guard (200 ... 202).contains(status),
              let created = try? JSONDecoder().decode(StockJobCreated.self, from: data),
              !created.jobID.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw .providerFailed(status: status, reason: "POST /api/v1/jobs failed")
        }
        return created.jobID
    }

    public func uploadAsset(
        endpoint: VikadoEndpointPolicy.ValidatedEndpoint,
        auth: VikadoProxyAuth?,
        jobID: String,
        asset: VikadoUploadAsset,
        sha256Hex: String
    ) async throws(VikadoError) -> VikadoUploadConfirmation {
        let normalizedDigest = sha256Hex.lowercased()
        guard VikadoProjectBuilder.isValidSHA256Hex(normalizedDigest) else {
            throw .uploadIntegrityMismatch(reason: "invalid asset SHA-256 digest key")
        }
        let boundary = "basalt-\(UUID().uuidString)"
        let body = Self.makeMultipartBody(
            boundary: boundary,
            fieldName: normalizedDigest,
            filename: asset.filename,
            contentType: asset.contentType,
            data: asset.data
        )
        let req = makeRequest(
            endpoint: endpoint,
            path: "/api/v1/jobs/\(jobID)/assets",
            method: "POST",
            auth: auth,
            body: body,
            contentType: "multipart/form-data; boundary=\(boundary)"
        )
        let (data, status) = try await perform(req)
        guard (200 ... 202).contains(status),
              let decoded = try? JSONDecoder().decode(StockStoredAssetsResponse.self, from: data) else {
            throw .providerFailed(status: status, reason: "POST /api/v1/jobs/{id}/assets failed")
        }
        let lowerStored = decoded.stored.map { $0.lowercased() }
        guard lowerStored.count == 1, lowerStored[0] == normalizedDigest else {
            throw .uploadIntegrityMismatch(reason: "stored asset digest array did not match uploaded SHA-256")
        }
        return VikadoUploadConfirmation(stored: decoded.stored[0], byteCount: nil)
    }

    public func startRender(
        endpoint: VikadoEndpointPolicy.ValidatedEndpoint,
        auth: VikadoProxyAuth?,
        jobID: String,
        project: VikadoProjectDocument
    ) async throws(VikadoError) -> VikadoRemoteJobResponse {
        let body = try VikadoProjectBuilder.encodeUpstreamRenderEnvelope(project)
        let req = makeRequest(endpoint: endpoint, path: "/api/v1/jobs/\(jobID)/render", method: "POST", auth: auth, body: body)
        let (data, status) = try await perform(req)
        guard (200 ... 202).contains(status),
              let started = try? JSONDecoder().decode(StockJobCreated.self, from: data),
              started.jobID == jobID else {
            throw .providerFailed(status: status, reason: "POST /api/v1/jobs/{id}/render failed")
        }
        return VikadoRemoteJobResponse(jobID: started.jobID, phase: "queued", progress: 0.0)
    }
}

extension URLSessionVikadoTransport {
    public func jobStatus(
        endpoint: VikadoEndpointPolicy.ValidatedEndpoint,
        auth: VikadoProxyAuth?,
        jobID: String
    ) async throws(VikadoError) -> VikadoRemoteJobResponse {
        let req = makeRequest(endpoint: endpoint, path: "/api/v1/jobs/\(jobID)", method: "GET", auth: auth)
        let (data, status) = try await perform(req)
        if status == 404 {
            throw .notFound(jobID: jobID)
        }
        guard status == 200, let decoded = Self.decodeRemoteStatus(from: data, expectedJobID: jobID) else {
            throw .providerFailed(status: status, reason: "GET /api/v1/jobs/{id} failed")
        }
        return decoded
    }

    public func jobEvents(
        endpoint: VikadoEndpointPolicy.ValidatedEndpoint,
        auth: VikadoProxyAuth?,
        jobID: String
    ) async throws(VikadoError) -> AsyncThrowingStream<VikadoProgressEvent, any Error> {
        var req = makeRequest(endpoint: endpoint, path: "/api/v1/jobs/\(jobID)/events", method: "GET", auth: auth)
        req.setValue("text/event-stream", forHTTPHeaderField: "Accept")
        let request = req
        let sessionRef = session
        return AsyncThrowingStream(bufferingPolicy: .bufferingNewest(32)) { continuation in
            let task = Task {
                do {
                    let (bytes, response) = try await sessionRef.bytes(for: request, delegate: NoRedirects())
                    guard let http = response as? HTTPURLResponse, http.statusCode == 200 else {
                        let code = (response as? HTTPURLResponse)?.statusCode ?? 502
                        let err: VikadoError = code == 404
                            ? .notFound(jobID: jobID)
                            : .providerFailed(status: code, reason: "SSE stream rejected")
                        continuation.finish(throwing: err)
                        return
                    }
                    try await Self.readBoundedSSELines(bytes, maxLineBytes: Self.maxSSELineBytes) { line in
                        guard line.hasPrefix("data:") else { return }
                        let raw = String(line.dropFirst(5)).trimmingCharacters(in: .whitespaces)
                        if raw.isEmpty { return }
                        let event = try Self.decodeSSEEvent(Data(raw.utf8), expectedJobID: jobID)
                        continuation.yield(event)
                    }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    public func cancelJob(
        endpoint: VikadoEndpointPolicy.ValidatedEndpoint,
        auth: VikadoProxyAuth?,
        jobID: String
    ) async throws(VikadoError) -> VikadoRemoteJobResponse {
        let req = makeRequest(endpoint: endpoint, path: "/api/v1/jobs/\(jobID)", method: "DELETE", auth: auth)
        let (data, status) = try await perform(req)
        guard (200 ... 204).contains(status) else {
            throw .providerFailed(status: status, reason: "DELETE /api/v1/jobs/{id} failed")
        }
        if status == 204 {
            return VikadoRemoteJobResponse(jobID: jobID, phase: "cancelled", progress: 0)
        }
        if !data.isEmpty, let decoded = Self.decodeRemoteStatus(from: data, expectedJobID: jobID) {
            return decoded
        }
        return VikadoRemoteJobResponse(jobID: jobID, phase: "unknown", progress: 0)
    }

    public func downloadOutput(
        endpoint: VikadoEndpointPolicy.ValidatedEndpoint,
        auth: VikadoProxyAuth?,
        jobID: String,
        maxDownloadBytes: Int64
    ) async throws(VikadoError) -> VikadoDownloadPayload {
        let req = makeRequest(endpoint: endpoint, path: "/api/v1/jobs/\(jobID)/download", method: "GET", auth: auth)
        let maxBytes = max(1, maxDownloadBytes)
        let (bytes, response): (URLSession.AsyncBytes, URLResponse)
        do {
            (bytes, response) = try await session.bytes(for: req, delegate: NoRedirects())
        } catch {
            throw .providerUnavailable(reason: error.localizedDescription)
        }
        guard let http = response as? HTTPURLResponse else {
            throw .providerFailed(status: 502, reason: "non-HTTP response")
        }
        guard http.statusCode == 200 else {
            throw .providerFailed(status: http.statusCode, reason: "GET /api/v1/jobs/{id}/download failed")
        }
        if http.expectedContentLength > maxBytes {
            throw .invalidDownloadedMedia(reason: "downloaded MP4 exceeds maxDownloadBytes")
        }
        let data = try await Self.readBoundedBytes(bytes, maxBytes: maxBytes)
        return VikadoDownloadPayload(jobID: jobID, data: data, serverManifest: nil)
    }
}
