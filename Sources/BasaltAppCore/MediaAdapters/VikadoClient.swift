import BasaltCore
import Foundation

public enum VikadoAppError: Error, Sendable, Equatable, LocalizedError {
    case unauthorized
    case forbidden(String)
    case schemaDrift(String)
    case integrityMismatch(String)
    case consentRequired(String)
    case http(Int, String)
    case invalidResponse
    case cancelled

    public var errorDescription: String? {
        switch self {
        case .unauthorized: "Master key authorization required."
        case .forbidden(let reason): "Access forbidden: \(reason)"
        case .schemaDrift(let reason): "Vikado version or schema drift: \(reason)"
        case .integrityMismatch(let reason): "Media integrity check failed: \(reason)"
        case .consentRequired(let reason): "Postiz handoff confirmation required: \(reason)"
        case .http(let code, let message): "Vikado adapter error (\(code)): \(message)"
        case .invalidResponse: "Invalid response from Basalt Vikado adapter."
        case .cancelled: "Vikado request cancelled."
        }
    }
}

public struct VikadoAppStatus: Sendable, Codable, Equatable {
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

public struct VikadoAppJobSnapshot: Sendable, Codable, Equatable {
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

public struct VikadoAppProgressEvent: Sendable, Codable, Equatable {
    public let jobID: String
    public let phase: VikadoJobPhase
    public let progress: Double
    public let message: String?
    public let timestampMs: Int64

    public init(jobID: String, phase: VikadoJobPhase, progress: Double, message: String?, timestampMs: Int64) {
        self.jobID = jobID
        self.phase = phase
        self.progress = progress
        self.message = message
        self.timestampMs = timestampMs
    }
}

public struct VikadoAppUploadAsset: Sendable, Codable, Equatable {
    public let assetID: String
    public let filename: String
    public let contentType: String?
    public let base64Data: String
    public let expectedSHA256: String?
    public let expectedStoredName: String?

    public init(
        assetID: String,
        filename: String,
        contentType: String? = "video/mp4",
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

public struct VikadoAppRenderRequest: Sendable, Codable, Equatable {
    public let project: VikadoProjectDocument
    public let assets: [VikadoAppUploadAsset]
    public let requestID: String?

    public init(project: VikadoProjectDocument, assets: [VikadoAppUploadAsset], requestID: String? = nil) {
        self.project = project
        self.assets = assets
        self.requestID = requestID
    }
}

public struct VikadoAppDownloadResult: Sendable, Equatable {
    public let data: Data
    public let localSHA256: String
    public let manifestVerified: Bool
    public let mp4HeaderVerified: Bool
    public let manifestVerification: VikadoManifestVerification

    public init(
        data: Data,
        localSHA256: String,
        manifestVerified: Bool,
        mp4HeaderVerified: Bool = false,
        manifestVerification: VikadoManifestVerification = .notProvidedByServer
    ) {
        self.data = data
        self.localSHA256 = localSHA256
        self.manifestVerified = manifestVerified
        self.mp4HeaderVerified = mp4HeaderVerified
        self.manifestVerification = manifestVerification
    }
}

public struct VikadoRESTClient: Sendable {
    public static let defaultMaxControlBytes: Int64 = 1 * 1024 * 1024
    public static let defaultMaxDownloadBytes: Int64 = VikadoConfig.defaultMaxUploadBytes
    public static let defaultMaxSSELineBytes = 64 * 1024
    public static let defaultMaxSSEEventBytes = 256 * 1024
    public static let defaultMaxSSEDataLines = 256
    public static let defaultMaxSSEQueueDepth = 32

    public let endpoint: EngineEndpoint
    public let maxControlBytes: Int64
    public let maxDownloadBytes: Int64
    private let session: URLSession

    public init(
        endpoint: EngineEndpoint,
        session: URLSession = .engine,
        maxControlBytes: Int64 = VikadoRESTClient.defaultMaxControlBytes,
        maxDownloadBytes: Int64 = VikadoRESTClient.defaultMaxDownloadBytes
    ) {
        self.endpoint = endpoint
        self.session = session
        self.maxControlBytes = max(1, maxControlBytes)
        self.maxDownloadBytes = max(1, maxDownloadBytes)
    }

    public func status() async throws(VikadoAppError) -> VikadoAppStatus {
        try await fetchJSON(path: "api/v1/adapters/vikado/status", method: "GET", body: nil)
    }

    public func submitRender(_ payload: VikadoAppRenderRequest) async throws(VikadoAppError) -> VikadoAppJobSnapshot {
        let encoded: Data
        do {
            encoded = try JSONEncoder().encode(payload)
        } catch {
            throw .invalidResponse
        }
        return try await fetchJSON(path: "api/v1/adapters/vikado/jobs/render", method: "POST", body: encoded)
    }

    public func jobStatus(id: String) async throws(VikadoAppError) -> VikadoAppJobSnapshot {
        try await fetchJSON(path: "api/v1/adapters/vikado/jobs/\(id)", method: "GET", body: nil)
    }

    public func cancelJob(id: String) async throws(VikadoAppError) -> VikadoAppJobSnapshot {
        try await fetchJSON(path: "api/v1/adapters/vikado/jobs/\(id)", method: "DELETE", body: nil)
    }

    public func download(
        id: String,
        trustedManifest: VikadoTrustedManifest? = nil
    ) async throws(VikadoAppError) -> VikadoAppDownloadResult {
        var req = makeRequest(path: "api/v1/adapters/vikado/jobs/\(id)/download", method: "GET", body: nil)
        if let trustedManifest {
            req.setValue(trustedManifest.expectedSHA256, forHTTPHeaderField: "X-Vikado-Expected-SHA256")
            req.setValue(String(trustedManifest.expectedByteCount), forHTTPHeaderField: "X-Vikado-Expected-Bytes")
        }
        let (data, http) = try await perform(
            req,
            maxBytes: maxDownloadBytes,
            overflowError: .integrityMismatch("Downloaded MP4 exceeds maxDownloadBytes.")
        )
        try Self.validateHTTP(http, data: data)
        guard !data.isEmpty else {
            throw .integrityMismatch("Downloaded MP4 payload is empty.")
        }
        guard VikadoMP4Inspector.hasValidMP4Structure(data) else {
            throw .integrityMismatch("Downloaded file failed MP4 ftyp/moov structure verification.")
        }
        let actualSHA = CanonicalManifestDigest.sha256Hex(of: data)
        let actualBytes = Int64(data.count)
        if let rawHeaderSHA = http.value(forHTTPHeaderField: "x-vikado-local-sha256") {
            let trimmedHeader = rawHeaderSHA.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            guard VikadoProjectBuilder.isValidSHA256Hex(trimmedHeader), trimmedHeader == actualSHA else {
                throw .integrityMismatch("Server SHA-256 header did not match downloaded bytes.")
            }
        }
        let verification: VikadoManifestVerification
        if let trustedManifest {
            let expectedSHA = trustedManifest.expectedSHA256.lowercased()
            guard actualBytes == trustedManifest.expectedByteCount, actualSHA == expectedSHA else {
                throw .integrityMismatch("Downloaded MP4 did not match trusted manifest.")
            }
            verification = .verified(expectedSHA256: expectedSHA, expectedByteCount: trustedManifest.expectedByteCount)
        } else {
            verification = .notProvidedByServer
        }
        return VikadoAppDownloadResult(
            data: data,
            localSHA256: actualSHA,
            manifestVerified: trustedManifest != nil,
            mp4HeaderVerified: true,
            manifestVerification: verification
        )
    }

    public func events(id: String) -> AsyncThrowingStream<VikadoAppProgressEvent, any Error> {
        let req = makeRequest(path: "api/v1/adapters/vikado/jobs/\(id)/events", method: "GET", body: nil, accept: "text/event-stream")
        return Self.streamEvents(from: req, session: session, maxControlBytes: maxControlBytes)
    }

    private func fetchJSON<T: Decodable & Sendable>(
        path: String,
        method: String,
        body: Data?
    ) async throws(VikadoAppError) -> T {
        let req = makeRequest(path: path, method: method, body: body)
        let (data, http) = try await perform(req, maxBytes: maxControlBytes, overflowError: .invalidResponse)
        try Self.validateHTTP(http, data: data)
        do {
            return try JSONDecoder().decode(T.self, from: data)
        } catch {
            throw .invalidResponse
        }
    }

    private func makeRequest(
        path: String,
        method: String,
        body: Data?,
        accept: String = "application/json"
    ) -> URLRequest {
        var req = endpoint.request(path, method: method, body: body)
        req.timeoutInterval = 60
        req.cachePolicy = .reloadIgnoringLocalCacheData
        req.setValue("no-store", forHTTPHeaderField: "Cache-Control")
        req.setValue(accept, forHTTPHeaderField: "Accept")
        return req
    }

    private func perform(
        _ request: URLRequest,
        maxBytes: Int64,
        overflowError: VikadoAppError
    ) async throws(VikadoAppError) -> (Data, HTTPURLResponse) {
        do {
            let (bytes, response) = try await session.bytes(for: request, delegate: NoRedirects())
            let task = bytes.task
            defer { task.cancel() }
            return try await withTaskCancellationHandler {
                guard let http = response as? HTTPURLResponse, http.url == request.url else {
                    throw VikadoAppError.invalidResponse
                }
                let isSuccess = (200 ... 299).contains(http.statusCode)
                let budget = isSuccess ? maxBytes : maxControlBytes
                let overflow = isSuccess ? overflowError : VikadoAppError.invalidResponse
                if http.expectedContentLength > budget {
                    throw overflow
                }
                let data = try await Self.readBoundedBytes(bytes, maxBytes: budget, overflowError: overflow)
                return (data, http)
            } onCancel: { task.cancel() }
        } catch is CancellationError {
            throw .cancelled
        } catch let error as VikadoAppError {
            throw error
        } catch {
            throw .http(503, error.localizedDescription)
        }
    }
}

extension VikadoRESTClient {
    static func streamEvents(
        from req: URLRequest,
        session: URLSession,
        maxControlBytes: Int64,
        onComplete: (@Sendable () -> Void)? = nil
    ) -> AsyncThrowingStream<VikadoAppProgressEvent, any Error> {
        AsyncThrowingStream(bufferingPolicy: .bufferingNewest(defaultMaxSSEQueueDepth)) { continuation in
            let task = Task {
                defer { onComplete?() }
                do {
                    let (bytes, response) = try await session.bytes(for: req, delegate: NoRedirects())
                    let streamTask = bytes.task
                    defer { streamTask.cancel() }
                    guard let http = response as? HTTPURLResponse, http.url == req.url else {
                        continuation.finish(throwing: VikadoAppError.invalidResponse)
                        return
                    }
                    guard http.statusCode == 200 else {
                        try await finishNonOKSSE(http: http, bytes: bytes, maxControlBytes: maxControlBytes)
                        continuation.finish(throwing: VikadoAppError.invalidResponse)
                        return
                    }
                    try await withTaskCancellationHandler {
                        try await readSSEEvents(from: bytes, into: continuation)
                        continuation.finish()
                    } onCancel: { streamTask.cancel() }
                } catch is CancellationError {
                    continuation.finish(throwing: VikadoAppError.cancelled)
                } catch is SSEParserError {
                    continuation.finish(throwing: VikadoAppError.invalidResponse)
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    private static func readSSEEvents(
        from bytes: URLSession.AsyncBytes,
        into continuation: AsyncThrowingStream<VikadoAppProgressEvent, any Error>.Continuation
    ) async throws {
        var parser = SSEParser(
            maxLineBytes: defaultMaxSSELineBytes,
            maxEventBytes: defaultMaxSSEEventBytes,
            maxDataLines: defaultMaxSSEDataLines
        )
        var pending: [UInt8] = []
        for try await byte in bytes {
            try Task.checkCancellation()
            guard pending.count < defaultMaxSSELineBytes else {
                throw VikadoAppError.invalidResponse
            }
            pending.append(byte)
            guard byte == UInt8(ascii: "\n") else { continue }
            for event in try parser.feedBounded(pending) {
                if let decoded = try? JSONDecoder().decode(VikadoAppProgressEvent.self, from: Data(event.data.utf8)) {
                    continuation.yield(decoded)
                }
            }
            pending.removeAll(keepingCapacity: true)
        }
    }

    static func finishNonOKSSE(
        http: HTTPURLResponse,
        bytes: URLSession.AsyncBytes,
        maxControlBytes: Int64
    ) async throws(VikadoAppError) {
        if http.statusCode == 401 { throw .unauthorized }
        let errData: Data
        if http.expectedContentLength > maxControlBytes {
            errData = Data()
        } else {
            errData = (try? await readBoundedBytes(bytes, maxBytes: maxControlBytes, overflowError: .invalidResponse)) ?? Data()
        }
        if http.statusCode == 403 {
            throw .forbidden(String(decoding: errData.prefix(256), as: UTF8.self))
        }
        try validateHTTP(http, data: errData)
        throw .invalidResponse
    }

    static func readBoundedBytes(
        _ bytes: URLSession.AsyncBytes,
        maxBytes: Int64,
        overflowError: VikadoAppError
    ) async throws(VikadoAppError) -> Data {
        var data = Data()
        do {
            for try await byte in bytes {
                try Task.checkCancellation()
                guard Int64(data.count) < maxBytes else {
                    throw overflowError
                }
                data.append(byte)
            }
            return data
        } catch is CancellationError {
            throw .cancelled
        } catch let error as VikadoAppError {
            throw error
        } catch {
            throw .http(503, error.localizedDescription)
        }
    }

    static func validateHTTP(_ http: HTTPURLResponse, data: Data) throws(VikadoAppError) {
        guard (200 ... 299).contains(http.statusCode) else {
            let message = String(decoding: data.prefix(256), as: UTF8.self)
            switch http.statusCode {
            case 401: throw .unauthorized
            case 403: throw .forbidden(message)
            case 422:
                if message.contains("schemaDrift") { throw .schemaDrift(message) }
                if message.contains("integrityMismatch") { throw .integrityMismatch(message) }
                throw .http(422, message)
            case 502: throw .integrityMismatch(message)
            default: throw .http(http.statusCode, message)
            }
        }
    }
}

public struct VikadoRenderSheetState: Sendable, Equatable {
    public var status: VikadoAppStatus?
    public var preset: VikadoRenderPreset
    public var quality: VikadoRenderQuality
    public var activeJob: VikadoAppJobSnapshot?
    public var isSubmitting: Bool
    public var localExportedJSON: String?
    public var localExportSHA256: String?
    public var postizSheetPresented: Bool
    public var postizIntegrationsText: String
    public var postizMode: VikadoPostizMode
    public var postizConfirmedByUser: Bool
    public var confirmedPostizConsent: VikadoToPostizConsent?
    public var errorMessage: String?

    public init(
        preset: VikadoRenderPreset = .landscape16x9,
        quality: VikadoRenderQuality = .standard
    ) {
        self.status = nil
        self.preset = preset
        self.quality = quality
        self.activeJob = nil
        self.isSubmitting = false
        self.localExportedJSON = nil
        self.localExportSHA256 = nil
        self.postizSheetPresented = false
        self.postizIntegrationsText = ""
        self.postizMode = .draft
        self.postizConfirmedByUser = false
        self.confirmedPostizConsent = nil
        self.errorMessage = nil
    }

    public func prepareLocalExport(
        projectID: String,
        projectName: String,
        assets: [VikadoAssetRef],
        srtContent: String? = nil
    ) throws(VikadoError) -> Data {
        let document = try VikadoProjectBuilder.buildProject(
            id: projectID,
            name: projectName,
            preset: preset,
            quality: quality,
            assets: assets,
            srtContent: srtContent
        )
        return try VikadoProjectBuilder.exportLocalProjectJSON(document)
    }

    public mutating func commitVerifiedLocalExport(data: Data, written: Data) -> Bool {
        let expectedSHA = CanonicalManifestDigest.sha256Hex(of: data)
        let actualSHA = CanonicalManifestDigest.sha256Hex(of: written)
        guard written.count == data.count, actualSHA == expectedSHA else {
            errorMessage = "Export verification failed"
            return false
        }
        localExportedJSON = String(decoding: written, as: UTF8.self)
        localExportSHA256 = actualSHA
        errorMessage = nil
        return true
    }

    public mutating func exportLocally(
        projectID: String,
        projectName: String,
        assets: [VikadoAssetRef],
        srtContent: String? = nil
    ) throws(VikadoError) -> Data {
        try prepareLocalExport(
            projectID: projectID,
            projectName: projectName,
            assets: assets,
            srtContent: srtContent
        )
    }

    public mutating func buildValidatedPostizConsent(nowMs: Int64) throws(VikadoError) -> VikadoToPostizConsent {
        guard let receipt = activeJob?.localDownloadReceipt else {
            throw .consentRequired(reason: "render must finish verified download before Postiz handoff")
        }
        let ids = postizIntegrationsText
            .split(separator: ",")
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
        let consent = VikadoToPostizConsent(
            vikadoJobID: receipt.jobID,
            artifactSHA256: receipt.localSHA256,
            postizIntegrationIDs: ids,
            mode: postizMode,
            confirmedByUser: postizConfirmedByUser,
            confirmedAtMs: nowMs
        )
        try consent.validate(against: receipt)
        confirmedPostizConsent = consent
        errorMessage = nil
        return consent
    }
}
