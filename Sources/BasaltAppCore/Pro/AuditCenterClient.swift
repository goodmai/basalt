import BasaltCore
import Darwin
import Foundation
import Observation

public enum AuditCenterClientError: Error, Equatable, Sendable {
    case unauthorized
    case forbidden(String)
    case rejected(String)
    case invalidRequest(String)
    case conflict(String)
    case hostUnavailable
    case incompatible
    case transport(String)

    public var isPermissionLoss: Bool {
        switch self {
        case .unauthorized, .forbidden: true
        default: false
        }
    }
}

public enum AuditBoundedFileError: Error, Equatable, Sendable {
    case notFileURL
    case notRegularFile
    case exceedsMaxBytes
    case fileChanged
    case readFailed

    public var localizedReason: String {
        switch self {
        case .notFileURL: "Selected item is not a local file."
        case .notRegularFile: "Selected item is not a regular file."
        case .exceedsMaxBytes: "Selected file exceeds the maximum allowed size."
        case .fileChanged: "Selected file changed while being read."
        case .readFailed: "Failed to read the selected file."
        }
    }
}

public enum AuditBoundedFileLoader {
    @concurrent
    public static func readRegularFile(url: URL, maxBytes: Int) async throws(AuditBoundedFileError) -> Data {
        guard maxBytes >= 0 else { throw .exceedsMaxBytes }
        guard url.isFileURL else { throw .notFileURL }
        let accessed = url.startAccessingSecurityScopedResource()
        defer { if accessed { url.stopAccessingSecurityScopedResource() } }
        try validateResourceValues(url: url, maxBytes: maxBytes)
        let fd = open(url.path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK)
        guard fd >= 0 else { throw errno == ELOOP ? .notRegularFile : .readFailed }
        defer { close(fd) }
        var before = stat()
        guard fstat(fd, &before) == 0 else { throw .readFailed }
        guard (before.st_mode & S_IFMT) == S_IFREG else { throw .notRegularFile }
        guard before.st_size >= 0, before.st_size <= Int64(maxBytes) else { throw .exceedsMaxBytes }
        let data = try readBoundedBytes(fd: fd, expectedSize: Int(before.st_size), maxBytes: maxBytes)
        var after = stat()
        guard fstat(fd, &after) == 0 else { throw .readFailed }
        guard isUnchanged(before, after) else { throw .fileChanged }
        return data
    }

    @concurrent
    public static func readAndVerify(
        url: URL,
        maxBytes: Int = AuditCapabilityInventory.current.maxEvidenceBytes,
        expectedRevision: String? = nil,
        method: String? = nil
    ) async throws(AuditBoundedFileError) -> OfflineEvidenceVerificationResult {
        let data = try await readRegularFile(url: url, maxBytes: maxBytes)
        return OfflineAuditEvidenceVerifier.verify(
            data: data,
            expectedRevision: expectedRevision,
            method: method
        )
    }

    private static func validateResourceValues(url: URL, maxBytes: Int) throws(AuditBoundedFileError) {
        guard let values = try? url.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey, .fileSizeKey]) else {
            throw .readFailed
        }
        guard values.isSymbolicLink != true, values.isRegularFile == true else {
            throw .notRegularFile
        }
        if let size = values.fileSize, size < 0 || size > maxBytes {
            throw .exceedsMaxBytes
        }
    }

    private static func readBoundedBytes(fd: Int32, expectedSize: Int, maxBytes: Int) throws(AuditBoundedFileError) -> Data {
        var data = Data()
        data.reserveCapacity(min(expectedSize, maxBytes))
        var chunk = [UInt8](repeating: 0, count: 65_536)
        while true {
            let count = chunk.withUnsafeMutableBytes { buf in
                Darwin.read(fd, buf.baseAddress, buf.count)
            }
            if count == 0 { break }
            if count < 0 {
                if errno == EINTR { continue }
                throw .readFailed
            }
            guard data.count <= maxBytes - count else { throw .exceedsMaxBytes }
            data.append(contentsOf: chunk[0..<count])
        }
        return data
    }

    private static func isUnchanged(_ before: stat, _ after: stat) -> Bool {
        before.st_dev == after.st_dev
            && before.st_ino == after.st_ino
            && before.st_size == after.st_size
            && before.st_mtimespec.tv_sec == after.st_mtimespec.tv_sec
            && before.st_mtimespec.tv_nsec == after.st_mtimespec.tv_nsec
    }
}

public struct AuditCenterTransport: Sendable {
    public var send: @Sendable (URLRequest) async throws -> (Data, HTTPURLResponse)

    public init(send: @escaping @Sendable (URLRequest) async throws -> (Data, HTTPURLResponse)) {
        self.send = send
    }

    public static func live(session: URLSession = .engine) -> Self {
        Self { request in
            let (data, response) = try await session.data(for: request, delegate: NoRedirects())
            guard let http = response as? HTTPURLResponse else {
                throw AuditCenterClientError.incompatible
            }
            return (data, http)
        }
    }
}

public enum AuditCenterHTTP {
    public static func request(
        endpoint: EngineEndpoint,
        path: String,
        method: String = "GET",
        body: Data? = nil
    ) throws(AuditCenterClientError) -> URLRequest {
        guard endpoint.localAdminToken != nil else { throw .unauthorized }
        var req = endpoint.request(path, method: method, body: body)
        req.timeoutInterval = 30
        req.cachePolicy = .reloadIgnoringLocalCacheData
        req.setValue("no-store", forHTTPHeaderField: "Cache-Control")
        req.setValue("application/json", forHTTPHeaderField: "Accept")
        return req
    }

    public static func check(
        response: HTTPURLResponse,
        data: Data,
        expectedURL: URL?
    ) throws(AuditCenterClientError) {
        if let expectedURL, response.url != expectedURL {
            throw .incompatible
        }
        let message = extractErrorCode(from: data)
        switch response.statusCode {
        case 200, 202:
            guard response.value(forHTTPHeaderField: "Cache-Control") == "no-store" else {
                throw .incompatible
            }
            return
        case 401: throw .unauthorized
        case 403: throw .forbidden(message ?? "forbidden")
        case 400, 413, 415: throw .invalidRequest(message ?? "invalid_request")
        case 409: throw .conflict(message ?? "conflict")
        case 422: throw .rejected(message ?? "unprocessable_content")
        case 503: throw .hostUnavailable
        default: throw .transport("http_\(response.statusCode)")
        }
    }

    private static func extractErrorCode(from data: Data) -> String? {
        guard let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return nil }
        return object["error"] as? String
    }
}

public struct AuditVerificationRequest: Equatable, Sendable {
    public let method: String?
    public let expectedRevision: String?

    public init(method: String?, expectedRevision: String?) {
        let trimmedMethod = method?.trimmingCharacters(in: .whitespacesAndNewlines)
        let trimmedRev = expectedRevision?.trimmingCharacters(in: .whitespacesAndNewlines)
        self.method = trimmedMethod?.isEmpty == false ? trimmedMethod : nil
        self.expectedRevision = trimmedRev?.isEmpty == false ? trimmedRev : nil
    }
}

public struct AuditOperationToken: Equatable, Sendable {
    public let stateEpoch: UInt64
    public let runGeneration: UInt64
    public let opGeneration: UInt64
    public let copyGeneration: UInt64
    public let expectedJobID: String?
}

@MainActor
@Observable
public final class AuditCenterClient {
    public private(set) var endpoint: EngineEndpoint
    public private(set) var principalID: String
    public private(set) var modelID: String
    public private(set) var capabilities: AuditCenterCapabilitiesResponse?
    public private(set) var activeJob: AuditJobState?
    public private(set) var displayCopy: AuditDisplayCopy?
    public private(set) var localVerification: OfflineEvidenceVerificationResult?
    public private(set) var verifiedRequest: AuditVerificationRequest?
    public private(set) var activeEvidenceDigest: String?
    public private(set) var lastError: AuditCenterClientError?
    public private(set) var isLoading = false
    public private(set) var stateEpoch: UInt64 = 0

    private var runGeneration: UInt64 = 0
    private var opGeneration: UInt64 = 0
    private var copyGeneration: UInt64 = 0
    private var verificationGeneration: UInt64 = 0
    private var activeVerificationRequest: AuditVerificationRequest?
    private let transport: AuditCenterTransport

    public init(
        endpoint: EngineEndpoint,
        principalID: String = "local-admin",
        modelID: String = "",
        transport: AuditCenterTransport = .live()
    ) {
        self.endpoint = endpoint
        self.principalID = principalID
        self.modelID = modelID
        self.transport = transport
    }

    public static func accountScope(for endpoint: EngineEndpoint) -> String {
        guard let token = endpoint.localAdminToken, !token.isEmpty else { return "" }
        return CanonicalManifestDigest.sha256Hex(of: Data(token.utf8))
    }

    public func clearStaleResults(reason: AuditCenterClientError? = nil) {
        stateEpoch &+= 1
        runGeneration &+= 1
        opGeneration &+= 1
        copyGeneration &+= 1
        verificationGeneration &+= 1
        capabilities = nil
        activeJob = nil
        displayCopy = nil
        localVerification = nil
        verifiedRequest = nil
        activeVerificationRequest = nil
        activeEvidenceDigest = nil
        lastError = reason
    }

    public func updateScope(principalID: String, modelID: String, endpoint: EngineEndpoint? = nil) {
        let nextEndpoint = endpoint ?? self.endpoint
        guard self.principalID != principalID || self.modelID != modelID || self.endpoint != nextEndpoint else {
            return
        }
        self.principalID = principalID
        self.modelID = modelID
        self.endpoint = nextEndpoint
        clearStaleResults(reason: nil)
    }

    public func loadCapabilities() async {
        let epoch = stateEpoch
        isLoading = true
        defer { isLoading = false }
        let outcome: Result<AuditCenterCapabilitiesResponse, AuditCenterClientError> = await performJSON(
            path: "admin/api/pro/audit/capabilities",
            method: "GET",
            body: nil
        )
        applyEpochResult(outcome, epoch: epoch) { self.capabilities = $0 }
    }

    public func startRun(_ runRequest: AuditRunRequest) async {
        runGeneration &+= 1
        opGeneration &+= 1
        copyGeneration &+= 1
        activeJob = nil
        displayCopy = nil
        lastError = nil
        let token = currentToken(expectedJobID: nil)
        isLoading = true
        defer { isLoading = false }
        guard let body = try? JSONEncoder().encode(runRequest) else {
            lastError = .invalidRequest("encode_failed")
            return
        }
        let outcome: Result<AuditJobState, AuditCenterClientError> = await performJSON(
            path: "admin/api/pro/audit/runs",
            method: "POST",
            body: body
        )
        applyRunResult(outcome, token: token, requireOpMatch: false)
    }

    public func refreshRun(id: String) async {
        guard activeJob == nil || activeJob?.jobID == id else { return }
        opGeneration &+= 1
        let token = currentToken(expectedJobID: id)
        let outcome: Result<AuditJobState, AuditCenterClientError> = await performJSON(
            path: "admin/api/pro/audit/runs/\(id)",
            method: "GET",
            body: nil
        )
        applyRunResult(outcome, token: token, requireOpMatch: true)
    }

    public func cancelRun(id: String) async {
        guard activeJob == nil || activeJob?.jobID == id else { return }
        opGeneration &+= 1
        let token = currentToken(expectedJobID: id)
        let outcome: Result<AuditJobState, AuditCenterClientError> = await performJSON(
            path: "admin/api/pro/audit/runs/\(id)/cancel",
            method: "POST",
            body: Data("{}".utf8)
        )
        applyRunResult(outcome, token: token, requireOpMatch: true)
    }

    public func loadDisplayCopy(id: String) async {
        guard activeJob == nil || activeJob?.jobID == id else { return }
        copyGeneration &+= 1
        let token = currentToken(expectedJobID: id)
        let outcome: Result<AuditDisplayCopy, AuditCenterClientError> = await performJSON(
            path: "admin/api/pro/audit/runs/\(id)/display-copy",
            method: "GET",
            body: nil
        )
        applyCopyResult(outcome, token: token)
    }

    public func requestExport(runID: String, sign: Bool = false) async {
        let token = currentToken(expectedJobID: runID)
        struct ExportBody: Encodable {
            let runID: String
            let sign: Bool
        }
        guard let body = try? JSONEncoder().encode(ExportBody(runID: runID, sign: sign)) else {
            lastError = .invalidRequest("encode_failed")
            return
        }
        let outcome: Result<AuditDisplayCopy, AuditCenterClientError> = await performJSON(
            path: "admin/api/pro/audit/export",
            method: "POST",
            body: body
        )
        guard stateEpoch == token.stateEpoch, runGeneration == token.runGeneration else { return }
        applyEpochResult(outcome, epoch: token.stateEpoch) { _ in }
    }
}

extension AuditCenterClient {
    public func clearLocalVerification() {
        verificationGeneration &+= 1
        localVerification = nil
        verifiedRequest = nil
        activeVerificationRequest = nil
        activeEvidenceDigest = nil
    }

    public func updateVerificationInputs(method: String?, expectedRevision: String?) {
        let next = AuditVerificationRequest(method: method, expectedRevision: expectedRevision)
        if activeVerificationRequest != next || verifiedRequest != next {
            clearLocalVerification()
            activeVerificationRequest = next
        }
    }

    public func beginLocalVerification(method: String? = nil, expectedRevision: String? = nil) -> UInt64 {
        clearLocalVerification()
        activeVerificationRequest = AuditVerificationRequest(method: method, expectedRevision: expectedRevision)
        return verificationGeneration
    }

    public func isCurrentVerification(token: UInt64, method: String?, expectedRevision: String?) -> Bool {
        guard verificationGeneration == token else { return false }
        let requested = AuditVerificationRequest(method: method, expectedRevision: expectedRevision)
        return activeVerificationRequest == nil || activeVerificationRequest == requested
    }

    public func applyLocalVerification(
        _ result: OfflineEvidenceVerificationResult,
        token: UInt64,
        method: String?,
        expectedRevision: String?
    ) {
        guard isCurrentVerification(token: token, method: method, expectedRevision: expectedRevision) else { return }
        let requested = AuditVerificationRequest(method: method, expectedRevision: expectedRevision)
        localVerification = result
        verifiedRequest = requested
        activeVerificationRequest = requested
        activeEvidenceDigest = result.digestSHA256
    }

    @discardableResult
    public func verifyLocalEvidence(
        data: Data,
        expectedRevision: String? = nil,
        expectedDigestSHA256: String? = nil,
        method: String? = nil
    ) -> OfflineEvidenceVerificationResult {
        let token = beginLocalVerification(method: method, expectedRevision: expectedRevision)
        let result = OfflineAuditEvidenceVerifier.verify(
            data: data,
            expectedRevision: expectedRevision,
            expectedDigestSHA256: expectedDigestSHA256,
            method: method
        )
        applyLocalVerification(result, token: token, method: method, expectedRevision: expectedRevision)
        return result
    }
}

extension AuditCenterClient {
    private func currentToken(expectedJobID: String?) -> AuditOperationToken {
        AuditOperationToken(
            stateEpoch: stateEpoch,
            runGeneration: runGeneration,
            opGeneration: opGeneration,
            copyGeneration: copyGeneration,
            expectedJobID: expectedJobID
        )
    }

    private func performJSON<T: Decodable>(
        path: String,
        method: String,
        body: Data?
    ) async -> Result<T, AuditCenterClientError> {
        do {
            let request = try AuditCenterHTTP.request(endpoint: endpoint, path: path, method: method, body: body)
            let (data, response) = try await transport.send(request)
            try AuditCenterHTTP.check(response: response, data: data, expectedURL: request.url)
            guard let decoded = try? JSONDecoder().decode(T.self, from: data) else {
                return .failure(.incompatible)
            }
            return .success(decoded)
        } catch let error as AuditCenterClientError {
            return .failure(error)
        } catch {
            return .failure(.transport(error.localizedDescription))
        }
    }

    private func applyEpochResult<T>(
        _ result: Result<T, AuditCenterClientError>,
        epoch: UInt64,
        onSuccess: (T) -> Void
    ) {
        guard stateEpoch == epoch else { return }
        switch result {
        case .success(let value):
            lastError = nil
            onSuccess(value)
        case .failure(let error):
            handleFailure(error)
        }
    }

    private func applyRunResult(
        _ result: Result<AuditJobState, AuditCenterClientError>,
        token: AuditOperationToken,
        requireOpMatch: Bool
    ) {
        guard stateEpoch == token.stateEpoch, runGeneration == token.runGeneration else { return }
        if requireOpMatch, opGeneration != token.opGeneration { return }
        switch result {
        case .success(let job):
            if let expected = token.expectedJobID, job.jobID != expected {
                lastError = .incompatible
                return
            }
            if let current = activeJob, current.jobID != job.jobID { return }
            if let current = activeJob, current.jobID == job.jobID, current.phase.isTerminal, !job.phase.isTerminal {
                return
            }
            lastError = nil
            activeJob = job
            if let copy = displayCopy, copy.runID != job.jobID {
                displayCopy = nil
            }
        case .failure(let error):
            handleFailure(error)
        }
    }

    private func applyCopyResult(
        _ result: Result<AuditDisplayCopy, AuditCenterClientError>,
        token: AuditOperationToken
    ) {
        guard stateEpoch == token.stateEpoch,
              runGeneration == token.runGeneration,
              copyGeneration == token.copyGeneration else { return }
        switch result {
        case .success(let copy):
            guard let expected = token.expectedJobID, copy.runID == expected else {
                lastError = .incompatible
                return
            }
            if let currentID = activeJob?.jobID, currentID != copy.runID { return }
            lastError = nil
            displayCopy = copy
        case .failure(let error):
            handleFailure(error)
        }
    }

    private func handleFailure(_ error: AuditCenterClientError) {
        if error.isPermissionLoss {
            clearStaleResults(reason: error)
        } else {
            lastError = error
        }
    }
}
