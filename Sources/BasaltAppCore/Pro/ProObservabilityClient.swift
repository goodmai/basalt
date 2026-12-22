import BasaltCore
import Foundation

public enum ProObservabilityClientError: Error, Sendable, Equatable {
    case unauthorized
    case forbidden(String)
    case researchToolsDisabled
    case hostUnavailable
    case conflict(String)
    case invalidRequest(String)
    case notFound(String)
    case malformed
    case transport(String)
    case cancelled

    public var isPermissionLoss: Bool {
        switch self {
        case .unauthorized, .forbidden: true
        default: false
        }
    }

    public var errorKey: String {
        switch self {
        case .unauthorized, .forbidden: "pro.observability.error.permission_denied"
        case .researchToolsDisabled: "pro.observability.error.research_tools_disabled"
        case .hostUnavailable: "pro.observability.error.host_unavailable"
        case .conflict: "pro.observability.error.conflict"
        case .invalidRequest: "pro.observability.error.invalid_request"
        case .notFound: "pro.observability.error.not_found"
        case .malformed: "pro.observability.error.malformed"
        case .transport: "pro.observability.error.transport"
        case .cancelled: "pro.observability.error.cancelled"
        }
    }
}

public struct ProObservabilityReadEndpoints: Sendable {
    public typealias SnapshotFn = @Sendable (String) async throws(ProObservabilityClientError) -> ProObservabilitySnapshot
    public typealias StreamFn = @Sendable (String) -> AsyncThrowingStream<ProObservabilityStreamEvent, any Error>

    public var fetchSnapshot: SnapshotFn
    public var streamEvents: StreamFn

    public init(fetchSnapshot: @escaping SnapshotFn, streamEvents: @escaping StreamFn) {
        self.fetchSnapshot = fetchSnapshot
        self.streamEvents = streamEvents
    }
}

public struct ProObservabilitySurgeryEndpoints: Sendable {
    public typealias PlanFn = @Sendable (SurgeryPlanRequest) async throws(ProObservabilityClientError) -> SurgeryPlanToken
    public typealias ApplyFn = @Sendable (SurgeryApplyRequest) async throws(ProObservabilityClientError) -> SurgeryReconciledStatus
    public typealias GateFn = @Sendable (SurgeryGateRequest) async throws(ProObservabilityClientError) -> SurgeryReconciledStatus
    public typealias UndoFn = @Sendable (SurgeryUndoRequest) async throws(ProObservabilityClientError) -> SurgeryReconciledStatus
    public typealias StatusFn = @Sendable (String, String) async throws(ProObservabilityClientError) -> SurgeryReconciledStatus

    public var planSurgery: PlanFn
    public var applySurgery: ApplyFn
    public var gateSurgery: GateFn
    public var undoSurgery: UndoFn
    public var surgeryStatus: StatusFn

    public init(
        planSurgery: @escaping PlanFn,
        applySurgery: @escaping ApplyFn,
        gateSurgery: @escaping GateFn,
        undoSurgery: @escaping UndoFn,
        surgeryStatus: @escaping StatusFn
    ) {
        self.planSurgery = planSurgery
        self.applySurgery = applySurgery
        self.gateSurgery = gateSurgery
        self.undoSurgery = undoSurgery
        self.surgeryStatus = surgeryStatus
    }
}

public struct ProObservabilityClient: Sendable {
    public var read: ProObservabilityReadEndpoints
    public var surgery: ProObservabilitySurgeryEndpoints

    public init(read: ProObservabilityReadEndpoints, surgery: ProObservabilitySurgeryEndpoints) {
        self.read = read
        self.surgery = surgery
    }
}

extension ProObservabilityClient {
    static let bodyLimit = 256 * 1024

    public static func http(
        _ endpoint: EngineEndpoint,
        session: URLSession = .engine
    ) -> ProObservabilityClient {
        let read = ProObservabilityReadEndpoints(
            fetchSnapshot: { _ throws(ProObservabilityClientError) in
                try await performJSON(endpoint, path: "admin/api/pro/observability/snapshot", method: "GET", body: nil, session: session)
            },
            streamEvents: { _ in
                openSSEStream(endpoint, session: session)
            }
        )
        let surgery = ProObservabilitySurgeryEndpoints(
            planSurgery: { req throws(ProObservabilityClientError) in
                try await performJSON(endpoint, path: "admin/api/pro/surgery/plan", method: "POST", body: req, session: session)
            },
            applySurgery: { req throws(ProObservabilityClientError) in
                try await performJSON(endpoint, path: "admin/api/pro/surgery/apply", method: "POST", body: req, session: session)
            },
            gateSurgery: { req throws(ProObservabilityClientError) in
                try await performJSON(endpoint, path: "admin/api/pro/surgery/gate", method: "POST", body: req, session: session)
            },
            undoSurgery: { req throws(ProObservabilityClientError) in
                try await performJSON(endpoint, path: "admin/api/pro/surgery/undo", method: "POST", body: req, session: session)
            },
            surgeryStatus: { planID, _ throws(ProObservabilityClientError) in
                let encoded = planID.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? planID
                return try await performJSON(endpoint, path: "admin/api/pro/surgery/status/\(encoded)", method: "GET", body: nil, session: session)
            }
        )
        return ProObservabilityClient(read: read, surgery: surgery)
    }

    private static func performJSON<Res: Decodable & Sendable>(
        _ endpoint: EngineEndpoint,
        path: String,
        method: String,
        body: (any Encodable)?,
        session: URLSession
    ) async throws(ProObservabilityClientError) -> Res {
        guard endpoint.localAdminToken != nil else { throw .unauthorized }
        let bodyData: Data?
        if let body {
            do {
                bodyData = try JSONEncoder().encode(body)
            } catch {
                throw .invalidRequest("encode_failed")
            }
        } else {
            bodyData = nil
        }
        var request = endpoint.request(path, method: method, body: bodyData)
        request.timeoutInterval = 30
        request.cachePolicy = .reloadIgnoringLocalCacheData
        request.setValue("no-store", forHTTPHeaderField: "Cache-Control")
        request.setValue("application/json", forHTTPHeaderField: "Accept")
        do {
            let (bytes, response) = try await session.bytes(for: request, delegate: NoRedirects())
            let task = bytes.task
            defer { task.cancel() }
            return try await withTaskCancellationHandler {
                var data = Data()
                for try await byte in bytes {
                    guard data.count < bodyLimit else { throw ProObservabilityClientError.malformed }
                    data.append(byte)
                }
                try Task.checkCancellation()
                try validateResponse(response, for: request, expectedMime: "application/json", body: data)
                do {
                    return try JSONDecoder().decode(Res.self, from: data)
                } catch {
                    throw ProObservabilityClientError.malformed
                }
            } onCancel: { task.cancel() }
        } catch let failure as ProObservabilityClientError {
            throw failure
        } catch is CancellationError {
            throw .cancelled
        } catch {
            throw .transport(error.localizedDescription)
        }
    }

    static func validateResponse(
        _ response: URLResponse,
        for request: URLRequest,
        expectedMime: String,
        body: Data
    ) throws(ProObservabilityClientError) {
        guard let http = response as? HTTPURLResponse, http.url == request.url else { throw .malformed }
        let message = parseErrorMessage(body)
        switch http.statusCode {
        case 200: break
        case 401: throw .unauthorized
        case 403:
            if message == "research_tools_disabled" { throw .researchToolsDisabled }
            throw .forbidden(message)
        case 400, 415, 422: throw .invalidRequest(message)
        case 404: throw .notFound(message)
        case 409: throw .conflict(message)
        case 503: throw .hostUnavailable
        default: throw .transport("http_\(http.statusCode)")
        }
        guard http.mimeType == expectedMime,
              http.value(forHTTPHeaderField: "Cache-Control") == "no-store" else {
            throw .malformed
        }
    }

    private static func parseErrorMessage(_ data: Data) -> String {
        guard !data.isEmpty,
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return "error"
        }
        if let direct = obj["error"] as? String, !direct.isEmpty { return direct }
        if let nested = (obj["error"] as? [String: Any])?["message"] as? String, !nested.isEmpty { return nested }
        return "error"
    }
}

extension ProObservabilityClient {
    private static func openSSEStream(
        _ endpoint: EngineEndpoint,
        session: URLSession
    ) -> AsyncThrowingStream<ProObservabilityStreamEvent, any Error> {
        AsyncThrowingStream(bufferingPolicy: .bufferingNewest(32)) { continuation in
            let task = Task {
                guard endpoint.localAdminToken != nil else {
                    continuation.finish(throwing: ProObservabilityClientError.unauthorized)
                    return
                }
                var request = endpoint.request("admin/api/pro/observability/stream")
                request.timeoutInterval = 7 * 24 * 3600
                request.cachePolicy = .reloadIgnoringLocalCacheData
                request.setValue("no-store", forHTTPHeaderField: "Cache-Control")
                request.setValue("text/event-stream", forHTTPHeaderField: "Accept")
                do {
                    let (bytes, response) = try await session.bytes(for: request, delegate: NoRedirects())
                    let streamTask = bytes.task
                    defer { streamTask.cancel() }
                    try validateResponse(response, for: request, expectedMime: "text/event-stream", body: Data())
                    try await withTaskCancellationHandler {
                        var parser = SSEParser(maxLineBytes: bodyLimit, maxEventBytes: bodyLimit, maxDataLines: 256)
                        var pending: [UInt8] = []
                        for try await byte in bytes {
                            try Task.checkCancellation()
                            guard pending.count < bodyLimit else { throw ProObservabilityClientError.malformed }
                            pending.append(byte)
                            guard byte == UInt8(ascii: "\n") else { continue }
                            for event in try parser.feedBounded(pending) where !event.data.isEmpty {
                                let decoded = try JSONDecoder().decode(ProObservabilityStreamEvent.self, from: Data(event.data.utf8))
                                continuation.yield(decoded)
                            }
                            pending.removeAll(keepingCapacity: true)
                        }
                        continuation.finish()
                    } onCancel: { streamTask.cancel() }
                } catch is CancellationError {
                    continuation.finish(throwing: ProObservabilityClientError.cancelled)
                } catch is SSEParserError {
                    continuation.finish(throwing: ProObservabilityClientError.malformed)
                } catch let failure as ProObservabilityClientError {
                    continuation.finish(throwing: failure)
                } catch {
                    continuation.finish(throwing: ProObservabilityClientError.transport(error.localizedDescription))
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }
}
