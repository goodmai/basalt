import BasaltCore
import Foundation

public enum PostizClientError: Error, Sendable, Equatable {
    case http(status: Int, code: String)
    case invalidResponse
    case cancelled
    case transport(String)
}

public protocol PostizPublishingClientProtocol: Sendable {
    func status() async throws -> PostizStatusResponse
    func integrations() async throws -> [PostizIntegration]
    func uploadArtifact(_ request: PostizMediaArtifactUploadRequest) async throws -> PostizUploadedMedia
    func publish(_ request: PostizPublishRequest) async throws -> PostizPublishResult
    func reconcile(reservationID: String) async throws -> PostizReservationRecord
}

public struct PostizRESTClient: PostizPublishingClientProtocol {
    public let endpoint: EngineEndpoint
    private let session: URLSession

    public init(endpoint: EngineEndpoint, session: URLSession = .engine) {
        self.endpoint = endpoint
        self.session = session
    }

    public func status() async throws -> PostizStatusResponse {
        try await fetch(path: "api/v1/publish/postiz/status", method: "GET", body: nil)
    }

    public func integrations() async throws -> [PostizIntegration] {
        try await fetch(path: "api/v1/publish/postiz/integrations", method: "GET", body: nil)
    }

    public func uploadArtifact(_ request: PostizMediaArtifactUploadRequest) async throws -> PostizUploadedMedia {
        let body = try JSONEncoder().encode(request)
        return try await fetch(path: "api/v1/publish/postiz/media", method: "POST", body: body)
    }

    public func publish(_ request: PostizPublishRequest) async throws -> PostizPublishResult {
        let body = try JSONEncoder().encode(request)
        return try await fetch(path: "api/v1/publish/postiz/posts", method: "POST", body: body)
    }

    public func reconcile(reservationID: String) async throws -> PostizReservationRecord {
        let safeID = reservationID.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? reservationID
        return try await fetch(path: "api/v1/publish/postiz/reconcile/\(safeID)", method: "POST", body: Data("{}".utf8))
    }

    private func fetch<T: Decodable>(path: String, method: String, body: Data?) async throws -> T {
        try Task.checkCancellation()
        var request = endpoint.request(path, method: method, body: body)
        request.timeoutInterval = 30
        request.cachePolicy = .reloadIgnoringLocalCacheData
        request.setValue("no-store", forHTTPHeaderField: "Cache-Control")
        let (bytes, response) = try await session.bytes(for: request, delegate: NoRedirects())
        defer { bytes.task.cancel() }
        guard let http = response as? HTTPURLResponse else { throw PostizClientError.invalidResponse }
        var data = Data()
        for try await byte in bytes {
            guard data.count < 512 * 1024 else { throw PostizClientError.http(status: 413, code: "response_too_large") }
            data.append(byte)
        }
        try Task.checkCancellation()
        guard (200 ... 299).contains(http.statusCode) else {
            let code = Self.extractErrorCode(data)
            throw PostizClientError.http(status: http.statusCode, code: code)
        }
        do {
            return try JSONDecoder().decode(T.self, from: data)
        } catch {
            throw PostizClientError.invalidResponse
        }
    }

    private static func extractErrorCode(_ data: Data) -> String {
        if let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
           let message = json["error"] as? String {
            return message
        }
        return "request_failed"
    }
}

public enum PostizShareModeChoice: String, CaseIterable, Sendable, Equatable {
    case draft
    case schedule
    case now
}

public struct PostizShareConfirmation: Sendable, Equatable {
    public let mode: PostizPublishMode
    public let integrationIDs: [String]
    public let authorizationDigest: String
    public let canonicalPayloadSHA256: String

    public init(
        mode: PostizPublishMode,
        integrationIDs: [String],
        authorizationDigest: String,
        canonicalPayloadSHA256: String
    ) {
        self.mode = mode
        self.integrationIDs = integrationIDs
        self.authorizationDigest = authorizationDigest
        self.canonicalPayloadSHA256 = canonicalPayloadSHA256
    }
}

public struct PostizShareState: Sendable, Equatable {
    public var text: String
    public var integrations: [PostizIntegration]
    public var selectedIntegrationIDs: Set<String>
    public var modeChoice: PostizShareModeChoice
    public var scheduledAtISO8601: String
    public var stripReasoning: Bool
    public var splitThread: Bool
    public var providerSettings: [String: PostizProviderSettings]
    public var isBusy: Bool
    public var pendingConfirmation: PostizShareConfirmation?
    public var lastResult: PostizPublishResult?
    public var errorMessage: String?

    public init(text: String = "", integrations: [PostizIntegration] = []) {
        self.text = text
        self.integrations = integrations
        self.selectedIntegrationIDs = []
        self.modeChoice = .draft
        self.scheduledAtISO8601 = ""
        self.stripReasoning = true
        self.splitThread = false
        self.providerSettings = [:]
        self.isBusy = false
        self.pendingConfirmation = nil
        self.lastResult = nil
        self.errorMessage = nil
    }

    public var resolvedMode: PostizPublishMode {
        switch modeChoice {
        case .draft: .draft
        case .schedule: .schedule(scheduledAtISO8601: scheduledAtISO8601)
        case .now: .now
        }
    }
}

public enum PostizShareReducer {
    public enum SubmitPlan: Sendable, Equatable {
        case sendNow(PostizPublishRequest)
        case requireConfirmation(PostizShareConfirmation)
    }

    public static func planSubmit(
        state: inout PostizShareState,
        dryRun: Bool = false,
        pinnedBaseURL: URL = PostizEndpointPolicy.cloudDefaultURL
    ) -> SubmitPlan? {
        state.errorMessage = nil
        let options = PostizPublishOptions(
            stripReasoning: state.stripReasoning,
            splitThread: state.splitThread,
            dryRun: dryRun,
            providerSettings: state.providerSettings
        )
        let request = PostizPublishRequest(
            integrationIDs: Array(state.selectedIntegrationIDs).sorted(),
            text: state.text,
            mode: state.resolvedMode,
            options: options
        )
        let prepared: PostizPreparedPublish
        do throws(PostizError) {
            prepared = try PostizPayloadBuilder.prepare(request, pinnedBaseURL: pinnedBaseURL)
        } catch {
            state.errorMessage = error.redactedCode
            return nil
        }
        if dryRun || !state.resolvedMode.requiresExplicitAuthorization {
            return .sendNow(request)
        }
        let confirmation = PostizShareConfirmation(
            mode: state.resolvedMode,
            integrationIDs: prepared.integrationIDs,
            authorizationDigest: prepared.authorizationDigest,
            canonicalPayloadSHA256: prepared.canonicalPayloadSHA256
        )
        state.pendingConfirmation = confirmation
        return .requireConfirmation(confirmation)
    }

    public static func buildConfirmedRequest(state: inout PostizShareState) -> PostizPublishRequest? {
        guard let confirmation = state.pendingConfirmation else { return nil }
        state.pendingConfirmation = nil
        let options = PostizPublishOptions(
            stripReasoning: state.stripReasoning,
            splitThread: state.splitThread,
            dryRun: false,
            providerSettings: state.providerSettings
        )
        return PostizPublishRequest(
            integrationIDs: confirmation.integrationIDs,
            text: state.text,
            mode: confirmation.mode,
            authorization: PostizAuthorizationProof(
                confirmed: true,
                authorizationDigest: confirmation.authorizationDigest
            ),
            options: options
        )
    }
}
