import CryptoKit
import Foundation

public enum PostizError: Error, Sendable, Equatable, Codable {
    case notConfigured
    case invalidEndpoint(reason: String)
    case authorizationRequired(mode: String)
    case authorizationMismatch
    case invalidRequest(reason: String)
    case artifactNotFound(artifactID: String)
    case artifactForbidden
    case mediaTooLarge(bytes: Int, limitBytes: Int)
    case unsupportedMediaType(String)
    case mediaContentTypeMismatch
    case mediaNotReady(mediaID: String, status: String)
    case cadenceViolation(minMinutes: Int)
    case duplicateInFlight(reservationID: String)
    case duplicatePayloadMismatch(reservationID: String)
    case unresolvedRequiresReconcile(reservationID: String)
    case reservationNotFound(reservationID: String)
    case rateLimited(retryAfterSeconds: Int)
    case upstreamRejected(status: Int, redactedCode: String)
    case transportUncertain(reservationID: String)
    case immediateMCPPublishDisabled
    case storageFailure(redactedCode: String)

    public var httpStatus: Int {
        switch self {
        case .notConfigured: 503
        case .invalidEndpoint, .authorizationRequired, .authorizationMismatch,
             .mediaContentTypeMismatch, .mediaNotReady, .cadenceViolation: 422
        case .invalidRequest: 400
        case .artifactForbidden, .immediateMCPPublishDisabled: 403
        case .artifactNotFound, .reservationNotFound: 404
        case .mediaTooLarge: 413
        case .unsupportedMediaType: 415
        case .duplicateInFlight, .duplicatePayloadMismatch, .unresolvedRequiresReconcile: 409
        case .rateLimited: 429
        case .upstreamRejected(let status, _): Self.mappedUpstreamStatus(status)
        case .transportUncertain: 504
        case .storageFailure: 500
        }
    }

    public var redactedCode: String {
        switch self {
        case .notConfigured: "postiz_not_configured"
        case .invalidEndpoint: "invalid_endpoint"
        case .authorizationRequired(let mode): "authorization_required_\(mode)"
        case .authorizationMismatch: "authorization_mismatch"
        case .invalidRequest: "invalid_request"
        case .artifactNotFound: "artifact_not_found"
        case .artifactForbidden: "artifact_forbidden"
        case .mediaTooLarge: "media_too_large"
        case .unsupportedMediaType: "unsupported_media_type"
        case .mediaContentTypeMismatch: "media_content_type_mismatch"
        case .mediaNotReady: "media_not_ready"
        case .cadenceViolation: "cadence_violation"
        case .duplicateInFlight: "duplicate_in_flight"
        case .duplicatePayloadMismatch: "duplicate_payload_mismatch"
        case .unresolvedRequiresReconcile: "unresolved_reconcile_required"
        case .reservationNotFound: "reservation_not_found"
        case .rateLimited: "rate_limited"
        case .upstreamRejected(_, let code): code
        case .transportUncertain: "uncertain_reconcile_required"
        case .immediateMCPPublishDisabled: "immediate_mcp_publish_disabled"
        case .storageFailure(let code): code
        }
    }

    private static func mappedUpstreamStatus(_ status: Int) -> Int {
        switch status {
        case 401, 403, 404, 413, 429: status
        case 400 ... 499: 422
        default: 502
        }
    }
}

public enum PostizPublishMode: Sendable, Codable, Equatable {
    case draft
    case schedule(scheduledAtISO8601: String)
    case now

    public var wireType: String {
        switch self {
        case .draft: "draft"
        case .schedule: "schedule"
        case .now: "now"
        }
    }

    public var scheduledAtISO8601: String? {
        switch self {
        case .schedule(let timestamp): timestamp
        case .draft, .now: nil
        }
    }

    public var requiresExplicitAuthorization: Bool {
        switch self {
        case .draft: false
        case .schedule, .now: true
        }
    }
}

public struct PostizAuthorizationProof: Sendable, Codable, Equatable {
    public let confirmed: Bool
    public let authorizationDigest: String

    public init(confirmed: Bool, authorizationDigest: String) {
        self.confirmed = confirmed
        self.authorizationDigest = authorizationDigest
    }
}

public struct PostizIntegration: Sendable, Codable, Equatable, Identifiable {
    public let id: String
    public let name: String
    public let identifier: String
    public let picture: String?
    public let disabled: Bool

    public init(id: String, name: String, identifier: String, picture: String? = nil, disabled: Bool = false) {
        self.id = id
        self.name = name
        self.identifier = identifier
        self.picture = picture
        self.disabled = disabled
    }
}

public struct PostizMediaItem: Sendable, Codable, Equatable {
    public let id: String
    public let path: String
    public let alt: String?
    public let sha256: String?

    public init(id: String, path: String, alt: String? = nil, sha256: String? = nil) {
        self.id = id
        self.path = path
        self.alt = alt
        self.sha256 = sha256
    }
}

public struct PostizMediaArtifactUploadRequest: Sendable, Codable, Equatable {
    public let artifactID: String
    public let expectedContentType: String
    public let alt: String?

    public init(artifactID: String, expectedContentType: String, alt: String? = nil) {
        self.artifactID = artifactID
        self.expectedContentType = expectedContentType
        self.alt = alt
    }
}

public struct PostizAuthorizedArtifact: Sendable, Equatable {
    public let artifactID: String
    public let ownerPrincipalID: String
    public let filename: String
    public let contentType: String
    public let data: Data
    public let sha256: String

    public init(
        artifactID: String,
        ownerPrincipalID: String,
        filename: String,
        contentType: String,
        data: Data
    ) {
        self.artifactID = artifactID
        self.ownerPrincipalID = ownerPrincipalID
        self.filename = filename
        self.contentType = contentType
        self.data = data
        self.sha256 = CanonicalManifestDigest.sha256Hex(of: data)
    }
}

public protocol PostizAuthorizedMediaStore: Sendable {
    func resolveArtifact(artifactID: String, principalID: String) async throws(PostizError) -> PostizAuthorizedArtifact
}

public struct PostizUploadedMedia: Sendable, Codable, Equatable {
    public let id: String
    public let path: String
    public var name: String?
    public var mimeType: String?
    public let byteCount: Int
    public let sha256: String
    public let status: String

    public init(
        id: String,
        path: String,
        byteCount: Int,
        sha256: String,
        status: String,
        mimeType: String? = nil
    ) {
        self.id = id
        self.path = path
        self.name = nil
        self.mimeType = mimeType
        self.byteCount = byteCount
        self.sha256 = sha256
        self.status = status
    }
}

public struct PostizPostSegment: Sendable, Codable, Equatable {
    public let content: String
    public let image: [PostizMediaItem]

    public init(content: String, image: [PostizMediaItem] = []) {
        self.content = content
        self.image = image
    }
}

public struct PostizPublishOptions: Sendable, Codable, Equatable {
    public var stripReasoning: Bool
    public var splitThread: Bool
    public var maxSegmentLength: Int
    public var shortLink: Bool
    public var tags: [String]
    public var providerSettings: [String: PostizProviderSettings]
    public var dryRun: Bool
    public var minCadenceMinutes: Int?
    public var lastScheduledAtISO8601: String?

    public init(
        stripReasoning: Bool = true,
        splitThread: Bool = false,
        maxSegmentLength: Int = 280,
        shortLink: Bool = false,
        dryRun: Bool = false,
        providerSettings: [String: PostizProviderSettings] = [:]
    ) {
        self.stripReasoning = stripReasoning
        self.splitThread = splitThread
        self.maxSegmentLength = maxSegmentLength
        self.shortLink = shortLink
        self.tags = []
        self.providerSettings = providerSettings
        self.dryRun = dryRun
        self.minCadenceMinutes = nil
        self.lastScheduledAtISO8601 = nil
    }
}

public struct PostizPublishRequest: Sendable, Codable, Equatable {
    public var accountID: String
    public var serverSessionID: String
    public var integrationIDs: [String]
    public var text: String
    public var media: [PostizMediaItem]
    public var mode: PostizPublishMode
    public var idempotencyKey: String?
    public var authorization: PostizAuthorizationProof?
    public var options: PostizPublishOptions

    public init(
        integrationIDs: [String],
        text: String,
        mode: PostizPublishMode = .draft,
        media: [PostizMediaItem] = [],
        authorization: PostizAuthorizationProof? = nil,
        options: PostizPublishOptions = PostizPublishOptions()
    ) {
        self.accountID = "master"
        self.serverSessionID = "default"
        self.integrationIDs = integrationIDs
        self.text = text
        self.media = media
        self.mode = mode
        self.idempotencyKey = nil
        self.authorization = authorization
        self.options = options
    }
}

public enum PostizIntegrationReceiptStatus: Sendable, Codable, Equatable {
    case reserved
    case sent(postID: String)
    case failed(redactedCode: String)
    case unresolved
}

public struct PostizIntegrationReceipt: Sendable, Codable, Equatable {
    public let integrationID: String
    public let status: PostizIntegrationReceiptStatus

    public init(integrationID: String, status: PostizIntegrationReceiptStatus) {
        self.integrationID = integrationID
        self.status = status
    }
}

public struct PostizReservationScope: Sendable, Codable, Equatable {
    public let pinnedBaseURL: String
    public let principalID: String
    public let serverSessionID: String
    public let canonicalPayloadSHA256: String
    public let idempotencyKey: String
    public let contentFingerprint: String

    public init(
        pinnedBaseURL: String,
        principalID: String,
        serverSessionID: String,
        canonicalPayloadSHA256: String,
        idempotencyKey: String,
        contentFingerprint: String
    ) {
        self.pinnedBaseURL = pinnedBaseURL
        self.principalID = principalID
        self.serverSessionID = serverSessionID
        self.canonicalPayloadSHA256 = canonicalPayloadSHA256
        self.idempotencyKey = idempotencyKey
        self.contentFingerprint = contentFingerprint
    }

    private enum CodingKeys: String, CodingKey {
        case pinnedBaseURL
        case principalID
        case serverSessionID
        case canonicalPayloadSHA256
        case idempotencyKey
        case contentFingerprint
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.pinnedBaseURL = try container.decodeIfPresent(String.self, forKey: .pinnedBaseURL) ?? ""
        self.principalID = try container.decode(String.self, forKey: .principalID)
        self.serverSessionID = try container.decode(String.self, forKey: .serverSessionID)
        self.canonicalPayloadSHA256 = try container.decode(String.self, forKey: .canonicalPayloadSHA256)
        self.idempotencyKey = try container.decode(String.self, forKey: .idempotencyKey)
        self.contentFingerprint = try container.decode(String.self, forKey: .contentFingerprint)
    }

    public var accountID: String { principalID }

    public var scopeKey: String {
        PostizPayloadBuilder.scopeKey(
            pinnedBaseURL: pinnedBaseURL,
            principalID: principalID,
            idempotencyKey: idempotencyKey
        )
    }

    public static func matchesPinnedBaseURL(_ stored: String, configured: URL) -> Bool {
        guard !stored.isEmpty,
              let storedURL = try? PostizEndpointPolicy.validatePinnedBaseURL(stored) else {
            return false
        }
        return PostizEndpointPolicy.isSameOrigin(storedURL, configured)
            && canonicalPath(storedURL) == canonicalPath(configured)
    }

    public static func matchesPinnedBaseURL(_ lhs: String, _ rhs: String) -> Bool {
        guard let rhsURL = try? PostizEndpointPolicy.validatePinnedBaseURL(rhs) else { return false }
        return matchesPinnedBaseURL(lhs, configured: rhsURL)
    }

    private static func canonicalPath(_ url: URL) -> String {
        var path = url.path
        while path.hasSuffix("/") { path.removeLast() }
        return path
    }
}

public struct PostizReservationRecord: Sendable, Codable, Equatable {
    public let reservationID: String
    public let scope: PostizReservationScope
    public let mode: PostizPublishMode
    public let receipts: [PostizIntegrationReceipt]
    public let createdAtMs: Int64
    public let updatedAtMs: Int64

    public init(
        reservationID: String,
        scope: PostizReservationScope,
        mode: PostizPublishMode,
        receipts: [PostizIntegrationReceipt],
        createdAtMs: Int64,
        updatedAtMs: Int64
    ) {
        self.reservationID = reservationID
        self.scope = scope
        self.mode = mode
        self.receipts = receipts
        self.createdAtMs = createdAtMs
        self.updatedAtMs = updatedAtMs
    }

    public var pinnedBaseURL: String { scope.pinnedBaseURL }
    public var principalID: String { scope.principalID }
    public var serverSessionID: String { scope.serverSessionID }
    public var accountID: String { scope.principalID }
    public var canonicalPayloadSHA256: String { scope.canonicalPayloadSHA256 }
    public var idempotencyKey: String { scope.idempotencyKey }
    public var contentFingerprint: String { scope.contentFingerprint }
    public var scopeKey: String { scope.scopeKey }

    public var hasUnresolved: Bool { receipts.contains { $0.status == .unresolved } }
    public var hasReserved: Bool { receipts.contains { $0.status == .reserved } }
    public var hasSent: Bool {
        receipts.contains {
            if case .sent = $0.status { return true }
            return false
        }
    }
    public var blocksAutomaticReplay: Bool { hasUnresolved || hasReserved || (hasSent && !allSent) }

    public var allSent: Bool {
        !receipts.isEmpty && receipts.allSatisfy {
            if case .sent = $0.status { return true }
            return false
        }
    }

    public var allFailed: Bool {
        !receipts.isEmpty && receipts.allSatisfy {
            if case .failed = $0.status { return true }
            return false
        }
    }

    public func updating(receipts: [PostizIntegrationReceipt], updatedAtMs: Int64) -> PostizReservationRecord {
        PostizReservationRecord(
            reservationID: reservationID,
            scope: scope,
            mode: mode,
            receipts: receipts,
            createdAtMs: createdAtMs,
            updatedAtMs: updatedAtMs
        )
    }
}

public struct PostizDryRunPreview: Sendable, Codable, Equatable {
    public let redactedHost: String
    public let mode: PostizPublishMode
    public let integrationIDs: [String]
    public let segments: [PostizPostSegment]
    public let canonicalPayloadSHA256: String
    public let idempotencyKey: String
    public let requiredAuthorizationDigest: String?
    public let outboundCalls: Int

    public init(
        redactedHost: String,
        mode: PostizPublishMode,
        prepared: PostizPreparedPublish,
        requiredAuthorizationDigest: String?
    ) {
        self.redactedHost = redactedHost
        self.mode = mode
        self.integrationIDs = prepared.integrationIDs
        self.segments = prepared.segments
        self.canonicalPayloadSHA256 = prepared.canonicalPayloadSHA256
        self.idempotencyKey = prepared.idempotencyKey
        self.requiredAuthorizationDigest = requiredAuthorizationDigest
        self.outboundCalls = 0
    }
}

public struct PostizPublishResult: Sendable, Codable, Equatable {
    public let dryRun: Bool
    public let replayed: Bool
    public let reservation: PostizReservationRecord?
    public let preview: PostizDryRunPreview?

    public init(
        dryRun: Bool,
        replayed: Bool,
        reservation: PostizReservationRecord?,
        preview: PostizDryRunPreview?
    ) {
        self.dryRun = dryRun
        self.replayed = replayed
        self.reservation = reservation
        self.preview = preview
    }
}

public struct PostizRemotePostSummary: Sendable, Codable, Equatable {
    public let id: String
    public let integrationID: String
    public let content: String
    public let state: String
    public let publishDate: String?
    public let releaseURL: String?

    public init(
        id: String,
        integrationID: String,
        content: String,
        state: String,
        publishDate: String? = nil,
        releaseURL: String? = nil
    ) {
        self.id = id
        self.integrationID = integrationID
        self.content = content
        self.state = state
        self.publishDate = publishDate
        self.releaseURL = releaseURL
    }
}

public struct PostizAnalyticsPoint: Sendable, Codable, Equatable {
    public let total: String
    public let date: String

    public init(total: String, date: String) {
        self.total = total
        self.date = date
    }
}

public struct PostizAnalyticsEntry: Sendable, Codable, Equatable {
    public let label: String
    public let data: [PostizAnalyticsPoint]

    public init(label: String, data: [PostizAnalyticsPoint]) {
        self.label = label
        self.data = data
    }
}

public struct PostizStatusResponse: Sendable, Codable, Equatable {
    public let configured: Bool
    public let reachable: Bool
    public let compatible: Bool
    public let redactedHost: String?
    public let defaultMode: String
    public let allowImmediateMCPPublish: Bool

    public init(
        configured: Bool,
        reachable: Bool,
        compatible: Bool,
        redactedHost: String?,
        defaultMode: String = "draft",
        allowImmediateMCPPublish: Bool = false
    ) {
        self.configured = configured
        self.reachable = reachable
        self.compatible = compatible
        self.redactedHost = redactedHost
        self.defaultMode = defaultMode
        self.allowImmediateMCPPublish = allowImmediateMCPPublish
    }
}

public struct PostizPreparedPublish: Sendable, Equatable {
    public let integrationIDs: [String]
    public let segments: [PostizPostSegment]
    public let canonicalPayloadSHA256: String
    public let idempotencyKey: String
    public let contentFingerprint: String
    public let authorizationDigest: String

    public init(
        integrationIDs: [String],
        segments: [PostizPostSegment],
        canonicalPayloadSHA256: String,
        idempotencyKey: String,
        contentFingerprint: String,
        authorizationDigest: String
    ) {
        self.integrationIDs = integrationIDs
        self.segments = segments
        self.canonicalPayloadSHA256 = canonicalPayloadSHA256
        self.idempotencyKey = idempotencyKey
        self.contentFingerprint = contentFingerprint
        self.authorizationDigest = authorizationDigest
    }
}
