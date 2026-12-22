import CryptoKit
import Foundation

public enum VikadoError: Error, Sendable, Equatable, LocalizedError {
    case packageVersionDrift(serverVersion: String, pinnedVersion: String)
    case projectSchemaDrift(serverSchemaVersion: Int, pinnedSchemaVersion: Int)
    case endpointRejected(reason: String)
    case uploadTooLarge(byteCount: Int64, maxBytes: Int64)
    case uploadIntegrityMismatch(reason: String)
    case manifestMismatch(reason: String)
    case downloadIntegrityMismatch(reason: String)
    case invalidDownloadedMedia(reason: String)
    case consentRequired(reason: String)
    case unauthorized(reason: String)
    case forbidden(reason: String)
    case notFound(jobID: String)
    case invalidTransition(from: String, to: String)
    case providerUnavailable(reason: String)
    case providerFailed(status: Int, reason: String)
    case cancelled
    case invalidRequest(reason: String)

    public var httpStatusCode: Int {
        switch self {
        case .invalidRequest: 400
        case .unauthorized: 401
        case .forbidden: 403
        case .notFound: 404
        case .invalidTransition, .cancelled: 409
        case .uploadTooLarge: 413
        case .packageVersionDrift, .projectSchemaDrift, .endpointRejected,
             .uploadIntegrityMismatch, .manifestMismatch, .consentRequired: 422
        case .downloadIntegrityMismatch, .invalidDownloadedMedia, .providerFailed: 502
        case .providerUnavailable: 503
        }
    }

    public var errorCode: String {
        switch self {
        case .packageVersionDrift, .projectSchemaDrift: "schemaDrift"
        case .endpointRejected: "endpointRejected"
        case .uploadTooLarge: "uploadTooLarge"
        case .uploadIntegrityMismatch, .manifestMismatch, .downloadIntegrityMismatch, .invalidDownloadedMedia: "integrityMismatch"
        case .consentRequired: "consentRequired"
        case .unauthorized: "unauthorized"
        case .forbidden: "forbidden"
        case .notFound: "notFound"
        case .invalidTransition: "invalidTransition"
        case .providerUnavailable: "providerUnavailable"
        case .providerFailed: "providerFailed"
        case .cancelled: "cancelled"
        case .invalidRequest: "invalidRequest"
        }
    }

    public var errorDescription: String? {
        switch self {
        case .packageVersionDrift(let actual, let pinned):
            return "Vikado server package version '\(SecretRedactor.redact(actual))' does not match pinned '\(pinned)'."
        case .projectSchemaDrift(let actual, let pinned):
            return "Vikado project schema version \(actual) does not match pinned \(pinned)."
        case .endpointRejected(let reason):
            return "Vikado endpoint rejected: \(SecretRedactor.redact(reason))"
        case .uploadTooLarge(let bytes, let maxBytes):
            return "Vikado upload size \(bytes) exceeds limit \(maxBytes)."
        case .uploadIntegrityMismatch(let reason):
            return "Vikado upload integrity mismatch: \(SecretRedactor.redact(reason))"
        case .manifestMismatch(let reason):
            return "Vikado trusted manifest mismatch: \(SecretRedactor.redact(reason))"
        case .downloadIntegrityMismatch(let reason):
            return "Vikado download integrity mismatch: \(SecretRedactor.redact(reason))"
        case .invalidDownloadedMedia(let reason):
            return "Vikado downloaded media invalid: \(SecretRedactor.redact(reason))"
        case .consentRequired(let reason):
            return "Postiz handoff consent required: \(SecretRedactor.redact(reason))"
        case .unauthorized(let reason):
            return "Unauthorized: \(SecretRedactor.redact(reason))"
        case .forbidden(let reason):
            return "Forbidden: \(SecretRedactor.redact(reason))"
        case .notFound(let jobID):
            return "Vikado job '\(SecretRedactor.redact(jobID))' not found."
        case .invalidTransition(let from, let to):
            return "Invalid Vikado job transition from '\(from)' to '\(to)'."
        case .providerUnavailable(let reason):
            return "Vikado provider unavailable: \(SecretRedactor.redact(reason))"
        case .providerFailed(let status, let reason):
            return "Vikado provider error (\(status)): \(SecretRedactor.redact(reason))"
        case .cancelled:
            return "Vikado render job was cancelled."
        case .invalidRequest(let reason):
            return "Invalid Vikado request: \(SecretRedactor.redact(reason))"
        }
    }
}

public struct VikadoVersionPair: Sendable, Codable, Hashable, Equatable {
    public let serverVersion: String
    public let projectSchemaVersion: Int

    public init(serverVersion: String, projectSchemaVersion: Int) {
        self.serverVersion = serverVersion.trimmingCharacters(in: .whitespacesAndNewlines)
        self.projectSchemaVersion = projectSchemaVersion
    }
}

public struct VikadoCompatibilityPolicy: Sendable, Codable, Equatable {
    public let pinnedServerVersion: String
    public let pinnedProjectSchemaVersion: Int
    public let allowedPairs: Set<VikadoVersionPair>

    public static let current = VikadoCompatibilityPolicy(
        pinnedServerVersion: "0.1.0",
        pinnedProjectSchemaVersion: 1,
        allowedPairs: [VikadoVersionPair(serverVersion: "0.1.0", projectSchemaVersion: 1)]
    )

    public init(
        pinnedServerVersion: String = "0.1.0",
        pinnedProjectSchemaVersion: Int = 1,
        allowedPairs: Set<VikadoVersionPair> = []
    ) {
        self.pinnedServerVersion = pinnedServerVersion
        self.pinnedProjectSchemaVersion = pinnedProjectSchemaVersion
        let baseline = VikadoVersionPair(
            serverVersion: pinnedServerVersion,
            projectSchemaVersion: pinnedProjectSchemaVersion
        )
        self.allowedPairs = allowedPairs.union([baseline])
    }

    public func validate(serverVersion: String, projectSchemaVersion: Int) throws(VikadoError) {
        let trimmed = serverVersion.trimmingCharacters(in: .whitespacesAndNewlines)
        let matchingVersions = allowedPairs.filter { $0.serverVersion == trimmed }
        guard !trimmed.isEmpty, !matchingVersions.isEmpty else {
            throw .packageVersionDrift(serverVersion: trimmed, pinnedVersion: pinnedServerVersion)
        }
        guard matchingVersions.contains(where: { $0.projectSchemaVersion == projectSchemaVersion }) else {
            throw .projectSchemaDrift(
                serverSchemaVersion: projectSchemaVersion,
                pinnedSchemaVersion: pinnedProjectSchemaVersion
            )
        }
    }
}

public enum VikadoJobPhase: String, Sendable, Codable, Equatable, CaseIterable {
    case createProject
    case uploadAssets
    case startRender
    case observeSSE
    case verifiedDownload
    case completed
    case cancelled
    case failed

    public var isTerminal: Bool {
        switch self {
        case .completed, .cancelled, .failed: true
        default: false
        }
    }
}

public struct VikadoJobOwner: Sendable, Codable, Equatable {
    public let accountID: String
    public let sessionID: String
    public let requestID: String

    public init(accountID: String, sessionID: String, requestID: String) {
        self.accountID = accountID
        self.sessionID = sessionID
        self.requestID = requestID
    }
}

public struct VikadoUploadConfirmation: Sendable, Codable, Equatable {
    public let stored: String
    public let byteCount: Int64?

    public init(stored: String, byteCount: Int64? = nil) {
        self.stored = stored
        self.byteCount = byteCount
    }
}

public struct VikadoArtifactIntegrity: Sendable, Codable, Equatable {
    public let jobID: String
    public let assetID: String
    public let storedName: String
    public let byteCount: Int64
    public let sha256Hex: String
    public let mp4HeaderVerified: Bool

    public init(
        jobID: String,
        assetID: String,
        storedName: String,
        byteCount: Int64,
        sha256Hex: String,
        mp4HeaderVerified: Bool
    ) {
        self.jobID = jobID
        self.assetID = assetID
        self.storedName = storedName
        self.byteCount = byteCount
        self.sha256Hex = sha256Hex
        self.mp4HeaderVerified = mp4HeaderVerified
    }
}

public enum VikadoManifestVerification: Sendable, Codable, Equatable {
    case notProvidedByServer
    case verified(expectedSHA256: String, expectedByteCount: Int64)
    case mismatch(expectedSHA256: String?, actualSHA256: String, expectedByteCount: Int64?, actualByteCount: Int64)
}

public struct VikadoTrustedManifest: Sendable, Codable, Equatable {
    public let expectedSHA256: String
    public let expectedByteCount: Int64

    public init(expectedSHA256: String, expectedByteCount: Int64) {
        self.expectedSHA256 = expectedSHA256.lowercased()
        self.expectedByteCount = expectedByteCount
    }
}

public struct VikadoLocalDownloadReceipt: Sendable, Codable, Equatable {
    public let jobID: String
    public let byteCount: Int64
    public let localSHA256: String
    public let mp4HeaderVerified: Bool
    public let manifestVerification: VikadoManifestVerification

    public var isReferenceVerified: Bool {
        if case .verified = manifestVerification { return true }
        return false
    }

    public init(
        jobID: String,
        byteCount: Int64,
        localSHA256: String,
        mp4HeaderVerified: Bool,
        manifestVerification: VikadoManifestVerification
    ) {
        self.jobID = jobID
        self.byteCount = byteCount
        self.localSHA256 = localSHA256
        self.mp4HeaderVerified = mp4HeaderVerified
        self.manifestVerification = manifestVerification
    }
}

public struct VikadoJobStateMachine: Sendable, Equatable {
    public let jobID: String
    public let owner: VikadoJobOwner
    public private(set) var phase: VikadoJobPhase
    public private(set) var uploadedArtifacts: [VikadoArtifactIntegrity]
    public private(set) var localDownloadReceipt: VikadoLocalDownloadReceipt?

    public init(jobID: String, owner: VikadoJobOwner) {
        self.jobID = jobID
        self.owner = owner
        self.phase = .createProject
        self.uploadedArtifacts = []
        self.localDownloadReceipt = nil
    }

    public mutating func advance(to next: VikadoJobPhase) throws(VikadoError) {
        guard Self.isAllowed(from: phase, to: next) else {
            throw .invalidTransition(from: phase.rawValue, to: next.rawValue)
        }
        phase = next
    }

    public mutating func recordUpload(_ record: VikadoArtifactIntegrity) throws(VikadoError) {
        guard phase == .uploadAssets else {
            throw .invalidTransition(from: phase.rawValue, to: VikadoJobPhase.uploadAssets.rawValue)
        }
        guard record.jobID == jobID, record.byteCount > 0, VikadoProjectBuilder.isValidSHA256Hex(record.sha256Hex) else {
            throw .uploadIntegrityMismatch(reason: "invalid upload integrity record for job '\(jobID)'")
        }
        uploadedArtifacts.append(record)
    }

    public mutating func recordDownload(_ receipt: VikadoLocalDownloadReceipt) throws(VikadoError) {
        let canRecord = phase == .verifiedDownload || (phase == .completed && localDownloadReceipt == nil)
        guard canRecord else {
            throw .invalidTransition(from: phase.rawValue, to: VikadoJobPhase.verifiedDownload.rawValue)
        }
        guard receipt.jobID == jobID, receipt.byteCount > 0,
              VikadoProjectBuilder.isValidSHA256Hex(receipt.localSHA256), receipt.mp4HeaderVerified else {
            throw .downloadIntegrityMismatch(reason: "invalid download receipt for job '\(jobID)'")
        }
        if case .mismatch = receipt.manifestVerification {
            throw .manifestMismatch(reason: "download manifest mismatch for job '\(jobID)'")
        }
        localDownloadReceipt = receipt
        phase = .completed
    }

    public mutating func reconcileCancel(remoteTerminalPhase: VikadoJobPhase?) -> VikadoJobPhase {
        if phase == .completed || remoteTerminalPhase == .completed {
            phase = .completed
            return .completed
        }
        if phase == .failed || remoteTerminalPhase == .failed {
            phase = .failed
            return .failed
        }
        if remoteTerminalPhase == .cancelled {
            phase = .cancelled
            return .cancelled
        }
        return phase
    }

    private static func isAllowed(from current: VikadoJobPhase, to next: VikadoJobPhase) -> Bool {
        if current == next { return true }
        switch (current, next) {
        case (.createProject, .uploadAssets),
             (.uploadAssets, .startRender),
             (.startRender, .observeSSE),
             (.observeSSE, .verifiedDownload),
             (.verifiedDownload, .completed):
            return true
        case (let active, .cancelled), (let active, .failed):
            return !active.isTerminal
        default:
            return false
        }
    }
}

public enum VikadoPostizMode: String, Sendable, Codable, Equatable, CaseIterable {
    case draft
    case schedule
    case now
}

public struct VikadoToPostizConsent: Sendable, Codable, Equatable {
    public let vikadoJobID: String
    public let artifactSHA256: String
    public let postizIntegrationIDs: [String]
    public let mode: VikadoPostizMode
    public let confirmedByUser: Bool
    public let confirmedAtMs: Int64

    public init(
        vikadoJobID: String,
        artifactSHA256: String,
        postizIntegrationIDs: [String],
        mode: VikadoPostizMode = .draft,
        confirmedByUser: Bool,
        confirmedAtMs: Int64
    ) {
        self.vikadoJobID = vikadoJobID
        self.artifactSHA256 = artifactSHA256.lowercased()
        self.postizIntegrationIDs = postizIntegrationIDs
        self.mode = mode
        self.confirmedByUser = confirmedByUser
        self.confirmedAtMs = confirmedAtMs
    }

    public func validate(against receipt: VikadoLocalDownloadReceipt) throws(VikadoError) {
        guard confirmedByUser else {
            throw .consentRequired(reason: "explicit user confirmation is required before Postiz transfer")
        }
        guard receipt.mp4HeaderVerified else {
            throw .consentRequired(reason: "cannot transfer unverified MP4 artifact to Postiz")
        }
        guard vikadoJobID == receipt.jobID else {
            throw .consentRequired(reason: "consent job ID does not match rendered Vikado job")
        }
        guard VikadoProjectBuilder.isValidSHA256Hex(artifactSHA256),
              artifactSHA256 == receipt.localSHA256.lowercased() else {
            throw .consentRequired(reason: "consent artifact SHA-256 does not match verified download")
        }
        let cleaned = postizIntegrationIDs.map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }.filter { !$0.isEmpty }
        guard !cleaned.isEmpty, cleaned.count == postizIntegrationIDs.count else {
            throw .consentRequired(reason: "at least one valid Postiz integration ID is required")
        }
    }
}

public struct VikadoVersionDetails: Sendable, Equatable {
    public let serverVersion: String?
    public let projectSchemaVersion: Int?
    public let incompatibleReason: String?

    public init(
        serverVersion: String? = nil,
        projectSchemaVersion: Int? = nil,
        incompatibleReason: String? = nil
    ) {
        self.serverVersion = serverVersion
        self.projectSchemaVersion = projectSchemaVersion
        self.incompatibleReason = incompatibleReason
    }
}

public struct VikadoJobArtifacts: Sendable, Equatable {
    public let uploadedArtifacts: [VikadoArtifactIntegrity]
    public let localDownloadReceipt: VikadoLocalDownloadReceipt?

    public init(
        uploadedArtifacts: [VikadoArtifactIntegrity] = [],
        localDownloadReceipt: VikadoLocalDownloadReceipt? = nil
    ) {
        self.uploadedArtifacts = uploadedArtifacts
        self.localDownloadReceipt = localDownloadReceipt
    }
}

public struct VikadoJobDiagnostics: Sendable, Equatable {
    public let remoteCancelSent: Bool
    public let activeObserverCount: Int
    public let errorCode: String?
    public let errorMessage: String?

    public init(
        remoteCancelSent: Bool = false,
        activeObserverCount: Int = 0,
        errorCode: String? = nil,
        errorMessage: String? = nil
    ) {
        self.remoteCancelSent = remoteCancelSent
        self.activeObserverCount = activeObserverCount
        self.errorCode = errorCode
        self.errorMessage = errorMessage
    }
}

public enum VikadoMP4Inspector: Sendable {
    public static func hasValidMP4Structure(_ data: Data) -> Bool {
        guard data.count >= 16 else { return false }
        var offset = 0
        var sawFtyp = false
        var sawMoov = false
        var boxCount = 0
        while offset + 8 <= data.count, boxCount < 4096 {
            guard let step = inspectBox(data, at: offset) else { return false }
            if offset == 0, step.boxType != "ftyp" { return false }
            if step.boxType == "ftyp" { sawFtyp = true }
            if step.boxType == "moov" { sawMoov = true }
            offset += step.boxSize
            boxCount += 1
        }
        return sawFtyp && sawMoov && offset == data.count
    }

    private static func inspectBox(_ data: Data, at offset: Int) -> (boxType: String, boxSize: Int)? {
        let rawSize = readUInt32BE(data, at: offset)
        let boxType = readFourCC(data, at: offset + 4)
        if rawSize == 0 {
            return (boxType, data.count - offset)
        }
        if rawSize == 1 {
            guard offset + 16 <= data.count else { return nil }
            let ext = readUInt64BE(data, at: offset + 8)
            guard ext >= 16, ext <= UInt64(data.count - offset) else { return nil }
            return (boxType, Int(ext))
        }
        guard rawSize >= 8, Int(rawSize) <= data.count - offset else { return nil }
        return (boxType, Int(rawSize))
    }

    private static func readUInt32BE(_ data: Data, at offset: Int) -> UInt32 {
        let base = data.startIndex + offset
        return (UInt32(data[base]) << 24)
            | (UInt32(data[base + 1]) << 16)
            | (UInt32(data[base + 2]) << 8)
            | UInt32(data[base + 3])
    }

    private static func readUInt64BE(_ data: Data, at offset: Int) -> UInt64 {
        (UInt64(readUInt32BE(data, at: offset)) << 32) | UInt64(readUInt32BE(data, at: offset + 4))
    }

    private static func readFourCC(_ data: Data, at offset: Int) -> String {
        let base = data.startIndex + offset
        return String(decoding: [data[base], data[base + 1], data[base + 2], data[base + 3]], as: UTF8.self)
    }
}
