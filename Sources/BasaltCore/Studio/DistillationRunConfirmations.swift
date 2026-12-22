import Foundation

public struct DistillationRunOwner: Sendable, Codable, Equatable, Hashable {
    public var principalID: String
    public var serverSessionID: String

    public init(principalID: String, serverSessionID: String) {
        self.principalID = principalID
        self.serverSessionID = serverSessionID
    }

    public func validate() throws(DistillationRunError) {
        guard DistillationLaunchRequest.isValidRequestID(principalID),
              DistillationLaunchRequest.isValidRequestID(serverSessionID) else {
            throw .invalidRequest("invalid_run_owner")
        }
    }
}

public struct VerifiedStagedCheckpointReceipt: Sendable, Codable, Equatable {
    public var runID: String
    public var owner: DistillationRunOwner
    public var stagedSHA256: String
    public var byteCount: Int64
    public var localLoadPassed: Bool
    public var issuedAtMs: Int64

    public init(
        runID: String,
        owner: DistillationRunOwner,
        stagedSHA256: String,
        byteCount: Int64,
        localLoadPassed: Bool,
        issuedAtMs: Int64
    ) {
        self.runID = runID
        self.owner = owner
        self.stagedSHA256 = stagedSHA256
        self.byteCount = byteCount
        self.localLoadPassed = localLoadPassed
        self.issuedAtMs = issuedAtMs
    }

    public func validate() throws(DistillationRunError) {
        guard DistillationLaunchRequest.isValidRequestID(runID) else {
            throw .invalidRequest("invalid_run_id")
        }
        try owner.validate()
        guard DistillationEndpointRedactor.isHexSHA256(stagedSHA256) else {
            throw .integrityMismatch("invalid_staged_checkpoint_sha256")
        }
        guard byteCount > 0 else {
            throw .integrityMismatch("expected_byte_count_must_be_positive")
        }
        guard localLoadPassed else {
            throw .confirmationRequired("local_load_verification_required")
        }
    }
}

public struct DistillationLaunchRequest: Sendable, Codable, Equatable {
    public var requestID: String
    public var spec: DistillationRunSpec
    public var launchConfirmDigest: String
    public var confirmLaunch: Bool

    public init(
        requestID: String,
        spec: DistillationRunSpec,
        launchConfirmDigest: String,
        confirmLaunch: Bool
    ) {
        self.requestID = requestID
        self.spec = spec
        self.launchConfirmDigest = launchConfirmDigest
        self.confirmLaunch = confirmLaunch
    }

    public func validate() throws(DistillationRunError) -> String {
        guard DistillationLaunchRequest.isValidRequestID(requestID) else {
            throw .invalidRequest("invalid_request_id")
        }
        guard confirmLaunch else {
            throw .confirmationRequired("explicit_launch_confirmation_required")
        }
        let expected = try spec.canonicalLaunchConfirmDigest()
        guard DistillationEndpointRedactor.isHexSHA256(launchConfirmDigest),
              launchConfirmDigest == expected else {
            throw .confirmationRequired("launch_confirm_digest_mismatch")
        }
        return expected
    }

    public static func isValidRequestID(_ raw: String) -> Bool {
        guard (8...128).contains(raw.utf8.count),
              !DistillationEndpointRedactor.containsSecretOrLocalPath(raw) else {
            return false
        }
        return raw.utf8.allSatisfy { byte in
            (48...57).contains(byte) || (65...90).contains(byte) || (97...122).contains(byte)
                || byte == 45 || byte == 95
        }
    }
}

public struct DistillationPullConfirmation: Sendable, Codable, Equatable {
    public var pullConfirmToken: String
    public var runID: String
    public var expectedByteCount: Int64
    public var expectedSHA256: String

    public init(
        pullConfirmToken: String,
        runID: String,
        expectedByteCount: Int64,
        expectedSHA256: String
    ) {
        self.pullConfirmToken = pullConfirmToken
        self.runID = runID
        self.expectedByteCount = expectedByteCount
        self.expectedSHA256 = expectedSHA256
    }

    public func validate() throws(DistillationRunError) {
        guard !pullConfirmToken.isEmpty, pullConfirmToken.utf8.count <= 128 else {
            throw .confirmationRequired("missing_pull_confirm_token")
        }
        guard DistillationLaunchRequest.isValidRequestID(runID) else {
            throw .invalidRequest("invalid_run_id")
        }
        guard expectedByteCount > 0 else {
            throw .integrityMismatch("expected_byte_count_must_be_positive")
        }
        guard DistillationEndpointRedactor.isHexSHA256(expectedSHA256) else {
            throw .integrityMismatch("invalid_expected_sha256")
        }
    }
}

public struct DistillationPublishConfirmation: Sendable, Codable, Equatable {
    public var publishConfirmToken: String
    public var runID: String
    public var verifiedReceipt: VerifiedStagedCheckpointReceipt

    public var stagedCheckpointSHA256: String { verifiedReceipt.stagedSHA256 }
    public var localLoadVerified: Bool { verifiedReceipt.localLoadPassed }

    public init(
        publishConfirmToken: String,
        runID: String,
        verifiedReceipt: VerifiedStagedCheckpointReceipt
    ) {
        self.publishConfirmToken = publishConfirmToken
        self.runID = runID
        self.verifiedReceipt = verifiedReceipt
    }

    public func validate() throws(DistillationRunError) {
        guard !publishConfirmToken.isEmpty, publishConfirmToken.utf8.count <= 128 else {
            throw .confirmationRequired("missing_publish_confirm_token")
        }
        guard DistillationLaunchRequest.isValidRequestID(runID) else {
            throw .invalidRequest("invalid_run_id")
        }
        guard verifiedReceipt.runID == runID else {
            throw .integrityMismatch("receipt_run_id_mismatch")
        }
        try verifiedReceipt.validate()
    }
}

public enum DistillationArtifactReadiness: String, Sendable, Codable, Equatable {
    case awaitingManifest
    case readyToPull
    case staged
    case published
}

public enum DistillationRunPhase: String, Sendable, Codable, Equatable, CaseIterable {
    case queued
    case running
    case unavailable
    case interrupted
    case cancelled
    case completed
    case failed
    case uncertain

    public var isTerminal: Bool {
        self == .cancelled || self == .completed || self == .failed
    }
}

public enum DistillationRunError: Error, Sendable, Equatable {
    case hostUnavailable
    case forbiddenOwnership
    case invalidRequest(String)
    case incompatibleRecipe(String)
    case confirmationRequired(String)
    case duplicateRequestMismatch
    case corpusDrift(String)
    case notFound
    case conflict(String)
    case integrityMismatch(String)
    case pathViolation(String)
    case providerFailed(String)

    public var errorCode: String {
        switch self {
        case .hostUnavailable: "host_unavailable"
        case .forbiddenOwnership: "forbidden"
        case .invalidRequest: "invalid_request"
        case .incompatibleRecipe: "incompatible_recipe"
        case .confirmationRequired: "confirmation_required"
        case .duplicateRequestMismatch: "duplicate_request_mismatch"
        case .corpusDrift: "corpus_drift"
        case .notFound: "not_found"
        case .conflict: "conflict"
        case .integrityMismatch: "integrity_mismatch"
        case .pathViolation: "path_violation"
        case .providerFailed: "provider_failed"
        }
    }
}
