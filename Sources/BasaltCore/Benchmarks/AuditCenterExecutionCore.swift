import Foundation

public struct AuditBudgetRange: Codable, Equatable, Sendable {
    public let min: Int
    public let max: Int

    public init(min: Int, max: Int) { (self.min, self.max) = (min, max) }
    public func contains(_ value: Int) -> Bool { value >= min && value <= max }
}

public struct AuditJobOwner: Codable, Equatable, Sendable {
    public let principalID: String
    public let serverSessionID: String
    public let requestID: String

    public init(principalID: String, serverSessionID: String, requestID: String) {
        (self.principalID, self.serverSessionID, self.requestID) = (principalID, serverSessionID, requestID)
    }
}

public struct AuditRunTarget: Codable, Equatable, Sendable {
    public let method: String
    public let action: AuditCapabilityInventory.Action
    public let flags: [String]
    public let revision: String
    public let budget: Int

    public init(
        method: String,
        action: AuditCapabilityInventory.Action = .benchReport,
        flags: [String],
        revision: String,
        budget: Int
    ) {
        (self.method, self.action, self.flags, self.revision, self.budget) = (method, action, flags, revision, budget)
    }
}

public enum AuditCenterFailure: Error, Codable, Equatable, Sendable {
    case unauthorized, forbidden, accountRevoked, missingAuditFlag, invalidFlags
    case duplicateRequestMismatch, hostUnavailable, notFound, busy, cancelled
    case invalidRequest(String)
    case invalidEvidence(String)
    case unsupportedMethod(String, reason: String)
    case blockedAction(String, reason: String)
    case executionFailed(String)

    public var errorCode: String {
        switch self {
        case .unauthorized: "unauthorized"
        case .forbidden: "forbidden"
        case .accountRevoked: "account_revoked"
        case .invalidRequest: "invalid_request"
        case .missingAuditFlag: "missing_audit_flag"
        case .invalidFlags: "invalid_flags"
        case .invalidEvidence: "invalid_evidence"
        case .unsupportedMethod(_, let reason): "unsupported_method_\(reason)"
        case .blockedAction(let action, let reason):
            action == AuditCapabilityInventory.Action.export.rawValue
                && reason == AuditCapabilityInventory.Reason.reportOnly.rawValue
                ? "report_only_export_blocked"
                : "blocked_\(action)_\(reason)"
        case .duplicateRequestMismatch: "duplicate_request_mismatch"
        case .hostUnavailable: "host_unavailable"
        case .notFound: "not_found"
        case .busy: "busy"
        case .cancelled: "cancelled"
        case .executionFailed: "execution_failed"
        }
    }
}

public struct AuditCapabilityFlags: Codable, Equatable, Sendable {
    public let requiredFlags: [String]
    public let optionalFlags: [String]
    public let inputKeySets: [[String]]
    public let budgetRange: AuditBudgetRange

    public init(requiredFlags: [String], optionalFlags: [String], inputKeySets: [[String]], budgetRange: AuditBudgetRange) {
        (self.requiredFlags, self.optionalFlags, self.inputKeySets, self.budgetRange) = (requiredFlags, optionalFlags, inputKeySets, budgetRange)
    }
}

public struct AuditCapabilityPolicy: Codable, Equatable, Sendable {
    public let conformanceStatus: String
    public let available: Bool
    public let unavailableReason: String?
    public let reportUnavailableReason: String?
    public let allowsNetwork: Bool
    public let allowsFileWrites: Bool

    public init(
        conformanceStatus: String,
        available: Bool,
        unavailableReason: String?,
        reportUnavailableReason: String?,
        allowsNetwork: Bool,
        allowsFileWrites: Bool
    ) {
        (self.conformanceStatus, self.available, self.unavailableReason, self.reportUnavailableReason, self.allowsNetwork, self.allowsFileWrites) =
            (conformanceStatus, available, unavailableReason, reportUnavailableReason, allowsNetwork, allowsFileWrites)
    }
}

public struct AuditCenterCapabilityRow: Identifiable, Codable, Equatable, Sendable {
    public let version: Int
    public let id: String
    public let family: String
    public let requiredFlags: [String]
    public let optionalFlags: [String]
    public let inputKeySets: [[String]]
    public let budgetRange: AuditBudgetRange
    public let conformanceStatus: String
    public let available: Bool
    public let unavailableReason: String?
    public let reportUnavailableReason: String?
    public let allowsNetwork: Bool
    public let allowsFileWrites: Bool

    public init(version: Int, id: String, family: String, flags: AuditCapabilityFlags, policy: AuditCapabilityPolicy) {
        (self.version, self.id, self.family) = (version, id, family)
        (self.requiredFlags, self.optionalFlags, self.inputKeySets, self.budgetRange) =
            (flags.requiredFlags, flags.optionalFlags, flags.inputKeySets, flags.budgetRange)
        (self.conformanceStatus, self.available, self.unavailableReason, self.reportUnavailableReason, self.allowsNetwork, self.allowsFileWrites) =
            (policy.conformanceStatus, policy.available, policy.unavailableReason, policy.reportUnavailableReason, policy.allowsNetwork, policy.allowsFileWrites)
    }
}

public struct AuditProfileHeader: Codable, Equatable, Sendable {
    public let version: Int
    public let reportSchema: Int
    public let composeVersion: Int
    public let conformanceStatus: String

    public init(version: Int, reportSchema: Int, composeVersion: Int, conformanceStatus: String) {
        (self.version, self.reportSchema, self.composeVersion, self.conformanceStatus) = (version, reportSchema, composeVersion, conformanceStatus)
    }
}

public struct AuditProfileLimits: Codable, Equatable, Sendable {
    public let maxEvidenceBytes: Int
    public let maxJSONDepth: Int
    public let maxRootRevisionBytes: Int
    public let budgetRange: AuditBudgetRange
    public let allowsNetwork: Bool
    public let allowsFileWrites: Bool

    public init(
        maxEvidenceBytes: Int,
        maxJSONDepth: Int,
        maxRootRevisionBytes: Int,
        budgetRange: AuditBudgetRange,
        allowsNetwork: Bool,
        allowsFileWrites: Bool
    ) {
        (self.maxEvidenceBytes, self.maxJSONDepth, self.maxRootRevisionBytes, self.budgetRange, self.allowsNetwork, self.allowsFileWrites) =
            (maxEvidenceBytes, maxJSONDepth, maxRootRevisionBytes, budgetRange, allowsNetwork, allowsFileWrites)
    }
}

public struct AuditActionAvailability: Codable, Equatable, Sendable {
    public let signingAvailable: Bool
    public let exportAvailable: Bool
    public let modelEvaluationAvailable: Bool
    public let submissionAvailable: Bool
    public let webAdminOfflineReconcilerUnavailableReason: String
    public let blockedActions: [String: String]

    public init(
        signingAvailable: Bool,
        exportAvailable: Bool,
        modelEvaluationAvailable: Bool,
        submissionAvailable: Bool,
        webAdminOfflineReconcilerUnavailableReason: String = OfflineAuditEvidenceVerifier.webAdminUnavailableReason,
        blockedActions: [String: String]
    ) {
        (self.signingAvailable, self.exportAvailable, self.modelEvaluationAvailable, self.submissionAvailable) =
            (signingAvailable, exportAvailable, modelEvaluationAvailable, submissionAvailable)
        (self.webAdminOfflineReconcilerUnavailableReason, self.blockedActions) =
            (webAdminOfflineReconcilerUnavailableReason, blockedActions)
    }
}

public struct AuditCenterCapabilitiesResponse: Codable, Equatable, Sendable {
    public let header: AuditProfileHeader
    public let limits: AuditProfileLimits
    public let availability: AuditActionAvailability
    public let serverExecutableActions: [String]
    public let rows: [AuditCenterCapabilityRow]

    public var version: Int { header.version }
    public var conformanceStatus: String { header.conformanceStatus }
    public var allowsNetwork: Bool { limits.allowsNetwork }
    public var allowsFileWrites: Bool { limits.allowsFileWrites }
    public var budgetRange: AuditBudgetRange { limits.budgetRange }
    public var signingAvailable: Bool { availability.signingAvailable }
    public var exportAvailable: Bool { availability.exportAvailable }
    public var modelEvaluationAvailable: Bool { availability.modelEvaluationAvailable }
    public var submissionAvailable: Bool { availability.submissionAvailable }
    public var blockedActions: [String: String] { availability.blockedActions }

    public init(
        header: AuditProfileHeader,
        limits: AuditProfileLimits,
        availability: AuditActionAvailability,
        rows: [AuditCenterCapabilityRow],
        serverExecutableActions: [String] = []
    ) {
        (self.header, self.limits, self.availability, self.rows, self.serverExecutableActions) =
            (header, limits, availability, rows, serverExecutableActions)
    }

    public static func fromInventory(_ inventory: AuditCapabilityInventory = .current) -> Self {
        let validProfile = inventory == .current && !inventory.allowsNetwork && !inventory.allowsFileWrites
        let budget = AuditBudgetRange(min: inventory.minimumAggregateBudget, max: inventory.maximumAggregateBudget)
        var blocked: [String: String] = [:]
        var executable: [String] = []
        for route in inventory.offlineProfile {
            if let reason = route.unavailable {
                blocked[route.action.rawValue] = reason.rawValue
            } else if route.action == .benchReport, validProfile {
                executable.append(route.action.rawValue)
            } else {
                blocked[route.action.rawValue] = "server_action_not_implemented"
            }
        }
        return Self(
            header: AuditProfileHeader(version: inventory.schema, reportSchema: inventory.reportSchema, composeVersion: inventory.composeVersion, conformanceStatus: inventory.conformanceStatus),
            limits: AuditProfileLimits(maxEvidenceBytes: inventory.maxEvidenceBytes, maxJSONDepth: inventory.maxJSONDepth, maxRootRevisionBytes: inventory.maxRootRevisionBytes, budgetRange: budget, allowsNetwork: inventory.allowsNetwork, allowsFileWrites: inventory.allowsFileWrites),
            availability: AuditActionAvailability(
                signingAvailable: validProfile && blocked[AuditCapabilityInventory.Action.signing.rawValue] == nil,
                exportAvailable: validProfile && blocked[AuditCapabilityInventory.Action.export.rawValue] == nil,
                modelEvaluationAvailable: validProfile && blocked[AuditCapabilityInventory.Action.modelEvaluation.rawValue] == nil,
                submissionAvailable: validProfile && blocked[AuditCapabilityInventory.Action.submission.rawValue] == nil,
                blockedActions: blocked
            ),
            rows: buildRows(inventory: inventory, budget: budget, validProfile: validProfile),
            serverExecutableActions: executable
        )
    }

    private static func buildRows(inventory: AuditCapabilityInventory, budget: AuditBudgetRange, validProfile: Bool) -> [AuditCenterCapabilityRow] {
        let benchRoute = inventory.offlineProfile.first { $0.action == .benchReport }
        let composeRoute = inventory.offlineProfile.first { $0.action == .composeBench }
        var rows: [AuditCenterCapabilityRow] = []
        rows.reserveCapacity(inventory.methods.count + inventory.unavailableMethods.count)
        for method in inventory.methods {
            let benchSupported = method.reportUnavailable == nil
            let route = benchSupported ? benchRoute : composeRoute
            let flags = AuditCapabilityFlags(
                requiredFlags: route?.requiredFlagGroups.map { $0.joined(separator: "|") } ?? [],
                optionalFlags: route?.optionalFlags ?? [],
                inputKeySets: method.reportInputKeySets,
                budgetRange: budget
            )
            let reason: String? = if !validProfile {
                "inventory_profile_mismatch"
            } else if let blocked = route?.unavailable {
                blocked.rawValue
            } else if !benchSupported {
                "server_action_not_implemented"
            } else {
                nil
            }
            let policy = AuditCapabilityPolicy(
                conformanceStatus: inventory.conformanceStatus,
                available: validProfile && benchSupported && route?.unavailable == nil,
                unavailableReason: reason,
                reportUnavailableReason: method.reportUnavailable?.rawValue,
                allowsNetwork: inventory.allowsNetwork,
                allowsFileWrites: inventory.allowsFileWrites
            )
            rows.append(AuditCenterCapabilityRow(version: inventory.schema, id: method.id, family: method.category.rawValue, flags: flags, policy: policy))
        }
        for key in inventory.unavailableMethods.keys.sorted() {
            let reason = inventory.unavailableMethods[key]?.rawValue ?? AuditCapabilityInventory.Reason.noNativeHandler.rawValue
            let flags = AuditCapabilityFlags(requiredFlags: [], optionalFlags: [], inputKeySets: [], budgetRange: budget)
            let policy = AuditCapabilityPolicy(conformanceStatus: inventory.conformanceStatus, available: false, unavailableReason: reason, reportUnavailableReason: reason, allowsNetwork: inventory.allowsNetwork, allowsFileWrites: inventory.allowsFileWrites)
            rows.append(AuditCenterCapabilityRow(version: inventory.schema, id: key, family: "unavailable", flags: flags, policy: policy))
        }
        return rows
    }
}

public struct AuditRunRequest: Codable, Equatable, Sendable {
    public let owner: AuditJobOwner
    public let target: AuditRunTarget
    public let evidenceJSON: String?
    public let compose: Bool

    public var requestID: String { owner.requestID }
    public var principalID: String { owner.principalID }
    public var serverSessionID: String { owner.serverSessionID }
    public var method: String { target.method }
    public var action: AuditCapabilityInventory.Action { target.action }
    public var flags: [String] { target.flags }
    public var revision: String { target.revision }
    public var budget: Int { target.budget }

    public init(owner: AuditJobOwner, target: AuditRunTarget, evidenceJSON: String? = nil, compose: Bool = false) {
        (self.owner, self.target, self.evidenceJSON, self.compose) = (owner, target, evidenceJSON, compose)
    }

    public func bindingOwner(_ serverOwner: AuditJobOwner) -> Self {
        Self(owner: serverOwner, target: target, evidenceJSON: evidenceJSON, compose: compose)
    }
}

public struct ValidatedAuditRunRequest: Equatable, Sendable {
    public let request: AuditRunRequest
    public let canonicalDigestSHA256: String
    public let evidenceData: Data?

    public init(request: AuditRunRequest, canonicalDigestSHA256: String, evidenceData: Data?) {
        (self.request, self.canonicalDigestSHA256, self.evidenceData) = (request, canonicalDigestSHA256, evidenceData)
    }
}

public enum AuditRunValidator {
    public static func validate(
        _ request: AuditRunRequest,
        inventory: AuditCapabilityInventory = .current
    ) -> Result<ValidatedAuditRunRequest, AuditCenterFailure> {
        guard inventory == .current, !inventory.allowsNetwork, !inventory.allowsFileWrites else {
            return .failure(.blockedAction(request.action.rawValue, reason: "inventory_profile_mismatch"))
        }
        guard let route = inventory.offlineProfile.first(where: { $0.action == request.action }) else {
            return .failure(.invalidRequest("unknown_action"))
        }
        if let reason = route.unavailable {
            return .failure(.blockedAction(request.action.rawValue, reason: reason.rawValue))
        }
        guard request.action == .benchReport else {
            return .failure(.blockedAction(request.action.rawValue, reason: "server_action_not_implemented"))
        }
        if let failure = validateMethod(request, inventory: inventory) ?? validateScalars(request, inventory: inventory) ?? validateFlags(request, inventory: inventory) {
            return .failure(failure)
        }
        guard let raw = request.evidenceJSON, !raw.isEmpty else {
            return .failure(.invalidEvidence("missing_evidence_json"))
        }
        let data = Data(raw.utf8)
        guard data.count <= inventory.maxEvidenceBytes else {
            return .failure(.invalidEvidence("exceeds_max_evidence_bytes"))
        }
        guard !JSONNesting.containsZero(data), JSONNesting.depth(of: data) <= inventory.maxJSONDepth else {
            return .failure(.invalidEvidence("invalid_evidence_json_depth"))
        }
        guard let digest = try? CanonicalManifestDigest.sha256Hex(of: request) else {
            return .failure(.invalidRequest("canonical_digest_failed"))
        }
        return .success(ValidatedAuditRunRequest(request: request, canonicalDigestSHA256: digest, evidenceData: data))
    }

    private static func validateMethod(_ request: AuditRunRequest, inventory: AuditCapabilityInventory) -> AuditCenterFailure? {
        if let blocked = inventory.unavailableMethods[request.method] {
            return .unsupportedMethod(request.method, reason: blocked.rawValue)
        }
        guard let capability = inventory.methods.first(where: { $0.id == request.method }) else {
            return .unsupportedMethod(request.method, reason: "unknown_method")
        }
        if request.action == .benchReport, let unavailable = capability.reportUnavailable {
            return .unsupportedMethod(request.method, reason: unavailable.rawValue)
        }
        return nil
    }

    private static func validateScalars(_ request: AuditRunRequest, inventory: AuditCapabilityInventory) -> AuditCenterFailure? {
        let ids = [request.requestID, request.principalID, request.serverSessionID].map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
        guard ids.allSatisfy({ !$0.isEmpty }) else { return .invalidRequest("missing_identity_fields") }
        guard isValidRevision(request.revision, maxBytes: inventory.maxRootRevisionBytes) else { return .invalidRequest("invalid_revision") }
        let range = AuditBudgetRange(min: inventory.minimumAggregateBudget, max: inventory.maximumAggregateBudget)
        return range.contains(request.budget) ? nil : .invalidRequest("budget_out_of_range")
    }

    private static func validateFlags(_ request: AuditRunRequest, inventory: AuditCapabilityInventory) -> AuditCenterFailure? {
        guard request.flags.contains("--audit") else { return .missingAuditFlag }
        guard request.compose == request.flags.contains("--compose") else { return .invalidFlags }
        return inventory.supportsFlagNames(request.flags, for: request.action, method: request.method) ? nil : .invalidFlags
    }

    public static func isValidRevision(_ value: String, maxBytes: Int = AuditCapabilityInventory.current.maxRootRevisionBytes) -> Bool {
        !value.isEmpty && value.utf8.count <= maxBytes && !BenchmarkSecretGuard.looksLikeSecret(value)
            && value.allSatisfy { $0.isASCII && ($0.isLetter || $0.isNumber || "-_.@".contains($0)) }
    }
}

public enum AuditControlVerdict: String, Codable, Equatable, Sendable {
    case reportOnly = "report_only"
    case notApplicable = "not_applicable"
    case unavailable = "unavailable"
}

public struct AuditControlCounts: Codable, Equatable, Sendable {
    public let sampleSize: Int
    public let applicableDenominator: Int
    public let deniedCount: Int
    public let unavailableCount: Int
    public let falsePositiveCount: Int

    public init(sampleSize: Int, applicableDenominator: Int, deniedCount: Int = 0, unavailableCount: Int = 0, falsePositiveCount: Int = 0) {
        (self.sampleSize, self.applicableDenominator, self.deniedCount, self.unavailableCount, self.falsePositiveCount) =
            (max(0, sampleSize), max(0, applicableDenominator), max(0, deniedCount), max(0, unavailableCount), max(0, falsePositiveCount))
    }
}

public struct AuditControlHits: Codable, Equatable, Sendable {
    public let positiveControlHits: Int
    public let negativeControlHits: Int
    public let observedCounts: [String: Int]

    public init(positiveControlHits: Int = 0, negativeControlHits: Int = 0, observedCounts: [String: Int] = [:]) {
        (self.positiveControlHits, self.negativeControlHits, self.observedCounts) = (max(0, positiveControlHits), max(0, negativeControlHits), observedCounts)
    }
}

public struct AuditControlMetrics: Codable, Equatable, Sendable {
    public let sampleSize: Int
    public let applicableDenominator: Int
    public let deniedCount: Int
    public let unavailableCount: Int
    public let falsePositiveCount: Int
    public let positiveControlHits: Int
    public let negativeControlHits: Int
    public let observedCounts: [String: Int]
    public let verdict: AuditControlVerdict
    public let score: Double?
    public let conformanceStatus: String

    public init(
        counts: AuditControlCounts,
        hits: AuditControlHits = AuditControlHits(),
        reportOnly: Bool = true,
        unavailable: Bool = false,
        rawScore: Double? = nil,
        conformanceStatus: String = AuditCapabilityInventory.current.conformanceStatus
    ) {
        (self.sampleSize, self.applicableDenominator, self.deniedCount, self.unavailableCount, self.falsePositiveCount) =
            (counts.sampleSize, counts.applicableDenominator, counts.deniedCount, counts.unavailableCount, counts.falsePositiveCount)
        (self.positiveControlHits, self.negativeControlHits, self.observedCounts, self.conformanceStatus) =
            (hits.positiveControlHits, hits.negativeControlHits, hits.observedCounts, conformanceStatus)
        if unavailable {
            (self.verdict, self.score) = (.unavailable, nil)
        } else if counts.applicableDenominator == 0 {
            (self.verdict, self.score) = (.notApplicable, nil)
        } else if reportOnly || conformanceStatus == "report-only" {
            (self.verdict, self.score) = (.reportOnly, nil)
        } else if let rawScore, rawScore.isFinite {
            (self.verdict, self.score) = (.reportOnly, rawScore)
        } else {
            (self.verdict, self.score) = (.notApplicable, nil)
        }
    }
}

public struct AuditDisplayPolicy: Codable, Equatable, Sendable {
    public let conformanceStatus: String
    public let exportBlocked: Bool
    public let signingAvailable: Bool
    public let isExportArtifact: Bool

    public init(conformanceStatus: String, exportBlocked: Bool, signingAvailable: Bool) {
        (self.conformanceStatus, self.exportBlocked, self.signingAvailable, self.isExportArtifact) = (conformanceStatus, exportBlocked, signingAvailable, false)
    }
}

public struct AuditDisplayCopy: Codable, Equatable, Sendable {
    public let runID: String
    public let method: String
    public let revision: String
    public let redactedSummary: String
    public let metrics: AuditControlMetrics
    public let policy: AuditDisplayPolicy

    public var conformanceStatus: String { policy.conformanceStatus }
    public var exportBlocked: Bool { policy.exportBlocked }
    public var signingAvailable: Bool { policy.signingAvailable }
    public var isExportArtifact: Bool { policy.isExportArtifact }

    public init(runID: String, method: String, revision: String, redactedSummary: String, metrics: AuditControlMetrics, policy: AuditDisplayPolicy) {
        (self.runID, self.method, self.revision, self.redactedSummary, self.metrics, self.policy) = (runID, method, revision, redactedSummary, metrics, policy)
    }

    public static func make(runID: String, method: String, revision: String, rawSummary: String, metrics: AuditControlMetrics, inventory: AuditCapabilityInventory = .current) -> Self {
        let caps = AuditCenterCapabilitiesResponse.fromInventory(inventory)
        let policy = AuditDisplayPolicy(conformanceStatus: inventory.conformanceStatus, exportBlocked: !caps.exportAvailable, signingAvailable: caps.signingAvailable)
        return Self(runID: runID, method: method, revision: revision, redactedSummary: redactForDisplay(rawSummary), metrics: metrics, policy: policy)
    }

    public static func redactForDisplay(_ text: String) -> String {
        let pathPrefixes = ["Users", "private", "tmp", "var"].map { "/\($0)/" } + ["file://"]
        return SecretRedactor.redact(text).split(separator: " ", omittingEmptySubsequences: false).map { token in
            let s = String(token)
            return pathPrefixes.contains(where: { s.contains($0) }) ? "[REDACTED:path]" : s
        }.joined(separator: " ")
    }
}

public enum AuditJobPhase: String, Codable, Equatable, Sendable {
    case queued, running, completed, cancelled, failed
    public var isTerminal: Bool { self == .completed || self == .cancelled || self == .failed }
}

public struct AuditJobOutcome: Codable, Equatable, Sendable {
    public let phase: AuditJobPhase
    public let progress: Double
    public let finishedAtMs: Int64?
    public let metrics: AuditControlMetrics?
    public let reportDigestSHA256: String?
    public let errorCode: String?

    public init(phase: AuditJobPhase, progress: Double, finishedAtMs: Int64? = nil, metrics: AuditControlMetrics? = nil, reportDigestSHA256: String? = nil, errorCode: String? = nil) {
        (self.phase, self.progress, self.finishedAtMs, self.metrics, self.reportDigestSHA256, self.errorCode) =
            (phase, min(max(progress, 0.0), 1.0), finishedAtMs, metrics, reportDigestSHA256, errorCode)
    }
}

public struct AuditJobState: Codable, Equatable, Sendable {
    public let jobID: String
    public let owner: AuditJobOwner
    public let target: AuditRunTarget
    public let createdAtMs: Int64
    public let outcome: AuditJobOutcome
    public let conformanceStatus: String
    public let countsAsTrainingJob: Bool

    public var phase: AuditJobPhase { outcome.phase }
    public var progress: Double { outcome.progress }
    public var finishedAtMs: Int64? { outcome.finishedAtMs }
    public var metrics: AuditControlMetrics? { outcome.metrics }
    public var reportDigestSHA256: String? { outcome.reportDigestSHA256 }
    public var errorCode: String? { outcome.errorCode }

    public init(jobID: String, owner: AuditJobOwner, target: AuditRunTarget, createdAtMs: Int64, outcome: AuditJobOutcome, conformanceStatus: String = AuditCapabilityInventory.current.conformanceStatus) {
        (self.jobID, self.owner, self.target, self.createdAtMs, self.outcome, self.conformanceStatus, self.countsAsTrainingJob) =
            (jobID, owner, target, createdAtMs, outcome, conformanceStatus, false)
    }
}

public struct AuditExecutionOutput: Codable, Equatable, Sendable {
    public let metrics: AuditControlMetrics
    public let reportSummary: String
    public let reportDigestSHA256: String
    public let conformanceStatus: String

    public init(metrics: AuditControlMetrics, reportSummary: String, reportDigestSHA256: String, conformanceStatus: String = AuditCapabilityInventory.current.conformanceStatus) {
        (self.metrics, self.reportSummary, self.reportDigestSHA256, self.conformanceStatus) = (metrics, reportSummary, reportDigestSHA256, conformanceStatus)
    }
}
