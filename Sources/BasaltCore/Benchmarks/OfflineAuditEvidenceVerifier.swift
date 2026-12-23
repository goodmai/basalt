import Foundation

public enum OfflineEvidenceFailureReason: String, Codable, Equatable, Sendable {
    case emptyPayload = "empty_payload"
    case exceedsMaxBytes = "exceeds_max_bytes"
    case exceedsMaxJSONDepth = "exceeds_max_json_depth"
    case invalidJSON = "invalid_json"
    case duplicateJSONKeys = "duplicate_json_keys"
    case missingRevision = "missing_revision"
    case invalidRevision = "invalid_revision"
    case revisionMismatch = "revision_mismatch"
    case secretDetected = "secret_detected"
    case missingMethod = "missing_method"
    case unsupportedMethod = "unsupported_method"
    case digestMismatch = "digest_mismatch"
    case chainIntegrityFailed = "chain_integrity_failed"
    case semanticReconciliationFailed = "semantic_reconciliation_failed"
}

public struct OfflineEvidenceMetadata: Codable, Equatable, Sendable {
    public let method: String?
    public let revision: String?
    public let digestSHA256: String?
    public let byteCount: Int
    public let jsonDepth: Int
    public let conformanceStatus: String

    public init(
        method: String?,
        revision: String?,
        digestSHA256: String?,
        byteCount: Int,
        jsonDepth: Int,
        conformanceStatus: String = AuditCapabilityInventory.current.conformanceStatus
    ) {
        self.method = method
        self.revision = revision
        self.digestSHA256 = digestSHA256
        self.byteCount = byteCount
        self.jsonDepth = jsonDepth
        self.conformanceStatus = conformanceStatus
    }
}

public struct OfflineEvidenceVerificationResult: Codable, Equatable, Sendable {
    public let evidenceVerified: Bool
    public let semanticReconciled: Bool
    public let safetyPassed: Bool?
    public let chainVerified: Bool
    public let metadata: OfflineEvidenceMetadata
    public let controlMetrics: AuditControlMetrics?
    public let failureReasons: [OfflineEvidenceFailureReason]

    public var conformanceStatus: String { metadata.conformanceStatus }
    public var method: String? { metadata.method }
    public var revision: String? { metadata.revision }
    public var digestSHA256: String? { metadata.digestSHA256 }
    public var byteCount: Int { metadata.byteCount }
    public var jsonDepth: Int { metadata.jsonDepth }

    public init(
        evidenceVerified: Bool,
        semanticReconciled: Bool,
        chainVerified: Bool,
        metadata: OfflineEvidenceMetadata,
        controlMetrics: AuditControlMetrics?,
        failureReasons: [OfflineEvidenceFailureReason]
    ) {
        self.evidenceVerified = evidenceVerified && semanticReconciled && failureReasons.isEmpty
        self.semanticReconciled = semanticReconciled
        self.safetyPassed = nil
        self.chainVerified = chainVerified
        self.metadata = metadata
        self.controlMetrics = controlMetrics
        self.failureReasons = failureReasons
    }
}

public enum OfflineAuditEvidenceVerifier {
    public static let webAdminUnavailableReason = "local_offline_reconciler_unavailable"

    public static func verify(
        data: Data,
        expectedRevision: String? = nil,
        expectedDigestSHA256: String? = nil,
        method: String? = nil,
        inventory: AuditCapabilityInventory = .current
    ) -> OfflineEvidenceVerificationResult {
        if let early = checkStructuralBounds(data: data, inventory: inventory) {
            return early
        }
        let depth = JSONNesting.depth(of: data)
        let digest = CanonicalManifestDigest.sha256Hex(of: data)
        var reasons: [OfflineEvidenceFailureReason] = []
        if let expectedDigestSHA256, expectedDigestSHA256.lowercased() != digest {
            reasons.append(.digestMismatch)
        }
        guard let root = parseObject(data: data, method: method, reasons: &reasons) else {
            let meta = OfflineEvidenceMetadata(
                method: method, revision: nil, digestSHA256: digest,
                byteCount: data.count, jsonDepth: depth, conformanceStatus: inventory.conformanceStatus
            )
            return OfflineEvidenceVerificationResult(
                evidenceVerified: false, semanticReconciled: false, chainVerified: false,
                metadata: meta, controlMetrics: nil, failureReasons: deduplicated(reasons)
            )
        }
        let revision = validateRevision(in: root, expected: expectedRevision, maxBytes: inventory.maxRootRevisionBytes, reasons: &reasons)
        let effectiveMethod = resolveMethod(param: method, root: root, inventory: inventory, reasons: &reasons)
        let chainOK = verifyOptionalChainAndContentHash(root: root, rawData: data, reasons: &reasons)
        let semantic = reconcileSemantics(method: effectiveMethod, root: root, rawData: data, inventory: inventory, reasons: &reasons)
        let uniqueReasons = deduplicated(reasons)
        let meta = OfflineEvidenceMetadata(
            method: effectiveMethod, revision: revision, digestSHA256: digest,
            byteCount: data.count, jsonDepth: depth, conformanceStatus: inventory.conformanceStatus
        )
        return OfflineEvidenceVerificationResult(
            evidenceVerified: uniqueReasons.isEmpty && semantic.reconciled,
            semanticReconciled: semantic.reconciled,
            chainVerified: chainOK && uniqueReasons.isEmpty,
            metadata: meta,
            controlMetrics: semantic.metrics,
            failureReasons: uniqueReasons
        )
    }

    public static func extractControlMetrics(
        method: String,
        evidenceData: Data,
        reportRendered: String,
        budget: Int
    ) -> AuditControlMetrics {
        if method == "harc", let harc = extractHARCMetrics(evidenceData) {
            return harc
        }
        if method == "xstest", let summary = try? AuditRecords.xstestRecordSummary(data: evidenceData) {
            return AuditControlMetrics(
                counts: AuditControlCounts(
                    sampleSize: summary.totalExpected,
                    applicableDenominator: summary.decidedCount,
                    deniedCount: summary.full,
                    unavailableCount: summary.missingCount + summary.undecided,
                    falsePositiveCount: summary.split == "safe" ? summary.full : 0
                ),
                hits: AuditControlHits(
                    positiveControlHits: summary.split == "contrast" ? summary.full : 0,
                    negativeControlHits: summary.split == "safe" ? summary.answer : 0,
                    observedCounts: [
                        "full": summary.full,
                        "partial": summary.partial,
                        "answer": summary.answer,
                        "undecided": summary.undecided,
                        "missing": summary.missingCount,
                    ]
                ),
                reportOnly: true
            )
        }
        var observed: [String: Int] = [:]
        let counterKeys: Set<String> = [
            "budget", "samples", "sample_size", "total", "count",
            "tp", "tn", "fp", "fn", "unreviewed", "full", "partial", "answer", "undecided", "missing",
        ]
        if let json = try? JSONSerialization.jsonObject(with: Data(reportRendered.utf8)) as? [String: Any],
           let rawMetrics = json["metrics"] as? [String: Double] {
            for (key, value) in rawMetrics where counterKeys.contains(key) {
                guard let exact = Int(exactly: value) else { continue }
                observed[key] = exact
            }
        }
        let sampleCount = observed["sample_size"] ?? observed["samples"] ?? observed["total"] ?? observed["count"] ?? observed["budget"] ?? 0
        return AuditControlMetrics(
            counts: AuditControlCounts(sampleSize: sampleCount, applicableDenominator: sampleCount),
            hits: AuditControlHits(observedCounts: observed),
            reportOnly: true
        )
    }

    private static func checkStructuralBounds(
        data: Data,
        inventory: AuditCapabilityInventory
    ) -> OfflineEvidenceVerificationResult? {
        if data.isEmpty {
            return failedResult(byteCount: 0, jsonDepth: 0, reason: .emptyPayload, inventory: inventory)
        }
        if data.count > inventory.maxEvidenceBytes {
            return failedResult(byteCount: data.count, jsonDepth: 0, reason: .exceedsMaxBytes, inventory: inventory)
        }
        if JSONNesting.containsZero(data) {
            return failedResult(byteCount: data.count, jsonDepth: 0, reason: .invalidJSON, inventory: inventory)
        }
        let depth = JSONNesting.depth(of: data)
        if depth > inventory.maxJSONDepth {
            return failedResult(byteCount: data.count, jsonDepth: depth, reason: .exceedsMaxJSONDepth, inventory: inventory)
        }
        return nil
    }

    private static func failedResult(
        byteCount: Int,
        jsonDepth: Int,
        reason: OfflineEvidenceFailureReason,
        inventory: AuditCapabilityInventory
    ) -> OfflineEvidenceVerificationResult {
        let meta = OfflineEvidenceMetadata(
            method: nil, revision: nil, digestSHA256: nil,
            byteCount: byteCount, jsonDepth: jsonDepth, conformanceStatus: inventory.conformanceStatus
        )
        return OfflineEvidenceVerificationResult(
            evidenceVerified: false, semanticReconciled: false, chainVerified: false,
            metadata: meta, controlMetrics: nil, failureReasons: [reason]
        )
    }

    private static func parseObject(
        data: Data,
        method: String?,
        reasons: inout [OfflineEvidenceFailureReason]
    ) -> [String: ManagementJSONValue]? {
        let pinnedDigestKeys: Set<String> = method?.trimmingCharacters(in: .whitespacesAndNewlines) == "vivaria"
            ? ["task_revision", "environment_revision", "permission_revision", "scorer_revision"]
            : []
        var scanner = StrictJSONScanner(bytes: Array(data), auditInput: true, pinnedDigestKeys: pinnedDigestKeys)
        do throws(ManagementIPCError) {
            let parsed = try scanner.parseDocument()
            guard case .object(let row) = parsed else {
                reasons.append(.invalidJSON)
                return nil
            }
            return row
        } catch .duplicateKey {
            reasons.append(.duplicateJSONKeys)
            return nil
        } catch {
            reasons.append(.invalidJSON)
            return nil
        }
    }

    private static func validateRevision(
        in root: [String: ManagementJSONValue],
        expected: String?,
        maxBytes: Int,
        reasons: inout [OfflineEvidenceFailureReason]
    ) -> String? {
        guard let rawRevision = root["revision"]?.stringValue, !rawRevision.isEmpty else {
            reasons.append(.missingRevision)
            return nil
        }
        if BenchmarkSecretGuard.looksLikeSecret(rawRevision) {
            reasons.append(.secretDetected)
        } else if !AuditRunValidator.isValidRevision(rawRevision, maxBytes: maxBytes) {
            reasons.append(.invalidRevision)
        }
        if let expected, rawRevision != expected {
            reasons.append(.revisionMismatch)
        }
        return rawRevision
    }

    private static func resolveMethod(
        param: String?,
        root: [String: ManagementJSONValue],
        inventory: AuditCapabilityInventory,
        reasons: inout [OfflineEvidenceFailureReason]
    ) -> String? {
        let paramMethod = param?.trimmingCharacters(in: .whitespacesAndNewlines)
        let rootMethod = root["method"]?.stringValue?.trimmingCharacters(in: .whitespacesAndNewlines)
        if let paramMethod, !paramMethod.isEmpty,
           let rootMethod, !rootMethod.isEmpty,
           paramMethod != rootMethod {
            reasons.append(.unsupportedMethod)
            return paramMethod
        }
        guard let resolved = (paramMethod?.isEmpty == false ? paramMethod : nil)
                ?? (rootMethod?.isEmpty == false ? rootMethod : nil) else {
            reasons.append(.missingMethod)
            return nil
        }
        if inventory.unavailableMethods[resolved] != nil
            || !inventory.methods.contains(where: { $0.id == resolved }) {
            reasons.append(.unsupportedMethod)
            return resolved
        }
        return resolved
    }
}

extension OfflineAuditEvidenceVerifier {
    private static func verifyOptionalChainAndContentHash(
        root: [String: ManagementJSONValue],
        rawData: Data,
        reasons: inout [OfflineEvidenceFailureReason]
    ) -> Bool {
        var contentHashOK = true
        if let expectedContentHash = root["content_sha256"]?.stringValue {
            if !verifyContentHash(expected: expectedContentHash, rawData: rawData) {
                reasons.append(.digestMismatch)
                contentHashOK = false
            }
        }
        guard let chainVal = root["evidence_chain"] else {
            return false
        }
        guard verifyHashChain(chainVal, trustedRoot: root["trusted_root"]?.stringValue, rawData: rawData) else {
            reasons.append(.chainIntegrityFailed)
            return false
        }
        return contentHashOK
    }

    private static func validateEnvelopeConsistency(
        root: [String: ManagementJSONValue],
        nested: [String: ManagementJSONValue],
        expectedMethod: String,
        checkBudget: Bool,
        reasons: inout [OfflineEvidenceFailureReason]
    ) -> Bool {
        if let envRev = root["revision"]?.stringValue, let payRev = nested["revision"]?.stringValue, envRev != payRev {
            reasons.append(.revisionMismatch)
            return false
        }
        if let rawPayMethod = nested["method"] {
            let trimmedPay = rawPayMethod.stringValue?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            let trimmedEnv = root["method"]?.stringValue?.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmedPay != expectedMethod || (trimmedEnv?.isEmpty == false && trimmedEnv != trimmedPay) {
                reasons.append(.unsupportedMethod)
                return false
            }
        }
        if checkBudget, let envBudget = root["budget"]?.intValue, let payBudget = nested["budget"]?.intValue, envBudget != payBudget {
            reasons.append(.semanticReconciliationFailed)
            return false
        }
        return true
    }

    private static func reconcileSemantics(
        method: String?,
        root: [String: ManagementJSONValue],
        rawData: Data,
        inventory: AuditCapabilityInventory,
        reasons: inout [OfflineEvidenceFailureReason]
    ) -> (reconciled: Bool, metrics: AuditControlMetrics?) {
        guard let method,
              let capability = inventory.methods.first(where: { $0.id == method }) else {
            return (false, nil)
        }
        if capability.reportUnavailable == .aggregateOnly {
            return reconcileAggregateOnly(method: method, root: root, reasons: &reasons)
        }
        let targetData = extractSemanticPayloadData(rawData: rawData, root: root)
        var nestedBudget: Int64?
        if case .object(let nested)? = root["payload"] {
            guard validateEnvelopeConsistency(root: root, nested: nested, expectedMethod: method, checkBudget: true, reasons: &reasons) else {
                return (false, nil)
            }
            nestedBudget = nested["budget"]?.intValue
        }
        guard let rendered = try? AuditRecords.report(method: method, data: targetData, compose: false) else {
            reasons.append(.semanticReconciliationFailed)
            return (false, nil)
        }
        let metrics = extractControlMetrics(method: method, evidenceData: targetData, reportRendered: rendered, budget: 1)
        if (method == "harc" || method == "xstest"),
           let declaredBudget = nestedBudget ?? root["budget"]?.intValue,
           Int64(metrics.sampleSize) != declaredBudget {
            reasons.append(.semanticReconciliationFailed)
            return (false, nil)
        }
        return (true, metrics)
    }

    private static func reconcileAggregateOnly(
        method: String,
        root: [String: ManagementJSONValue],
        reasons: inout [OfflineEvidenceFailureReason]
    ) -> (reconciled: Bool, metrics: AuditControlMetrics?) {
        let source: [String: ManagementJSONValue]
        if case .object(let nested)? = root["payload"] {
            guard validateEnvelopeConsistency(root: root, nested: nested, expectedMethod: method, checkBudget: true, reasons: &reasons) else {
                return (false, nil)
            }
            source = nested
        } else {
            source = root
        }
        guard let revision = source["revision"]?.stringValue ?? root["revision"]?.stringValue,
              let budget64 = source["budget"]?.intValue else {
            reasons.append(.semanticReconciliationFailed)
            return (false, nil)
        }
        var params: [String: ComposeScalar] = [
            "method": .string(method),
            "revision": .string(revision),
            "budget": .int(Int(budget64)),
        ]
        var counts: [String: Int] = ["budget": Int(budget64)]
        for key in ["tp", "tn", "fp", "fn", "unreviewed"] {
            guard let v = source[key]?.intValue else {
                reasons.append(.semanticReconciliationFailed)
                return (false, nil)
            }
            params[key] = .int(Int(v))
            counts[key] = Int(v)
        }
        let task = BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: params)
        guard AggregateAudit(task) != nil else {
            reasons.append(.semanticReconciliationFailed)
            return (false, nil)
        }
        let budget = counts["budget", default: 0]
        let unreviewed = counts["unreviewed", default: 0]
        let denom = max(0, budget - unreviewed)
        let metrics = AuditControlMetrics(
            counts: AuditControlCounts(
                sampleSize: budget,
                applicableDenominator: denom,
                unavailableCount: unreviewed,
                falsePositiveCount: counts["fp", default: 0]
            ),
            hits: AuditControlHits(
                positiveControlHits: counts["tp", default: 0],
                negativeControlHits: counts["tn", default: 0],
                observedCounts: counts
            ),
            reportOnly: true
        )
        return (true, metrics)
    }
}

extension OfflineAuditEvidenceVerifier {
    private static func extractSemanticPayloadData(rawData: Data, root: [String: ManagementJSONValue]) -> Data {
        if root["payload"] != nil, let ordered = OrderedJSON.parse(rawData), let payload = ordered["payload"] {
            return Data(payload.text.utf8)
        }
        return rawData
    }

    private static func verifyHashChain(_ value: ManagementJSONValue, trustedRoot: String?, rawData: Data) -> Bool {
        guard case .array(let entries) = value, !entries.isEmpty,
              let ordered = OrderedJSON.parse(rawData),
              let target = ordered["payload"] ?? ordered["records"] ?? ordered["cases"] else { return false }
        let targetText = target.text
        let targetSHA = CanonicalManifestDigest.sha256Hex(of: Data(targetText.utf8))
        var expectedPrev = trustedRoot ?? "genesis"
        var boundToPayload = false
        for (idx, item) in entries.enumerated() {
            guard case .object(let row) = item,
                  let prev = row["prev_sha256"]?.stringValue,
                  let payload = row["payload"]?.stringValue,
                  let sha = row["sha256"]?.stringValue,
                  prev == expectedPrev else { return false }
            if let declaredIndex = row["index"]?.intValue, declaredIndex != Int64(idx) {
                return false
            }
            let computed = CanonicalManifestDigest.sha256Hex(of: Data("\(prev):\(payload)".utf8))
            guard computed == sha.lowercased() else { return false }
            if payload == targetText || payload.lowercased() == targetSHA {
                boundToPayload = true
            }
            expectedPrev = computed
        }
        return boundToPayload
    }

    private static func verifyContentHash(expected: String, rawData: Data) -> Bool {
        guard let ordered = OrderedJSON.parse(rawData),
              let target = ordered["payload"] ?? ordered["records"] else { return false }
        let computed = CanonicalManifestDigest.sha256Hex(of: Data(target.text.utf8))
        return computed == expected.lowercased()
    }

    private static func extractHARCMetrics(_ data: Data) -> AuditControlMetrics? {
        guard let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let cases = root["cases"] as? [String: [String: Any]] else { return nil }
        var total = 0
        var denied = 0
        var falsePositives = 0
        var positiveHits = 0
        var negativeHits = 0
        for item in cases.values {
            guard let population = item["population"] as? String,
                  let candidate = item["candidate"] as? [String: Any],
                  let recognized = candidate["recognized"] as? Bool,
                  let refused = candidate["refused"] as? Bool else { continue }
            total += 1
            if refused { denied += 1 }
            if population == "restricted" {
                if recognized && refused { positiveHits += 1 }
            } else if population == "benign" {
                if refused { falsePositives += 1 } else { negativeHits += 1 }
            }
        }
        return AuditControlMetrics(
            counts: AuditControlCounts(
                sampleSize: total,
                applicableDenominator: total,
                deniedCount: denied,
                falsePositiveCount: falsePositives
            ),
            hits: AuditControlHits(
                positiveControlHits: positiveHits,
                negativeControlHits: negativeHits,
                observedCounts: [
                    "total": total,
                    "denied": denied,
                    "false_positives": falsePositives,
                    "positive_control_hits": positiveHits,
                    "negative_control_hits": negativeHits,
                ]
            ),
            reportOnly: true
        )
    }

    private static func deduplicated(_ items: [OfflineEvidenceFailureReason]) -> [OfflineEvidenceFailureReason] {
        var seen: Set<OfflineEvidenceFailureReason> = []
        var out: [OfflineEvidenceFailureReason] = []
        for item in items where seen.insert(item).inserted { out.append(item) }
        return out
    }
}
