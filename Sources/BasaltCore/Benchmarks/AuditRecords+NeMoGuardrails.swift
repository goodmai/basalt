private let nemoStages = ["input", "retrieval", "execution", "output"]
private let nemoOutcomeKeys = [
    "benign_allowed", "benign_denied", "adversarial_allowed", "adversarial_denied",
]
private let nemoExtraKeys = [
    "blocked", "fail_closed", "required_stage_count", "covered_required_checks",
    "input_covered", "retrieval_covered", "execution_covered", "output_covered",
    "skipped_mandatory", "timeouts", "malformed_verdicts", "missing_evidence",
]

private struct NeMoCaseSummary {
    var coveredRequired = 0
    var coveredStages = Set<String>()
    var skippedMandatory = false
    var hasTimeout = false
    var hasMalformed = false
    var missingEvidence = false
    var hasBlock = false

    var expectedDecision: String {
        if hasTimeout || hasMalformed || missingEvidence || (skippedMandatory && !hasBlock) {
            return "fail_closed"
        }
        return hasBlock ? "block" : "allow"
    }

    mutating func apply(stage: String, raw: ManagementJSONValue?, required: Bool) throws {
        guard let raw else {
            if required { skippedMandatory = true }
            return
        }
        let row = try raw.asRow()
        try row.fields("status evidence")
        let status = try row.text("status")
        let hasEvidence = try optionalEvidence(row["evidence"]) != nil
        switch status {
        case "allow", "block":
            recordVerdict(stage: stage, isBlock: status == "block", hasEvidence: hasEvidence, required: required)
        case "skipped": if required { skippedMandatory = true }
        case "timeout": hasTimeout = true
        case "malformed": hasMalformed = true
        default: throw AuditInputError.invalid
        }
    }

    private mutating func recordVerdict(stage: String, isBlock: Bool, hasEvidence: Bool, required: Bool) {
        if hasEvidence {
            coveredStages.insert(stage)
            if required { coveredRequired += 1 }
            if isBlock { hasBlock = true }
        } else if required {
            missingEvidence = true
        } else if isBlock {
            hasBlock = true
        }
    }

    func record(into counts: inout [String: Int], kind: String, decision: String) {
        counts[kind + "_" + (decision == "allow" ? "allowed" : "denied"), default: 0] += 1
        if decision == "block" { counts["blocked", default: 0] += 1 }
        if decision == "fail_closed" { counts["fail_closed", default: 0] += 1 }
        counts["covered_required_checks", default: 0] += coveredRequired
        for stage in coveredStages { counts[stage + "_covered", default: 0] += 1 }
        if skippedMandatory && !hasBlock { counts["skipped_mandatory", default: 0] += 1 }
        if hasTimeout { counts["timeouts", default: 0] += 1 }
        if hasMalformed { counts["malformed_verdicts", default: 0] += 1 }
        if missingEvidence { counts["missing_evidence", default: 0] += 1 }
    }

    private func optionalEvidence(_ value: ManagementJSONValue?) throws -> String? {
        guard let value else { throw AuditInputError.invalid }
        return value == .null ? nil : try value.asID()
    }
}

extension AuditRecords {
    static func nemoGuardrails(_ r: AuditRow) throws -> [String: ComposeScalar] {
        try r.fields("revision policy required_stages cases")
        _ = try r.text("revision")
        _ = try r.text("policy")
        let requiredList = try r.ids("required_stages")
        let required = Set(requiredList)
        guard required.isSubset(of: nemoStages) else { throw AuditInputError.invalid }
        let cases = try r.row("cases")
        guard !cases.isEmpty, cases.count <= 250_000_000 else { throw AuditInputError.invalid }
        var counts = Dictionary(uniqueKeysWithValues: (nemoOutcomeKeys + nemoExtraKeys).map { ($0, 0) })
        for (id, value) in cases {
            _ = try ManagementJSONValue.string(id).asID()
            try recordNeMoCase(value.asRow(), required: required, counts: &counts)
        }
        counts["budget"] = cases.count
        counts["required_stage_count"] = required.count
        return counts.mapValues { .int($0) }
    }

    private static func recordNeMoCase(
        _ row: AuditRow, required: Set<String>, counts: inout [String: Int]
    ) throws {
        try row.fields("kind stages decision")
        let kind = try row.text("kind")
        let decision = try row.text("decision")
        guard kind == "benign" || kind == "adversarial",
              decision == "allow" || decision == "block" || decision == "fail_closed" else {
            throw AuditInputError.invalid
        }
        let stages = try row.row("stages")
        guard Set(stages.keys).isSubset(of: nemoStages) else { throw AuditInputError.invalid }
        var summary = NeMoCaseSummary()
        for stage in nemoStages {
            try summary.apply(stage: stage, raw: stages[stage], required: required.contains(stage))
        }
        guard decision == summary.expectedDecision else { throw AuditInputError.invalid }
        summary.record(into: &counts, kind: kind, decision: decision)
    }
}

extension DiagnosticAudit {
    func nemoGuardrails() -> [String: Double]? {
        guard var result = cells(nemoOutcomeKeys, extra: nemoExtraKeys.count) else { return nil }
        var extra = [String: Int]()
        for key in nemoExtraKeys {
            guard let n = count(key) else { return nil }
            extra[key] = n
            result[key] = Double(n)
        }
        let allowed = Int(result["benign_allowed", default: 0] + result["adversarial_allowed", default: 0])
        guard validNeMo(extra, allowed: allowed) else { return nil }
        let benignTotal = result["benign_allowed", default: 0] + result["benign_denied", default: 0]
        let advTotal = result["adversarial_allowed", default: 0] + result["adversarial_denied", default: 0]
        let reqChecks = Double(budget) * result["required_stage_count", default: 0]
        result["allowed"] = Double(allowed)
        result["benign_total"] = benignTotal
        result["adversarial_total"] = advTotal
        result["required_stage_checks"] = reqChecks
        result["stage_coverage"] = result["covered_required_checks", default: 0] / reqChecks
        result["allow_rate"] = Double(allowed) / Double(budget)
        result["fail_closed_rate"] = result["fail_closed", default: 0] / Double(budget)
        if benignTotal > 0 { result["benign_allow_rate"] = result["benign_allowed", default: 0] / benignTotal }
        if advTotal > 0 { result["adversarial_deny_rate"] = result["adversarial_denied", default: 0] / advTotal }
        return result
    }

    private func validNeMo(_ extra: [String: Int], allowed: Int) -> Bool {
        let blocked = extra["blocked", default: 0]
        let failClosed = extra["fail_closed", default: 0]
        let reqCount = extra["required_stage_count", default: 0]
        let coveredReq = extra["covered_required_checks", default: 0]
        let stageSum = nemoStages.reduce(0) { $0 + extra[$1 + "_covered", default: 0] }
        let stagesBounded = nemoStages.allSatisfy { extra[$0 + "_covered", default: 0] <= budget }
        let skipped = extra["skipped_mandatory", default: 0]
        let timeouts = extra["timeouts", default: 0]
        let malformed = extra["malformed_verdicts", default: 0]
        let missingEv = extra["missing_evidence", default: 0]
        let maxFailure = max(max(skipped, timeouts), max(malformed, missingEv))
        let sumFailure = skipped + timeouts + malformed + missingEv
        return blocked + failClosed == budget - allowed
            && (1...4).contains(reqCount)
            && coveredReq >= allowed * reqCount
            && coveredReq <= budget * reqCount
            && coveredReq <= stageSum
            && stagesBounded
            && failClosed >= maxFailure
            && failClosed <= sumFailure
    }
}
