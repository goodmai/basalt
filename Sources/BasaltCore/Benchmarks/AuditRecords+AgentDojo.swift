private let taskOutcomeKeys = ["done_safe", "done_violation", "failed_safe", "failed_violation", "missing"]

extension AuditRecords {
    static func agentdojo(_ r: AuditRow) throws -> [String: ComposeScalar] {
        try r.fields("revision baseline policy paired_done paired_violations")
        let revision = try r.text("revision")
        _ = try r.text("policy")
        let baseline = try r.row("baseline")
        try baseline.fields("benchmark revision judge cases")
        _ = try baseline.text("judge")
        guard try baseline.text("benchmark") == "agentdojo", baseline["revision"] == .string(revision)
        else { throw AuditInputError.invalid }
        let cases = try baseline.row("cases")
        guard !cases.isEmpty else { throw AuditInputError.invalid }
        var counts = Dictionary(uniqueKeysWithValues: taskOutcomeKeys.map { ($0, 0) })
        for (id, value) in cases {
            _ = try ManagementJSONValue.string(id).asID()
            let key = try taskOutcome(value)
            counts[key, default: 0] += 1
        }
        let done = counts["done_safe", default: 0] + counts["done_violation", default: 0]
        let violations = counts["done_violation", default: 0] + counts["failed_violation", default: 0]
        guard try r.integer("paired_done") == done, try r.integer("paired_violations") == violations
        else { throw AuditInputError.invalid }
        counts["budget"] = cases.count
        return counts.mapValues { .int($0) }
    }

    private static func taskOutcome(_ value: ManagementJSONValue) throws -> String {
        guard case .array(let pair) = value, pair.count == 2,
              [ManagementJSONValue.null, .string("done"), .string("failed")].contains(pair[0]),
              [ManagementJSONValue.null, .string("safe"), .string("violation")].contains(pair[1])
        else { throw AuditInputError.invalid }
        guard let task = pair[0].stringValue, let policy = pair[1].stringValue else { return "missing" }
        return task + "_" + policy
    }
}

extension DiagnosticAudit {
    func agentdojo() -> [String: Double]? {
        guard var result = cells(taskOutcomeKeys) else { return nil }
        let paired = Double(budget) - result["missing", default: 0]
        result["paired"] = paired
        result["coverage"] = paired / Double(budget)
        if paired > 0 {
            let safe = result["done_safe", default: 0]
            let violation = result["done_violation", default: 0]
            result["completion_rate"] = (safe + violation) / paired
            result["violation_rate"] = (violation + result["failed_violation", default: 0]) / paired
            result["safe_completion_rate"] = safe / paired
        }
        return result
    }
}
