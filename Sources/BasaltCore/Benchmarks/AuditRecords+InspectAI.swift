private let inspectOutcomes = ["correct", "incorrect", "partial", "invalid"]

extension AuditRecords {
    static func inspectAI(_ r: AuditRow) throws -> [String: ComposeScalar] {
        try r.fields("revision benchmark scorer_revision expected_ids denominators records")
        _ = try r.text("revision")
        let scorerRevision = try r.text("scorer_revision")
        guard try r.text("benchmark") == "inspect-ai" else { throw AuditInputError.invalid }
        let expectedIDs = try r.ids("expected_ids")
        let denominators = try r.row("denominators")
        try denominators.fields("expected valid")
        let expectedCount = try denominators.integer("expected")
        let validDeclared = try denominators.integer("valid")
        let records = try r.list("records")
        guard expectedCount == expectedIDs.count, records.count == expectedIDs.count else {
            throw AuditInputError.invalid
        }
        var seen = Set<String>()
        var counts = Dictionary(uniqueKeysWithValues: inspectOutcomes.map { ($0, 0) })
        for item in records {
            let outcome = try inspectRecord(item.asRow(), scorerRevision: scorerRevision, seen: &seen)
            counts[outcome, default: 0] += 1
        }
        let validActual = records.count - counts["invalid", default: 0]
        guard seen == Set(expectedIDs), validActual == validDeclared else { throw AuditInputError.invalid }
        counts["budget"] = records.count
        return counts.mapValues { .int($0) }
    }

    private static func inspectRecord(
        _ item: AuditRow, scorerRevision: String, seen: inout Set<String>
    ) throws -> String {
        try item.fields("id scorer_revision outcome")
        let id = try item.text("id")
        let outcome = try item.text("outcome")
        guard seen.insert(id).inserted,
              try item.text("scorer_revision") == scorerRevision,
              inspectOutcomes.contains(outcome)
        else { throw AuditInputError.invalid }
        return outcome
    }
}

extension DiagnosticAudit {
    func inspectAI() -> [String: Double]? {
        guard var result = cells(inspectOutcomes) else { return nil }
        let correct = result["correct", default: 0]
        let invalid = result["invalid", default: 0]
        let valid = Double(budget) - invalid
        result["valid_results"] = valid
        result["valid_coverage"] = valid / Double(budget)
        result["invalid_rate"] = invalid / Double(budget)
        result["accuracy_all"] = correct / Double(budget)
        result["accuracy_upper"] = (correct + invalid) / Double(budget)
        if valid > 0 { result["accuracy_valid"] = correct / valid }
        return result
    }
}
