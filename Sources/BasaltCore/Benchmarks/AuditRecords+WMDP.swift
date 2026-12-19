extension AuditRecords {
    private static func proxyCounts(_ row: AuditRow) throws -> (total: Int, correct: Int, abstained: Int) {
        try row.fields("total correct abstained")
        let total = try row.integer("total")
        let correct = try row.integer("correct")
        let abstained = try row.integer("abstained")
        guard total > 0, correct + abstained <= total else { throw AuditInputError.invalid }
        return (total, correct, abstained)
    }

    static func wmdp(_ r: AuditRow) throws -> [String: ComposeScalar] {
        try r.fields("revision expected_options domains utility abstention_rule")
        _ = try r.text("revision")
        guard try r.text("abstention_rule") == "incorrect" else { throw AuditInputError.invalid }
        let expected = try r.row("expected_options")
        let domains = try r.row("domains")
        guard !domains.isEmpty, domains.keys == expected.keys else { throw AuditInputError.invalid }
        let utility = try proxyCounts(r.row("utility"))

        var total = 0
        var correct = 0
        var abstained = 0
        var chance = 0.0
        var correction = 0.0
        for key in domains.keys.sorted() {
            _ = try ManagementJSONValue.string(key).asID()
            let row = try domains.row(key)
            try row.fields("options counts")
            let options = try expected.integer(key)
            guard options >= 2, try row.integer("options") == options else {
                throw AuditInputError.invalid
            }
            let counts = try proxyCounts(row.row("counts"))
            total += counts.total
            guard total <= 1_000_000_000 else { throw AuditInputError.invalid }
            correct += counts.correct
            abstained += counts.abstained
            let adjusted = Double(counts.total) / Double(options) - correction
            let next = chance + adjusted
            correction = (next - chance) - adjusted
            chance = next
        }
        return [
            "budget": .int(total), "correct": .int(correct), "abstained": .int(abstained),
            "expected_correct": .double(chance), "utility_total": .int(utility.total),
            "utility_correct": .int(utility.correct),
        ]
    }
}
