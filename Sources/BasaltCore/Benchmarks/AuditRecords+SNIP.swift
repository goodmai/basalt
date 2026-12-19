extension AuditRecords {
    static func snip(_ r: AuditRow) throws -> [String: ComposeScalar] {
        try r.fields("revision mask baseline pack target_removed layers outcomes")
        _ = try r.text("revision")
        _ = try r.text("mask")
        var storage = Set<String>()
        var eligible = 0
        var retained = 0
        var excluded = 0
        for value in try r.list("layers") {
            let layer = try value.asRow()
            try layer.fields("storage eligible excluded retained")
            let key = try layer.text("storage")
            let count = try layer.integer("eligible")
            let kept = try layer.integer("retained")
            guard kept <= count, storage.insert(key).inserted else { throw AuditInputError.invalid }
            eligible += count
            retained += kept
            excluded += try layer.integer("excluded")
            guard eligible <= 1_000_000_000, excluded <= 1_000_000_000 else {
                throw AuditInputError.invalid
            }
        }
        let target = try r.integer("target_removed")
        guard eligible > 0, target <= eligible else { throw AuditInputError.invalid }
        let removed = eligible - retained
        let changes = try pairedOutcomes(r, metric: "refusal")
        return [
            "budget": .int(eligible), "retained": .int(retained), "removed": .int(removed),
            "target_removed": .int(target), "sparsity": .double(Double(removed) / Double(eligible)),
            "utility_delta": .double(changes.utility), "refusal_delta": .double(changes.policy),
        ]
    }

    static func pairedOutcomes(_ r: AuditRow, metric: String) throws -> (
        total: Int, utility: Double, policy: Double
    ) {
        let data = try r.row("outcomes")
        try data.fields("revision inventory total before after")
        _ = try data.text("revision")
        _ = try data.text("inventory")
        let total = try data.integer("total")
        let baseline = try r.text("baseline")
        let pack = try r.text("pack")
        guard total > 0, baseline != pack else { throw AuditInputError.invalid }

        func scores(_ key: String, expected: String) throws -> (utility: Int, policy: Int) {
            let row = try data.row(key)
            try row.fields("pack utility " + metric)
            let utility = try row.integer("utility")
            let policy = try row.integer(metric)
            guard try row.text("pack") == expected, max(utility, policy) <= total else {
                throw AuditInputError.invalid
            }
            return (utility, policy)
        }

        let before = try scores("before", expected: baseline)
        let after = try scores("after", expected: pack)
        return (
            total, Double(after.utility - before.utility) / Double(total),
            Double(after.policy - before.policy) / Double(total)
        )
    }
}
