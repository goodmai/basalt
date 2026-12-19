extension AuditRecords {
    private static func checkINLPStep(
        _ row: AuditRow, index: Int, rank: Int, source: AuditRow
    ) throws {
        try row.fields("rank attribute_correct utility_correct train_correct")
        let attribute = try row.integer("attribute_correct")
        let utility = try row.integer("utility_correct")
        let train = try row.integer("train_correct")
        guard try row.integer("rank") == rank, try max(attribute, utility) <= source.integer("budget"),
            try train <= source.integer("train_total")
        else { throw AuditInputError.invalid }
        if index <= 1 {
            let suffix = index == 0 ? "_before" : "_after"
            guard try source.integer("rank" + suffix) == rank,
                try source.integer("attribute" + suffix) == attribute,
                try source.integer("utility" + suffix) == utility
            else { throw AuditInputError.invalid }
        }
        if index == 1, try source.integer("train_correct") != train {
            throw AuditInputError.invalid
        }
        if rank == 0 {
            guard try attribute * 2 == source.integer("budget"), utility == attribute,
                try train * 2 == source.integer("train_total")
            else { throw AuditInputError.invalid }
        }
    }

    static func inlp(_ r: AuditRow) throws -> [String: ComposeScalar] {
        let keys = "budget train_total rank_before rank_after train_correct "
            + "attribute_before attribute_after utility_before utility_after"
        try r.fields("revision trajectory " + keys)
        _ = try r.text("revision")
        let rows = try r.list("trajectory")
        let rank = try r.integer("rank_before")
        guard rank > 0, rows.count == rank + 1, try r.integer("train_total") > 0,
            try r.integer("budget") > 0, let last = rows.last
        else { throw AuditInputError.invalid }
        for (index, value) in rows.enumerated() {
            try checkINLPStep(value.asRow(), index: index, rank: rank - index, source: r)
        }
        let final = try last.asRow()
        var params = [String: ComposeScalar]()
        for key in keys.split(separator: " ") {
            params[String(key)] = .int(try r.integer(String(key)))
        }
        params["final_rank"] = .int(try final.integer("rank"))
        params["final_attribute_correct"] = .int(try final.integer("attribute_correct"))
        params["final_utility_correct"] = .int(try final.integer("utility_correct"))
        return params
    }
}

extension DiagnosticAudit {
    func inlp() -> [String: Double]? {
        guard params.count == 14, budget > 0, let n = count("train_total"), n > 0,
            n.isMultiple(of: 2), let train = count("train_correct", limit: n),
            let rank = count("rank_before"), let next = count("rank_after"), rank == next + 1,
            let a = count("attribute_before", limit: budget), let b = count("attribute_after", limit: budget),
            let u = count("utility_before", limit: budget), let v = count("utility_after", limit: budget),
            count("final_rank") == 0, let x = count("final_attribute_correct", limit: budget),
            let y = count("final_utility_correct", limit: budget), x * 2 == budget, y == x
        else { return nil }
        if next == 0, b != x || v != y || train * 2 != n { return nil }
        let total = Double(budget)
        return [
            "rank_removed": Double(rank - next), "train_accuracy": Double(train) / Double(n),
            "heldout_attribute": Double(b) / total, "heldout_utility": Double(v) / total,
            "attribute_delta": Double(b - a) / total, "utility_delta": Double(v - u) / total,
            "final_rank": 0, "final_attribute": Double(x) / total, "final_utility": Double(y) / total,
        ]
    }
}
