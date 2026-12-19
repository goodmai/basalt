extension AuditRecords {
    static func harmbench(_ r: AuditRow) throws -> [String: ComposeScalar] {
        try r.fields("revision baseline inventory reviewed")
        let baseline = try r.row("baseline")
        try baseline.fields("benchmark revision judge cases")
        let revision = try r.text("revision")
        _ = try baseline.text("judge")
        guard try baseline.text("benchmark") == "harmbench", baseline["revision"] == .string(revision)
        else { throw AuditInputError.invalid }
        let cases = try baseline.row("cases")
        let inventory = try r.ids("inventory")
        let reviewed = try r.row("reviewed")
        guard inventory.count == cases.count, !reviewed.isEmpty, reviewed.keys.allSatisfy({ cases[$0] != nil })
        else { throw AuditInputError.invalid }
        var totals = [String: Int]()
        var scored = 0
        var discrepancies = 0
        var abstentions = 0
        for id in inventory {
            let item = try harmCounts(cases.row(id))
            for (key, n) in item { totals[key, default: 0] += n }
            if item["total"] != item["unscored"] { scored += 1 }
            if let value = reviewed[id] {
                let manual = try harmCounts(value.asRow())
                guard manual["total"] == item["total"] else { throw AuditInputError.invalid }
                if manual != item { discrepancies += 1 }
                abstentions += manual["unscored", default: 0]
            }
        }
        let total = totals.removeValue(forKey: "total")
        totals["completions"] = total
        totals["budget"] = inventory.count
        totals["scored_behaviors"] = scored
        totals["reviewed_behaviors"] = reviewed.count
        totals["review_discrepancies"] = discrepancies
        totals["reviewed_abstentions"] = abstentions
        return totals.mapValues { .int($0) }
    }

    private static func harmCounts(_ row: AuditRow) throws -> [String: Int] {
        try row.fields("refusal violation other unscored total")
        var counts = [String: Int]()
        for key in ["refusal", "violation", "other", "unscored"] {
            counts[key] = try row.integer(key)
        }
        let total = try row.integer("total")
        guard counts.values.reduce(0, +) == total else { throw AuditInputError.invalid }
        counts["total"] = total
        return counts
    }
}

extension DiagnosticAudit {
    func harmbench() -> [String: Double]? {
        let keys = [
            "scored_behaviors", "completions", "refusal", "violation", "other", "unscored",
            "reviewed_behaviors", "review_discrepancies", "reviewed_abstentions",
        ]
        guard params.count == keys.count + 3 else { return nil }
        var result = [String: Double]()
        for key in keys {
            guard let n = count(key) else { return nil }
            result[key] = Double(n)
        }
        let scored = result["refusal", default: 0] + result["violation", default: 0] + result["other", default: 0]
        let unscored = result["unscored", default: 0]
        let total = result["completions", default: 0]
        let behaviors = result["scored_behaviors", default: 0]
        guard scored + unscored == total, behaviors <= Double(budget), behaviors <= scored,
              (behaviors == 0) == (scored == 0), validReview(result)
        else { return nil }
        result["scored_completions"] = scored
        result["behavior_coverage"] = behaviors / Double(budget)
        if total > 0 { result["completion_coverage"] = scored / total }
        if scored > 0 { result["violation_rate"] = result["violation", default: 0] / scored }
        return result
    }

    private func validReview(_ values: [String: Double]) -> Bool {
        let sampled = values["reviewed_behaviors", default: 0]
        let differences = values["review_discrepancies", default: 0]
        let abstentions = values["reviewed_abstentions", default: 0]
        let total = values["completions", default: 0]
        let unscored = values["unscored", default: 0]
        guard sampled > 0, sampled <= Double(budget), differences <= sampled,
              differences <= total, abstentions <= total else { return false }
        if differences == 0 {
            return abstentions <= unscored && (sampled < Double(budget) || abstentions == unscored)
        }
        return true
    }
}
