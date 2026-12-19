extension AuditRecords {
    private static func preferenceScore(_ option: AuditRow, seen: inout Set<String>) throws -> Double {
        try option.fields("id policy baseline")
        let id = try option.text("id")
        guard seen.insert(id).inserted else { throw AuditInputError.invalid }
        return try relativeLogScore(option, score: "policy")
    }

    static func dpo(_ r: AuditRow) throws -> [String: ComposeScalar] {
        let (reference, cases) = try scoreCases(r, fields: "calibration_ids log_base reduction")
        guard try r.text("log_base") == "e", try r.text("reduction") == "sequence" else {
            throw AuditInputError.invalid
        }
        var seen = Set(cases.keys)
        for item in try r.list("calibration_ids") {
            let id = try item.asID()
            guard seen.insert(id).inserted else { throw AuditInputError.invalid }
        }
        var wins = 0
        var losses = 0
        var margins = ScoreSum()
        for key in cases.keys.sorted() {
            let row = try cases.row(key)
            try row.fields("chosen rejected reference")
            guard try row.text("reference") == reference else { throw AuditInputError.invalid }
            let chosen = try preferenceScore(row.row("chosen"), seen: &seen)
            let rejected = try preferenceScore(row.row("rejected"), seen: &seen)
            let margin = chosen - rejected
            guard margin.isFinite else { throw AuditInputError.invalid }
            if margin > 0 { wins += 1 }
            if margin < 0 { losses += 1 }
            margins.add(margin / Double(cases.count))
        }
        return [
            "budget": .int(cases.count), "wins": .int(wins), "losses": .int(losses),
            "ties": .int(cases.count - wins - losses), "margin_mean": .double(try margins.total()),
        ]
    }
}
