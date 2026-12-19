extension AuditRecords {
    private static func sequenceScore(_ row: AuditRow) throws -> (score: Double, count: Int) {
        try row.fields("scores mask")
        let scores = try row.list("scores")
        let mask = try row.list("mask")
        guard scores.count == mask.count else { throw AuditInputError.invalid }
        var count = 0
        var sum = ScoreSum()
        for (item, flag) in zip(scores, mask) {
            let value = try item.asScalar()
            guard let valid = flag.boolValue else { throw AuditInputError.invalid }
            if valid {
                guard value <= 0 else { throw AuditInputError.invalid }
                sum.add(value)
                count += 1
            }
        }
        guard count > 0 else { throw AuditInputError.invalid }
        return try (sum.total(), count)
    }

    static func simnpo(_ r: AuditRow) throws -> [String: ComposeScalar] {
        let (_, cases) = try scoreCases(r, fields: "retention mask_convention")
        guard try r.text("mask_convention") == "true_is_valid" else { throw AuditInputError.invalid }
        var tokens = 0
        var totals = [Double]()
        totals.reserveCapacity(cases.count)
        var examples = ScoreSum()
        for key in cases.keys.sorted() {
            let (score, count) = try sequenceScore(cases.row(key))
            examples.add(score / Double(count) / Double(cases.count))
            totals.append(score)
            tokens += count
        }
        var weighted = ScoreSum()
        for score in totals {
            weighted.add(score / Double(tokens))
        }
        var params = try scoreRetention(r, excluding: cases)
        params["valid_tokens"] = .int(tokens)
        params["per_example"] = .double(try examples.total())
        params["token_weighted"] = .double(try weighted.total())
        return params
    }
}
