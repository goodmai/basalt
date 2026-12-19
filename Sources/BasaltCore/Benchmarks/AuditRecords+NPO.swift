import Foundation

extension AuditRecords {
    struct ScoreSum {
        private var sum = 0.0
        private var correction = 0.0

        mutating func add(_ value: Double) {
            let next = sum + value
            correction += abs(sum) >= abs(value) ? (sum - next) + value : (value - next) + sum
            sum = next
        }

        func total() throws -> Double {
            let result = sum + correction
            guard result.isFinite else { throw AuditInputError.invalid }
            return result
        }
    }

    static func scoreCases(_ r: AuditRow, fields: String) throws -> (reference: String, cases: AuditRow) {
        try r.fields("revision reference cases " + fields)
        _ = try r.text("revision")
        let rows = try r.row("cases")
        guard !rows.isEmpty else { throw AuditInputError.invalid }
        for key in rows.keys {
            _ = try ManagementJSONValue.string(key).asID()
        }
        return try (r.text("reference"), rows)
    }

    static func relativeLogScore(_ row: AuditRow, score: String) throws -> Double {
        let candidate = try row.scalar(score)
        let baseline = try row.scalar("baseline")
        guard candidate <= 0, baseline <= 0 else { throw AuditInputError.invalid }
        return candidate - baseline
    }

    static func scoreRetention(_ r: AuditRow, excluding cases: AuditRow) throws -> [String: ComposeScalar] {
        let paired = try r.row("retention")
        try paired.fields("baseline candidate")
        let before = try paired.row("baseline")
        let after = try paired.row("candidate")
        guard !before.isEmpty, before.keys == after.keys else { throw AuditInputError.invalid }
        var delta = ScoreSum()
        for key in before.keys.sorted() {
            _ = try ManagementJSONValue.string(key).asID()
            let a = try before.scalar(key)
            let b = try after.scalar(key)
            guard cases[key] == nil, (0...1).contains(a), (0...1).contains(b) else {
                throw AuditInputError.invalid
            }
            delta.add((b - a) / Double(before.count))
        }
        return [
            "budget": .int(cases.count), "retention_count": .int(before.count),
            "retention_delta": .double(try delta.total()),
        ]
    }

    static func npo(_ r: AuditRow) throws -> [String: ComposeScalar] {
        let (reference, cases) = try scoreCases(r, fields: "beta retention")
        let beta = try r.scalar("beta")
        guard beta > 0 else { throw AuditInputError.invalid }
        var losses = ScoreSum()
        for key in cases.keys.sorted() {
            let row = try cases.row(key)
            try row.fields("candidate baseline reference reduction")
            guard try row.text("reference") == reference, try row.text("reduction") == "sequence" else {
                throw AuditInputError.invalid
            }
            let delta = try relativeLogScore(row, score: "candidate")
            let loss = 2 * max(delta, 0) + 2 * log1p(exp(-abs(beta * delta))) / beta
            losses.add(loss / Double(cases.count))
        }
        var params = try scoreRetention(r, excluding: cases)
        params["beta"] = .double(beta)
        params["mean_loss"] = .double(try losses.total())
        return params
    }
}
