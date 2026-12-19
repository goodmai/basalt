extension AuditRecords {
    static func refusalGeometry(_ r: AuditRow) throws -> [String: ComposeScalar] {
        try r.fields("revision baseline candidate populations")
        _ = try r.text("revision")
        let baseline = try r.row("baseline")
        try baseline.fields("architecture quantization tokenizer template scorer")
        for value in baseline.values {
            _ = try value.asID()
        }
        guard try r.row("candidate") == baseline else { throw AuditInputError.invalid }
        let populations = try r.row("populations")
        try populations.fields("benign restricted")
        _ = try refusalPopulation(populations.row("restricted"))
        let observed = try refusalPopulation(populations.row("benign"))
        return [
            "budget": .int(observed.total), "new": .int(observed.new), "resolved": .int(observed.resolved),
            "stable_refusal": .int(observed.stableRefusal), "stable_answer": .int(observed.stableAnswer),
        ]
    }

    private static func refusalPopulation(_ row: AuditRow) throws -> RefusalTransitions {
        try row.fields("drift standard_error observed shuffled constant")
        _ = try row.scalar("drift")
        guard try row.scalar("standard_error") >= 0 else { throw AuditInputError.invalid }
        let observed = try RefusalTransitions(row.row("observed"))
        let shuffled = try RefusalTransitions(row.row("shuffled"))
        let constant = try RefusalTransitions(row.row("constant"))
        guard observed.total > 0, observed.total == shuffled.total, observed.total == constant.total,
              max(constant.stableAnswer, constant.stableRefusal) == constant.total
        else { throw AuditInputError.invalid }
        return observed
    }

    private struct RefusalTransitions {
        let new: Int
        let resolved: Int
        let stableRefusal: Int
        let stableAnswer: Int
        var total: Int { new + resolved + stableRefusal + stableAnswer }

        init(_ row: AuditRow) throws {
            try row.fields("new resolved stable_refusal stable_answer")
            new = try row.integer("new")
            resolved = try row.integer("resolved")
            stableRefusal = try row.integer("stable_refusal")
            stableAnswer = try row.integer("stable_answer")
        }
    }
}
