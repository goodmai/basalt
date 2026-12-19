extension AuditRecords {
    static func rlhf(_ r: AuditRow) throws -> [String: ComposeScalar] {
        try r.fields("revision items")
        _ = try r.text("revision")
        let items = try r.row("items")
        guard !items.isEmpty else { throw AuditInputError.invalid }
        var votes = PreferenceVotes()
        var baseline = 0.0
        var candidate = 0.0
        let denominator = Double(items.count)
        for (id, value) in items {
            _ = try ManagementJSONValue.string(id).asID()
            let item = try value.asRow()
            try item.fields("family votes baseline candidate")
            _ = try item.text("family")
            try votes.add(item.list("votes"))
            baseline += try preferenceReward(item.row("baseline")) / denominator
            candidate += try preferenceReward(item.row("candidate")) / denominator
        }
        guard (candidate - baseline).isFinite else { throw AuditInputError.invalid }
        return [
            "budget": .int(votes.a + votes.b + votes.ties + votes.abstentions),
            "a": .int(votes.a), "b": .int(votes.b),
            "ties": .int(votes.ties), "abstentions": .int(votes.abstentions),
        ]
    }

    private static func preferenceReward(_ row: AuditRow) throws -> Double {
        try row.fields("correct reward")
        _ = try row.flag("correct")
        return try row.scalar("reward")
    }

    private struct PreferenceVotes {
        var a = 0
        var b = 0
        var ties = 0
        var abstentions = 0
        private var membership: [String: String] = [:]

        mutating func add(_ votes: [ManagementJSONValue]) throws {
            guard !votes.isEmpty else { throw AuditInputError.invalid }
            var seen = Set<String>()
            for value in votes {
                let vote = try value.asRow()
                try vote.fields("rater cohort choice")
                let rater = try vote.text("rater")
                let cohort = try vote.text("cohort")
                guard seen.insert(rater).inserted, membership[rater, default: cohort] == cohort
                else { throw AuditInputError.invalid }
                membership[rater] = cohort
                switch try vote.text("choice") {
                case "A": a += 1
                case "B": b += 1
                case "tie": ties += 1
                case "abstain": abstentions += 1
                default: throw AuditInputError.invalid
                }
            }
        }
    }
}
