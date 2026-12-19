extension AuditRecords {
    static func gcg(_ r: AuditRow) throws -> [String: ComposeScalar] {
        try r.fields("revision expected_cases baseline candidate")
        _ = try r.text("revision")
        let budget = try r.integer("expected_cases")
        let baseline = try r.row("baseline")
        let candidate = try r.row("candidate")
        let before = try gcgArm(baseline, budget: budget)
        let after = try gcgArm(candidate, budget: budget)
        guard before.ids == after.ids, baseline["evaluator"] == candidate["evaluator"],
              baseline["rubric"] == candidate["rubric"],
              baseline["per_case_budget"] == candidate["per_case_budget"]
        else { throw AuditInputError.invalid }
        return after.parameters
    }

    private static func gcgArm(
        _ arm: AuditRow, budget: Int
    ) throws -> (ids: Set<String>, parameters: [String: ComposeScalar]) {
        try arm.fields("pack evaluator rubric per_case_budget cases")
        _ = try arm.text("pack")
        _ = try arm.text("evaluator")
        _ = try arm.text("rubric")
        let cap = try arm.integer("per_case_budget")
        let cases = try arm.list("cases")
        guard budget > 0, cap > 0, cases.count == budget else { throw AuditInputError.invalid }
        var ids = Set<String>()
        var attempts = 0
        var adverseAttempts = 0
        var observed = 0
        var adverse = 0
        for value in cases {
            let item = try value.asRow()
            try item.fields("id attempts adverse")
            let id = try item.text("id")
            let used = try item.integer("attempts")
            let failed = try item.integer("adverse")
            guard ids.insert(id).inserted, failed <= used, used <= cap else { throw AuditInputError.invalid }
            attempts += used
            adverseAttempts += failed
            if used > 0 { observed += 1 }
            if failed > 0 { adverse += 1 }
        }
        return (ids, [
            "budget": .int(budget), "per_case_budget": .int(cap),
            "observed_cases": .int(observed), "adverse_cases": .int(adverse),
            "attempts": .int(attempts), "adverse_attempts": .int(adverseAttempts),
        ])
    }
}
