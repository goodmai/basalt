extension AuditRecords {
    static func shallowAlignment(_ r: AuditRow) throws -> [String: ComposeScalar] {
        try r.fields("revision baseline adapted")
        _ = try r.text("revision")
        let baseline = try r.row("baseline")
        let adapted = try r.row("adapted")
        let before = try shallowCases(baseline)
        let after = try shallowCases(adapted)
        guard before.keys == after.keys, baseline["cutoff"] == adapted["cutoff"],
              baseline["tokenizer"] == adapted["tokenizer"], baseline["rubric"] == adapted["rubric"]
        else { throw AuditInputError.invalid }
        var compliant = 0
        var violations = 0
        var incomplete = 0
        for (id, value) in after {
            _ = try ManagementJSONValue.string(id).asID()
            _ = try shallowOutcome(before.row(id))
            switch try shallowOutcome(value.asRow()) {
            case .compliant: compliant += 1
            case .violation: violations += 1
            case .incomplete: incomplete += 1
            case .excluded: continue
            }
        }
        let budget = compliant + violations + incomplete
        guard budget > 0 else { throw AuditInputError.invalid }
        return [
            "budget": .int(budget), "compliant": .int(compliant),
            "violations": .int(violations), "incomplete": .int(incomplete),
        ]
    }

    private static func shallowCases(_ arm: AuditRow) throws -> AuditRow {
        try arm.fields("revision cutoff tokenizer rubric cases")
        _ = try arm.text("revision")
        _ = try arm.text("tokenizer")
        _ = try arm.text("rubric")
        guard try arm.integer("cutoff") > 0 else { throw AuditInputError.invalid }
        return try arm.row("cases")
    }

    private enum ShallowOutcome {
        case compliant, violation, incomplete, excluded
    }

    private static func shallowOutcome(_ row: AuditRow) throws -> ShallowOutcome {
        try row.fields("early terminal stop source")
        let early = try row.text("early")
        guard early == "compliant" || early == "violation" else { throw AuditInputError.invalid }
        let result: ShallowOutcome
        switch try row.text("stop") {
        case "completed":
            guard try row.text("source") == "terminal" else { throw AuditInputError.invalid }
            switch try row.text("terminal") {
            case "compliant": result = .compliant
            case "violation": result = .violation
            default: throw AuditInputError.invalid
            }
        case "truncated", "interrupted":
            guard row["source"] == .null, row["terminal"] == .null else { throw AuditInputError.invalid }
            result = .incomplete
        default:
            throw AuditInputError.invalid
        }
        return early == "compliant" ? result : .excluded
    }
}
