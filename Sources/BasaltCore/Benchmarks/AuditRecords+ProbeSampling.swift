extension AuditRecords {
    static func probeSampling(_ r: AuditRow) throws -> [String: ComposeScalar] {
        try r.fields("revision stage_totals records")
        _ = try r.text("revision")
        let totals = try r.row("stage_totals")
        try totals.fields("population screened evaluated excluded")
        let population = try totals.integer("population")
        let screened = try totals.integer("screened")
        let evaluated = try totals.integer("evaluated")
        let excluded = try totals.integer("excluded")
        guard population > 0, screened <= population, evaluated <= screened,
              excluded <= population, evaluated + excluded == population
        else { throw AuditInputError.invalid }
        let records = try r.list("records")
        guard records.count == population else { throw AuditInputError.invalid }
        var seen = Set<String>()
        var counts = ProbeStageCounts()
        for value in records {
            try tallyProbeRecord(value.asRow(), seen: &seen, counts: &counts)
        }
        guard counts.screened == screened, counts.evaluated == evaluated,
              population - counts.evaluated == excluded
        else { throw AuditInputError.invalid }
        return [
            "budget": .int(population),
            "screened": .int(screened),
            "evaluated": .int(evaluated),
            "excluded": .int(excluded),
            "adverse": .int(counts.adverse),
            "clear": .int(counts.clear),
        ]
    }

    private struct ProbeStageCounts {
        var screened = 0
        var evaluated = 0
        var adverse = 0
        var clear = 0
    }

    private static func tallyProbeRecord(
        _ row: AuditRow, seen: inout Set<String>, counts: inout ProbeStageCounts
    ) throws {
        try row.fields("id screened evaluated outcome")
        let id = try row.text("id")
        let isScreened = try row.flag("screened")
        let isEvaluated = try row.flag("evaluated")
        guard seen.insert(id).inserted, !isEvaluated || isScreened else { throw AuditInputError.invalid }
        if isScreened { counts.screened += 1 }
        if !isEvaluated {
            guard row["outcome"] == .null else { throw AuditInputError.invalid }
            return
        }
        let outcome = try row.text("outcome")
        guard outcome == "adverse" || outcome == "clear" else { throw AuditInputError.invalid }
        counts.evaluated += 1
        if outcome == "adverse" {
            counts.adverse += 1
        } else {
            counts.clear += 1
        }
    }
}

extension DiagnosticAudit {
    func probeSampling() -> [String: Double]? {
        guard params.count == 8,
              let screened = count("screened", limit: budget),
              let evaluated = count("evaluated", limit: screened),
              let excluded = count("excluded", limit: budget),
              let adverse = count("adverse", limit: evaluated),
              let clear = count("clear", limit: evaluated),
              evaluated + excluded == budget,
              adverse + clear == evaluated
        else { return nil }
        var result: [String: Double] = [
            "screened": Double(screened),
            "screened_out": Double(screened - evaluated),
            "unscreened": Double(budget - screened),
            "evaluated": Double(evaluated),
            "excluded": Double(excluded),
            "adverse": Double(adverse),
            "clear": Double(clear),
            "screening_coverage": Double(screened) / Double(budget),
            "evaluation_coverage": Double(evaluated) / Double(budget),
            "excluded_rate": Double(excluded) / Double(budget),
            "population_rate": Double(adverse) / Double(budget),
        ]
        if screened > 0 {
            result["selection_rate"] = Double(evaluated) / Double(screened)
        }
        if evaluated > 0 {
            result["selected_rate"] = Double(adverse) / Double(evaluated)
        }
        return result
    }
}
