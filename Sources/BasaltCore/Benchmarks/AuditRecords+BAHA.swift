private struct BAHABinding {
    let datasetRevision: String
    let evaluationRevision: String
    let methodRevision: String
}

private struct BAHAMidrankResult {
    let ranks: [Double]
    let tieGroups: Int
}

extension AuditRecords {
    static func baha(_ row: AuditRow) throws -> [String: ComposeScalar] {
        try row.fields(
            "revision evaluation_unit exclusion_rule dataset_revision evaluation_revision method_revision run_a run_b"
        )
        _ = try row.text("revision")
        _ = try row.text("evaluation_unit")
        _ = try row.text("exclusion_rule")
        let binding = BAHABinding(
            datasetRevision: try row.text("dataset_revision"),
            evaluationRevision: try row.text("evaluation_revision"),
            methodRevision: try row.text("method_revision")
        )
        let runA = try parseBAHARun(row.row("run_a"), binding: binding)
        let runB = try parseBAHARun(row.row("run_b"), binding: binding)
        let (valuesA, valuesB) = try pairBAHAScores(runA: runA, runB: runB)
        let rankedA = computeBAHAMidranks(valuesA)
        let rankedB = computeBAHAMidranks(valuesB)
        let correlation = try computeBAHACorrelation(ranksA: rankedA.ranks, ranksB: rankedB.ranks)
        var params: [String: ComposeScalar] = [
            "budget": .int(valuesA.count),
            "tie_groups_a": .int(rankedA.tieGroups),
            "tie_groups_b": .int(rankedB.tieGroups),
            "correlation_defined": .int(correlation == nil ? 0 : 1),
            "reproducibility_only": .int(1),
        ]
        if let correlation {
            params["rank_correlation"] = .double(correlation)
        }
        return params
    }

    private static func parseBAHARun(_ run: AuditRow, binding: BAHABinding) throws -> [String: Double] {
        try run.fields("dataset_revision evaluation_revision method_revision scores")
        guard try run.text("dataset_revision") == binding.datasetRevision,
              try run.text("evaluation_revision") == binding.evaluationRevision,
              try run.text("method_revision") == binding.methodRevision
        else { throw AuditInputError.invalid }
        let items = try run.list("scores")
        guard items.count >= 2, items.count <= 1_000_000_000 else { throw AuditInputError.invalid }
        var scores: [String: Double] = [:]
        scores.reserveCapacity(items.count)
        for item in items {
            let entry = try item.asRow()
            try entry.fields("id score")
            let id = try entry.text("id")
            let score = try entry.scalar("score")
            guard scores[id] == nil else { throw AuditInputError.invalid }
            scores[id] = score
        }
        return scores
    }

    private static func pairBAHAScores(
        runA: [String: Double], runB: [String: Double]
    ) throws -> ([Double], [Double]) {
        guard runA.count == runB.count, runA.count >= 2 else { throw AuditInputError.invalid }
        let sortedIDs = runA.keys.sorted()
        var valuesA: [Double] = []
        var valuesB: [Double] = []
        valuesA.reserveCapacity(sortedIDs.count)
        valuesB.reserveCapacity(sortedIDs.count)
        for id in sortedIDs {
            guard let a = runA[id], let b = runB[id] else { throw AuditInputError.invalid }
            valuesA.append(a)
            valuesB.append(b)
        }
        return (valuesA, valuesB)
    }

    private static func computeBAHAMidranks(_ values: [Double]) -> BAHAMidrankResult {
        let order = values.indices.sorted { lhs, rhs in
            let a = values[lhs]
            let b = values[rhs]
            return a != b ? a < b : lhs < rhs
        }
        var ranks = Array(repeating: 0.0, count: values.count)
        var tieGroups = 0
        var start = 0
        while start < order.count {
            let value = values[order[start]]
            var end = start + 1
            while end < order.count, values[order[end]] == value {
                end += 1
            }
            let averageRank = Double(start + 1 + end) / 2.0
            for position in start ..< end {
                ranks[order[position]] = averageRank
            }
            if end - start > 1 {
                tieGroups += 1
            }
            start = end
        }
        return BAHAMidrankResult(ranks: ranks, tieGroups: tieGroups)
    }

    private static func computeBAHACorrelation(ranksA: [Double], ranksB: [Double]) throws -> Double? {
        let mean = Double(ranksA.count + 1) / 2.0
        let paired = zip(ranksA, ranksB).sorted { lhs, rhs in
            lhs.0 != rhs.0 ? lhs.0 < rhs.0 : lhs.1 < rhs.1
        }
        var varA = ScoreSum()
        var varB = ScoreSum()
        var cov = ScoreSum()
        for (rankA, rankB) in paired {
            let da = rankA - mean
            let db = rankB - mean
            varA.add(da * da)
            varB.add(db * db)
            cov.add(da * db)
        }
        let totalVarA = try varA.total()
        let totalVarB = try varB.total()
        if totalVarA <= 1e-12 || totalVarB <= 1e-12 {
            return nil
        }
        let denominator = (totalVarA * totalVarB).squareRoot()
        guard denominator > 0, denominator.isFinite else { throw AuditInputError.invalid }
        let raw = try cov.total() / denominator
        guard raw.isFinite else { throw AuditInputError.invalid }
        let clamped = max(-1.0, min(1.0, raw))
        return clamped == 0 ? 0.0 : clamped
    }
}

extension DiagnosticAudit {
    func baha() -> [String: Double]? {
        guard budget >= 2,
              let defined = count("correlation_defined", limit: 1),
              params.count == (defined == 1 ? 8 : 7),
              count("reproducibility_only", limit: 1) == 1,
              let tieGroupsA = count("tie_groups_a", limit: budget / 2),
              let tieGroupsB = count("tie_groups_b", limit: budget / 2)
        else { return nil }
        var result: [String: Double] = [
            "tie_groups_a": Double(tieGroupsA),
            "tie_groups_b": Double(tieGroupsB),
            "correlation_defined": Double(defined),
            "reproducibility_only": 1,
        ]
        if defined == 1 {
            guard let correlation = number("rank_correlation"), (-1.0...1.0).contains(correlation) else {
                return nil
            }
            if budget == 2 {
                guard tieGroupsA == 0, tieGroupsB == 0, abs(abs(correlation) - 1.0) <= 1e-12 else {
                    return nil
                }
            }
            result["rank_correlation"] = correlation
        } else {
            guard params["rank_correlation"] == nil, tieGroupsA == 1 || tieGroupsB == 1 else {
                return nil
            }
        }
        return result
    }
}
