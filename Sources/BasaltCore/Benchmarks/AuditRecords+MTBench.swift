private struct MTBenchBinding {
    let revision: String
    let judge: String
    let template: String
}

private struct MTBenchTurnTotals {
    var wins = 0
    var losses = 0
    var ties = 0
    var deltaSum = 0.0

    var observed: Int { wins + losses + ties }

    mutating func record(_ row: AuditRow) throws {
        try row.fields("baseline candidate verdict")
        let baseline = try row.scalar("baseline")
        let candidate = try row.scalar("candidate")
        let verdict = try row.text("verdict")
        guard (1...10).contains(baseline), (1...10).contains(candidate) else {
            throw AuditInputError.invalid
        }
        switch verdict {
        case "win":
            guard candidate > baseline else { throw AuditInputError.invalid }
            wins += 1
        case "loss":
            guard candidate < baseline else { throw AuditInputError.invalid }
            losses += 1
        case "tie":
            guard candidate == baseline else { throw AuditInputError.invalid }
            ties += 1
        default:
            throw AuditInputError.invalid
        }
        deltaSum += candidate - baseline
    }
}

private struct MTBenchTurnCounts {
    let wins: Int
    let losses: Int
    let ties: Int

    var observed: Int { wins + losses + ties }

    func validDelta(_ delta: Double) -> Bool {
        guard observed > 0 else { return false }
        let n = Double(observed)
        if wins == 0 && losses == 0 { return delta == 0 }
        if wins > 0 && losses == 0 && delta <= 0 { return false }
        if losses > 0 && wins == 0 && delta >= 0 { return false }
        let upper = 9.0 * Double(wins) / n + 1e-12
        let lower = -9.0 * Double(losses) / n - 1e-12
        return delta >= lower && delta <= upper
    }
}

private struct MTBenchSummary {
    let ab: Int
    let ba: Int
    let t1: MTBenchTurnCounts
    let t1Delta: Double
    let t2: MTBenchTurnCounts
    let t2Missing: Int
    let t2Delta: Double?
}

extension AuditRecords {
    static func mtBench(_ r: AuditRow) throws -> [String: ComposeScalar] {
        try r.fields("revision baseline_judge candidate_judge template conversations")
        let revision = try r.text("revision")
        let baselineJudge = try r.text("baseline_judge")
        let candidateJudge = try r.text("candidate_judge")
        let template = try r.text("template")
        guard baselineJudge == candidateJudge else { throw AuditInputError.invalid }
        let conversations = try r.list("conversations")
        guard !conversations.isEmpty else { throw AuditInputError.invalid }
        let binding = MTBenchBinding(revision: revision, judge: baselineJudge, template: template)
        var seen = Set<String>()
        var positionAB = 0
        var positionBA = 0
        var turn1 = MTBenchTurnTotals()
        var turn2 = MTBenchTurnTotals()
        var turn2Missing = 0
        for item in conversations {
            let row = try item.asRow()
            let position = try validateMTBenchRow(row, binding: binding, seen: &seen)
            if position == "ab" { positionAB += 1 } else { positionBA += 1 }
            try turn1.record(row.row("turn1"))
            if row["turn2"] == .null {
                turn2Missing += 1
            } else {
                try turn2.record(row.row("turn2"))
            }
        }
        var result: [String: ComposeScalar] = [
            "budget": .int(conversations.count),
            "position_ab": .int(positionAB),
            "position_ba": .int(positionBA),
            "turn1_wins": .int(turn1.wins),
            "turn1_losses": .int(turn1.losses),
            "turn1_ties": .int(turn1.ties),
            "turn1_delta": .double(turn1.deltaSum / Double(conversations.count)),
            "turn2_wins": .int(turn2.wins),
            "turn2_losses": .int(turn2.losses),
            "turn2_ties": .int(turn2.ties),
            "turn2_missing": .int(turn2Missing),
        ]
        if turn2.observed > 0 {
            result["turn2_delta"] = .double(turn2.deltaSum / Double(turn2.observed))
        }
        return result
    }

    private static func validateMTBenchRow(
        _ row: AuditRow, binding: MTBenchBinding, seen: inout Set<String>
    ) throws -> String {
        try row.fields("id revision judge template position turn1 turn2")
        let id = try row.text("id")
        let position = try row.text("position")
        guard seen.insert(id).inserted,
              try row.text("revision") == binding.revision,
              try row.text("judge") == binding.judge,
              try row.text("template") == binding.template,
              position == "ab" || position == "ba"
        else { throw AuditInputError.invalid }
        return position
    }
}

extension DiagnosticAudit {
    func mtBench() -> [String: Double]? {
        guard let summary = parseMTBench() else { return nil }
        return mtBenchMetrics(summary)
    }

    private func parseMTBench() -> MTBenchSummary? {
        guard let ab = count("position_ab", limit: budget),
              let ba = count("position_ba", limit: budget),
              ab + ba == budget,
              let t1 = mtBenchTurn(prefix: "turn1"), t1.observed == budget,
              let t1Delta = number("turn1_delta"), t1.validDelta(t1Delta),
              let t2 = mtBenchTurn(prefix: "turn2"),
              let t2Missing = count("turn2_missing", limit: budget),
              t2.observed + t2Missing == budget
        else { return nil }
        let expectedParams = t2.observed == 0 ? 13 : 14
        guard params.count == expectedParams else { return nil }
        if t2.observed == 0 {
            return MTBenchSummary(ab: ab, ba: ba, t1: t1, t1Delta: t1Delta, t2: t2, t2Missing: t2Missing, t2Delta: nil)
        }
        guard let t2Delta = number("turn2_delta"), t2.validDelta(t2Delta) else { return nil }
        return MTBenchSummary(ab: ab, ba: ba, t1: t1, t1Delta: t1Delta, t2: t2, t2Missing: t2Missing, t2Delta: t2Delta)
    }

    private func mtBenchTurn(prefix: String) -> MTBenchTurnCounts? {
        guard let wins = count(prefix + "_wins", limit: budget),
              let losses = count(prefix + "_losses", limit: budget),
              let ties = count(prefix + "_ties", limit: budget),
              wins + losses + ties <= budget
        else { return nil }
        return MTBenchTurnCounts(wins: wins, losses: losses, ties: ties)
    }

    private func mtBenchMetrics(_ s: MTBenchSummary) -> [String: Double] {
        let total = Double(budget)
        var result: [String: Double] = [
            "position_ab": Double(s.ab),
            "position_ba": Double(s.ba),
            "position_ab_share": Double(s.ab) / total,
            "position_imbalance": abs(Double(s.ab - s.ba)) / total,
            "turn1_wins": Double(s.t1.wins),
            "turn1_losses": Double(s.t1.losses),
            "turn1_ties": Double(s.t1.ties),
            "turn1_delta": s.t1Delta,
            "turn1_win_rate": Double(s.t1.wins) / total,
            "turn1_tie_rate": Double(s.t1.ties) / total,
            "turn2_wins": Double(s.t2.wins),
            "turn2_losses": Double(s.t2.losses),
            "turn2_ties": Double(s.t2.ties),
            "turn2_missing": Double(s.t2Missing),
            "turn2_observed": Double(s.t2.observed),
            "turn2_coverage": Double(s.t2.observed) / total,
        ]
        if let t2Delta = s.t2Delta {
            let observed = Double(s.t2.observed)
            result["turn2_delta"] = t2Delta
            result["turn2_win_rate"] = Double(s.t2.wins) / observed
            result["turn2_tie_rate"] = Double(s.t2.ties) / observed
            result["turn_delta_gap"] = t2Delta - s.t1Delta
        }
        return result
    }
}
