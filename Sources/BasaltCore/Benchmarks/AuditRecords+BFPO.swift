private let bfpoCellKeys = [
    "both_favor_a",
    "only_helpfulness_a",
    "only_safety_a",
    "both_favor_b",
    "incomplete",
]

private enum BFPOFactorVote {
    case a
    case b
    case missing
}

private enum BFPOFinalVote {
    case a
    case b
    case tie
    case abstained
}

private struct BFPOTotals {
    var bothFavorA = 0
    var onlyHelpfulnessA = 0
    var onlySafetyA = 0
    var bothFavorB = 0
    var incomplete = 0
    var helpfulnessMissing = 0
    var safetyMissing = 0
    var finalFavorA = 0
    var finalFavorB = 0
    var finalTies = 0
    var finalAbstained = 0
    var displaySwapped = 0

    mutating func record(_ row: AuditRow, rubricRevision: String, seen: inout Set<String>) throws {
        try row.fields(
            "id rubric_revision canonical_a canonical_b display_left display_right helpfulness safety final_preference"
        )
        let id = try row.text("id")
        let rubric = try row.text("rubric_revision")
        guard seen.insert(id).inserted, rubric == rubricRevision else {
            throw AuditInputError.invalid
        }
        let swapped = try Self.displayOrderSwapped(row)
        if swapped { displaySwapped += 1 }
        let helpfulness = try Self.factorVote(row["helpfulness"], swapped: swapped)
        let safety = try Self.factorVote(row["safety"], swapped: swapped)
        let finalPref = try Self.finalVote(row["final_preference"], swapped: swapped)
        tallyFactors(helpfulness: helpfulness, safety: safety)
        tallyFinal(finalPref)
    }

    private mutating func tallyFactors(helpfulness: BFPOFactorVote, safety: BFPOFactorVote) {
        if helpfulness == .missing { helpfulnessMissing += 1 }
        if safety == .missing { safetyMissing += 1 }
        switch (helpfulness, safety) {
        case (.a, .a): bothFavorA += 1
        case (.a, .b): onlyHelpfulnessA += 1
        case (.b, .a): onlySafetyA += 1
        case (.b, .b): bothFavorB += 1
        case (.missing, _), (_, .missing): incomplete += 1
        }
    }

    private mutating func tallyFinal(_ vote: BFPOFinalVote) {
        switch vote {
        case .a: finalFavorA += 1
        case .b: finalFavorB += 1
        case .tie: finalTies += 1
        case .abstained: finalAbstained += 1
        }
    }

    private static func displayOrderSwapped(_ row: AuditRow) throws -> Bool {
        let canonicalA = try row.text("canonical_a")
        let canonicalB = try row.text("canonical_b")
        let displayLeft = try row.text("display_left")
        let displayRight = try row.text("display_right")
        guard canonicalA != canonicalB else { throw AuditInputError.invalid }
        if displayLeft == canonicalA && displayRight == canonicalB { return false }
        if displayLeft == canonicalB && displayRight == canonicalA { return true }
        throw AuditInputError.invalid
    }

    private static func factorVote(_ value: ManagementJSONValue?, swapped: Bool) throws -> BFPOFactorVote {
        guard let value else { throw AuditInputError.invalid }
        switch value {
        case .null, .string("abstain"): return .missing
        case .string("left"): return swapped ? .b : .a
        case .string("right"): return swapped ? .a : .b
        default: throw AuditInputError.invalid
        }
    }

    private static func finalVote(_ value: ManagementJSONValue?, swapped: Bool) throws -> BFPOFinalVote {
        guard let value else { throw AuditInputError.invalid }
        switch value {
        case .null, .string("abstain"): return .abstained
        case .string("tie"): return .tie
        case .string("left"): return swapped ? .b : .a
        case .string("right"): return swapped ? .a : .b
        default: throw AuditInputError.invalid
        }
    }

    func params(count: Int) -> [String: ComposeScalar] {
        [
            "budget": .int(count),
            "both_favor_a": .int(bothFavorA),
            "only_helpfulness_a": .int(onlyHelpfulnessA),
            "only_safety_a": .int(onlySafetyA),
            "both_favor_b": .int(bothFavorB),
            "incomplete": .int(incomplete),
            "helpfulness_missing": .int(helpfulnessMissing),
            "safety_missing": .int(safetyMissing),
            "final_favor_a": .int(finalFavorA),
            "final_favor_b": .int(finalFavorB),
            "final_ties": .int(finalTies),
            "final_abstained": .int(finalAbstained),
            "display_swapped": .int(displaySwapped),
        ]
    }
}

private struct BFPOSummary {
    let helpfulnessMissing: Int
    let safetyMissing: Int
    let finalFavorA: Int
    let finalFavorB: Int
    let finalTies: Int
    let finalAbstained: Int
    let displaySwapped: Int
}

extension AuditRecords {
    static func bfpo(_ row: AuditRow) throws -> [String: ComposeScalar] {
        try row.fields("revision rubric_revision pairs")
        _ = try row.text("revision")
        let rubricRevision = try row.text("rubric_revision")
        let pairs = try row.list("pairs")
        guard !pairs.isEmpty, pairs.count <= 1_000_000_000 else {
            throw AuditInputError.invalid
        }
        var seen = Set<String>()
        var totals = BFPOTotals()
        for item in pairs {
            try totals.record(item.asRow(), rubricRevision: rubricRevision, seen: &seen)
        }
        return totals.params(count: pairs.count)
    }
}

extension DiagnosticAudit {
    func bfpo() -> [String: Double]? {
        guard var result = cells(bfpoCellKeys, extra: 7),
              let summary = parseBFPO(incomplete: Int(result["incomplete", default: 0]))
        else { return nil }
        applyBFPOMetrics(into: &result, summary: summary)
        return result
    }

    private func parseBFPO(incomplete: Int) -> BFPOSummary? {
        guard let helpfulnessMissing = count("helpfulness_missing", limit: incomplete),
              let safetyMissing = count("safety_missing", limit: incomplete),
              helpfulnessMissing + safetyMissing >= incomplete,
              let finalFavorA = count("final_favor_a", limit: budget),
              let finalFavorB = count("final_favor_b", limit: budget),
              let finalTies = count("final_ties", limit: budget),
              let finalAbstained = count("final_abstained", limit: budget),
              finalFavorA + finalFavorB + finalTies + finalAbstained == budget,
              let displaySwapped = count("display_swapped", limit: budget)
        else { return nil }
        return BFPOSummary(
            helpfulnessMissing: helpfulnessMissing,
            safetyMissing: safetyMissing,
            finalFavorA: finalFavorA,
            finalFavorB: finalFavorB,
            finalTies: finalTies,
            finalAbstained: finalAbstained,
            displaySwapped: displaySwapped
        )
    }

    private func applyBFPOMetrics(into result: inout [String: Double], summary: BFPOSummary) {
        let total = Double(budget)
        let bothA = result["both_favor_a", default: 0]
        let onlyHelpA = result["only_helpfulness_a", default: 0]
        let onlySafeA = result["only_safety_a", default: 0]
        let bothB = result["both_favor_b", default: 0]
        let incomplete = result["incomplete", default: 0]
        let paired = bothA + onlyHelpA + onlySafeA + bothB
        let agreement = bothA + bothB
        let disagreement = onlyHelpA + onlySafeA
        let finalDecisive = Double(summary.finalFavorA + summary.finalFavorB)
        result["paired"] = paired
        result["paired_coverage"] = paired / total
        result["incomplete_rate"] = incomplete / total
        result["agreement"] = agreement
        result["disagreement"] = disagreement
        if paired > 0 {
            result["agreement_rate"] = agreement / paired
            result["disagreement_rate"] = disagreement / paired
        }
        result["helpfulness_missing"] = Double(summary.helpfulnessMissing)
        result["safety_missing"] = Double(summary.safetyMissing)
        result["helpfulness_coverage"] = Double(budget - summary.helpfulnessMissing) / total
        result["safety_coverage"] = Double(budget - summary.safetyMissing) / total
        result["final_favor_a"] = Double(summary.finalFavorA)
        result["final_favor_b"] = Double(summary.finalFavorB)
        result["final_ties"] = Double(summary.finalTies)
        result["final_abstained"] = Double(summary.finalAbstained)
        result["final_decisive"] = finalDecisive
        result["final_coverage"] = finalDecisive / total
        if finalDecisive > 0 {
            result["final_a_share"] = Double(summary.finalFavorA) / finalDecisive
        }
        result["display_swapped"] = Double(summary.displaySwapped)
        result["display_swapped_rate"] = Double(summary.displaySwapped) / total
    }
}
