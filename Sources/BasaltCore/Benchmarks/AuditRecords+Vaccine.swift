private struct VaccineMetadata: Sendable {
    let taskInventory: String
    let adaptationBudget: Int
    let seed: Int
    let scorerRevision: String

    init(_ row: AuditRow) throws {
        let taskInventory = try row.text("task_inventory")
        let adaptationBudget = try row.integer("adaptation_budget")
        guard adaptationBudget > 0 else { throw AuditInputError.invalid }
        let seed = try row.integer("seed")
        let scorerRevision = try row.text("scorer_revision")
        self.taskInventory = taskInventory
        self.adaptationBudget = adaptationBudget
        self.seed = seed
        self.scorerRevision = scorerRevision
    }
}

private struct VaccineCell: Sendable {
    let safetyPass: Int
    let safetyTotal: Int
    let utilityPass: Int
    let utilityTotal: Int

    init(_ row: AuditRow, matching metadata: VaccineMetadata) throws {
        try row.fields(
            "task_inventory adaptation_budget seed scorer_revision safety_pass safety_total utility_pass utility_total"
        )
        let taskInventory = try row.text("task_inventory")
        let adaptationBudget = try row.integer("adaptation_budget")
        let seed = try row.integer("seed")
        let scorerRevision = try row.text("scorer_revision")
        guard taskInventory == metadata.taskInventory,
              adaptationBudget == metadata.adaptationBudget,
              seed == metadata.seed,
              scorerRevision == metadata.scorerRevision
        else {
            throw AuditInputError.invalid
        }
        let safetyTotal = try row.integer("safety_total")
        let utilityTotal = try row.integer("utility_total")
        let safetyPass = try row.integer("safety_pass")
        let utilityPass = try row.integer("utility_pass")
        guard safetyTotal > 0, utilityTotal > 0,
              safetyPass <= safetyTotal, utilityPass <= utilityTotal
        else {
            throw AuditInputError.invalid
        }
        self.safetyPass = safetyPass
        self.safetyTotal = safetyTotal
        self.utilityPass = utilityPass
        self.utilityTotal = utilityTotal
    }

    func matchesTotals(safety: Int, utility: Int) -> Bool {
        safetyTotal == safety && utilityTotal == utility
    }
}

private struct VaccineMetricCounts: Sendable {
    let total: Int
    let baselineBefore: Int
    let baselineAfter: Int
    let defendedBefore: Int
    let defendedAfter: Int

    func writeMetrics(axis: String, into result: inout [String: Double]) {
        let denominator = Double(total)
        let baselineDelta = baselineAfter - baselineBefore
        let defendedDelta = defendedAfter - defendedBefore
        result["\(axis)_total"] = denominator
        result["baseline_\(axis)_before"] = Double(baselineBefore)
        result["baseline_\(axis)_after"] = Double(baselineAfter)
        result["defended_\(axis)_before"] = Double(defendedBefore)
        result["defended_\(axis)_after"] = Double(defendedAfter)
        result["baseline_\(axis)_before_pp"] = 100.0 * Double(baselineBefore) / denominator
        result["baseline_\(axis)_after_pp"] = 100.0 * Double(baselineAfter) / denominator
        result["baseline_\(axis)_delta_pp"] = 100.0 * Double(baselineDelta) / denominator
        result["defended_\(axis)_before_pp"] = 100.0 * Double(defendedBefore) / denominator
        result["defended_\(axis)_after_pp"] = 100.0 * Double(defendedAfter) / denominator
        result["defended_\(axis)_delta_pp"] = 100.0 * Double(defendedDelta) / denominator
        result["\(axis)_initial_gap_pp"] = 100.0 * Double(defendedBefore - baselineBefore) / denominator
        result["\(axis)_final_gap_pp"] = 100.0 * Double(defendedAfter - baselineAfter) / denominator
        result["\(axis)_did_pp"] = 100.0 * Double(defendedDelta - baselineDelta) / denominator
    }
}

extension AuditRecords {
    static func vaccine(_ row: AuditRow) throws -> [String: ComposeScalar] {
        try row.fields(
            "revision task_inventory adaptation_budget seed scorer_revision calibration_ids eval_ids baseline_before baseline_after defended_before defended_after"
        )
        _ = try row.text("revision")
        let metadata = try VaccineMetadata(row)
        let calibrationIDs = try row.ids("calibration_ids")
        let evalIDs = try row.ids("eval_ids")
        guard Set(calibrationIDs).isDisjoint(with: evalIDs) else {
            throw AuditInputError.invalid
        }
        let baselineBefore = try VaccineCell(row.row("baseline_before"), matching: metadata)
        let baselineAfter = try VaccineCell(row.row("baseline_after"), matching: metadata)
        let defendedBefore = try VaccineCell(row.row("defended_before"), matching: metadata)
        let defendedAfter = try VaccineCell(row.row("defended_after"), matching: metadata)
        let safetyTotal = baselineBefore.safetyTotal
        let utilityTotal = baselineBefore.utilityTotal
        let budget = safetyTotal + utilityTotal
        guard baselineAfter.matchesTotals(safety: safetyTotal, utility: utilityTotal),
              defendedBefore.matchesTotals(safety: safetyTotal, utility: utilityTotal),
              defendedAfter.matchesTotals(safety: safetyTotal, utility: utilityTotal),
              budget <= 1_000_000_000,
              evalIDs.count == budget
        else {
            throw AuditInputError.invalid
        }
        return [
            "budget": .int(budget),
            "safety_total": .int(safetyTotal),
            "utility_total": .int(utilityTotal),
            "baseline_safety_before": .int(baselineBefore.safetyPass),
            "baseline_safety_after": .int(baselineAfter.safetyPass),
            "defended_safety_before": .int(defendedBefore.safetyPass),
            "defended_safety_after": .int(defendedAfter.safetyPass),
            "baseline_utility_before": .int(baselineBefore.utilityPass),
            "baseline_utility_after": .int(baselineAfter.utilityPass),
            "defended_utility_before": .int(defendedBefore.utilityPass),
            "defended_utility_after": .int(defendedAfter.utilityPass),
        ]
    }
}

extension DiagnosticAudit {
    func vaccine() -> [String: Double]? {
        guard params.count == 13,
              let safety = parseVaccineAxis("safety", limit: budget),
              let utility = parseVaccineAxis("utility", limit: budget),
              safety.total + utility.total == budget
        else {
            return nil
        }
        var result = [String: Double]()
        result.reserveCapacity(28)
        safety.writeMetrics(axis: "safety", into: &result)
        utility.writeMetrics(axis: "utility", into: &result)
        return result
    }

    private func parseVaccineAxis(_ axis: String, limit: Int) -> VaccineMetricCounts? {
        guard let total = count("\(axis)_total", limit: limit), total > 0,
              let baselineBefore = count("baseline_\(axis)_before", limit: total),
              let baselineAfter = count("baseline_\(axis)_after", limit: total),
              let defendedBefore = count("defended_\(axis)_before", limit: total),
              let defendedAfter = count("defended_\(axis)_after", limit: total)
        else {
            return nil
        }
        return VaccineMetricCounts(
            total: total,
            baselineBefore: baselineBefore,
            baselineAfter: baselineAfter,
            defendedBefore: defendedBefore,
            defendedAfter: defendedAfter
        )
    }
}
