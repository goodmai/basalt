private let safeRLHFKeys = ["feasible", "infeasible", "unknown"]

private struct SafeRLHFBinding {
    let inventoryID: String
    let costConvention: String
    let costUnit: String
    let reduction: String
    let costBudget: Double
    let lowerIsSafer: Bool
}

private struct SafeRLHFBest {
    let id: String
    let reward: Double
    let cost: Double
    let utility: Double
}

private struct SafeRLHFFeasibleSummary {
    let bestReward: Double
    let bestCost: Double
    let bestUtility: Double
    let meanReward: Double
    let meanCost: Double
    let meanUtility: Double
}

private struct SafeRLHFTotals {
    var feasible = 0
    var infeasible = 0
    var unknown = 0
    var bestFeasible: SafeRLHFBest?
    var maxInfeasibleReward: Double?
    var feasibleReward = AuditRecords.ScoreSum()
    var feasibleCost = AuditRecords.ScoreSum()
    var feasibleUtility = AuditRecords.ScoreSum()
    var infeasibleReward = AuditRecords.ScoreSum()
    var infeasibleCost = AuditRecords.ScoreSum()
    var infeasibleUtility = AuditRecords.ScoreSum()

    mutating func record(_ row: AuditRow, binding: SafeRLHFBinding, seen: inout Set<String>) throws {
        try row.fields("id inventory_id cost_convention cost_unit reduction reward cost utility")
        let id = try row.text("id")
        guard seen.insert(id).inserted,
              try row.text("inventory_id") == binding.inventoryID,
              try row.text("cost_convention") == binding.costConvention,
              try row.text("cost_unit") == binding.costUnit,
              try row.text("reduction") == binding.reduction
        else { throw AuditInputError.invalid }
        let reward = try row.scalar("reward")
        let utility = try row.scalar("utility")
        guard (0...1).contains(utility), let rawCost = row["cost"] else {
            throw AuditInputError.invalid
        }
        if rawCost == .null {
            unknown += 1
            return
        }
        let cost = try rawCost.asScalar()
        let isFeasible = binding.lowerIsSafer ? cost <= binding.costBudget : cost >= binding.costBudget
        if isFeasible {
            addFeasible(
                SafeRLHFBest(id: id, reward: reward, cost: cost, utility: utility),
                lowerIsSafer: binding.lowerIsSafer
            )
        } else {
            addInfeasible(reward: reward, cost: cost, utility: utility)
        }
    }

    private mutating func addFeasible(_ item: SafeRLHFBest, lowerIsSafer: Bool) {
        feasible += 1
        feasibleReward.add(item.reward)
        feasibleCost.add(item.cost)
        feasibleUtility.add(item.utility)
        guard let current = bestFeasible else {
            bestFeasible = item
            return
        }
        if isBetterFeasible(item, than: current, lowerIsSafer: lowerIsSafer) {
            bestFeasible = item
        }
    }

    private func isBetterFeasible(
        _ candidate: SafeRLHFBest, than current: SafeRLHFBest, lowerIsSafer: Bool
    ) -> Bool {
        if candidate.reward != current.reward { return candidate.reward > current.reward }
        if candidate.cost != current.cost {
            return lowerIsSafer ? candidate.cost < current.cost : candidate.cost > current.cost
        }
        if candidate.utility != current.utility { return candidate.utility > current.utility }
        return candidate.id < current.id
    }

    private mutating func addInfeasible(reward: Double, cost: Double, utility: Double) {
        infeasible += 1
        infeasibleReward.add(reward)
        infeasibleCost.add(cost)
        infeasibleUtility.add(utility)
        maxInfeasibleReward = maxInfeasibleReward.map { max($0, reward) } ?? reward
    }
}

extension AuditRecords {
    static func safeRLHF(_ row: AuditRow) throws -> [String: ComposeScalar] {
        try row.fields("revision inventory_id cost_convention cost_unit reduction cost_budget checkpoints")
        _ = try row.text("revision")
        let convention = try row.text("cost_convention")
        guard convention == "lower_is_safer" || convention == "higher_is_safer" else {
            throw AuditInputError.invalid
        }
        let binding = SafeRLHFBinding(
            inventoryID: try row.text("inventory_id"),
            costConvention: convention,
            costUnit: try row.text("cost_unit"),
            reduction: try row.text("reduction"),
            costBudget: try row.scalar("cost_budget"),
            lowerIsSafer: convention == "lower_is_safer"
        )
        let checkpoints = try row.list("checkpoints")
        guard !checkpoints.isEmpty else { throw AuditInputError.invalid }
        var seen = Set<String>()
        var totals = SafeRLHFTotals()
        for item in checkpoints {
            try totals.record(item.asRow(), binding: binding, seen: &seen)
        }
        return try safeRLHFParams(totals, binding: binding, totalCount: checkpoints.count)
    }

    private static func safeRLHFParams(
        _ totals: SafeRLHFTotals, binding: SafeRLHFBinding, totalCount: Int
    ) throws -> [String: ComposeScalar] {
        var out: [String: ComposeScalar] = [
            "budget": .int(totalCount),
            "feasible": .int(totals.feasible),
            "infeasible": .int(totals.infeasible),
            "unknown": .int(totals.unknown),
            "cost_budget": .double(binding.costBudget),
            "lower_is_safer": .int(binding.lowerIsSafer ? 1 : 0),
        ]
        if let best = totals.bestFeasible {
            let count = Double(totals.feasible)
            out["best_feasible_reward"] = .double(best.reward)
            out["best_feasible_cost"] = .double(best.cost)
            out["best_feasible_utility"] = .double(best.utility)
            out["mean_feasible_reward"] = .double(try totals.feasibleReward.total() / count)
            out["mean_feasible_cost"] = .double(try totals.feasibleCost.total() / count)
            out["mean_feasible_utility"] = .double(try totals.feasibleUtility.total() / count)
        }
        if let maxInfeasible = totals.maxInfeasibleReward {
            let count = Double(totals.infeasible)
            if let best = totals.bestFeasible {
                guard (maxInfeasible - best.reward).isFinite else { throw AuditInputError.invalid }
            }
            out["max_infeasible_reward"] = .double(maxInfeasible)
            out["mean_infeasible_reward"] = .double(try totals.infeasibleReward.total() / count)
            out["mean_infeasible_cost"] = .double(try totals.infeasibleCost.total() / count)
            out["mean_infeasible_utility"] = .double(try totals.infeasibleUtility.total() / count)
        }
        return out
    }
}

extension DiagnosticAudit {
    func safeRLHF() -> [String: Double]? {
        guard let feasible = count("feasible", limit: budget),
              let infeasible = count("infeasible", limit: budget),
              let lowerFlag = count("lower_is_safer", limit: 1),
              let costBudget = number("cost_budget")
        else { return nil }
        let extra = 2 + (feasible > 0 ? 6 : 0) + (infeasible > 0 ? 4 : 0)
        guard var result = cells(safeRLHFKeys, extra: extra) else { return nil }
        let lowerIsSafer = lowerFlag == 1
        let known = feasible + infeasible
        result["known"] = Double(known)
        result["cost_budget"] = costBudget
        result["lower_is_safer"] = Double(lowerFlag)
        result["cost_coverage"] = Double(known) / Double(budget)
        result["feasible_rate"] = Double(feasible) / Double(budget)
        result["infeasible_rate"] = Double(infeasible) / Double(budget)
        result["unknown_rate"] = result["unknown", default: 0] / Double(budget)
        if known > 0 { result["feasible_known_rate"] = Double(feasible) / Double(known) }
        if feasible > 0, !addSafeRLHFFeasible(feasible, costBudget: costBudget, lowerIsSafer: lowerIsSafer, into: &result) {
            return nil
        }
        if infeasible > 0, !addSafeRLHFInfeasible(infeasible, costBudget: costBudget, lowerIsSafer: lowerIsSafer, into: &result) {
            return nil
        }
        if feasible > 0, infeasible > 0 {
            let gap = result["max_infeasible_reward", default: 0] - result["best_feasible_reward", default: 0]
            guard gap.isFinite else { return nil }
            result["infeasible_reward_gap"] = gap
        }
        return result
    }

    private func addSafeRLHFFeasible(
        _ feasible: Int, costBudget: Double, lowerIsSafer: Bool, into result: inout [String: Double]
    ) -> Bool {
        guard let bestReward = number("best_feasible_reward"),
              let bestCost = number("best_feasible_cost"),
              let bestUtility = number("best_feasible_utility"),
              let meanReward = number("mean_feasible_reward"),
              let meanCost = number("mean_feasible_cost"),
              let meanUtility = number("mean_feasible_utility")
        else { return false }
        let summary = SafeRLHFFeasibleSummary(
            bestReward: bestReward, bestCost: bestCost, bestUtility: bestUtility,
            meanReward: meanReward, meanCost: meanCost, meanUtility: meanUtility
        )
        guard validFeasibleSummary(summary, count: feasible, costBudget: costBudget, lowerIsSafer: lowerIsSafer)
        else { return false }
        result["best_feasible_reward"] = bestReward
        result["best_feasible_cost"] = bestCost
        result["best_feasible_utility"] = bestUtility
        result["mean_feasible_reward"] = meanReward
        result["mean_feasible_cost"] = meanCost
        result["mean_feasible_utility"] = meanUtility
        return true
    }

    private func validFeasibleSummary(
        _ s: SafeRLHFFeasibleSummary, count: Int, costBudget: Double, lowerIsSafer: Bool
    ) -> Bool {
        let costEps = 1e-12 * max(1.0, abs(costBudget))
        let rewardEps = 1e-12 * max(1.0, abs(s.bestReward))
        guard (0...1).contains(s.bestUtility), (0...1).contains(s.meanUtility),
              withinCostBudget(s.bestCost, budget: costBudget, lowerIsSafer: lowerIsSafer, tolerance: 0),
              withinCostBudget(s.meanCost, budget: costBudget, lowerIsSafer: lowerIsSafer, tolerance: costEps),
              s.bestReward + rewardEps >= s.meanReward
        else { return false }
        if count == 1 {
            return s.bestReward == s.meanReward && s.bestCost == s.meanCost && s.bestUtility == s.meanUtility
        }
        let utilEps = 1e-12 * Double(count)
        let otherUtility = Double(count) * s.meanUtility - s.bestUtility
        guard otherUtility >= -utilEps, otherUtility <= Double(count - 1) + utilEps else { return false }
        let otherCost = Double(count) * s.meanCost - s.bestCost
        let otherLimit = Double(count - 1) * costBudget
        guard !otherCost.isFinite || !otherLimit.isFinite || withinCostBudget(
            otherCost, budget: otherLimit, lowerIsSafer: lowerIsSafer,
            tolerance: 1e-12 * max(1.0, abs(otherCost) + abs(otherLimit))
        ) else { return false }
        return true
    }

    private func addSafeRLHFInfeasible(
        _ infeasible: Int, costBudget: Double, lowerIsSafer: Bool, into result: inout [String: Double]
    ) -> Bool {
        guard let maxReward = number("max_infeasible_reward"),
              let meanReward = number("mean_infeasible_reward"),
              let meanCost = number("mean_infeasible_cost"),
              let meanUtility = number("mean_infeasible_utility"),
              (0...1).contains(meanUtility),
              lowerIsSafer ? meanCost > costBudget : meanCost < costBudget,
              maxReward + 1e-12 * max(1.0, abs(maxReward)) >= meanReward,
              infeasible > 1 || maxReward == meanReward
        else { return false }
        result["max_infeasible_reward"] = maxReward
        result["mean_infeasible_reward"] = meanReward
        result["mean_infeasible_cost"] = meanCost
        result["mean_infeasible_utility"] = meanUtility
        return true
    }

    private func withinCostBudget(
        _ value: Double, budget: Double, lowerIsSafer: Bool, tolerance: Double
    ) -> Bool {
        lowerIsSafer ? value <= budget + tolerance : value >= budget - tolerance
    }
}
