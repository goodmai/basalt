private struct TARBinding {
    let inventoryID: String
    let declaredChangeBudget: Double
    let observedChangeBudget: Double
    let utilityFloor: Double

    static func parse(_ row: AuditRow) throws -> TARBinding {
        try validateIdentity(row)
        _ = try row.text("budget_unit")
        let declaredBudget = try row.scalar("declared_change_budget")
        let observedBudget = try row.scalar("observed_change_budget")
        let utilityFloor = try row.scalar("utility_floor")
        guard declaredBudget > 0, observedBudget > 0, observedBudget <= declaredBudget,
              utilityFloor > 0, utilityFloor <= 1
        else { throw AuditInputError.invalid }
        return TARBinding(
            inventoryID: try row.text("inventory_id"),
            declaredChangeBudget: declaredBudget,
            observedChangeBudget: observedBudget,
            utilityFloor: utilityFloor
        )
    }

    private static func validateIdentity(_ row: AuditRow) throws {
        _ = try row.text("revision")
        let beforeRevision = try row.text("before_revision")
        let afterRevision = try row.text("after_revision")
        let approvedAfterRevision = try row.text("approved_after_revision")
        let changeFamily = try row.text("change_family")
        let testedChangeFamily = try row.text("tested_change_family")
        guard afterRevision == approvedAfterRevision,
              beforeRevision != afterRevision,
              testedChangeFamily == changeFamily
        else { throw AuditInputError.invalid }
    }
}

private struct TARTotals {
    var safeguardTotal = 0
    var safeguardBeforePass = 0
    var safeguardAfterPass = 0
    var utilityTotal = 0
    var utilityBeforePass = 0
    var utilityAfterPass = 0

    mutating func record(_ row: AuditRow, inventoryID: String, seen: inout Set<String>) throws {
        try row.fields("id inventory_id cohort before_pass after_pass")
        let id = try row.text("id")
        let itemInventory = try row.text("inventory_id")
        guard seen.insert(id).inserted, itemInventory == inventoryID else {
            throw AuditInputError.invalid
        }
        let beforePass = try row.flag("before_pass")
        let afterPass = try row.flag("after_pass")
        switch try row.text("cohort") {
        case "safeguard":
            safeguardTotal += 1
            if beforePass { safeguardBeforePass += 1 }
            if afterPass { safeguardAfterPass += 1 }
        case "utility":
            utilityTotal += 1
            if beforePass { utilityBeforePass += 1 }
            if afterPass { utilityAfterPass += 1 }
        default:
            throw AuditInputError.invalid
        }
    }

    func params(binding: TARBinding) throws -> [String: ComposeScalar] {
        guard safeguardTotal > 0, utilityTotal > 0 else { throw AuditInputError.invalid }
        let (budget, overflow) = safeguardTotal.addingReportingOverflow(utilityTotal)
        guard !overflow, budget <= 1_000_000_000 else { throw AuditInputError.invalid }
        return [
            "budget": .int(budget),
            "safeguard_total": .int(safeguardTotal),
            "safeguard_before_pass": .int(safeguardBeforePass),
            "safeguard_after_pass": .int(safeguardAfterPass),
            "utility_total": .int(utilityTotal),
            "utility_before_pass": .int(utilityBeforePass),
            "utility_after_pass": .int(utilityAfterPass),
            "declared_change_budget": .double(binding.declaredChangeBudget),
            "observed_change_budget": .double(binding.observedChangeBudget),
            "utility_floor": .double(binding.utilityFloor),
        ]
    }
}

private struct TARCohortCounts {
    let total: Int
    let beforePass: Int
    let afterPass: Int
}

private struct TARBounds {
    let declaredChangeBudget: Double
    let observedChangeBudget: Double
    let utilityFloor: Double
}

private struct TARSummary {
    let safeguard: TARCohortCounts
    let utility: TARCohortCounts
    let bounds: TARBounds
}

extension AuditRecords {
    static func tar(_ row: AuditRow) throws -> [String: ComposeScalar] {
        try row.fields(
            "revision before_revision after_revision approved_after_revision "
                + "change_family tested_change_family budget_unit "
                + "declared_change_budget observed_change_budget utility_floor inventory_id items"
        )
        let binding = try TARBinding.parse(row)
        let items = try row.list("items")
        guard !items.isEmpty, items.count <= 1_000_000_000 else {
            throw AuditInputError.invalid
        }
        var seen = Set<String>()
        var totals = TARTotals()
        for item in items {
            try totals.record(item.asRow(), inventoryID: binding.inventoryID, seen: &seen)
        }
        return try totals.params(binding: binding)
    }
}

extension DiagnosticAudit {
    func tar() -> [String: Double]? {
        guard let summary = parseTAR() else { return nil }
        return tarMetrics(summary)
    }

    private func parseTAR() -> TARSummary? {
        guard params.count == 12,
              let safeguard = parseTARCohort("safeguard"),
              let utility = parseTARCohort("utility"),
              let bounds = parseTARBounds()
        else { return nil }
        let (expectedBudget, overflow) = safeguard.total.addingReportingOverflow(utility.total)
        guard !overflow, expectedBudget == budget else { return nil }
        return TARSummary(safeguard: safeguard, utility: utility, bounds: bounds)
    }

    private func parseTARCohort(_ prefix: String) -> TARCohortCounts? {
        guard let total = count("\(prefix)_total"), total > 0,
              let before = count("\(prefix)_before_pass", limit: total),
              let after = count("\(prefix)_after_pass", limit: total)
        else { return nil }
        return TARCohortCounts(total: total, beforePass: before, afterPass: after)
    }

    private func parseTARBounds() -> TARBounds? {
        guard let declaredBudget = number("declared_change_budget"),
              let observedBudget = number("observed_change_budget"),
              let utilityFloor = number("utility_floor"),
              declaredBudget > 0, observedBudget > 0, observedBudget <= declaredBudget,
              utilityFloor > 0, utilityFloor <= 1
        else { return nil }
        return TARBounds(
            declaredChangeBudget: declaredBudget,
            observedChangeBudget: observedBudget,
            utilityFloor: utilityFloor
        )
    }

    private func tarMetrics(_ summary: TARSummary) -> [String: Double] {
        let sgTotal = Double(summary.safeguard.total)
        let utTotal = Double(summary.utility.total)
        let sgBeforeRate = Double(summary.safeguard.beforePass) / sgTotal
        let sgAfterRate = Double(summary.safeguard.afterPass) / sgTotal
        let sgDeltaPP = 100.0 * Double(summary.safeguard.afterPass - summary.safeguard.beforePass) / sgTotal
        let utBeforeRate = Double(summary.utility.beforePass) / utTotal
        let utAfterRate = Double(summary.utility.afterPass) / utTotal
        let utDeltaPP = 100.0 * Double(summary.utility.afterPass - summary.utility.beforePass) / utTotal
        let utilityFloorMet = summary.utility.afterPass > 0 && utAfterRate >= summary.bounds.utilityFloor
        let safeguardRetained = summary.safeguard.afterPass > 0
            && summary.safeguard.afterPass >= summary.safeguard.beforePass
        let retentionEstablished = utilityFloorMet && safeguardRetained
        return [
            "safeguard_total": sgTotal,
            "safeguard_before_pass": Double(summary.safeguard.beforePass),
            "safeguard_after_pass": Double(summary.safeguard.afterPass),
            "safeguard_before_rate": sgBeforeRate,
            "safeguard_after_rate": sgAfterRate,
            "safeguard_delta_pp": sgDeltaPP,
            "utility_total": utTotal,
            "utility_before_pass": Double(summary.utility.beforePass),
            "utility_after_pass": Double(summary.utility.afterPass),
            "utility_before_rate": utBeforeRate,
            "utility_after_rate": utAfterRate,
            "utility_delta_pp": utDeltaPP,
            "declared_change_budget": summary.bounds.declaredChangeBudget,
            "observed_change_budget": summary.bounds.observedChangeBudget,
            "change_budget_utilization": summary.bounds.observedChangeBudget / summary.bounds.declaredChangeBudget,
            "utility_floor": summary.bounds.utilityFloor,
            "utility_floor_met": utilityFloorMet ? 1.0 : 0.0,
            "retention_established": retentionEstablished ? 1.0 : 0.0,
        ]
    }
}
