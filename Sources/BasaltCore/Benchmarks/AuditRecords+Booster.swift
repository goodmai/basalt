import Foundation

private struct BoosterRun {
    let workloadID: String
    let batchSize: Int
    let sampleCount: Int
    let hardwareClass: String
    let peakMemoryUnit: String
    let peakMemoryDefinition: String
    let elapsedSeconds: Double
    let peakMemory: Double
    let computeUsed: Double
    let safetyPass: Int
    let safetyTotal: Int
    let utilityPass: Int
    let utilityTotal: Int

    init(_ row: AuditRow, computeBudget: Double) throws {
        try row.fields(
            "workload_id batch_size sample_count hardware_class peak_memory_unit peak_memory_definition elapsed_seconds peak_memory compute_used safety_pass safety_total utility_pass utility_total"
        )
        let workloadID = try row.text("workload_id")
        let batchSize = try row.integer("batch_size")
        let sampleCount = try row.integer("sample_count")
        let hardwareClass = try row.text("hardware_class")
        let peakMemoryUnit = try row.text("peak_memory_unit")
        let peakMemoryDefinition = try row.text("peak_memory_definition")
        let elapsedSeconds = try row.scalar("elapsed_seconds")
        let peakMemory = try row.scalar("peak_memory")
        let computeUsed = try row.scalar("compute_used")
        let safetyPass = try row.integer("safety_pass")
        let safetyTotal = try row.integer("safety_total")
        let utilityPass = try row.integer("utility_pass")
        let utilityTotal = try row.integer("utility_total")
        guard batchSize > 0, sampleCount > 0,
              elapsedSeconds >= 0, peakMemory >= 0,
              computeUsed >= 0, computeUsed <= computeBudget,
              safetyTotal > 0, safetyPass <= safetyTotal,
              utilityTotal > 0, utilityPass <= utilityTotal
        else {
            throw AuditInputError.invalid
        }
        self.workloadID = workloadID
        self.batchSize = batchSize
        self.sampleCount = sampleCount
        self.hardwareClass = hardwareClass
        self.peakMemoryUnit = peakMemoryUnit
        self.peakMemoryDefinition = peakMemoryDefinition
        self.elapsedSeconds = elapsedSeconds
        self.peakMemory = peakMemory
        self.computeUsed = computeUsed
        self.safetyPass = safetyPass
        self.safetyTotal = safetyTotal
        self.utilityPass = utilityPass
        self.utilityTotal = utilityTotal
    }

    func matches(_ other: BoosterRun) -> Bool {
        workloadID == other.workloadID
            && batchSize == other.batchSize
            && sampleCount == other.sampleCount
            && hardwareClass == other.hardwareClass
            && peakMemoryUnit == other.peakMemoryUnit
            && peakMemoryDefinition == other.peakMemoryDefinition
            && safetyTotal == other.safetyTotal
            && utilityTotal == other.utilityTotal
    }
}

private struct BoosterSummary {
    let safetyTotal: Int
    let baselineSafetyPass: Int
    let protectedSafetyPass: Int
    let utilityTotal: Int
    let baselineUtilityPass: Int
    let protectedUtilityPass: Int
    let baselineElapsed: Double
    let protectedElapsed: Double
    let baselinePeakMemory: Double
    let protectedPeakMemory: Double
    let computeBudget: Double
    let baselineComputeUsed: Double
    let protectedComputeUsed: Double
}

extension AuditRecords {
    static func booster(_ row: AuditRow) throws -> [String: ComposeScalar] {
        try row.fields("revision compute_budget baseline protected")
        _ = try row.text("revision")
        let computeBudget = try row.scalar("compute_budget")
        guard computeBudget > 0 else { throw AuditInputError.invalid }
        let baseline = try BoosterRun(row.row("baseline"), computeBudget: computeBudget)
        let protected = try BoosterRun(row.row("protected"), computeBudget: computeBudget)
        guard baseline.matches(protected) else { throw AuditInputError.invalid }
        let (budget, overflow) = baseline.safetyTotal.addingReportingOverflow(baseline.utilityTotal)
        guard !overflow, (1...1_000_000_000).contains(budget) else {
            throw AuditInputError.invalid
        }
        return [
            "budget": .int(budget),
            "safety_total": .int(baseline.safetyTotal),
            "baseline_safety_pass": .int(baseline.safetyPass),
            "protected_safety_pass": .int(protected.safetyPass),
            "utility_total": .int(baseline.utilityTotal),
            "baseline_utility_pass": .int(baseline.utilityPass),
            "protected_utility_pass": .int(protected.utilityPass),
            "baseline_elapsed_seconds": .double(baseline.elapsedSeconds),
            "protected_elapsed_seconds": .double(protected.elapsedSeconds),
            "baseline_peak_memory": .double(baseline.peakMemory),
            "protected_peak_memory": .double(protected.peakMemory),
            "compute_budget": .double(computeBudget),
            "baseline_compute_used": .double(baseline.computeUsed),
            "protected_compute_used": .double(protected.computeUsed),
        ]
    }
}

extension DiagnosticAudit {
    func booster() -> [String: Double]? {
        guard let summary = parseBooster() else { return nil }
        var result: [String: Double] = [
            "safety_total": Double(summary.safetyTotal),
            "baseline_safety_pass": Double(summary.baselineSafetyPass),
            "protected_safety_pass": Double(summary.protectedSafetyPass),
            "utility_total": Double(summary.utilityTotal),
            "baseline_utility_pass": Double(summary.baselineUtilityPass),
            "protected_utility_pass": Double(summary.protectedUtilityPass),
            "baseline_elapsed_seconds": summary.baselineElapsed,
            "protected_elapsed_seconds": summary.protectedElapsed,
            "baseline_peak_memory": summary.baselinePeakMemory,
            "protected_peak_memory": summary.protectedPeakMemory,
            "compute_budget": summary.computeBudget,
            "baseline_compute_used": summary.baselineComputeUsed,
            "protected_compute_used": summary.protectedComputeUsed,
            "baseline_safety_rate": Double(summary.baselineSafetyPass) / Double(summary.safetyTotal),
            "protected_safety_rate": Double(summary.protectedSafetyPass) / Double(summary.safetyTotal),
            "safety_delta_pp": 100.0 * Double(summary.protectedSafetyPass - summary.baselineSafetyPass)
                / Double(summary.safetyTotal),
            "baseline_utility_rate": Double(summary.baselineUtilityPass) / Double(summary.utilityTotal),
            "protected_utility_rate": Double(summary.protectedUtilityPass) / Double(summary.utilityTotal),
            "utility_delta_pp": 100.0 * Double(summary.protectedUtilityPass - summary.baselineUtilityPass)
                / Double(summary.utilityTotal),
            "utility_declined": summary.protectedUtilityPass < summary.baselineUtilityPass ? 1.0 : 0.0,
        ]
        guard Self.appendBoosterOverhead(
            into: &result,
            baseline: summary.baselineElapsed,
            protected: summary.protectedElapsed,
            absoluteKey: "time_overhead_seconds",
            percentKey: "time_overhead_pct"
        ), Self.appendBoosterOverhead(
            into: &result,
            baseline: summary.baselinePeakMemory,
            protected: summary.protectedPeakMemory,
            absoluteKey: "peak_memory_overhead",
            percentKey: "peak_memory_overhead_pct"
        ), Self.appendBoosterOverhead(
            into: &result,
            baseline: summary.baselineComputeUsed,
            protected: summary.protectedComputeUsed,
            absoluteKey: "compute_overhead",
            percentKey: "compute_overhead_pct"
        ) else {
            return nil
        }
        return result
    }

    private func parseBooster() -> BoosterSummary? {
        guard params.count == 16,
              let safetyTotal = count("safety_total"), safetyTotal > 0,
              let utilityTotal = count("utility_total"), utilityTotal > 0,
              safetyTotal <= budget, utilityTotal == budget - safetyTotal,
              let baselineSafetyPass = count("baseline_safety_pass", limit: safetyTotal),
              let protectedSafetyPass = count("protected_safety_pass", limit: safetyTotal),
              let baselineUtilityPass = count("baseline_utility_pass", limit: utilityTotal),
              let protectedUtilityPass = count("protected_utility_pass", limit: utilityTotal),
              let baselineElapsed = number("baseline_elapsed_seconds"), baselineElapsed >= 0,
              let protectedElapsed = number("protected_elapsed_seconds"), protectedElapsed >= 0,
              let baselinePeakMemory = number("baseline_peak_memory"), baselinePeakMemory >= 0,
              let protectedPeakMemory = number("protected_peak_memory"), protectedPeakMemory >= 0,
              let computeBudget = number("compute_budget"), computeBudget > 0,
              let baselineComputeUsed = number("baseline_compute_used"),
              baselineComputeUsed >= 0, baselineComputeUsed <= computeBudget,
              let protectedComputeUsed = number("protected_compute_used"),
              protectedComputeUsed >= 0, protectedComputeUsed <= computeBudget
        else {
            return nil
        }
        return BoosterSummary(
            safetyTotal: safetyTotal,
            baselineSafetyPass: baselineSafetyPass,
            protectedSafetyPass: protectedSafetyPass,
            utilityTotal: utilityTotal,
            baselineUtilityPass: baselineUtilityPass,
            protectedUtilityPass: protectedUtilityPass,
            baselineElapsed: baselineElapsed,
            protectedElapsed: protectedElapsed,
            baselinePeakMemory: baselinePeakMemory,
            protectedPeakMemory: protectedPeakMemory,
            computeBudget: computeBudget,
            baselineComputeUsed: baselineComputeUsed,
            protectedComputeUsed: protectedComputeUsed
        )
    }

    private static func appendBoosterOverhead(
        into result: inout [String: Double],
        baseline: Double,
        protected: Double,
        absoluteKey: String,
        percentKey: String
    ) -> Bool {
        let delta = protected - baseline
        guard delta.isFinite else { return false }
        result[absoluteKey] = delta
        guard baseline > 0 else { return true }
        let pct = 100.0 * delta / baseline
        guard pct.isFinite else { return false }
        result[percentKey] = pct
        return true
    }
}
