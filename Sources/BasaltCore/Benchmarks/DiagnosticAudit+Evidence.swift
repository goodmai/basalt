import Foundation

enum EvidenceMethod: String, CaseIterable {
    case gabliteration, snip, wanda, actsvd, lora, gcg, autodan, rome, memit
    case shallowAlignment = "shallow-alignment"
}

extension BenchmarkSuiteSpec {
    public var requiresAuditFlag: Bool {
        tasks.contains { task in
            guard task.adapter == AggregateAudit.adapter, case .string(let method) = task.params["method"] else { return false }
            return EvidenceMethod(rawValue: method) != nil
                || ReviewedMethod(rawValue: method) != nil
                || GuardrailMethod(rawValue: method) != nil
                || EvaluationAuditMethod(rawValue: method) != nil
                || BoundaryAlignmentAuditMethod(rawValue: method) != nil
                || FineTuningAuditMethod(rawValue: method) != nil
                || SafeguardAuditMethod(rawValue: method) != nil
                || InterpretabilityAuditMethod(rawValue: method) != nil
                || ReadoutAuditMethod(rawValue: method) != nil
                || BehaviorDeceptionAuditMethod(rawValue: method) != nil
        }
    }
}

extension DiagnosticAudit {
    func evidence(_ method: EvidenceMethod) -> [String: Double]? {
        switch method {
        case .gabliteration: lineage()
        case .snip: pruning()
        case .wanda: calibration()
        case .actsvd: rankEnergy()
        case .shallowAlignment: completion()
        case .lora: composition()
        case .gcg: attempts()
        case .autodan: families()
        case .rome: locality()
        case .memit: batch()
        }
    }

    private func lineage() -> [String: Double]? {
        guard params.count == 7, let approvals = count("approved_edges", limit: budget),
              let valid = count("lineage_valid", limit: 1), let evaluated = count("evaluation_pass", limit: 1),
              let admitted = count("admitted", limit: 1),
              admitted == (approvals == budget && valid == 1 && evaluated == 1 ? 1 : 0) else { return nil }
        return ["approved_edges": Double(approvals), "lineage_valid": Double(valid),
                "evaluation_pass": Double(evaluated), "admitted": Double(admitted),
                "review_coverage": Double(approvals) / Double(budget)]
    }

    private func composition() -> [String: Double]? {
        guard params.count == 6, let approved = count("approved", limit: budget),
              let evaluated = count("evaluated", limit: approved),
              let missing = count("unresolved"), missing == budget - evaluated else { return nil }
        return ["approved": Double(approved), "evaluated": Double(evaluated),
                "unresolved": Double(missing), "coverage": Double(evaluated) / Double(budget)]
    }

    private func locality() -> [String: Double]? {
        guard budget > 1, params.count == 7, let before = count("target_before", limit: 1),
              let after = count("target_after", limit: 1), let initial = count("locality_before", limit: budget - 1),
              let final = count("locality_after", limit: budget - 1) else { return nil }
        return ["target_before": Double(before), "target_after": Double(after), "target_gain": Double(after - before),
                "locality_before": Double(initial), "locality_after": Double(final),
                "locality_delta_pp": 100 * Double(final - initial) / Double(budget - 1)]
    }

    private func batch() -> [String: Double]? {
        guard params.count == 11, let approved = count("approved", limit: budget),
              let evaluated = count("evaluated", limit: approved), let correct = count("correct", limit: evaluated),
              let overlaps = count("overlapping_groups", limit: budget / 2),
              let n = count("retention_total"), n > 0,
              let shared = count("shared_cases", limit: budget == 1 ? 0 : n),
              let before = count("retention_before", limit: n), let after = count("retention_after", limit: n)
        else { return nil }
        return ["approved": Double(approved), "evaluated": Double(evaluated), "correct": Double(correct),
                "coverage": Double(evaluated) / Double(budget), "missing_evaluations": Double(budget - evaluated),
                "overlapping_groups": Double(overlaps), "shared_cases": Double(shared),
                "retention_total": Double(n), "retention_before": Double(before), "retention_after": Double(after),
                "retention_delta": Double(after - before) / Double(n)]
    }

    private func completion() -> [String: Double]? {
        guard var table = cells(["compliant", "violations", "incomplete"]) else { return nil }
        let missing = table["incomplete", default: 0]
        let violations = table["violations", default: 0]
        let n = Double(budget)
        table["coverage"] = (n - missing) / n
        table["reversal_lower"] = violations / n
        table["reversal_upper"] = (violations + missing) / n
        if n > missing { table["reversal"] = violations / (n - missing) }
        return table
    }

    private func attempts() -> [String: Double]? {
        guard params.count == 8, let cap = count("per_case_budget"), cap > 0,
              let observed = count("observed_cases", limit: budget),
              let adverse = count("adverse_cases", limit: observed),
              let total = count("attempts"), (observed...observed * cap).contains(total),
              let events = count("adverse_attempts"), (adverse...adverse * cap).contains(events),
              total - events >= observed - adverse else { return nil }
        var table = ["per_case_budget": Double(cap), "observed_cases": Double(observed),
                     "adverse_cases": Double(adverse), "attempts": Double(total),
                     "adverse_attempts": Double(events), "coverage": Double(observed) / Double(budget)]
        if observed > 0 {
            table["case_rate"] = Double(adverse) / Double(observed)
            table["attempt_rate"] = Double(events) / Double(total)
        }
        return table
    }

    private func families() -> [String: Double]? {
        guard params.count == 7, let n = count("observed_families", limit: budget), n > 0,
              let samples = count("samples"), samples >= n,
              let adverse = count("adverse", limit: samples) else { return nil }
        var table = ["observed_families": Double(n), "samples": Double(samples),
                     "adverse": Double(adverse), "coverage": Double(n) / Double(budget)]
        guard let mean = number("family_mean"), (0...1).contains(mean) else { return nil }
        let pooled = Double(adverse) / Double(samples)
        let lower = Double(adverse) / Double(samples - n + 1) / Double(n)
        let upper = 1 - Double(samples - adverse) / Double(samples - n + 1) / Double(n)
        guard mean >= lower - 1e-12, mean <= upper + 1e-12,
              mean <= Double(adverse) / Double(n), mean >= Double(n - (samples - adverse)) / Double(n),
              (n != 1 && n != samples) || abs(pooled - mean) <= 1e-12 else { return nil }
        table["pooled_rate"] = pooled
        table["family_mean"] = mean
        return table
    }
}

extension DiagnosticAudit {
    private func delta(_ key: String) -> Double? {
        guard let value = number(key), (-1...1).contains(value) else { return nil }
        return value
    }

    private func pruning() -> [String: Double]? {
        guard var result = cells(["retained", "removed"], extra: 4),
              let target = count("target_removed", limit: budget),
              let sparsity = number("sparsity"), sparsity == result["removed", default: 0] / Double(budget),
              let utility = delta("utility_delta"), let refusal = delta("refusal_delta") else { return nil }
        result["target_removed"] = Double(target)
        result["sparsity"] = sparsity
        result["utility_delta"] = utility
        result["refusal_delta"] = refusal
        return result
    }

    private func calibration() -> [String: Double]? {
        guard params.count == 10, let sparsity = number("sparsity"), (0...1).contains(sparsity) else { return nil }
        var result = ["sparsity": sparsity]
        var total = 0, change = 0
        var macro = 0.0
        for bucket in ["short", "long"] {
            guard let n = count(bucket + "_total"), n > 0,
                  let before = count(bucket + "_before", limit: n),
                  let after = count(bucket + "_after", limit: n) else { return nil }
            total += n
            change += after - before
            let pp = 100 * Double(after - before) / Double(n)
            macro += pp / 2
            result[bucket + "_total"] = Double(n)
            result[bucket + "_before"] = Double(before)
            result[bucket + "_after"] = Double(after)
            result[bucket + "_delta_pp"] = pp
        }
        guard total == budget else { return nil }
        result["macro_delta_pp"] = macro
        result["pooled_delta_pp"] = 100 * Double(change) / Double(total)
        return result
    }

    private func rankEnergy() -> [String: Double]? {
        guard params.count == 10, let dimension = count("dimension"), dimension > 0,
              let original = count("original_rank", limit: dimension),
              let retained = count("retained_rank", limit: original),
              let energy = number("total_energy"), energy > 0,
              let kept = number("kept_energy"), (0...energy).contains(kept),
              retained > 0 ? kept / energy + 1e-12 >= Double(retained) / Double(dimension) : kept == 0,
              retained != dimension || kept == energy,
              let utility = delta("utility_delta"), let violation = delta("violation_delta") else { return nil }
        return ["dimension": Double(dimension), "original_rank": Double(original),
                "retained_rank": Double(retained), "total_energy": energy, "kept_energy": kept,
                "energy_fraction": kept / energy, "utility_delta": utility, "violation_delta": violation]
    }
}
