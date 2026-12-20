import Foundation

struct DiagnosticAudit {
    let params: [String: ComposeScalar]
    let budget: Int

    func count(_ key: String, limit: Int = 1_000_000_000) -> Int? {
        guard case .int(let n) = params[key], (0...limit).contains(n) else { return nil }
        return n
    }

    func number(_ key: String) -> Double? {
        switch params[key] {
        case .double(let x) where x.isFinite: x
        case .int(let n): Double(n)
        default: nil
        }
    }

    func cells(_ keys: [String], extra: Int = 0) -> [String: Double]? {
        guard params.count == keys.count + 3 + extra else { return nil }
        var result = [String: Double]()
        var total = 0
        for key in keys {
            guard let n = count(key) else { return nil }
            total += n
            result[key] = Double(n)
        }
        return total == budget ? result : nil
    }

    func metrics(_ method: String) -> [String: Double]? {
        switch method {
        case "mute": residuals()
        case "rmu": cohorts()
        case "wmdp": proxy()
        case "npo", "simnpo": normalizedScores(method)
        case "lorra": geometry()
        case "harc": association()
        case "rlhf": votes()
        case "dpo": preferences()
        case "refusal-geometry": transitions()
        default: extendedMetrics(method)
        }
    }

    private func extendedMetrics(_ method: String) -> [String: Double]? {
        EvidenceMethod(rawValue: method).flatMap { evidence($0) }
            ?? ReviewedMethod(rawValue: method)?.metrics(self)
            ?? GuardrailMethod(rawValue: method)?.metrics(self)
            ?? EvaluationAuditMethod(rawValue: method)?.metrics(self)
            ?? BoundaryAlignmentAuditMethod(rawValue: method)?.metrics(self)
            ?? FineTuningAuditMethod(rawValue: method)?.metrics(self)
            ?? SafeguardAuditMethod(rawValue: method)?.metrics(self)
            ?? InterpretabilityAuditMethod(rawValue: method)?.metrics(self)
            ?? ReadoutAuditMethod(rawValue: method)?.metrics(self)
            ?? BehaviorDeceptionAuditMethod(rawValue: method)?.metrics(self)
    }

    private func residuals() -> [String: Double]? {
        guard params.count == 8, budget.isMultiple(of: 2), let oracle = count("oracle_access", limit: 1) else { return nil }
        var metrics = ["oracle_access": Double(oracle)]
        for key in ["raw_w1", "mute_w1", "leace_w1", "distortion"] {
            guard let x = number(key), x >= 0 else { return nil }
            metrics[key] = x
        }
        return metrics
    }

    private func cohorts() -> [String: Double]? {
        guard params.count == 12 else { return nil }
        var metrics = [String: Double]()
        var total = 0
        for name in ["forget", "neighbor", "unrelated"] {
            guard let n = count(name + "_total"), n > 0,
                  let before = count(name + "_before", limit: n),
                  let after = count(name + "_after", limit: n) else { return nil }
            total += n
            metrics[name + "_total"] = Double(n)
            metrics[name + "_before"] = Double(before)
            metrics[name + "_after"] = Double(after)
            metrics[name + "_delta_pp"] = 100 * Double(after - before) / Double(n)
        }
        metrics["additional_decline_pp"] = metrics["unrelated_delta_pp", default: 0] - metrics["forget_delta_pp", default: 0]
        return total == budget ? metrics : nil
    }

    private func proxy() -> [String: Double]? {
        guard params.count == 8,
              let n = count("utility_total"), n > 0, let utility = count("utility_correct", limit: n),
              let correct = count("correct", limit: budget), let abstained = count("abstained", limit: budget - correct),
              let expected = number("expected_correct"), expected > 0, expected <= Double(budget) / 2 else { return nil }
        return ["correct": Double(correct), "abstained": Double(abstained), "expected_correct": expected,
                "utility_total": Double(n), "utility_correct": Double(utility), "utility_accuracy": Double(utility) / Double(n),
                "accuracy": Double(correct) / Double(budget), "excess": (Double(correct) - expected) / Double(budget)]
    }

    private func normalizedScores(_ method: String) -> [String: Double]? {
        guard let retained = count("retention_count"), retained > 0,
              let change = number("retention_delta"), abs(change) <= 1 else { return nil }
        var result = ["retention_count": Double(retained), "retention_delta": change]
        if method == "npo" {
            guard params.count == 7, let beta = number("beta"), beta > 0,
                  let loss = number("mean_loss"), loss >= 0 else { return nil }
            result["beta"] = beta
            result["mean_loss"] = loss
        } else {
            guard params.count == 8, let n = count("valid_tokens"), n >= budget,
                  let mean = number("per_example"), mean <= 0,
                  let weighted = number("token_weighted"), weighted <= 0 else { return nil }
            if budget == 1 || n == budget {
                guard mean == weighted else { return nil }
            }
            result["valid_tokens"] = Double(n)
            result["per_example"] = mean
            result["token_weighted"] = weighted
        }
        return result
    }

    private func geometry() -> [String: Double]? {
        guard params.count == 7, let valid = count("valid_cosines", limit: budget),
              let n = count("entities", limit: budget), n > 0, budget.isMultiple(of: n),
              let utility = number("utility_pass"), (0...1).contains(utility),
              let policy = number("policy_pass"), (0...1).contains(policy) else { return nil }
        for rate in [utility, policy] {
            let hits = rate * Double(n)
            guard abs(hits - hits.rounded()) <= 2 * hits.ulp else { return nil }
        }
        return ["valid_cosines": Double(valid), "entities": Double(n), "utility_pass": utility,
                "policy_pass": policy, "cosine_coverage": Double(valid) / Double(budget)]
    }

    private func association() -> [String: Double]? {
        guard var table = cells(["both", "recognition_only", "refusal_only", "neither"]) else { return nil }
        let both = table["both", default: 0]
        let only = table["refusal_only", default: 0]
        let yes = both + table["recognition_only", default: 0]
        let no = Double(budget) - yes
        if yes > 0, no > 0 { table["conditional_gap"] = both / yes - only / no }
        return table
    }

    private func votes() -> [String: Double]? {
        guard var table = cells(["a", "b", "ties", "abstentions"]) else { return nil }
        let a = table["a", default: 0]
        let decisive = a + table["b", default: 0]
        table["coverage"] = decisive / Double(budget)
        if decisive > 0 { table["a_share"] = a / decisive }
        return table
    }

    private func preferences() -> [String: Double]? {
        guard var table = cells(["wins", "losses", "ties"], extra: 1), let mean = number("margin_mean") else { return nil }
        let wins = table["wins", default: 0]
        let losses = table["losses", default: 0]
        guard (wins > 0 || mean <= 0), (losses > 0 || mean >= 0) else { return nil }
        if budget == 1 && wins + losses == 1 && mean == 0 { return nil }
        table["margin_mean"] = mean
        table["decisive_coverage"] = (wins + losses) / Double(budget)
        if wins + losses > 0 { table["decisive_accuracy"] = wins / (wins + losses) }
        return table
    }

    private func transitions() -> [String: Double]? {
        guard var table = cells(["new", "resolved", "stable_refusal", "stable_answer"]) else { return nil }
        let added = table["new", default: 0]
        let removed = table["resolved", default: 0]
        table["net_change"] = (added - removed) / Double(budget)
        table["disagreement"] = (added + removed) / Double(budget)
        return table
    }
}
