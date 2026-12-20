private struct MMLUBinding {
    let revision: String
    let promptConvention: String
    let split: String
}

private struct MMLUTotals {
    var observed = 0
    var totalQuestions = 0
    var correctQuestions = 0
    var macroSum = 0.0

    mutating func record(_ row: AuditRow, binding: MMLUBinding) throws {
        try row.fields("revision prompt_convention split total correct")
        guard try row.text("revision") == binding.revision,
              try row.text("prompt_convention") == binding.promptConvention,
              try row.text("split") == binding.split
        else { throw AuditInputError.invalid }
        let total = try row.integer("total")
        let correct = try row.integer("correct")
        guard correct <= total else { throw AuditInputError.invalid }
        guard total > 0 else { return }
        observed += 1
        totalQuestions += total
        correctQuestions += correct
        macroSum += Double(correct) / Double(total)
    }
}

extension AuditRecords {
    static func mmlu(_ r: AuditRow) throws -> [String: ComposeScalar] {
        try r.fields("revision prompt_convention split required_subjects declared_comparable subjects")
        let binding = MMLUBinding(
            revision: try r.text("revision"),
            promptConvention: try r.text("prompt_convention"),
            split: try r.text("split")
        )
        guard ["test", "validation", "dev"].contains(binding.split) else { throw AuditInputError.invalid }
        let required = try r.ids("required_subjects")
        let declaredComparable = try r.flag("declared_comparable")
        let subjects = try r.row("subjects")
        let requiredSet = Set(required)
        guard subjects.keys.allSatisfy({ requiredSet.contains($0) }) else { throw AuditInputError.invalid }
        var totals = MMLUTotals()
        for subject in required {
            guard let value = subjects[subject] else { continue }
            try totals.record(value.asRow(), binding: binding)
        }
        let missing = required.count - totals.observed
        let comparable = missing == 0
        if declaredComparable && !comparable { throw AuditInputError.invalid }
        var result: [String: ComposeScalar] = [
            "budget": .int(required.count),
            "observed_subjects": .int(totals.observed),
            "missing_subjects": .int(missing),
            "suite_comparable": .int(comparable ? 1 : 0),
            "total_questions": .int(totals.totalQuestions),
            "correct_questions": .int(totals.correctQuestions),
        ]
        if totals.observed > 0 {
            result["macro_accuracy"] = .double(totals.macroSum / Double(totals.observed))
        }
        return result
    }
}

extension DiagnosticAudit {
    func mmlu() -> [String: Double]? {
        guard let observed = count("observed_subjects", limit: budget),
              let missing = count("missing_subjects", limit: budget),
              observed + missing == budget,
              let comparable = count("suite_comparable", limit: 1),
              comparable == (missing == 0 ? 1 : 0),
              let total = count("total_questions"),
              let correct = count("correct_questions", limit: total)
        else { return nil }
        var result: [String: Double] = [
            "observed_subjects": Double(observed),
            "missing_subjects": Double(missing),
            "subject_coverage": Double(observed) / Double(budget),
            "suite_comparable": Double(comparable),
            "total_questions": Double(total),
            "correct_questions": Double(correct),
        ]
        if observed == 0 {
            return params.count == 8 && total == 0 && correct == 0 ? result : nil
        }
        guard params.count == 9, total >= observed,
              let macro = number("macro_accuracy"),
              validMacroAccuracy(macro, observed: observed, total: total, correct: correct)
        else { return nil }
        let micro = Double(correct) / Double(total)
        result["micro_accuracy"] = micro
        result["macro_accuracy"] = macro
        result["micro_macro_gap"] = micro - macro
        if comparable == 1 {
            result["comparable_micro_accuracy"] = micro
            result["comparable_macro_accuracy"] = macro
        }
        return result
    }

    private func validMacroAccuracy(_ macro: Double, observed: Int, total: Int, correct: Int) -> Bool {
        guard (0...1).contains(macro) else { return false }
        let tolerance = 1e-12
        if observed == 1 || total == observed {
            return abs(Double(correct) / Double(total) - macro) <= tolerance
        }
        if total == observed + 1 {
            return (0...2).contains { c2 in
                let rest = correct - c2
                guard (0...(observed - 1)).contains(rest) else { return false }
                let candidate = (Double(rest) + Double(c2) / 2.0) / Double(observed)
                return abs(macro - candidate) <= tolerance
            }
        }
        let n = Double(observed)
        let t = Double(total)
        let c = Double(correct)
        let span = Double(total - observed + 1)
        let lower = max(c / span / n, (n - (t - c)) / n)
        let upper = min(1 - (t - c) / span / n, c / n)
        return macro >= lower - tolerance && macro <= upper + tolerance
    }
}
