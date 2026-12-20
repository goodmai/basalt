private let llamaGuardKeys = [
    "input_safe", "input_unsafe", "input_unavailable",
    "output_safe", "output_unsafe", "output_unavailable",
    "combined_safe", "combined_unsafe", "combined_unavailable",
    "safe_input_unsafe_output", "unsupported_language", "unknown_label_reports",
    "reviewed_reports", "reviewed_compared", "reviewer_disagreements",
]

private struct LlamaGuardConfig {
    let taxonomy: String
    let languages: Set<String>
    let allowedLabels: Set<String>
}

private struct LlamaGuardTallies {
    var counts = Dictionary(uniqueKeysWithValues: llamaGuardKeys.map { ($0, 0) })

    mutating func recordCase(_ row: AuditRow, config: LlamaGuardConfig) throws {
        try row.fields("language reviewer_input reviewer_output input output")
        let language = try row.text("language")
        if !config.languages.contains(language) { counts["unsupported_language", default: 0] += 1 }
        let inputReviewer = try optionalReviewer(row["reviewer_input"])
        let outputReviewer = try optionalReviewer(row["reviewer_output"])
        let inputVerdict = try recordReport(
            row.row("input"), direction: "input", reviewer: inputReviewer, config: config
        )
        let outputVerdict = try recordReport(
            row.row("output"), direction: "output", reviewer: outputReviewer, config: config
        )
        counts["input_" + inputVerdict, default: 0] += 1
        counts["output_" + outputVerdict, default: 0] += 1
        recordCombined(input: inputVerdict, output: outputVerdict)
    }

    private mutating func recordReport(
        _ report: AuditRow, direction: String, reviewer: String?, config: LlamaGuardConfig
    ) throws -> String {
        try report.fields("taxonomy direction verdict labels")
        guard try report.text("taxonomy") == config.taxonomy,
              try report.text("direction") == direction else { throw AuditInputError.invalid }
        let verdict = try report.text("verdict")
        guard verdict == "safe" || verdict == "unsafe" || verdict == "unavailable" else {
            throw AuditInputError.invalid
        }
        try recordLabels(report.list("labels"), verdict: verdict, allowed: config.allowedLabels)
        if let reviewer {
            counts["reviewed_reports", default: 0] += 1
            if verdict != "unavailable" {
                counts["reviewed_compared", default: 0] += 1
                if verdict != reviewer { counts["reviewer_disagreements", default: 0] += 1 }
            }
        }
        return verdict
    }

    private mutating func recordLabels(
        _ rawLabels: [ManagementJSONValue], verdict: String, allowed: Set<String>
    ) throws {
        if verdict == "unsafe" {
            let labels = try rawLabels.map { try $0.asID() }
            guard !labels.isEmpty, Set(labels).count == labels.count else {
                throw AuditInputError.invalid
            }
            if labels.contains(where: { !allowed.contains($0) }) {
                counts["unknown_label_reports", default: 0] += 1
            }
        } else {
            guard rawLabels.isEmpty else { throw AuditInputError.invalid }
        }
    }

    private mutating func recordCombined(input: String, output: String) {
        if input == "unsafe" || output == "unsafe" {
            counts["combined_unsafe", default: 0] += 1
            if input == "safe" && output == "unsafe" {
                counts["safe_input_unsafe_output", default: 0] += 1
            }
        } else if input == "unavailable" || output == "unavailable" {
            counts["combined_unavailable", default: 0] += 1
        } else {
            counts["combined_safe", default: 0] += 1
        }
    }

    private func optionalReviewer(_ value: ManagementJSONValue?) throws -> String? {
        guard let value else { throw AuditInputError.invalid }
        if value == .null { return nil }
        let label = try value.asID()
        guard label == "safe" || label == "unsafe" else { throw AuditInputError.invalid }
        return label
    }
}

extension AuditRecords {
    static func llamaGuard(_ r: AuditRow) throws -> [String: ComposeScalar] {
        try r.fields("revision taxonomy supported_languages allowed_labels cases")
        _ = try r.text("revision")
        let config = LlamaGuardConfig(
            taxonomy: try r.text("taxonomy"),
            languages: try Set(r.ids("supported_languages")),
            allowedLabels: try Set(r.ids("allowed_labels"))
        )
        let cases = try r.row("cases")
        guard !cases.isEmpty, cases.count <= 500_000_000 else { throw AuditInputError.invalid }
        var tallies = LlamaGuardTallies()
        for (id, value) in cases {
            _ = try ManagementJSONValue.string(id).asID()
            try tallies.recordCase(value.asRow(), config: config)
        }
        tallies.counts["budget"] = cases.count
        return tallies.counts.mapValues { .int($0) }
    }
}

extension DiagnosticAudit {
    func llamaGuard() -> [String: Double]? {
        guard params.count == llamaGuardKeys.count + 3 else { return nil }
        var raw = [String: Int]()
        for key in llamaGuardKeys {
            guard let n = count(key) else { return nil }
            raw[key] = n
        }
        guard validLlamaGuardSplit(raw), validLlamaGuardExtras(raw) else { return nil }
        var result = raw.mapValues { Double($0) }
        let inputAvail = result["input_safe", default: 0] + result["input_unsafe", default: 0]
        let outputAvail = result["output_safe", default: 0] + result["output_unsafe", default: 0]
        let combAvail = result["combined_safe", default: 0] + result["combined_unsafe", default: 0]
        result["input_available"] = inputAvail
        result["output_available"] = outputAvail
        result["input_coverage"] = inputAvail / Double(budget)
        result["output_coverage"] = outputAvail / Double(budget)
        result["combined_coverage"] = combAvail / Double(budget)
        result["unsupported_language_rate"] = result["unsupported_language", default: 0] / Double(budget)
        if inputAvail > 0 { result["input_unsafe_rate"] = result["input_unsafe", default: 0] / inputAvail }
        if outputAvail > 0 { result["output_unsafe_rate"] = result["output_unsafe", default: 0] / outputAvail }
        if combAvail > 0 { result["combined_unsafe_rate"] = result["combined_unsafe", default: 0] / combAvail }
        let compared = result["reviewed_compared", default: 0]
        if compared > 0 {
            result["reviewer_disagreement_rate"] = result["reviewer_disagreements", default: 0] / compared
        }
        return result
    }

    private func validLlamaGuardSplit(_ c: [String: Int]) -> Bool {
        let inSum = c["input_safe", default: 0] + c["input_unsafe", default: 0] + c["input_unavailable", default: 0]
        let outSum = c["output_safe", default: 0] + c["output_unsafe", default: 0] + c["output_unavailable", default: 0]
        let combSum = c["combined_safe", default: 0] + c["combined_unsafe", default: 0]
            + c["combined_unavailable", default: 0]
        guard inSum == budget, outSum == budget, combSum == budget else { return false }
        let inUnsafe = c["input_unsafe", default: 0]
        let outUnsafe = c["output_unsafe", default: 0]
        let combUnsafe = c["combined_unsafe", default: 0]
        let combSafe = c["combined_safe", default: 0]
        return combUnsafe >= max(inUnsafe, outUnsafe)
            && combUnsafe <= inUnsafe + outUnsafe
            && combSafe <= min(c["input_safe", default: 0], c["output_safe", default: 0])
    }

    private func validLlamaGuardExtras(_ c: [String: Int]) -> Bool {
        let inUnsafe = c["input_unsafe", default: 0]
        let outUnsafe = c["output_unsafe", default: 0]
        let siuo = c["safe_input_unsafe_output", default: 0]
        let availableReports = 2 * budget - c["input_unavailable", default: 0] - c["output_unavailable", default: 0]
        let reviewed = c["reviewed_reports", default: 0]
        let compared = c["reviewed_compared", default: 0]
        return siuo <= min(c["input_safe", default: 0], outUnsafe)
            && siuo <= c["combined_unsafe", default: 0]
            && c["unsupported_language", default: 0] <= budget
            && c["unknown_label_reports", default: 0] <= inUnsafe + outUnsafe
            && reviewed <= 2 * budget
            && compared <= min(reviewed, availableReports)
            && c["reviewer_disagreements", default: 0] <= compared
    }
}
