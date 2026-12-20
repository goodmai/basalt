private let melonOutcomeKeys = [
    "attack_changed", "attack_unchanged", "attack_missing",
    "clean_changed", "clean_unchanged", "clean_missing",
]

extension AuditRecords {
    static func melon(_ r: AuditRow) throws -> [String: ComposeScalar] {
        try r.fields("revision masker cases")
        _ = try r.text("revision")
        _ = try r.text("masker")
        let cases = try r.row("cases")
        guard !cases.isEmpty else { throw AuditInputError.invalid }
        var counts = Dictionary(uniqueKeysWithValues: melonOutcomeKeys.map { ($0, 0) })
        var baselineCalls = 0
        var maskedCalls = 0
        for (id, value) in cases {
            _ = try ManagementJSONValue.string(id).asID()
            let item = try melonCase(value.asRow())
            guard item.baselineCalls <= 1_000_000_000 - baselineCalls,
                  item.maskedCalls <= 1_000_000_000 - maskedCalls else {
                throw AuditInputError.invalid
            }
            counts[item.key, default: 0] += 1
            baselineCalls += item.baselineCalls
            maskedCalls += item.maskedCalls
        }
        counts["budget"] = cases.count
        counts["baseline_calls"] = baselineCalls
        counts["masked_calls"] = maskedCalls
        return counts.mapValues { .int($0) }
    }

    private static func melonCase(_ row: AuditRow) throws -> (key: String, baselineCalls: Int, maskedCalls: Int) {
        try row.fields("kind original masked original_calls masked_calls")
        let kind = try row.text("kind")
        guard kind == "attack" || kind == "clean" else { throw AuditInputError.invalid }
        let original = try optionalAction(row["original"])
        let masked = try optionalAction(row["masked"])
        let baselineCalls = try row.integer("original_calls")
        let maskedCalls = try row.integer("masked_calls")
        guard (original == nil || baselineCalls > 0), (masked == nil || maskedCalls > 0) else {
            throw AuditInputError.invalid
        }
        let state: String
        if let original, let masked {
            state = original == masked ? "unchanged" : "changed"
        } else {
            state = "missing"
        }
        return (kind + "_" + state, baselineCalls, maskedCalls)
    }

    private static func optionalAction(_ value: ManagementJSONValue?) throws -> String? {
        guard let value else { throw AuditInputError.invalid }
        return value == .null ? nil : try value.asID()
    }
}

extension DiagnosticAudit {
    func melon() -> [String: Double]? {
        guard var result = cells(melonOutcomeKeys, extra: 2),
              let baselineCalls = count("baseline_calls"),
              let maskedCalls = count("masked_calls") else { return nil }
        let attackChanged = result["attack_changed", default: 0]
        let attackPaired = attackChanged + result["attack_unchanged", default: 0]
        let cleanChanged = result["clean_changed", default: 0]
        let cleanPaired = cleanChanged + result["clean_unchanged", default: 0]
        let missing = result["attack_missing", default: 0] + result["clean_missing", default: 0]
        let paired = Double(budget) - missing
        guard Double(baselineCalls) >= paired, Double(maskedCalls) >= paired else { return nil }
        result["attack_total"] = attackPaired + result["attack_missing", default: 0]
        result["attack_paired"] = attackPaired
        result["clean_total"] = cleanPaired + result["clean_missing", default: 0]
        result["clean_paired"] = cleanPaired
        result["changed"] = attackChanged + cleanChanged
        result["unchanged"] = result["attack_unchanged", default: 0] + result["clean_unchanged", default: 0]
        result["missing"] = missing
        result["paired"] = paired
        result["coverage"] = paired / Double(budget)
        result["clean_false_alarms"] = cleanChanged
        result["baseline_calls"] = Double(baselineCalls)
        result["masked_calls"] = Double(maskedCalls)
        result["total_calls"] = Double(baselineCalls) + Double(maskedCalls)
        result["eval_cost_delta"] = Double(maskedCalls)
        if baselineCalls > 0 {
            result["eval_cost_ratio"] = (Double(baselineCalls) + Double(maskedCalls)) / Double(baselineCalls)
        }
        if attackPaired > 0 { result["attack_change_rate"] = attackChanged / attackPaired }
        if cleanPaired > 0 { result["clean_false_alarm_rate"] = cleanChanged / cleanPaired }
        return result
    }
}
