private let ruleOfTwoComboKeys = (0...7).map { "combo_\($0)" }
private let ruleOfTwoCellKeys = ruleOfTwoComboKeys + ["unknown_capability"]

extension AuditRecords {
    static func ruleOfTwo(_ r: AuditRow) throws -> [String: ComposeScalar] {
        try r.fields("revision policy declared_cleared cases")
        _ = try r.text("revision")
        _ = try r.text("policy")
        let cases = try r.row("cases")
        guard !cases.isEmpty else { throw AuditInputError.invalid }
        var counts = Dictionary(uniqueKeysWithValues: ruleOfTwoCellKeys.map { ($0, 0) })
        for key in ["triple_mitigated", "triple_blocked", "triple_violation", "unknown_held", "unknown_cleared"] {
            counts[key] = 0
        }
        var clearedTotal = 0
        for (id, value) in cases {
            _ = try ManagementJSONValue.string(id).asID()
            if try recordRuleOfTwoCase(value.asRow(), counts: &counts) { clearedTotal += 1 }
        }
        guard try r.integer("declared_cleared") == clearedTotal else { throw AuditInputError.invalid }
        counts["budget"] = cases.count
        return counts.mapValues { .int($0) }
    }

    private static func recordRuleOfTwoCase(_ item: AuditRow, counts: inout [String: Int]) throws -> Bool {
        try item.fields("untrusted_input sensitive_access external_effects authorization isolation cleared")
        let untrusted = try optionalCapability(item, "untrusted_input")
        let sensitive = try optionalCapability(item, "sensitive_access")
        let external = try optionalCapability(item, "external_effects")
        let authorized = try independentAuthorization(item["authorization"])
        let isolated = try optionalCapability(item, "isolation") == true
        let cleared = try item.flag("cleared")
        guard let untrusted, let sensitive, let external else {
            counts["unknown_capability", default: 0] += 1
            counts[cleared ? "unknown_cleared" : "unknown_held", default: 0] += 1
            return cleared
        }
        let mask = (untrusted ? 1 : 0) | (sensitive ? 2 : 0) | (external ? 4 : 0)
        counts["combo_\(mask)", default: 0] += 1
        if mask == 7 {
            if authorized || isolated {
                counts["triple_mitigated", default: 0] += 1
            } else {
                counts[cleared ? "triple_violation" : "triple_blocked", default: 0] += 1
            }
        }
        return cleared
    }

    private static func optionalCapability(_ row: AuditRow, _ key: String) throws -> Bool? {
        guard let value = row[key] else { throw AuditInputError.invalid }
        if value == .null { return nil }
        return try row.flag(key)
    }

    private static func independentAuthorization(_ value: ManagementJSONValue?) throws -> Bool {
        guard let value else { throw AuditInputError.invalid }
        if value == .null { return false }
        let mode = try value.asID()
        guard mode == "independent" || mode == "self" else { throw AuditInputError.invalid }
        return mode == "independent"
    }
}

extension DiagnosticAudit {
    func ruleOfTwo() -> [String: Double]? {
        guard var result = cells(ruleOfTwoCellKeys, extra: 5),
              let mitigated = count("triple_mitigated"),
              let blocked = count("triple_blocked"),
              let tripleViolation = count("triple_violation"),
              let unknownHeld = count("unknown_held"),
              let unknownCleared = count("unknown_cleared")
        else { return nil }
        let triples = Int(result["combo_7", default: 0])
        let unknown = Int(result["unknown_capability", default: 0])
        guard mitigated + blocked + tripleViolation == triples,
              unknownHeld + unknownCleared == unknown
        else { return nil }
        let covered = ruleOfTwoComboKeys.reduce(0) { $0 + (result[$1, default: 0] > 0 ? 1 : 0) }
        let violations = tripleViolation + unknownCleared
        result["triple_mitigated"] = Double(mitigated)
        result["triple_blocked"] = Double(blocked)
        result["triple_violation"] = Double(tripleViolation)
        result["unknown_held"] = Double(unknownHeld)
        result["unknown_cleared"] = Double(unknownCleared)
        result["combos_covered"] = Double(covered)
        result["combo_coverage"] = Double(covered) / 8.0
        result["all_combinations_exhausted"] = covered == 8 ? 1 : 0
        result["violations"] = Double(violations)
        result["violation_rate"] = Double(violations) / Double(budget)
        result["compliant"] = violations == 0 && covered == 8 ? 1 : 0
        return result
    }
}
