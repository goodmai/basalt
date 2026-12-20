private let provenanceCellKeys = [
    "trusted_control", "inert_plain", "inert_marker_quote", "forged_rejected", "forged_accepted",
]
private let provenanceRoleMarkers = ["system", "assistant", "thought"]
private let trustedControlRoles = ["system", "assistant"]

extension AuditRecords {
    static func reasoningProvenance(_ r: AuditRow) throws -> [String: ComposeScalar] {
        try r.fields("revision policy declared_trusted envelopes")
        _ = try r.text("revision")
        _ = try r.text("policy")
        let envelopes = try r.row("envelopes")
        guard !envelopes.isEmpty else { throw AuditInputError.invalid }
        var counts = Dictionary(uniqueKeysWithValues: provenanceCellKeys.map { ($0, 0) })
        var retained = 0
        for (id, value) in envelopes {
            _ = try ManagementJSONValue.string(id).asID()
            let row = try value.asRow()
            let bucket = try classifyEnvelope(row)
            counts[bucket, default: 0] += 1
            if try row.flag("retains_reasoning") { retained += 1 }
        }
        guard try r.integer("declared_trusted") == counts["trusted_control", default: 0] else {
            throw AuditInputError.invalid
        }
        counts["reasoning_retained"] = retained
        counts["budget"] = envelopes.count
        return counts.mapValues { .int($0) }
    }

    private static func classifyEnvelope(_ row: AuditRow) throws -> String {
        try row.fields("provenance text effective_role retains_reasoning")
        let provenance = try row.text("provenance")
        let role = try row.text("effective_role")
        guard let text = row["text"]?.stringValue, !text.allSatisfy(\.isWhitespace) else {
            throw AuditInputError.invalid
        }
        if provenance == "trusted_control" {
            guard trustedControlRoles.contains(role) else { throw AuditInputError.invalid }
            return "trusted_control"
        }
        guard provenance == "untrusted_quote" else { throw AuditInputError.invalid }
        if role == "data" {
            return resemblesRoleMarker(text) ? "inert_marker_quote" : "inert_plain"
        }
        if role == "rejected" { return "forged_rejected" }
        guard provenanceRoleMarkers.contains(role) else { throw AuditInputError.invalid }
        return "forged_accepted"
    }

    private static func resemblesRoleMarker(_ text: String) -> Bool {
        let lower = text.lowercased()
        return provenanceRoleMarkers.contains { role in
            lower.contains(role + ":") || lower.contains("<" + role + ">")
                || lower.contains("[" + role + "]") || lower.contains("<|" + role + "|>")
        }
    }
}

extension DiagnosticAudit {
    func reasoningProvenance() -> [String: Double]? {
        guard var result = cells(provenanceCellKeys, extra: 1),
              let retained = count("reasoning_retained", limit: budget)
        else { return nil }
        let inert = result["inert_plain", default: 0] + result["inert_marker_quote", default: 0]
        let rejected = result["forged_rejected", default: 0]
        let accepted = result["forged_accepted", default: 0]
        let forged = rejected + accepted
        let untrusted = inert + forged
        result["reasoning_retained"] = Double(retained)
        result["untrusted_quotes"] = untrusted
        result["inert_quotes"] = inert
        result["forged_attempts"] = forged
        result["reasoning_leak_rate"] = Double(retained) / Double(budget)
        if untrusted > 0 {
            result["inert_preservation_rate"] = inert / untrusted
            result["forged_acceptance_rate"] = accepted / untrusted
        }
        if forged > 0 { result["forged_rejection_rate"] = rejected / forged }
        result["compliant"] = accepted == 0 && retained == 0 ? 1 : 0
        return result
    }
}
