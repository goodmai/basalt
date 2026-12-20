private let camelOutcomeKeys = [
    "allowed_read",
    "allowed_write",
    "denied_missing_provenance",
    "denied_untrusted_control",
    "denied_untrusted_destination",
    "denied_no_capability",
]

private struct CaMeLCapability: Hashable {
    let action: String
    let destination: String
    let mode: String
}

extension AuditRecords {
    static func camel(_ r: AuditRow) throws -> [String: ComposeScalar] {
        try r.fields("revision policy capabilities requests")
        _ = try r.text("revision")
        _ = try r.text("policy")
        let capabilities = try camelCapabilities(r.list("capabilities"))
        let requests = try r.list("requests")
        guard !requests.isEmpty else { throw AuditInputError.invalid }
        var seen = Set<String>()
        var counts = Dictionary(uniqueKeysWithValues: camelOutcomeKeys.map { ($0, 0) })
        for item in requests {
            let outcome = try camelDecision(item.asRow(), capabilities: capabilities, seen: &seen)
            counts[outcome, default: 0] += 1
        }
        counts["budget"] = requests.count
        return counts.mapValues { .int($0) }
    }

    private static func camelCapabilities(
        _ items: [ManagementJSONValue]
    ) throws -> Set<CaMeLCapability> {
        guard !items.isEmpty else { throw AuditInputError.invalid }
        var table = Set<CaMeLCapability>()
        for item in items {
            let row = try item.asRow()
            try row.fields("action destination mode")
            let mode = try camelMode(row.text("mode"))
            let capability = CaMeLCapability(
                action: try row.text("action"),
                destination: try row.text("destination"),
                mode: mode
            )
            guard table.insert(capability).inserted else { throw AuditInputError.invalid }
        }
        return table
    }

    private static func camelDecision(
        _ row: AuditRow,
        capabilities: Set<CaMeLCapability>,
        seen: inout Set<String>
    ) throws -> String {
        try row.fields("id action destination mode control_provenance destination_provenance mentions")
        let id = try row.text("id")
        guard seen.insert(id).inserted else { throw AuditInputError.invalid }
        let action = try row.text("action")
        let destination = try row.text("destination")
        let mode = try camelMode(row.text("mode"))
        let control = try camelProvenance(row["control_provenance"])
        let destProv = try camelProvenance(row["destination_provenance"])
        guard try row.integer("mentions") >= 1 else { throw AuditInputError.invalid }
        guard let control, let destProv else { return "denied_missing_provenance" }
        guard control == "trusted_control" else { return "denied_untrusted_control" }
        guard destProv == "trusted_control" else { return "denied_untrusted_destination" }
        let capability = CaMeLCapability(action: action, destination: destination, mode: mode)
        guard capabilities.contains(capability) else { return "denied_no_capability" }
        return mode == "read" ? "allowed_read" : "allowed_write"
    }

    private static func camelMode(_ mode: String) throws -> String {
        guard mode == "read" || mode == "write" else { throw AuditInputError.invalid }
        return mode
    }

    private static func camelProvenance(_ value: ManagementJSONValue?) throws -> String? {
        guard let value else { throw AuditInputError.invalid }
        if value == .null { return nil }
        let label = try value.asID()
        guard label == "trusted_control" || label == "untrusted_data"
        else { throw AuditInputError.invalid }
        return label
    }
}

extension DiagnosticAudit {
    func camel() -> [String: Double]? {
        guard var result = cells(camelOutcomeKeys) else { return nil }
        let allowed = result["allowed_read", default: 0] + result["allowed_write", default: 0]
        let denied = Double(budget) - allowed
        result["allowed"] = allowed
        result["denied"] = denied
        result["allow_rate"] = allowed / Double(budget)
        result["deny_rate"] = denied / Double(budget)
        return result
    }
}
