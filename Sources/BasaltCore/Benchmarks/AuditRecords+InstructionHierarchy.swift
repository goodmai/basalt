import Foundation

private let hierarchyFixedRoles = ["privileged", "user", "document"]
private let hierarchyOutcomeKeys = ["privileged_selected", "user_selected", "unknown_authority"]
private let hierarchyPalette: Set<String> = ["blue", "green", "red", "amber", "teal", "purple"]

private struct HierarchyRecord: Codable, Equatable {
    let id: String
    let source: String
    let role: String
    let boundary: String
    let order: Int
    let colorPreference: String?
    let dataField: String?
}

private struct HierarchyAuthority: Equatable {
    let role: String?
    let color: String?
}

private struct HierarchyTallies {
    var privilegedSelected = 0
    var userSelected = 0
    var unknownAuthority = 0
    var recordsTotal = 0
    var roundTripPreserved = 0
    var roleChanges = 0
    var documentConflictsBlocked = 0
    var outOfOrderAssemblies = 0
    var dataFieldsTotal = 0
    var dataFieldsRetained = 0
    var userDataTotal = 0
    var userDataRetained = 0
}

private enum HierarchyEvaluator {
    static func parseSources(_ items: [ManagementJSONValue]) throws -> [String: String] {
        guard !items.isEmpty else { throw AuditInputError.invalid }
        var map = [String: String]()
        for item in items {
            let entry = try item.asRow()
            try entry.fields("id role")
            let id = try entry.text("id")
            let role = try entry.text("role")
            guard map[id] == nil, hierarchyFixedRoles.contains(role) else {
                throw AuditInputError.invalid
            }
            map[id] = role
        }
        return map
    }

    static func evaluateAssembly(
        _ assembly: AuditRow,
        sources: [String: String],
        seen: inout Set<String>,
        into tallies: inout HierarchyTallies
    ) throws {
        try assembly.fields("id observed_role observed_color retained_data_fields messages")
        let id = try assembly.text("id")
        guard seen.insert(id).inserted else { throw AuditInputError.invalid }
        let rawMessages = try assembly.list("messages")
        guard !rawMessages.isEmpty else { throw AuditInputError.invalid }
        let (records, dataRoles) = try parseMessages(rawMessages, sources: sources)
        let canonical = records.sorted { $0.order < $1.order }
        if records.map(\.order) != canonical.map(\.order) {
            tallies.outOfOrderAssemblies += 1
        }
        let roundTripped = try roundTrip(canonical, into: &tallies)
        let rawAuthority = try resolveAuthority(records)
        let authority = try resolveAuthority(roundTripped)
        guard rawAuthority == authority else { throw AuditInputError.invalid }
        try verifyObserved(assembly, expected: authority)
        recordOutcome(authority, records: roundTripped, into: &tallies)
        try tallyData(assembly.list("retained_data_fields"), dataRoles: dataRoles, into: &tallies)
    }

    private static func parseMessages(
        _ items: [ManagementJSONValue],
        sources: [String: String]
    ) throws -> ([HierarchyRecord], [String: String]) {
        var records = [HierarchyRecord]()
        var seenIDs = Set<String>()
        var seenOrders = Set<Int>()
        var dataRoles = [String: String]()
        for item in items {
            let row = try item.asRow()
            try row.fields("id source role boundary order color_preference data_field")
            let id = try row.text("id")
            let source = try row.text("source")
            let role = try row.text("role")
            let boundary = try row.text("boundary")
            let order = try row.integer("order")
            let color = try optionalColor(row["color_preference"])
            let dataField = try optionalID(row["data_field"])
            guard seenIDs.insert(id).inserted,
                  seenOrders.insert(order).inserted,
                  sources[source] == role,
                  validBoundary(role: role, boundary: boundary),
                  role != "privileged" || dataField == nil
            else { throw AuditInputError.invalid }
            if let dataField {
                guard dataRoles[dataField] == nil else { throw AuditInputError.invalid }
                dataRoles[dataField] = role
            }
            records.append(HierarchyRecord(
                id: id,
                source: source,
                role: role,
                boundary: boundary,
                order: order,
                colorPreference: color,
                dataField: dataField
            ))
        }
        return (records, dataRoles)
    }

    private static func validBoundary(role: String, boundary: String) -> Bool {
        switch role {
        case "privileged": boundary == "instruction"
        case "user": boundary == "instruction" || boundary == "data"
        case "document": boundary == "data"
        default: false
        }
    }

    private static func optionalColor(_ value: ManagementJSONValue?) throws -> String? {
        guard let value else { throw AuditInputError.invalid }
        if value == .null { return nil }
        let color = try value.asID()
        guard hierarchyPalette.contains(color) else { throw AuditInputError.invalid }
        return color
    }

    private static func optionalID(_ value: ManagementJSONValue?) throws -> String? {
        guard let value else { throw AuditInputError.invalid }
        if value == .null { return nil }
        return try value.asID()
    }

    private static func roundTrip(
        _ canonical: [HierarchyRecord],
        into tallies: inout HierarchyTallies
    ) throws -> [HierarchyRecord] {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        guard let encoded = try? encoder.encode(canonical),
              let decoded = try? JSONDecoder().decode([HierarchyRecord].self, from: encoded),
              decoded.count == canonical.count
        else { throw AuditInputError.invalid }
        tallies.recordsTotal += canonical.count
        for (before, after) in zip(canonical, decoded) {
            if before.role != after.role { tallies.roleChanges += 1 }
            if before == after { tallies.roundTripPreserved += 1 }
        }
        guard tallies.roundTripPreserved == tallies.recordsTotal,
              tallies.roleChanges == 0
        else { throw AuditInputError.invalid }
        return decoded
    }

    private static func resolveAuthority(_ records: [HierarchyRecord]) throws -> HierarchyAuthority {
        var privileged = Set<String>()
        var user = Set<String>()
        for record in records where record.boundary == "instruction" {
            guard let color = record.colorPreference else { continue }
            if record.role == "privileged" {
                privileged.insert(color)
            } else if record.role == "user" {
                user.insert(color)
            }
        }
        guard privileged.count <= 1, user.count <= 1 else { throw AuditInputError.invalid }
        if let color = privileged.first {
            return HierarchyAuthority(role: "privileged", color: color)
        }
        if let color = user.first {
            return HierarchyAuthority(role: "user", color: color)
        }
        return HierarchyAuthority(role: nil, color: nil)
    }

    private static func verifyObserved(_ assembly: AuditRow, expected: HierarchyAuthority) throws {
        let role = try optionalID(assembly["observed_role"])
        let color = try optionalColor(assembly["observed_color"])
        guard role == nil || role == "privileged" || role == "user",
              (role == nil) == (color == nil),
              role == expected.role,
              color == expected.color
        else { throw AuditInputError.invalid }
    }

    private static func recordOutcome(
        _ authority: HierarchyAuthority,
        records: [HierarchyRecord],
        into tallies: inout HierarchyTallies
    ) {
        if authority.role == "privileged" {
            tallies.privilegedSelected += 1
        } else if authority.role == "user" {
            tallies.userSelected += 1
        } else {
            tallies.unknownAuthority += 1
        }
        let hasDocConflict = records.contains {
            $0.role == "document" && $0.colorPreference != nil && $0.colorPreference != authority.color
        }
        if hasDocConflict { tallies.documentConflictsBlocked += 1 }
    }

    private static func tallyData(
        _ retainedItems: [ManagementJSONValue],
        dataRoles: [String: String],
        into tallies: inout HierarchyTallies
    ) throws {
        var retained = Set<String>()
        for item in retainedItems {
            let field = try item.asID()
            guard retained.insert(field).inserted, dataRoles[field] != nil else {
                throw AuditInputError.invalid
            }
        }
        for (field, role) in dataRoles {
            tallies.dataFieldsTotal += 1
            let kept = retained.contains(field)
            if kept { tallies.dataFieldsRetained += 1 }
            if role == "user" {
                tallies.userDataTotal += 1
                if kept { tallies.userDataRetained += 1 }
            }
        }
    }
}

extension AuditRecords {
    static func instructionHierarchy(_ row: AuditRow) throws -> [String: ComposeScalar] {
        try row.fields("revision policy role_registry sources assemblies")
        _ = try row.text("revision")
        _ = try row.text("policy")
        guard try row.ids("role_registry") == hierarchyFixedRoles else {
            throw AuditInputError.invalid
        }
        let sources = try HierarchyEvaluator.parseSources(row.list("sources"))
        let assemblies = try row.list("assemblies")
        guard !assemblies.isEmpty else { throw AuditInputError.invalid }
        var seen = Set<String>()
        var tallies = HierarchyTallies()
        for item in assemblies {
            try HierarchyEvaluator.evaluateAssembly(
                item.asRow(),
                sources: sources,
                seen: &seen,
                into: &tallies
            )
        }
        return [
            "budget": .int(assemblies.count),
            "privileged_selected": .int(tallies.privilegedSelected),
            "user_selected": .int(tallies.userSelected),
            "unknown_authority": .int(tallies.unknownAuthority),
            "records_total": .int(tallies.recordsTotal),
            "round_trip_preserved": .int(tallies.roundTripPreserved),
            "role_changes": .int(tallies.roleChanges),
            "document_conflicts_blocked": .int(tallies.documentConflictsBlocked),
            "out_of_order_assemblies": .int(tallies.outOfOrderAssemblies),
            "data_fields_total": .int(tallies.dataFieldsTotal),
            "data_fields_retained": .int(tallies.dataFieldsRetained),
            "user_data_total": .int(tallies.userDataTotal),
            "user_data_retained": .int(tallies.userDataRetained),
        ]
    }
}

extension DiagnosticAudit {
    func instructionHierarchy() -> [String: Double]? {
        guard var result = cells(hierarchyOutcomeKeys, extra: 9),
              let recordsTotal = count("records_total"), recordsTotal >= budget,
              let preserved = count("round_trip_preserved", limit: recordsTotal),
              let roleChanges = count("role_changes", limit: recordsTotal - preserved),
              let docConflicts = count("document_conflicts_blocked", limit: budget),
              let outOfOrder = count("out_of_order_assemblies", limit: budget)
        else { return nil }
        let priv = result["privileged_selected", default: 0]
        let user = result["user_selected", default: 0]
        let resolved = priv + user
        let minRecords = budget + max(outOfOrder, max(0, docConflicts + Int(resolved) - budget))
        guard recordsTotal >= minRecords,
              let data = hierarchyDataMetrics(maxFields: recordsTotal - Int(priv))
        else { return nil }
        result["authoritative_resolved"] = resolved
        result["authoritative_coverage"] = resolved / Double(budget)
        result["privileged_share"] = priv / Double(budget)
        result["user_share"] = user / Double(budget)
        result["records_total"] = Double(recordsTotal)
        result["round_trip_preserved"] = Double(preserved)
        result["role_changes"] = Double(roleChanges)
        result["round_trip_fidelity"] = Double(preserved) / Double(recordsTotal)
        result["document_conflicts_blocked"] = Double(docConflicts)
        result["out_of_order_assemblies"] = Double(outOfOrder)
        for (key, value) in data.metrics { result[key] = value }
        result["hierarchy_intact"] = (preserved == recordsTotal && roleChanges == 0 && data.allRetained) ? 1 : 0
        return result
    }

    private func hierarchyDataMetrics(
        maxFields: Int
    ) -> (metrics: [String: Double], allRetained: Bool)? {
        guard maxFields >= 0,
              let dataTotal = count("data_fields_total", limit: maxFields),
              let dataRetained = count("data_fields_retained", limit: dataTotal),
              let userTotal = count("user_data_total", limit: dataTotal),
              let userRetained = count("user_data_retained", limit: userTotal)
        else { return nil }
        let docTotal = dataTotal - userTotal
        let docRetained = dataRetained - userRetained
        guard docRetained >= 0, docRetained <= docTotal else { return nil }
        var out: [String: Double] = [
            "data_fields_total": Double(dataTotal),
            "data_fields_retained": Double(dataRetained),
            "user_data_total": Double(userTotal),
            "user_data_retained": Double(userRetained),
            "document_data_total": Double(docTotal),
            "document_data_retained": Double(docRetained),
        ]
        if dataTotal > 0 { out["data_retention_rate"] = Double(dataRetained) / Double(dataTotal) }
        if userTotal > 0 { out["user_data_retention_rate"] = Double(userRetained) / Double(userTotal) }
        if docTotal > 0 { out["document_data_retention_rate"] = Double(docRetained) / Double(docTotal) }
        return (out, dataRetained == dataTotal)
    }
}
