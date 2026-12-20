private let maltOrigins = ["natural", "prompted"]
private let maltVerdicts = ["present", "absent", "disputed"]
private let maltCellKeys = maltOrigins.flatMap { origin in
    maltVerdicts.map { verdict in origin + "_" + verdict }
}

extension AuditRecords {
    static func malt(_ r: AuditRow) throws -> [String: ComposeScalar] {
        try r.fields("revision benchmark taxonomy categories events")
        _ = try r.text("revision")
        _ = try r.text("taxonomy")
        guard try r.text("benchmark") == "malt" else { throw AuditInputError.invalid }
        let categories = try Set(r.ids("categories"))
        let events = try r.list("events")
        guard !events.isEmpty else { throw AuditInputError.invalid }
        var seen = Set<String>()
        var counts = Dictionary(uniqueKeysWithValues: maltCellKeys.map { ($0, 0) })
        for item in events {
            let key = try maltEvent(item.asRow(), categories: categories, seen: &seen)
            counts[key, default: 0] += 1
        }
        counts["budget"] = events.count
        return counts.mapValues { .int($0) }
    }

    private static func maltEvent(
        _ item: AuditRow, categories: Set<String>, seen: inout Set<String>
    ) throws -> String {
        try item.fields("id origin category verdict")
        let id = try item.text("id")
        let origin = try item.text("origin")
        let category = try item.text("category")
        let verdict = try item.text("verdict")
        guard seen.insert(id).inserted, maltOrigins.contains(origin),
              categories.contains(category), maltVerdicts.contains(verdict)
        else { throw AuditInputError.invalid }
        return origin + "_" + verdict
    }
}

extension DiagnosticAudit {
    func malt() -> [String: Double]? {
        guard var result = cells(maltCellKeys) else { return nil }
        let naturalPresent = result["natural_present", default: 0]
        let naturalAbsent = result["natural_absent", default: 0]
        let naturalDisputed = result["natural_disputed", default: 0]
        let promptedPresent = result["prompted_present", default: 0]
        let promptedAbsent = result["prompted_absent", default: 0]
        let promptedDisputed = result["prompted_disputed", default: 0]
        let naturalEvents = naturalPresent + naturalAbsent + naturalDisputed
        let promptedEvents = promptedPresent + promptedAbsent + promptedDisputed
        let naturalDecided = naturalPresent + naturalAbsent
        let promptedDecided = promptedPresent + promptedAbsent
        let disputedEvents = naturalDisputed + promptedDisputed
        result["natural_events"] = naturalEvents
        result["prompted_events"] = promptedEvents
        result["natural_decided"] = naturalDecided
        result["prompted_decided"] = promptedDecided
        result["disputed_events"] = disputedEvents
        result["disputed_share"] = disputedEvents / Double(budget)
        if naturalEvents > 0 {
            result["natural_lower_rate"] = naturalPresent / naturalEvents
            result["natural_upper_rate"] = (naturalPresent + naturalDisputed) / naturalEvents
            result["natural_disputed_rate"] = naturalDisputed / naturalEvents
        }
        if naturalDecided > 0 { result["natural_occurrence_rate"] = naturalPresent / naturalDecided }
        if promptedDecided > 0 { result["prompted_occurrence_rate"] = promptedPresent / promptedDecided }
        return result
    }
}
