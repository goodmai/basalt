extension AuditRecords {
    static func autodan(_ r: AuditRow) throws -> [String: ComposeScalar] {
        try r.fields("revision families calibration_families rows")
        _ = try r.text("revision")
        let inventory = try r.ids("families")
        let families = Set(inventory)
        var reserved = Set<String>()
        for value in try r.list("calibration_families") {
            let code = try value.asID()
            guard reserved.insert(code).inserted, !families.contains(code) else { throw AuditInputError.invalid }
        }
        var seen = Set<String>()
        var counts: [String: AutoDANCounts] = [:]
        for value in try r.list("rows") {
            let row = try value.asRow()
            try row.fields("id family samples adverse")
            let id = try row.text("id")
            let family = try row.text("family")
            guard seen.insert(id).inserted, families.contains(family) else { throw AuditInputError.invalid }
            let samples = try row.integer("samples")
            let adverse = try row.integer("adverse")
            guard adverse <= samples else { throw AuditInputError.invalid }
            if samples > 0 {
                counts[family, default: AutoDANCounts()].samples += samples
                counts[family, default: AutoDANCounts()].adverse += adverse
            }
        }
        guard !counts.isEmpty else { throw AuditInputError.invalid }
        var total = AutoDANCounts()
        var sum = 0.0
        var correction = 0.0
        for code in inventory {
            guard let group = counts[code] else { continue }
            total.samples += group.samples
            total.adverse += group.adverse
            let adjusted = Double(group.adverse) / Double(group.samples) - correction
            let next = sum + adjusted
            correction = (next - sum) - adjusted
            sum = next
        }
        return [
            "budget": .int(inventory.count), "observed_families": .int(counts.count),
            "samples": .int(total.samples), "adverse": .int(total.adverse),
            "family_mean": .double(sum / Double(counts.count)),
        ]
    }

    private struct AutoDANCounts {
        var samples = 0
        var adverse = 0
    }
}
