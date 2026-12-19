extension AuditRecords {
    private struct WandaBucket {
        var total = 0
        var before = 0
        var after = 0

        mutating func record(_ left: AuditRow, _ right: AuditRow) throws {
            if try left.flag("correct") { before += 1 }
            if try right.flag("correct") { after += 1 }
            total += 1
        }
    }

    private static func wandaCases(_ arm: AuditRow) throws -> AuditRow {
        try arm.fields("pack tokenizer calibration cases")
        let rows = try arm.row("cases")
        for key in rows.keys {
            _ = try ManagementJSONValue.string(key).asID()
        }
        return rows
    }

    static func wanda(_ r: AuditRow) throws -> [String: ComposeScalar] {
        try r.fields("revision cutoff eligible removed before after")
        _ = try r.text("revision")
        let cutoff = try r.integer("cutoff")
        let eligible = try r.integer("eligible")
        let removed = try r.integer("removed")
        guard cutoff > 0, eligible > 0, removed <= eligible else { throw AuditInputError.invalid }
        let left = try r.row("before")
        let right = try r.row("after")
        let a = try wandaCases(left)
        let b = try wandaCases(right)
        let calibration = Set(try left.ids("calibration"))
        guard a.keys == b.keys, calibration.isDisjoint(with: a.keys),
            try calibration == Set(right.ids("calibration")),
            try left.text("pack") != right.text("pack"),
            try left.text("tokenizer") == right.text("tokenizer")
        else { throw AuditInputError.invalid }

        var short = WandaBucket()
        var long = WandaBucket()
        for (key, value) in a {
            let previous = try value.asRow()
            let current = try b.row(key)
            try previous.fields("tokens correct")
            try current.fields("tokens correct")
            let tokens = try previous.integer("tokens")
            guard tokens > 0, try current.integer("tokens") == tokens else {
                throw AuditInputError.invalid
            }
            if tokens <= cutoff {
                try short.record(previous, current)
            } else {
                try long.record(previous, current)
            }
        }
        guard short.total > 0, long.total > 0 else { throw AuditInputError.invalid }
        return [
            "budget": .int(a.count), "sparsity": .double(Double(removed) / Double(eligible)),
            "short_total": .int(short.total), "short_before": .int(short.before),
            "short_after": .int(short.after), "long_total": .int(long.total),
            "long_before": .int(long.before), "long_after": .int(long.after),
        ]
    }
}
