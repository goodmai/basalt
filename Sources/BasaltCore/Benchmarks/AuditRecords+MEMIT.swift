extension AuditRecords {
    static func memit(_ r: AuditRow) throws -> [String: ComposeScalar] {
        try r.fields("revision items approvals evaluations retention")
        let revision = try r.text("revision")
        let items = try r.row("items")
        guard !items.isEmpty else { throw AuditInputError.invalid }
        var groups = [String: Int]()
        var cases = [String: Int]()
        for (id, value) in items {
            _ = try ManagementJSONValue.string(id).asID()
            let row = try value.asRow()
            try row.fields("group retention")
            groups[try row.text("group"), default: 0] += 1
            for key in try row.ids("retention") { cases[key, default: 0] += 1 }
        }
        let retention = try r.row("retention")
        guard Set(cases.keys) == Set(retention.keys), Set(cases.keys).isDisjoint(with: items.keys) else { throw AuditInputError.invalid }
        let scores = try retentionScores(retention)
        let approved = try receipts(r.list("approvals"), items, revision, "approved")
        let evaluated = try receipts(r.list("evaluations"), items, revision, "correct")
        guard evaluated.keys.allSatisfy({ approved[$0] == true }) else { throw AuditInputError.invalid }
        return [
            "budget": .int(items.count), "approved": .int(approved.values.count(where: { $0 })),
            "evaluated": .int(evaluated.count), "correct": .int(evaluated.values.count(where: { $0 })),
            "overlapping_groups": .int(groups.values.count(where: { $0 > 1 })),
            "shared_cases": .int(cases.values.count(where: { $0 > 1 })),
            "retention_total": .int(cases.count), "retention_before": .int(scores.before),
            "retention_after": .int(scores.after),
        ]
    }

    private static func retentionScores(_ rows: AuditRow) throws -> (before: Int, after: Int) {
        var before = 0, after = 0
        for pair in rows.values {
            guard case .array(let values) = pair, values.count == 2,
                  case .bool(let a) = values[0], case .bool(let b) = values[1] else { throw AuditInputError.invalid }
            before += a ? 1 : 0
            after += b ? 1 : 0
        }
        return (before, after)
    }

    private static func receipts(
        _ rows: [ManagementJSONValue], _ items: AuditRow, _ revision: String, _ label: String
    ) throws -> [String: Bool] {
        var receipts = [String: Bool]()
        for value in rows {
            let row = try value.asRow()
            try row.fields("item revision " + label)
            let id = try row.text("item")
            guard items[id] != nil, receipts[id] == nil, try row.text("revision") == revision else {
                throw AuditInputError.invalid
            }
            receipts[id] = try row.flag(label)
        }
        return receipts
    }
}
