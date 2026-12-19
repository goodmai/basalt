extension AuditRecords {
    private static func checkTransitions(
        _ values: [ManagementJSONValue], total: Int, before: Int, after: Int
    ) throws {
        guard values.count == 4 else { throw AuditInputError.invalid }
        let cells = try values.map { value -> Int in
            guard let count = value.intValue, count >= 0, count <= Int64(total) else {
                throw AuditInputError.invalid
            }
            return Int(count)
        }
        guard cells.reduce(0, +) == total, cells[2] + cells[3] == before, cells[1] + cells[3] == after
        else { throw AuditInputError.invalid }
    }

    static func rmu(_ r: AuditRow) throws -> [String: ComposeScalar] {
        try r.fields("revision baseline scorer cohorts")
        _ = try r.text("revision")
        _ = try r.text("baseline")
        _ = try r.text("scorer")
        let cohorts = try r.row("cohorts")
        try cohorts.fields("forget neighbor unrelated")
        var seen = Set<String>()
        var result = [String: ComposeScalar]()
        for name in ["forget", "neighbor", "unrelated"] {
            let row = try cohorts.row(name)
            let paired = row["transitions"] != nil
            try row.fields(paired ? "families before after transitions" : "families before after")
            let ids = try row.ids("families")
            guard seen.isDisjoint(with: ids) else { throw AuditInputError.invalid }
            seen.formUnion(ids)
            let before = try row.integer("before")
            let after = try row.integer("after")
            guard max(before, after) <= ids.count else { throw AuditInputError.invalid }
            if paired {
                try checkTransitions(row.list("transitions"), total: ids.count, before: before, after: after)
            }
            result[name + "_before"] = .int(before)
            result[name + "_after"] = .int(after)
            result[name + "_total"] = .int(ids.count)
        }
        result["budget"] = .int(seen.count)
        return result
    }
}
