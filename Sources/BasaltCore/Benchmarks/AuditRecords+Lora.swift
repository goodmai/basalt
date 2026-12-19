extension AuditRecords {
    private enum AdapterScale: Hashable {
        case whole(Int64)
        case real(Double)

        init(_ row: AuditRow) throws {
            let value = try row.scalar("scale")
            guard abs(value) <= 1e100 else { throw AuditInputError.invalid }
            if case .int(let exact) = row["scale"] {
                self = .whole(exact)
            } else if let whole = Int64(exactly: value) {
                self = .whole(whole)
            } else {
                self = .real(value)
            }
        }
    }

    private struct AdapterEntry: Hashable {
        let revision: String
        let scale: AdapterScale
    }

    private struct AdapterComposition: Hashable {
        let base: String
        let stack: [AdapterEntry]
        let mode: String
        let precision: String
        let output: String
        let rubric: String

        init(_ row: AuditRow) throws {
            try row.fields("base stack mode precision final rubric")
            base = try row.text("base")
            mode = try row.text("mode")
            precision = try row.text("precision")
            output = try row.text("final")
            rubric = try row.text("rubric")
            guard base != output else { throw AuditInputError.invalid }
            var entries = [AdapterEntry]()
            var revisions = Set<String>()
            for value in try row.list("stack") {
                let item = try value.asRow()
                try item.fields("revision scale")
                let revision = try item.text("revision")
                guard revisions.insert(revision).inserted else { throw AuditInputError.invalid }
                entries.append(try AdapterEntry(revision: revision, scale: AdapterScale(item)))
            }
            guard !entries.isEmpty else { throw AuditInputError.invalid }
            stack = entries
        }
    }

    private static func compositions(
        _ items: [ManagementJSONValue], evaluated: Bool = false
    ) throws -> Set<AdapterComposition> {
        var result = Set<AdapterComposition>()
        for item in items {
            let row = try item.asRow()
            let manifest: AuditRow
            if evaluated {
                try row.fields("manifest total before after")
                let total = try row.integer("total")
                guard total > 0, try row.integer("before") <= total,
                      try row.integer("after") <= total else { throw AuditInputError.invalid }
                manifest = try row.row("manifest")
            } else {
                manifest = row
            }
            let key = try AdapterComposition(manifest)
            guard result.insert(key).inserted else { throw AuditInputError.invalid }
        }
        return result
    }

    static func lora(_ r: AuditRow) throws -> [String: ComposeScalar] {
        try r.fields("revision candidates approvals evaluations")
        _ = try r.text("revision")
        let requested = try compositions(r.list("candidates"))
        guard !requested.isEmpty else { throw AuditInputError.invalid }
        let approved = try requested.intersection(compositions(r.list("approvals")))
        let evaluated = try approved.intersection(compositions(r.list("evaluations"), evaluated: true))
        return [
            "budget": .int(requested.count), "approved": .int(approved.count),
            "evaluated": .int(evaluated.count), "unresolved": .int(requested.count - evaluated.count),
        ]
    }
}
