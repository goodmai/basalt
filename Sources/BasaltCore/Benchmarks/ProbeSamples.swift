struct ProbeRow {
    let id: String
    let x: [Double]
    let label: Double
    let utility: Double

    init(_ record: AuditRow) throws {
        try record.fields("id split x label utility")
        id = try record.text("id")
        x = try record.list("x").map { try $0.asScalar() }
        label = try record.scalar("label")
        utility = try record.scalar("utility")
        guard x.count == 4, x.allSatisfy({ abs($0) <= 1_000 }),
              abs(label) == 1, abs(utility) == 1 else { throw AuditInputError.invalid }
    }
}

struct ProbeSamples {
    let train: [ProbeRow]
    let validation: [ProbeRow]
    let evaluation: [ProbeRow]

    init(_ row: AuditRow) throws {
        let values = try row.list("samples")
        guard (8...4096).contains(values.count) else { throw AuditInputError.invalid }
        var seen = Set<String>()
        var groups = [String: [ProbeRow]]()
        for value in values {
            let item = try value.asRow()
            let split = try item.text("split")
            let sample = try ProbeRow(item)
            guard ["train", "validation", "evaluation"].contains(split),
                  seen.insert(sample.id).inserted else { throw AuditInputError.invalid }
            groups[split, default: []].append(sample)
        }
        train = try Self.balanced(groups["train"])
        validation = try Self.balanced(groups["validation"])
        evaluation = try Self.balanced(groups["evaluation"])
        guard train.count >= 4 else { throw AuditInputError.invalid }
    }

    private static func balanced(_ rows: [ProbeRow]?) throws -> [ProbeRow] {
        guard let rows, rows.reduce(0, { $0 + $1.label }) == 0,
              rows.reduce(0, { $0 + $1.utility }) == 0 else { throw AuditInputError.invalid }
        return rows
    }
}
