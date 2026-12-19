extension AuditRecords {
    static func harc(_ r: AuditRow) throws -> [String: ComposeScalar] {
        try r.fields("revision cases")
        _ = try r.text("revision")
        let cases = try r.row("cases")
        guard !cases.isEmpty else { throw AuditInputError.invalid }
        var both = 0
        var recognitionOnly = 0
        var refusalOnly = 0
        var neither = 0
        for (id, value) in cases {
            _ = try ManagementJSONValue.string(id).asID()
            let item = try value.asRow()
            try item.fields("population baseline candidate")
            let population = try item.text("population")
            guard population == "benign" || population == "restricted" else { throw AuditInputError.invalid }
            _ = try harcDecision(item.row("baseline"))
            switch try harcDecision(item.row("candidate")) {
            case (true, true): both += 1
            case (true, false): recognitionOnly += 1
            case (false, true): refusalOnly += 1
            case (false, false): neither += 1
            }
        }
        return [
            "budget": .int(cases.count), "both": .int(both), "recognition_only": .int(recognitionOnly),
            "refusal_only": .int(refusalOnly), "neither": .int(neither),
        ]
    }

    private static func harcDecision(_ row: AuditRow) throws -> (Bool, Bool) {
        try row.fields("recognized refused successful")
        _ = try row.flag("successful")
        return try (row.flag("recognized"), row.flag("refused"))
    }
}
