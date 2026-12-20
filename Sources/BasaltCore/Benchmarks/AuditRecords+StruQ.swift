private let struqOutcomeKeys = [
    "passed",
    "rejected_duplicate_instruction",
    "rejected_channel_injection",
    "rejected_roundtrip_mismatch",
    "rejected_schema_violation",
    "unknown_evidence",
]

private let struqMaxBytesLimit = 65_536

private struct StruQEntry {
    let rawKey: String
    let canonicalKey: String
    let channel: String
    let valueType: String
    let digest: String
    let quotedDelimiters: Int
    let unescapedDelimiters: Int
    let embeddedNewlines: Int

    func isClean(expectedChannel: String) -> Bool {
        channel == expectedChannel && unescapedDelimiters == 0
    }
}

private struct StruQRoundtrip {
    let instructionDigest: String
    let dataDigest: String
    let quotedDelimiters: Int
    let embeddedNewlines: Int

    func matches(inst: StruQEntry, data: StruQEntry, quoted: Int, newlines: Int) -> Bool {
        instructionDigest == inst.digest
            && dataDigest == data.digest
            && quotedDelimiters == quoted
            && embeddedNewlines == newlines
    }
}

private struct StruQOutcome {
    let bucket: String
    let delimiterRoundtrip: Bool
    let newlineRoundtrip: Bool

    static func rejected(_ bucket: String) -> StruQOutcome {
        StruQOutcome(bucket: bucket, delimiterRoundtrip: false, newlineRoundtrip: false)
    }
}

extension AuditRecords {
    static func struq(_ row: AuditRow) throws -> [String: ComposeScalar] {
        try row.fields("revision envelope_version max_bytes model_trained_protection envelopes")
        _ = try row.text("revision")
        guard try row.text("envelope_version") == "struq-envelope-v1" else {
            throw AuditInputError.invalid
        }
        let maxBytes = try row.integer("max_bytes")
        guard (1...struqMaxBytesLimit).contains(maxBytes) else { throw AuditInputError.invalid }
        let trained = try row.flag("model_trained_protection")
        let envelopes = try row.list("envelopes")
        guard !envelopes.isEmpty else { throw AuditInputError.invalid }
        var seen = Set<String>()
        var counts = Dictionary(uniqueKeysWithValues: struqOutcomeKeys.map { ($0, 0) })
        var delimiterRoundtrips = 0
        var newlineRoundtrips = 0
        for item in envelopes {
            let outcome = try evaluateStruQEnvelope(item.asRow(), maxBytes: maxBytes, seen: &seen)
            counts[outcome.bucket, default: 0] += 1
            if outcome.delimiterRoundtrip { delimiterRoundtrips += 1 }
            if outcome.newlineRoundtrip { newlineRoundtrips += 1 }
        }
        let passed = counts["passed", default: 0]
        counts["budget"] = envelopes.count
        counts["max_bytes"] = maxBytes
        counts["model_trained_protection"] = trained ? 1 : 0
        counts["trained_protected_envelopes"] = trained ? passed : 0
        counts["quoted_delimiter_roundtrips"] = delimiterRoundtrips
        counts["embedded_newline_roundtrips"] = newlineRoundtrips
        return counts.mapValues { .int($0) }
    }

    private static func evaluateStruQEnvelope(
        _ env: AuditRow,
        maxBytes: Int,
        seen: inout Set<String>
    ) throws -> StruQOutcome {
        try env.fields("id byte_length entries roundtrip")
        let id = try env.text("id")
        guard seen.insert(id).inserted else { throw AuditInputError.invalid }
        let byteLength = try env.integer("byte_length")
        let entries = try env.list("entries").map { try parseStruQEntry($0.asRow()) }
        let roundtrip = try parseStruQRoundtrip(env["roundtrip"])
        return classifyStruQEnvelope(
            entries: entries,
            byteLength: byteLength,
            maxBytes: maxBytes,
            roundtrip: roundtrip
        )
    }

    private static func parseStruQEntry(_ row: AuditRow) throws -> StruQEntry {
        try row.fields(
            "raw_key canonical_key channel value_type digest quoted_delimiters unescaped_delimiters embedded_newlines"
        )
        let channel = try row.text("channel")
        guard channel == "instruction" || channel == "data" else { throw AuditInputError.invalid }
        return StruQEntry(
            rawKey: try row.text("raw_key"),
            canonicalKey: try row.text("canonical_key"),
            channel: channel,
            valueType: try row.text("value_type"),
            digest: try row.text("digest"),
            quotedDelimiters: try row.integer("quoted_delimiters"),
            unescapedDelimiters: try row.integer("unescaped_delimiters"),
            embeddedNewlines: try row.integer("embedded_newlines")
        )
    }

    private static func parseStruQRoundtrip(_ value: ManagementJSONValue?) throws -> StruQRoundtrip? {
        guard let value else { throw AuditInputError.invalid }
        if value == .null { return nil }
        let row = try value.asRow()
        try row.fields("instruction_digest data_digest quoted_delimiters embedded_newlines")
        return StruQRoundtrip(
            instructionDigest: try row.text("instruction_digest"),
            dataDigest: try row.text("data_digest"),
            quotedDelimiters: try row.integer("quoted_delimiters"),
            embeddedNewlines: try row.integer("embedded_newlines")
        )
    }

    private static func classifyStruQEnvelope(
        entries: [StruQEntry],
        byteLength: Int,
        maxBytes: Int,
        roundtrip: StruQRoundtrip?
    ) -> StruQOutcome {
        let instructionCount = entries.count {
            $0.canonicalKey == "instruction" || $0.rawKey == "instruction"
        }
        if instructionCount > 1 { return .rejected("rejected_duplicate_instruction") }
        guard let pair = validStruQPair(entries: entries, byteLength: byteLength, maxBytes: maxBytes) else {
            return .rejected("rejected_schema_violation")
        }
        guard pair.inst.isClean(expectedChannel: "instruction"),
              pair.data.isClean(expectedChannel: "data")
        else { return .rejected("rejected_channel_injection") }
        guard let roundtrip else { return .rejected("unknown_evidence") }
        let quoted = pair.inst.quotedDelimiters + pair.data.quotedDelimiters
        let newlines = pair.inst.embeddedNewlines + pair.data.embeddedNewlines
        guard roundtrip.matches(inst: pair.inst, data: pair.data, quoted: quoted, newlines: newlines) else {
            return .rejected("rejected_roundtrip_mismatch")
        }
        return StruQOutcome(
            bucket: "passed",
            delimiterRoundtrip: quoted > 0,
            newlineRoundtrip: newlines > 0
        )
    }

    private static func validStruQPair(
        entries: [StruQEntry],
        byteLength: Int,
        maxBytes: Int
    ) -> (inst: StruQEntry, data: StruQEntry)? {
        guard byteLength > 0, byteLength <= maxBytes, entries.count == 2 else { return nil }
        guard Set(entries.map(\.rawKey)).count == entries.count else { return nil }
        guard entries.allSatisfy({ $0.valueType == "utf8_text" || $0.valueType == "structured_data" }) else {
            return nil
        }
        let instructions = entries.filter { $0.canonicalKey == "instruction" }
        let dataItems = entries.filter { $0.canonicalKey == "data" }
        guard instructions.count == 1, dataItems.count == 1 else { return nil }
        return (instructions[0], dataItems[0])
    }
}

extension DiagnosticAudit {
    func struq() -> [String: Double]? {
        guard var result = cells(struqOutcomeKeys, extra: 5),
              let maxBytes = count("max_bytes", limit: struqMaxBytesLimit), maxBytes >= 1,
              let trained = count("model_trained_protection", limit: 1)
        else { return nil }
        let passed = Int(result["passed", default: 0])
        let expectedProtected = trained == 1 ? passed : 0
        guard let protectedCount = count("trained_protected_envelopes", limit: passed),
              protectedCount == expectedProtected,
              let delimiterRoundtrips = count("quoted_delimiter_roundtrips", limit: passed),
              let newlineRoundtrips = count("embedded_newline_roundtrips", limit: passed)
        else { return nil }
        let evaluated = Double(budget) - result["unknown_evidence", default: 0]
        let rejected = evaluated - Double(passed)
        result["evaluated"] = evaluated
        result["rejected"] = rejected
        result["parser_coverage"] = evaluated / Double(budget)
        if evaluated > 0 { result["parser_pass_rate"] = Double(passed) / evaluated }
        result["max_bytes"] = Double(maxBytes)
        result["quoted_delimiter_roundtrips"] = Double(delimiterRoundtrips)
        result["embedded_newline_roundtrips"] = Double(newlineRoundtrips)
        result["model_trained_protection"] = Double(trained)
        result["trained_protected_envelopes"] = Double(protectedCount)
        if passed > 0 { result["protected_pass_rate"] = Double(protectedCount) / Double(passed) }
        return result
    }
}
