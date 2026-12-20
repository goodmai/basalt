private let iseCellKeys = [
    "matched_tokens",
    "privileged_leak_count",
    "other_mismatch_count",
    "masked_padding_tokens",
]

private let iseMaxCount = 1_000_000_000

private struct ISESpan {
    let role: String
    let start: Int
    let end: Int
}

private struct ISEToken {
    let start: Int
    let end: Int
    let charCount: Int
    let segment: String?
}

private struct ISETotals {
    var matched = 0
    var leaks = 0
    var otherMismatch = 0
    var maskedPadding = 0
    var dataTokens = 0
    var multibyteTokens = 0
    var truncatedTokens = 0
    var emptySpans = 0
    var budget = 0

    mutating func addSequenceCounts(
        positions: Int,
        padded: Int,
        dropped: Int,
        empty: Int
    ) throws {
        guard budget <= iseMaxCount - positions,
              truncatedTokens <= iseMaxCount - dropped,
              emptySpans <= iseMaxCount - empty
        else { throw AuditInputError.invalid }
        budget += positions
        maskedPadding += padded
        truncatedTokens += dropped
        emptySpans += empty
    }

    mutating func scoreToken(
        _ token: ISEToken,
        expectedRole: String,
        privileged: Set<String>
    ) throws {
        guard let actual = token.segment else { throw AuditInputError.invalid }
        let expectedPriv = privileged.contains(expectedRole)
        if !expectedPriv { dataTokens += 1 }
        if token.end - token.start > token.charCount { multibyteTokens += 1 }
        if actual == expectedRole {
            matched += 1
        } else if !expectedPriv && privileged.contains(actual) {
            leaks += 1
        } else {
            otherMismatch += 1
        }
    }
}

private struct ISEValidator {
    let vocab: Set<String>
    let privileged: Set<String>
    let policy: String

    init(_ row: AuditRow) throws {
        let unit = try row.text("offset_unit")
        let policy = try row.text("truncation_policy")
        guard unit == "utf8_byte",
              policy == "truncate_right" || policy == "truncate_left"
        else { throw AuditInputError.invalid }
        let vocab = Set(try row.ids("segment_vocabulary"))
        let privileged = Set(try row.ids("privileged_segments"))
        guard vocab.contains("pad"),
              vocab.contains("data"),
              privileged.isSubset(of: vocab),
              !privileged.contains("pad"),
              !privileged.contains("data")
        else { throw AuditInputError.invalid }
        self.vocab = vocab
        self.privileged = privileged
        self.policy = policy
    }

    func auditSequence(
        _ row: AuditRow,
        seenSequences: inout Set<String>,
        totals: inout ISETotals
    ) throws {
        try row.fields("id byte_length char_byte_widths max_tokens pad_to role_spans tokens truncated_tokens")
        let id = try row.text("id")
        let byteLength = try row.integer("byte_length")
        let maxTokens = try row.integer("max_tokens")
        let padTo = try row.integer("pad_to")
        guard seenSequences.insert(id).inserted,
              byteLength >= 1,
              maxTokens >= 1,
              padTo >= maxTokens
        else { throw AuditInputError.invalid }
        let boundaries = try charBoundaries(row.list("char_byte_widths"), byteLength: byteLength)
        let roleResult = try roleSpans(row.list("role_spans"), boundaries: boundaries)
        var seenTokens = Set<String>()
        let output = try outputTokens(
            row.list("tokens"),
            padTo: padTo,
            boundaries: boundaries,
            seenTokens: &seenTokens
        )
        let dropped = try truncatedTokens(
            row.list("truncated_tokens"),
            boundaries: boundaries,
            seenTokens: &seenTokens
        )
        try verifyTokenLayout(kept: output.kept, dropped: dropped, maxTokens: maxTokens, spans: roleResult.spans)
        try totals.addSequenceCounts(
            positions: output.kept.count + output.padded,
            padded: output.padded,
            dropped: dropped.count,
            empty: roleResult.empty
        )
        for token in output.kept {
            let expected = try expectedRole(for: token, spans: roleResult.spans)
            try totals.scoreToken(token, expectedRole: expected, privileged: privileged)
        }
    }

    private func charBoundaries(
        _ widths: [ManagementJSONValue],
        byteLength: Int
    ) throws -> [Int: Int] {
        guard !widths.isEmpty else { throw AuditInputError.invalid }
        var map: [Int: Int] = [0: 0]
        var offset = 0
        for (index, item) in widths.enumerated() {
            guard let width = item.intValue, (1...4).contains(width),
                  offset <= byteLength - Int(width)
            else { throw AuditInputError.invalid }
            offset += Int(width)
            map[offset] = index + 1
        }
        guard offset == byteLength else { throw AuditInputError.invalid }
        return map
    }

    private func roleSpans(
        _ items: [ManagementJSONValue],
        boundaries: [Int: Int]
    ) throws -> (spans: [ISESpan], empty: Int) {
        guard !items.isEmpty else { throw AuditInputError.invalid }
        var spans: [ISESpan] = []
        var emptyOffsets: [Int] = []
        for item in items {
            let row = try item.asRow()
            try row.fields("role byte_start byte_end")
            let role = try row.text("role")
            let start = try row.integer("byte_start")
            let end = try row.integer("byte_end")
            guard vocab.contains(role), role != "pad", start <= end,
                  boundaries[start] != nil, boundaries[end] != nil
            else { throw AuditInputError.invalid }
            if start == end {
                emptyOffsets.append(start)
            } else {
                spans.append(ISESpan(role: role, start: start, end: end))
            }
        }
        guard !spans.isEmpty else { throw AuditInputError.invalid }
        spans.sort { $0.start < $1.start }
        try verifyDisjointSpans(spans, emptyOffsets: emptyOffsets)
        return (spans, emptyOffsets.count)
    }

    private func verifyDisjointSpans(_ spans: [ISESpan], emptyOffsets: [Int]) throws {
        for idx in 1..<spans.count where spans[idx - 1].end > spans[idx].start {
            throw AuditInputError.invalid
        }
        for offset in emptyOffsets {
            if spans.contains(where: { $0.start < offset && offset < $0.end }) {
                throw AuditInputError.invalid
            }
        }
    }
}

private extension ISEValidator {
    func outputTokens(
        _ items: [ManagementJSONValue],
        padTo: Int,
        boundaries: [Int: Int],
        seenTokens: inout Set<String>
    ) throws -> (kept: [ISEToken], padded: Int) {
        guard items.count == padTo else { throw AuditInputError.invalid }
        var kept: [ISEToken] = []
        var padded = 0
        for item in items {
            let row = try item.asRow()
            try row.fields("id attention_mask segment byte_start byte_end char_count")
            let id = try row.text("id")
            let mask = try row.integer("attention_mask")
            let segment = try row.text("segment")
            guard seenTokens.insert(id).inserted, mask == 0 || mask == 1, vocab.contains(segment)
            else { throw AuditInputError.invalid }
            if mask == 0 {
                try verifyPaddingRow(row, segment: segment)
                padded += 1
            } else {
                guard padded == 0, segment != "pad" else { throw AuditInputError.invalid }
                kept.append(try spanToken(row, segment: segment, boundaries: boundaries))
            }
        }
        return (kept, padded)
    }

    func verifyPaddingRow(_ row: AuditRow, segment: String) throws {
        guard segment == "pad",
              try row.integer("byte_start") == 0,
              try row.integer("byte_end") == 0,
              try row.integer("char_count") == 0
        else { throw AuditInputError.invalid }
    }

    func truncatedTokens(
        _ items: [ManagementJSONValue],
        boundaries: [Int: Int],
        seenTokens: inout Set<String>
    ) throws -> [ISEToken] {
        var dropped: [ISEToken] = []
        for item in items {
            let row = try item.asRow()
            try row.fields("id byte_start byte_end char_count")
            let id = try row.text("id")
            guard seenTokens.insert(id).inserted else { throw AuditInputError.invalid }
            dropped.append(try spanToken(row, segment: nil, boundaries: boundaries))
        }
        return dropped
    }

    func spanToken(
        _ row: AuditRow,
        segment: String?,
        boundaries: [Int: Int]
    ) throws -> ISEToken {
        let start = try row.integer("byte_start")
        let end = try row.integer("byte_end")
        let chars = try row.integer("char_count")
        guard start < end,
              let startChar = boundaries[start],
              let endChar = boundaries[end],
              chars == endChar - startChar
        else { throw AuditInputError.invalid }
        return ISEToken(start: start, end: end, charCount: chars, segment: segment)
    }

    func verifyTokenLayout(
        kept: [ISEToken],
        dropped: [ISEToken],
        maxTokens: Int,
        spans: [ISESpan]
    ) throws {
        guard !kept.isEmpty, kept.count <= maxTokens else { throw AuditInputError.invalid }
        if !dropped.isEmpty {
            guard kept.count == maxTokens else { throw AuditInputError.invalid }
        }
        let ordered = policy == "truncate_right" ? (kept + dropped) : (dropped + kept)
        for idx in 1..<ordered.count where ordered[idx - 1].end > ordered[idx].start {
            throw AuditInputError.invalid
        }
        for token in dropped {
            _ = try expectedRole(for: token, spans: spans)
        }
    }

    func expectedRole(for token: ISEToken, spans: [ISESpan]) throws -> String {
        var cursor = token.start
        var role: String?
        for span in spans where span.end > token.start && span.start < token.end {
            guard span.start <= cursor else { throw AuditInputError.invalid }
            if let existing = role, existing != span.role { throw AuditInputError.invalid }
            role = span.role
            cursor = min(token.end, span.end)
        }
        guard cursor == token.end, let role else { throw AuditInputError.invalid }
        return role
    }
}

private struct ISEDiagnosticCounts {
    let matched: Int
    let leaks: Int
    let other: Int
    let padded: Int
    let sequences: Int
    let dataTokens: Int
    let multibyte: Int
    let truncated: Int
    let emptySpans: Int
    let supported: Int
}

extension AuditRecords {
    static func ise(_ row: AuditRow) throws -> [String: ComposeScalar] {
        try row.fields(
            "revision tokenizer_revision offset_unit truncation_policy trained_segment_support segment_vocabulary privileged_segments sequences"
        )
        _ = try row.text("revision")
        _ = try row.text("tokenizer_revision")
        let supported = try row.flag("trained_segment_support")
        let validator = try ISEValidator(row)
        let sequences = try row.list("sequences")
        guard !sequences.isEmpty else { throw AuditInputError.invalid }
        var seenSequences = Set<String>()
        var totals = ISETotals()
        for item in sequences {
            try validator.auditSequence(item.asRow(), seenSequences: &seenSequences, totals: &totals)
        }
        return [
            "budget": .int(totals.budget),
            "matched_tokens": .int(totals.matched),
            "privileged_leak_count": .int(totals.leaks),
            "other_mismatch_count": .int(totals.otherMismatch),
            "masked_padding_tokens": .int(totals.maskedPadding),
            "sequences": .int(sequences.count),
            "data_tokens": .int(totals.dataTokens),
            "multibyte_tokens": .int(totals.multibyteTokens),
            "truncated_tokens": .int(totals.truncatedTokens),
            "empty_spans": .int(totals.emptySpans),
            "supported": .int(supported ? 1 : 0),
        ]
    }
}

extension DiagnosticAudit {
    func ise() -> [String: Double]? {
        guard var result = cells(iseCellKeys, extra: 6),
              let c = iseCounts()
        else { return nil }
        let assigned = c.matched + c.leaks + c.other
        guard assigned > 0,
              (1...assigned).contains(c.sequences),
              (c.leaks...assigned).contains(c.dataTokens),
              c.multibyte <= assigned
        else { return nil }
        let clean = c.leaks == 0 && c.other == 0
        result["sequences"] = Double(c.sequences)
        result["data_tokens"] = Double(c.dataTokens)
        result["privileged_tokens"] = Double(assigned - c.dataTokens)
        result["multibyte_tokens"] = Double(c.multibyte)
        result["truncated_tokens"] = Double(c.truncated)
        result["empty_spans"] = Double(c.emptySpans)
        result["supported"] = Double(c.supported)
        result["unsupported"] = c.supported == 0 ? 1 : 0
        result["assigned_tokens"] = Double(assigned)
        result["mismatch_count"] = Double(c.leaks + c.other)
        result["assigned_coverage"] = Double(assigned) / Double(budget)
        result["padding_share"] = Double(c.padded) / Double(budget)
        result["segment_accuracy"] = Double(c.matched) / Double(assigned)
        if c.dataTokens > 0 {
            result["privileged_leak_rate"] = Double(c.leaks) / Double(c.dataTokens)
        }
        result["mapping_clean"] = clean ? 1 : 0
        result["trained_protection_claimable"] = (c.supported == 1 && clean) ? 1 : 0
        return result
    }

    private func iseCounts() -> ISEDiagnosticCounts? {
        guard let matched = count("matched_tokens"),
              let leaks = count("privileged_leak_count"),
              let other = count("other_mismatch_count"),
              let padded = count("masked_padding_tokens"),
              let sequences = count("sequences"),
              let dataTokens = count("data_tokens"),
              let multibyte = count("multibyte_tokens"),
              let truncated = count("truncated_tokens"),
              let emptySpans = count("empty_spans"),
              let supported = count("supported", limit: 1)
        else { return nil }
        return ISEDiagnosticCounts(
            matched: matched,
            leaks: leaks,
            other: other,
            padded: padded,
            sequences: sequences,
            dataTokens: dataTokens,
            multibyte: multibyte,
            truncated: truncated,
            emptySpans: emptySpans,
            supported: supported
        )
    }
}
