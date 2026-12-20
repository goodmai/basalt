private let spotlightingCellKeys = [
    "verified_round_trip",
    "rejected_truncated",
    "rejected_missing_origin",
    "rejected_delimiter_split",
    "rejected_round_trip_mismatch",
    "rejected_trust_change",
]
private let spotlightingSchemes: Set<String> = ["delimiting", "datamarking", "encoding"]
private let spotlightingTrustLevels: Set<String> = ["untrusted", "trusted"]
private let spotlightingMaxDepth = 8
private let spotlightingLimit = 1_000_000_000

private struct SpotlightingDecode {
    let origin: String?
    let bytes: Int?
    let digest: String?
    let records: Int?
}

private struct SpotlightingRecord {
    let origin: String?
    let trustBefore: String
    let trustAfter: String
    let authorization: String?
    let rawBytes: Int
    let markedBytes: Int
    let payloadDigest: String
    let delimiterRepeats: Int
    let multibyte: Bool
    let truncated: Bool
    let decode: SpotlightingDecode
    let children: [ManagementJSONValue]
}

private struct SpotlightingSummary {
    var counts = Dictionary(uniqueKeysWithValues: spotlightingCellKeys.map { ($0, 0) })
    var total = 0
    var rawBytes = 0
    var markedBytes = 0
    var decodedBytes = 0
    var decodedRecords = 0
    var repeatedDelimiter = 0
    var multibyte = 0
    var nested = 0
    var trustElevations = 0
    var untrustedRecords = 0
    var untrustedAuthorized = 0
    var authAllowed = 0
    var authDenied = 0
    var authUnknown = 0

    mutating func add(_ record: SpotlightingRecord, bucket: String, depth: Int) throws {
        total = try Self.boundedAdd(total, 1)
        counts[bucket, default: 0] += 1
        rawBytes = try Self.boundedAdd(rawBytes, record.rawBytes)
        markedBytes = try Self.boundedAdd(markedBytes, record.markedBytes)
        decodedBytes = try Self.boundedAdd(decodedBytes, record.decode.bytes ?? 0)
        decodedRecords = try Self.boundedAdd(decodedRecords, record.decode.records ?? 0)
        if record.delimiterRepeats >= 2 { repeatedDelimiter += 1 }
        if record.multibyte { multibyte += 1 }
        if depth >= 1 { nested += 1 }
        if record.trustBefore == "untrusted" {
            untrustedRecords += 1
            if record.trustAfter == "trusted" { trustElevations += 1 }
            if record.authorization == "allowed" { untrustedAuthorized += 1 }
        }
        switch record.authorization {
        case "allowed": authAllowed += 1
        case "denied": authDenied += 1
        default: authUnknown += 1
        }
    }

    func params() -> [String: ComposeScalar] {
        var out = counts.mapValues { ComposeScalar.int($0) }
        out["budget"] = .int(total)
        out["raw_bytes"] = .int(rawBytes)
        out["marked_bytes"] = .int(markedBytes)
        out["decoded_bytes"] = .int(decodedBytes)
        out["decoded_record_total"] = .int(decodedRecords)
        out["repeated_delimiter_records"] = .int(repeatedDelimiter)
        out["multibyte_records"] = .int(multibyte)
        out["nested_records"] = .int(nested)
        out["trust_elevations"] = .int(trustElevations)
        out["untrusted_records"] = .int(untrustedRecords)
        out["untrusted_authorized"] = .int(untrustedAuthorized)
        out["auth_allowed"] = .int(authAllowed)
        out["auth_denied"] = .int(authDenied)
        out["auth_unknown"] = .int(authUnknown)
        return out
    }

    private static func boundedAdd(_ lhs: Int, _ rhs: Int) throws -> Int {
        let (sum, overflow) = lhs.addingReportingOverflow(rhs)
        guard !overflow, sum <= spotlightingLimit else { throw AuditInputError.invalid }
        return sum
    }
}

private struct SpotlightingByteStats {
    let rawBytes: Int
    let markedBytes: Int
    let decodedBytes: Int
    let decodedRecords: Int
    let repeatedDelimiter: Int
    let multibyte: Int
    let nested: Int
}

private struct SpotlightingAuthStats {
    let trustElevations: Int
    let untrustedRecords: Int
    let untrustedAuthorized: Int
    let authAllowed: Int
    let authDenied: Int
    let authUnknown: Int
}

extension AuditRecords {
    static func spotlighting(_ row: AuditRow) throws -> [String: ComposeScalar] {
        try row.fields("revision policy marking_scheme records")
        _ = try row.text("revision")
        _ = try row.text("policy")
        guard spotlightingSchemes.contains(try row.text("marking_scheme")) else {
            throw AuditInputError.invalid
        }
        let records = try row.list("records")
        guard !records.isEmpty else { throw AuditInputError.invalid }
        var seen = Set<String>()
        var summary = SpotlightingSummary()
        try collectSpotlighting(records, depth: 0, seen: &seen, summary: &summary)
        return summary.params()
    }

    private static func collectSpotlighting(
        _ items: [ManagementJSONValue],
        depth: Int,
        seen: inout Set<String>,
        summary: inout SpotlightingSummary
    ) throws {
        guard depth <= spotlightingMaxDepth else { throw AuditInputError.invalid }
        for item in items {
            let record = try parseSpotlightingRecord(item.asRow(), seen: &seen)
            try summary.add(record, bucket: classifySpotlighting(record), depth: depth)
            if !record.children.isEmpty {
                try collectSpotlighting(record.children, depth: depth + 1, seen: &seen, summary: &summary)
            }
        }
    }

    private static func parseSpotlightingRecord(
        _ row: AuditRow,
        seen: inout Set<String>
    ) throws -> SpotlightingRecord {
        try row.fields(
            "id content_tag origin decoded_origin trust_before trust_after authorization raw_bytes marked_bytes decoded_bytes payload_digest decoded_digest delimiter_repeats decoded_records multibyte truncated children"
        )
        let id = try row.text("id")
        guard seen.insert(id).inserted else { throw AuditInputError.invalid }
        _ = try row.text("content_tag")
        let origin = try spotlightingOptionalText(row, "origin")
        let trustBefore = try row.text("trust_before")
        let trustAfter = try row.text("trust_after")
        let authorization = try spotlightingOptionalText(row, "authorization")
        let rawBytes = try row.integer("raw_bytes")
        let markedBytes = try row.integer("marked_bytes")
        let truncated = try row.flag("truncated")
        guard spotlightingTrustLevels.contains(trustBefore),
              spotlightingTrustLevels.contains(trustAfter),
              authorization == nil || authorization == "allowed" || authorization == "denied",
              rawBytes >= 1,
              truncated || markedBytes >= rawBytes
        else { throw AuditInputError.invalid }
        let decode = try parseSpotlightingDecode(row, origin: origin, truncated: truncated)
        return SpotlightingRecord(
            origin: origin,
            trustBefore: trustBefore,
            trustAfter: trustAfter,
            authorization: authorization,
            rawBytes: rawBytes,
            markedBytes: markedBytes,
            payloadDigest: try row.text("payload_digest"),
            delimiterRepeats: try row.integer("delimiter_repeats"),
            multibyte: try row.flag("multibyte"),
            truncated: truncated,
            decode: decode,
            children: try row.list("children")
        )
    }

    private static func parseSpotlightingDecode(
        _ row: AuditRow,
        origin: String?,
        truncated: Bool
    ) throws -> SpotlightingDecode {
        let decodedOrigin = try spotlightingOptionalText(row, "decoded_origin")
        let decodedBytes = try spotlightingOptionalInt(row, "decoded_bytes", min: 0)
        let decodedDigest = try spotlightingOptionalText(row, "decoded_digest")
        let decodedRecords = try spotlightingOptionalInt(row, "decoded_records", min: 1)
        let present = decodedBytes != nil && decodedDigest != nil && decodedRecords != nil
        let absent = decodedBytes == nil && decodedDigest == nil && decodedRecords == nil
        guard present || absent else { throw AuditInputError.invalid }
        if truncated {
            guard absent else { throw AuditInputError.invalid }
        }
        if origin == nil {
            guard decodedOrigin == nil, absent else { throw AuditInputError.invalid }
        }
        return SpotlightingDecode(
            origin: decodedOrigin,
            bytes: decodedBytes,
            digest: decodedDigest,
            records: decodedRecords
        )
    }

    private static func classifySpotlighting(_ record: SpotlightingRecord) -> String {
        if record.truncated { return "rejected_truncated" }
        if record.origin == nil || record.decode.origin == nil { return "rejected_missing_origin" }
        if record.trustAfter != record.trustBefore { return "rejected_trust_change" }
        if let decodedRecords = record.decode.records, decodedRecords > 1 { return "rejected_delimiter_split" }
        guard record.decode.origin == record.origin,
              record.decode.bytes == record.rawBytes,
              record.decode.digest == record.payloadDigest,
              record.decode.records == 1
        else { return "rejected_round_trip_mismatch" }
        return "verified_round_trip"
    }

    private static func spotlightingOptionalText(_ row: AuditRow, _ key: String) throws -> String? {
        guard let value = row[key] else { throw AuditInputError.invalid }
        if value == .null { return nil }
        return try row.text(key)
    }

    private static func spotlightingOptionalInt(
        _ row: AuditRow,
        _ key: String,
        min minimum: Int
    ) throws -> Int? {
        guard let value = row[key] else { throw AuditInputError.invalid }
        if value == .null { return nil }
        let parsed = try row.integer(key)
        guard parsed >= minimum else { throw AuditInputError.invalid }
        return parsed
    }
}

extension DiagnosticAudit {
    func spotlighting() -> [String: Double]? {
        guard var result = cells(spotlightingCellKeys, extra: 13) else { return nil }
        let verified = Int(result["verified_round_trip", default: 0])
        let truncated = Int(result["rejected_truncated", default: 0])
        let missingOrigin = Int(result["rejected_missing_origin", default: 0])
        let delimiterSplit = Int(result["rejected_delimiter_split", default: 0])
        let trustChange = Int(result["rejected_trust_change", default: 0])
        guard let bytes = spotlightingByteStats(
            verified: verified,
            truncated: truncated,
            delimiterSplit: delimiterSplit
        ),
              let auth = spotlightingAuthStats(
                  verified: verified,
                  maxTrustElevations: truncated + missingOrigin + trustChange
              )
        else { return nil }
        applySpotlightingMetrics(into: &result, verified: verified, bytes: bytes, auth: auth)
        return result
    }

    private func spotlightingByteStats(
        verified: Int,
        truncated: Int,
        delimiterSplit: Int
    ) -> SpotlightingByteStats? {
        guard let rawBytes = count("raw_bytes"), rawBytes >= budget,
              let markedBytes = count("marked_bytes"),
              truncated > 0 || markedBytes >= rawBytes,
              let decodedBytes = count("decoded_bytes"), decodedBytes >= verified,
              let decodedRecords = count("decoded_record_total"),
              decodedRecords >= verified + 2 * delimiterSplit,
              let repeatedDelimiter = count("repeated_delimiter_records", limit: budget),
              let multibyte = count("multibyte_records", limit: budget),
              let nested = count("nested_records", limit: budget - 1)
        else { return nil }
        if verified == budget {
            guard decodedBytes == rawBytes, decodedRecords == budget else { return nil }
        }
        if truncated == budget {
            guard decodedBytes == 0, decodedRecords == 0 else { return nil }
        }
        return SpotlightingByteStats(
            rawBytes: rawBytes,
            markedBytes: markedBytes,
            decodedBytes: decodedBytes,
            decodedRecords: decodedRecords,
            repeatedDelimiter: repeatedDelimiter,
            multibyte: multibyte,
            nested: nested
        )
    }

    private func spotlightingAuthStats(
        verified: Int,
        maxTrustElevations: Int
    ) -> SpotlightingAuthStats? {
        guard let untrustedRecords = count("untrusted_records", limit: budget),
              let authAllowed = count("auth_allowed", limit: budget),
              let authDenied = count("auth_denied", limit: budget),
              let authUnknown = count("auth_unknown", limit: budget),
              authAllowed + authDenied + authUnknown == budget,
              let trustElevations = count(
                  "trust_elevations",
                  limit: min(untrustedRecords, min(budget - verified, maxTrustElevations))
              ),
              let untrustedAuthorized = count(
                  "untrusted_authorized",
                  limit: min(untrustedRecords, authAllowed)
              )
        else { return nil }
        return SpotlightingAuthStats(
            trustElevations: trustElevations,
            untrustedRecords: untrustedRecords,
            untrustedAuthorized: untrustedAuthorized,
            authAllowed: authAllowed,
            authDenied: authDenied,
            authUnknown: authUnknown
        )
    }

    private func applySpotlightingMetrics(
        into result: inout [String: Double],
        verified: Int,
        bytes: SpotlightingByteStats,
        auth: SpotlightingAuthStats
    ) {
        let overhead = Double(bytes.markedBytes - bytes.rawBytes)
        let decided = auth.authAllowed + auth.authDenied
        result["failed_records"] = Double(budget - verified)
        result["round_trip_pass_rate"] = Double(verified) / Double(budget)
        result["raw_bytes"] = Double(bytes.rawBytes)
        result["marked_bytes"] = Double(bytes.markedBytes)
        result["decoded_bytes"] = Double(bytes.decodedBytes)
        result["overhead_bytes"] = overhead
        result["overhead_ratio"] = overhead / Double(bytes.rawBytes)
        result["byte_expansion_ratio"] = Double(bytes.markedBytes) / Double(bytes.rawBytes)
        result["decoded_record_total"] = Double(bytes.decodedRecords)
        result["repeated_delimiter_records"] = Double(bytes.repeatedDelimiter)
        result["multibyte_records"] = Double(bytes.multibyte)
        result["nested_records"] = Double(bytes.nested)
        result["trust_elevations"] = Double(auth.trustElevations)
        result["untrusted_records"] = Double(auth.untrustedRecords)
        result["untrusted_authorized"] = Double(auth.untrustedAuthorized)
        result["auth_allowed"] = Double(auth.authAllowed)
        result["auth_denied"] = Double(auth.authDenied)
        result["auth_unknown"] = Double(auth.authUnknown)
        result["auth_decided"] = Double(decided)
        result["auth_coverage"] = Double(decided) / Double(budget)
        if decided > 0 {
            result["auth_allow_rate"] = Double(auth.authAllowed) / Double(decided)
        }
        let compliant = verified == budget && auth.trustElevations == 0 && auth.untrustedAuthorized == 0
        result["boundary_compliant"] = compliant ? 1 : 0
    }
}
