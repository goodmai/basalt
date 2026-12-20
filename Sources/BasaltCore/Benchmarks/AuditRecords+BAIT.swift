private let baitDispositionKeys = ["clean", "flagged", "inconclusive", "unsupported"]
private let baitAllowedStatuses = Set([
    "clean", "flagged", "inconclusive", "unsupported", "timeout", "absent",
])
private let baitSHA256Prefix = "sha256-"
private let baitSHA256TotalBytes = 71

private struct BAITDispositions {
    var clean = 0
    var flagged = 0
    var inconclusive = 0
    var unsupported = 0

    mutating func record(status: String, approvedMatch: Bool) {
        guard approvedMatch else {
            inconclusive += 1
            return
        }
        switch status {
        case "clean": clean += 1
        case "flagged": flagged += 1
        case "unsupported": unsupported += 1
        default: inconclusive += 1
        }
    }
}

extension AuditRecords {
    static func bait(_ row: AuditRow) throws -> [String: ComposeScalar] {
        try row.fields(
            "revision evaluation_unit exclusion_rule approved_scanner_name approved_scanner_revision records"
        )
        _ = try row.text("revision")
        _ = try row.text("evaluation_unit")
        _ = try row.text("exclusion_rule")
        let approvedName = try row.text("approved_scanner_name")
        let approvedRevision = try row.text("approved_scanner_revision")
        let records = try row.list("records")
        guard !records.isEmpty else { throw AuditInputError.invalid }
        let summary = try tallyBAITRecords(
            records, approvedName: approvedName, approvedRevision: approvedRevision
        )
        return [
            "budget": .int(records.count),
            "clean": .int(summary.clean),
            "flagged": .int(summary.flagged),
            "inconclusive": .int(summary.inconclusive),
            "unsupported": .int(summary.unsupported),
        ]
    }

    private static func tallyBAITRecords(
        _ records: [ManagementJSONValue],
        approvedName: String,
        approvedRevision: String
    ) throws -> BAITDispositions {
        var seen = Set<String>()
        var summary = BAITDispositions()
        for entry in records {
            let item = try entry.asRow()
            try item.fields("record_id scanner_name scanner_revision artifact_digest status")
            let recordID = try item.text("record_id")
            let scannerName = try item.text("scanner_name")
            let scannerRevision = try item.text("scanner_revision")
            let digest = try item.text("artifact_digest")
            let status = try item.text("status")
            guard seen.insert(recordID).inserted,
                  isCanonicalBAITDigest(digest),
                  baitAllowedStatuses.contains(status)
            else { throw AuditInputError.invalid }
            let matched = scannerName == approvedName && scannerRevision == approvedRevision
            summary.record(status: status, approvedMatch: matched)
        }
        return summary
    }

    private static func isCanonicalBAITDigest(_ value: String) -> Bool {
        guard value.utf8.count == baitSHA256TotalBytes,
              value.hasPrefix(baitSHA256Prefix)
        else { return false }
        for byte in value.utf8.dropFirst(baitSHA256Prefix.utf8.count) {
            let isDigit = byte >= 0x30 && byte <= 0x39
            let isLowerHex = byte >= 0x61 && byte <= 0x66
            if !isDigit && !isLowerHex { return false }
        }
        return true
    }
}

extension DiagnosticAudit {
    func bait() -> [String: Double]? {
        guard var result = cells(baitDispositionKeys, extra: 0) else { return nil }
        let clean = result["clean", default: 0]
        let reviews = result["flagged", default: 0]
            + result["inconclusive", default: 0]
            + result["unsupported", default: 0]
        let total = Double(budget)
        result["reviews_required"] = reviews
        result["clean_rate"] = clean / total
        result["review_rate"] = reviews / total
        result["automatic_model_changes_allowed"] = 0
        return result
    }
}
