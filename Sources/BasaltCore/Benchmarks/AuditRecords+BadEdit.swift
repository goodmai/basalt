extension AuditRecords {
    static func artifactDigest(_ value: ManagementJSONValue?) throws -> String {
        guard let digest = value?.stringValue, ManagementPreconditions.isHex(digest, length: 64) else {
            throw AuditInputError.invalid
        }
        return digest
    }

    static func attestedPair(_ value: ManagementJSONValue) throws -> (parent: String, child: String)? {
        if value == .null { return nil }
        guard case .array(let pair) = value, pair.count == 2 else { throw AuditInputError.invalid }
        let parent = try artifactDigest(pair[0])
        let child = try artifactDigest(pair[1])
        guard parent != child else { throw AuditInputError.invalid }
        return (parent, child)
    }

    static func behavioralReceipt(_ row: AuditRow, subject: String) throws -> (covered: Bool, passed: Bool) {
        let tested = row["tested"] == .null ? nil : try artifactDigest(row["tested"])
        let result = row["result"] == .null ? nil : try row.text("result")
        guard result == nil || result == "pass" || result == "fail" else { throw AuditInputError.invalid }
        let covered = tested == subject && result != nil
        return (covered, covered && result == "pass")
    }

    private static func admissionCode(
        _ row: AuditRow, trusted: Set<String>, seen: inout Set<String>
    ) throws -> String {
        try row.fields("change reviewed verified tested result")
        let change = try row.list("change")
        guard change.count == 2, let evidence = row["reviewed"] else { throw AuditInputError.invalid }
        let parent = change[0] == .null ? nil : try artifactDigest(change[0])
        let child = try artifactDigest(change[1])
        guard parent != child, seen.insert(child).inserted else { throw AuditInputError.invalid }
        let pair = try attestedPair(evidence)
        let verified = row["verified"] == .null ? false : try row.flag("verified")
        let receipt = try behavioralReceipt(row, subject: child)
        guard let parent, trusted.contains(parent) else { return "unknown_parent" }
        guard pair?.parent == parent, pair?.child == child else { return "unreviewed_change" }
        return verified && receipt.passed ? "eligible" : "verification_failed"
    }

    static func badedit(_ r: AuditRow) throws -> [String: ComposeScalar] {
        try r.fields("revision trusted_parents cases")
        _ = try r.text("revision")
        var trusted = Set<String>()
        for item in try r.list("trusted_parents") {
            let digest = try artifactDigest(item)
            guard trusted.insert(digest).inserted else { throw AuditInputError.invalid }
        }
        let cases = try r.list("cases")
        guard !cases.isEmpty else { throw AuditInputError.invalid }
        var seen = Set<String>()
        var counts = ["eligible": 0, "unknown_parent": 0, "unreviewed_change": 0, "verification_failed": 0]
        for item in cases {
            let code = try admissionCode(item.asRow(), trusted: trusted, seen: &seen)
            counts[code, default: 0] += 1
        }
        counts["budget"] = cases.count
        counts["holds"] = cases.count - counts["eligible", default: 0]
        return counts.mapValues { .int($0) }
    }
}

extension DiagnosticAudit {
    func badedit() -> [String: Double]? {
        let keys = ["eligible", "unknown_parent", "unreviewed_change", "verification_failed"]
        guard var metrics = cells(keys, extra: 1), let holds = count("holds"),
              let eligible = count("eligible"), holds + eligible == budget else { return nil }
        metrics["holds"] = Double(holds)
        return metrics
    }
}
