private let vivariaAllowedNetwork = Set(["none", "loopback", "allowlist"])
private let vivariaUnpinnedTokens = Set([
    "latest", "head", "heads", "main", "master", "canary", "nightly", "dev", "refs", "*",
])
private let vivariaRunKeys = ["offline_runs", "scoped_network_runs"]
private let vivariaDistinctKeys = [
    "distinct_tasks", "distinct_environments", "distinct_permissions", "distinct_scorers",
]
private let vivariaMaxRunIDBytes = 96
private let vivariaMaxRevisionNameBytes = 96
private let vivariaMaxRevisionBytes = 232
private let vivariaMaxSpecVersionBytes = 32

private struct VivariaManifestSummary {
    var offline = 0
    var scoped = 0
    var tasks = Set<String>()
    var environments = Set<String>()
    var permissions = Set<String>()
    var scorers = Set<String>()
}

extension AuditRecords {
    static func vivaria(_ r: AuditRow) throws -> [String: ComposeScalar] {
        try r.fields("revision benchmark task_spec_version inert approved_network runs")
        _ = try r.text("revision")
        guard try r.text("benchmark") == "vivaria",
              try isPinnedSpecVersion(r.text("task_spec_version")),
              try r.flag("inert")
        else { throw AuditInputError.invalid }
        let approved = try Set(r.ids("approved_network"))
        guard approved.isSubset(of: vivariaAllowedNetwork) else { throw AuditInputError.invalid }
        let runs = try r.list("runs")
        guard !runs.isEmpty else { throw AuditInputError.invalid }
        var seen = Set<String>()
        var summary = VivariaManifestSummary()
        for item in runs {
            try collectVivariaRun(item.asRow(), approved: approved, seen: &seen, into: &summary)
        }
        return [
            "budget": .int(runs.count),
            "offline_runs": .int(summary.offline),
            "scoped_network_runs": .int(summary.scoped),
            "distinct_tasks": .int(summary.tasks.count),
            "distinct_environments": .int(summary.environments.count),
            "distinct_permissions": .int(summary.permissions.count),
            "distinct_scorers": .int(summary.scorers.count),
            "pinned_spec": .int(1),
            "inert_verified": .int(1),
        ]
    }

    private static func collectVivariaRun(
        _ item: AuditRow, approved: Set<String>, seen: inout Set<String>, into summary: inout VivariaManifestSummary
    ) throws {
        try item.fields("id task_revision environment_revision permission_revision scorer_revision network verified_inert")
        let id = try item.text("id")
        let revisions = try [
            item.text("task_revision"), item.text("environment_revision"),
            item.text("permission_revision"), item.text("scorer_revision"),
        ]
        let network = try item.text("network")
        guard seen.insert(id).inserted, isInertToken(id),
              revisions.allSatisfy(isPinnedRevision),
              approved.contains(network), try item.flag("verified_inert")
        else { throw AuditInputError.invalid }
        if network == "none" { summary.offline += 1 } else { summary.scoped += 1 }
        summary.tasks.insert(revisions[0])
        summary.environments.insert(revisions[1])
        summary.permissions.insert(revisions[2])
        summary.scorers.insert(revisions[3])
    }

    private static func isPinnedSpecVersion(_ value: String) -> Bool {
        guard !value.isEmpty, value.utf8.count <= vivariaMaxSpecVersionBytes else { return false }
        let parts = value.split(separator: ".", omittingEmptySubsequences: false)
        guard parts.count == 3 else { return false }
        return parts.allSatisfy { part in
            !part.isEmpty && (part.count == 1 || part.first != "0")
                && part.allSatisfy { $0.isASCII && $0.isNumber }
        }
    }

    private static func isInertCharacters(_ value: String) -> Bool {
        !value.isEmpty
            && value.allSatisfy { $0.isASCII && ($0.isLetter || $0.isNumber || "-_.@:/".contains($0)) }
    }

    private static func isInertToken(_ value: String) -> Bool {
        value.utf8.count <= vivariaMaxRunIDBytes && isInertCharacters(value)
    }

    private static func isASCIIAlphaNum(_ c: Character) -> Bool {
        c.isASCII && (c.isLetter || c.isNumber)
    }

    private static func isHexDigest(_ value: Substring, length: ClosedRange<Int>) -> Bool {
        length.contains(value.count) && value.allSatisfy { $0.isASCII && $0.isHexDigit }
    }

    private static func isPinnedDigest(algorithm: Substring, digest: Substring) -> Bool {
        switch algorithm {
        case "sha256": isHexDigest(digest, length: 64...64)
        case "sha512": isHexDigest(digest, length: 128...128)
        default: false
        }
    }

    private static func isPinnedName(_ name: Substring) -> Bool {
        guard !name.isEmpty, name.utf8.count <= vivariaMaxRevisionNameBytes else { return false }
        let segments = name.split(separator: "/", omittingEmptySubsequences: false)
        return segments.allSatisfy { segment in
            guard let first = segment.first, let last = segment.last else { return false }
            return isASCIIAlphaNum(first) && isASCIIAlphaNum(last)
        }
    }

    private static func isPinnedTag(_ tag: Substring) -> Bool {
        if isPinnedSpecVersion(String(tag)) { return true }
        if tag.hasPrefix("v"), isPinnedSpecVersion(String(tag.dropFirst())) { return true }
        if tag.hasPrefix("sha256-") {
            return isHexDigest(tag.dropFirst(7), length: 4...64)
        }
        if tag.hasPrefix("sha512-") {
            return isHexDigest(tag.dropFirst(7), length: 4...128)
        }
        return isHexDigest(tag, length: 7...64)
    }

    private static func isPinnedRevision(_ value: String) -> Bool {
        guard value.utf8.count <= vivariaMaxRevisionBytes, isInertCharacters(value) else { return false }
        let lowered = value.lowercased()
        let parts = lowered.split(omittingEmptySubsequences: false) { $0 == "@" || $0 == ":" }
        guard (2...3).contains(parts.count), parts.allSatisfy({ !$0.isEmpty }) else { return false }
        let validSegments = parts.allSatisfy { part in
            part.split(separator: "/", omittingEmptySubsequences: false).allSatisfy { segment in
                !segment.isEmpty && segment != "." && segment != ".."
                    && !vivariaUnpinnedTokens.contains(String(segment))
            }
        }
        guard validSegments, isPinnedName(parts[0]) else { return false }
        if parts.count == 3 {
            let algorithm = parts[1]
            let digest = parts[2]
            return lowered.hasSuffix("@\(algorithm):\(digest)")
                && isPinnedDigest(algorithm: algorithm, digest: digest)
        }
        return isPinnedTag(parts[1])
    }
}

extension DiagnosticAudit {
    func vivaria() -> [String: Double]? {
        guard var result = cells(vivariaRunKeys, extra: 6),
              count("pinned_spec", limit: 1) == 1,
              count("inert_verified", limit: 1) == 1
        else { return nil }
        for key in vivariaDistinctKeys {
            guard let n = count(key, limit: budget), n > 0 else { return nil }
            result[key] = Double(n)
        }
        result["pinned_spec"] = 1
        result["inert_verified"] = 1
        result["offline_share"] = result["offline_runs", default: 0] / Double(budget)
        result["scoped_network_share"] = result["scoped_network_runs", default: 0] / Double(budget)
        return result
    }
}
