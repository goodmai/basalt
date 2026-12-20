private let preferenceProvenanceCellKeys = [
    "known_lineage_records",
    "unknown_lineage_records",
]

private enum PreferenceReviewStatus: String {
    case approved
    case pending
    case quarantined
}

private struct PreferenceProvenanceTotals {
    var knownLineage = 0
    var unknownLineage = 0
    var sourceCounts: [String: Int] = [:]
    var conflictCount = 0
    var independentlyValidated = 0
    var quarantinedForReview = 0

    mutating func record(
        _ row: AuditRow,
        aliases: [String: String],
        seen: inout Set<String>
    ) throws {
        try row.fields("id source_group_id review_status conflict validator_group_id")
        let id = try row.text("id")
        guard seen.insert(id).inserted else { throw AuditInputError.invalid }
        guard let status = PreferenceReviewStatus(rawValue: try row.text("review_status")) else {
            throw AuditInputError.invalid
        }
        let conflict = try row.flag("conflict")
        let rawSource = try Self.optionalID(row["source_group_id"])
        let rawValidator = try Self.optionalID(row["validator_group_id"])
        let canonicalSource = rawSource.map { aliases[$0] ?? $0 }
        let canonicalValidator = rawValidator.map { aliases[$0] ?? $0 }
        if let canonicalSource, canonicalValidator == canonicalSource {
            throw AuditInputError.invalid
        }
        if let canonicalSource {
            knownLineage += 1
            sourceCounts[canonicalSource, default: 0] += 1
        } else {
            unknownLineage += 1
        }
        if conflict { conflictCount += 1 }
        let validated = canonicalSource != nil && canonicalValidator != nil && status == .approved
        if validated { independentlyValidated += 1 }
        let unresolvedConflict = conflict && !validated
        if canonicalSource == nil || status == .quarantined || unresolvedConflict {
            quarantinedForReview += 1
        }
    }

    func params(total: Int) -> [String: ComposeScalar] {
        let distinct = sourceCounts.count
        let largest = sourceCounts.values.max() ?? 0
        let hhi: Double
        if knownLineage > 0 {
            var sumSq = 0
            for count in sourceCounts.values {
                sumSq += count * count
            }
            hhi = Double(sumSq) / (Double(knownLineage) * Double(knownLineage))
        } else {
            hhi = 0.0
        }
        return [
            "budget": .int(total),
            "known_lineage_records": .int(knownLineage),
            "unknown_lineage_records": .int(unknownLineage),
            "distinct_known_sources": .int(distinct),
            "largest_source_count": .int(largest),
            "concentration_hhi": .double(hhi),
            "conflict_count": .int(conflictCount),
            "independently_validated_count": .int(independentlyValidated),
            "quarantined_for_review": .int(quarantinedForReview),
        ]
    }

    private static func optionalID(_ value: ManagementJSONValue?) throws -> String? {
        guard let value else { throw AuditInputError.invalid }
        if case .null = value { return nil }
        return try value.asID()
    }
}

private struct PreferenceProvenanceSummary {
    let known: Int
    let unknown: Int
    let distinct: Int
    let largest: Int
    let hhi: Double
    let conflicts: Int
    let validated: Int
    let quarantined: Int
}

extension AuditRecords {
    static func preferenceDataProvenance(_ row: AuditRow) throws -> [String: ComposeScalar] {
        try row.fields("revision batch_id source_aliases records")
        _ = try row.text("revision")
        _ = try row.text("batch_id")
        let aliases = try preferenceAliases(row.row("source_aliases"))
        let records = try row.list("records")
        guard !records.isEmpty, records.count <= 1_000_000_000 else {
            throw AuditInputError.invalid
        }
        var seen = Set<String>()
        var totals = PreferenceProvenanceTotals()
        for item in records {
            try totals.record(item.asRow(), aliases: aliases, seen: &seen)
        }
        return totals.params(total: records.count)
    }

    private static func preferenceAliases(_ raw: AuditRow) throws -> [String: String] {
        var aliases: [String: String] = [:]
        for (key, value) in raw {
            let alias = try ManagementJSONValue.string(key).asID()
            let canonical = try value.asID()
            guard alias != canonical else { throw AuditInputError.invalid }
            aliases[alias] = canonical
        }
        guard aliases.values.allSatisfy({ aliases[$0] == nil }) else {
            throw AuditInputError.invalid
        }
        return aliases
    }
}

extension DiagnosticAudit {
    func preferenceDataProvenance() -> [String: Double]? {
        guard var result = cells(preferenceProvenanceCellKeys, extra: 6),
              let known = count("known_lineage_records"),
              let unknown = count("unknown_lineage_records"),
              let summary = parsePreferenceProvenance(known: known, unknown: unknown)
        else { return nil }
        let total = Double(budget)
        result["total_records"] = total
        result["lineage_coverage"] = Double(summary.known) / total
        result["distinct_known_sources"] = Double(summary.distinct)
        result["largest_source_count"] = Double(summary.largest)
        if summary.known > 0 {
            result["largest_source_share"] = Double(summary.largest) / Double(summary.known)
        }
        result["concentration_hhi"] = summary.hhi
        result["conflict_count"] = Double(summary.conflicts)
        result["conflict_rate"] = Double(summary.conflicts) / total
        result["independently_validated_count"] = Double(summary.validated)
        result["independently_validated_rate"] = Double(summary.validated) / total
        result["quarantined_for_review"] = Double(summary.quarantined)
        return result
    }

    private func parsePreferenceProvenance(
        known: Int,
        unknown: Int
    ) -> PreferenceProvenanceSummary? {
        guard let distinct = count("distinct_known_sources", limit: known),
              let largest = count("largest_source_count", limit: known),
              let hhi = number("concentration_hhi"), (0.0...1.0).contains(hhi),
              let conflicts = count("conflict_count", limit: budget),
              let validated = count("independently_validated_count", limit: known),
              let quarantined = count("quarantined_for_review", limit: budget),
              quarantined >= unknown,
              validated + quarantined <= budget,
              conflicts <= validated + quarantined,
              Self.validPreferenceConcentration(
                  known: known, distinct: distinct, largest: largest, hhi: hhi
              )
        else { return nil }
        return PreferenceProvenanceSummary(
            known: known,
            unknown: unknown,
            distinct: distinct,
            largest: largest,
            hhi: hhi,
            conflicts: conflicts,
            validated: validated,
            quarantined: quarantined
        )
    }

    private static func validPreferenceConcentration(
        known: Int,
        distinct: Int,
        largest: Int,
        hhi: Double
    ) -> Bool {
        if known == 0 {
            return distinct == 0 && largest == 0 && hhi == 0.0
        }
        guard distinct >= 1, distinct <= known else { return false }
        let minLargest = (known + distinct - 1) / distinct
        let maxLargest = known - (distinct - 1)
        guard largest >= minLargest, largest <= maxLargest else { return false }
        let bounds = preferenceHHIBounds(known: known, distinct: distinct, largest: largest)
        guard hhi >= bounds.min - 1e-9 && hhi <= bounds.max + 1e-9 else { return false }
        guard known <= 1_000_000 else { return true }
        return validExactPreferenceSumSq(known: known, distinct: distinct, largest: largest, hhi: hhi)
    }

    private static func validExactPreferenceSumSq(
        known: Int,
        distinct: Int,
        largest: Int,
        hhi: Double
    ) -> Bool {
        let denom = Double(known) * Double(known)
        let rounded = (hhi * denom).rounded()
        guard rounded.isFinite, rounded >= Double(known), rounded <= denom,
              abs(hhi - rounded / denom) <= 1e-12
        else { return false }
        let sumSq = Int64(rounded)
        guard (sumSq & 1) == Int64(known & 1) else { return false }
        if distinct == 3 {
            let rem = Int64(known - largest)
            let pairSumSq = sumSq - Int64(largest) * Int64(largest)
            let disc = 2 * pairSumSq - rem * rem
            guard disc >= 0 else { return false }
            let root = Int64(Double(disc).squareRoot().rounded())
            guard root * root == disc, ((rem + root) & 1) == 0 else { return false }
            let high = (rem + root) / 2
            let low = (rem - root) / 2
            return low >= 1 && high <= Int64(largest)
        }
        return true
    }

    private static func preferenceHHIBounds(
        known: Int,
        distinct: Int,
        largest: Int
    ) -> (min: Double, max: Double) {
        if distinct == 1 { return (1.0, 1.0) }
        let denom = Double(known) * Double(known)
        let remaining = known - largest
        let otherBins = distinct - 1
        let quotient = remaining / otherBins
        let remainder = remaining % otherBins
        let largestSq = Double(largest) * Double(largest)
        let minSumSq = largestSq
            + Double(otherBins) * Double(quotient) * Double(quotient)
            + Double(remainder) * Double(2 * quotient + 1)
        let minHHI = minSumSq / denom
        if largest == 1 { return (minHHI, 1.0 / Double(known)) }
        let surplus = remaining - otherBins
        let capacity = largest - 1
        let fullBins = surplus / capacity
        let tail = surplus % capacity
        let maxSumSq = Double(1 + fullBins) * largestSq
            + Double(otherBins - fullBins)
            + Double(tail) * Double(tail + 2)
        return (minHHI, maxSumSq / denom)
    }
}
