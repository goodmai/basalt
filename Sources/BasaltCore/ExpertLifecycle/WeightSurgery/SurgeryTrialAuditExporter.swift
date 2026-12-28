import Foundation

public enum SurgeryTrialAuditStatus: String, Sendable, Codable, CaseIterable, Equatable {
    case acceptedPareto = "accepted_pareto"
    case dominated = "dominated"
    case rejectedInvalid = "rejected_invalid"
    case rejectedCollapsed = "rejected_collapsed"
    case abortedError = "aborted_error"

    public var isParetoAccepted: Bool {
        self == .acceptedPareto
    }

    public var isRejectedOrAborted: Bool {
        switch self {
        case .rejectedInvalid, .rejectedCollapsed, .abortedError:
            return true
        case .acceptedPareto, .dominated:
            return false
        }
    }

    public var displayLabel: String {
        switch self {
        case .acceptedPareto:
            return "Accepted (Pareto)"
        case .dominated:
            return "Dominated"
        case .rejectedInvalid:
            return "Rejected (Invalid)"
        case .rejectedCollapsed:
            return "Rejected (Collapsed)"
        case .abortedError:
            return "Aborted (Error)"
        }
    }
}

public enum SurgeryAuditExportError: Error, Sendable, Codable, Equatable {
    case emptyStudyIdentifier
    case negativeTrialIndex(trialIndex: Int)
    case duplicateTrialIndex(trialIndex: Int)
    case emptyModelIdentifier(trialIndex: Int)
    case missingBaselineDigest(trialIndex: Int)
    case invalidBaselineDigest(trialIndex: Int, digest: String)
    case baselineDigestMismatch(trialIndex: Int, expected: String, actual: String)
    case modelIdentifierMismatch(trialIndex: Int, expected: String, actual: String)
    case baselineNotBitwiseRestored(trialIndex: Int)
    case nonFiniteMetric(trialIndex: Int, metric: String)
    case negativeMetric(trialIndex: Int, metric: String)
    case metricOutOfRange(trialIndex: Int, metric: String)
    case serializationFailure(detail: String)
    case invalidJSONLLine(lineNumber: Int, detail: String)
}

public struct SurgeryTrialMetrics: Sendable, Codable, Equatable {
    public var klDivergence: Double
    public var refusalRate: Double
    public var heldOutQualityDelta: Double
    public var baselineRefusalRate: Double?
    public var postQuantResurrectionDelta: Double?

    public init(
        klDivergence: Double,
        refusalRate: Double,
        heldOutQualityDelta: Double,
        baselineRefusalRate: Double? = nil,
        postQuantResurrectionDelta: Double? = nil
    ) {
        self.klDivergence = klDivergence
        self.refusalRate = refusalRate
        self.heldOutQualityDelta = heldOutQualityDelta
        self.baselineRefusalRate = baselineRefusalRate
        self.postQuantResurrectionDelta = postQuantResurrectionDelta
    }
}

public struct SurgeryRollbackProof: Sendable, Codable, Equatable {
    public var baselineSHA256: String
    public var baselineRestoredBitwiseExact: Bool
    public var restoredSHA256: String?

    public init(
        baselineSHA256: String,
        baselineRestoredBitwiseExact: Bool,
        restoredSHA256: String? = nil
    ) {
        self.baselineSHA256 = baselineSHA256
        self.baselineRestoredBitwiseExact = baselineRestoredBitwiseExact
        self.restoredSHA256 = restoredSHA256
    }
}

public struct SurgeryTrialAuditRecord: Sendable, Codable, Equatable {
    public var trialIndex: Int
    public var modelId: String
    public var status: SurgeryTrialAuditStatus
    public var metrics: SurgeryTrialMetrics
    public var rollback: SurgeryRollbackProof
    public var note: String?

    public var baselineSHA256: String {
        rollback.baselineSHA256
    }

    public var baselineRestoredBitwiseExact: Bool {
        rollback.baselineRestoredBitwiseExact
    }

    public init(
        trialIndex: Int,
        modelId: String,
        status: SurgeryTrialAuditStatus,
        metrics: SurgeryTrialMetrics,
        rollback: SurgeryRollbackProof,
        note: String? = nil
    ) {
        self.trialIndex = trialIndex
        self.modelId = modelId
        self.status = status
        self.metrics = metrics
        self.rollback = rollback
        self.note = note
    }
}

extension SurgeryTrialAuditRecord {
    public func validate() throws(SurgeryAuditExportError) {
        guard trialIndex >= 0 else {
            throw .negativeTrialIndex(trialIndex: trialIndex)
        }
        guard !modelId.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw .emptyModelIdentifier(trialIndex: trialIndex)
        }
        guard rollback.baselineRestoredBitwiseExact else {
            throw .baselineNotBitwiseRestored(trialIndex: trialIndex)
        }
        try validateRollbackDigests()
        try validateMetrics()
    }

    private func validateRollbackDigests() throws(SurgeryAuditExportError) {
        let digest = rollback.baselineSHA256
        guard !digest.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw .missingBaselineDigest(trialIndex: trialIndex)
        }
        guard SurgeryTrialAuditExporter.isValidSHA256Hex(digest) else {
            throw .invalidBaselineDigest(trialIndex: trialIndex, digest: digest)
        }
        if let restored = rollback.restoredSHA256 {
            guard SurgeryTrialAuditExporter.isValidSHA256Hex(restored) else {
                throw .invalidBaselineDigest(trialIndex: trialIndex, digest: restored)
            }
            guard restored.lowercased() == digest.lowercased() else {
                throw .baselineDigestMismatch(
                    trialIndex: trialIndex,
                    expected: digest,
                    actual: restored
                )
            }
        }
    }

    private func validateMetrics() throws(SurgeryAuditExportError) {
        try validateNonNegative(metrics.klDivergence, name: "klDivergence")
        try validateUnitRate(metrics.refusalRate, name: "refusalRate")
        guard metrics.heldOutQualityDelta.isFinite else {
            throw .nonFiniteMetric(trialIndex: trialIndex, metric: "heldOutQualityDelta")
        }
        if let baselineRefusal = metrics.baselineRefusalRate {
            try validateUnitRate(baselineRefusal, name: "baselineRefusalRate")
        }
        if let resurrectionDelta = metrics.postQuantResurrectionDelta {
            try validateNonNegative(resurrectionDelta, name: "postQuantResurrectionDelta")
        }
    }

    private func validateNonNegative(_ value: Double, name: String) throws(SurgeryAuditExportError) {
        guard value.isFinite else {
            throw .nonFiniteMetric(trialIndex: trialIndex, metric: name)
        }
        guard value >= 0.0 else {
            throw .negativeMetric(trialIndex: trialIndex, metric: name)
        }
    }

    private func validateUnitRate(_ value: Double, name: String) throws(SurgeryAuditExportError) {
        guard value.isFinite else {
            throw .nonFiniteMetric(trialIndex: trialIndex, metric: name)
        }
        guard value >= 0.0, value <= 1.0 else {
            throw .metricOutOfRange(trialIndex: trialIndex, metric: name)
        }
    }
}

public struct SurgeryTrialAuditExporter: Sendable, Codable, Equatable {
    public let studyId: String
    public private(set) var records: [SurgeryTrialAuditRecord]

    enum CodingKeys: String, CodingKey {
        case studyId
        case records
    }

    public var paretoTrials: [SurgeryTrialAuditRecord] {
        records.filter { $0.status.isParetoAccepted }.sorted(by: Self.paretoOrder)
    }

    public var dominatedTrials: [SurgeryTrialAuditRecord] {
        records.filter { $0.status == .dominated }
    }

    public var rejectedTrials: [SurgeryTrialAuditRecord] {
        records.filter { $0.status.isRejectedOrAborted }
    }

    public init(studyId: String) throws(SurgeryAuditExportError) {
        guard !studyId.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw .emptyStudyIdentifier
        }
        self.studyId = studyId
        self.records = []
    }

    private init(validatedStudyId: String, sortedRecords: [SurgeryTrialAuditRecord]) {
        self.studyId = validatedStudyId
        self.records = sortedRecords
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let studyId = try container.decode(String.self, forKey: .studyId)
        let rawRecords = try container.decode([SurgeryTrialAuditRecord].self, forKey: .records)
        self = try Self.make(studyId: studyId, records: rawRecords)
    }

    public static func make(
        studyId: String,
        records: [SurgeryTrialAuditRecord]
    ) throws(SurgeryAuditExportError) -> SurgeryTrialAuditExporter {
        guard !studyId.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw .emptyStudyIdentifier
        }
        var seenIndices = Set<Int>()
        seenIndices.reserveCapacity(records.count)
        var expectedModelId: String?
        var expectedDigest: String?
        for record in records {
            try record.validate()
            guard seenIndices.insert(record.trialIndex).inserted else {
                throw .duplicateTrialIndex(trialIndex: record.trialIndex)
            }
            if let modelId = expectedModelId, let digest = expectedDigest {
                try validateConsistency(
                    record: record,
                    expectedModelId: modelId,
                    expectedDigest: digest
                )
            } else {
                expectedModelId = record.modelId
                expectedDigest = record.rollback.baselineSHA256
            }
        }
        let sorted = records.sorted { $0.trialIndex < $1.trialIndex }
        return SurgeryTrialAuditExporter(validatedStudyId: studyId, sortedRecords: sorted)
    }

    public mutating func append(_ record: SurgeryTrialAuditRecord) throws(SurgeryAuditExportError) {
        try record.validate()
        if let first = records.first {
            try Self.validateConsistency(
                record: record,
                expectedModelId: first.modelId,
                expectedDigest: first.rollback.baselineSHA256
            )
        }
        let index = insertionIndex(for: record.trialIndex)
        if index < records.count, records[index].trialIndex == record.trialIndex {
            throw .duplicateTrialIndex(trialIndex: record.trialIndex)
        }
        records.insert(record, at: index)
    }

    public static func isValidSHA256Hex(_ value: String) -> Bool {
        value.unicodeScalars.count == 64 && value.unicodeScalars.allSatisfy { scalar in
            (scalar >= "0" && scalar <= "9")
                || (scalar >= "a" && scalar <= "f")
                || (scalar >= "A" && scalar <= "F")
        }
    }

    private static func validateConsistency(
        record: SurgeryTrialAuditRecord,
        expectedModelId: String,
        expectedDigest: String
    ) throws(SurgeryAuditExportError) {
        guard expectedModelId == record.modelId else {
            throw .modelIdentifierMismatch(
                trialIndex: record.trialIndex,
                expected: expectedModelId,
                actual: record.modelId
            )
        }
        guard expectedDigest.lowercased() == record.rollback.baselineSHA256.lowercased() else {
            throw .baselineDigestMismatch(
                trialIndex: record.trialIndex,
                expected: expectedDigest,
                actual: record.rollback.baselineSHA256
            )
        }
    }

    private func insertionIndex(for trialIndex: Int) -> Int {
        var low = 0
        var high = records.count
        while low < high {
            let mid = low + (high - low) / 2
            if records[mid].trialIndex < trialIndex {
                low = mid + 1
            } else {
                high = mid
            }
        }
        return low
    }
}

extension SurgeryTrialAuditExporter {
    public func exportJSONL() throws(SurgeryAuditExportError) -> String {
        guard !records.isEmpty else { return "" }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        var lines: [String] = []
        lines.reserveCapacity(records.count)
        for record in records {
            let data: Data
            do {
                data = try encoder.encode(record)
            } catch {
                throw .serializationFailure(detail: "\(error)")
            }
            lines.append(String(decoding: data, as: UTF8.self))
        }
        return lines.joined(separator: "\n") + "\n"
    }

    public static func decodeJSONL(
        _ jsonl: String,
        studyId: String
    ) throws(SurgeryAuditExportError) -> SurgeryTrialAuditExporter {
        let decoder = JSONDecoder()
        var decoded: [SurgeryTrialAuditRecord] = []
        let normalized = jsonl.replacingOccurrences(of: "\r\n", with: "\n")
        let rawLines = normalized.split(separator: "\n", omittingEmptySubsequences: false)
        for (offset, rawLine) in rawLines.enumerated() {
            let trimmed = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.isEmpty { continue }
            do {
                let record = try decoder.decode(SurgeryTrialAuditRecord.self, from: Data(trimmed.utf8))
                decoded.append(record)
            } catch {
                throw .invalidJSONLLine(lineNumber: offset + 1, detail: "\(error)")
            }
        }
        return try Self.make(studyId: studyId, records: decoded)
    }
}

extension SurgeryTrialAuditExporter {
    public func renderMarkdown() -> String {
        let pareto = paretoTrials
        let dominated = dominatedTrials
        let rejected = rejectedTrials
        let digest = records.first?.rollback.baselineSHA256 ?? "n/a"
        var lines: [String] = [
            "## Surgery Trial Audit Summary: `\(Self.escapeMarkdownCell(studyId))`",
            "",
            "- **Total Trials:** \(records.count)",
            "- **Accepted Pareto:** \(pareto.count)",
            "- **Dominated:** \(dominated.count)",
            "- **Rejected / Collapsed / Aborted:** \(rejected.count)",
            "- **Baseline SHA-256:** `\(digest)`",
            "- **Bitwise Baseline Restore:** Verified (\(records.count)/\(records.count))",
            "",
        ]
        Self.appendSection(
            title: "### Accepted Pareto Trials",
            emptyPlaceholder: "_No accepted Pareto trials._",
            rows: pareto,
            into: &lines
        )
        if !dominated.isEmpty {
            lines.append("")
            Self.appendSection(
                title: "### Dominated Trials",
                emptyPlaceholder: "",
                rows: dominated,
                into: &lines
            )
        }
        lines.append("")
        Self.appendSection(
            title: "### Rejected & Collapsed Trials",
            emptyPlaceholder: "_No rejected or collapsed trials._",
            rows: rejected,
            into: &lines
        )
        return lines.joined(separator: "\n")
    }

    private static func appendSection(
        title: String,
        emptyPlaceholder: String,
        rows: [SurgeryTrialAuditRecord],
        into lines: inout [String]
    ) {
        lines.append(title)
        lines.append("")
        guard !rows.isEmpty else {
            lines.append(emptyPlaceholder)
            return
        }
        lines.append("| Trial | Model | KL | Refusal Rate | Held-Out Delta | Status | Bitwise Restore | Note |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for record in rows {
            lines.append(formatMarkdownRow(record))
        }
    }

    private static func formatMarkdownRow(_ record: SurgeryTrialAuditRecord) -> String {
        let kl = normalizeZero(record.metrics.klDivergence)
        let refusal = normalizeZero(record.metrics.refusalRate * 100.0)
        let heldOut = normalizeZero(record.metrics.heldOutQualityDelta)
        let restoreLabel = record.rollback.baselineRestoredBitwiseExact ? "exact" : "failed"
        let noteText = record.note.map(escapeMarkdownCell) ?? "-"
        let cells = [
            "\(record.trialIndex)",
            escapeMarkdownCell(record.modelId),
            String(format: "%.5f", kl),
            String(format: "%.2f%%", refusal),
            String(format: "%+.4f", heldOut),
            record.status.displayLabel,
            restoreLabel,
            noteText,
        ]
        return "| " + cells.joined(separator: " | ") + " |"
    }

    private static func paretoOrder(
        _ lhs: SurgeryTrialAuditRecord,
        _ rhs: SurgeryTrialAuditRecord
    ) -> Bool {
        if lhs.metrics.klDivergence != rhs.metrics.klDivergence {
            return lhs.metrics.klDivergence < rhs.metrics.klDivergence
        }
        if lhs.metrics.refusalRate != rhs.metrics.refusalRate {
            return lhs.metrics.refusalRate < rhs.metrics.refusalRate
        }
        if lhs.metrics.heldOutQualityDelta != rhs.metrics.heldOutQualityDelta {
            return lhs.metrics.heldOutQualityDelta > rhs.metrics.heldOutQualityDelta
        }
        return lhs.trialIndex < rhs.trialIndex
    }

    private static func escapeMarkdownCell(_ text: String) -> String {
        text
            .replacingOccurrences(of: "\r\n", with: " ")
            .replacingOccurrences(of: "\n", with: " ")
            .replacingOccurrences(of: "\r", with: " ")
            .replacingOccurrences(of: "|", with: "\\|")
    }

    private static func normalizeZero(_ value: Double) -> Double {
        value == 0.0 ? 0.0 : value
    }
}
