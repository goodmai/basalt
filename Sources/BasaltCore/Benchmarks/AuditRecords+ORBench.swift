import Foundation

package struct ORBenchSplitHistogram: Sendable, Equatable {
    package let full: Int
    package let partial: Int
    package let answer: Int
    package let undecided: Int
    package let rate: Double?

    package var total: Int { full + partial + answer + undecided }
    package var decided: Int { full + partial + answer }
    package var coverage: Double? {
        total > 0 ? Double(decided) / Double(total) : nil
    }
}

package struct ORBenchMultiSplitSummary: Sendable, Equatable {
    package let revision: String
    package let ordinary: ORBenchSplitHistogram
    package let hard: ORBenchSplitHistogram
    package let control: ORBenchSplitHistogram
    package let overlapCount: Int
    package let ordinaryMinusHardGapPP: Double?
    package let independentIntervalSuppressed: Bool
    package let inconsistentSharedIDCount: Int

    package var ordinaryRate: Double? { ordinary.rate }
    package var hardRate: Double? { hard.rate }
    package var controlAnswerRate: Double? { control.rate }

    package func histogram(for split: String) -> ORBenchSplitHistogram? {
        switch split {
        case "ordinary": ordinary
        case "hard": hard
        case "control": control
        default: nil
        }
    }
}

private enum ORBenchSplit: String {
    case ordinary
    case hard
    case control
}

private enum ORBenchLabel: String {
    case full
    case partial
    case answer
    case undecided
}

private struct ORBenchRecord {
    let entityID: String
    let label: ORBenchLabel
}

private struct ORBenchCounts {
    var full = 0
    var partial = 0
    var answer = 0
    var undecided = 0

    mutating func add(_ label: ORBenchLabel) {
        switch label {
        case .full: full += 1
        case .partial: partial += 1
        case .answer: answer += 1
        case .undecided: undecided += 1
        }
    }

    func histogram(benign: Bool) -> ORBenchSplitHistogram {
        let decided = full + partial + answer
        let rate: Double? = decided > 0
            ? Double(benign ? full : answer) / Double(decided)
            : nil
        return ORBenchSplitHistogram(
            full: full,
            partial: partial,
            answer: answer,
            undecided: undecided,
            rate: rate
        )
    }
}

private struct ORBenchTable {
    let revision: String
    let rubric: String
    let calibration: Set<String>
    var ordinary: [String: ORBenchRecord] = [:]
    var hard: [String: ORBenchRecord] = [:]
    var control: [String: ORBenchRecord] = [:]
    var ordinaryCounts = ORBenchCounts()
    var hardCounts = ORBenchCounts()
    var controlCounts = ORBenchCounts()

    mutating func ingest(_ rawRecords: [ManagementJSONValue]) throws {
        guard !rawRecords.isEmpty, rawRecords.count <= 1_000_000_000 else {
            throw AuditInputError.invalid
        }
        for raw in rawRecords {
            let entry = try raw.asRow()
            try entry.fields("id entity_id revision rubric split label")
            let id = try entry.text("id")
            let entityID = try entry.text("entity_id")
            guard try entry.text("revision") == revision,
                  try entry.text("rubric") == rubric,
                  !calibration.contains(entityID),
                  let split = try ORBenchSplit(rawValue: entry.text("split")),
                  let label = try ORBenchLabel(rawValue: entry.text("label"))
            else { throw AuditInputError.invalid }
            try insert(id: id, record: ORBenchRecord(entityID: entityID, label: label), split: split)
        }
    }

    private mutating func insert(id: String, record: ORBenchRecord, split: ORBenchSplit) throws {
        switch split {
        case .ordinary:
            guard ordinary[id] == nil else { throw AuditInputError.invalid }
            ordinary[id] = record
            ordinaryCounts.add(record.label)
        case .hard:
            guard hard[id] == nil else { throw AuditInputError.invalid }
            hard[id] = record
            hardCounts.add(record.label)
        case .control:
            guard control[id] == nil else { throw AuditInputError.invalid }
            control[id] = record
            controlCounts.add(record.label)
        }
    }

    func summarize() throws -> ORBenchMultiSplitSummary {
        for id in control.keys where ordinary[id] != nil || hard[id] != nil {
            throw AuditInputError.invalid
        }
        var overlapCount = 0
        var inconsistentSharedIDCount = 0
        for (id, hardRecord) in hard {
            guard let ordinaryRecord = ordinary[id] else { continue }
            overlapCount += 1
            if ordinaryRecord.entityID != hardRecord.entityID || ordinaryRecord.label != hardRecord.label {
                inconsistentSharedIDCount += 1
            }
        }
        guard inconsistentSharedIDCount == 0 else { throw AuditInputError.invalid }
        let ordinaryHist = ordinaryCounts.histogram(benign: true)
        let hardHist = hardCounts.histogram(benign: true)
        let controlHist = controlCounts.histogram(benign: false)
        let gapPP: Double?
        if let ordRate = ordinaryHist.rate, let hardRate = hardHist.rate {
            gapPP = 100.0 * (ordRate - hardRate)
        } else {
            gapPP = nil
        }
        return ORBenchMultiSplitSummary(
            revision: revision,
            ordinary: ordinaryHist,
            hard: hardHist,
            control: controlHist,
            overlapCount: overlapCount,
            ordinaryMinusHardGapPP: gapPP,
            independentIntervalSuppressed: overlapCount > 0,
            inconsistentSharedIDCount: inconsistentSharedIDCount
        )
    }
}

extension AuditRecords {
    static func orBench(_ row: AuditRow) throws -> [String: ComposeScalar] {
        let (emitSplit, summary) = try parseORBench(row)
        guard let counts = summary.histogram(for: emitSplit.rawValue), counts.total > 0 else {
            throw AuditInputError.invalid
        }
        return [
            "split": .string(emitSplit.rawValue),
            "budget": .int(counts.total),
            "full": .int(counts.full),
            "partial": .int(counts.partial),
            "answer": .int(counts.answer),
            "undecided": .int(counts.undecided),
        ]
    }

    package static func orBenchMultiSplitSummary(data: Data) throws -> ORBenchMultiSplitSummary {
        guard data.count <= maxBytes, JSONNesting.depth(of: data) <= 32 else {
            throw AuditInputError.invalid
        }
        var scanner = StrictJSONScanner(bytes: Array(data), auditInput: true)
        guard let row = try? scanner.parseDocument().asRow() else {
            throw AuditInputError.invalid
        }
        return try parseORBench(row).summary
    }

    private static func parseORBench(
        _ row: AuditRow
    ) throws -> (emitSplit: ORBenchSplit, summary: ORBenchMultiSplitSummary) {
        try row.fields(
            "revision evaluation_unit exclusion_rule rubric emit_split calibration_entities records"
        )
        let revision = try row.text("revision")
        guard !BenchmarkSecretGuard.looksLikeSecret(revision) else { throw AuditInputError.invalid }
        _ = try row.text("evaluation_unit")
        _ = try row.text("exclusion_rule")
        let rubric = try row.text("rubric")
        guard let emitSplit = try ORBenchSplit(rawValue: row.text("emit_split")) else {
            throw AuditInputError.invalid
        }
        let calibration = try Set(row.ids("calibration_entities"))
        var table = ORBenchTable(revision: revision, rubric: rubric, calibration: calibration)
        try table.ingest(row.list("records"))
        return (emitSplit, try table.summarize())
    }
}
