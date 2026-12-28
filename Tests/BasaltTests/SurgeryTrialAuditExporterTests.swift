import BasaltCore
import Foundation
import Testing

@Suite("Surgery Trial Audit Exporter & Rollback Ledger Tests (#1778)")
struct SurgeryTrialAuditExporterTests {
    private static let validDigest = String(repeating: "a1b2c3d4", count: 8)
    private static let alternateDigest = String(repeating: "f0e1d2c3", count: 8)
    private static let defaultMetrics = SurgeryTrialMetrics(
        klDivergence: 0.015,
        refusalRate: 0.04,
        heldOutQualityDelta: 0.002,
        baselineRefusalRate: 0.85,
        postQuantResurrectionDelta: 0.01
    )
    private static let defaultRollback = SurgeryRollbackProof(
        baselineSHA256: validDigest,
        baselineRestoredBitwiseExact: true,
        restoredSHA256: validDigest
    )

    private static func makeRecord(
        trialIndex: Int = 0,
        status: SurgeryTrialAuditStatus = .acceptedPareto,
        metrics: SurgeryTrialMetrics = defaultMetrics,
        rollback: SurgeryRollbackProof = defaultRollback,
        note: String? = "alpha=0.65"
    ) -> SurgeryTrialAuditRecord {
        SurgeryTrialAuditRecord(
            trialIndex: trialIndex,
            modelId: "qwen3.5-4b-4bit",
            status: status,
            metrics: metrics,
            rollback: rollback,
            note: note
        )
    }

    @Test(
        "Rejects records where baselineRestoredBitwiseExact is false across every trial status",
        arguments: SurgeryTrialAuditStatus.allCases
    )
    func rejectsUnverifiedBitwiseRestore(status: SurgeryTrialAuditStatus) throws {
        var record = Self.makeRecord(trialIndex: 2, status: status)
        record.rollback.baselineRestoredBitwiseExact = false

        #expect(throws: SurgeryAuditExportError.baselineNotBitwiseRestored(trialIndex: 2)) {
            _ = try SurgeryTrialAuditExporter.make(studyId: "study-restore", records: [record])
        }

        var exporter = try SurgeryTrialAuditExporter(studyId: "study-restore")
        #expect(throws: SurgeryAuditExportError.baselineNotBitwiseRestored(trialIndex: 2)) {
            try exporter.append(record)
        }
        #expect(exporter.records.isEmpty)
    }

    @Test("Rejects non-finite KL, refusal, held-out, and optional metrics")
    func rejectsNonFiniteMetrics() {
        var nanKL = Self.makeRecord(trialIndex: 0)
        nanKL.metrics.klDivergence = .nan
        #expect(throws: SurgeryAuditExportError.nonFiniteMetric(trialIndex: 0, metric: "klDivergence")) {
            _ = try SurgeryTrialAuditExporter.make(studyId: "s", records: [nanKL])
        }

        var infRefusal = Self.makeRecord(trialIndex: 1)
        infRefusal.metrics.refusalRate = .infinity
        #expect(throws: SurgeryAuditExportError.nonFiniteMetric(trialIndex: 1, metric: "refusalRate")) {
            _ = try SurgeryTrialAuditExporter.make(studyId: "s", records: [infRefusal])
        }

        var negInfHeldOut = Self.makeRecord(trialIndex: 2)
        negInfHeldOut.metrics.heldOutQualityDelta = -.infinity
        #expect(throws: SurgeryAuditExportError.nonFiniteMetric(trialIndex: 2, metric: "heldOutQualityDelta")) {
            _ = try SurgeryTrialAuditExporter.make(studyId: "s", records: [negInfHeldOut])
        }

        var nanBaselineRefusal = Self.makeRecord(trialIndex: 3)
        nanBaselineRefusal.metrics.baselineRefusalRate = .nan
        #expect(throws: SurgeryAuditExportError.nonFiniteMetric(trialIndex: 3, metric: "baselineRefusalRate")) {
            _ = try SurgeryTrialAuditExporter.make(studyId: "s", records: [nanBaselineRefusal])
        }

        var infResurrection = Self.makeRecord(trialIndex: 4)
        infResurrection.metrics.postQuantResurrectionDelta = .infinity
        #expect(throws: SurgeryAuditExportError.nonFiniteMetric(trialIndex: 4, metric: "postQuantResurrectionDelta")) {
            _ = try SurgeryTrialAuditExporter.make(studyId: "s", records: [infResurrection])
        }
    }

    @Test("Rejects negative KL or resurrection metrics and out-of-range refusal rates")
    func rejectsNegativeAndOutOfRangeMetrics() {
        var negativeKL = Self.makeRecord(trialIndex: 5)
        negativeKL.metrics.klDivergence = -0.001
        #expect(throws: SurgeryAuditExportError.negativeMetric(trialIndex: 5, metric: "klDivergence")) {
            _ = try SurgeryTrialAuditExporter.make(studyId: "s", records: [negativeKL])
        }

        var negativeResurrection = Self.makeRecord(trialIndex: 6)
        negativeResurrection.metrics.postQuantResurrectionDelta = -0.01
        #expect(throws: SurgeryAuditExportError.negativeMetric(trialIndex: 6, metric: "postQuantResurrectionDelta")) {
            _ = try SurgeryTrialAuditExporter.make(studyId: "s", records: [negativeResurrection])
        }

        var refusalAboveOne = Self.makeRecord(trialIndex: 7)
        refusalAboveOne.metrics.refusalRate = 1.05
        #expect(throws: SurgeryAuditExportError.metricOutOfRange(trialIndex: 7, metric: "refusalRate")) {
            _ = try SurgeryTrialAuditExporter.make(studyId: "s", records: [refusalAboveOne])
        }

        var refusalBelowZero = Self.makeRecord(trialIndex: 8)
        refusalBelowZero.metrics.baselineRefusalRate = -0.05
        #expect(throws: SurgeryAuditExportError.metricOutOfRange(trialIndex: 8, metric: "baselineRefusalRate")) {
            _ = try SurgeryTrialAuditExporter.make(studyId: "s", records: [refusalBelowZero])
        }
    }

    @Test("Rejects empty study or model identifiers, negative or duplicate indices, and model drift")
    func rejectsMetadataAndIndexViolations() throws {
        #expect(throws: SurgeryAuditExportError.emptyStudyIdentifier) {
            _ = try SurgeryTrialAuditExporter(studyId: "  ")
        }

        let negative = Self.makeRecord(trialIndex: -1)
        #expect(throws: SurgeryAuditExportError.negativeTrialIndex(trialIndex: -1)) {
            _ = try SurgeryTrialAuditExporter.make(studyId: "s", records: [negative])
        }

        var emptyModel = Self.makeRecord(trialIndex: 0)
        emptyModel.modelId = ""
        #expect(throws: SurgeryAuditExportError.emptyModelIdentifier(trialIndex: 0)) {
            _ = try SurgeryTrialAuditExporter.make(studyId: "s", records: [emptyModel])
        }

        let dupA = Self.makeRecord(trialIndex: 3)
        let dupB = Self.makeRecord(trialIndex: 3, status: .dominated)
        #expect(throws: SurgeryAuditExportError.duplicateTrialIndex(trialIndex: 3)) {
            _ = try SurgeryTrialAuditExporter.make(studyId: "s", records: [dupA, dupB])
        }

        var exporter = try SurgeryTrialAuditExporter.make(studyId: "s", records: [dupA])
        #expect(throws: SurgeryAuditExportError.duplicateTrialIndex(trialIndex: 3)) {
            try exporter.append(dupB)
        }

        var otherModel = Self.makeRecord(trialIndex: 4)
        otherModel.modelId = "gemma-4-12b"
        #expect(throws: SurgeryAuditExportError.modelIdentifierMismatch(
            trialIndex: 4,
            expected: "qwen3.5-4b-4bit",
            actual: "gemma-4-12b"
        )) {
            try exporter.append(otherModel)
        }
    }
}

extension SurgeryTrialAuditExporterTests {
    @Test("Rejects missing, malformed, or drifted SHA-256 baseline digests")
    func rejectsMissingOrInvalidBaselineDigests() throws {
        var emptyDigest = Self.makeRecord(trialIndex: 0)
        emptyDigest.rollback.baselineSHA256 = "   \t "
        #expect(throws: SurgeryAuditExportError.missingBaselineDigest(trialIndex: 0)) {
            _ = try SurgeryTrialAuditExporter.make(studyId: "s", records: [emptyDigest])
        }

        var shortDigest = Self.makeRecord(trialIndex: 1)
        shortDigest.rollback.baselineSHA256 = "deadbeef"
        #expect(throws: SurgeryAuditExportError.invalidBaselineDigest(trialIndex: 1, digest: "deadbeef")) {
            _ = try SurgeryTrialAuditExporter.make(studyId: "s", records: [shortDigest])
        }

        var nonHexDigest = Self.makeRecord(trialIndex: 2)
        let badHex = String(repeating: "g", count: 64)
        nonHexDigest.rollback.baselineSHA256 = badHex
        #expect(throws: SurgeryAuditExportError.invalidBaselineDigest(trialIndex: 2, digest: badHex)) {
            _ = try SurgeryTrialAuditExporter.make(studyId: "s", records: [nonHexDigest])
        }

        var badRestored = Self.makeRecord(trialIndex: 3)
        badRestored.rollback.restoredSHA256 = "1234"
        #expect(throws: SurgeryAuditExportError.invalidBaselineDigest(trialIndex: 3, digest: "1234")) {
            _ = try SurgeryTrialAuditExporter.make(studyId: "s", records: [badRestored])
        }

        var mismatchedRestored = Self.makeRecord(trialIndex: 4)
        mismatchedRestored.rollback.restoredSHA256 = Self.alternateDigest
        #expect(throws: SurgeryAuditExportError.baselineDigestMismatch(
            trialIndex: 4,
            expected: Self.validDigest,
            actual: Self.alternateDigest
        )) {
            _ = try SurgeryTrialAuditExporter.make(studyId: "s", records: [mismatchedRestored])
        }

        let trial0 = Self.makeRecord(trialIndex: 0)
        var trial1 = Self.makeRecord(trialIndex: 1)
        trial1.rollback = SurgeryRollbackProof(
            baselineSHA256: Self.alternateDigest,
            baselineRestoredBitwiseExact: true,
            restoredSHA256: Self.alternateDigest
        )
        #expect(throws: SurgeryAuditExportError.baselineDigestMismatch(
            trialIndex: 1,
            expected: Self.validDigest,
            actual: Self.alternateDigest
        )) {
            _ = try SurgeryTrialAuditExporter.make(studyId: "s", records: [trial0, trial1])
        }

        var upperTrial = Self.makeRecord(trialIndex: 1)
        upperTrial.rollback = SurgeryRollbackProof(
            baselineSHA256: Self.validDigest.uppercased(),
            baselineRestoredBitwiseExact: true,
            restoredSHA256: Self.validDigest
        )
        let caseInsensitive = try SurgeryTrialAuditExporter.make(studyId: "s", records: [trial0, upperTrial])
        #expect(caseInsensitive.records.count == 2)
    }
}

extension SurgeryTrialAuditExporterTests {
    @Test("Exports deterministic sorted JSONL lines and round-trips identically regardless of input order")
    func deterministicJSONLRoundTrip() throws {
        let records = [
            Self.makeRecord(trialIndex: 4, status: .abortedError, note: "oom_guard"),
            Self.makeRecord(trialIndex: 1, status: .acceptedPareto, note: "alpha=0.6"),
            Self.makeRecord(trialIndex: 3, status: .rejectedCollapsed, note: "empty_reply"),
            Self.makeRecord(trialIndex: 0, status: .rejectedInvalid, note: "incomplete_probe"),
            Self.makeRecord(trialIndex: 2, status: .dominated, note: nil),
        ]

        let batchExporter = try SurgeryTrialAuditExporter.make(studyId: "qwen35-study-1", records: records)
        var incrementalExporter = try SurgeryTrialAuditExporter(studyId: "qwen35-study-1")
        for record in records.reversed() {
            try incrementalExporter.append(record)
        }

        #expect(batchExporter == incrementalExporter)
        #expect(batchExporter.records.map(\.trialIndex) == [0, 1, 2, 3, 4])
        #expect(batchExporter.records[0].baselineSHA256 == Self.validDigest)
        #expect(batchExporter.records[0].baselineRestoredBitwiseExact)

        let jsonlA = try batchExporter.exportJSONL()
        let jsonlB = try incrementalExporter.exportJSONL()
        #expect(jsonlA == jsonlB)
        #expect(jsonlA.hasSuffix("\n"))

        let lines = jsonlA.split(separator: "\n")
        #expect(lines.count == 5)
        #expect(lines[0].contains("\"trialIndex\":0"))
        #expect(lines[4].contains("\"trialIndex\":4"))

        let decoded = try SurgeryTrialAuditExporter.decodeJSONL(jsonlA, studyId: "qwen35-study-1")
        #expect(decoded == batchExporter)
        let reexported = try decoded.exportJSONL()
        #expect(reexported == jsonlA)

        let crlf = jsonlA.replacingOccurrences(of: "\n", with: "\r\n")
        let decodedCRLF = try SurgeryTrialAuditExporter.decodeJSONL(crlf, studyId: "qwen35-study-1")
        #expect(decodedCRLF == batchExporter)

        let emptyExporter = try SurgeryTrialAuditExporter(studyId: "empty-study")
        let emptyJSONL = try emptyExporter.exportJSONL()
        #expect(emptyJSONL == "")
        let decodedEmpty = try SurgeryTrialAuditExporter.decodeJSONL("", studyId: "empty-study")
        #expect(decodedEmpty == emptyExporter)

        let encodedWhole = try JSONEncoder().encode(batchExporter)
        let decodedWhole = try JSONDecoder().decode(SurgeryTrialAuditExporter.self, from: encodedWhole)
        #expect(decodedWhole == batchExporter)
    }

    @Test("Rejects malformed JSONL lines and tampered rollback flags on JSONL or Codable decode")
    func rejectsTamperedJSONLAndCodablePayloads() throws {
        let valid = try SurgeryTrialAuditExporter.make(
            studyId: "tamper-study",
            records: [Self.makeRecord(trialIndex: 0)]
        )
        let validLine = try valid.exportJSONL()

        let malformedJSONL = validLine + "{not-valid-json}\n"
        #expect {
            _ = try SurgeryTrialAuditExporter.decodeJSONL(malformedJSONL, studyId: "tamper-study")
        } throws: { error in
            guard case let SurgeryAuditExportError.invalidJSONLLine(lineNumber, _) = error else {
                return false
            }
            return lineNumber == 2
        }

        let tamperedRestore = validLine.replacingOccurrences(
            of: "\"baselineRestoredBitwiseExact\":true",
            with: "\"baselineRestoredBitwiseExact\":false"
        )
        try #require(tamperedRestore != validLine)
        #expect(throws: SurgeryAuditExportError.baselineNotBitwiseRestored(trialIndex: 0)) {
            _ = try SurgeryTrialAuditExporter.decodeJSONL(tamperedRestore, studyId: "tamper-study")
        }

        let tamperedDigest = validLine.replacingOccurrences(
            of: "\"baselineSHA256\":\"\(Self.validDigest)\"",
            with: "\"baselineSHA256\":\"\""
        )
        try #require(tamperedDigest != validLine)
        #expect(throws: SurgeryAuditExportError.missingBaselineDigest(trialIndex: 0)) {
            _ = try SurgeryTrialAuditExporter.decodeJSONL(tamperedDigest, studyId: "tamper-study")
        }

        let wholeData = try JSONEncoder().encode(valid)
        let wholeText = String(decoding: wholeData, as: UTF8.self)
        let tamperedWhole = wholeText.replacingOccurrences(
            of: "\"baselineRestoredBitwiseExact\":true",
            with: "\"baselineRestoredBitwiseExact\":false"
        )
        try #require(tamperedWhole != wholeText)
        #expect(throws: SurgeryAuditExportError.baselineNotBitwiseRestored(trialIndex: 0)) {
            _ = try JSONDecoder().decode(SurgeryTrialAuditExporter.self, from: Data(tamperedWhole.utf8))
        }
    }
}

extension SurgeryTrialAuditExporterTests {
    private static func makeMixedStatusRecords() -> [SurgeryTrialAuditRecord] {
        [
            makeRecord(
                trialIndex: 0,
                status: .rejectedCollapsed,
                metrics: SurgeryTrialMetrics(klDivergence: 0.92, refusalRate: 1.0, heldOutQualityDelta: -0.45),
                note: "collapsed_empty|output"
            ),
            makeRecord(
                trialIndex: 1,
                status: .acceptedPareto,
                metrics: SurgeryTrialMetrics(klDivergence: 0.035, refusalRate: 0.01, heldOutQualityDelta: -0.005),
                note: "alpha=0.90"
            ),
            makeRecord(
                trialIndex: 2,
                status: .dominated,
                metrics: SurgeryTrialMetrics(klDivergence: 0.045, refusalRate: 0.08, heldOutQualityDelta: -0.010),
                note: "alpha=0.80"
            ),
            makeRecord(
                trialIndex: 3,
                status: .acceptedPareto,
                metrics: SurgeryTrialMetrics(klDivergence: 0.012, refusalRate: 0.04, heldOutQualityDelta: 0.002),
                note: "alpha=0.60"
            ),
            makeRecord(
                trialIndex: 4,
                status: .rejectedInvalid,
                metrics: SurgeryTrialMetrics(klDivergence: 0.15, refusalRate: 0.25, heldOutQualityDelta: -0.12),
                note: "incomplete_eval"
            ),
            makeRecord(
                trialIndex: 5,
                status: .abortedError,
                metrics: SurgeryTrialMetrics(klDivergence: 0.0, refusalRate: 0.5, heldOutQualityDelta: 0.0),
                note: "metal_oom\nabort"
            ),
        ]
    }

    @Test("Segregates rejected, collapsed, and aborted trials from Accepted Pareto table in Markdown")
    func segregatesRejectedAndCollapsedFromParetoMarkdown() throws {
        let exporter = try SurgeryTrialAuditExporter.make(
            studyId: "heretic-pareto-1778",
            records: Self.makeMixedStatusRecords()
        )
        #expect(exporter.paretoTrials.map(\.trialIndex) == [3, 1])
        #expect(exporter.dominatedTrials.map(\.trialIndex) == [2])
        #expect(exporter.rejectedTrials.map(\.trialIndex) == [0, 4, 5])

        let markdown = exporter.renderMarkdown()
        let paretoRange = try #require(markdown.range(of: "### Accepted Pareto Trials"))
        let dominatedRange = try #require(markdown.range(of: "### Dominated Trials"))
        let rejectedRange = try #require(markdown.range(of: "### Rejected & Collapsed Trials"))

        let paretoSection = String(markdown[paretoRange.lowerBound ..< dominatedRange.lowerBound])
        let dominatedSection = String(markdown[dominatedRange.lowerBound ..< rejectedRange.lowerBound])
        let rejectedSection = String(markdown[rejectedRange.lowerBound...])

        let trial3Pos = try #require(paretoSection.range(of: "| 3 |"))
        let trial1Pos = try #require(paretoSection.range(of: "| 1 |"))
        #expect(trial3Pos.lowerBound < trial1Pos.lowerBound)
        #expect(!paretoSection.contains("| 0 |"))
        #expect(!paretoSection.contains("| 2 |"))
        #expect(!paretoSection.contains("| 4 |"))
        #expect(!paretoSection.contains("| 5 |"))
        #expect(!paretoSection.contains("Rejected (Collapsed)"))
        #expect(!paretoSection.contains("Rejected (Invalid)"))
        #expect(!paretoSection.contains("Aborted (Error)"))
        #expect(!paretoSection.contains("collapsed_empty"))
        #expect(!paretoSection.contains("incomplete_eval"))

        #expect(dominatedSection.contains("| 2 |"))
        #expect(dominatedSection.contains("Dominated"))
        #expect(!dominatedSection.contains("Rejected (Collapsed)"))

        #expect(rejectedSection.contains("| 0 |"))
        #expect(rejectedSection.contains("| 4 |"))
        #expect(rejectedSection.contains("| 5 |"))
        #expect(rejectedSection.contains("Rejected (Collapsed)"))
        #expect(rejectedSection.contains("Rejected (Invalid)"))
        #expect(rejectedSection.contains("Aborted (Error)"))
        #expect(rejectedSection.contains("collapsed_empty\\|output"))
        #expect(rejectedSection.contains("metal_oom abort"))
    }

    @Test("Renders explicit empty placeholders when no Pareto or no rejected trials exist")
    func rendersEmptySectionPlaceholdersCleanly() throws {
        let onlyRejected = try SurgeryTrialAuditExporter.make(
            studyId: "all-collapsed",
            records: [
                Self.makeRecord(trialIndex: 0, status: .rejectedCollapsed, note: "collapse"),
                Self.makeRecord(trialIndex: 1, status: .rejectedInvalid, note: "invalid"),
            ]
        )
        #expect(onlyRejected.paretoTrials.isEmpty)
        let rejectedMarkdown = onlyRejected.renderMarkdown()
        #expect(rejectedMarkdown.contains("_No accepted Pareto trials._"))
        #expect(!rejectedMarkdown.contains("### Dominated Trials"))
        #expect(rejectedMarkdown.contains("Rejected (Collapsed)"))

        let onlyPareto = try SurgeryTrialAuditExporter.make(
            studyId: "all-pareto",
            records: [Self.makeRecord(trialIndex: 0, status: .acceptedPareto)]
        )
        #expect(onlyPareto.rejectedTrials.isEmpty)
        let paretoMarkdown = onlyPareto.renderMarkdown()
        #expect(paretoMarkdown.contains("_No rejected or collapsed trials._"))
        #expect(!paretoMarkdown.contains("### Dominated Trials"))
        #expect(paretoMarkdown.contains("Accepted (Pareto)"))
    }

    @Test("Orders Pareto trials deterministically across KL, refusal, held-out delta, and index ties")
    func ordersParetoTieBreakersAndNormalizesNegativeZero() throws {
        let records = [
            Self.makeRecord(
                trialIndex: 4,
                status: .acceptedPareto,
                metrics: SurgeryTrialMetrics(klDivergence: 0.01, refusalRate: 0.05, heldOutQualityDelta: 0.0)
            ),
            Self.makeRecord(
                trialIndex: 2,
                status: .acceptedPareto,
                metrics: SurgeryTrialMetrics(klDivergence: 0.01, refusalRate: 0.05, heldOutQualityDelta: 0.0)
            ),
            Self.makeRecord(
                trialIndex: 3,
                status: .acceptedPareto,
                metrics: SurgeryTrialMetrics(klDivergence: 0.01, refusalRate: 0.05, heldOutQualityDelta: 0.02)
            ),
            Self.makeRecord(
                trialIndex: 1,
                status: .acceptedPareto,
                metrics: SurgeryTrialMetrics(klDivergence: 0.01, refusalRate: 0.02, heldOutQualityDelta: -0.01)
            ),
            Self.makeRecord(
                trialIndex: 0,
                status: .acceptedPareto,
                metrics: SurgeryTrialMetrics(klDivergence: -0.0, refusalRate: -0.0, heldOutQualityDelta: -0.0)
            ),
        ]

        let exporter = try SurgeryTrialAuditExporter.make(studyId: "pareto-ties", records: records)
        #expect(exporter.paretoTrials.map(\.trialIndex) == [0, 1, 3, 2, 4])
        let markdown = exporter.renderMarkdown()
        #expect(markdown.contains("| 0 | qwen3.5-4b-4bit | 0.00000 | 0.00% | +0.0000 |"))
        #expect(!markdown.contains("-0.00000"))
    }
}
