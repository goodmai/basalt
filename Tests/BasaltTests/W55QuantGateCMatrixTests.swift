import BasaltCore
import Foundation
import Testing

@Suite("Wave 55 Gate C Quantization Verification Matrix & Empirical Pareto Core (#1779, #1214)")
struct W55QuantGateCMatrixTests {
    private static let defaultSHA = "3f02b2c5a8901234567890abcdef1234567890ab"
    private static let defaultDigest = "sha256:46f1b94507d91fe7ffe943504e99e6c82dd763ba7cb380de85d9f6cbca16719a"
    private static let defaultModel = "mlx-community/Qwen3.5-9B"

    private static func makeEntry(
        format: QuantGateCFormatCategory = .mxfp4,
        provenance: QuantGateCProvenance? = nil,
        performance: QuantGateCPerformanceMetrics? = nil,
        quality: QuantGateCQualityMetrics? = nil
    ) -> QuantGateCEntry {
        QuantGateCEntry(
            format: format,
            provenance: provenance ?? QuantGateCProvenance(
                commitSHA: defaultSHA, measuredAtISO8601: "2026-12-30T22:45:00Z",
                modelRepo: defaultModel, artifactDigest: defaultDigest
            ),
            performance: performance ?? QuantGateCPerformanceMetrics(
                bitsPerWeight: 4.25, decodeTokPerSec: 68.4, prefillTokPerSec: 412.0, peakMemoryGB: 6.45
            ),
            quality: quality ?? QuantGateCQualityMetrics(
                perplexity: 7.42, passkeyAccuracy: 0.99, nanCount: 0, silentFallback: false
            )
        )
    }

    private static func makePoint(
        _ format: QuantGateCFormatCategory,
        model: String = W55QuantGateCMatrixTests.defaultModel,
        bpw: Double,
        ppl: Double,
        tps: Double
    ) -> QuantGateCEntry {
        makeEntry(
            format: format,
            provenance: QuantGateCProvenance(
                commitSHA: defaultSHA, measuredAtISO8601: "2026-12-30T22:00:00Z",
                modelRepo: model, artifactDigest: defaultDigest
            ),
            performance: QuantGateCPerformanceMetrics(
                bitsPerWeight: bpw, decodeTokPerSec: tps, prefillTokPerSec: 400.0, peakMemoryGB: max(1.0, bpw * 1.4)
            ),
            quality: QuantGateCQualityMetrics(perplexity: ppl, passkeyAccuracy: 0.98)
        )
    }

    @Test("Provenance validator accepts full 40-char and short >=7-char hex SHAs, ISO-8601 dates/timestamps, and bridges cleanly to QuantMatrixRow")
    func acceptsValidProvenanceAndBridgesToQuantMatrixRow() throws {
        let fullEntry = Self.makeEntry()
        #expect(QuantGateCMatrixLedger.isValid(fullEntry))
        #expect(QuantGateCMatrixLedger.violations(for: fullEntry).isEmpty)
        try QuantGateCMatrixLedger.requireValid(fullEntry)

        let matrixRow = fullEntry.toQuantMatrixRow()
        #expect(matrixRow.status == .verified)
        #expect(matrixRow.formatID == "mxfp4")
        #expect(matrixRow.category == .nativeWeights)
        #expect(matrixRow.gateCViolations().isEmpty)

        let shortAndDate = Self.makeEntry(
            format: .ggufKQuant,
            provenance: QuantGateCProvenance(
                commitSHA: "3f02b2c", measuredAtISO8601: "2024-02-29",
                modelRepo: "goodmai/gemma-4-12b-it-gguf", artifactDigest: "deadbeef12345678"
            )
        )
        #expect(QuantGateCMatrixLedger.isValid(shortAndDate))
        #expect(shortAndDate.toQuantMatrixRow().formatID == "gguf:q4_k_m")

        let offsetTime = Self.makeEntry(
            provenance: QuantGateCProvenance(
                commitSHA: "ABCDEF0123", measuredAtISO8601: "2026-12-30T22:45:00.125+02:00",
                modelRepo: "mlx-community/Qwen3-4B", artifactDigest: "SHA256:abcdef0123456789"
            )
        )
        #expect(QuantGateCMatrixLedger.isValid(offsetTime))
    }

    @Test("Provenance validator rejects empty, non-hex, all-zero, or out-of-range SHAs, bad dates, and synthetic repos or digests")
    func rejectsMalformedOrSyntheticProvenance() {
        let badSHAs = ["", "abc123", "3f02b2g", "0000000", " 3f02b2c ", String(repeating: "a", count: 41)]
        for badSHA in badSHAs {
            let entry = Self.makeEntry(provenance: QuantGateCProvenance(
                commitSHA: badSHA, measuredAtISO8601: "2026-12-30T22:45:00Z",
                modelRepo: Self.defaultModel, artifactDigest: Self.defaultDigest
            ))
            #expect(QuantGateCMatrixLedger.violations(for: entry).contains(.invalidCommitSHA(badSHA)))
        }

        let badTimes = ["", "TBD", "2026-02-29", "2026-13-01", "2026-12-30T22:45:00", "2026-12-30T25:00:00Z", "2026-12-30T22:45:00.Z"]
        for badTime in badTimes {
            let entry = Self.makeEntry(provenance: QuantGateCProvenance(
                commitSHA: Self.defaultSHA, measuredAtISO8601: badTime,
                modelRepo: Self.defaultModel, artifactDigest: Self.defaultDigest
            ))
            #expect(QuantGateCMatrixLedger.violations(for: entry).contains(.invalidTimestamp(badTime)))
        }

        let badRepos = ["", "   ", "TBD", "synthetic/model", "org/mock", "org//model", "org/model\n"]
        for badRepo in badRepos {
            let entry = Self.makeEntry(provenance: QuantGateCProvenance(
                commitSHA: Self.defaultSHA, measuredAtISO8601: "2026-12-30",
                modelRepo: badRepo, artifactDigest: Self.defaultDigest
            ))
            #expect(QuantGateCMatrixLedger.violations(for: entry).contains(.invalidModelRepo(badRepo)))
        }

        let badDigests = ["", "synthetic", "sha256:", "sha256:00000000", "sha256:nothex!!", "abc1234"]
        for badDigest in badDigests {
            let entry = Self.makeEntry(provenance: QuantGateCProvenance(
                commitSHA: Self.defaultSHA, measuredAtISO8601: "2026-12-30",
                modelRepo: Self.defaultModel, artifactDigest: badDigest
            ))
            #expect(QuantGateCMatrixLedger.violations(for: entry).contains(.invalidArtifactDigest(badDigest)))
        }
    }

    @Test("Validator rejects NaN counts, silent fallbacks, zero speeds, and non-finite metrics without mutating ledger")
    func rejectsNaNsFallbacksAndInvalidMetrics() {
        let nanCountEntry = Self.makeEntry(
            quality: QuantGateCQualityMetrics(perplexity: 7.4, passkeyAccuracy: 0.99, nanCount: 2, silentFallback: false)
        )
        #expect(QuantGateCMatrixLedger.violations(for: nanCountEntry) == [.nonZeroNaNCount(2)])

        let fallbackEntry = Self.makeEntry(
            quality: QuantGateCQualityMetrics(perplexity: 7.4, passkeyAccuracy: 0.99, nanCount: 0, silentFallback: true)
        )
        #expect(QuantGateCMatrixLedger.violations(for: fallbackEntry) == [.silentFallbackDetected])
        let failedRow = fallbackEntry.toQuantMatrixRow()
        #expect(failedRow.status == .failed)
        #expect(failedRow.measurements.fallbackCount == 1)
        #expect(failedRow.measurements.probeStatus == .fail)

        let zeroSpeed = Self.makeEntry(
            performance: QuantGateCPerformanceMetrics(bitsPerWeight: 4.0, decodeTokPerSec: 0.0, prefillTokPerSec: 0.0, peakMemoryGB: 0.0)
        )
        let zeroViolations = QuantGateCMatrixLedger.violations(for: zeroSpeed)
        #expect(zeroViolations.contains(.invalidMetricRange(field: "decode_tok_per_sec", detail: "must be > 0")))
        #expect(zeroViolations.contains(.invalidMetricRange(field: "prefill_tok_per_sec", detail: "must be > 0")))
        #expect(zeroViolations.contains(.invalidMetricRange(field: "peak_memory_gb", detail: "must be > 0")))

        let nonFinite = Self.makeEntry(
            performance: QuantGateCPerformanceMetrics(bitsPerWeight: .nan, decodeTokPerSec: .infinity, prefillTokPerSec: 200.0, peakMemoryGB: 5.0),
            quality: QuantGateCQualityMetrics(perplexity: -.infinity, passkeyAccuracy: 1.25, nanCount: -1, silentFallback: false)
        )
        let nfViolations = QuantGateCMatrixLedger.violations(for: nonFinite)
        #expect(nfViolations.contains(.nonFiniteMetric(field: "bits_per_weight")))
        #expect(nfViolations.contains(.nonFiniteMetric(field: "decode_tok_per_sec")))
        #expect(nfViolations.contains(.nonFiniteMetric(field: "perplexity")))
        #expect(nfViolations.contains(.invalidMetricRange(field: "passkey_accuracy", detail: "must be in 0...1")))
        #expect(nfViolations.contains(.nonZeroNaNCount(-1)))
        #expect(QuantGateCMatrixLedger.canonicalSort([nonFinite, Self.makeEntry()]).count == 2)

        var ledger = QuantGateCMatrixLedger()
        #expect(throws: BasaltError.self) {
            try ledger.record(fallbackEntry)
        }
        #expect(ledger.entries.isEmpty)

        let rawLedger = QuantGateCMatrixLedger(entries: [Self.makeEntry(), nanCountEntry, fallbackEntry])
        #expect(rawLedger.validatedEntries().count == 1)
        #expect(rawLedger.rejectedEntries().count == 2)
        #expect(throws: BasaltError.self) {
            try rawLedger.validateAll()
        }
    }
}

extension W55QuantGateCMatrixTests {
    @Test("Multi-objective Pareto frontier keeps non-dominated points in (BPW down, PPL down, Decode up), preserves ties, and excludes invalid entries")
    func multiObjectiveParetoFrontierExtraction() throws {
        let modelA = "mlx-community/Qwen3.5-9B"
        let modelB = "mlx-community/gemma-4-12B-it"
        let lowBit = Self.makePoint(.macaqVQv2, model: modelA, bpw: 2.60, ppl: 8.65, tps: 88.0)
        let balanced = Self.makePoint(.mxfp4, model: modelA, bpw: 4.25, ppl: 7.45, tps: 69.5)
        let tiedBalanced = Self.makePoint(.nf4, model: modelA, bpw: 4.25, ppl: 7.45, tps: 69.5)
        let highQuality = Self.makePoint(.pvTuning, model: modelA, bpw: 4.52, ppl: 7.18, tps: 61.0)
        let dominated = Self.makePoint(.affine, model: modelA, bpw: 4.50, ppl: 7.90, tps: 59.0)
        let invalidSuper = Self.makeEntry(
            format: .sinq,
            performance: QuantGateCPerformanceMetrics(bitsPerWeight: 1.50, decodeTokPerSec: 180.0, prefillTokPerSec: 800.0, peakMemoryGB: 2.0),
            quality: QuantGateCQualityMetrics(perplexity: 5.00, passkeyAccuracy: 1.0, nanCount: 1, silentFallback: true)
        )
        let otherModel = Self.makePoint(.ggufKQuant, model: modelB, bpw: 4.80, ppl: 6.80, tps: 52.0)

        #expect(QuantGateCMatrixLedger.dominates(balanced, dominated))
        #expect(!QuantGateCMatrixLedger.dominates(dominated, balanced))
        #expect(!QuantGateCMatrixLedger.dominates(balanced, tiedBalanced))
        #expect(!QuantGateCMatrixLedger.dominates(invalidSuper, balanced))

        let ledgerA = QuantGateCMatrixLedger(
            entries: [dominated, otherModel, highQuality, invalidSuper, lowBit, tiedBalanced, balanced, balanced]
        )
        let ledgerB = QuantGateCMatrixLedger(
            entries: [balanced, lowBit, highQuality, invalidSuper, otherModel, dominated, tiedBalanced]
        )

        let frontierA = ledgerA.paretoFrontier(forModel: modelA)
        let frontierB = ledgerB.paretoFrontier(forModel: modelA)
        #expect(frontierA == frontierB)
        #expect(frontierA.map(\.format) == [.macaqVQv2, .mxfp4, .nf4, .pvTuning])
        #expect(!frontierA.contains { $0.format == .affine || $0.format == .sinq })

        let byModel = ledgerA.paretoFrontiersByModel()
        #expect(byModel[modelA]?.map(\.format) == [.macaqVQv2, .mxfp4, .nf4, .pvTuning])
        let modelBFrontier = try #require(byModel[modelB])
        #expect(modelBFrontier.map(\.format) == [.ggufKQuant])
    }

    @Test("Coverage gap report tracks all 14 QuantGateCFormatCategory cases, scopes per model, and ignores rejected entries")
    func coverageGapCompletenessCheck() throws {
        let allFormats = QuantGateCFormatCategory.allCases
        #expect(allFormats.count == 14)
        #expect(allFormats.allSatisfy { !$0.displayName.isEmpty })

        let validMXFP4 = Self.makePoint(.mxfp4, model: "org/model-a", bpw: 4.25, ppl: 7.4, tps: 68.0)
        let validKV = Self.makePoint(.kvQuant, model: "org/model-b", bpw: 4.00, ppl: 7.5, tps: 72.0)
        let rejectedLAMQ = Self.makeEntry(
            format: .lamq,
            quality: QuantGateCQualityMetrics(perplexity: 8.1, passkeyAccuracy: 0.95, nanCount: 0, silentFallback: true)
        )

        let partial = QuantGateCMatrixLedger(entries: [validMXFP4, validKV, rejectedLAMQ])
        let report = partial.coverageGapReport()
        #expect(report.totalFormatCount == 14)
        #expect(report.coveredFormats == [.mxfp4, .kvQuant])
        #expect(report.missingCount == 12)
        #expect(report.missingFormats.contains(.lamq))
        #expect(!report.isComplete)
        let lamqDetail = try #require(report.formatDetails.first { $0.format == .lamq })
        #expect(lamqDetail.validCount == 0 && lamqDetail.rejectedCount == 1 && !lamqDetail.isCovered)

        let scopedModelA = partial.coverageGapReport(forModel: "org/model-a")
        #expect(scopedModelA.coveredFormats == [.mxfp4])
        #expect(scopedModelA.missingCount == 13)

        var completeLedger = QuantGateCMatrixLedger()
        for (idx, format) in allFormats.enumerated() {
            try completeLedger.record(Self.makePoint(format, bpw: 2.0 + Double(idx) * 0.25, ppl: 9.0 - Double(idx) * 0.1, tps: 80.0 - Double(idx)))
        }
        let complete = completeLedger.coverageGapReport()
        #expect(complete.isComplete && complete.coveredCount == 14 && complete.missingFormats.isEmpty)
        #expect(abs(complete.coverageRatio - 1.0) < 1e-12)
        #expect(complete.formatDetails.allSatisfy { $0.isCovered && $0.validCount == 1 })
    }
}

extension W55QuantGateCMatrixTests {
    @Test("QuantGateCMatrixLedger, QuantGateCEntry, and QuantGateCCoverageReport round-trip cleanly via Codable")
    func codableRoundTripFidelity() throws {
        let ledger = QuantGateCMatrixLedger(entries: [
            Self.makeEntry(format: .macaqAffine),
            Self.makeEntry(format: .strataSK),
            Self.makeEntry(format: .aldersonMACaQ),
        ])
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let decoder = JSONDecoder()

        let decodedLedger = try decoder.decode(QuantGateCMatrixLedger.self, from: try encoder.encode(ledger))
        #expect(decodedLedger == ledger)

        let report = ledger.coverageGapReport()
        let decodedReport = try decoder.decode(QuantGateCCoverageReport.self, from: try encoder.encode(report))
        #expect(decodedReport == report)

        for format in QuantGateCFormatCategory.allCases {
            let decodedFormat = try decoder.decode(QuantGateCFormatCategory.self, from: try encoder.encode(format))
            #expect(decodedFormat == format)
        }
    }

    @Test("Markdown table renderer produces permutation-invariant #1779 and #1214 tables with Pareto markers, gap checklist, and rejected diagnostics")
    func markdownTableRendering() {
        let frontierPoint = Self.makePoint(.mxfp4, bpw: 4.25, ppl: 7.35, tps: 72.5)
        let dominatedPoint = Self.makePoint(.affine, bpw: 4.50, ppl: 7.80, tps: 60.0)
        let rejectedA = Self.makeEntry(
            format: .nvfp4,
            quality: QuantGateCQualityMetrics(perplexity: 7.40, passkeyAccuracy: 0.98, nanCount: 3, silentFallback: true)
        )
        let rejectedB = Self.makeEntry(
            format: .sinq,
            quality: QuantGateCQualityMetrics(perplexity: 7.50, passkeyAccuracy: 0.97, nanCount: 1, silentFallback: false)
        )

        let mdA = QuantGateCMatrixLedger(entries: [dominatedPoint, rejectedB, frontierPoint, rejectedA])
            .renderMarkdown(hardwareLabel: "Apple M4 Pro (24 GiB UMA)")
        let mdB = QuantGateCMatrixLedger(entries: [rejectedA, frontierPoint, dominatedPoint, rejectedB])
            .renderMarkdown(hardwareLabel: "Apple M4 Pro (24 GiB UMA)")

        #expect(mdA == mdB)
        #expect(mdA.contains("# Universal Quantization Gate C Matrix & Pareto Frontier (#1779, #1214)"))
        #expect(mdA.contains("- Hardware: Apple M4 Pro (24 GiB UMA)"))
        #expect(mdA.contains("- Format coverage: 2/14 (14.3%) | Valid entries: 2 | Rejected entries: 2"))
        #expect(mdA.contains("## Verified Gate C Matrix (#1779)"))
        #expect(mdA.contains("| `mlx-community/Qwen3.5-9B` | `mxfp4` | 4.25 | 72.50 | 400.00 | 7.3500 | 0.980 | 5.95 | Frontier |"))
        #expect(mdA.contains("| `mlx-community/Qwen3.5-9B` | `affine` | 4.50 | 60.00 | 400.00 | 7.8000 | 0.980 | 6.30 | Dominated |"))
        #expect(mdA.contains("## Empirical Pareto Frontier (#1214)"))
        #expect(mdA.contains("## Gate C Format Coverage Gaps (#1779)"))
        #expect(mdA.contains("- [ ] `alderson_macaq` (Alderson-MACaQ)"))
        #expect(mdA.contains("- [ ] `kv_quant` (KV-Quant)"))
        #expect(mdA.contains("## Rejected Gate C Entries"))
        #expect(mdA.contains("nan_count must be 0 (got 3); silent_fallback must be false"))

        let emptyMD = QuantGateCMatrixLedger().renderMarkdown()
        #expect(emptyMD.contains("_No verified Gate C entries recorded._"))
        #expect(!emptyMD.contains("## Rejected Gate C Entries"))
    }
}
