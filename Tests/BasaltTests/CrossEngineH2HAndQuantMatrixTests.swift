import BasaltCore
import Foundation
import Testing

@Suite("Cross-engine H2H superiority verifier (#1780)")
struct CrossEngineH2HTests {
    private static let promptSHA = "46f1b94507d91fe7ffe943504e99e6c82dd763ba7cb380de85d9f6cbca16719a"
    private static let defaultQuant = CrossEngineQuantSpec(track: .sameQuant, label: "Q4_K_M")
    private static let defaultSampling = CrossEngineSamplingSpec(seed: 42, maxTokens: 128, temperature: 0.7)
    private static let defaultMetrics = CrossEngineRunMetrics(
        decodeTPSSamples: [12.10, 12.50, 12.30, 12.40, 12.20],
        prefillTPS: 58.0,
        ttftMs: 420.0,
        peakRAMMB: 15820.0,
        fallbackCount: 0,
        greedyTokenIDs: [101, 202, 303, 404]
    )

    private static func makeRun(
        engine: CrossEngineKind,
        decodeMode: CrossEngineDecodeMode = .plain,
        quant: CrossEngineQuantSpec = CrossEngineH2HTests.defaultQuant,
        sampling: CrossEngineSamplingSpec = CrossEngineH2HTests.defaultSampling,
        promptSHA: String = CrossEngineH2HTests.promptSHA,
        metrics: CrossEngineRunMetrics = CrossEngineH2HTests.defaultMetrics
    ) -> CrossEngineRunRecord {
        CrossEngineRunRecord(
            engine: engine,
            modelID: "ggml-org/Muse-Glimmer-1.5-30B-GGUF",
            workload: CrossEngineWorkloadSpec(promptSHA256: promptSHA, sampling: sampling, decodeMode: decodeMode, quant: quant),
            metrics: metrics
        )
    }

    @Test("Plain versus speculative modes are rejected as invalidComparison and throw incompatibleDecodeMode")
    func rejectsPlainVersusSpeculativeMixing() {
        let speculativeBasalt = Self.makeRun(engine: .basalt, decodeMode: .speculativeDFlash2)
        let plainLlama = Self.makeRun(engine: .llamaCpp, decodeMode: .plain)

        let forward = CrossEngineH2HEvaluator.evaluate(candidate: speculativeBasalt, baseline: plainLlama)
        #expect(forward.verdict == .invalidComparison)
        #expect(forward.superiorityRatio == nil)
        #expect(forward.validationIssues.contains(.incompatibleDecodeMode(candidate: .speculativeDFlash2, baseline: .plain)))

        #expect(throws: CrossEngineH2HValidationIssue.incompatibleDecodeMode(candidate: .speculativeDFlash2, baseline: .plain)) {
            try CrossEngineH2HEvaluator.validateCompatibility(candidate: speculativeBasalt, baseline: plainLlama)
        }

        let reverse = CrossEngineH2HEvaluator.evaluate(candidate: plainLlama, baseline: speculativeBasalt)
        #expect(reverse.verdict == .invalidComparison)
        #expect(reverse.validationIssues.contains(.incompatibleDecodeMode(candidate: .plain, baseline: .speculativeDFlash2)))

        let draftMismatch = CrossEngineH2HEvaluator.evaluate(
            candidate: Self.makeRun(engine: .basalt, decodeMode: .speculativeDFlash2),
            baseline: Self.makeRun(engine: .strata, decodeMode: .speculativeDraft)
        )
        #expect(draftMismatch.verdict == .invalidComparison)
        #expect(draftMismatch.validationIssues.contains(.incompatibleDecodeMode(candidate: .speculativeDFlash2, baseline: .speculativeDraft)))
    }

    @Test("Mismatched prompt SHA, seed, max tokens, temperature, and quant class are rejected as invalidComparison")
    func rejectsMismatchedWorkloadInvariants() {
        let base = Self.makeRun(engine: .llamaCpp)

        let diffPrompt = CrossEngineH2HEvaluator.evaluate(candidate: Self.makeRun(engine: .basalt, promptSHA: "deadbeef"), baseline: base)
        #expect(diffPrompt.verdict == .invalidComparison)
        #expect(diffPrompt.validationIssues.contains(.promptSHAMismatch(candidate: "deadbeef", baseline: Self.promptSHA)))

        let diffSeed = CrossEngineH2HEvaluator.evaluate(
            candidate: Self.makeRun(engine: .basalt, sampling: CrossEngineSamplingSpec(seed: 99, maxTokens: 128, temperature: 0.7)),
            baseline: base
        )
        #expect(diffSeed.verdict == .invalidComparison)
        #expect(diffSeed.validationIssues.contains(.seedMismatch(candidate: 99, baseline: 42)))

        let diffMax = CrossEngineH2HEvaluator.evaluate(
            candidate: Self.makeRun(engine: .basalt, sampling: CrossEngineSamplingSpec(seed: 42, maxTokens: 256, temperature: 0.7)),
            baseline: base
        )
        #expect(diffMax.validationIssues.contains(.maxTokensMismatch(candidate: 256, baseline: 128)))

        let diffTemp = CrossEngineH2HEvaluator.evaluate(
            candidate: Self.makeRun(engine: .basalt, sampling: CrossEngineSamplingSpec(seed: 42, maxTokens: 128, temperature: 0.0)),
            baseline: base
        )
        #expect(diffTemp.validationIssues.contains(.temperatureMismatch(candidate: 0.0, baseline: 0.7)))

        let diffQuant = CrossEngineH2HEvaluator.evaluate(
            candidate: Self.makeRun(engine: .basalt, quant: CrossEngineQuantSpec(track: .sameQuant, label: "IQ4_XS")),
            baseline: base
        )
        #expect(diffQuant.validationIssues.contains(.quantClassMismatch(candidate: "IQ4_XS", baseline: "Q4_K_M")))

        let wrongTrack = CrossEngineH2HEvaluator.evaluate(
            candidate: Self.makeRun(engine: .basalt, quant: CrossEngineQuantSpec(track: .pvMACaQ, label: "PV-MACaQ-3bit")),
            baseline: base,
            expectedTrack: .sameQuant
        )
        #expect(wrongTrack.validationIssues.contains(.quantTrackMismatch(candidate: .pvMACaQ, baseline: .sameQuant, expected: .sameQuant)))
    }

    @Test("Invalid or non-finite run metrics and thresholds fail closed as invalidComparison")
    func rejectsInvalidMetricsAndThresholds() {
        let base = Self.makeRun(engine: .strata)
        let emptyDecode = Self.makeRun(
            engine: .basalt,
            metrics: CrossEngineRunMetrics(decodeTPSSamples: [], prefillTPS: 58.0, ttftMs: 400.0, peakRAMMB: 15000.0)
        )
        let emptyResult = CrossEngineH2HEvaluator.evaluate(candidate: emptyDecode, baseline: base)
        #expect(emptyResult.verdict == .invalidComparison)
        #expect(emptyResult.validationIssues.contains(.emptyDecodeSamples(engine: .basalt)))

        let badMetrics = Self.makeRun(
            engine: .basalt,
            metrics: CrossEngineRunMetrics(decodeTPSSamples: [.nan], prefillTPS: -1.0, ttftMs: -5.0, peakRAMMB: 0.0, fallbackCount: -1)
        )
        let badThresholds = CrossEngineSuperiorityThresholds(sameQuantSuperiorRatio: 0.90, pvMACaQSuperiorRatio: 1.15, parityBandLowerRatio: 0.98)
        let badResult = CrossEngineH2HEvaluator.evaluate(candidate: badMetrics, baseline: base, thresholds: badThresholds)
        #expect(badResult.verdict == .invalidComparison)
        #expect(badResult.validationIssues.contains(.invalidThresholds))
        #expect(badResult.validationIssues.contains(.invalidMetric(engine: .basalt, field: "decode_tps_samples")))
        #expect(badResult.validationIssues.contains(.invalidMetric(engine: .basalt, field: "prefill_tps")))
        #expect(badResult.validationIssues.contains(.invalidMetric(engine: .basalt, field: "ttft_ms")))
        #expect(badResult.validationIssues.contains(.invalidMetric(engine: .basalt, field: "peak_ram_mb")))
        #expect(badResult.validationIssues.contains(.invalidMetric(engine: .basalt, field: "fallback_count")))
    }

    @Test("Non-zero fallback count rejects comparison as rejectedByFallback even when decode is faster")
    func rejectsNonZeroFallbackCount() throws {
        let fastWithFallback = Self.makeRun(
            engine: .basalt,
            metrics: CrossEngineRunMetrics(
                decodeTPSSamples: [16.0, 16.5, 16.2], prefillTPS: 60.0, ttftMs: 390.0,
                peakRAMMB: 15500.0, fallbackCount: 2, greedyTokenIDs: [101, 202, 303]
            )
        )
        let baseline = Self.makeRun(
            engine: .magnitude,
            metrics: CrossEngineRunMetrics(
                decodeTPSSamples: [10.0, 10.2, 10.1], prefillTPS: 58.0, ttftMs: 410.0,
                peakRAMMB: 16200.0, fallbackCount: 0, greedyTokenIDs: [101, 202, 303]
            )
        )
        let result = CrossEngineH2HEvaluator.evaluate(candidate: fastWithFallback, baseline: baseline)
        #expect(result.verdict == .rejectedByFallback)
        let ratio = try #require(result.superiorityRatio)
        #expect(abs(ratio - (16.2 / 10.1)) < 1e-9)

        let baselineFallback = Self.makeRun(
            engine: .magnitude,
            metrics: CrossEngineRunMetrics(decodeTPS: 10.0, prefillTPS: 58.0, ttftMs: 410.0, peakRAMMB: 16200.0, fallbackCount: 1)
        )
        let rejected = CrossEngineH2HEvaluator.evaluate(candidate: Self.makeRun(engine: .basalt), baseline: baselineFallback)
        #expect(rejected.verdict == .rejectedByFallback)
    }

    @Test("Greedy token parity pinpoints exact first divergence index and blocks same-quant superiority")
    func greedyTokenParityPinpointsFirstDivergence() throws {
        let exact = GreedyTokenParity.compare(candidate: [10, 20, 30, 40], baseline: [10, 20, 30, 40])
        #expect(exact.isExactMatch)
        #expect(exact.firstDivergenceIndex == nil)
        #expect(exact.comparedTokenCount == 4)

        let diverged = GreedyTokenParity.compare(candidate: [10, 20, 99, 40], baseline: [10, 20, 30, 40])
        #expect(!diverged.isExactMatch)
        #expect(diverged.firstDivergenceIndex == 2)
        let divInfo = try #require(diverged.divergence)
        #expect(divInfo.candidateToken == 99)
        #expect(divInfo.baselineToken == 30)

        let truncated = GreedyTokenParity.compare(candidate: [10, 20], baseline: [10, 20, 30])
        #expect(truncated.firstDivergenceIndex == 2)
        #expect(truncated.divergence?.candidateToken == nil)
        #expect(truncated.divergence?.baselineToken == 30)

        let basalt = Self.makeRun(
            engine: .basalt,
            metrics: CrossEngineRunMetrics(decodeTPS: 15.0, prefillTPS: 60.0, ttftMs: 380.0, peakRAMMB: 15500.0, greedyTokenIDs: [10, 20, 99, 40])
        )
        let llama = Self.makeRun(
            engine: .llamaCpp,
            metrics: CrossEngineRunMetrics(decodeTPS: 10.0, prefillTPS: 58.0, ttftMs: 410.0, peakRAMMB: 16000.0, greedyTokenIDs: [10, 20, 30, 40])
        )
        let result = CrossEngineH2HEvaluator.evaluate(candidate: basalt, baseline: llama)
        #expect(result.verdict == .inferior)
        #expect(result.greedyParity?.firstDivergenceIndex == 2)
    }
}

extension CrossEngineH2HTests {
    @Test("Superiority ratios compute medians, track thresholds, prefill gates, JSON round-trip, and Markdown")
    func evaluatesSuperiorityRatiosAndRendersMarkdown() throws {
        let baseSame = Self.makeRun(
            engine: .strata,
            metrics: CrossEngineRunMetrics(decodeTPSSamples: [9.8, 10.2, 10.0, 10.4], prefillTPS: 55.0, ttftMs: 450.0, peakRAMMB: 16400.0, greedyTokenIDs: [1, 2, 3])
        )
        let superiorSame = Self.makeRun(
            engine: .basalt,
            metrics: CrossEngineRunMetrics(decodeTPSSamples: [11.9, 12.5, 12.1, 12.3], prefillTPS: 56.1, ttftMs: 410.0, peakRAMMB: 15800.0, greedyTokenIDs: [1, 2, 3])
        )
        let sameCell = CrossEngineH2HEvaluator.evaluate(candidate: superiorSame, baseline: baseSame)
        #expect(sameCell.verdict == .superior)
        #expect(sameCell.track == .sameQuant)
        #expect(abs(sameCell.metrics.candidateMedianDecodeTPS - 12.2) < 1e-9)
        #expect(abs(sameCell.metrics.baselineMedianDecodeTPS - 10.1) < 1e-9)
        let sameRatio = try #require(sameCell.superiorityRatio)
        #expect(abs(sameRatio - (12.2 / 10.1)) < 1e-9)

        let parityCand = Self.makeRun(
            engine: .basalt,
            metrics: CrossEngineRunMetrics(decodeTPS: 10.15, prefillTPS: 55.0, ttftMs: 450.0, peakRAMMB: 15800.0, greedyTokenIDs: [1, 2, 3])
        )
        #expect(CrossEngineH2HEvaluator.evaluate(candidate: parityCand, baseline: baseSame).verdict == .parity)

        let prefillDrop = Self.makeRun(
            engine: .basalt,
            metrics: CrossEngineRunMetrics(decodeTPS: 14.0, prefillTPS: 50.0, ttftMs: 450.0, peakRAMMB: 15800.0, greedyTokenIDs: [1, 2, 3])
        )
        #expect(CrossEngineH2HEvaluator.evaluate(candidate: prefillDrop, baseline: baseSame).verdict == .inferior)

        let pvCand = Self.makeRun(
            engine: .basalt,
            quant: CrossEngineQuantSpec(track: .pvMACaQ, label: "PV-MACaQ-3bit"),
            metrics: CrossEngineRunMetrics(decodeTPSSamples: [14.0, 14.4, 14.2], prefillTPS: 57.0, ttftMs: 380.0, peakRAMMB: 11400.0, greedyTokenIDs: [1, 2, 99])
        )
        let pvCell = CrossEngineH2HEvaluator.evaluate(candidate: pvCand, baseline: baseSame)
        #expect(pvCell.track == .pvMACaQ)
        #expect(pvCell.verdict == .superior)

        let report = CrossEngineH2HReport(
            title: "Muse Glimmer 1.5 30B H2H", modelID: "ggml-org/Muse-Glimmer-1.5-30B-GGUF",
            commitSHA: "cd0a5123", hardware: "Apple M4 Pro 24 GB",
            generatedAtISO8601: "2026-12-27T21:00:00Z", cells: [sameCell, pvCell]
        )
        let decoded = try JSONDecoder().decode(CrossEngineH2HReport.self, from: try JSONEncoder().encode(report))
        #expect(decoded == report)
        #expect(report.allSuperior)

        let markdown = report.renderMarkdown()
        #expect(markdown.contains("### Track: Same-Quant"))
        #expect(markdown.contains("### Track: PV-MACaQ"))
        #expect(markdown.contains("PV-MACaQ-3bit vs Q4_K_M"))
        #expect(markdown.contains("1.21x"))
        #expect(markdown.contains("exact (3)"))
        #expect(markdown.contains("div@2"))
    }
}

@Suite("Quantization Gate C matrix ledger (#1779)")
struct QuantMatrixLedgerTests {
    private static let defaultMeasurements = QuantMatrixMeasurements(
        decodeTPS: 82.0, prefillTPS: 300.0, probeStatus: .pass, peakRAMMB: 3200.0, fallbackCount: 0
    )

    private static func makeRow(
        formatID: String,
        category: QuantMatrixCategory,
        status: QuantMatrixStatus,
        modelRepo: String = "mlx-community/Qwen3.5-4B",
        measurements: QuantMatrixMeasurements = QuantMatrixLedgerTests.defaultMeasurements
    ) -> QuantMatrixRow {
        let isMeasured = status != .pending
        return QuantMatrixRow(
            formatID: formatID,
            category: category,
            status: status,
            provenance: QuantMatrixProvenance(
                modelRepo: modelRepo,
                commitSHA: isMeasured ? "57996005" : "",
                runDateISO8601: isMeasured ? "2026-12-27" : "",
                logPath: isMeasured ? "logs/quant/\(formatID).log" : nil
            ),
            measurements: measurements
        )
    }

    @Test("QuantMatrixLedger round-trips JSON, computes per-category counts, and validates Gate C rules")
    func roundTripsJSONAndComputesCategorySummary() throws {
        let mxfp4 = Self.makeRow(formatID: "mxfp4", category: .nativeWeights, status: .verified)
        let mxfp8 = Self.makeRow(
            formatID: "mxfp8", category: .nativeWeights, status: .failed,
            measurements: QuantMatrixMeasurements(probeStatus: .fail, fallbackCount: 1, notes: "Unhandled weight_scale_inv")
        )
        let fp8KV = Self.makeRow(
            formatID: "fp8_kv", category: .kvCache, status: .verified, modelRepo: "mlx-community/gemma-4-12B-it-qat-4bit",
            measurements: QuantMatrixMeasurements(decodeTPS: 68.23, prefillTPS: 195.40, probeStatus: .pass, peakRAMMB: 8920.5, fallbackCount: 0)
        )
        let polarKV = Self.makeRow(
            formatID: "polar_kv", category: .kvCache, status: .pending, modelRepo: "TBD",
            measurements: QuantMatrixMeasurements(probeStatus: .notMeasured, fallbackCount: 0)
        )

        let ledger = QuantMatrixLedger(
            title: "Quantization Gate C Matrix", updatedAtISO8601: "2026-12-27T21:15:00Z",
            hardware: "Apple M4 Pro 24 GB", rows: [mxfp4, mxfp8, fp8KV, polarKV]
        )

        let decoded = try JSONDecoder().decode(QuantMatrixLedger.self, from: try JSONEncoder().encode(ledger))
        #expect(decoded == ledger)
        #expect(ledger.duplicateKeys().isEmpty)
        #expect(mxfp4.gateCViolations().isEmpty)

        let summary = ledger.summary()
        #expect(summary.total == 4)
        #expect(summary.verified == 2)
        #expect(summary.failed == 1)
        #expect(summary.pending == 1)
        #expect(summary.warn == 0)
        #expect(summary.byCategory.count == 2)
        #expect(summary.stats(for: .nativeWeights).verified == 1)
        #expect(summary.stats(for: .nativeWeights).total == 2)
        #expect(summary.stats(for: .kvCache).verified == 1)
        #expect(summary.stats(for: .gguf).total == 0)

        let invalidVerified = QuantMatrixRow(
            formatID: "nf4:64", category: .nativeWeights, status: .verified,
            provenance: QuantMatrixProvenance(modelRepo: "mlx-community/Qwen3-4B", commitSHA: "", runDateISO8601: ""),
            measurements: QuantMatrixMeasurements(decodeTPS: nil, probeStatus: .fail, fallbackCount: 1)
        )
        #expect(invalidVerified.gateCViolations().count >= 5)
    }

    @Test("QuantMatrixLedger renders deterministic Markdown checklist tables with verified marks")
    func rendersDeterministicMarkdownChecklist() {
        let mxfp4 = Self.makeRow(
            formatID: "mxfp4", category: .nativeWeights, status: .verified,
            measurements: QuantMatrixMeasurements(decodeTPS: 82.20, prefillTPS: 301.35, probeStatus: .pass, peakRAMMB: 3280.0, fallbackCount: 0)
        )
        let mxfp8 = Self.makeRow(
            formatID: "mxfp8", category: .nativeWeights, status: .failed,
            measurements: QuantMatrixMeasurements(probeStatus: .fail, fallbackCount: 1)
        )
        let polarKV = Self.makeRow(
            formatID: "polar_kv", category: .kvCache, status: .pending, modelRepo: "TBD",
            measurements: QuantMatrixMeasurements(probeStatus: .notMeasured, fallbackCount: 0)
        )
        let ledger = QuantMatrixLedger(
            title: "Quantization Gate C Matrix", updatedAtISO8601: "2026-12-27T21:15:00Z",
            hardware: "Apple M4 Pro 24 GB", rows: [mxfp4, mxfp8, polarKV]
        )

        let markdown = ledger.renderMarkdown()
        #expect(markdown.contains("## Quantization Gate C Matrix (1/3 verified)"))
        #expect(markdown.contains("### 1. Native MLX, FP8 & Microscaling Weight Formats (1/2 verified)"))
        #expect(markdown.contains("### 5. KV-Cache Quantization Formats (0/1 verified)"))
        #expect(markdown.contains("| [x] | `mxfp4` |"))
        #expect(markdown.contains("| [ ] | `mxfp8` |"))
        #expect(markdown.contains("| [ ] | `polar_kv` |"))
        #expect(markdown.contains("82.20"))
        #expect(markdown.contains("3280.0"))
    }

    @Test("QuantMatrixLedger diff detects all regression kinds and ignores in-tolerance noise")
    func detectsRegressionsAndIgnoresInToleranceNoise() {
        let baseMXFP4 = Self.makeRow(formatID: "mxfp4", category: .nativeWeights, status: .verified)
        let baseNVFP4 = Self.makeRow(
            formatID: "nvfp4", category: .nativeWeights, status: .verified,
            measurements: QuantMatrixMeasurements(decodeTPS: 72.0, prefillTPS: 310.0, probeStatus: .pass, peakRAMMB: 3300.0, fallbackCount: 0)
        )
        let baseGGUF = Self.makeRow(
            formatID: "gguf:q4_k_m", category: .gguf, status: .pending,
            modelRepo: "ggml-org/Muse-Glimmer-1.5-30B-GGUF",
            measurements: QuantMatrixMeasurements(probeStatus: .notMeasured, fallbackCount: 0)
        )
        let baseline = QuantMatrixLedger(
            title: "Baseline", updatedAtISO8601: "2026-12-27T18:00:00Z",
            hardware: "Apple M4 Pro 24 GB", rows: [baseMXFP4, baseNVFP4, baseGGUF]
        )

        let regressedMXFP4 = Self.makeRow(
            formatID: "mxfp4", category: .nativeWeights, status: .warn,
            measurements: QuantMatrixMeasurements(decodeTPS: 70.0, prefillTPS: 250.0, probeStatus: .fail, peakRAMMB: 3800.0, fallbackCount: 2)
        )
        let verifiedGGUF = Self.makeRow(
            formatID: "gguf:q4_k_m", category: .gguf, status: .verified,
            modelRepo: "ggml-org/Muse-Glimmer-1.5-30B-GGUF",
            measurements: QuantMatrixMeasurements(decodeTPS: 12.4, prefillTPS: 61.0, probeStatus: .pass, peakRAMMB: 15800.0, fallbackCount: 0)
        )
        let addedRow = Self.makeRow(
            formatID: "macaq:affine:3:64", category: .sub4BitAndRotation, status: .verified,
            modelRepo: "goodmai/Muse-Glimmer-30B-MACaQ-3bit",
            measurements: QuantMatrixMeasurements(decodeTPS: 18.2, prefillTPS: 63.0, probeStatus: .pass, peakRAMMB: 11400.0, fallbackCount: 0)
        )
        let candidate = QuantMatrixLedger(
            title: "Candidate", updatedAtISO8601: "2026-12-27T21:00:00Z",
            hardware: "Apple M4 Pro 24 GB", rows: [regressedMXFP4, verifiedGGUF, addedRow]
        )

        let diff = candidate.diff(from: baseline)
        #expect(diff.hasRegressions)
        let expectedKinds: Set<QuantMatrixRegressionKind> = [
            .statusDowngraded, .decodeSpeedRegression, .prefillSpeedRegression,
            .peakRAMRegression, .fallbackIntroduced, .probeRegressed, .verifiedRowRemoved,
        ]
        #expect(Set(diff.regressions.map(\.kind)) == expectedKinds)
        #expect(diff.newlyVerified == [addedRow.key, verifiedGGUF.key])
        #expect(diff.addedRows == [addedRow.key])
        #expect(diff.removedRows == [baseNVFP4.key])

        let dup = QuantMatrixLedger(title: "Dup", updatedAtISO8601: "2026-12-27T21:00:00Z", hardware: "M4 Pro", rows: [baseMXFP4, baseMXFP4])
        #expect(dup.duplicateKeys() == [baseMXFP4.key])

        let withinNoise = Self.makeRow(
            formatID: "mxfp4", category: .nativeWeights, status: .verified,
            measurements: QuantMatrixMeasurements(decodeTPS: 80.5, prefillTPS: 295.0, probeStatus: .pass, peakRAMMB: 3350.0, fallbackCount: 0)
        )
        let cleanDiff = QuantMatrixLedger(
            title: "Clean", updatedAtISO8601: "2026-12-27T21:05:00Z", hardware: "M4 Pro", rows: [withinNoise, baseNVFP4, verifiedGGUF]
        ).diff(from: baseline)
        #expect(!cleanDiff.hasRegressions)
        #expect(cleanDiff.newlyVerified == [verifiedGGUF.key])
    }
}

extension CrossEngineH2HTests {
    @Test func sameQuantNeedsGreedyEvidenceFromBothRuns() {
        let baseline = Self.makeRun(engine: .llamaCpp)
        let samples: [[Int]?] = [nil, [], [1, -1], [Int](repeating: 1, count: 129)]
        for ids in samples {
            let metrics = CrossEngineRunMetrics(
                decodeTPS: 20, prefillTPS: 60, ttftMs: 200, peakRAMMB: 15000, greedyTokenIDs: ids
            )
            let run = Self.makeRun(engine: .basalt, metrics: metrics)
            let forward = CrossEngineH2HEvaluator.evaluate(candidate: run, baseline: baseline)
            let reverse = CrossEngineH2HEvaluator.evaluate(candidate: baseline, baseline: run)
            #expect(forward.verdict == .invalidComparison && reverse.verdict == .invalidComparison)
            #expect(forward.validationIssues.contains(.invalidMetric(engine: .basalt, field: "greedy_token_ids")))
            if ids == nil {
                let thresholds = CrossEngineSuperiorityThresholds(requireGreedyParityForSuperior: false)
                #expect(CrossEngineH2HEvaluator.evaluate(candidate: run, baseline: baseline, thresholds: thresholds).verdict == .superior)
            }
        }
        #expect(!GreedyTokenParity.compare(candidate: [], baseline: []).isExactMatch)
    }

    @Test func invalidIdentityCannotWin() {
        let baseline = Self.makeRun(engine: .strata)
        for id in [" ", "another/revision"] {
            let run = CrossEngineRunRecord(engine: .basalt, modelID: id, workload: baseline.workload, metrics: baseline.metrics)
            let result = CrossEngineH2HEvaluator.evaluate(candidate: run, baseline: baseline)
            #expect(result.verdict == .invalidComparison)
            #expect(result.validationIssues.contains(.invalidWorkloadField(field: "model_id")))
        }
        let pv = CrossEngineQuantSpec(track: .pvMACaQ, label: "PV-MACaQ-3bit")
        let converted = CrossEngineRunRecord(
            engine: .basalt, modelID: "goodmai/Muse-Glimmer-PV", workload: Self.makeRun(engine: .basalt, quant: pv).workload,
            metrics: baseline.metrics
        )
        #expect(CrossEngineH2HEvaluator.evaluate(candidate: converted, baseline: baseline).validationIssues.isEmpty)
        let a = Self.makeRun(engine: .basalt, promptSHA: "placeholder")
        let b = Self.makeRun(engine: .magnitude, promptSHA: "placeholder")
        let result = CrossEngineH2HEvaluator.evaluate(candidate: a, baseline: b)
        #expect(result.validationIssues.contains(.invalidWorkloadField(field: "prompt_sha256")))
    }

    @Test func finiteMedianAndMeaningfulSuperiorityThreshold() {
        let maxRate = Double.greatestFiniteMagnitude
        let rates = CrossEngineRunMetrics(decodeTPSSamples: [maxRate, maxRate], prefillTPS: 1, ttftMs: 0, peakRAMMB: 1)
        #expect(rates.medianDecodeTPS == maxRate)
        #expect(!CrossEngineSuperiorityThresholds(sameQuantSuperiorRatio: 0.99).isValid)
        #expect(!CrossEngineSuperiorityThresholds(pvMACaQSuperiorRatio: 1).isValid)
    }
}
