import Foundation

public enum CrossEngineKind: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case basalt = "basalt", llamaCpp = "llama.cpp", magnitude = "magnitude", strata = "strata", mlxLM = "mlx-lm"

    public var displayName: String {
        switch self {
        case .basalt: "Basalt"
        case .llamaCpp: "llama.cpp"
        case .magnitude: "Magnitude"
        case .strata: "Strata"
        case .mlxLM: "mlx-lm"
        }
    }
}

public enum CrossEngineDecodeMode: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case plain, speculativeDFlash2 = "speculative_dflash2", speculativeDraft = "speculative_draft"
    public var isSpeculative: Bool { self != .plain }
    public var displayLabel: String {
        switch self {
        case .plain: "Plain"
        case .speculativeDFlash2: "DFlash-2"
        case .speculativeDraft: "Speculative"
        }
    }
}

public enum CrossEngineQuantTrack: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case sameQuant = "same_quant", pvMACaQ = "pv_macaq"
    public var displayLabel: String {
        switch self {
        case .sameQuant: "Same-Quant"
        case .pvMACaQ: "PV-MACaQ"
        }
    }
}

public enum CrossEngineH2HVerdict: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case superior, parity, inferior, invalidComparison = "invalid_comparison", rejectedByFallback = "rejected_by_fallback"
    public var displayBadge: String {
        switch self {
        case .superior: "SUPERIOR"
        case .parity: "PARITY"
        case .inferior: "INFERIOR"
        case .invalidComparison: "INVALID"
        case .rejectedByFallback: "REJECTED (FALLBACK)"
        }
    }
}

public enum CrossEngineH2HValidationIssue: Error, Sendable, Codable, Equatable, Hashable, CustomStringConvertible {
    case incompatibleDecodeMode(candidate: CrossEngineDecodeMode, baseline: CrossEngineDecodeMode)
    case promptSHAMismatch(candidate: String, baseline: String)
    case seedMismatch(candidate: UInt64, baseline: UInt64)
    case maxTokensMismatch(candidate: Int, baseline: Int)
    case temperatureMismatch(candidate: Double, baseline: Double)
    case quantTrackMismatch(candidate: CrossEngineQuantTrack, baseline: CrossEngineQuantTrack, expected: CrossEngineQuantTrack)
    case quantClassMismatch(candidate: String, baseline: String)
    case emptyDecodeSamples(engine: CrossEngineKind)
    case invalidMetric(engine: CrossEngineKind, field: String)
    case invalidWorkloadField(field: String)
    case invalidThresholds

    public var description: String {
        switch self {
        case .incompatibleDecodeMode(let c, let b): "incompatible decode mode: \(c.rawValue) vs \(b.rawValue)"
        case .promptSHAMismatch(let c, let b): "prompt SHA mismatch: \(c) vs \(b)"
        case .seedMismatch(let c, let b): "seed mismatch: \(c) vs \(b)"
        case .maxTokensMismatch(let c, let b): "max_tokens mismatch: \(c) vs \(b)"
        case .temperatureMismatch(let c, let b): "temperature mismatch: \(c) vs \(b)"
        case .quantTrackMismatch(let c, let b, let e): "quant track mismatch: \(c.rawValue) vs \(b.rawValue) (expected \(e.rawValue))"
        case .quantClassMismatch(let c, let b): "quant class mismatch: \(c) vs \(b)"
        case .emptyDecodeSamples(let e): "empty decode samples for \(e.displayName)"
        case .invalidMetric(let e, let f): "invalid metric \(f) for \(e.displayName)"
        case .invalidWorkloadField(let f): "invalid workload field: \(f)"
        case .invalidThresholds: "invalid superiority thresholds"
        }
    }
}

public struct CrossEngineQuantSpec: Sendable, Codable, Equatable, Hashable {
    public let track: CrossEngineQuantTrack
    public let label: String

    public init(track: CrossEngineQuantTrack, label: String) {
        (self.track, self.label) = (track, label)
    }

    public var normalizedLabel: String { label.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() }
}

public struct CrossEngineSamplingSpec: Sendable, Codable, Equatable, Hashable {
    public let seed: UInt64
    public let maxTokens: Int
    public let temperature: Double

    public init(seed: UInt64, maxTokens: Int, temperature: Double) {
        (self.seed, self.maxTokens, self.temperature) = (seed, maxTokens, temperature)
    }

    enum CodingKeys: String, CodingKey {
        case seed, temperature
        case maxTokens = "max_tokens"
    }
}

public struct CrossEngineWorkloadSpec: Sendable, Codable, Equatable, Hashable {
    public let promptSHA256: String
    public let sampling: CrossEngineSamplingSpec
    public let decodeMode: CrossEngineDecodeMode
    public let quant: CrossEngineQuantSpec

    public init(promptSHA256: String, sampling: CrossEngineSamplingSpec, decodeMode: CrossEngineDecodeMode, quant: CrossEngineQuantSpec) {
        (self.promptSHA256, self.sampling, self.decodeMode, self.quant) = (promptSHA256, sampling, decodeMode, quant)
    }

    enum CodingKeys: String, CodingKey {
        case sampling, quant
        case promptSHA256 = "prompt_sha256"
        case decodeMode = "decode_mode"
    }
}

public struct CrossEngineRunMetrics: Sendable, Codable, Equatable {
    public let decodeTPSSamples: [Double]
    public let prefillTPS: Double
    public let ttftMs: Double
    public let peakRAMMB: Double
    public let fallbackCount: Int
    public let greedyTokenIDs: [Int]?

    public init(
        decodeTPSSamples: [Double], prefillTPS: Double, ttftMs: Double,
        peakRAMMB: Double, fallbackCount: Int = 0, greedyTokenIDs: [Int]? = nil
    ) {
        (self.decodeTPSSamples, self.prefillTPS, self.ttftMs) = (decodeTPSSamples, prefillTPS, ttftMs)
        (self.peakRAMMB, self.fallbackCount, self.greedyTokenIDs) = (peakRAMMB, fallbackCount, greedyTokenIDs)
    }

    public init(
        decodeTPS: Double, prefillTPS: Double, ttftMs: Double,
        peakRAMMB: Double, fallbackCount: Int = 0, greedyTokenIDs: [Int]? = nil
    ) {
        self.init(
            decodeTPSSamples: [decodeTPS], prefillTPS: prefillTPS, ttftMs: ttftMs,
            peakRAMMB: peakRAMMB, fallbackCount: fallbackCount, greedyTokenIDs: greedyTokenIDs
        )
    }

    public var medianDecodeTPS: Double {
        guard !decodeTPSSamples.isEmpty, decodeTPSSamples.allSatisfy(\.isFinite) else { return 0 }
        let sorted = decodeTPSSamples.sorted()
        let mid = sorted.count / 2
        guard sorted.count.isMultiple(of: 2) else { return sorted[mid] }
        return sorted[mid - 1] + (sorted[mid] - sorted[mid - 1]) * 0.5
    }

    enum CodingKeys: String, CodingKey {
        case decodeTPSSamples = "decode_tps_samples", prefillTPS = "prefill_tps", ttftMs = "ttft_ms"
        case peakRAMMB = "peak_ram_mb", fallbackCount = "fallback_count", greedyTokenIDs = "greedy_token_ids"
    }
}

public struct CrossEngineRunRecord: Sendable, Codable, Equatable {
    public let engine: CrossEngineKind
    public let modelID: String
    public let workload: CrossEngineWorkloadSpec
    public let metrics: CrossEngineRunMetrics

    public init(engine: CrossEngineKind, modelID: String, workload: CrossEngineWorkloadSpec, metrics: CrossEngineRunMetrics) {
        (self.engine, self.modelID, self.workload, self.metrics) = (engine, modelID, workload, metrics)
    }

    enum CodingKeys: String, CodingKey {
        case engine, workload, metrics
        case modelID = "model_id"
    }
}

public struct CrossEngineRunPair: Sendable, Codable, Equatable {
    public let candidate: CrossEngineRunRecord
    public let baseline: CrossEngineRunRecord

    public init(candidate: CrossEngineRunRecord, baseline: CrossEngineRunRecord) {
        (self.candidate, self.baseline) = (candidate, baseline)
    }
}

public struct GreedyTokenDivergence: Sendable, Codable, Equatable, Hashable {
    public let index: Int
    public let candidateToken: Int?
    public let baselineToken: Int?

    public init(index: Int, candidateToken: Int?, baselineToken: Int?) {
        (self.index, self.candidateToken, self.baselineToken) = (index, candidateToken, baselineToken)
    }

    enum CodingKeys: String, CodingKey {
        case index, candidateToken = "candidate_token", baselineToken = "baseline_token"
    }
}

public struct GreedyTokenParity: Sendable, Codable, Equatable, Hashable {
    public let comparedTokenCount: Int
    public let candidateTokenCount: Int
    public let baselineTokenCount: Int
    public let divergence: GreedyTokenDivergence?

    public init(comparedTokenCount: Int, candidateTokenCount: Int, baselineTokenCount: Int, divergence: GreedyTokenDivergence?) {
        (self.comparedTokenCount, self.candidateTokenCount, self.baselineTokenCount, self.divergence) =
            (comparedTokenCount, candidateTokenCount, baselineTokenCount, divergence)
    }

    public var isExactMatch: Bool {
        divergence == nil && comparedTokenCount > 0 && comparedTokenCount == candidateTokenCount && comparedTokenCount == baselineTokenCount
    }
    public var firstDivergenceIndex: Int? { divergence?.index }

    public static func compare(candidate: [Int], baseline: [Int]) -> GreedyTokenParity {
        let shared = min(candidate.count, baseline.count)
        for index in 0 ..< shared where candidate[index] != baseline[index] {
            let div = GreedyTokenDivergence(index: index, candidateToken: candidate[index], baselineToken: baseline[index])
            return GreedyTokenParity(comparedTokenCount: shared, candidateTokenCount: candidate.count, baselineTokenCount: baseline.count, divergence: div)
        }
        let trailing: GreedyTokenDivergence? = candidate.count == baseline.count ? nil : GreedyTokenDivergence(
            index: shared,
            candidateToken: shared < candidate.count ? candidate[shared] : nil,
            baselineToken: shared < baseline.count ? baseline[shared] : nil
        )
        return GreedyTokenParity(comparedTokenCount: shared, candidateTokenCount: candidate.count, baselineTokenCount: baseline.count, divergence: trailing)
    }

    enum CodingKeys: String, CodingKey {
        case divergence, comparedTokenCount = "compared_token_count"
        case candidateTokenCount = "candidate_token_count", baselineTokenCount = "baseline_token_count"
    }
}

public struct CrossEngineSuperiorityThresholds: Sendable, Codable, Equatable {
    public let sameQuantSuperiorRatio: Double
    public let pvMACaQSuperiorRatio: Double
    public let parityBandLowerRatio: Double
    public let minPrefillRatio: Double
    public let requireGreedyParityForSuperior: Bool

    public init(
        sameQuantSuperiorRatio: Double = 1.02, pvMACaQSuperiorRatio: Double = 1.15,
        parityBandLowerRatio: Double = 0.98, minPrefillRatio: Double = 0.98,
        requireGreedyParityForSuperior: Bool = true
    ) {
        (self.sameQuantSuperiorRatio, self.pvMACaQSuperiorRatio) = (sameQuantSuperiorRatio, pvMACaQSuperiorRatio)
        (self.parityBandLowerRatio, self.minPrefillRatio, self.requireGreedyParityForSuperior) =
            (parityBandLowerRatio, minPrefillRatio, requireGreedyParityForSuperior)
    }

    public var isValid: Bool {
        let numbers = [sameQuantSuperiorRatio, pvMACaQSuperiorRatio, parityBandLowerRatio, minPrefillRatio]
        return numbers.allSatisfy({ $0.isFinite && $0 > 0 })
            && parityBandLowerRatio <= 1 && sameQuantSuperiorRatio > 1 && pvMACaQSuperiorRatio > 1
    }

    public func superiorRatioThreshold(for track: CrossEngineQuantTrack) -> Double {
        switch track {
        case .sameQuant: sameQuantSuperiorRatio
        case .pvMACaQ: pvMACaQSuperiorRatio
        }
    }

    enum CodingKeys: String, CodingKey {
        case sameQuantSuperiorRatio = "same_quant_superior_ratio", pvMACaQSuperiorRatio = "pv_macaq_superior_ratio"
        case parityBandLowerRatio = "parity_band_lower_ratio", minPrefillRatio = "min_prefill_ratio"
        case requireGreedyParityForSuperior = "require_greedy_parity_for_superior"
    }
}

public struct CrossEngineH2HSummaryMetrics: Sendable, Codable, Equatable {
    public let candidateMedianDecodeTPS: Double
    public let baselineMedianDecodeTPS: Double
    public let superiorityRatio: Double?
    public let prefillRatio: Double?
    public let ttftDeltaMs: Double?
    public let peakRAMDeltaMB: Double?

    public init(
        candidateMedianDecodeTPS: Double, baselineMedianDecodeTPS: Double, superiorityRatio: Double?,
        prefillRatio: Double?, ttftDeltaMs: Double?, peakRAMDeltaMB: Double?
    ) {
        (self.candidateMedianDecodeTPS, self.baselineMedianDecodeTPS, self.superiorityRatio) =
            (candidateMedianDecodeTPS, baselineMedianDecodeTPS, superiorityRatio)
        (self.prefillRatio, self.ttftDeltaMs, self.peakRAMDeltaMB) = (prefillRatio, ttftDeltaMs, peakRAMDeltaMB)
    }

    enum CodingKeys: String, CodingKey {
        case candidateMedianDecodeTPS = "candidate_median_decode_tps", baselineMedianDecodeTPS = "baseline_median_decode_tps"
        case superiorityRatio = "superiority_ratio", prefillRatio = "prefill_ratio"
        case ttftDeltaMs = "ttft_delta_ms", peakRAMDeltaMB = "peak_ram_delta_mb"
    }
}

public struct CrossEngineH2HCellResult: Sendable, Codable, Equatable {
    public let track: CrossEngineQuantTrack
    public let pair: CrossEngineRunPair
    public let metrics: CrossEngineH2HSummaryMetrics
    public let greedyParity: GreedyTokenParity?
    public let verdict: CrossEngineH2HVerdict
    public let validationIssues: [CrossEngineH2HValidationIssue]

    public init(
        track: CrossEngineQuantTrack, pair: CrossEngineRunPair, metrics: CrossEngineH2HSummaryMetrics,
        greedyParity: GreedyTokenParity?, verdict: CrossEngineH2HVerdict, validationIssues: [CrossEngineH2HValidationIssue]
    ) {
        (self.track, self.pair, self.metrics) = (track, pair, metrics)
        (self.greedyParity, self.verdict, self.validationIssues) = (greedyParity, verdict, validationIssues)
    }

    public var candidate: CrossEngineRunRecord { pair.candidate }
    public var baseline: CrossEngineRunRecord { pair.baseline }
    public var superiorityRatio: Double? { metrics.superiorityRatio }
    public var prefillRatio: Double? { metrics.prefillRatio }

    enum CodingKeys: String, CodingKey {
        case track, pair, metrics, verdict, greedyParity = "greedy_parity", validationIssues = "validation_issues"
    }
}

public enum CrossEngineH2HEvaluator: Sendable {
    public static func validateCompatibility(
        candidate: CrossEngineRunRecord, baseline: CrossEngineRunRecord, expectedTrack: CrossEngineQuantTrack? = nil
    ) throws(CrossEngineH2HValidationIssue) {
        let track = resolveTrack(candidate: candidate, expectedTrack: expectedTrack)
        let issues = collectValidationIssues(
            candidate: candidate, baseline: baseline, resolvedTrack: track, thresholds: CrossEngineSuperiorityThresholds()
        )
        if let first = issues.first { throw first }
    }

    public static func evaluate(
        candidate: CrossEngineRunRecord, baseline: CrossEngineRunRecord,
        expectedTrack: CrossEngineQuantTrack? = nil, thresholds: CrossEngineSuperiorityThresholds = CrossEngineSuperiorityThresholds()
    ) -> CrossEngineH2HCellResult {
        let track = resolveTrack(candidate: candidate, expectedTrack: expectedTrack)
        let pair = CrossEngineRunPair(candidate: candidate, baseline: baseline)
        let parity = computeGreedyParity(candidate: candidate, baseline: baseline)
        let issues = collectValidationIssues(candidate: candidate, baseline: baseline, resolvedTrack: track, thresholds: thresholds)
        let (candDecode, baseDecode) = (candidate.metrics.medianDecodeTPS, baseline.metrics.medianDecodeTPS)
        guard issues.isEmpty else {
            return makeInvalidResult(track: track, pair: pair, parity: parity, issues: issues)
        }
        let ratio = candDecode / baseDecode
        let prefillRatio = candidate.metrics.prefillTPS / baseline.metrics.prefillTPS
        guard ratio.isFinite, prefillRatio.isFinite else {
            return makeInvalidResult(
                track: track, pair: pair, parity: parity,
                issues: [.invalidMetric(engine: candidate.engine, field: "ratio_overflow")]
            )
        }
        let summary = CrossEngineH2HSummaryMetrics(
            candidateMedianDecodeTPS: candDecode, baselineMedianDecodeTPS: baseDecode, superiorityRatio: ratio,
            prefillRatio: prefillRatio, ttftDeltaMs: candidate.metrics.ttftMs - baseline.metrics.ttftMs,
            peakRAMDeltaMB: candidate.metrics.peakRAMMB - baseline.metrics.peakRAMMB
        )
        let verdict: CrossEngineH2HVerdict = (candidate.metrics.fallbackCount > 0 || baseline.metrics.fallbackCount > 0)
            ? .rejectedByFallback
            : classifyVerdict(track: track, ratio: ratio, prefillRatio: prefillRatio, greedyParity: parity, thresholds: thresholds)
        return CrossEngineH2HCellResult(
            track: track, pair: pair, metrics: summary, greedyParity: parity, verdict: verdict, validationIssues: []
        )
    }
}

extension CrossEngineH2HEvaluator {
    private static func makeInvalidResult(
        track: CrossEngineQuantTrack, pair: CrossEngineRunPair,
        parity: GreedyTokenParity?, issues: [CrossEngineH2HValidationIssue]
    ) -> CrossEngineH2HCellResult {
        let summary = CrossEngineH2HSummaryMetrics(
            candidateMedianDecodeTPS: pair.candidate.metrics.medianDecodeTPS,
            baselineMedianDecodeTPS: pair.baseline.metrics.medianDecodeTPS,
            superiorityRatio: nil, prefillRatio: nil, ttftDeltaMs: nil, peakRAMDeltaMB: nil
        )
        return CrossEngineH2HCellResult(
            track: track, pair: pair, metrics: summary, greedyParity: parity,
            verdict: .invalidComparison, validationIssues: issues
        )
    }
    private static func resolveTrack(candidate: CrossEngineRunRecord, expectedTrack: CrossEngineQuantTrack?) -> CrossEngineQuantTrack {
        expectedTrack ?? (candidate.workload.quant.track == .pvMACaQ ? .pvMACaQ : .sameQuant)
    }

    private static func computeGreedyParity(candidate: CrossEngineRunRecord, baseline: CrossEngineRunRecord) -> GreedyTokenParity? {
        guard let cIDs = candidate.metrics.greedyTokenIDs, let bIDs = baseline.metrics.greedyTokenIDs else { return nil }
        return GreedyTokenParity.compare(candidate: cIDs, baseline: bIDs)
    }

    private static func collectValidationIssues(
        candidate: CrossEngineRunRecord, baseline: CrossEngineRunRecord,
        resolvedTrack: CrossEngineQuantTrack, thresholds: CrossEngineSuperiorityThresholds
    ) -> [CrossEngineH2HValidationIssue] {
        var issues: [CrossEngineH2HValidationIssue] = []
        if !thresholds.isValid { issues.append(.invalidThresholds) }
        issues.append(contentsOf: validateWorkload(candidate: candidate.workload, baseline: baseline.workload))
        issues.append(contentsOf: validateQuant(candidate: candidate.workload.quant, baseline: baseline.workload.quant, resolvedTrack: resolvedTrack))
        let left = candidate.modelID.trimmingCharacters(in: .whitespacesAndNewlines)
        let right = baseline.modelID.trimmingCharacters(in: .whitespacesAndNewlines)
        if left.isEmpty || right.isEmpty || (resolvedTrack == .sameQuant && left != right) {
            issues.append(.invalidWorkloadField(field: "model_id"))
        }
        let requireIDs = resolvedTrack == .sameQuant && thresholds.requireGreedyParityForSuperior
            && candidate.metrics.fallbackCount == 0 && baseline.metrics.fallbackCount == 0
        issues.append(contentsOf: validateRunMetrics(candidate, requireIDs: requireIDs))
        issues.append(contentsOf: validateRunMetrics(baseline, requireIDs: requireIDs))
        return issues
    }

    private static func validateWorkload(candidate: CrossEngineWorkloadSpec, baseline: CrossEngineWorkloadSpec) -> [CrossEngineH2HValidationIssue] {
        var issues: [CrossEngineH2HValidationIssue] = []
        if candidate.decodeMode != baseline.decodeMode {
            issues.append(.incompatibleDecodeMode(candidate: candidate.decodeMode, baseline: baseline.decodeMode))
        }
        let candSHA = candidate.promptSHA256.trimmingCharacters(in: .whitespacesAndNewlines)
        let baseSHA = baseline.promptSHA256.trimmingCharacters(in: .whitespacesAndNewlines)
        if !RunAttestationManifest.isValidSHA256Hex(candSHA.lowercased()) || !RunAttestationManifest.isValidSHA256Hex(baseSHA.lowercased()) {
            issues.append(.invalidWorkloadField(field: "prompt_sha256"))
        }
        if candSHA.lowercased() != baseSHA.lowercased() {
            issues.append(.promptSHAMismatch(candidate: candSHA, baseline: baseSHA))
        }
        if candidate.sampling.seed != baseline.sampling.seed {
            issues.append(.seedMismatch(candidate: candidate.sampling.seed, baseline: baseline.sampling.seed))
        }
        issues.append(contentsOf: validateSampling(candidate: candidate.sampling, baseline: baseline.sampling))
        return issues
    }

    private static func validateSampling(candidate: CrossEngineSamplingSpec, baseline: CrossEngineSamplingSpec) -> [CrossEngineH2HValidationIssue] {
        var issues: [CrossEngineH2HValidationIssue] = []
        if candidate.maxTokens <= 0 || baseline.maxTokens <= 0 {
            issues.append(.invalidWorkloadField(field: "max_tokens"))
        } else if candidate.maxTokens != baseline.maxTokens {
            issues.append(.maxTokensMismatch(candidate: candidate.maxTokens, baseline: baseline.maxTokens))
        }
        let validTemps = candidate.temperature.isFinite && baseline.temperature.isFinite
            && candidate.temperature >= 0 && baseline.temperature >= 0
        if !validTemps {
            issues.append(.invalidWorkloadField(field: "temperature"))
        } else if abs(candidate.temperature - baseline.temperature) > 1e-9 {
            issues.append(.temperatureMismatch(candidate: candidate.temperature, baseline: baseline.temperature))
        }
        return issues
    }

    private static func validateQuant(
        candidate: CrossEngineQuantSpec, baseline: CrossEngineQuantSpec, resolvedTrack: CrossEngineQuantTrack
    ) -> [CrossEngineH2HValidationIssue] {
        var issues: [CrossEngineH2HValidationIssue] = []
        if candidate.normalizedLabel.isEmpty || baseline.normalizedLabel.isEmpty {
            issues.append(.invalidWorkloadField(field: "quant_label"))
        }
        switch resolvedTrack {
        case .sameQuant:
            if candidate.track != .sameQuant || baseline.track != .sameQuant {
                issues.append(.quantTrackMismatch(candidate: candidate.track, baseline: baseline.track, expected: .sameQuant))
            } else if !candidate.normalizedLabel.isEmpty, !baseline.normalizedLabel.isEmpty, candidate.normalizedLabel != baseline.normalizedLabel {
                issues.append(.quantClassMismatch(candidate: candidate.label, baseline: baseline.label))
            }
        case .pvMACaQ:
            if candidate.track != .pvMACaQ {
                issues.append(.quantTrackMismatch(candidate: candidate.track, baseline: baseline.track, expected: .pvMACaQ))
            }
        }
        return issues
    }

    private static func classifyVerdict(
        track: CrossEngineQuantTrack, ratio: Double, prefillRatio: Double,
        greedyParity: GreedyTokenParity?, thresholds: CrossEngineSuperiorityThresholds
    ) -> CrossEngineH2HVerdict {
        if prefillRatio < thresholds.minPrefillRatio { return .inferior }
        if track == .sameQuant, thresholds.requireGreedyParityForSuperior, greedyParity?.isExactMatch != true {
            return .inferior
        }
        if ratio >= thresholds.superiorRatioThreshold(for: track) { return .superior }
        return ratio >= thresholds.parityBandLowerRatio ? .parity : .inferior
    }
}

public struct CrossEngineH2HReport: Sendable, Codable, Equatable {
    public let title: String
    public let modelID: String
    public let commitSHA: String
    public let hardware: String
    public let generatedAtISO8601: String
    public let cells: [CrossEngineH2HCellResult]

    public init(
        title: String, modelID: String, commitSHA: String,
        hardware: String, generatedAtISO8601: String, cells: [CrossEngineH2HCellResult]
    ) {
        (self.title, self.modelID, self.commitSHA) = (title, modelID, commitSHA)
        (self.hardware, self.generatedAtISO8601, self.cells) = (hardware, generatedAtISO8601, cells)
    }

    public var superiorCount: Int { cells.filter { $0.verdict == .superior }.count }
    public var parityCount: Int { cells.filter { $0.verdict == .parity }.count }
    public var inferiorCount: Int { cells.filter { $0.verdict == .inferior }.count }
    public var invalidCount: Int { cells.filter { $0.verdict == .invalidComparison }.count }
    public var fallbackRejectedCount: Int { cells.filter { $0.verdict == .rejectedByFallback }.count }
    public var allSuperior: Bool { !cells.isEmpty && superiorCount == cells.count }

    enum CodingKeys: String, CodingKey {
        case title, hardware, cells, modelID = "model_id", commitSHA = "commit_sha", generatedAtISO8601 = "generated_at_iso8601"
    }
}

extension CrossEngineH2HReport {
    public func renderMarkdown() -> String {
        var lines: [String] = [
            "## \(escapeCell(title))",
            "",
            "- Model: `\(escapeCell(modelID))` | Commit: `\(escapeCell(commitSHA))` | Hardware: \(escapeCell(hardware)) | Date: `\(escapeCell(generatedAtISO8601))`",
            "- Summary: \(superiorCount) superior, \(parityCount) parity, \(inferiorCount) inferior, \(fallbackRejectedCount) fallback-rejected, \(invalidCount) invalid",
        ]
        if cells.isEmpty {
            lines.append("")
            lines.append("_No H2H comparison cells recorded._")
            return lines.joined(separator: "\n")
        }
        for track in CrossEngineQuantTrack.allCases {
            let trackCells = cells.filter { $0.track == track }
            guard !trackCells.isEmpty else { continue }
            lines.append("")
            lines.append("### Track: \(track.displayLabel)")
            lines.append("")
            lines.append("| Mode | Candidate | Baseline | Quant | Decode tok/s (Cand / Base) | Ratio | Prefill tok/s (Cand / Base) | TTFT ms (Cand / Base) | Peak RAM MB (Cand / Base) | Fallbacks | Greedy Parity | Verdict |")
            lines.append("| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |")
            lines.append(contentsOf: trackCells.map(renderCellRow))
        }
        return lines.joined(separator: "\n")
    }

    private func renderCellRow(_ cell: CrossEngineH2HCellResult) -> String {
        let modeText = cell.candidate.workload.decodeMode == cell.baseline.workload.decodeMode
            ? cell.candidate.workload.decodeMode.displayLabel
            : "\(cell.candidate.workload.decodeMode.displayLabel) vs \(cell.baseline.workload.decodeMode.displayLabel)"
        let quantText = cell.track == .sameQuant && cell.candidate.workload.quant.normalizedLabel == cell.baseline.workload.quant.normalizedLabel
            ? cell.candidate.workload.quant.label
            : "\(cell.candidate.workload.quant.label) vs \(cell.baseline.workload.quant.label)"
        let columns = [
            escapeCell(modeText),
            escapeCell(cell.candidate.engine.displayName),
            escapeCell(cell.baseline.engine.displayName),
            escapeCell(quantText),
            "\(formatDouble(cell.metrics.candidateMedianDecodeTPS)) / \(formatDouble(cell.metrics.baselineMedianDecodeTPS))",
            cell.metrics.superiorityRatio.map { "\(formatDouble($0))x" } ?? "—",
            "\(formatDouble(cell.candidate.metrics.prefillTPS)) / \(formatDouble(cell.baseline.metrics.prefillTPS))",
            "\(formatDouble(cell.candidate.metrics.ttftMs)) / \(formatDouble(cell.baseline.metrics.ttftMs))",
            "\(formatDouble(cell.candidate.metrics.peakRAMMB, oneDecimal: true)) / \(formatDouble(cell.baseline.metrics.peakRAMMB, oneDecimal: true))",
            "\(cell.candidate.metrics.fallbackCount) / \(cell.baseline.metrics.fallbackCount)",
            renderParity(cell.greedyParity),
            cell.verdict.displayBadge,
        ]
        return "| " + columns.joined(separator: " | ") + " |"
    }

    private func renderParity(_ parity: GreedyTokenParity?) -> String {
        guard let parity else { return "n/a" }
        if parity.isExactMatch { return "exact (\(parity.comparedTokenCount))" }
        return parity.divergence.map { "div@\($0.index)" } ?? "mismatch"
    }

    private func formatDouble(_ value: Double, oneDecimal: Bool = false) -> String {
        guard value.isFinite else { return "—" }
        let locale = Locale(identifier: "en_US_POSIX")
        return oneDecimal ? String(format: "%.1f", locale: locale, value) : String(format: "%.2f", locale: locale, value)
    }

    private func escapeCell(_ text: String) -> String {
        text.replacingOccurrences(of: "|", with: "\\|").replacingOccurrences(of: "\r\n", with: " ")
            .replacingOccurrences(of: "\n", with: " ").replacingOccurrences(of: "\r", with: " ")
    }
}
