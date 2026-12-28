import Foundation

public enum PHOTONSCBKeyVisibilityMode: Sendable, Codable, Equatable, Hashable {
    case unrestrictedStock
    case promptOnlyClamped
    case adaptiveLoopClamped(lagThreshold: Double)

    public static let defaultAdaptiveLagThreshold: Double = 0.35

    private enum CodingKeys: String, CodingKey {
        case mode
        case lagThreshold = "lag_threshold"
    }

    public var wireName: String {
        switch self {
        case .unrestrictedStock: "unrestricted_stock"
        case .promptOnlyClamped: "prompt_only_clamped"
        case .adaptiveLoopClamped: "adaptive_loop_clamped"
        }
    }

    public func validated() throws(BasaltError) -> PHOTONSCBKeyVisibilityMode {
        if case .adaptiveLoopClamped(let threshold) = self {
            guard Self.isValidThreshold(threshold) else {
                throw .modelConfigurationInvalid(
                    path: "photon_scb_policy",
                    reason: "adaptiveLoopClamped lagThreshold must be finite in [0, 1], got \(threshold)"
                )
            }
        }
        return self
    }

    public func clampsGeneratedKeys(observedLagMetric: Double = 0.0) -> Bool {
        switch self {
        case .unrestrictedStock: false
        case .promptOnlyClamped: true
        case .adaptiveLoopClamped(let threshold):
            !threshold.isFinite || !observedLagMetric.isFinite || observedLagMetric >= threshold
        }
    }

    public init(from decoder: any Decoder) throws {
        if let single = try? decoder.singleValueContainer(), let raw = try? single.decode(String.self) {
            guard let parsed = Self.parseFixedMode(raw) else {
                throw DecodingError.dataCorrupted(
                    DecodingError.Context(codingPath: decoder.codingPath, debugDescription: "Unsupported PHOTON SCB visibility mode '\(raw)'")
                )
            }
            self = parsed
            return
        }
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let raw = try container.decode(String.self, forKey: .mode)
        if let parsed = Self.parseFixedMode(raw) {
            self = parsed
            return
        }
        guard raw == "adaptive_loop_clamped" || raw == "adaptiveLoopClamped" else {
            var path = container.codingPath
            path.append(CodingKeys.mode)
            throw DecodingError.dataCorrupted(
                DecodingError.Context(codingPath: path, debugDescription: "Unknown PHOTON SCB visibility mode '\(raw)'")
            )
        }
        let threshold = try container.decode(Double.self, forKey: .lagThreshold)
        guard Self.isValidThreshold(threshold) else {
            var path = container.codingPath
            path.append(CodingKeys.lagThreshold)
            throw DecodingError.dataCorrupted(
                DecodingError.Context(codingPath: path, debugDescription: "adaptiveLoopClamped lag_threshold must be finite in [0, 1], got \(threshold)")
            )
        }
        self = .adaptiveLoopClamped(lagThreshold: threshold)
    }

    public func encode(to encoder: any Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(wireName, forKey: .mode)
        if case .adaptiveLoopClamped(let threshold) = self {
            guard Self.isValidThreshold(threshold) else {
                var path = encoder.codingPath
                path.append(CodingKeys.lagThreshold)
                throw EncodingError.invalidValue(
                    threshold,
                    EncodingError.Context(codingPath: path, debugDescription: "adaptiveLoopClamped lagThreshold must be finite in [0, 1], got \(threshold)")
                )
            }
            try container.encode(threshold, forKey: .lagThreshold)
        }
    }

    private static func isValidThreshold(_ threshold: Double) -> Bool {
        threshold.isFinite && (0.0 ... 1.0).contains(threshold)
    }

    private static func parseFixedMode(_ raw: String) -> PHOTONSCBKeyVisibilityMode? {
        switch raw {
        case "unrestricted_stock", "unrestrictedStock": .unrestrictedStock
        case "prompt_only_clamped", "promptOnlyClamped": .promptOnlyClamped
        default: nil
        }
    }
}

public struct PHOTONSCBKeyWindow: Sendable, Codable, Equatable, Hashable {
    public let mode: PHOTONSCBKeyVisibilityMode
    public let promptLength: Int
    public let totalLength: Int
    public let chunkStride: Int
    public let minimumDistance: Int
    public let clampsToPrompt: Bool

    public init(
        mode: PHOTONSCBKeyVisibilityMode,
        promptLength: Int,
        totalLength: Int,
        chunkStride: Int = 4,
        minimumDistance: Int = 1,
        observedLagMetric: Double = 0.0
    ) throws(BasaltError) {
        let validatedMode = try mode.validated()
        let path = "photon_scb_key_window"
        guard promptLength >= 0, totalLength >= promptLength else {
            throw .modelConfigurationInvalid(path: path, reason: "promptLength (\(promptLength)) must satisfy 0 <= promptLength <= totalLength (\(totalLength))")
        }
        guard chunkStride >= 1, minimumDistance >= 1 else {
            throw .modelConfigurationInvalid(path: path, reason: "chunkStride (\(chunkStride)) and minimumDistance (\(minimumDistance)) must be >= 1")
        }
        guard observedLagMetric.isFinite else {
            throw .modelConfigurationInvalid(path: path, reason: "observedLagMetric must be finite")
        }
        self.mode = validatedMode
        self.promptLength = promptLength
        self.totalLength = totalLength
        self.chunkStride = chunkStride
        self.minimumDistance = minimumDistance
        self.clampsToPrompt = validatedMode.clampsGeneratedKeys(observedLagMetric: observedLagMetric)
    }

    public static func resolve(
        mode: PHOTONSCBKeyVisibilityMode,
        spec: PHOTONSparseCopySpec,
        promptLength: Int,
        totalLength: Int,
        chunkStride: Int = 4,
        observedLagMetric: Double = 0.0
    ) throws(BasaltError) -> PHOTONSCBKeyWindow {
        try PHOTONSCBKeyWindow(
            mode: mode,
            promptLength: promptLength,
            totalLength: totalLength,
            chunkStride: chunkStride,
            minimumDistance: spec.minimumDistance,
            observedLagMetric: observedLagMetric
        )
    }

    public var generatedTokenCount: Int { Swift.max(0, totalLength - promptLength) }
    public var promptTailPhase: Int { promptLength % Swift.max(1, chunkStride) }
    public var isPromptChunkAligned: Bool { promptTailPhase == 0 }
    public var completePromptChunks: Int { promptLength / Swift.max(1, chunkStride) }
    public var alignedPromptPrefixLength: Int { promptLength - promptTailPhase }
    public var allowedKeyUpperBound: Int { clampsToPrompt ? Swift.max(0, promptLength) : Swift.max(0, totalLength) }
    public var allowedKeyRange: Range<Int> { 0 ..< allowedKeyUpperBound }
    public var maskedGeneratedKeyRange: Range<Int> {
        let end = Swift.max(0, totalLength)
        let start = Swift.min(Swift.max(0, promptLength), end)
        return clampsToPrompt ? (start ..< end) : (end ..< end)
    }
    public var excludesAllGeneratedKeys: Bool { allowedKeyUpperBound <= promptLength }

    public func isKeyAllowed(_ keyIndex: Int) -> Bool { allowedKeyRange.contains(keyIndex) }
    public func isGeneratedKey(_ keyIndex: Int) -> Bool { keyIndex >= promptLength && keyIndex < totalLength }
    public func keyVisibilityMask() -> [Bool] { (0 ..< totalLength).map { isKeyAllowed($0) } }
    public func excludesGeneratedKeys(in admittedKeyIndices: [Int]) -> Bool { admittedKeyIndices.allSatisfy { $0 >= 0 && $0 < promptLength } }

    public func allowedKeyRange(forQueryAt queryIndex: Int) -> Range<Int> {
        guard (0 ..< totalLength).contains(queryIndex) else { return 0 ..< 0 }
        let causalEnd: Int
        if minimumDistance <= 2 {
            let (sum, overflow) = queryIndex.addingReportingOverflow(2 - minimumDistance)
            causalEnd = overflow ? totalLength : Swift.min(totalLength, sum)
        } else {
            let lag = minimumDistance - 2
            causalEnd = queryIndex > lag ? Swift.min(totalLength, queryIndex - lag) : 0
        }
        return 0 ..< Swift.min(causalEnd, allowedKeyUpperBound)
    }

    public func keyVisibilityMask(forQueryAt queryIndex: Int) -> [Bool] {
        let range = allowedKeyRange(forQueryAt: queryIndex)
        return (0 ..< totalLength).map { range.contains($0) }
    }
}

public struct PHOTONSCBAttentionMassReport: Sendable, Codable, Equatable {
    public static let defaultCollapseRiskThreshold: Double = 0.35

    public let promptKeyMass: Double
    public let generatedKeyMass: Double
    public let sinkMass: Double
    public let collapseRiskThreshold: Double

    public init(
        promptKeyMass: Double,
        generatedKeyMass: Double,
        sinkMass: Double = 0.0,
        collapseRiskThreshold: Double = PHOTONSCBAttentionMassReport.defaultCollapseRiskThreshold
    ) throws(BasaltError) {
        self.promptKeyMass = promptKeyMass
        self.generatedKeyMass = generatedKeyMass
        self.sinkMass = sinkMass
        self.collapseRiskThreshold = collapseRiskThreshold
        _ = try validated()
    }

    public static func fromTotals(
        generatedKeyMass: Double,
        totalMass: Double,
        collapseRiskThreshold: Double = PHOTONSCBAttentionMassReport.defaultCollapseRiskThreshold
    ) throws(BasaltError) -> PHOTONSCBAttentionMassReport {
        guard generatedKeyMass.isFinite, totalMass.isFinite, generatedKeyMass >= 0.0, totalMass >= 0.0, generatedKeyMass <= totalMass else {
            throw .modelConfigurationInvalid(
                path: "photon_scb_attention_mass",
                reason: "Expected finite 0 <= generatedKeyMass (\(generatedKeyMass)) <= totalMass (\(totalMass))"
            )
        }
        return try PHOTONSCBAttentionMassReport(
            promptKeyMass: totalMass - generatedKeyMass,
            generatedKeyMass: generatedKeyMass,
            sinkMass: 0.0,
            collapseRiskThreshold: collapseRiskThreshold
        )
    }

    public static func fromWeights(
        _ weights: [Double],
        promptLength: Int,
        sinkMass: Double = 0.0,
        collapseRiskThreshold: Double = PHOTONSCBAttentionMassReport.defaultCollapseRiskThreshold
    ) throws(BasaltError) -> PHOTONSCBAttentionMassReport {
        guard promptLength >= 0 else {
            throw .modelConfigurationInvalid(path: "photon_scb_attention_mass", reason: "promptLength must be non-negative, got \(promptLength)")
        }
        let split = Swift.min(promptLength, weights.count)
        var promptSum = 0.0
        var generatedSum = 0.0
        for index in weights.indices {
            let value = weights[index]
            guard value.isFinite, value >= 0.0 else {
                throw .modelConfigurationInvalid(path: "photon_scb_attention_mass", reason: "Attention weight at index \(index) must be finite and non-negative, got \(value)")
            }
            if index < split { promptSum += value } else { generatedSum += value }
        }
        return try PHOTONSCBAttentionMassReport(
            promptKeyMass: promptSum,
            generatedKeyMass: generatedSum,
            sinkMass: sinkMass,
            collapseRiskThreshold: collapseRiskThreshold
        )
    }

    public var totalMass: Double { promptKeyMass + generatedKeyMass + sinkMass }
    public var generatedKeyMassRatio: Double { let total = totalMass; return total > 0.0 ? generatedKeyMass / total : 0.0 }
    public var promptKeyMassRatio: Double { let total = totalMass; return total > 0.0 ? promptKeyMass / total : 0.0 }
    public var isLoopCollapseRisk: Bool { generatedKeyMassRatio > collapseRiskThreshold }

    public func validated() throws(BasaltError) -> PHOTONSCBAttentionMassReport {
        let path = "photon_scb_attention_mass"
        guard promptKeyMass.isFinite, generatedKeyMass.isFinite, sinkMass.isFinite,
              promptKeyMass >= 0.0, generatedKeyMass >= 0.0, sinkMass >= 0.0, totalMass.isFinite
        else {
            throw .modelConfigurationInvalid(path: path, reason: "SCB attention masses must be finite and non-negative")
        }
        guard collapseRiskThreshold.isFinite, (0.0 ... 1.0).contains(collapseRiskThreshold) else {
            throw .modelConfigurationInvalid(path: path, reason: "collapseRiskThreshold must be finite in [0, 1], got \(collapseRiskThreshold)")
        }
        return self
    }
}

public struct PHOTONLagHistogramBin: Sendable, Codable, Equatable, Hashable {
    public let lag: Int
    public let count: Int
    public init(lag: Int, count: Int) { self.lag = lag; self.count = count }
}

public enum PHOTONGenerationTermination: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case stop
    case cap
}

public struct PHOTONGenerationSample: Sendable, Codable, Equatable {
    public let tokens: [Int]
    public let passed: Bool
    public let termination: PHOTONGenerationTermination
    public let scbAttentionMass: PHOTONSCBAttentionMassReport?

    public init(tokens: [Int], passed: Bool, termination: PHOTONGenerationTermination, scbAttentionMass: PHOTONSCBAttentionMassReport? = nil) {
        self.tokens = tokens
        self.passed = passed
        self.termination = termination
        self.scbAttentionMass = scbAttentionMass
    }
}

public struct PHOTONPairedEvaluationSample: Sendable, Codable, Equatable {
    public let promptID: String
    public let baseline: PHOTONGenerationSample
    public let variant: PHOTONGenerationSample

    public init(promptID: String, baseline: PHOTONGenerationSample, variant: PHOTONGenerationSample) {
        self.promptID = promptID
        self.baseline = baseline
        self.variant = variant
    }
}

public struct PHOTONPairArmMetrics: Sendable, Codable, Equatable {
    public let length: Int
    public let rawRep3: Double
    public let matchedRep3: Double
    public let period4Matches: Int
    public let passed: Bool
    public let termination: PHOTONGenerationTermination

    public fileprivate(set) var hasTruePeriod4Run = false

    public init(length: Int, rawRep3: Double, matchedRep3: Double, period4Matches: Int, passed: Bool, termination: PHOTONGenerationTermination) {
        self.length = length
        self.rawRep3 = rawRep3
        self.matchedRep3 = matchedRep3
        self.period4Matches = period4Matches
        self.passed = passed
        self.termination = termination
    }
}

public struct PHOTONLengthMatchedPairDelta: Sendable, Codable, Equatable {
    public let promptID: String
    public let matchedLength: Int
    public let baseline: PHOTONPairArmMetrics
    public let variant: PHOTONPairArmMetrics

    public init(promptID: String, matchedLength: Int, baseline: PHOTONPairArmMetrics, variant: PHOTONPairArmMetrics) {
        self.promptID = promptID
        self.matchedLength = matchedLength
        self.baseline = baseline
        self.variant = variant
    }

    public var deltaMatchedRep3: Double { variant.matchedRep3 - baseline.matchedRep3 }
    public var deltaRawRep3: Double { variant.rawRep3 - baseline.rawRep3 }
    public var lengthDelta: Int { Int(clamping: Int128(variant.length) - Int128(baseline.length)) }
    public var isLengthMatchedEligible: Bool { matchedLength >= 3 }
}

public struct PHOTONEvalArmSummary: Sendable, Codable, Equatable {
    public let passCount: Int
    public let stopCount: Int
    public let capCount: Int
    public let period4LoopCount: Int
    public let meanRawRep3: Double
    public let meanMatchedRep3: Double

    public init(passCount: Int, stopCount: Int, capCount: Int, period4LoopCount: Int, meanRawRep3: Double, meanMatchedRep3: Double) {
        self.passCount = passCount
        self.stopCount = stopCount
        self.capCount = capCount
        self.period4LoopCount = period4LoopCount
        self.meanRawRep3 = meanRawRep3
        self.meanMatchedRep3 = meanMatchedRep3
    }
}

public struct PHOTONRepetitionDiagnostics: Sendable, Codable, Equatable {
    public let tokenCount: Int
    public let chunkStride: Int
    public let totalTrigrams: Int
    public let uniqueTrigrams: Int
    public let lagHistogram: [Int: Int]
    public let scbAttentionMass: PHOTONSCBAttentionMassReport?

    public private(set) var hasTruePeriod4Run = false

    public init(tokenCount: Int, chunkStride: Int, totalTrigrams: Int, uniqueTrigrams: Int, lagHistogram: [Int: Int], scbAttentionMass: PHOTONSCBAttentionMassReport? = nil) {
        self.tokenCount = Swift.max(0, tokenCount)
        self.chunkStride = Swift.max(1, chunkStride)
        self.totalTrigrams = Swift.max(0, totalTrigrams)
        self.uniqueTrigrams = Swift.min(Swift.max(0, uniqueTrigrams), Swift.max(0, totalTrigrams))
        self.lagHistogram = lagHistogram
        self.scbAttentionMass = scbAttentionMass
    }

    public var repeatedTrigrams: Int {
        let count = max(0, totalTrigrams)
        return count - min(count, max(0, uniqueTrigrams))
    }
    public var seqRep3: Double { totalTrigrams > 0 ? 1.0 - (Double(uniqueTrigrams) / Double(totalTrigrams)) : 0.0 }
    public var period4MatchCount: Int { lagHistogram[4, default: 0] }
    public var periodChunkMatchCount: Int { lagHistogram[chunkStride, default: 0] }
    public var period4MatchRate: Double { totalTrigrams > 0 ? Double(period4MatchCount) / Double(totalTrigrams) : 0.0 }
    public var periodChunkMatchRate: Double { totalTrigrams > 0 ? Double(periodChunkMatchCount) / Double(totalTrigrams) : 0.0 }
    public var period4ShareOfRepeats: Double { repeatedTrigrams > 0 ? Double(period4MatchCount) / Double(repeatedTrigrams) : 0.0 }
    public var isLoopCollapseRisk: Bool { scbAttentionMass?.isLoopCollapseRisk ?? false }
    public func hasPeriod4Loop(minMatches: Int = 2) -> Bool { hasTruePeriod4Run && period4MatchCount >= Swift.max(1, minMatches) }

    public var dominantLag: Int? {
        var best: (lag: Int, count: Int)?
        for (lag, count) in lagHistogram {
            if let current = best {
                if count > current.count || (count == current.count && lag < current.lag) { best = (lag, count) }
            } else {
                best = (lag, count)
            }
        }
        return best?.lag
    }

    public var orderedLagBins: [PHOTONLagHistogramBin] {
        lagHistogram.map { PHOTONLagHistogramBin(lag: $0.key, count: $0.value) }.sorted { $0.lag < $1.lag }
    }
}

extension PHOTONRepetitionDiagnostics {
    private struct Trigram: Hashable { let first, second, third: Int }

    private static func containsPeriod4Run(_ tokens: ArraySlice<Int>) -> Bool {
        guard tokens.count >= 12 else { return false }
        var run = 0
        for index in (tokens.startIndex + 4) ..< tokens.endIndex {
            run = tokens[index] == tokens[index - 4] ? run + 1 : 0
            if run >= 8 && (tokens[index] != tokens[index - 2] || tokens[index - 1] != tokens[index - 3]) {
                return true
            }
        }
        return false
    }

    public static func seqRep3(tokens: [Int]) -> Double { analyzeSlice(tokens[...]).seqRep3 }

    public static func analyze(tokens: [Int], chunkStride: Int = 4, scbAttentionMass: PHOTONSCBAttentionMassReport? = nil) -> PHOTONRepetitionDiagnostics {
        analyzeSlice(tokens[...], chunkStride: chunkStride, scbAttentionMass: scbAttentionMass)
    }

    public static func analyzeSlice(_ tokens: ArraySlice<Int>, chunkStride: Int = 4, scbAttentionMass: PHOTONSCBAttentionMassReport? = nil) -> PHOTONRepetitionDiagnostics {
        let count = tokens.count
        let stride = Swift.max(1, chunkStride)
        guard count >= 3 else {
            return PHOTONRepetitionDiagnostics(tokenCount: count, chunkStride: stride, totalTrigrams: 0, uniqueTrigrams: 0, lagHistogram: [:], scbAttentionMass: scbAttentionMass)
        }
        let total = count - 2
        let start = tokens.startIndex
        var lastSeen: [Trigram: Int] = [:]
        lastSeen.reserveCapacity(total)
        var histogram: [Int: Int] = [:]
        for offset in 0 ..< total {
            let idx = start + offset
            let trigram = Trigram(first: tokens[idx], second: tokens[idx + 1], third: tokens[idx + 2])
            if let previous = lastSeen.updateValue(offset, forKey: trigram) {
                histogram[offset - previous, default: 0] += 1
            }
        }
        var report = PHOTONRepetitionDiagnostics(
            tokenCount: count, chunkStride: stride, totalTrigrams: total,
            uniqueTrigrams: lastSeen.count, lagHistogram: histogram, scbAttentionMass: scbAttentionMass
        )
        report.hasTruePeriod4Run = containsPeriod4Run(tokens)
        return report
    }

    public static func comparePair(_ sample: PHOTONPairedEvaluationSample, chunkStride: Int = 4) -> PHOTONLengthMatchedPairDelta {
        let stride = Swift.max(1, chunkStride)
        let matched = Swift.min(sample.baseline.tokens.count, sample.variant.tokens.count)
        return PHOTONLengthMatchedPairDelta(
            promptID: sample.promptID, matchedLength: matched,
            baseline: armMetrics(sample.baseline, matched: matched, stride: stride),
            variant: armMetrics(sample.variant, matched: matched, stride: stride)
        )
    }

    private static func armMetrics(_ sample: PHOTONGenerationSample, matched: Int, stride: Int) -> PHOTONPairArmMetrics {
        let full = analyze(tokens: sample.tokens, chunkStride: stride, scbAttentionMass: sample.scbAttentionMass)
        let prefix = matched == sample.tokens.count ? full : analyzeSlice(sample.tokens.prefix(matched), chunkStride: stride)
        var metrics = PHOTONPairArmMetrics(
            length: sample.tokens.count, rawRep3: full.seqRep3, matchedRep3: prefix.seqRep3,
            period4Matches: full.period4MatchCount, passed: sample.passed, termination: sample.termination
        )
        metrics.hasTruePeriod4Run = full.hasTruePeriod4Run
        return metrics
    }

    public static func comparePaired(_ samples: [PHOTONPairedEvaluationSample], chunkStride: Int = 4, period4MinMatches: Int = 2) -> PHOTONPairedEvalScorecard {
        let pairs = samples.map { comparePair($0, chunkStride: chunkStride) }
        return PHOTONPairedEvalScorecard(pairs: pairs, period4MinMatches: Swift.max(1, period4MinMatches))
    }
}
