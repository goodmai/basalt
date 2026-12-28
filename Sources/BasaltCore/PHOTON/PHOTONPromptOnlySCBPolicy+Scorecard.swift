import Foundation

public enum PHOTONPairedEvalGateViolation: String, Sendable, Codable, Equatable, Hashable {
    case invalidEvidence = "invalid_evidence"
    case insufficientSamples = "insufficient_samples"
    case matchedRep3Regressed = "matched_rep3_regressed"
    case passCountRegressed = "pass_count_regressed"
    case capCountRegressed = "cap_count_regressed"
    case period4LoopRegressed = "period4_loop_regressed"
    case nonFiniteMetric = "non_finite_metric"
}

public struct PHOTONPairedEvalGateCriteria: Sendable, Codable, Equatable {
    public static let nonRegressing = PHOTONPairedEvalGateCriteria()
    public static let p170AntiLoop = PHOTONPairedEvalGateCriteria(
        minSampleCount: 1, maxMatchedDeltaRep3: -0.15, minDeltaPassCount: 0, maxDeltaCapCount: -1, maxDeltaPeriod4LoopCount: -1
    )

    public let minSampleCount: Int
    public let maxMatchedDeltaRep3: Double
    public let minDeltaPassCount: Int
    public let maxDeltaCapCount: Int
    public let maxDeltaPeriod4LoopCount: Int

    public init(minSampleCount: Int = 1, maxMatchedDeltaRep3: Double = 0.0, minDeltaPassCount: Int = 0, maxDeltaCapCount: Int = 0, maxDeltaPeriod4LoopCount: Int = 0) {
        self.minSampleCount = minSampleCount
        self.maxMatchedDeltaRep3 = maxMatchedDeltaRep3
        self.minDeltaPassCount = minDeltaPassCount
        self.maxDeltaCapCount = maxDeltaCapCount
        self.maxDeltaPeriod4LoopCount = maxDeltaPeriod4LoopCount
    }
}

public struct PHOTONPairedEvalGateResult: Sendable, Codable, Equatable {
    public let passed: Bool
    public let violations: [PHOTONPairedEvalGateViolation]
    public init(passed: Bool, violations: [PHOTONPairedEvalGateViolation]) { self.passed = passed; self.violations = violations }
}

public struct PHOTONPairedEvalScorecard: Sendable, Codable, Equatable {
    public let sampleCount: Int
    public let lengthMatchedEligibleCount: Int
    public let baseline: PHOTONEvalArmSummary
    public let variant: PHOTONEvalArmSummary
    public let pairDeltas: [PHOTONLengthMatchedPairDelta]
    public let period4MinMatches: Int

    public init(sampleCount: Int, lengthMatchedEligibleCount: Int, baseline: PHOTONEvalArmSummary, variant: PHOTONEvalArmSummary, pairDeltas: [PHOTONLengthMatchedPairDelta] = [], period4MinMatches: Int = 2) {
        self.sampleCount = sampleCount
        self.lengthMatchedEligibleCount = lengthMatchedEligibleCount
        self.baseline = baseline
        self.variant = variant
        self.pairDeltas = pairDeltas
        self.period4MinMatches = period4MinMatches
    }

    public var deltaPassCount: Int { Int(clamping: Int128(variant.passCount) - Int128(baseline.passCount)) }
    public var deltaStopCount: Int { Int(clamping: Int128(variant.stopCount) - Int128(baseline.stopCount)) }
    public var deltaCapCount: Int { Int(clamping: Int128(variant.capCount) - Int128(baseline.capCount)) }
    public var deltaPeriod4LoopCount: Int { Int(clamping: Int128(variant.period4LoopCount) - Int128(baseline.period4LoopCount)) }
    public var deltaRawRep3: Double { variant.meanRawRep3 - baseline.meanRawRep3 }
    public var deltaMatchedRep3: Double { variant.meanMatchedRep3 - baseline.meanMatchedRep3 }

    public var meanEligibleMatchedDeltaRep3: Double {
        var sum = 0.0
        var count = 0
        for pair in pairDeltas where pair.isLengthMatchedEligible {
            sum += pair.deltaMatchedRep3
            count += 1
        }
        return count > 0 ? sum / Double(count) : 0.0
    }

    private var hasFiniteMetrics: Bool {
        deltaMatchedRep3.isFinite && deltaRawRep3.isFinite && baseline.meanMatchedRep3.isFinite && variant.meanMatchedRep3.isFinite
    }

    public func evaluateGate(criteria: PHOTONPairedEvalGateCriteria = .nonRegressing) -> PHOTONPairedEvalGateResult {
        var violations: [PHOTONPairedEvalGateViolation] = []
        let finite = hasFiniteMetrics && criteria.maxMatchedDeltaRep3.isFinite
        if !finite { violations.append(.nonFiniteMetric) }
        if sampleCount < criteria.minSampleCount || lengthMatchedEligibleCount < 1 { violations.append(.insufficientSamples) }
        if criteria.minSampleCount < 1 || (finite && !hasConsistentEvidence) { violations.append(.invalidEvidence) }
        if finite && deltaMatchedRep3 > criteria.maxMatchedDeltaRep3 { violations.append(.matchedRep3Regressed) }
        if deltaPassCount < criteria.minDeltaPassCount { violations.append(.passCountRegressed) }
        if deltaCapCount > criteria.maxDeltaCapCount { violations.append(.capCountRegressed) }
        if deltaPeriod4LoopCount > criteria.maxDeltaPeriod4LoopCount { violations.append(.period4LoopRegressed) }
        return PHOTONPairedEvalGateResult(passed: violations.isEmpty, violations: violations)
    }
}

extension PHOTONPairedEvalScorecard {
    private struct ArmAccumulator {
        var passCount = 0, stopCount = 0, capCount = 0, period4LoopCount = 0
        var sumRawRep3 = 0.0, sumMatchedRep3 = 0.0

        mutating func record(_ metrics: PHOTONPairArmMetrics, period4MinMatches: Int) {
            if metrics.passed { passCount += 1 }
            switch metrics.termination {
            case .stop: stopCount += 1
            case .cap: capCount += 1
            }
            if metrics.hasTruePeriod4Run && metrics.period4Matches >= period4MinMatches { period4LoopCount += 1 }
            sumRawRep3 += metrics.rawRep3
            sumMatchedRep3 += metrics.matchedRep3
        }

        func summary(sampleCount: Int) -> PHOTONEvalArmSummary {
            let divisor = Double(Swift.max(1, sampleCount))
            return PHOTONEvalArmSummary(
                passCount: passCount, stopCount: stopCount, capCount: capCount, period4LoopCount: period4LoopCount,
                meanRawRep3: sampleCount > 0 ? sumRawRep3 / divisor : 0.0,
                meanMatchedRep3: sampleCount > 0 ? sumMatchedRep3 / divisor : 0.0
            )
        }
    }

    init(pairs: [PHOTONLengthMatchedPairDelta], period4MinMatches: Int) {
        var baseAcc = ArmAccumulator()
        var varAcc = ArmAccumulator()
        var eligible = 0
        for pair in pairs {
            if pair.isLengthMatchedEligible { eligible += 1 }
            baseAcc.record(pair.baseline, period4MinMatches: period4MinMatches)
            varAcc.record(pair.variant, period4MinMatches: period4MinMatches)
        }
        self.init(
            sampleCount: pairs.count, lengthMatchedEligibleCount: eligible,
            baseline: baseAcc.summary(sampleCount: pairs.count), variant: varAcc.summary(sampleCount: pairs.count),
            pairDeltas: pairs, period4MinMatches: period4MinMatches
        )
    }

    private var hasConsistentEvidence: Bool {
        guard sampleCount >= 0, period4MinMatches > 0, (0 ... sampleCount).contains(lengthMatchedEligibleCount),
              plausible(baseline), plausible(variant) else { return false }
        guard !pairDeltas.isEmpty else { return true }
        guard sampleCount == pairDeltas.count else { return false }
        var seen = Set<String>()
        for pair in pairDeltas {
            let id = pair.promptID.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !id.isEmpty, seen.insert(id).inserted, pair.matchedLength == min(pair.baseline.length, pair.variant.length),
                  plausible(pair.baseline), plausible(pair.variant) else { return false }
        }
        let rebuilt = Self(pairs: pairDeltas, period4MinMatches: period4MinMatches)
        return baseline == rebuilt.baseline && variant == rebuilt.variant && lengthMatchedEligibleCount == rebuilt.lengthMatchedEligibleCount
    }

    private func plausible(_ summary: PHOTONEvalArmSummary) -> Bool {
        let counts = [summary.passCount, summary.stopCount, summary.capCount, summary.period4LoopCount]
        return counts.allSatisfy { (0 ... sampleCount).contains($0) } && summary.passCount <= summary.stopCount
            && (0 ... 1).contains(summary.meanRawRep3) && (0 ... 1).contains(summary.meanMatchedRep3)
    }

    private func plausible(_ arm: PHOTONPairArmMetrics) -> Bool {
        guard arm.length >= 0, (0 ... arm.length).contains(arm.period4Matches) else { return false }
        return (!arm.passed || (arm.length > 0 && arm.termination == .stop))
            && (!arm.hasTruePeriod4Run || arm.length >= 12)
            && (0 ... 1).contains(arm.rawRep3) && (0 ... 1).contains(arm.matchedRep3)
    }
}
