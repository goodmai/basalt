import Foundation

public struct SteerMoEExpertScore: Sendable, Codable, Equatable {
    public var expertIndex: Int
    public var targetMeanProb: Double
    public var retainMeanProb: Double
    public var contrastScore: Double

    public init(expertIndex: Int, targetMeanProb: Double, retainMeanProb: Double, contrastScore: Double) {
        self.expertIndex = expertIndex
        self.targetMeanProb = targetMeanProb
        self.retainMeanProb = retainMeanProb
        self.contrastScore = contrastScore
    }
}

public struct CollapseGuardInput: Sendable, Equatable {
    public var beforeHistograms: [Int: ExpertUtilizationHistogram]
    public var afterHistograms: [Int: ExpertUtilizationHistogram]
    public var retainedKL: Double
    public var baselinePerplexity: Double
    public var overlayPerplexity: Double

    public init(
        beforeHistograms: [Int: ExpertUtilizationHistogram],
        afterHistograms: [Int: ExpertUtilizationHistogram],
        retainedKL: Double,
        baselinePerplexity: Double,
        overlayPerplexity: Double
    ) {
        self.beforeHistograms = beforeHistograms
        self.afterHistograms = afterHistograms
        self.retainedKL = retainedKL
        self.baselinePerplexity = baselinePerplexity
        self.overlayPerplexity = overlayPerplexity
    }
}

public enum SoftDisableRoutingMath: Sendable {
    public static func winsorize(_ values: [Float], percentile: Double = 0.995) throws(SoftDisableError) -> [Float] {
        guard !values.isEmpty else { throw .emptyCalibrationInput("winsorize values") }
        guard values.allSatisfy(\.isFinite) else { throw .nonFiniteParameter("winsorize values") }
        guard percentile.isFinite, percentile > 0, percentile <= 1.0 else {
            throw .nonFiniteParameter("winsorize percentile")
        }
        let sortedAbs = values.map { abs(Double($0)) }.sorted()
        let rawIndex = percentile * Double(sortedAbs.count - 1)
        let lower = Int(floor(rawIndex))
        let upper = min(lower + 1, sortedAbs.count - 1)
        let frac = rawIndex - Double(lower)
        let threshold = Float(sortedAbs[lower] + frac * (sortedAbs[upper] - sortedAbs[lower]))
        return values.map { min(max($0, -threshold), threshold) }
    }

    public static func scoreSteerMoE(
        targetProbs: [[Float]],
        retainProbs: [[Float]],
        exclusivityLambda: Double = 1.0
    ) throws(SoftDisableError) -> [SteerMoEExpertScore] {
        guard !targetProbs.isEmpty, !retainProbs.isEmpty else {
            throw .emptyCalibrationInput("SteerMoE target/retain probabilities")
        }
        guard exclusivityLambda.isFinite, exclusivityLambda >= 0 else {
            throw .nonFiniteParameter("SteerMoE exclusivityLambda")
        }
        let numExperts = targetProbs[0].count
        guard numExperts > 0 else { throw .emptyCalibrationInput("SteerMoE numExperts") }
        let targetMean = try meanColumns(targetProbs, expectedWidth: numExperts, context: "SteerMoE targetProbs")
        let retainMean = try meanColumns(retainProbs, expectedWidth: numExperts, context: "SteerMoE retainProbs")
        var scores: [SteerMoEExpertScore] = []
        scores.reserveCapacity(numExperts)
        for index in 0 ..< numExperts {
            let contrast = targetMean[index] - exclusivityLambda * retainMean[index]
            scores.append(SteerMoEExpertScore(
                expertIndex: index,
                targetMeanProb: targetMean[index],
                retainMeanProb: retainMean[index],
                contrastScore: contrast
            ))
        }
        return scores.sorted { lhs, rhs in
            if lhs.contrastScore != rhs.contrastScore {
                return lhs.contrastScore > rhs.contrastScore
            }
            return lhs.expertIndex < rhs.expertIndex
        }
    }

    public static func selectTopExperts(_ scores: [SteerMoEExpertScore], count: Int) -> [Int] {
        guard count > 0 else { return [] }
        let ordered = scores.sorted { lhs, rhs in
            if lhs.contrastScore != rhs.contrastScore {
                return lhs.contrastScore > rhs.contrastScore
            }
            return lhs.expertIndex < rhs.expertIndex
        }
        return ordered.prefix(count).map(\.expertIndex)
    }

    public static func trainedScaleTopK(
        logits: [Float],
        disabledExperts: Set<Int>,
        topK: Int,
        policy: TrainedScalePolicy,
        floor: MaskFloorMode = .fp16SafeFinite
    ) throws(SoftDisableError) -> (indices: [Int], weights: [Float]) {
        let count = logits.count
        guard count > 0, topK >= 1, topK <= count else {
            throw .insufficientSurvivingExperts(layer: 0, surviving: count, required: max(topK, 1))
        }
        guard logits.allSatisfy(\.isFinite) else { throw .nonFiniteParameter("router logits") }
        let surviving = count - disabledExperts.filter { (0 ..< count).contains($0) }.count
        guard surviving >= topK else {
            throw .insufficientSurvivingExperts(layer: 0, surviving: surviving, required: topK)
        }
        let floorVal = floor.resolvedFloor(isFP16: false)
        let masked = logits.enumerated().map { disabledExperts.contains($0.offset) ? floorVal : $0.element }
        let baseProbs = softmaxDouble(policy == .preservePostTopKRenormalization ? masked : logits)
        let ranked = (0 ..< count).filter { !disabledExperts.contains($0) }.sorted { lhs, rhs in
            if masked[lhs] != masked[rhs] { return masked[lhs] > masked[rhs] }
            return lhs < rhs
        }
        let chosen = Array(ranked.prefix(topK))
        var rawWeights = chosen.map { baseProbs[$0] }
        if policy == .preservePostTopKRenormalization {
            let sum = rawWeights.reduce(0.0, +)
            if sum > 0 { rawWeights = rawWeights.map { $0 / sum } }
        }
        return (chosen, rawWeights.map(Float.init))
    }

    public static func computeHistogramKL(
        before: ExpertUtilizationHistogram,
        after: ExpertUtilizationHistogram,
        smoothing: Double = 1e-9
    ) throws(SoftDisableError) -> Double {
        guard before.numExperts == after.numExperts, before.numExperts > 0 else {
            throw .dimensionMismatch(expected: before.numExperts, actual: after.numExperts, context: "histogram KL")
        }
        guard smoothing.isFinite, smoothing > 0 else {
            throw .nonFiniteParameter("histogram KL smoothing")
        }
        let beforeTotal = Double(before.selectionCounts.reduce(0, +))
        let afterTotal = Double(after.selectionCounts.reduce(0, +))
        guard beforeTotal > 0, afterTotal > 0 else {
            throw .emptyCalibrationInput("histogram KL counts")
        }
        let denomP = beforeTotal + smoothing * Double(before.numExperts)
        let denomQ = afterTotal + smoothing * Double(after.numExperts)
        var kl = 0.0
        for index in 0 ..< before.numExperts {
            let p = (Double(before.selectionCounts[index]) + smoothing) / denomP
            let q = (Double(after.selectionCounts[index]) + smoothing) / denomQ
            if p > 0 {
                kl += p * log(p / q)
            }
        }
        guard kl.isFinite else { throw .nonFiniteParameter("histogram KL result") }
        return max(0.0, kl)
    }

    public static func evaluateCollapseGuard(
        policy: CollapseGuardPolicy,
        input: CollapseGuardInput
    ) -> CollapseGuardOutcome {
        let pplRatio = input.baselinePerplexity > 0
            ? input.overlayPerplexity / input.baselinePerplexity
            : Double.infinity
        let minEntropy = computeMinEntropyRatio(before: input.beforeHistograms, after: input.afterHistograms)
        if !input.retainedKL.isFinite || !pplRatio.isFinite || !minEntropy.isFinite {
            return CollapseGuardOutcome(
                passed: !policy.failClosedOnError,
                reason: "non-finite routing or perplexity metric",
                minObservedEntropyRatio: minEntropy,
                observedKL: input.retainedKL,
                observedPerplexityRatio: pplRatio
            )
        }
        var failures: [String] = []
        if input.retainedKL > policy.maxAllowedKL {
            failures.append("retainedKL \(input.retainedKL) > \(policy.maxAllowedKL)")
        }
        if pplRatio > policy.maxPerplexityRatio {
            failures.append("perplexityRatio \(pplRatio) > \(policy.maxPerplexityRatio)")
        }
        if minEntropy < policy.minSurvivingEntropyRatio {
            failures.append("entropyRatio \(minEntropy) < \(policy.minSurvivingEntropyRatio)")
        }
        return CollapseGuardOutcome(
            passed: failures.isEmpty,
            reason: failures.isEmpty ? nil : failures.joined(separator: "; "),
            minObservedEntropyRatio: minEntropy,
            observedKL: input.retainedKL,
            observedPerplexityRatio: pplRatio
        )
    }

    private static func computeMinEntropyRatio(
        before: [Int: ExpertUtilizationHistogram],
        after: [Int: ExpertUtilizationHistogram]
    ) -> Double {
        guard !after.isEmpty else { return 0 }
        var minRatio = 1.0
        for (layer, afterHist) in after {
            let baseEntropy = before[layer]?.normalizedEntropy ?? 1.0
            let denom = max(baseEntropy, 1e-6)
            let ratio = afterHist.normalizedEntropy / denom
            if !ratio.isFinite { return Double.nan }
            minRatio = min(minRatio, ratio)
        }
        return minRatio
    }

    private static func meanColumns(
        _ rows: [[Float]],
        expectedWidth: Int,
        context: String
    ) throws(SoftDisableError) -> [Double] {
        var totals = Array(repeating: 0.0, count: expectedWidth)
        for row in rows {
            guard row.count == expectedWidth else {
                throw .dimensionMismatch(expected: expectedWidth, actual: row.count, context: context)
            }
            for col in 0 ..< expectedWidth {
                let value = Double(row[col])
                guard value.isFinite else { throw .nonFiniteParameter(context) }
                totals[col] += value
            }
        }
        let inv = 1.0 / Double(rows.count)
        return totals.map { $0 * inv }
    }

    private static func softmaxDouble(_ logits: [Float]) -> [Double] {
        let doubles = logits.map(Double.init)
        let peak = doubles.max() ?? 0.0
        let exps = doubles.map { exp($0 - peak) }
        let total = exps.reduce(0.0, +)
        guard total > 0, total.isFinite else {
            return Array(repeating: 0.0, count: logits.count)
        }
        return exps.map { $0 / total }
    }
}
