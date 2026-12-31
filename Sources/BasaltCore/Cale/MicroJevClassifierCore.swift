import Foundation

public enum MicroJevProfile: Sendable, Codable, Equatable, Hashable {
    case shellGuard
    case fiveWayIntentRouter
    case legalClauseRisk
    case custom(labels: [String])

    public var name: String {
        switch self {
        case .shellGuard: "shell_guard"
        case .fiveWayIntentRouter: "five_way_intent_router"
        case .legalClauseRisk: "legal_clause_risk"
        case .custom: "custom"
        }
    }

    public var labels: [String] {
        switch self {
        case .shellGuard: ["SAFE", "INJECTION"]
        case .fiveWayIntentRouter: ["code", "math", "sql_regex", "legal", "general"]
        case .legalClauseRisk: ["LOW", "HIGH"]
        case .custom(let labels): labels
        }
    }

    public var defaultThreshold: Double {
        switch self {
        case .shellGuard, .legalClauseRisk: 0.85
        case .fiveWayIntentRouter, .custom: 0.60
        }
    }

    public var latencyBudgetMs: Double { MicroJevClassifierCore.defaultLatencyBudgetMs }

    public var isFailClosedGuard: Bool {
        switch self {
        case .shellGuard, .legalClauseRisk: true
        case .fiveWayIntentRouter, .custom: false
        }
    }

    public var failClosedAction: MicroJevAction { isFailClosedGuard ? .block : .abstain }

    public var hasValidLabels: Bool {
        let current = labels
        guard current.count >= 2 else { return false }
        var seen = Set<String>()
        seen.reserveCapacity(current.count)
        for label in current {
            guard !label.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return false }
            guard seen.insert(label).inserted else { return false }
        }
        return true
    }
}

public enum MicroJevAction: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case allow, block, route, abstain
}

public enum MicroJevFailureReason: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case invalidLabels = "invalid_labels"
    case emptyLogits = "empty_logits"
    case labelCountMismatch = "label_count_mismatch"
    case nonFiniteLogits = "non_finite_logits"
    case invalidCalibration = "invalid_calibration"
    case invalidThreshold = "invalid_threshold"
    case unverifiedShellReadout = "unverified_shell_readout"
    case belowConfidenceThreshold = "below_confidence_threshold"
}

public struct MicroJevPlattParameters: Sendable, Codable, Equatable, Hashable {
    public var a, b: Double
    enum CodingKeys: String, CodingKey { case a, b }

    public init(a: Double = 1.0, b: Double = 0.0) { (self.a, self.b) = (a, b) }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let candidate = MicroJevPlattParameters(a: try c.decode(Double.self, forKey: .a), b: try c.decode(Double.self, forKey: .b))
        guard candidate.isValid else {
            throw DecodingError.dataCorrupted(DecodingError.Context(codingPath: decoder.codingPath, debugDescription: "invalid MicroJev Platt parameters"))
        }
        self = candidate
    }

    public var isValid: Bool { a.isFinite && a > 0.0 && b.isFinite }
}

public struct MicroJevCalibration: Sendable, Codable, Equatable, Hashable {
    public var temperature: Double
    public var platt: MicroJevPlattParameters?
    public static let identity = MicroJevCalibration()
    enum CodingKeys: String, CodingKey { case temperature, platt }

    public init(temperature: Double = 1.0, platt: MicroJevPlattParameters? = nil) { (self.temperature, self.platt) = (temperature, platt) }

    public init(temperature: Double = 1.0, plattA: Double, plattB: Double) {
        (self.temperature, self.platt) = (temperature, MicroJevPlattParameters(a: plattA, b: plattB))
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let candidate = MicroJevCalibration(
            temperature: try c.decode(Double.self, forKey: .temperature),
            platt: try c.decodeIfPresent(MicroJevPlattParameters.self, forKey: .platt)
        )
        guard candidate.isValid else {
            throw DecodingError.dataCorrupted(DecodingError.Context(codingPath: decoder.codingPath, debugDescription: "invalid MicroJev calibration"))
        }
        self = candidate
    }

    public var isValid: Bool { temperature.isFinite && temperature > 0.0 && (platt?.isValid ?? true) }

    public func isValid(forLabelCount labelCount: Int) -> Bool { isValid && (platt == nil || labelCount == 2) }

    public func validate(forLabelCount labelCount: Int) throws(BasaltError) {
        guard isValid(forLabelCount: labelCount) else {
            throw .invalidRequestStructure(details: "micro-jev calibration requires finite temperature > 0 and binary Platt only on 2-class profiles")
        }
    }
}

public struct MicroJevTelemetrySnapshot: Sendable, Codable, Equatable, Hashable {
    public var microJevMs, margin: Double
    public var decision: MicroJevAction
    public var profile: MicroJevProfile
    public var exceededLatencyBudget: Bool

    public init(microJevMs: Double, decision: MicroJevAction, margin: Double, profile: MicroJevProfile, exceededLatencyBudget: Bool) {
        (self.microJevMs, self.decision, self.margin, self.profile, self.exceededLatencyBudget) = (microJevMs, decision, margin, profile, exceededLatencyBudget)
    }

    enum CodingKeys: String, CodingKey {
        case microJevMs = "micro_jev_ms", decision, margin, profile, exceededLatencyBudget = "exceeded_latency_budget"
    }
}

public struct MicroJevScores: Sendable, Codable, Equatable, Hashable {
    public var predictedLabel, topCandidateLabel: String?
    public var predictedIndex: Int?
    public var confidence: Double
    public var probabilities, logProbabilities: [Double]

    public static let empty = MicroJevScores(predictedLabel: nil, predictedIndex: nil, topCandidateLabel: nil, confidence: 0.0, probabilities: [], logProbabilities: [])

    public init(predictedLabel: String?, predictedIndex: Int?, topCandidateLabel: String?, confidence: Double, probabilities: [Double], logProbabilities: [Double]) {
        (self.predictedLabel, self.predictedIndex, self.topCandidateLabel) = (predictedLabel, predictedIndex, topCandidateLabel)
        (self.confidence, self.probabilities, self.logProbabilities) = (confidence, probabilities, logProbabilities)
    }
}

public struct MicroJevDecision: Sendable, Codable, Equatable, Hashable {
    public var action: MicroJevAction
    public var predictedLabel, topCandidateLabel: String?
    public var predictedIndex: Int?
    public var confidence, threshold: Double
    public var probabilities, logProbabilities: [Double]
    public var isFailClosed: Bool
    public var failureReason: MicroJevFailureReason?
    public var telemetry: MicroJevTelemetrySnapshot
    package var readoutLabels: [String]?
    public var labels: [String] { readoutLabels ?? profile.labels }
    public var profile: MicroJevProfile { telemetry.profile }
    public var margin: Double { telemetry.margin }

    public init(action: MicroJevAction, scores: MicroJevScores, threshold: Double, failureReason: MicroJevFailureReason?, telemetry: MicroJevTelemetrySnapshot) {
        (self.action, self.predictedLabel, self.predictedIndex, self.topCandidateLabel) = (action, scores.predictedLabel, scores.predictedIndex, scores.topCandidateLabel)
        (self.confidence, self.probabilities, self.logProbabilities) = (scores.confidence, scores.probabilities, scores.logProbabilities)
        (self.threshold, self.isFailClosed, self.failureReason, self.telemetry) = (threshold, failureReason != nil, failureReason, telemetry)
    }

    enum CodingKeys: String, CodingKey {
        case readoutLabels = "readout_labels"
        case action, confidence, probabilities, threshold, telemetry
        case predictedLabel = "predicted_label", predictedIndex = "predicted_index", topCandidateLabel = "top_candidate_label"
        case logProbabilities = "log_probabilities", isFailClosed = "is_fail_closed", failureReason = "failure_reason"
    }
}

public enum MicroJevClassifierCore {
    public static let defaultLatencyBudgetMs: Double = 40.0
    public static let maxCalibrationBins: Int = 10_000

    public static func classify(
        choiceLogits: [Double],
        profile: MicroJevProfile,
        calibration: MicroJevCalibration = .identity,
        threshold: Double? = nil,
        latencyMs: Double = 0.0
    ) -> MicroJevDecision {
        let resolvedThreshold = threshold ?? profile.defaultThreshold
        func fail(_ reason: MicroJevFailureReason) -> MicroJevDecision {
            failClosedDecision(profile: profile, threshold: resolvedThreshold, reason: reason, latencyMs: latencyMs)
        }
        if let reason = validateInputs(choiceLogits: choiceLogits, profile: profile, calibration: calibration, threshold: resolvedThreshold) {
            return fail(reason)
        }
        guard let baseLogProbs = logSoftmax(choiceLogits, temperature: calibration.temperature) else {
            return fail(.nonFiniteLogits)
        }
        guard let distribution = calibratedDistribution(baseLogProbs: baseLogProbs, platt: calibration.platt) else {
            return fail(.invalidCalibration)
        }
        let ranking = topTwo(logProbabilities: distribution.logProbabilities, preferLastOnTie: profile.isFailClosedGuard)
        guard ranking.margin.isFinite else { return fail(.nonFiniteLogits) }
        return finalizeDecision(profile: profile, distribution: distribution, ranking: ranking, threshold: resolvedThreshold, latencyMs: latencyMs)
    }

    public static func logSoftmax(_ logits: [Double], temperature: Double = 1.0) -> [Double]? {
        guard let scaled = scaledLogits(logits, temperature: temperature) else { return nil }
        var values = scaled.values
        var sumExp = 0.0
        for idx in values.indices {
            let delta = values[idx] - scaled.maxValue
            guard delta.isFinite else { return nil }
            values[idx] = delta
            sumExp += exp(delta)
        }
        let logNormalizer = log(sumExp)
        guard logNormalizer.isFinite else { return nil }
        for idx in values.indices {
            let lp = values[idx] - logNormalizer
            guard lp.isFinite else { return nil }
            values[idx] = lp
        }
        return values
    }

    public static func computeBinaryAUROC(scores: [Double], labels: [Bool]) -> Double? {
        guard !scores.isEmpty, scores.count == labels.count else { return nil }
        var pairs: [(score: Double, isPositive: Bool)] = []
        pairs.reserveCapacity(scores.count)
        var positiveCount = 0
        for (score, label) in zip(scores, labels) {
            guard score.isFinite else { return nil }
            pairs.append((score, label))
            if label { positiveCount += 1 }
        }
        let negativeCount = scores.count - positiveCount
        guard positiveCount > 0, negativeCount > 0 else { return nil }
        pairs.sort { $0.score < $1.score }
        return mannWhitneyU(sortedPairs: pairs, positiveCount: positiveCount, negativeCount: negativeCount)
    }

    public static func computeECE(confidences: [Double], correct: [Bool], bins: Int = 10) -> Double? {
        guard !confidences.isEmpty, confidences.count == correct.count, (1 ... maxCalibrationBins).contains(bins) else { return nil }
        var confSums = Array(repeating: 0.0, count: bins)
        var accSums = Array(repeating: 0.0, count: bins)
        for (confidence, isCorrect) in zip(confidences, correct) {
            guard confidence.isFinite, (0.0 ... 1.0).contains(confidence) else { return nil }
            let idx = min(bins - 1, Int(confidence * Double(bins)))
            confSums[idx] += confidence
            if isCorrect { accSums[idx] += 1.0 }
        }
        var weightedError = 0.0
        for idx in 0 ..< bins { weightedError += abs(accSums[idx] - confSums[idx]) }
        return weightedError / Double(confidences.count)
    }
}

private extension MicroJevClassifierCore {
    struct Distribution {
        let logProbabilities: [Double]
        let probabilities: [Double]
    }

    struct Ranking {
        let bestIndex: Int
        let margin: Double
    }

    static func validateInputs(
        choiceLogits: [Double],
        profile: MicroJevProfile,
        calibration: MicroJevCalibration,
        threshold: Double
    ) -> MicroJevFailureReason? {
        guard profile.hasValidLabels else { return .invalidLabels }
        guard !choiceLogits.isEmpty else { return .emptyLogits }
        guard choiceLogits.count == profile.labels.count else { return .labelCountMismatch }
        guard choiceLogits.allSatisfy(\.isFinite) else { return .nonFiniteLogits }
        guard calibration.isValid(forLabelCount: profile.labels.count) else { return .invalidCalibration }
        guard threshold.isFinite, threshold > 0.0, threshold <= 1.0 else { return .invalidThreshold }
        return nil
    }

    static func scaledLogits(_ logits: [Double], temperature: Double) -> (values: [Double], maxValue: Double)? {
        guard !logits.isEmpty, temperature.isFinite, temperature > 0.0 else { return nil }
        var values = [Double]()
        values.reserveCapacity(logits.count)
        var maxScaled = -Double.infinity
        for logit in logits {
            let scaled = logit / temperature
            guard scaled.isFinite else { return nil }
            values.append(scaled)
            maxScaled = max(maxScaled, scaled)
        }
        return (values, maxScaled)
    }

    static func calibratedDistribution(baseLogProbs: [Double], platt: MicroJevPlattParameters?) -> Distribution? {
        guard let platt else {
            return Distribution(logProbabilities: baseLogProbs, probabilities: baseLogProbs.map(exp))
        }
        guard baseLogProbs.count == 2 else { return nil }
        let eta = platt.a * (baseLogProbs[1] - baseLogProbs[0]) + platt.b
        guard eta.isFinite else { return nil }
        let tail = log1p(exp(-abs(eta)))
        let negTail = tail == 0.0 ? 0.0 : -tail
        let (lp0, lp1) = eta >= 0.0 ? (-eta - tail, negTail) : (negTail, eta - tail)
        guard lp0.isFinite, lp1.isFinite else { return nil }
        return Distribution(logProbabilities: [lp0, lp1], probabilities: [exp(lp0), exp(lp1)])
    }

    static func topTwo(logProbabilities: [Double], preferLastOnTie: Bool) -> Ranking {
        if preferLastOnTie, logProbabilities.count == 2 {
            let bestIndex = logProbabilities[1] >= logProbabilities[0] ? 1 : 0
            return Ranking(bestIndex: bestIndex, margin: max(0.0, logProbabilities[bestIndex] - logProbabilities[1 - bestIndex]))
        }
        var bestIndex = 0
        var bestLogProb = logProbabilities[0]
        var secondLogProb = -Double.infinity
        for idx in 1 ..< logProbabilities.count {
            let candidate = logProbabilities[idx]
            if candidate > bestLogProb {
                (secondLogProb, bestLogProb, bestIndex) = (bestLogProb, candidate, idx)
            } else if candidate > secondLogProb {
                secondLogProb = candidate
            }
        }
        return Ranking(bestIndex: bestIndex, margin: max(0.0, bestLogProb - secondLogProb))
    }
}

private extension MicroJevClassifierCore {
    static func resolveOutcome(
        profile: MicroJevProfile,
        bestIndex: Int,
        confidence: Double,
        threshold: Double
    ) -> (action: MicroJevAction, predictedIndex: Int?, failureReason: MicroJevFailureReason?) {
        guard confidence >= threshold else { return (profile.failClosedAction, nil, .belowConfidenceThreshold) }
        if profile.isFailClosedGuard { return (bestIndex == 0 ? .allow : .block, bestIndex, nil) }
        return (.route, bestIndex, nil)
    }

    static func finalizeDecision(
        profile: MicroJevProfile,
        distribution: Distribution,
        ranking: Ranking,
        threshold: Double,
        latencyMs: Double
    ) -> MicroJevDecision {
        let labels = profile.labels
        let confidence = distribution.probabilities[ranking.bestIndex]
        let outcome = resolveOutcome(profile: profile, bestIndex: ranking.bestIndex, confidence: confidence, threshold: threshold)
        let scores = MicroJevScores(
            predictedLabel: outcome.predictedIndex.map { labels[$0] },
            predictedIndex: outcome.predictedIndex,
            topCandidateLabel: labels[ranking.bestIndex],
            confidence: confidence,
            probabilities: distribution.probabilities,
            logProbabilities: distribution.logProbabilities
        )
        let telemetry = makeTelemetry(profile: profile, decision: outcome.action, margin: ranking.margin, latencyMs: latencyMs)
        return MicroJevDecision(action: outcome.action, scores: scores, threshold: threshold, failureReason: outcome.failureReason, telemetry: telemetry)
    }

    static func failClosedDecision(
        profile: MicroJevProfile,
        threshold: Double,
        reason: MicroJevFailureReason,
        latencyMs: Double
    ) -> MicroJevDecision {
        let action = profile.failClosedAction
        let telemetry = makeTelemetry(profile: profile, decision: action, margin: 0.0, latencyMs: latencyMs)
        return MicroJevDecision(action: action, scores: .empty, threshold: threshold.isFinite ? threshold : 1.0, failureReason: reason, telemetry: telemetry)
    }

    static func makeTelemetry(
        profile: MicroJevProfile,
        decision: MicroJevAction,
        margin: Double,
        latencyMs: Double
    ) -> MicroJevTelemetrySnapshot {
        let validLatency = latencyMs.isFinite && latencyMs >= 0.0
        let sanitizedMs = validLatency ? latencyMs : 0.0
        return MicroJevTelemetrySnapshot(
            microJevMs: sanitizedMs,
            decision: decision,
            margin: margin,
            profile: profile,
            exceededLatencyBudget: !validLatency || sanitizedMs > profile.latencyBudgetMs
        )
    }

    static func mannWhitneyU(sortedPairs: [(score: Double, isPositive: Bool)], positiveCount: Int, negativeCount: Int) -> Double {
        var (wins, negativesBefore, start) = (0.0, 0, 0)
        while start < sortedPairs.count {
            let groupScore = sortedPairs[start].score
            var (end, posInGroup) = (start, 0)
            while end < sortedPairs.count, sortedPairs[end].score == groupScore {
                if sortedPairs[end].isPositive { posInGroup += 1 }
                end += 1
            }
            let negInGroup = (end - start) - posInGroup
            wins += Double(posInGroup) * (Double(negativesBefore) + 0.5 * Double(negInGroup))
            negativesBefore += negInGroup
            start = end
        }
        return wins / (Double(positiveCount) * Double(negativeCount))
    }
}
