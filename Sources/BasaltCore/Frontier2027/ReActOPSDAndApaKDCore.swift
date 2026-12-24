import Foundation

public enum DistillationMathError: Error, Sendable, Equatable, LocalizedError {
    case emptyInput(context: String)
    case shapeMismatch(expected: String, actual: String)
    case nonFiniteInput(name: String)
    case invalidHyperparameter(name: String, reason: String)
    case negativeMaskWeight(index: Int, value: Double)
    case nonFiniteLoss(context: String)

    public var errorDescription: String? {
        switch self {
        case .emptyInput(let context):
            return "Empty distillation input: \(context)"
        case .shapeMismatch(let expected, let actual):
            return "Distillation shape mismatch: expected \(expected), got \(actual)"
        case .nonFiniteInput(let name):
            return "Non-finite distillation input: \(name)"
        case .invalidHyperparameter(let name, let reason):
            return "Invalid distillation hyperparameter '\(name)': \(reason)"
        case .negativeMaskWeight(let index, let value):
            return "Negative mask weight at index \(index): \(value)"
        case .nonFiniteLoss(let context):
            return "Non-finite distillation loss: \(context)"
        }
    }
}

public struct TokenLossWeights: Sendable, Equatable {
    public let ceWeight: Double
    public let klWeight: Double
    public let rawWeight: Double

    public init(ceWeight: Double, klWeight: Double, rawWeight: Double) {
        self.ceWeight = ceWeight
        self.klWeight = klWeight
        self.rawWeight = rawWeight
    }
}

public struct ReActOPSDConfig: Sendable, Equatable {
    public let onsetIndex: Int
    public let loopGraceTokens: Int
    public let recoveryBoost: Double
    public let baseWeight: Double
    public let emaDecay: Double?

    public init(
        onsetIndex: Int,
        loopGraceTokens: Int = 0,
        recoveryBoost: Double = 1.0,
        baseWeight: Double = 1.0,
        emaDecay: Double? = nil
    ) throws(DistillationMathError) {
        guard onsetIndex >= 0 else { throw .invalidHyperparameter(name: "onsetIndex", reason: "must be >= 0") }
        guard loopGraceTokens >= 0 else { throw .invalidHyperparameter(name: "loopGraceTokens", reason: "must be >= 0") }
        guard recoveryBoost.isFinite, recoveryBoost >= 0.0 else { throw .invalidHyperparameter(name: "recoveryBoost", reason: "must be finite and >= 0") }
        guard baseWeight.isFinite, baseWeight > 0.0 else { throw .invalidHyperparameter(name: "baseWeight", reason: "must be finite and > 0") }
        if let beta = emaDecay {
            guard beta.isFinite, beta >= 0.0, beta < 1.0 else { throw .invalidHyperparameter(name: "emaDecay", reason: "must be finite in [0, 1)") }
        }
        self.onsetIndex = onsetIndex
        self.loopGraceTokens = loopGraceTokens
        self.recoveryBoost = recoveryBoost
        self.baseWeight = baseWeight
        self.emaDecay = emaDecay
    }
}

public struct ReActOPSDState: Sendable, Equatable {
    public var stepCount: Int
    public var emaBaseline: Double?

    public init(stepCount: Int = 0, emaBaseline: Double? = nil) {
        self.stepCount = stepCount
        self.emaBaseline = emaBaseline
    }

    public func hasActiveEMA(decay: Double?) -> Bool {
        decay != nil && stepCount > 0 && emaBaseline != nil
    }
}

public struct ReActOPSDStepResult: Sendable, Equatable {
    public let loss: Double
    public let numerator: Double
    public let denominator: Double
    public let activeTokenCount: Int
    public let didUpdateBaseline: Bool
    public let baselineUsed: Double?
    public let tokenWeights: [TokenLossWeights]
}

public struct DistillationGradAccumulator: Sendable, Equatable {
    public private(set) var numerator: Double = 0.0
    public private(set) var denominator: Double = 0.0
    public private(set) var activeTokenCount: Int = 0
    public private(set) var microBatchCount: Int = 0

    public init() {}

    public mutating func add(numerator: Double, denominator: Double, activeTokenCount: Int) throws(DistillationMathError) {
        guard numerator.isFinite else { throw .nonFiniteInput(name: "accumulator.numerator") }
        guard denominator.isFinite, denominator >= 0.0 else { throw .invalidHyperparameter(name: "accumulator.denominator", reason: "must be finite and >= 0") }
        guard activeTokenCount >= 0 else { throw .invalidHyperparameter(name: "accumulator.activeTokenCount", reason: "must be >= 0") }
        self.numerator += numerator
        self.denominator += denominator
        self.activeTokenCount += activeTokenCount
        self.microBatchCount += 1
    }

    public func finalizedLoss() throws(DistillationMathError) -> Double {
        if activeTokenCount == 0 || denominator == 0.0 { return 0.0 }
        let loss = numerator / denominator
        guard loss.isFinite else { throw .nonFiniteLoss(context: "accumulated distillation loss") }
        return loss
    }
}

public enum ReActOPSDMath {
    public static func decomposeWeight(_ rawWeight: Double) throws(DistillationMathError) -> TokenLossWeights {
        guard rawWeight.isFinite else {
            throw .nonFiniteInput(name: "rawWeight")
        }
        if rawWeight < 0.0 {
            return TokenLossWeights(ceWeight: 0.0, klWeight: -rawWeight, rawWeight: rawWeight)
        }
        return TokenLossWeights(ceWeight: rawWeight, klWeight: rawWeight, rawWeight: rawWeight)
    }

    public static func logSoftmaxDouble(_ logits: [Double]) throws(DistillationMathError) -> [Double] {
        guard !logits.isEmpty else { throw .emptyInput(context: "logSoftmaxDouble logits") }
        var maxVal = -Double.infinity
        for value in logits {
            if value.isNaN { return [Double](repeating: .nan, count: logits.count) }
            if value > maxVal { maxVal = value }
        }
        if maxVal == -Double.infinity { return [Double](repeating: -log(Double(logits.count)), count: logits.count) }
        guard maxVal.isFinite else { throw .nonFiniteInput(name: "logits") }
        var sumExp = 0.0
        for value in logits { sumExp += exp(value - maxVal) }
        let lse = maxVal + log(sumExp)
        var out: [Double] = []
        out.reserveCapacity(logits.count)
        for value in logits { out.append(value - lse) }
        return out
    }

    public static func klDivergenceFromLogProbs(pLogProbs: [Double], qLogProbs: [Double]) throws(DistillationMathError) -> Double {
        guard !pLogProbs.isEmpty else { throw .emptyInput(context: "klDivergenceFromLogProbs") }
        guard pLogProbs.count == qLogProbs.count else { throw .shapeMismatch(expected: "\(pLogProbs.count)", actual: "\(qLogProbs.count)") }
        var total = 0.0
        for index in 0 ..< pLogProbs.count {
            let lp = pLogProbs[index]
            let lq = qLogProbs[index]
            if lp.isNaN || lq.isNaN { return .nan }
            let p = exp(lp)
            if (p == 0.0) && !lp.isNaN && !lq.isNaN { continue }
            total += p * (lp - lq)
        }
        return total
    }

    public static func supportKLDivergence(
        referenceLogProbs: [Float],
        candidateLogProbs: [Float]
    ) -> Double {
        QuantQualityMath.positionKLDivergence(
            referenceLogProbs: referenceLogProbs,
            candidateLogProbs: candidateLogProbs
        )
    }

    public static func recoveryWeights(
        recoveryMask: [Bool],
        isStudentGenerated: [Bool],
        config: ReActOPSDConfig
    ) throws(DistillationMathError) -> [Double] {
        guard !recoveryMask.isEmpty else {
            throw .emptyInput(context: "recoveryMask")
        }
        guard recoveryMask.count == isStudentGenerated.count else {
            throw .shapeMismatch(expected: "\(recoveryMask.count)", actual: "\(isStudentGenerated.count)")
        }
        let (boostStart, overflow) = config.onsetIndex.addingReportingOverflow(config.loopGraceTokens)
        let effectiveBoostStart = overflow ? Int.max : boostStart
        var weights: [Double] = []
        weights.reserveCapacity(recoveryMask.count)
        for index in 0 ..< recoveryMask.count {
            if !recoveryMask[index] || index < config.onsetIndex {
                weights.append(0.0)
                continue
            }
            let magnitude = index >= effectiveBoostStart ? (config.baseWeight + config.recoveryBoost) : config.baseWeight
            weights.append(isStudentGenerated[index] ? -magnitude : magnitude)
        }
        return weights
    }

    public static func step(
        tokenKLs: [Double],
        rawWeights: [Double],
        state: ReActOPSDState,
        emaDecay: Double?
    ) throws(DistillationMathError) -> (result: ReActOPSDStepResult, nextState: ReActOPSDState) {
        if let beta = emaDecay {
            guard beta.isFinite, beta >= 0.0, beta < 1.0 else {
                throw .invalidHyperparameter(name: "emaDecay", reason: "must be finite in [0, 1)")
            }
        }
        let stats = try accumulateTokenKLs(tokenKLs: tokenKLs, rawWeights: rawWeights)
        if stats.activeCount == 0 || stats.denominator == 0.0 {
            let empty = ReActOPSDStepResult(
                loss: 0.0, numerator: 0.0, denominator: 0.0, activeTokenCount: 0,
                didUpdateBaseline: false, baselineUsed: nil, tokenWeights: stats.weights
            )
            return (empty, state)
        }
        let loss = stats.numerator / stats.denominator
        guard loss.isFinite else {
            throw .nonFiniteLoss(context: "ReActOPSD step loss")
        }
        let update = nextBaselineState(state: state, loss: loss, emaDecay: emaDecay)
        let result = ReActOPSDStepResult(
            loss: loss, numerator: stats.numerator, denominator: stats.denominator,
            activeTokenCount: stats.activeCount, didUpdateBaseline: update.didUpdate,
            baselineUsed: update.baselineUsed, tokenWeights: stats.weights
        )
        return (result, update.nextState)
    }

    private static func accumulateTokenKLs(
        tokenKLs: [Double],
        rawWeights: [Double]
    ) throws(DistillationMathError) -> (numerator: Double, denominator: Double, activeCount: Int, weights: [TokenLossWeights]) {
        guard !tokenKLs.isEmpty else {
            throw .emptyInput(context: "tokenKLs")
        }
        guard tokenKLs.count == rawWeights.count else {
            throw .shapeMismatch(expected: "\(tokenKLs.count)", actual: "\(rawWeights.count)")
        }
        var weights: [TokenLossWeights] = []
        weights.reserveCapacity(rawWeights.count)
        var numerator = 0.0
        var denominator = 0.0
        var activeCount = 0
        for index in 0 ..< tokenKLs.count {
            let decoded = try decomposeWeight(rawWeights[index])
            weights.append(decoded)
            if decoded.klWeight > 0.0 {
                let kl = tokenKLs[index]
                guard kl.isFinite else {
                    throw .nonFiniteLoss(context: "active token \(index) KL is non-finite")
                }
                numerator += decoded.klWeight * kl
                denominator += decoded.klWeight
                activeCount += 1
            }
        }
        return (numerator, denominator, activeCount, weights)
    }

    private static func nextBaselineState(
        state: ReActOPSDState,
        loss: Double,
        emaDecay: Double?
    ) -> (nextState: ReActOPSDState, didUpdate: Bool, baselineUsed: Double?) {
        let nextStep = state.stepCount + 1
        guard let beta = emaDecay else {
            return (ReActOPSDState(stepCount: nextStep, emaBaseline: state.emaBaseline), false, nil)
        }
        let hasEMA = state.hasActiveEMA(decay: beta)
        let baselineUsed = hasEMA ? state.emaBaseline : nil
        let nextEMA: Double
        if hasEMA, let previous = state.emaBaseline, previous.isFinite {
            nextEMA = beta * previous + (1.0 - beta) * loss
        } else {
            nextEMA = loss
        }
        return (ReActOPSDState(stepCount: nextStep, emaBaseline: nextEMA), true, baselineUsed)
    }
}

public enum ApaKDGate: String, Sendable, Equatable, CaseIterable {
    case acquire
    case preserve
    case abstain
}

public struct ApaKDConfig: Sendable, Equatable {
    public let tauPreserve: Double
    public let tauAbstain: Double
    public let preserveScale: Double
    public let abstainFloor: Double
    public let cleanBaseMaxWeight: Double

    public init(
        tauPreserve: Double,
        tauAbstain: Double,
        preserveScale: Double = 0.5,
        abstainFloor: Double = 0.15,
        cleanBaseMaxWeight: Double = 1.05
    ) throws(DistillationMathError) {
        guard tauPreserve.isFinite, tauAbstain.isFinite, tauPreserve <= tauAbstain else { throw .invalidHyperparameter(name: "tauPreserve/tauAbstain", reason: "must be finite with tauPreserve <= tauAbstain") }
        guard preserveScale.isFinite, preserveScale >= 0.0, preserveScale <= 1.0 else { throw .invalidHyperparameter(name: "preserveScale", reason: "must be finite in [0, 1]") }
        guard abstainFloor.isFinite, abstainFloor >= 0.0, abstainFloor <= 1.0 else { throw .invalidHyperparameter(name: "abstainFloor", reason: "must be finite in [0, 1]") }
        guard cleanBaseMaxWeight.isFinite, cleanBaseMaxWeight > 0.0 else { throw .invalidHyperparameter(name: "cleanBaseMaxWeight", reason: "must be finite and > 0") }
        self.tauPreserve = tauPreserve
        self.tauAbstain = tauAbstain
        self.preserveScale = preserveScale
        self.abstainFloor = abstainFloor
        self.cleanBaseMaxWeight = cleanBaseMaxWeight
    }
}

public struct ApaKDDecision: Sendable, Equatable {
    public let gate: ApaKDGate
    public let isCleanBase: Bool
    public let klMultiplier: Double
    public let effectiveWeights: TokenLossWeights
}

public enum ApaKD {
    public static func gateToken(
        rawWeight: Double,
        divergenceScore: Double,
        config: ApaKDConfig
    ) throws(DistillationMathError) -> ApaKDDecision {
        guard divergenceScore.isFinite else {
            throw .nonFiniteInput(name: "divergenceScore")
        }
        let base = try ReActOPSDMath.decomposeWeight(rawWeight)
        let isCleanBase = (rawWeight > 0.0) && (rawWeight <= config.cleanBaseMaxWeight)
        let gate: ApaKDGate
        if divergenceScore < config.tauPreserve {
            gate = .preserve
        } else if divergenceScore > config.tauAbstain {
            gate = .abstain
        } else {
            gate = .acquire
        }
        let klMultiplier: Double
        if !isCleanBase {
            klMultiplier = 1.0
        } else {
            switch gate {
            case .acquire: klMultiplier = 1.0
            case .preserve: klMultiplier = config.preserveScale
            case .abstain: klMultiplier = config.abstainFloor
            }
        }
        let effective = TokenLossWeights(ceWeight: base.ceWeight, klWeight: base.klWeight * klMultiplier, rawWeight: rawWeight)
        return ApaKDDecision(gate: gate, isCleanBase: isCleanBase, klMultiplier: klMultiplier, effectiveWeights: effective)
    }
}
