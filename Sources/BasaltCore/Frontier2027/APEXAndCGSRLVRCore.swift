import Foundation

public enum RLTrajectoryMathError: Error, Sendable, Equatable, LocalizedError {
    case emptyInput(String)
    case nonFiniteInput(String)
    case invalidHyperparameter(String)
    case invalidPassAtKParameters(n: Int, c: Int, k: Int)
    case dimensionMismatch(expected: String, actual: String)
    case zeroMatrix(String)
    case svdComputationFailed(String)
    case insufficientTrajectorySteps(required: Int, actual: Int)

    public var errorDescription: String? {
        switch self {
        case .emptyInput(let field): "Input '\(field)' must not be empty"
        case .nonFiniteInput(let field): "Input '\(field)' contains non-finite values"
        case .invalidHyperparameter(let details): "Invalid hyperparameter: \(details)"
        case .invalidPassAtKParameters(let n, let c, let k): "Invalid Pass@k parameters: n=\(n), c=\(c), k=\(k)"
        case .dimensionMismatch(let expected, let actual): "Dimension mismatch: expected \(expected), got \(actual)"
        case .zeroMatrix(let name): "Matrix '\(name)' is effectively zero"
        case .svdComputationFailed(let details): "SVD computation failed: \(details)"
        case .insufficientTrajectorySteps(let required, let actual): "Insufficient trajectory steps: required \(required), got \(actual)"
        }
    }
}

public struct APEXConfig: Sendable, Equatable, Codable {
    public var stdFloor: Double
    public var emaDecay: Double?
    public var advantageClip: Double
    public var entropyBonusWeight: Double

    public init(stdFloor: Double = 1e-6, emaDecay: Double? = 0.9, advantageClip: Double = 5.0, entropyBonusWeight: Double = 0.05) {
        self.stdFloor = stdFloor
        self.emaDecay = emaDecay
        self.advantageClip = advantageClip
        self.entropyBonusWeight = entropyBonusWeight
    }

    public func validate() throws(RLTrajectoryMathError) {
        guard stdFloor.isFinite, stdFloor >= RLVRGroupMath.minAllowedStdFloor else {
            throw .invalidHyperparameter("APEX stdFloor must be finite and >= 1e-12")
        }
        if let emaDecay, !emaDecay.isFinite || emaDecay <= 0.0 || emaDecay >= 1.0 {
            throw .invalidHyperparameter("APEX emaDecay must be finite and in (0, 1)")
        }
        guard advantageClip.isFinite, advantageClip > 0.0 else {
            throw .invalidHyperparameter("APEX advantageClip must be finite and > 0")
        }
        guard entropyBonusWeight.isFinite, entropyBonusWeight >= 0.0 else {
            throw .invalidHyperparameter("APEX entropyBonusWeight must be finite and >= 0")
        }
    }
}

public struct APEXCurriculumState: Sendable, Equatable, Codable {
    public var stepCount: Int
    public var emaMeanReward: Double
    public var emaVariance: Double

    public init(stepCount: Int = 0, emaMeanReward: Double = 0.0, emaVariance: Double = 0.0) {
        self.stepCount = max(0, stepCount)
        self.emaMeanReward = emaMeanReward
        self.emaVariance = emaVariance
    }

    public mutating func update(
        batchMean: Double,
        batchVariance: Double,
        decay: Double?
    ) throws(RLTrajectoryMathError) {
        guard batchMean.isFinite else { throw .nonFiniteInput("batchMean") }
        guard batchVariance.isFinite, batchVariance >= 0.0 else {
            throw .invalidHyperparameter("batchVariance must be finite and >= 0")
        }
        if let decay {
            guard decay.isFinite, decay > 0.0, decay < 1.0 else {
                throw .invalidHyperparameter("emaDecay must be finite and in (0, 1)")
            }
        }
        if let decay, stepCount > 0 {
            guard emaMeanReward.isFinite, emaVariance.isFinite, emaVariance >= 0.0 else { throw .nonFiniteInput("curriculumEMA") }
            emaMeanReward = decay * emaMeanReward + (1.0 - decay) * batchMean
            emaVariance = decay * emaVariance + (1.0 - decay) * batchVariance
        } else {
            emaMeanReward = batchMean
            emaVariance = batchVariance
        }
        stepCount += 1
    }
}

public struct APEXStepResult: Sendable, Equatable, Codable {
    public let advantages: [Double]
    public let effectiveRewards: [Double]
    public let groupMean: Double
    public let groupStd: Double
    public let skippedZeroVariance: Bool
    public let nextState: APEXCurriculumState
}

public enum APEXAdvantageCore {
    public static func computeAdvantages(
        rewards: [Double],
        entropies: [Double] = [],
        state: APEXCurriculumState = .init(),
        config: APEXConfig = .init()
    ) throws(RLTrajectoryMathError) -> APEXStepResult {
        try config.validate()
        guard !rewards.isEmpty else {
            throw .emptyInput("rewards")
        }
        try RLVRGroupMath.validateFinite(rewards, field: "rewards")
        var effective = rewards
        if !entropies.isEmpty {
            guard entropies.count == rewards.count else {
                throw .dimensionMismatch(expected: "\(rewards.count)", actual: "\(entropies.count)")
            }
            try RLVRGroupMath.validateFinite(entropies, field: "entropies")
            for index in effective.indices {
                effective[index] += config.entropyBonusWeight * entropies[index]
            }
        }
        let norm = try RLVRGroupMath.normalizeTwoPassDouble(effective, stdFloor: config.stdFloor)
        var clipped = Array(repeating: 0.0, count: norm.normalized.count)
        for index in norm.normalized.indices {
            clipped[index] = min(config.advantageClip, max(-config.advantageClip, norm.normalized[index]))
        }
        var nextState = state
        try nextState.update(batchMean: norm.mean, batchVariance: norm.variance, decay: config.emaDecay)
        return APEXStepResult(
            advantages: clipped,
            effectiveRewards: effective,
            groupMean: norm.mean,
            groupStd: norm.std,
            skippedZeroVariance: norm.skipped,
            nextState: nextState
        )
    }

    public static func computeMultiCriterionAdvantages(
        channelRows: [[RLVRRewardChannel]],
        config: APEXConfig = .init()
    ) throws(RLTrajectoryMathError) -> [Float] {
        try config.validate()
        let built = try RLVRGroupMath.buildGDPOArrays(channelRows: channelRows)
        return RLVRAdvantageMath.gdpo(
            channelMatrix: built.matrix,
            weights: built.weights,
            eps: Float(max(config.stdFloor, RLVRGroupMath.minAllowedStdFloor))
        )
    }
}

public struct CGSConfig: Sendable, Equatable, Codable {
    public var targetPassRate: Double
    public var minPassRate: Double
    public var maxPassRate: Double
    public var stdFloor: Double
    public var emaDecay: Double?

    public init(targetPassRate: Double = 0.5, minPassRate: Double = 0.05, maxPassRate: Double = 0.95, stdFloor: Double = 1e-6, emaDecay: Double? = 0.9) {
        self.targetPassRate = targetPassRate
        self.minPassRate = minPassRate
        self.maxPassRate = maxPassRate
        self.stdFloor = stdFloor
        self.emaDecay = emaDecay
    }

    public func validate() throws(RLTrajectoryMathError) {
        guard targetPassRate.isFinite, targetPassRate > 0.0, targetPassRate < 1.0 else {
            throw .invalidHyperparameter("CGS targetPassRate must be finite and in (0, 1)")
        }
        guard minPassRate.isFinite, maxPassRate.isFinite, minPassRate >= 0.0, maxPassRate <= 1.0, minPassRate <= maxPassRate else {
            throw .invalidHyperparameter("CGS passRate bounds must satisfy 0 <= min <= max <= 1")
        }
        guard stdFloor.isFinite, stdFloor >= RLVRGroupMath.minAllowedStdFloor else {
            throw .invalidHyperparameter("CGS stdFloor must be finite and >= 1e-12")
        }
        if let emaDecay, !emaDecay.isFinite || emaDecay <= 0.0 || emaDecay >= 1.0 {
            throw .invalidHyperparameter("CGS emaDecay must be finite and in (0, 1)")
        }
    }
}

public struct CGSGroupSummary: Sendable, Equatable, Codable {
    public let groupId: String
    public let rewards: [Double]
    public let passedCount: Int
    public let passRate: Double
    public let variance: Double
    public let informativeScore: Double
    public let selected: Bool
    public let normalizedAdvantages: [Double]
}

public enum CGSSelectionCore {
    public static func scoreGroup(
        groupId: String,
        rewards: [Double],
        passFlags: [Bool],
        config: CGSConfig = .init()
    ) throws(RLTrajectoryMathError) -> CGSGroupSummary {
        try config.validate()
        guard !rewards.isEmpty else { throw .emptyInput("rewards") }
        guard passFlags.count == rewards.count else {
            throw .dimensionMismatch(expected: "\(rewards.count)", actual: "\(passFlags.count)")
        }
        var passedCount = 0
        for flag in passFlags where flag { passedCount += 1 }
        let passRate = Double(passedCount) / Double(passFlags.count)
        let norm = try RLVRGroupMath.normalizeTwoPassDouble(rewards, stdFloor: config.stdFloor)
        let informativeScore: Double
        if !norm.skipped {
            let proximity = max(0.0, 1.0 - abs(passRate - config.targetPassRate))
            informativeScore = proximity * (4.0 * passRate * (1.0 - passRate))
        } else {
            informativeScore = 0.0
        }
        let selected = !norm.skipped && passRate >= config.minPassRate && passRate <= config.maxPassRate
        return CGSGroupSummary(
            groupId: groupId,
            rewards: rewards,
            passedCount: passedCount,
            passRate: passRate,
            variance: norm.variance,
            informativeScore: informativeScore,
            selected: selected,
            normalizedAdvantages: norm.normalized
        )
    }

    public static func selectActiveGroups(
        groups: [(id: String, rewards: [Double], passFlags: [Bool])],
        config: CGSConfig = .init(),
        maxSelected: Int? = nil
    ) throws(RLTrajectoryMathError) -> [CGSGroupSummary] {
        try config.validate()
        if let maxSelected, maxSelected < 0 {
            throw .invalidHyperparameter("maxSelected must be >= 0")
        }
        var selected: [CGSGroupSummary] = []
        for group in groups {
            let summary = try scoreGroup(groupId: group.id, rewards: group.rewards, passFlags: group.passFlags, config: config)
            if summary.selected { selected.append(summary) }
        }
        selected.sort { lhs, rhs in
            lhs.informativeScore == rhs.informativeScore
                ? lhs.groupId < rhs.groupId
                : lhs.informativeScore > rhs.informativeScore
        }
        if let maxSelected, selected.count > maxSelected {
            return Array(selected.prefix(maxSelected))
        }
        return selected
    }

    public static func updateDifficultyEMA(
        currentEMA: Double,
        stepCount: Int,
        observedPassRate: Double,
        decay: Double?
    ) throws(RLTrajectoryMathError) -> (ema: Double, nextStepCount: Int) {
        guard stepCount >= 0 else {
            throw .invalidHyperparameter("stepCount must be >= 0")
        }
        guard observedPassRate.isFinite, observedPassRate >= 0.0, observedPassRate <= 1.0 else {
            throw .invalidHyperparameter("observedPassRate must be finite and in [0, 1]")
        }
        var state = APEXCurriculumState(stepCount: stepCount, emaMeanReward: currentEMA, emaVariance: 0.0)
        try state.update(batchMean: observedPassRate, batchVariance: 0.0, decay: decay)
        return (state.emaMeanReward, state.stepCount)
    }
}

public struct FORGEConfig: Sendable, Equatable, Codable {
    public var stdFloor: Double
    public var lengthPenaltyWeight: Double
    public var targetLength: Int
    public var minCriterionWeight: Double

    public init(stdFloor: Double = 1e-6, lengthPenaltyWeight: Double = 0.0, targetLength: Int = 512, minCriterionWeight: Double = 0.0) {
        self.stdFloor = stdFloor
        self.lengthPenaltyWeight = lengthPenaltyWeight
        self.targetLength = targetLength
        self.minCriterionWeight = minCriterionWeight
    }

    public func validate() throws(RLTrajectoryMathError) {
        guard stdFloor.isFinite, stdFloor >= RLVRGroupMath.minAllowedStdFloor else {
            throw .invalidHyperparameter("FORGE stdFloor must be finite and >= 1e-12")
        }
        guard lengthPenaltyWeight.isFinite, lengthPenaltyWeight >= 0.0 else {
            throw .invalidHyperparameter("FORGE lengthPenaltyWeight must be finite and >= 0")
        }
        guard targetLength >= 1 else {
            throw .invalidHyperparameter("FORGE targetLength must be >= 1")
        }
        guard minCriterionWeight.isFinite, minCriterionWeight >= 0.0 else {
            throw .invalidHyperparameter("FORGE minCriterionWeight must be finite and >= 0")
        }
    }
}

public struct FORGEBatchResult: Sendable, Equatable, Codable {
    public let advantages: [Float]
    public let doubleAdvantages: [Double]
    public let scalarRewards: [Double]
    public let effectiveChannelWeights: [String: Float]
}

public enum FORGERewardCore {
    public static func combineAndNormalize(
        channelRows: [[RLVRRewardChannel]],
        lengths: [Int] = [],
        config: FORGEConfig = .init()
    ) throws(RLTrajectoryMathError) -> FORGEBatchResult {
        try config.validate()
        let built = try RLVRGroupMath.buildGDPOArrays(
            channelRows: channelRows,
            minCriterionWeight: config.minCriterionWeight
        )
        let groupSize = channelRows.count
        if !lengths.isEmpty {
            guard lengths.count == groupSize else {
                throw .dimensionMismatch(expected: "\(groupSize)", actual: "\(lengths.count)")
            }
            for length in lengths where length < 0 {
                throw .invalidHyperparameter("rollout length must be >= 0")
            }
        }
        var scalarRewards = Array(repeating: 0.0, count: groupSize)
        var weightMap: [String: Float] = [:]
        for chIndex in built.names.indices {
            let weight = built.weights[chIndex]
            weightMap[built.names[chIndex]] = weight
            guard weight > 0 else { continue }
            for rolloutIndex in 0 ..< groupSize {
                scalarRewards[rolloutIndex] += Double(weight) * Double(built.matrix[chIndex][rolloutIndex])
            }
        }
        if config.lengthPenaltyWeight > 0.0 && !lengths.isEmpty {
            for index in 0 ..< groupSize {
                let overage = max(0.0, Double(lengths[index] - config.targetLength) / Double(config.targetLength))
                scalarRewards[index] -= config.lengthPenaltyWeight * overage
            }
        }
        let gdpoAdv = RLVRAdvantageMath.gdpo(
            channelMatrix: built.matrix,
            weights: built.weights,
            eps: Float(max(config.stdFloor, RLVRGroupMath.minAllowedStdFloor))
        )
        let doubleNorm = try RLVRGroupMath.normalizeTwoPassDouble(scalarRewards, stdFloor: config.stdFloor)
        return FORGEBatchResult(
            advantages: gdpoAdv,
            doubleAdvantages: doubleNorm.normalized,
            scalarRewards: scalarRewards,
            effectiveChannelWeights: weightMap
        )
    }
}
