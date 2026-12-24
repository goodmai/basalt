import Foundation

public struct STATurnSpan: Sendable, Equatable {
    public let start: Int
    public let length: Int
    public let weight: Double

    public init(start: Int, length: Int, weight: Double = 1.0) {
        self.start = start
        self.length = length
        self.weight = weight
    }
}

public struct STAScheduleConfig: Sendable, Equatable {
    public let totalSteps: Int
    public let fewStepCount: Int
    public let backgroundWeight: Double
    public let normalizeWeights: Bool

    public init(
        totalSteps: Int,
        fewStepCount: Int,
        backgroundWeight: Double = 0.0,
        normalizeWeights: Bool = false
    ) throws(DistillationMathError) {
        guard totalSteps >= 1 else {
            throw .invalidHyperparameter(name: "totalSteps", reason: "must be >= 1")
        }
        guard fewStepCount >= 1 else {
            throw .invalidHyperparameter(name: "fewStepCount", reason: "must be >= 1")
        }
        guard backgroundWeight.isFinite, backgroundWeight >= 0.0 else {
            throw .invalidHyperparameter(name: "backgroundWeight", reason: "must be finite and >= 0")
        }
        self.totalSteps = totalSteps
        self.fewStepCount = fewStepCount
        self.backgroundWeight = backgroundWeight
        self.normalizeWeights = normalizeWeights
    }
}

public enum STAScheduleCore: Sendable {
    public static func stageProgress(step: Int, config: STAScheduleConfig) throws(DistillationMathError) -> Double {
        guard step >= 0 else {
            throw .invalidHyperparameter(name: "step", reason: "must be >= 0")
        }
        let clamped = min(step, config.totalSteps)
        return Double(clamped) / Double(config.totalSteps)
    }

    public static func turnTokenWeights(
        sequenceLength: Int,
        turns: [STATurnSpan],
        config: STAScheduleConfig
    ) throws(DistillationMathError) -> [Double] {
        guard sequenceLength >= 0 else {
            throw .invalidHyperparameter(name: "sequenceLength", reason: "must be >= 0")
        }
        var weights = Array(repeating: config.backgroundWeight, count: sequenceLength)
        for index in turns.indices {
            let turn = turns[index]
            let end = try validatedSpanEnd(turn: turn, index: index, sequenceLength: sequenceLength)
            if turn.length == 0 {
                continue
            }
            for pos in turn.start ..< end {
                weights[pos] = turn.weight
            }
        }
        guard config.normalizeWeights, !weights.isEmpty else {
            return weights
        }
        var total = 0.0
        for value in weights {
            total += value
        }
        guard total.isFinite else {
            throw .nonFiniteLoss(context: "STA turn weight normalization")
        }
        if total == 0.0 {
            return weights
        }
        for pos in weights.indices {
            weights[pos] /= total
        }
        return weights
    }

    private static func validatedSpanEnd(
        turn: STATurnSpan,
        index: Int,
        sequenceLength: Int
    ) throws(DistillationMathError) -> Int {
        guard turn.start >= 0 else {
            throw .invalidHyperparameter(name: "turn.start", reason: "must be >= 0")
        }
        guard turn.length >= 0 else {
            throw .invalidHyperparameter(name: "turn.length", reason: "must be >= 0")
        }
        guard turn.weight.isFinite else {
            throw .nonFiniteInput(name: "turn.weight")
        }
        guard turn.weight >= 0.0 else {
            throw .negativeMaskWeight(index: index, value: turn.weight)
        }
        let (end, overflow) = turn.start.addingReportingOverflow(turn.length)
        guard !overflow, end <= sequenceLength else {
            throw .shapeMismatch(
                expected: "span within 0..<\(sequenceLength)",
                actual: "start=\(turn.start), length=\(turn.length)"
            )
        }
        return end
    }

    public static func fewStepAnchors(config: STAScheduleConfig) -> [Int] {
        let count = min(config.fewStepCount, config.totalSteps)
        let lastStep = config.totalSteps - 1
        if count <= 1 {
            return [lastStep]
        }
        var anchors: [Int] = []
        anchors.reserveCapacity(count)
        let denom = Double(count - 1)
        let span = Double(lastStep)
        for idx in 0 ..< count {
            if idx == count - 1 {
                anchors.append(lastStep)
            } else {
                let raw = (Double(idx) * span / denom).rounded(.down)
                let step = raw >= Double(Int.max) ? lastStep : min(max(Int(raw), 0), lastStep)
                anchors.append(step)
            }
        }
        return anchors
    }
}

public enum WitnessVerdict: String, Sendable, Equatable, Codable {
    case refuted
    case upheld
    case inconclusive
}

public struct WitnessCandidate: Sendable, Equatable, Codable {
    public let id: String
    public let claimScore: Double
    public let severity: Double
    public let isValid: Bool

    public init(id: String, claimScore: Double, severity: Double, isValid: Bool) {
        self.id = id
        self.claimScore = claimScore
        self.severity = severity
        self.isValid = isValid
    }
}

public struct WitnessPlayConfig: Sendable, Equatable, Codable {
    public let minSeverity: Double
    public let stdFloor: Double

    public init(minSeverity: Double = 0.5, stdFloor: Double = 1e-6) {
        self.minSeverity = minSeverity
        self.stdFloor = stdFloor
    }

    public func validate() throws(RLTrajectoryMathError) {
        guard minSeverity.isFinite, minSeverity >= 0.0 else {
            throw .invalidHyperparameter("WitnessPlay minSeverity must be finite and >= 0")
        }
        guard stdFloor.isFinite, stdFloor >= RLVRGroupMath.minAllowedStdFloor else {
            throw .invalidHyperparameter("WitnessPlay stdFloor must be finite and >= 1e-12")
        }
    }
}

public struct WitnessPlayOutcome: Sendable, Equatable, Codable {
    public let verdict: WitnessVerdict
    public let winningWitness: WitnessCandidate?
    public let validCandidateCount: Int
    public let candidateCount: Int
    public let maxClaimScore: Double?
}

public enum WitnessPlayCore: Sendable {
    public static func evaluate(
        candidates: [WitnessCandidate],
        config: WitnessPlayConfig = WitnessPlayConfig()
    ) throws(RLTrajectoryMathError) -> WitnessPlayOutcome {
        try config.validate()
        for candidate in candidates {
            guard candidate.claimScore.isFinite else {
                throw .nonFiniteInput("candidate.claimScore")
            }
            guard candidate.severity.isFinite else {
                throw .nonFiniteInput("candidate.severity")
            }
        }
        if candidates.isEmpty {
            return WitnessPlayOutcome(
                verdict: .inconclusive,
                winningWitness: nil,
                validCandidateCount: 0,
                candidateCount: 0,
                maxClaimScore: nil
            )
        }
        let selection = selectBestValidWitness(candidates)
        guard selection.validCount > 0, let winner = selection.best else {
            return WitnessPlayOutcome(
                verdict: .inconclusive,
                winningWitness: nil,
                validCandidateCount: 0,
                candidateCount: candidates.count,
                maxClaimScore: nil
            )
        }
        let refuted = winner.severity >= config.minSeverity
        return WitnessPlayOutcome(
            verdict: refuted ? .refuted : .upheld,
            winningWitness: refuted ? winner : nil,
            validCandidateCount: selection.validCount,
            candidateCount: candidates.count,
            maxClaimScore: selection.maxClaimScore
        )
    }

    private static func selectBestValidWitness(
        _ candidates: [WitnessCandidate]
    ) -> (validCount: Int, maxClaimScore: Double?, best: WitnessCandidate?) {
        var validCount = 0
        var maxClaimScore: Double?
        var best: WitnessCandidate?
        for candidate in candidates where candidate.isValid {
            validCount += 1
            maxClaimScore = maxClaimScore.map { max($0, candidate.claimScore) } ?? candidate.claimScore
            if let currentBest = best {
                if isBetterWitness(candidate, than: currentBest) {
                    best = candidate
                }
            } else {
                best = candidate
            }
        }
        return (validCount, maxClaimScore, best)
    }

    public static func groupRewards(
        _ rewards: [Double],
        config: WitnessPlayConfig = WitnessPlayConfig()
    ) throws(RLTrajectoryMathError) -> (normalized: [Double], mean: Double, variance: Double, std: Double, skipped: Bool) {
        try config.validate()
        return try RLVRGroupMath.normalizeTwoPassDouble(rewards, stdFloor: config.stdFloor)
    }

    private static func isBetterWitness(_ candidate: WitnessCandidate, than current: WitnessCandidate) -> Bool {
        if candidate.severity != current.severity {
            return candidate.severity > current.severity
        }
        return candidate.id < current.id
    }
}
