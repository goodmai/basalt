import Foundation

public struct ComposeOperationalGuardSpec: Sendable, Codable, Equatable {
    public static let validModes: Set<String> = [
        "fleet_rsi",
        "mass",
        "agent0",
        "rrsi",
        "dream_rsd",
    ]

    public var mode: String
    public var predecessorPrefixGate: Bool?
    public var noiseBandSigma: Double?
    public var maxFeedbackBudget: Double?
    public var regularizationWeight: Double?
    public var externalVaultRequired: Bool?
    public var maxConcurrentLeases: Int?

    public init(
        mode: String = "dream_rsd",
        predecessorPrefixGate: Bool? = nil,
        noiseBandSigma: Double? = nil,
        maxFeedbackBudget: Double? = nil,
        regularizationWeight: Double? = nil,
        externalVaultRequired: Bool? = nil
    ) {
        self.mode = mode
        self.predecessorPrefixGate = predecessorPrefixGate
        self.noiseBandSigma = noiseBandSigma
        self.maxFeedbackBudget = maxFeedbackBudget
        self.regularizationWeight = regularizationWeight
        self.externalVaultRequired = externalVaultRequired
        self.maxConcurrentLeases = nil
    }

    enum CodingKeys: String, CodingKey {
        case mode
        case predecessorPrefixGate = "predecessor_prefix_gate"
        case noiseBandSigma = "noise_band_sigma"
        case maxFeedbackBudget = "max_feedback_budget"
        case regularizationWeight = "regularization_weight"
        case externalVaultRequired = "external_vault_required"
        case maxConcurrentLeases = "max_concurrent_leases"
    }

    public var issues: [ComposeSpec.Issue] {
        var out: [ComposeSpec.Issue] = []
        if !Self.validModes.contains(mode) {
            out.append(ComposeSpec.Issue("operational_guard.mode", "must be fleet_rsi, mass, agent0, rrsi or dream_rsd"))
        }
        if let issue = Self.validateFinite(noiseBandSigma, path: "operational_guard.noise_band_sigma", strictPositive: false) {
            out.append(issue)
        }
        if let issue = Self.validateFinite(maxFeedbackBudget, path: "operational_guard.max_feedback_budget", strictPositive: true) {
            out.append(issue)
        }
        if let issue = Self.validateFinite(regularizationWeight, path: "operational_guard.regularization_weight", strictPositive: false) {
            out.append(issue)
        }
        if let leases = maxConcurrentLeases, leases < 1 {
            out.append(ComposeSpec.Issue("operational_guard.max_concurrent_leases", "must be >= 1"))
        }
        return out
    }

    private static func validateFinite(_ value: Double?, path: String, strictPositive: Bool) -> ComposeSpec.Issue? {
        guard let value else { return nil }
        let isValid = strictPositive ? (value.isFinite && value > 0) : (value.isFinite && value >= 0)
        guard !isValid else { return nil }
        return ComposeSpec.Issue(path, strictPositive ? "must be a finite number > 0" : "must be a finite number >= 0")
    }
}

public enum FleetPrefixRejectReason: String, Sendable, Codable, Equatable {
    case invalidInput = "invalid_input"
    case regressionAgainstPredecessor = "regression_against_predecessor"
    case noImprovement = "no_improvement"
}

public enum FleetPrefixDecision: Sendable, Codable, Equatable {
    case commit(delta: Double)
    case reverifyInPlace(delta: Double)
    case reject(delta: Double, reason: FleetPrefixRejectReason)

    public var delta: Double {
        switch self {
        case .commit(let delta), .reverifyInPlace(let delta), .reject(let delta, _): delta
        }
    }

    public var shouldCommit: Bool {
        if case .commit = self { return true }
        return false
    }

    public var requiresPairedVerification: Bool {
        if case .reverifyInPlace = self { return true }
        return false
    }
}

public struct FleetPrefixCandidate: Sendable, Codable, Equatable {
    public let candidateID: String
    public let score: Double
    public let latencyMS: Double
    public let passedCorrectness: Bool

    public init(candidateID: String, score: Double, latencyMS: Double, passedCorrectness: Bool) {
        (self.candidateID, self.score, self.latencyMS, self.passedCorrectness) = (
            candidateID, score, latencyMS, passedCorrectness
        )
    }
}

public struct MASSOutcomeEntry: Sendable, Codable, Equatable {
    public var trajectoryHash: String
    public var succeeded: Bool
    public var hierarchyDepth: Int
    public var pairwiseWins: Int
    public var round: Int

    public init(
        trajectoryHash: String,
        succeeded: Bool,
        hierarchyDepth: Int = 1,
        pairwiseWins: Int = 0,
        round: Int = 0
    ) {
        self.trajectoryHash = trajectoryHash
        self.succeeded = succeeded
        self.hierarchyDepth = max(0, hierarchyDepth)
        self.pairwiseWins = max(0, pairwiseWins)
        self.round = max(0, round)
    }
}

public enum Agent0CurriculumDirective: String, Sendable, Codable, Equatable {
    case increaseDifficulty = "increase_difficulty"
    case holdProductiveZone = "hold_productive_zone"
    case decreaseDifficulty = "decrease_difficulty"
    case rejectInvalid = "reject_invalid"
}

public struct Agent0CurriculumAction: Sendable, Codable, Equatable {
    public let directive: Agent0CurriculumDirective
    public let nextDifficulty: Double
    public let uncertaintyReward: Double
    public let trustRegionScale: Double
    public let keepForExecutorTraining: Bool

    public init(
        directive: Agent0CurriculumDirective,
        nextDifficulty: Double,
        uncertaintyReward: Double,
        trustRegionScale: Double,
        keepForExecutorTraining: Bool
    ) {
        self.directive = directive
        self.nextDifficulty = nextDifficulty
        self.uncertaintyReward = uncertaintyReward
        self.trustRegionScale = trustRegionScale
        self.keepForExecutorTraining = keepForExecutorTraining
    }
}

public enum RRSIRejectReason: String, Sendable, Codable, Equatable {
    case invalidInput = "invalid_input"
    case qualityRegression = "quality_regression"
    case stagnation = "stagnation"
    case regularizationPenaltyExceeded = "regularization_penalty_exceeded"
}

public enum RRSIDecision: Sendable, Codable, Equatable {
    case accept(regularizedScore: Double)
    case rollbackAndSwitch(regularizedScore: Double, reason: RRSIRejectReason)

    public var regularizedScore: Double {
        switch self {
        case .accept(let score), .rollbackAndSwitch(let score, _): score
        }
    }

    public var shouldAccept: Bool {
        if case .accept = self { return true }
        return false
    }
}

public enum RSDAbortReason: String, Sendable, Codable, Equatable {
    case invalidInput = "invalid_input"
    case missingExternalVault = "missing_external_vault"
    case feedbackBudgetBreached = "feedback_budget_breached"
    case vaultMissingAndBudgetBreached = "vault_missing_and_budget_breached"
}

public enum RSDGuardVerdict: Sendable, Codable, Equatable {
    case allow(totalGain: Double, remainingBudget: Double)
    case hardAbort(totalGain: Double, remainingBudget: Double, reason: RSDAbortReason)

    public var shouldHaltLoop: Bool {
        if case .hardAbort = self { return true }
        return false
    }

    public var totalGain: Double {
        switch self {
        case .allow(let totalGain, _), .hardAbort(let totalGain, _, _): totalGain
        }
    }

    public var remainingBudget: Double {
        switch self {
        case .allow(_, let remainingBudget), .hardAbort(_, let remainingBudget, _): remainingBudget
        }
    }
}

public enum ComposeOperationalGuardCore: Sendable {
    public static let agent0TargetPassRate: Double = 0.5
    public static let agent0ProductiveZone: ClosedRange<Double> = 0.3 ... 0.7
    public static let agent0DifficultyStepGain: Double = 0.25
    public static let defaultSilentCollapsePatience: Int = 3

    public static func evaluateFleetRSIPrefixGate(
        candidatePrefixScore: Double,
        predecessorScore: Double,
        noiseBand: Double
    ) -> FleetPrefixDecision {
        guard candidatePrefixScore.isFinite, predecessorScore.isFinite, noiseBand.isFinite, noiseBand >= 0 else {
            return .reject(delta: 0, reason: .invalidInput)
        }
        let delta = candidatePrefixScore - predecessorScore
        guard delta.isFinite else { return .reject(delta: 0, reason: .invalidInput) }
        if delta > noiseBand { return .commit(delta: delta) }
        if delta < -noiseBand { return .reject(delta: delta, reason: .regressionAgainstPredecessor) }
        if noiseBand > 0 { return .reverifyInPlace(delta: delta) }
        return .reject(delta: 0, reason: .noImprovement)
    }

    public static func pushMASSOutcomeBuffer(
        entries: [MASSOutcomeEntry],
        maxEntries: Int,
        newEntry: MASSOutcomeEntry
    ) -> [MASSOutcomeEntry] {
        guard maxEntries > 0 else { return [] }
        var deduplicated: [String: MASSOutcomeEntry] = [:]
        deduplicated.reserveCapacity(entries.count + 1)
        for entry in entries { mergeOutcomeEntry(entry, into: &deduplicated) }
        mergeOutcomeEntry(newEntry, into: &deduplicated)
        return Array(deduplicated.values.sorted(by: isHigherPriority(_:than:)).prefix(maxEntries))
    }

    public static func planAgent0SymbioticStep(
        challengerDifficulty: Double,
        executorPassRate: Double
    ) -> Agent0CurriculumAction {
        guard challengerDifficulty.isFinite, challengerDifficulty >= 0,
              executorPassRate.isFinite, (0.0 ... 1.0).contains(executorPassRate)
        else {
            return Agent0CurriculumAction(
                directive: .rejectInvalid, nextDifficulty: 0,
                uncertaintyReward: 0, trustRegionScale: 1.0, keepForExecutorTraining: false
            )
        }
        let deviation = executorPassRate - agent0TargetPassRate
        let uncertaintyReward = max(0.0, 1.0 - 2.0 * abs(deviation))
        let trustRegionScale = 1.0 + 0.5 * uncertaintyReward
        if agent0ProductiveZone.contains(executorPassRate) {
            return Agent0CurriculumAction(
                directive: .holdProductiveZone, nextDifficulty: challengerDifficulty,
                uncertaintyReward: uncertaintyReward, trustRegionScale: trustRegionScale, keepForExecutorTraining: true
            )
        }
        let rawNext = challengerDifficulty + agent0DifficultyStepGain * deviation
        let nextDifficulty = challengerDifficulty <= 1.0 ? min(1.0, max(0.0, rawNext)) : max(0.0, rawNext)
        let directive: Agent0CurriculumDirective = deviation > 0 ? .increaseDifficulty : .decreaseDifficulty
        return Agent0CurriculumAction(
            directive: directive, nextDifficulty: nextDifficulty,
            uncertaintyReward: uncertaintyReward, trustRegionScale: trustRegionScale, keepForExecutorTraining: false
        )
    }

    public static func evaluateRRSIRollbackAndSwitch(
        deltaQuality: Double,
        complexityPenalty: Double,
        driftPenalty: Double,
        lambda: Double
    ) -> RRSIDecision {
        guard deltaQuality.isFinite, complexityPenalty.isFinite, driftPenalty.isFinite, lambda.isFinite,
              complexityPenalty >= 0, driftPenalty >= 0, lambda >= 0
        else {
            return .rollbackAndSwitch(regularizedScore: 0, reason: .invalidInput)
        }
        let penalty = lambda * (complexityPenalty + driftPenalty)
        let regularizedScore = deltaQuality - penalty
        guard penalty.isFinite, regularizedScore.isFinite else {
            return .rollbackAndSwitch(regularizedScore: 0, reason: .invalidInput)
        }
        if deltaQuality < 0 { return .rollbackAndSwitch(regularizedScore: regularizedScore, reason: .qualityRegression) }
        if deltaQuality == 0 { return .rollbackAndSwitch(regularizedScore: regularizedScore, reason: .stagnation) }
        if regularizedScore > 0 { return .accept(regularizedScore: regularizedScore) }
        return .rollbackAndSwitch(regularizedScore: regularizedScore, reason: .regularizationPenaltyExceeded)
    }

    public static func evaluateRSDBudgetGuard(
        gainData: Double,
        gainEval: Double,
        gainCoupling: Double,
        budgetCeiling: Double,
        externalVaultVerified: Bool
    ) -> RSDGuardVerdict {
        guard gainData.isFinite, gainEval.isFinite, gainCoupling.isFinite, budgetCeiling.isFinite,
              gainData >= 0, gainEval >= 0, gainCoupling >= 0, budgetCeiling > 0
        else {
            return .hardAbort(totalGain: 0, remainingBudget: 0, reason: .invalidInput)
        }
        let totalGain = gainData + gainEval + gainCoupling
        let remainingBudget = budgetCeiling - totalGain
        guard totalGain.isFinite, remainingBudget.isFinite else {
            return .hardAbort(totalGain: 0, remainingBudget: 0, reason: .invalidInput)
        }
        let budgetBreached = totalGain >= budgetCeiling
        if !externalVaultVerified && budgetBreached {
            return .hardAbort(totalGain: totalGain, remainingBudget: remainingBudget, reason: .vaultMissingAndBudgetBreached)
        }
        if !externalVaultVerified {
            return .hardAbort(totalGain: totalGain, remainingBudget: remainingBudget, reason: .missingExternalVault)
        }
        if budgetBreached {
            return .hardAbort(totalGain: totalGain, remainingBudget: remainingBudget, reason: .feedbackBudgetBreached)
        }
        return .allow(totalGain: totalGain, remainingBudget: remainingBudget)
    }
}

extension ComposeOperationalGuardCore {
    public static func evaluateFleetRSIPrefixChain(
        trunkBaseline: FleetPrefixCandidate,
        speculativeChain: [FleetPrefixCandidate],
        noiseBand: Double,
        pairedReverify: (Int) -> (predecessor: FleetPrefixCandidate, candidate: FleetPrefixCandidate)
    ) -> [String] {
        guard trunkBaseline.passedCorrectness, trunkBaseline.score.isFinite,
              trunkBaseline.latencyMS.isFinite, noiseBand.isFinite, noiseBand >= 0
        else {
            return []
        }
        var committed: [String] = []
        var previous = trunkBaseline
        for (index, candidate) in speculativeChain.enumerated() {
            guard let accepted = resolveChainStep(
                previous: previous,
                candidate: candidate,
                noiseBand: noiseBand,
                reverify: { pairedReverify(index) }
            ) else {
                break
            }
            committed.append(candidate.candidateID)
            previous = accepted
        }
        return committed
    }

    public static func detectRSDSilentCollapse(
        internalScores: [Double],
        externalScores: [Double],
        patienceRounds: Int = defaultSilentCollapsePatience
    ) -> Bool {
        guard patienceRounds >= 1, internalScores.count > patienceRounds, externalScores.count > patienceRounds else {
            return false
        }
        let rValues = Array(internalScores.suffix(patienceRounds + 1))
        let pValues = Array(externalScores.suffix(patienceRounds + 1))
        guard rValues.allSatisfy(\.isFinite), pValues.allSatisfy(\.isFinite) else { return true }
        for idx in 1 ..< rValues.count {
            if !(rValues[idx] > rValues[idx - 1]) || !(pValues[idx] <= pValues[idx - 1]) { return false }
        }
        return true
    }

    private static func resolveChainStep(
        previous: FleetPrefixCandidate,
        candidate: FleetPrefixCandidate,
        noiseBand: Double,
        reverify: () -> (predecessor: FleetPrefixCandidate, candidate: FleetPrefixCandidate)
    ) -> FleetPrefixCandidate? {
        guard candidate.passedCorrectness, candidate.latencyMS.isFinite else { return nil }
        switch evaluateFleetRSIPrefixGate(
            candidatePrefixScore: candidate.score,
            predecessorScore: previous.score,
            noiseBand: noiseBand
        ) {
        case .commit:
            return candidate.latencyMS <= previous.latencyMS ? candidate : nil
        case .reverifyInPlace:
            let paired = reverify()
            guard paired.candidate.passedCorrectness,
                  paired.predecessor.score.isFinite, paired.candidate.score.isFinite,
                  paired.predecessor.latencyMS.isFinite, paired.candidate.latencyMS.isFinite,
                  paired.candidate.score > paired.predecessor.score,
                  paired.candidate.latencyMS <= paired.predecessor.latencyMS
            else {
                return nil
            }
            return paired.candidate
        case .reject:
            return nil
        }
    }

    private static func mergeOutcomeEntry(_ entry: MASSOutcomeEntry, into map: inout [String: MASSOutcomeEntry]) {
        let key = entry.trajectoryHash.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !key.isEmpty else { return }
        var normalized = entry
        normalized.trajectoryHash = key
        if let existing = map[key], !isHigherPriority(normalized, than: existing) { return }
        map[key] = normalized
    }

    private static func isHigherPriority(_ lhs: MASSOutcomeEntry, than rhs: MASSOutcomeEntry) -> Bool {
        if lhs.succeeded != rhs.succeeded { return lhs.succeeded }
        if lhs.pairwiseWins != rhs.pairwiseWins { return lhs.pairwiseWins > rhs.pairwiseWins }
        if lhs.round != rhs.round { return lhs.round > rhs.round }
        if lhs.hierarchyDepth != rhs.hierarchyDepth { return lhs.hierarchyDepth > rhs.hierarchyDepth }
        return lhs.trajectoryHash < rhs.trajectoryHash
    }
}
