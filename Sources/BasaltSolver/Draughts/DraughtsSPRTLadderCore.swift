import Foundation

public enum DraughtsSPRTError: Error, Sendable, Equatable, CustomStringConvertible {
    case invalidAlpha(Double)
    case invalidBeta(Double)
    case invalidEloBounds(elo0: Double, elo1: Double)
    case negativeCount(label: String, value: Int)
    case countOverflow
    case invalidPentanomialLength(Int)
    case invalidLadderConfig(String)
    case invalidBallot(String)

    public var description: String {
        switch self {
        case .invalidAlpha(let a): "SPRT alpha must be finite within (0, 0.5), got \(a)"
        case .invalidBeta(let b): "SPRT beta must be finite within (0, 0.5), got \(b)"
        case .invalidEloBounds(let e0, let e1): "SPRT Elo bounds require finite -4000 <= elo0 < elo1 <= 4000, got [\(e0), \(e1)]"
        case .negativeCount(let label, let val): "SPRT count '\(label)' cannot be negative, got \(val)"
        case .countOverflow: "SPRT sample count overflowed Int"
        case .invalidPentanomialLength(let count): "Pentanomial counts require exactly 5 buckets, got \(count)"
        case .invalidLadderConfig(let detail): "Invalid SPRT ladder config: \(detail)"
        case .invalidBallot(let detail): "Invalid opening ballot pair: \(detail)"
        }
    }
}

public enum DraughtsSPRTDecision: String, Sendable, Codable, Equatable {
    case acceptH1 = "accept_h1"
    case acceptH0 = "accept_h0"
    case `continue` = "continue"

    public var sprtStatus: SPRTStatus {
        switch self {
        case .acceptH1: .acceptedH1
        case .acceptH0: .rejectedH0
        case .continue: .continueRunning
        }
    }
}

public enum DraughtsSPRTTier: String, Sendable, Codable, CaseIterable, Equatable, Hashable {
    case tier1Smoke = "tier1_smoke"
    case tier2Standard = "tier2_standard"
    case tier3Promotion = "tier3_promotion"

    public static func parse(_ raw: String) -> DraughtsSPRTTier? {
        switch raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
        case "tier1", "tier1_smoke", "smoke": .tier1Smoke
        case "tier2", "tier2_standard", "standard": .tier2Standard
        case "tier3", "tier3_promotion", "promotion": .tier3Promotion
        default: nil
        }
    }
}

public struct DraughtsSPRTBoundsConfig: Sendable, Codable, Equatable {
    public static let maxAbsElo = 4_000.0
    public let elo0: Double
    public let elo1: Double
    public let alpha: Double
    public let beta: Double
    public let usePentanomial: Bool

    public init(elo0: Double = 0.0, elo1: Double = 10.0, alpha: Double = 0.05, beta: Double = 0.05, usePentanomial: Bool = true) {
        self.elo0 = elo0
        self.elo1 = elo1
        self.alpha = alpha
        self.beta = beta
        self.usePentanomial = usePentanomial
    }

    public func validate() throws(DraughtsSPRTError) {
        guard alpha.isFinite, alpha > 0.0, alpha < 0.5 else { throw .invalidAlpha(alpha) }
        guard beta.isFinite, beta > 0.0, beta < 0.5 else { throw .invalidBeta(beta) }
        guard elo0.isFinite, elo1.isFinite, elo0 < elo1, abs(elo0) <= Self.maxAbsElo, abs(elo1) <= Self.maxAbsElo else {
            throw .invalidEloBounds(elo0: elo0, elo1: elo1)
        }
    }

    public func toSPRTConfig() throws(DraughtsSPRTError) -> SPRTConfig {
        try validate()
        return SPRTConfig(elo0: elo0, elo1: elo1, alpha: alpha, beta: beta, usePentanomial: usePentanomial)
    }
}

public struct DraughtsPentanomialCounts: Sendable, Codable, Equatable {
    public let ww: Int
    public let wd: Int
    public let ddOrWL: Int
    public let ld: Int
    public let ll: Int

    enum CodingKeys: String, CodingKey { case ww, wd, ld, ll; case ddOrWL = "dd_or_wl" }

    public init(ww: Int, wd: Int, ddOrWL: Int, ld: Int, ll: Int) {
        self.ww = ww; self.wd = wd; self.ddOrWL = ddOrWL; self.ld = ld; self.ll = ll
    }

    public init(ascendingBuckets buckets: [Int]) throws(DraughtsSPRTError) {
        guard buckets.count == 5 else { throw .invalidPentanomialLength(buckets.count) }
        self.init(ww: buckets[4], wd: buckets[3], ddOrWL: buckets[2], ld: buckets[1], ll: buckets[0])
    }

    public init(descendingBuckets buckets: [Int]) throws(DraughtsSPRTError) {
        guard buckets.count == 5 else { throw .invalidPentanomialLength(buckets.count) }
        self.init(ww: buckets[0], wd: buckets[1], ddOrWL: buckets[2], ld: buckets[3], ll: buckets[4])
    }

    public var ascendingBuckets: [Int] { [ll, ld, ddOrWL, wd, ww] }

    public func checkedTotalPairs() throws(DraughtsSPRTError) -> Int {
        var total = 0
        for (label, value) in [("ll", ll), ("ld", ld), ("dd_or_wl", ddOrWL), ("wd", wd), ("ww", ww)] {
            guard value >= 0 else { throw .negativeCount(label: label, value: value) }
            let (next, overflow) = total.addingReportingOverflow(value)
            guard !overflow else { throw .countOverflow }
            total = next
        }
        return total
    }
}

public struct DraughtsSPRTResult: Sendable, Codable, Equatable {
    public let sampleCount: Int
    public let totalGames: Int
    public let score: Double
    public let variance: Double
    public let llr: Double
    public let lowerBound: Double
    public let upperBound: Double
    public let decision: DraughtsSPRTDecision
    public let eloDelta: Double
    public let eloError95: Double
    public let s0: Double
    public let s1: Double
    public let degenerateVariance: Bool

    enum CodingKeys: String, CodingKey {
        case score, variance, llr, decision, s0, s1
        case sampleCount = "sample_count"; case totalGames = "total_games"
        case lowerBound = "lower_bound"; case upperBound = "upper_bound"
        case eloDelta = "elo_delta"; case eloError95 = "elo_error_95"
        case degenerateVariance = "degenerate_variance"
    }

    public func toSPRTResult() -> SPRTResult {
        SPRTResult(llr: llr, lowerBound: lowerBound, upperBound: upperBound, status: decision.sprtStatus, eloDelta: eloDelta, eloError95: eloError95)
    }
}

public struct DraughtsOpeningBallotPair: Sendable, Codable, Equatable {
    public let ballotId: String
    public let initialPDN: String
    public let game1CandidateWhite: Bool
    public let game2CandidateWhite: Bool
    public let game1ResultForCandidate: MatchGameResult
    public let game2ResultForCandidate: MatchGameResult

    enum CodingKeys: String, CodingKey {
        case ballotId = "ballot_id"; case initialPDN = "initial_pdn"
        case game1CandidateWhite = "game1_candidate_white"; case game2CandidateWhite = "game2_candidate_white"
        case game1ResultForCandidate = "game1_result_for_candidate"; case game2ResultForCandidate = "game2_result_for_candidate"
    }

    public init(
        ballotId: String,
        initialPDN: String,
        game1CandidateWhite: Bool,
        game2CandidateWhite: Bool,
        game1ResultForCandidate: MatchGameResult,
        game2ResultForCandidate: MatchGameResult
    ) {
        self.ballotId = ballotId; self.initialPDN = initialPDN
        self.game1CandidateWhite = game1CandidateWhite; self.game2CandidateWhite = game2CandidateWhite
        self.game1ResultForCandidate = game1ResultForCandidate; self.game2ResultForCandidate = game2ResultForCandidate
    }

    public var pentanomialBucket: Int { game1ResultForCandidate.rawValue + game2ResultForCandidate.rawValue }
}

public struct DraughtsBallotFairnessReport: Sendable, Codable, Equatable {
    public let pairCount: Int
    public let candidateWhiteGames: Int
    public let candidateBlackGames: Int
    public let unbalancedBallotIds: [String]
    public let duplicateBallotIds: [String]
    public let isFair: Bool

    enum CodingKeys: String, CodingKey {
        case pairCount = "pair_count"; case candidateWhiteGames = "candidate_white_games"
        case candidateBlackGames = "candidate_black_games"; case unbalancedBallotIds = "unbalanced_ballot_ids"
        case duplicateBallotIds = "duplicate_ballot_ids"; case isFair = "is_fair"
    }
}

public struct DraughtsSPRTStageSpec: Sendable, Codable, Equatable {
    public let tier: DraughtsSPRTTier
    public let bounds: DraughtsSPRTBoundsConfig
    public let minGames: Int
    public let maxGames: Int
    public let requireColorSwapFairness: Bool

    enum CodingKeys: String, CodingKey {
        case tier, bounds; case minGames = "min_games"; case maxGames = "max_games"
        case requireColorSwapFairness = "require_color_swap_fairness"
    }

    public init(tier: DraughtsSPRTTier, bounds: DraughtsSPRTBoundsConfig, minGames: Int, maxGames: Int, requireColorSwapFairness: Bool = true) {
        self.tier = tier; self.bounds = bounds; self.minGames = minGames
        self.maxGames = maxGames; self.requireColorSwapFairness = requireColorSwapFairness
    }

    public func validate() throws(DraughtsSPRTError) {
        try bounds.validate()
        guard minGames >= 2, maxGames >= minGames else {
            throw .invalidLadderConfig("Stage \(tier.rawValue) requires 2 <= minGames <= maxGames")
        }
        if bounds.usePentanomial {
            guard minGames % 2 == 0, maxGames % 2 == 0 else {
                throw .invalidLadderConfig("Pentanomial stage \(tier.rawValue) requires even minGames/maxGames")
            }
        }
    }
}

public struct DraughtsSPRTLadderConfig: Sendable, Codable, Equatable {
    public let stages: [DraughtsSPRTStageSpec]

    public init(stages: [DraughtsSPRTStageSpec]) { self.stages = stages }

    public static let defaultThreeTier = DraughtsSPRTLadderConfig(stages: [
        DraughtsSPRTStageSpec(tier: .tier1Smoke, bounds: DraughtsSPRTBoundsConfig(elo0: 0, elo1: 25, alpha: 0.05, beta: 0.05), minGames: 40, maxGames: 400),
        DraughtsSPRTStageSpec(tier: .tier2Standard, bounds: DraughtsSPRTBoundsConfig(elo0: 0, elo1: 10, alpha: 0.05, beta: 0.05), minGames: 100, maxGames: 2_000),
        DraughtsSPRTStageSpec(tier: .tier3Promotion, bounds: DraughtsSPRTBoundsConfig(elo0: 0, elo1: 5, alpha: 0.01, beta: 0.05), minGames: 200, maxGames: 10_000),
    ])

    public func stage(for tier: DraughtsSPRTTier) -> DraughtsSPRTStageSpec? { stages.first { $0.tier == tier } }

    public func validate() throws(DraughtsSPRTError) {
        guard stages.count == 3 else { throw .invalidLadderConfig("SPRT ladder must define exactly 3 stages") }
        var seen: Set<DraughtsSPRTTier> = []
        for stage in stages {
            try stage.validate()
            guard seen.insert(stage.tier).inserted else {
                throw .invalidLadderConfig("Duplicate SPRT stage tier '\(stage.tier.rawValue)'")
            }
        }
    }
}

public enum DraughtsSPRTStageOutcome: Sendable, Codable, Equatable {
    case trinomial(wins: Int, draws: Int, losses: Int)
    case pentanomial(DraughtsPentanomialCounts)
    case ballotPairs([DraughtsOpeningBallotPair])
}

public struct DraughtsSPRTStageInput: Sendable, Codable, Equatable {
    public let tier: DraughtsSPRTTier
    public let outcome: DraughtsSPRTStageOutcome

    public init(tier: DraughtsSPRTTier, outcome: DraughtsSPRTStageOutcome) {
        self.tier = tier; self.outcome = outcome
    }
}

public struct DraughtsSPRTStageEvaluation: Sendable, Codable, Equatable {
    public let tier: DraughtsSPRTTier
    public let result: DraughtsSPRTResult
    public let fairness: DraughtsBallotFairnessReport?
    public let reachedMaxGames: Bool
    public let blockedReason: String?
    public let decision: DraughtsSPRTDecision

    enum CodingKeys: String, CodingKey {
        case tier, result, fairness, decision
        case reachedMaxGames = "reached_max_games"; case blockedReason = "blocked_reason"
    }
}

public struct DraughtsSPRTLadderEvaluation: Sendable, Codable, Equatable {
    public let stages: [DraughtsSPRTStageEvaluation]
    public let activeTier: DraughtsSPRTTier
    public let decision: DraughtsSPRTDecision
    public let promoted: Bool

    enum CodingKeys: String, CodingKey { case stages, decision, promoted; case activeTier = "active_tier" }
}

private struct SPRTMetricsInput {
    let sampleCount: Int
    let totalGames: Int
    let score: Double
    let variance: Double
    let bounds: (lower: Double, upper: Double)
    let s0: Double
    let s1: Double
}

public enum DraughtsSPRTLadder: Sendable {
    private static let minVarianceFloor = 1e-12

    public static func logisticScore(eloDelta: Double) -> Double { SPRTCalculator.logisticScore(eloDelta: eloDelta) }
    public static func eloFromScore(_ score: Double) -> Double { SPRTCalculator.eloFromScore(score) }

    public static func waldBounds(alpha: Double, beta: Double) throws(DraughtsSPRTError) -> (lower: Double, upper: Double) {
        guard alpha.isFinite, alpha > 0.0, alpha < 0.5 else { throw .invalidAlpha(alpha) }
        guard beta.isFinite, beta > 0.0, beta < 0.5 else { throw .invalidBeta(beta) }
        return (log(beta) - log1p(-alpha), log1p(-beta) - log(alpha))
    }

    public static func evaluateTrinomial(
        wins: Int,
        draws: Int,
        losses: Int,
        config: DraughtsSPRTBoundsConfig = DraughtsSPRTBoundsConfig()
    ) throws(DraughtsSPRTError) -> DraughtsSPRTResult {
        try config.validate()
        let total = try checkedTrinomialTotal(wins: wins, draws: draws, losses: losses)
        let bounds = try waldBounds(alpha: config.alpha, beta: config.beta)
        let s0 = logisticScore(eloDelta: config.elo0)
        let s1 = logisticScore(eloDelta: config.elo1)
        guard total > 0 else { return emptyResult(totalGames: 0, bounds: bounds, s0: s0, s1: s1) }
        let n = Double(total)
        let w = Double(wins) / n
        let d = Double(draws) / n
        let l = Double(losses) / n
        let score = w + 0.5 * d
        let variance = w * (1.0 - score) * (1.0 - score) + d * (0.5 - score) * (0.5 - score) + l * score * score
        return finalizeResult(SPRTMetricsInput(
            sampleCount: total, totalGames: total, score: score, variance: variance, bounds: bounds, s0: s0, s1: s1
        ))
    }

    public static func evaluatePentanomial(
        _ counts: DraughtsPentanomialCounts,
        config: DraughtsSPRTBoundsConfig = DraughtsSPRTBoundsConfig()
    ) throws(DraughtsSPRTError) -> DraughtsSPRTResult {
        try config.validate()
        let pairs = try counts.checkedTotalPairs()
        let (totalGames, overflow) = pairs.multipliedReportingOverflow(by: 2)
        guard !overflow else { throw .countOverflow }
        let bounds = try waldBounds(alpha: config.alpha, beta: config.beta)
        let s0 = logisticScore(eloDelta: config.elo0)
        let s1 = logisticScore(eloDelta: config.elo1)
        guard pairs > 0 else { return emptyResult(totalGames: 0, bounds: bounds, s0: s0, s1: s1) }
        let ordered = counts.ascendingBuckets
        let values = [0.0, 0.25, 0.5, 0.75, 1.0]
        let n = Double(pairs)
        var score = 0.0
        for idx in 0 ..< 5 { score += (Double(ordered[idx]) / n) * values[idx] }
        var variance = 0.0
        for idx in 0 ..< 5 {
            let delta = values[idx] - score
            variance += (Double(ordered[idx]) / n) * delta * delta
        }
        return finalizeResult(SPRTMetricsInput(
            sampleCount: pairs, totalGames: totalGames, score: score, variance: variance, bounds: bounds, s0: s0, s1: s1
        ))
    }
}

extension DraughtsSPRTLadder {
    public static func validateBallotFairness(_ pairs: [DraughtsOpeningBallotPair]) throws(DraughtsSPRTError) -> DraughtsBallotFairnessReport {
        var seen: Set<String> = []
        var duplicates: [String] = []
        var unbalanced: [String] = []
        var whiteGames = 0
        var blackGames = 0
        for pair in pairs {
            let id = pair.ballotId.trimmingCharacters(in: .whitespacesAndNewlines)
            let pdn = pair.initialPDN.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !id.isEmpty, !pdn.isEmpty else { throw .invalidBallot("Ballot pair requires non-empty ballot_id and initial_pdn") }
            if !seen.insert(id).inserted { duplicates.append(id) }
            if pair.game1CandidateWhite { whiteGames += 1 } else { blackGames += 1 }
            if pair.game2CandidateWhite { whiteGames += 1 } else { blackGames += 1 }
            if pair.game1CandidateWhite == pair.game2CandidateWhite { unbalanced.append(id) }
        }
        let isFair = !pairs.isEmpty && duplicates.isEmpty && unbalanced.isEmpty && whiteGames == blackGames
        return DraughtsBallotFairnessReport(
            pairCount: pairs.count, candidateWhiteGames: whiteGames, candidateBlackGames: blackGames,
            unbalancedBallotIds: unbalanced, duplicateBallotIds: duplicates, isFair: isFair
        )
    }

    public static func evaluatePairs(
        _ pairs: [DraughtsOpeningBallotPair],
        config: DraughtsSPRTBoundsConfig = DraughtsSPRTBoundsConfig()
    ) throws(DraughtsSPRTError) -> (result: DraughtsSPRTResult, fairness: DraughtsBallotFairnessReport) {
        let fairness = try validateBallotFairness(pairs)
        var buckets = [0, 0, 0, 0, 0]
        for pair in pairs { buckets[max(0, min(4, pair.pentanomialBucket))] += 1 }
        return (try evaluatePentanomial(try DraughtsPentanomialCounts(ascendingBuckets: buckets), config: config), fairness)
    }

    public static func evaluateLadder(
        inputs: [DraughtsSPRTStageInput],
        config: DraughtsSPRTLadderConfig = .defaultThreeTier
    ) throws(DraughtsSPRTError) -> DraughtsSPRTLadderEvaluation {
        try config.validate()
        var byTier: [DraughtsSPRTTier: DraughtsSPRTStageOutcome] = [:]
        for item in inputs {
            guard byTier[item.tier] == nil else {
                throw .invalidLadderConfig("duplicate input for tier '\(item.tier.rawValue)'")
            }
            byTier[item.tier] = item.outcome
        }
        var stageReports: [DraughtsSPRTStageEvaluation] = []
        var activeTier = config.stages[0].tier
        for spec in config.stages {
            activeTier = spec.tier
            guard let outcome = byTier[spec.tier] else {
                stageReports.append(try pendingStageEvaluation(spec: spec))
                return DraughtsSPRTLadderEvaluation(stages: stageReports, activeTier: activeTier, decision: .continue, promoted: false)
            }
            let report = try evaluateStage(spec: spec, outcome: outcome)
            stageReports.append(report)
            if report.decision == .acceptH0 {
                return DraughtsSPRTLadderEvaluation(stages: stageReports, activeTier: activeTier, decision: .acceptH0, promoted: false)
            }
            if report.decision != .acceptH1 {
                return DraughtsSPRTLadderEvaluation(stages: stageReports, activeTier: activeTier, decision: .continue, promoted: false)
            }
        }
        return DraughtsSPRTLadderEvaluation(stages: stageReports, activeTier: activeTier, decision: .acceptH1, promoted: true)
    }
}

extension DraughtsSPRTLadder {
    private static func pendingStageEvaluation(spec: DraughtsSPRTStageSpec) throws(DraughtsSPRTError) -> DraughtsSPRTStageEvaluation {
        let bounds = try waldBounds(alpha: spec.bounds.alpha, beta: spec.bounds.beta)
        let pending = emptyResult(totalGames: 0, bounds: bounds, s0: logisticScore(eloDelta: spec.bounds.elo0), s1: logisticScore(eloDelta: spec.bounds.elo1))
        return DraughtsSPRTStageEvaluation(
            tier: spec.tier, result: pending, fairness: nil, reachedMaxGames: false, blockedReason: "missing_stage_data", decision: .continue
        )
    }

    private static func evaluateStage(
        spec: DraughtsSPRTStageSpec,
        outcome: DraughtsSPRTStageOutcome
    ) throws(DraughtsSPRTError) -> DraughtsSPRTStageEvaluation {
        let result: DraughtsSPRTResult
        let fairness: DraughtsBallotFairnessReport?
        switch outcome {
        case .trinomial(let wins, let draws, let losses):
            result = try evaluateTrinomial(wins: wins, draws: draws, losses: losses, config: spec.bounds)
            fairness = nil
        case .pentanomial(let counts):
            result = try evaluatePentanomial(counts, config: spec.bounds)
            fairness = nil
        case .ballotPairs(let pairs):
            let evaluated = try evaluatePairs(pairs, config: spec.bounds)
            result = evaluated.result
            fairness = evaluated.fairness
        }
        var decision = result.decision
        var blockedReason: String?
        if spec.requireColorSwapFairness {
            if let fairness {
                if !fairness.isFair {
                    blockedReason = "unfair_color_swap_ballots"
                    if decision == .acceptH1 { decision = .continue }
                }
            } else {
                blockedReason = "missing_color_swap_fairness"
                if decision == .acceptH1 { decision = .continue }
            }
        }
        if result.totalGames < spec.minGames, decision != .continue {
            blockedReason = blockedReason ?? "below_min_games"
            decision = .continue
        }
        return DraughtsSPRTStageEvaluation(
            tier: spec.tier, result: result, fairness: fairness,
            reachedMaxGames: result.totalGames >= spec.maxGames, blockedReason: blockedReason, decision: decision
        )
    }

    private static func checkedTrinomialTotal(wins: Int, draws: Int, losses: Int) throws(DraughtsSPRTError) -> Int {
        guard wins >= 0 else { throw .negativeCount(label: "wins", value: wins) }
        guard draws >= 0 else { throw .negativeCount(label: "draws", value: draws) }
        guard losses >= 0 else { throw .negativeCount(label: "losses", value: losses) }
        let (wd, ov1) = wins.addingReportingOverflow(draws)
        guard !ov1 else { throw .countOverflow }
        let (total, ov2) = wd.addingReportingOverflow(losses)
        guard !ov2 else { throw .countOverflow }
        return total
    }

    private static func emptyResult(
        totalGames: Int,
        bounds: (lower: Double, upper: Double),
        s0: Double,
        s1: Double
    ) -> DraughtsSPRTResult {
        DraughtsSPRTResult(
            sampleCount: 0, totalGames: totalGames, score: 0.5, variance: 0.0, llr: 0.0,
            lowerBound: bounds.lower, upperBound: bounds.upper, decision: .continue,
            eloDelta: 0.0, eloError95: 0.0, s0: s0, s1: s1, degenerateVariance: true
        )
    }

    private static func finalizeResult(_ input: SPRTMetricsInput) -> DraughtsSPRTResult {
        let clampedScore = min(1.0, max(0.0, input.score))
        let elo = eloFromScore(clampedScore)
        guard input.variance.isFinite, input.variance > minVarianceFloor else {
            return DraughtsSPRTResult(
                sampleCount: input.sampleCount, totalGames: input.totalGames, score: clampedScore, variance: 0.0,
                llr: 0.0, lowerBound: input.bounds.lower, upperBound: input.bounds.upper, decision: .continue,
                eloDelta: elo.isFinite ? elo : 0.0, eloError95: 0.0, s0: input.s0, s1: input.s1, degenerateVariance: true
            )
        }
        let n = Double(input.sampleCount)
        let rawLLR = n * ((clampedScore - input.s0) * (clampedScore - input.s0) - (clampedScore - input.s1) * (clampedScore - input.s1))
            / (2.0 * input.variance)
        let llr = rawLLR.isFinite ? rawLLR : 0.0
        let stdErr = sqrt(input.variance / n)
        let halfWidth = 0.5 * (eloFromScore(min(1.0 - 1e-6, clampedScore + 1.96 * stdErr)) - eloFromScore(max(1e-6, clampedScore - 1.96 * stdErr)))
        return DraughtsSPRTResult(
            sampleCount: input.sampleCount, totalGames: input.totalGames, score: clampedScore, variance: input.variance,
            llr: llr, lowerBound: input.bounds.lower, upperBound: input.bounds.upper,
            decision: classifyDecision(llr: rawLLR, bounds: input.bounds),
            eloDelta: elo.isFinite ? elo : 0.0, eloError95: halfWidth.isFinite ? halfWidth : 0.0,
            s0: input.s0, s1: input.s1, degenerateVariance: false
        )
    }

    private static func classifyDecision(llr: Double, bounds: (lower: Double, upper: Double)) -> DraughtsSPRTDecision {
        guard llr.isFinite else { return .continue }
        if llr >= bounds.upper { return .acceptH1 }
        if llr <= bounds.lower { return .acceptH0 }
        return .continue
    }
}
