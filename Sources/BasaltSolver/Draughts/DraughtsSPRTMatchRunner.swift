import BasaltEnvs
import Foundation

public struct DraughtsPlayerSpec: Sendable {
    public let name: String
    public let searchConfig: DraughtsSearchConfig
    public let nnue: DraughtsNNUE?
    public let book: DraughtsOpeningBook?
    public let bitbase: DraughtsEndgameBitbase?
    public let nnueSHA256: String?

    public init(
        name: String,
        searchConfig: DraughtsSearchConfig = DraughtsSearchConfig(),
        nnue: DraughtsNNUE? = nil,
        book: DraughtsOpeningBook? = nil,
        bitbase: DraughtsEndgameBitbase? = nil,
        nnueSHA256: String? = nil
    ) {
        self.name = name
        self.searchConfig = searchConfig
        self.nnue = nnue
        self.book = book
        self.bitbase = bitbase
        self.nnueSHA256 = nnueSHA256
    }
}

public struct DraughtsSPRTMatchConfig: Sendable, Equatable {
    public var variant: DraughtsBoardVariant
    public var tier: DraughtsSPRTTier
    public var bounds: DraughtsSPRTBoundsConfig
    public var minPairs: Int
    public var maxPairs: Int
    public var maxPlies: Int
    public var ballotPlies: Int
    public var seed: UInt64
    public var earlyStop: Bool
    public var targetElo: Double?

    public init(
        variant: DraughtsBoardVariant = .draughts100,
        tier: DraughtsSPRTTier = .tier1Smoke,
        maxPairs: Int = 10,
        seed: UInt64 = 2026
    ) {
        let base = DraughtsSPRTLadderConfig.defaultThreeTier.stage(for: tier)?.bounds ?? DraughtsSPRTBoundsConfig()
        self.variant = variant
        self.tier = tier
        self.bounds = DraughtsSPRTBoundsConfig(
            elo0: base.elo0, elo1: base.elo1, alpha: base.alpha, beta: base.beta, usePentanomial: true
        )
        let stageMinPairs = max(1, (DraughtsSPRTLadderConfig.defaultThreeTier.stage(for: tier)?.minGames ?? 40) / 2)
        self.minPairs = max(1, min(maxPairs, stageMinPairs))
        self.maxPairs = maxPairs
        self.maxPlies = 160
        self.ballotPlies = 3
        self.seed = seed
        self.earlyStop = true
        self.targetElo = nil
    }

    public func validate() throws(DraughtsSPRTError) {
        try bounds.validate()
        guard bounds.usePentanomial else {
            throw .invalidLadderConfig("DraughtsSPRTMatchConfig requires usePentanomial = true")
        }
        guard maxPairs >= 1, maxPairs <= Int.max / 2 else {
            throw .invalidLadderConfig("maxPairs must be between 1 and Int.max / 2")
        }
        guard minPairs >= 0, minPairs <= maxPairs else {
            throw .invalidLadderConfig("minPairs must be within 0...maxPairs")
        }
        guard maxPlies >= 1 else {
            throw .invalidLadderConfig("maxPlies must be at least 1")
        }
        guard (0 ... 16).contains(ballotPlies) else {
            throw .invalidLadderConfig("ballotPlies must be within 0...16")
        }
        if let targetElo {
            guard targetElo.isFinite, abs(targetElo) <= DraughtsSPRTBoundsConfig.maxAbsElo else {
                throw .invalidLadderConfig("targetElo must be finite within ±\(DraughtsSPRTBoundsConfig.maxAbsElo)")
            }
        }
    }
}

public struct DraughtsSPRTTierSummary: Sendable, Codable, Equatable {
    public let tier: DraughtsSPRTTier
    public let result: DraughtsSPRTResult
}

public struct DraughtsSPRTMatchReport: Sendable, Codable, Equatable {
    public let variant: DraughtsBoardVariant
    public let tier: DraughtsSPRTTier
    public let seed: UInt64
    public let bounds: DraughtsSPRTBoundsConfig
    public let candidateName: String
    public let baselineName: String
    public let candidateSHA256: String?
    public let baselineSHA256: String?
    public let pairsPlayed: Int
    public let maxPairs: Int
    public let stoppedEarly: Bool
    public let pentanomial: DraughtsPentanomialCounts
    public let sprt: DraughtsSPRTResult
    public let eloLower95: Double
    public let targetElo: Double?
    public let meetsTargetElo: Bool?
    public let fairness: DraughtsBallotFairnessReport
    public let tierEvaluations: [DraughtsSPRTTierSummary]
    public let pairs: [DraughtsOpeningBallotPair]

    enum CodingKeys: String, CodingKey {
        case variant, tier, seed, bounds, pentanomial, sprt, fairness, pairs
        case candidateName = "candidate_name"
        case baselineName = "baseline_name"
        case candidateSHA256 = "candidate_sha256"
        case baselineSHA256 = "baseline_sha256"
        case pairsPlayed = "pairs_played"
        case maxPairs = "max_pairs"
        case stoppedEarly = "stopped_early"
        case eloLower95 = "elo_lower_95"
        case targetElo = "target_elo"
        case meetsTargetElo = "meets_target_elo"
        case tierEvaluations = "tier_evaluations"
    }

    public func encodeEvidenceJSON() throws(DraughtsSPRTError) -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        encoder.nonConformingFloatEncodingStrategy = .convertToString(
            positiveInfinity: "inf", negativeInfinity: "-inf", nan: "nan"
        )
        do {
            return try encoder.encode(self)
        } catch {
            throw .invalidLadderConfig("Failed to encode SPRT evidence JSON: \(error.localizedDescription)")
        }
    }
}

private protocol DraughtsMatchBoard: DraughtsSearchBoard {
    init()
    var firstPlayerToMove: Bool { get }
    var pdn: String { get }
    var matchRepetitionHash: UInt64 { get }
    func matchSearch(
        config: DraughtsSearchConfig,
        options: DraughtsBookBitbaseOptions,
        table: inout DraughtsTranspositionTable
    ) -> DraughtsSearchResult
}

extension Draughts100: DraughtsMatchBoard {
    var matchRepetitionHash: UInt64 { DraughtsDeepSearch.repetitionHash(for: self) }

    func matchSearch(
        config: DraughtsSearchConfig,
        options: DraughtsBookBitbaseOptions,
        table: inout DraughtsTranspositionTable
    ) -> DraughtsSearchResult {
        DraughtsDeepSearch.searchWithBookAndBitbase(self, config: config, options: options, table: &table)
    }
}

extension Checkers: DraughtsMatchBoard {
    var matchRepetitionHash: UInt64 { DraughtsDeepSearch.repetitionHash(for: self) }

    func matchSearch(
        config: DraughtsSearchConfig,
        options: DraughtsBookBitbaseOptions,
        table: inout DraughtsTranspositionTable
    ) -> DraughtsSearchResult {
        DraughtsDeepSearch.searchWithBookAndBitbase(self, config: config, options: options, table: &table)
    }
}

private struct MatchBallot<Board: DraughtsMatchBoard> {
    let id: String
    let start: Board
    let initialPDN: String
    let historyHashes: [UInt64]
    let turnPly: Int
    let bookSeed: UInt64
}

private struct MatchPlaybackContext {
    let candidate: DraughtsPlayerSpec
    let baseline: DraughtsPlayerSpec
    let maxPlies: Int
}

public enum DraughtsSPRTMatchRunner {
    public static func run(
        config: DraughtsSPRTMatchConfig,
        candidate: DraughtsPlayerSpec,
        baseline: DraughtsPlayerSpec
    ) throws(DraughtsSPRTError) -> DraughtsSPRTMatchReport {
        try config.validate()
        try validateBitbase(candidate.bitbase, variant: config.variant, label: "candidate")
        try validateBitbase(baseline.bitbase, variant: config.variant, label: "baseline")
        let context = MatchPlaybackContext(candidate: candidate, baseline: baseline, maxPlies: config.maxPlies)
        if config.variant == .draughts100 {
            let ballots = DraughtsMatchBallotBuilder.draughts100(count: config.maxPairs, maxPlies: config.ballotPlies, seed: config.seed)
            return try runWithPairPlayer(
                config: config, candidateName: candidate.name, baselineName: baseline.name,
                candidateSHA256: candidate.nnueSHA256, baselineSHA256: baseline.nnueSHA256
            ) { idx in
                playPair(ballot: ballots[idx], context: context)
            }
        }
        let ballots = DraughtsMatchBallotBuilder.checkers(count: config.maxPairs, maxPlies: config.ballotPlies, seed: config.seed)
        return try runWithPairPlayer(
            config: config, candidateName: candidate.name, baselineName: baseline.name,
            candidateSHA256: candidate.nnueSHA256, baselineSHA256: baseline.nnueSHA256
        ) { idx in
            playPair(ballot: ballots[idx], context: context)
        }
    }

    package static func runWithPairPlayer(
        config: DraughtsSPRTMatchConfig,
        candidateName: String,
        baselineName: String,
        candidateSHA256: String? = nil,
        baselineSHA256: String? = nil,
        playPair: (Int) throws(DraughtsSPRTError) -> DraughtsOpeningBallotPair
    ) throws(DraughtsSPRTError) -> DraughtsSPRTMatchReport {
        try config.validate()
        var pairs: [DraughtsOpeningBallotPair] = []
        pairs.reserveCapacity(config.maxPairs)
        var buckets = [0, 0, 0, 0, 0]
        var stoppedEarly = false
        var activeSPRT = try DraughtsSPRTLadder.evaluatePentanomial(
            try DraughtsPentanomialCounts(ascendingBuckets: buckets), config: config.bounds
        )
        for index in 0 ..< config.maxPairs {
            let pair = try playPair(index)
            pairs.append(pair)
            guard (0 ... 4).contains(pair.pentanomialBucket) else {
                throw .invalidBallot("Bucket out of range: \(pair.pentanomialBucket)")
            }
            buckets[pair.pentanomialBucket] += 1
            let counts = try DraughtsPentanomialCounts(ascendingBuckets: buckets)
            activeSPRT = try DraughtsSPRTLadder.evaluatePentanomial(counts, config: config.bounds)
            if config.earlyStop, pairs.count >= config.minPairs,
               activeSPRT.decision == .acceptH1 || activeSPRT.decision == .acceptH0 {
                stoppedEarly = true
                break
            }
        }
        let finalCounts = try DraughtsPentanomialCounts(ascendingBuckets: buckets)
        let fairness = try DraughtsSPRTLadder.validateBallotFairness(pairs)
        if !fairness.isFair {
            let reason = "unbalanced=\(fairness.unbalancedBallotIds.count), duplicate=\(fairness.duplicateBallotIds.count)"
            throw .invalidBallot("Unfair ballot pair set: \(reason)")
        }
        let tiers = try evaluateAllTiers(finalCounts)
        let meetsTarget = evaluateTargetElo(config: config, sprt: activeSPRT, pairsPlayed: pairs.count)
        return DraughtsSPRTMatchReport(
            variant: config.variant, tier: config.tier, seed: config.seed, bounds: config.bounds,
            candidateName: candidateName, baselineName: baselineName,
            candidateSHA256: candidateSHA256, baselineSHA256: baselineSHA256,
            pairsPlayed: pairs.count, maxPairs: config.maxPairs, stoppedEarly: stoppedEarly,
            pentanomial: finalCounts, sprt: activeSPRT, eloLower95: activeSPRT.eloDelta - activeSPRT.eloError95,
            targetElo: config.targetElo, meetsTargetElo: meetsTarget,
            fairness: fairness, tierEvaluations: tiers, pairs: pairs
        )
    }

    private static func evaluateTargetElo(
        config: DraughtsSPRTMatchConfig,
        sprt: DraughtsSPRTResult,
        pairsPlayed: Int
    ) -> Bool? {
        guard let target = config.targetElo else { return nil }
        return pairsPlayed >= config.minPairs && sprt.decision == .acceptH1 && sprt.eloDelta >= target
    }

    private static func evaluateAllTiers(_ counts: DraughtsPentanomialCounts) throws(DraughtsSPRTError) -> [DraughtsSPRTTierSummary] {
        var summaries: [DraughtsSPRTTierSummary] = []
        summaries.reserveCapacity(DraughtsSPRTTier.allCases.count)
        for tier in DraughtsSPRTTier.allCases {
            let base = DraughtsSPRTLadderConfig.defaultThreeTier.stage(for: tier)?.bounds ?? DraughtsSPRTBoundsConfig()
            let bounds = DraughtsSPRTBoundsConfig(
                elo0: base.elo0, elo1: base.elo1, alpha: base.alpha, beta: base.beta, usePentanomial: true
            )
            summaries.append(DraughtsSPRTTierSummary(tier: tier, result: try DraughtsSPRTLadder.evaluatePentanomial(counts, config: bounds)))
        }
        return summaries
    }

    private static func validateBitbase(
        _ bitbase: DraughtsEndgameBitbase?,
        variant: DraughtsBoardVariant,
        label: String
    ) throws(DraughtsSPRTError) {
        if let bitbase, bitbase.variant != variant {
            throw .invalidLadderConfig("\(label) bitbase variant \(bitbase.variant.rawValue) != \(variant.rawValue)")
        }
    }
}

extension DraughtsSPRTMatchRunner {
    private static func playPair<Board: DraughtsMatchBoard>(
        ballot: MatchBallot<Board>,
        context: MatchPlaybackContext
    ) -> DraughtsOpeningBallotPair {
        let g1 = playSingle(ballot: ballot, candidateWhite: true, context: context)
        let g2 = playSingle(ballot: ballot, candidateWhite: false, context: context)
        return DraughtsOpeningBallotPair(
            ballotId: ballot.id, initialPDN: ballot.initialPDN,
            game1CandidateWhite: true, game2CandidateWhite: false,
            game1ResultForCandidate: g1, game2ResultForCandidate: g2
        )
    }

    private static func playSingle<Board: DraughtsMatchBoard>(
        ballot: MatchBallot<Board>,
        candidateWhite: Bool,
        context: MatchPlaybackContext
    ) -> MatchGameResult {
        var pos = ballot.start
        var candidateTable = DraughtsTranspositionTable()
        var baselineTable = DraughtsTranspositionTable()
        var hashes = ballot.historyHashes
        var turnPly = ballot.turnPly
        var steps = 0
        let maxSteps = max(context.maxPlies * 4, 4)
        var forfeitedByCandidate: Bool?
        while pos.outcome == .ongoing, turnPly < context.maxPlies, steps < maxSteps {
            let candidateTurn = pos.firstPlayerToMove == candidateWhite
            let side = candidateTurn ? context.candidate : context.baseline
            let options = DraughtsBookBitbaseOptions(
                ply: turnPly, historyHashes: hashes, book: side.book,
                bitbase: side.bitbase, seed: ballot.bookSeed, nnue: side.nnue
            )
            let search = candidateTurn
                ? pos.matchSearch(config: side.searchConfig, options: options, table: &candidateTable)
                : pos.matchSearch(config: side.searchConfig, options: options, table: &baselineTable)
            guard let action = search.bestAction, let step = try? pos.step(action) else {
                forfeitedByCandidate = candidateTurn
                break
            }
            steps += 1
            if step.sideToMoveChanged {
                turnPly += 1
                hashes.append(pos.matchRepetitionHash)
            }
        }
        if let forfeitedByCandidate {
            return forfeitedByCandidate ? .loss : .win
        }
        guard pos.outcome == .sideToMoveLost else { return .draw }
        let firstWon = !pos.firstPlayerToMove
        return firstWon == candidateWhite ? .win : .loss
    }
}

private enum DraughtsMatchBallotBuilder {
    static func draughts100(count: Int, maxPlies: Int, seed: UInt64) -> [MatchBallot<Draughts100>] {
        var uniqueStarts: [(pos: Draughts100, hashes: [UInt64], ply: Int)] = []
        var seen: Set<Draughts100Key> = []
        if maxPlies == 0 {
            let root = Draughts100()
            uniqueStarts.append((root, [root.matchRepetitionHash], 0))
        } else {
            for line in DraughtsOpeningCatalog.draughts100Lines {
                if let built = replayBallot(start: Draughts100(), hops: line.moves, maxPlies: maxPlies),
                   seen.insert(built.pos.key).inserted {
                    uniqueStarts.append(built)
                }
            }
        }
        var rng = EnvRNG(seed: seed ^ 0xD100_5972_0000_0001)
        shuffle(&uniqueStarts, rng: &rng)
        var out: [MatchBallot<Draughts100>] = []
        out.reserveCapacity(count)
        for index in 0 ..< count {
            let picked = index < uniqueStarts.count
                ? uniqueStarts[index]
                : randomWalkBallot(start: Draughts100(), plies: maxPlies, seed: seed &+ UInt64(index) &* 0x9E37_79B9_7F4A_7C15)
            out.append(MatchBallot(
                id: "d100-\(index)", start: picked.pos, initialPDN: picked.pos.pdn,
                historyHashes: picked.hashes, turnPly: picked.ply, bookSeed: mixedSeed(seed: seed, index: index)
            ))
        }
        return out
    }

    static func checkers(count: Int, maxPlies: Int, seed: UInt64) -> [MatchBallot<Checkers>] {
        var pool: [(pos: Checkers, hashes: [UInt64], ply: Int)] = []
        if maxPlies == 0 {
            let root = Checkers()
            pool.append((root, [root.matchRepetitionHash], 0))
        } else {
            let standard = CheckersBallots.standard156()
            pool.reserveCapacity(standard.count)
            for ballot in standard {
                if let built = replayBallot(start: Checkers(), actions: ballot.actions, maxPlies: maxPlies) {
                    pool.append(built)
                }
            }
        }
        if pool.isEmpty {
            let root = Checkers()
            pool.append((root, [root.matchRepetitionHash], 0))
        }
        var rng = EnvRNG(seed: seed ^ 0xC8EC_5972_0000_0002)
        shuffle(&pool, rng: &rng)
        var out: [MatchBallot<Checkers>] = []
        out.reserveCapacity(count)
        for index in 0 ..< count {
            let picked: (pos: Checkers, hashes: [UInt64], ply: Int)
            if index < pool.count {
                let base = pool[index]
                picked = base.ply < maxPlies
                    ? extendRandomWalk(base: base, targetPlies: maxPlies, seed: seed &+ UInt64(index) &* 0x9E37_79B9_7F4A_7C15)
                    : base
            } else {
                picked = randomWalkBallot(start: Checkers(), plies: maxPlies, seed: seed &+ UInt64(index) &* 0x9E37_79B9_7F4A_7C15)
            }
            out.append(MatchBallot(
                id: "chk-\(index)", start: picked.pos, initialPDN: picked.pos.pdn,
                historyHashes: picked.hashes, turnPly: picked.ply, bookSeed: mixedSeed(seed: seed, index: index)
            ))
        }
        return out
    }

    private static func replayBallot(start: Draughts100, hops: [String], maxPlies: Int) -> (pos: Draughts100, hashes: [UInt64], ply: Int)? {
        var pos = start
        var hashes = [pos.matchRepetitionHash]
        var ply = 0
        for hop in hops where ply < maxPlies {
            guard pos.outcome == .ongoing, let act = try? pos.action(pdnHop: Substring(hop)), let step = try? pos.step(act) else { break }
            if step.sideToMoveChanged { ply += 1; hashes.append(pos.matchRepetitionHash) }
        }
        return pos.outcome == .ongoing ? (pos, hashes, ply) : nil
    }

    private static func replayBallot(start: Checkers, actions: [Int], maxPlies: Int) -> (pos: Checkers, hashes: [UInt64], ply: Int)? {
        var pos = start
        var hashes = [pos.matchRepetitionHash]
        var ply = 0
        for act in actions where ply < maxPlies {
            guard pos.outcome == .ongoing, pos.legalMask.contains(act), let step = try? pos.step(act) else { break }
            if step.sideToMoveChanged { ply += 1; hashes.append(pos.matchRepetitionHash) }
        }
        return pos.outcome == .ongoing ? (pos, hashes, ply) : nil
    }

    private static func randomWalkBallot<Board: DraughtsMatchBoard>(start: Board, plies: Int, seed: UInt64) -> (pos: Board, hashes: [UInt64], ply: Int) {
        let base = (start, [start.matchRepetitionHash], 0)
        var best = extendRandomWalk(base: base, targetPlies: plies, seed: seed)
        var bestAbsEval = abs(best.pos.staticEvaluate())
        if !best.pos.hasAnyCapture(), bestAbsEval <= 180 { return best }
        for attempt in 1 ..< 6 {
            let candidate = extendRandomWalk(base: base, targetPlies: plies, seed: seed &+ UInt64(attempt) &* 0xBF58_476D_1CE4_E5B9)
            let evalAbs = abs(candidate.pos.staticEvaluate())
            if !candidate.pos.hasAnyCapture(), evalAbs <= 180 { return candidate }
            if evalAbs < bestAbsEval {
                best = candidate
                bestAbsEval = evalAbs
            }
        }
        return best
    }

    private static func extendRandomWalk<Board: DraughtsMatchBoard>(
        base: (pos: Board, hashes: [UInt64], ply: Int),
        targetPlies: Int,
        seed: UInt64
    ) -> (pos: Board, hashes: [UInt64], ply: Int) {
        var pos = base.pos
        var hashes = base.hashes
        var ply = base.ply
        var rng = EnvRNG(seed: seed)
        while ply < targetPlies, pos.outcome == .ongoing, pos.legalMask.count > 0 {
            let rank = Int(rng.next() % UInt64(pos.legalMask.count))
            guard let act = pos.legalMask.action(atRank: rank) else { break }
            var candidate = pos
            guard let step = try? candidate.step(act), candidate.outcome == .ongoing else { break }
            pos = candidate
            if step.sideToMoveChanged { ply += 1; hashes.append(pos.matchRepetitionHash) }
        }
        return (pos, hashes, ply)
    }

    private static func shuffle<T>(_ items: inout [T], rng: inout EnvRNG) {
        guard items.count > 1 else { return }
        for i in stride(from: items.count - 1, through: 1, by: -1) {
            let j = Int(rng.next() % UInt64(i + 1))
            if i != j { items.swapAt(i, j) }
        }
    }

    private static func mixedSeed(seed: UInt64, index: Int) -> UInt64 {
        seed == 0 ? 0 : (seed &+ UInt64(index + 1) &* 0x9E37_79B9_7F4A_7C15)
    }
}
