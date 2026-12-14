import BasaltEnvs
import Foundation

public struct BackgammonEquityEstimate: Sendable, Codable, Equatable {
    public let pWin: Double
    public let pGammon: Double
    public let pBackgammon: Double
    public let pLoseGammon: Double
    public let pLoseBackgammon: Double

    public init(
        pWin: Double,
        pGammon: Double = 0,
        pBackgammon: Double = 0,
        pLoseGammon: Double = 0,
        pLoseBackgammon: Double = 0
    ) {
        let clampedWin = Self.clampUnit(pWin)
        let clampedLose = 1.0 - clampedWin
        let g = min(clampedWin, Self.clampUnit(pGammon))
        let bg = min(g, Self.clampUnit(pBackgammon))
        let lg = min(clampedLose, Self.clampUnit(pLoseGammon))
        let lbg = min(lg, Self.clampUnit(pLoseBackgammon))
        self.pWin = clampedWin
        self.pGammon = g
        self.pBackgammon = bg
        self.pLoseGammon = lg
        self.pLoseBackgammon = lbg
    }

    public var cubelessEquity: Double {
        (2.0 * pWin - 1.0) + (pGammon - pLoseGammon) + (pBackgammon - pLoseBackgammon)
    }

    public var asVector: [Double] {
        [pWin, pGammon, pBackgammon, pLoseGammon, pLoseBackgammon]
    }

    public func negated() -> BackgammonEquityEstimate {
        BackgammonEquityEstimate(
            pWin: 1.0 - pWin,
            pGammon: pLoseGammon,
            pBackgammon: pLoseBackgammon,
            pLoseGammon: pGammon,
            pLoseBackgammon: pBackgammon
        )
    }

    public static func terminal(
        _ outcome: BackgammonOutcome,
        perspective: BackgammonPlayer
    ) -> BackgammonEquityEstimate? {
        guard case .won(let winner, let kind, _) = outcome else { return nil }
        let won = winner == perspective
        switch (won, kind) {
        case (true, .single):
            return BackgammonEquityEstimate(pWin: 1.0)
        case (true, .gammon):
            return BackgammonEquityEstimate(pWin: 1.0, pGammon: 1.0)
        case (true, .backgammon):
            return BackgammonEquityEstimate(pWin: 1.0, pGammon: 1.0, pBackgammon: 1.0)
        case (false, .single):
            return BackgammonEquityEstimate(pWin: 0.0)
        case (false, .gammon):
            return BackgammonEquityEstimate(pWin: 0.0, pLoseGammon: 1.0)
        case (false, .backgammon):
            return BackgammonEquityEstimate(pWin: 0.0, pLoseGammon: 1.0, pLoseBackgammon: 1.0)
        }
    }

    private static func clampUnit(_ value: Double) -> Double {
        guard value.isFinite else { return 0.5 }
        return min(1.0, max(0.0, value))
    }
}

public protocol BackgammonLeafEvaluator: Sendable {
    func evaluate(_ env: BackgammonNardeEnv) -> BackgammonEquityEstimate
}

public struct BackgammonNeuralLeafEvaluator: BackgammonLeafEvaluator {
    private let scorer: @Sendable (BackgammonNardeEnv) -> BackgammonEquityEstimate

    public init(scorer: @escaping @Sendable (BackgammonNardeEnv) -> BackgammonEquityEstimate) {
        self.scorer = scorer
    }

    public func evaluate(_ env: BackgammonNardeEnv) -> BackgammonEquityEstimate {
        if let terminal = BackgammonEquityEstimate.terminal(env.outcome, perspective: env.sideToMove) {
            return terminal
        }
        return scorer(env)
    }
}

public struct BackgammonHeuristicEvaluator: BackgammonLeafEvaluator {
    public init() {}

    public func evaluate(_ env: BackgammonNardeEnv) -> BackgammonEquityEstimate {
        if let terminal = BackgammonEquityEstimate.terminal(env.outcome, perspective: env.sideToMove) {
            return terminal
        }
        switch env.variant {
        case .shortBackgammon:
            return evaluateShort(env)
        case .longNarde:
            return evaluateLong(env)
        }
    }

    private func evaluateShort(_ env: BackgammonNardeEnv) -> BackgammonEquityEstimate {
        let pipLead = Double(env.oppPipCount - env.ownPipCount)
        let isRace = env.isPureRace
        var score = pipLead * (isRace ? 0.085 : 0.045)
        let ownHomeMade = madePointsInRange(env.ownPoints, 0 ..< 6)
        let oppHomeMade = madePointsInRange(env.oppPoints, 18 ..< 24)
        score += Double(env.oppBar) * (0.45 + 0.14 * Double(ownHomeMade))
        score -= Double(env.ownBar) * (0.45 + 0.14 * Double(oppHomeMade))
        score += Double(Int(env.ownBorneOff) - Int(env.oppBorneOff)) * 0.18
        if !isRace {
            score += Double(longestMadePrime(env.ownPoints) - longestMadePrime(env.oppPoints)) * 0.28
            score += Double(ownHomeMade - oppHomeMade) * 0.14
            score += Double(madePointsInRange(env.ownPoints, 18 ..< 24)) * 0.16
            score -= shortBlotExposure(env) * 0.24
        }
        return estimateFromScore(score, env: env)
    }

    private func evaluateLong(_ env: BackgammonNardeEnv) -> BackgammonEquityEstimate {
        let pipLead = Double(env.oppPipCount - env.ownPipCount)
        var score = pipLead * 0.038
        score += Double(Int(env.ownBorneOff) - Int(env.oppBorneOff)) * 0.22
        let ownPrime = longestOccupiedRun(env.ownPoints)
        let oppPrime = longestOccupiedRun(env.oppPoints)
        score += Double(min(ownPrime, 5) - min(oppPrime, 5)) * 0.24
        let ownHomeCount = occupiedInRange(env.ownPoints, 0 ..< 6)
        let oppHomeCount = occupiedInRange(env.oppPoints, 12 ..< 18)
        score += Double(ownHomeCount - oppHomeCount) * 0.15
        let ownHeadPenalty = max(0, Int(env.ownPoints[23]) - 5)
        let oppHeadPenalty = max(0, Int(env.oppPoints[11]) - 5)
        score += Double(oppHeadPenalty - ownHeadPenalty) * 0.05
        return estimateFromScore(score, env: env)
    }

    private func shortBlotExposure(_ env: BackgammonNardeEnv) -> Double {
        var exposure = 0.0
        for idx in 0 ..< 24 where env.ownPoints[idx] == 1 {
            var directThreats = 0
            for dist in 1 ... 6 {
                let oppIdx = idx - dist
                if oppIdx >= 0 && env.oppPoints[oppIdx] > 0 {
                    directThreats += 1
                }
            }
            if env.oppBar > 0 && idx < 6 { directThreats += 2 }
            let weight = 0.35 + Double(idx + 1) * 0.03
            exposure += Double(directThreats) * weight
        }
        return exposure
    }

    private func estimateFromScore(_ score: Double, env: BackgammonNardeEnv) -> BackgammonEquityEstimate {
        let pWin = 1.0 / (1.0 + exp(-max(-12.0, min(12.0, score))))
        let canWinGammon = env.oppBorneOff == 0
        let canLoseGammon = env.ownBorneOff == 0
        let pGammon = canWinGammon ? pWin * sigmoid((score - 2.1) * 1.1) * 0.72 : 0.0
        let pLoseGammon = canLoseGammon ? (1.0 - pWin) * sigmoid((-score - 2.1) * 1.1) * 0.72 : 0.0
        let hasOppDeep = env.variant == .shortBackgammon && (env.oppBar > 0 || occupiedInRange(env.oppPoints, 0 ..< 6) > 0)
        let hasOwnDeep = env.variant == .shortBackgammon && (env.ownBar > 0 || occupiedInRange(env.ownPoints, 18 ..< 24) > 0)
        let pBack = (canWinGammon && hasOppDeep) ? pGammon * 0.35 : 0.0
        let pLoseBack = (canLoseGammon && hasOwnDeep) ? pLoseGammon * 0.35 : 0.0
        return BackgammonEquityEstimate(
            pWin: pWin,
            pGammon: pGammon,
            pBackgammon: pBack,
            pLoseGammon: pLoseGammon,
            pLoseBackgammon: pLoseBack
        )
    }

    private func sigmoid(_ x: Double) -> Double {
        1.0 / (1.0 + exp(-max(-12.0, min(12.0, x))))
    }

    private func madePointsInRange(_ points: borrowing InlineArray<24, UInt8>, _ range: Range<Int>) -> Int {
        var count = 0
        for idx in range where points[idx] >= 2 { count += 1 }
        return count
    }

    private func occupiedInRange(_ points: borrowing InlineArray<24, UInt8>, _ range: Range<Int>) -> Int {
        var count = 0
        for idx in range where points[idx] > 0 { count += 1 }
        return count
    }

    private func longestMadePrime(_ points: borrowing InlineArray<24, UInt8>) -> Int {
        var best = 0
        var run = 0
        for idx in 0 ..< 24 {
            if points[idx] >= 2 {
                run += 1
                if run > best { best = run }
            } else {
                run = 0
            }
        }
        return best
    }

    private func longestOccupiedRun(_ points: borrowing InlineArray<24, UInt8>) -> Int {
        var best = 0
        var run = 0
        for idx in 0 ..< 24 {
            if points[idx] > 0 {
                run += 1
                if run > best { best = run }
            } else {
                run = 0
            }
        }
        return best
    }
}

public struct BackgammonTTEntry: Sendable, Equatable {
    public var hash: UInt64
    public var depth: UInt8
    public var generation: UInt8
    public var equity: Double

    public static let empty = BackgammonTTEntry(hash: 0, depth: 0, generation: 0, equity: 0)
}

public struct BackgammonTranspositionTable: Sendable {
    private var entries: [BackgammonTTEntry]
    private let mask: UInt64
    private var generation: UInt8 = 1

    public init(sizePowerOfTwo: Int = 14) {
        let clamped = max(6, min(19, sizePowerOfTwo))
        let size = 1 << clamped
        self.entries = [BackgammonTTEntry](repeating: .empty, count: size)
        self.mask = UInt64(size - 1)
    }

    public var capacity: Int { entries.count }

    public mutating func newSearchGeneration() {
        generation &+= 1
        if generation == 0 { generation = 1 }
    }

    public func probe(hash: UInt64, minDepth: Int) -> Double? {
        let entry = entries[Int(hash & mask)]
        guard entry.generation != 0, entry.hash == hash, Int(entry.depth) >= minDepth else {
            return nil
        }
        return entry.equity
    }

    public mutating func store(hash: UInt64, depth: Int, equity: Double) {
        let idx = Int(hash & mask)
        let existing = entries[idx]
        let d = UInt8(clamping: max(0, depth))
        if existing.generation == 0 || existing.generation != generation || d >= existing.depth {
            entries[idx] = BackgammonTTEntry(hash: hash, depth: d, generation: generation, equity: equity)
        }
    }
}

public struct BackgammonSearchConfig: Sendable, Codable, Equatable {
    public var plyDepth: Int
    public var topKCandidates: Int
    public var topKReplyCandidates: Int

    public init(plyDepth: Int = 2, topKCandidates: Int = 8, topKReplyCandidates: Int = 4) {
        self.plyDepth = max(1, min(3, plyDepth))
        self.topKCandidates = max(1, topKCandidates)
        self.topKReplyCandidates = max(1, topKReplyCandidates)
    }
}

public struct BackgammonSearchResult: Sendable, Codable, Equatable {
    public let bestMove: BackgammonTurnMove
    public let expectedEquity: Double
    public let leafEstimate: BackgammonEquityEstimate
    public let nodesEvaluated: Int
    public let ttHits: Int
    public let candidatesConsidered: Int

    public init(
        bestMove: BackgammonTurnMove,
        expectedEquity: Double,
        leafEstimate: BackgammonEquityEstimate,
        nodesEvaluated: Int,
        ttHits: Int,
        candidatesConsidered: Int
    ) {
        self.bestMove = bestMove
        self.expectedEquity = expectedEquity
        self.leafEstimate = leafEstimate
        self.nodesEvaluated = nodesEvaluated
        self.ttHits = ttHits
        self.candidatesConsidered = candidatesConsidered
    }
}

public enum BackgammonExpectiminimax {
    public static func search(
        position: BackgammonNardeEnv,
        roll: BackgammonDiceRoll,
        config: BackgammonSearchConfig = BackgammonSearchConfig(),
        table: inout BackgammonTranspositionTable,
        neuralEvaluator: BackgammonNeuralLeafEvaluator? = nil
    ) -> BackgammonSearchResult {
        if let neuralEvaluator {
            return search(
                position: position,
                roll: roll,
                config: config,
                table: &table,
                evaluator: neuralEvaluator
            )
        }
        return search(
            position: position,
            roll: roll,
            config: config,
            table: &table,
            evaluator: BackgammonHeuristicEvaluator()
        )
    }

    public static func search<E: BackgammonLeafEvaluator>(
        position: BackgammonNardeEnv,
        roll: BackgammonDiceRoll,
        config: BackgammonSearchConfig = BackgammonSearchConfig(),
        table: inout BackgammonTranspositionTable,
        evaluator: E
    ) -> BackgammonSearchResult {
        table.newSearchGeneration()
        let transitions = position.legalTransitions(for: roll)
        guard !transitions.isEmpty else {
            let passMove = BackgammonTurnMove(steps: [], resultingHash: position.zobristHash)
            let est = evaluator.evaluate(position)
            return BackgammonSearchResult(
                bestMove: passMove, expectedEquity: est.cubelessEquity, leafEstimate: est,
                nodesEvaluated: 1, ttHits: 0, candidatesConsidered: 0
            )
        }
        var ctx = SearchContext(config: config, evaluator: evaluator)
        let scored = scoreOnePly(transitions: transitions, mover: position.sideToMove, ctx: &ctx)
        if config.plyDepth == 1 || scored.count == 1 {
            let top = scored[0]
            return BackgammonSearchResult(
                bestMove: top.transition.move, expectedEquity: top.estimate.cubelessEquity,
                leafEstimate: top.estimate, nodesEvaluated: ctx.nodes,
                ttHits: ctx.ttHits, candidatesConsidered: scored.count
            )
        }
        return searchTopKCandidates(scored: scored, table: &table, ctx: &ctx)
    }

    private static func searchTopKCandidates<E: BackgammonLeafEvaluator>(
        scored: [ScoredTransition],
        table: inout BackgammonTranspositionTable,
        ctx: inout SearchContext<E>
    ) -> BackgammonSearchResult {
        let shortlist = scored.prefix(ctx.config.topKCandidates)
        var bestEntry = shortlist[0]
        var bestVal = -Double.infinity
        for cand in shortlist {
            let value = cand.transition.nextEnv.outcome.isTerminal
                ? cand.estimate.cubelessEquity
                : chanceNodeEquity(
                    after: cand.transition.nextEnv,
                    remainingPlies: ctx.config.plyDepth - 1,
                    table: &table,
                    ctx: &ctx
                )
            if value > bestVal {
                bestVal = value
                bestEntry = cand
            }
        }
        return BackgammonSearchResult(
            bestMove: bestEntry.transition.move, expectedEquity: bestVal,
            leafEstimate: bestEntry.estimate, nodesEvaluated: ctx.nodes,
            ttHits: ctx.ttHits, candidatesConsidered: shortlist.count
        )
    }

    private struct SearchContext<E: BackgammonLeafEvaluator> {
        let config: BackgammonSearchConfig
        let evaluator: E
        var nodes = 0
        var ttHits = 0
    }

    private struct ScoredTransition {
        let transition: BackgammonTransition
        let estimate: BackgammonEquityEstimate
        var equity: Double { estimate.cubelessEquity }
    }

    private static func scoreOnePly<E: BackgammonLeafEvaluator>(
        transitions: [BackgammonTransition],
        mover: BackgammonPlayer,
        ctx: inout SearchContext<E>
    ) -> [ScoredTransition] {
        var scored: [ScoredTransition] = []
        scored.reserveCapacity(transitions.count)
        for tr in transitions {
            ctx.nodes += 1
            let est: BackgammonEquityEstimate
            if let terminal = BackgammonEquityEstimate.terminal(tr.nextEnv.outcome, perspective: mover) {
                est = terminal
            } else {
                est = ctx.evaluator.evaluate(tr.nextEnv).negated()
            }
            scored.append(ScoredTransition(transition: tr, estimate: est))
        }
        scored.sort { lhs, rhs in
            if lhs.equity != rhs.equity { return lhs.equity > rhs.equity }
            return lhs.transition.move.notation < rhs.transition.move.notation
        }
        return scored
    }

    private static func chanceNodeEquity<E: BackgammonLeafEvaluator>(
        after opponentTurnEnv: BackgammonNardeEnv,
        remainingPlies: Int,
        table: inout BackgammonTranspositionTable,
        ctx: inout SearchContext<E>
    ) -> Double {
        let key = opponentTurnEnv.zobristHash
        if let cached = table.probe(hash: key, minDepth: remainingPlies) {
            ctx.ttHits += 1
            return cached
        }
        var expected = 0.0
        for roll in BackgammonDiceRoll.all21 {
            let oppBest = bestReplyEquity(
                env: opponentTurnEnv,
                roll: roll,
                remainingPlies: remainingPlies,
                table: &table,
                ctx: &ctx
            )
            expected += roll.probability * (-oppBest)
        }
        table.store(hash: key, depth: remainingPlies, equity: expected)
        return expected
    }

    private static func bestReplyEquity<E: BackgammonLeafEvaluator>(
        env: BackgammonNardeEnv,
        roll: BackgammonDiceRoll,
        remainingPlies: Int,
        table: inout BackgammonTranspositionTable,
        ctx: inout SearchContext<E>
    ) -> Double {
        let transitions = env.legalTransitions(for: roll)
        guard !transitions.isEmpty else {
            ctx.nodes += 1
            return ctx.evaluator.evaluate(env).cubelessEquity
        }
        let scored = scoreOnePly(transitions: transitions, mover: env.sideToMove, ctx: &ctx)
        if remainingPlies <= 1 {
            return scored[0].equity
        }
        var best = -Double.infinity
        for cand in scored.prefix(ctx.config.topKReplyCandidates) {
            let val: Double
            if cand.transition.nextEnv.outcome.isTerminal {
                val = cand.equity
            } else {
                val = chanceNodeEquity(
                    after: cand.transition.nextEnv,
                    remainingPlies: remainingPlies - 1,
                    table: &table,
                    ctx: &ctx
                )
            }
            if val > best { best = val }
        }
        return best
    }
}
