import BasaltEnvs
import BasaltSolver
import Testing

enum DraughtsBaselineSearch {
    static func bestDraughts100Action(_ position: Draughts100, depth: Int = 3) -> Int? {
        var best: Int?
        var bestScore = -30_000
        position.legalMask.forEach { action in
            var next = position
            guard let res = try? next.step(action) else { return }
            let val = res.sideToMoveChanged
                ? -draughts100AB(next, depth: depth - 1, alpha: -25_000, beta: 25_000)
                : draughts100AB(next, depth: depth, alpha: -25_000, beta: 25_000)
            if val > bestScore {
                bestScore = val
                best = action
            }
        }
        return best
    }

    private static func draughts100AB(_ p: Draughts100, depth: Int, alpha: Int, beta: Int) -> Int {
        switch p.outcome {
        case .sideToMoveLost: return -9000 - depth
        case .solved: return 9000 + depth
        case .draw: return 0
        case .ongoing: break
        }
        guard depth > 0 else {
            let own = p.ownMen.nonzeroBitCount * 100 + p.ownKings.nonzeroBitCount * 300
            let opp = (p.opponentMen & ~p.capturedMask).nonzeroBitCount * 100
                + (p.opponentKings & ~p.capturedMask).nonzeroBitCount * 300
            return own - opp
        }
        var a = alpha
        var best = -20_000
        var stop = false
        p.legalMask.forEach { m in
            guard !stop else { return }
            var next = p
            guard let res = try? next.step(m) else { return }
            let val = res.sideToMoveChanged
                ? -draughts100AB(next, depth: depth - 1, alpha: -beta, beta: -a)
                : draughts100AB(next, depth: depth, alpha: a, beta: beta)
            if val > best { best = val }
            if val > a { a = val }
            if a >= beta { stop = true }
        }
        return best
    }

    static func bestCheckersAction(_ position: Checkers, depth: Int = 3) -> Int? {
        var best: Int?
        var bestScore = -30_000
        position.legalMask.forEach { action in
            var next = position
            guard let res = try? next.step(action) else { return }
            let val = res.sideToMoveChanged
                ? -checkersAB(next, depth: depth - 1, alpha: -25_000, beta: 25_000)
                : checkersAB(next, depth: depth, alpha: -25_000, beta: 25_000)
            if val > bestScore {
                bestScore = val
                best = action
            }
        }
        return best
    }

    private static func checkersAB(_ p: Checkers, depth: Int, alpha: Int, beta: Int) -> Int {
        switch p.outcome {
        case .sideToMoveLost: return -9000 - depth
        case .solved: return 9000 + depth
        case .draw: return 0
        case .ongoing: break
        }
        guard depth > 0 else {
            let own = p.ownMen.nonzeroBitCount * 100 + p.ownKings.nonzeroBitCount * 160
            let opp = p.opponentMen.nonzeroBitCount * 100 + p.opponentKings.nonzeroBitCount * 160
            return own - opp
        }
        var a = alpha
        var best = -20_000
        var stop = false
        p.legalMask.forEach { m in
            guard !stop else { return }
            var next = p
            guard let res = try? next.step(m) else { return }
            let val = res.sideToMoveChanged
                ? -checkersAB(next, depth: depth - 1, alpha: -beta, beta: -a)
                : checkersAB(next, depth: depth, alpha: a, beta: beta)
            if val > best { best = val }
            if val > a { a = val }
            if a >= beta { stop = true }
        }
        return best
    }
}

struct DraughtsMatchOutcome {
    let deepScore: Double
    let totalDepth: Int
    let deepMoves: Int
    let decisionDepth: Int
    let decisionMoves: Int
    let totalNodes: Int
    let totalSeconds: Double
}

enum DraughtsMatchHarness {
    static func draughts100BalancedOpenings() throws -> [Draughts100] {
        let lines = [["32-28", "18-23"], ["33-28", "19-23"], ["34-29", "19-23"]]
        var positions: [Draughts100] = []
        for line in lines {
            var pos = Draughts100()
            for hop in line {
                let act = try pos.action(pdnHop: Substring(hop))
                _ = try pos.step(act)
            }
            positions.append(pos)
        }
        return positions
    }

    static func playDraughts100Match(
        start: Draughts100,
        deepIsWhite: Bool,
        timeLimit: Duration
    ) throws -> DraughtsMatchOutcome {
        var pos = start
        var tt = DraughtsTranspositionTable()
        var history: [UInt64] = [DraughtsDeepSearch.repetitionHash(for: pos)]
        let cfg = DraughtsSearchConfig(maxDepth: 16, minDepth: 4, timeLimit: timeLimit)
        var totalDepth = 0
        var deepMoves = 0
        var decisionDepth = 0
        var decisionMoves = 0
        var totalNodes = 0
        var totalSec = 0.0

        for _ in 0 ..< 220 where pos.outcome == .ongoing {
            let deepTurn = pos.firstPlayerToMove == deepIsWhite
            let action: Int
            if deepTurn {
                let choices = pos.legalMask.count
                let res = DraughtsDeepSearch.search(pos, config: cfg, historyHashes: history, table: &tt)
                action = try #require(res.bestAction)
                totalDepth += res.depth
                deepMoves += 1
                if choices > 1 {
                    decisionDepth += res.depth
                    decisionMoves += 1
                }
                totalNodes += res.nodes
                totalSec += res.elapsedSeconds
            } else {
                action = try #require(DraughtsBaselineSearch.bestDraughts100Action(pos, depth: 3))
            }
            let step = try pos.step(action)
            if step.sideToMoveChanged {
                history.append(DraughtsDeepSearch.repetitionHash(for: pos))
            }
        }
        let score = adjudicateDraughts100(pos, deepIsWhite: deepIsWhite)
        return DraughtsMatchOutcome(
            deepScore: score, totalDepth: totalDepth, deepMoves: deepMoves,
            decisionDepth: decisionDepth, decisionMoves: decisionMoves,
            totalNodes: totalNodes, totalSeconds: totalSec)
    }

    static func playCheckersMatch(
        start: Checkers,
        deepIsWhite: Bool,
        timeLimit: Duration
    ) throws -> DraughtsMatchOutcome {
        var pos = start
        var tt = DraughtsTranspositionTable()
        var history: [UInt64] = [DraughtsDeepSearch.repetitionHash(for: pos)]
        let cfg = DraughtsSearchConfig(maxDepth: 16, minDepth: 4, timeLimit: timeLimit)
        var totalDepth = 0
        var deepMoves = 0
        var decisionDepth = 0
        var decisionMoves = 0
        var totalNodes = 0
        var totalSec = 0.0

        for _ in 0 ..< 220 where pos.outcome == .ongoing {
            let deepTurn = pos.firstPlayerToMove == deepIsWhite
            let action: Int
            if deepTurn {
                let choices = pos.legalMask.count
                let res = DraughtsDeepSearch.search(pos, config: cfg, historyHashes: history, table: &tt)
                action = try #require(res.bestAction)
                totalDepth += res.depth
                deepMoves += 1
                if choices > 1 {
                    decisionDepth += res.depth
                    decisionMoves += 1
                }
                totalNodes += res.nodes
                totalSec += res.elapsedSeconds
            } else {
                action = try #require(DraughtsBaselineSearch.bestCheckersAction(pos, depth: 3))
            }
            let step = try pos.step(action)
            if step.sideToMoveChanged {
                history.append(DraughtsDeepSearch.repetitionHash(for: pos))
            }
        }
        let score = adjudicateCheckers(pos, deepIsWhite: deepIsWhite)
        return DraughtsMatchOutcome(
            deepScore: score, totalDepth: totalDepth, deepMoves: deepMoves,
            decisionDepth: decisionDepth, decisionMoves: decisionMoves,
            totalNodes: totalNodes, totalSeconds: totalSec)
    }

    private static func adjudicateDraughts100(_ pos: Draughts100, deepIsWhite: Bool) -> Double {
        if pos.outcome == .sideToMoveLost {
            return (pos.firstPlayerToMove == deepIsWhite) ? 0.0 : 1.0
        }
        if pos.outcome == .draw { return 0.5 }
        let evalFromSide = Draughts100Evaluator.evaluate(pos)
        let evalForDeep = (pos.firstPlayerToMove == deepIsWhite) ? evalFromSide : -evalFromSide
        if evalForDeep >= 250 { return 1.0 }
        if evalForDeep <= -250 { return 0.0 }
        return 0.5
    }

    private static func adjudicateCheckers(_ pos: Checkers, deepIsWhite: Bool) -> Double {
        if pos.outcome == .sideToMoveLost {
            return (pos.firstPlayerToMove == deepIsWhite) ? 0.0 : 1.0
        }
        if pos.outcome == .draw { return 0.5 }
        let evalFromSide = CheckersEvaluator.evaluate(pos)
        let evalForDeep = (pos.firstPlayerToMove == deepIsWhite) ? evalFromSide : -evalFromSide
        if evalForDeep >= 200 { return 1.0 }
        if evalForDeep <= -200 { return 0.0 }
        return 0.5
    }
}

actor DraughtsConcurrencyBarrierMeter {
    private let target: Int
    private var arrived = 0
    private var waiters: [CheckedContinuation<Void, Never>] = []
    private var active = 0
    private(set) var peak = 0

    init(target: Int) {
        self.target = target
    }

    func enterAtBarrier() async {
        active += 1
        if active > peak { peak = active }
        arrived += 1
        if arrived >= target {
            let ready = waiters
            waiters.removeAll()
            for cont in ready { cont.resume() }
        } else {
            await withCheckedContinuation { cont in
                waiters.append(cont)
            }
        }
    }

    func enter() {
        active += 1
        if active > peak { peak = active }
    }

    func leave() {
        active -= 1
    }

    var currentActive: Int { active }
}
