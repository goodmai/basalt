import Foundation

public struct BackgammonTransition: Sendable, Equatable {
    public let move: BackgammonTurnMove
    public let nextEnv: BackgammonNardeEnv
}

private struct TurnSearchContext {
    let maxHeadMoves: Int
    let isDouble: Bool
    var visitedIntermediate: [UInt64: Bool] = [:]
    var rawCandidates: [(steps: [BackgammonStep], endEnv: BackgammonNardeEnv)] = []
}

extension BackgammonNardeEnv {
    public func maxHeadMovesAllowed(for roll: BackgammonDiceRoll) -> Int {
        guard variant == .longNarde else { return Int.max }
        if isOwnFirstTurn && roll.isDouble && (roll.high == 6 || roll.high == 4 || roll.high == 3) {
            return 2
        }
        return 1
    }

    public func hasIllegalLongNardeSixPrime() -> Bool {
        guard variant == .longNarde, oppBorneOff == 0 else { return false }
        var minOppDist = 25
        for idx in 0 ..< 24 where oppPoints[idx] > 0 {
            let oppDist = ((idx + 12) % 24) + 1
            if oppDist < minOppDist { minOppDist = oppDist }
        }
        var run = 0
        for oppDist in 1 ... 24 {
            let ownIdx = (oppDist - 1 + 12) % 24
            if ownPoints[ownIdx] > 0 {
                run += 1
                if run >= 6 && minOppDist > oppDist {
                    return true
                }
            } else {
                run = 0
            }
        }
        return false
    }

    public func legalTransitions(for roll: BackgammonDiceRoll) -> [BackgammonTransition] {
        guard !outcome.isTerminal else { return [] }
        var ctx = TurnSearchContext(
            maxHeadMoves: maxHeadMovesAllowed(for: roll),
            isDouble: roll.isDouble
        )
        let orderings: [[UInt8]] = roll.isDouble
            ? [[roll.high, roll.high, roll.high, roll.high]]
            : [[roll.high, roll.low], [roll.low, roll.high]]
        for order in orderings {
            var steps: [BackgammonStep] = []
            _ = expandTurn(env: self, dice: order, index: 0, headUsed: 0, steps: &steps, ctx: &ctx)
        }
        return finalizeTransitions(candidates: ctx.rawCandidates, roll: roll)
    }

    public func legalMoves(for roll: BackgammonDiceRoll) -> [BackgammonTurnMove] {
        legalTransitions(for: roll).map(\.move)
    }

    public func applying(
        _ move: BackgammonTurnMove,
        roll: BackgammonDiceRoll
    ) throws(BackgammonError) -> BackgammonNardeEnv {
        guard !outcome.isTerminal else { throw .episodeOver }
        let transitions = legalTransitions(for: roll)
        for item in transitions where item.move.resultingHash == move.resultingHash {
            if item.move.steps == move.steps || item.move.isPass == move.isPass {
                return item.nextEnv
            }
        }
        throw .illegalMove("Move '\(move.notation)' is illegal for roll \(roll.high)-\(roll.low)")
    }

    public mutating func apply(_ move: BackgammonTurnMove, roll: BackgammonDiceRoll) throws(BackgammonError) {
        self = try applying(move, roll: roll)
    }
}

extension BackgammonNardeEnv {
    private func expandTurn(
        env: BackgammonNardeEnv,
        dice: [UInt8],
        index: Int,
        headUsed: Int,
        steps: inout [BackgammonStep],
        ctx: inout TurnSearchContext
    ) -> Bool {
        if env.ownBorneOff == Self.checkersPerSide || index >= dice.count {
            if env.hasIllegalLongNardeSixPrime() { return false }
            ctx.rawCandidates.append((steps, env))
            return true
        }
        let memoKey = env.zobristHash ^ (UInt64(index) << 58) ^ (UInt64(headUsed) << 54)
        if ctx.isDouble, let cached = ctx.visitedIntermediate[memoKey] {
            return cached
        }
        let die = dice[index]
        let subMoves = env.singleDieSteps(die: die, headUsed: headUsed, maxHeadMoves: ctx.maxHeadMoves)
        var anyValid = false
        for step in subMoves {
            var nextEnv = env
            nextEnv.applySingleStep(step)
            let nextHead = headUsed + (step.from == 24 ? 1 : 0)
            steps.append(step)
            if expandTurn(env: nextEnv, dice: dice, index: index + 1, headUsed: nextHead, steps: &steps, ctx: &ctx) {
                anyValid = true
            }
            steps.removeLast()
        }
        if !anyValid, !steps.isEmpty, !env.hasIllegalLongNardeSixPrime() {
            ctx.rawCandidates.append((steps, env))
            anyValid = true
        }
        if ctx.isDouble {
            ctx.visitedIntermediate[memoKey] = anyValid
        }
        return anyValid
    }

    func singleDieSteps(die: UInt8, headUsed: Int, maxHeadMoves: Int) -> [BackgammonStep] {
        var out: [BackgammonStep] = []
        let d = Int(die)
        if variant == .shortBackgammon && ownBar > 0 {
            let target = 25 - d
            let oppCount = oppPoints[target - 1]
            if oppCount <= 1 {
                out.append(BackgammonStep(from: 25, to: Int8(target), die: die, isHit: oppCount == 1))
            }
            return out
        }
        let canBearOff = allOwnInHome
        let highestHome = canBearOff ? highestOwnHomePoint() : 0
        for point in stride(from: 24, through: 1, by: -1) {
            guard ownPoints[point - 1] > 0 else { continue }
            if variant == .longNarde && point == 24 && headUsed >= maxHeadMoves { continue }
            let target = point - d
            if target >= 1 {
                appendBoardStep(from: point, to: target, die: die, out: &out)
            } else if canBearOff && (target == 0 || point == highestHome) {
                out.append(BackgammonStep(from: Int8(point), to: 0, die: die, isHit: false))
            }
        }
        return out
    }

    private func appendBoardStep(from point: Int, to target: Int, die: UInt8, out: inout [BackgammonStep]) {
        let oppCount = oppPoints[target - 1]
        switch variant {
        case .shortBackgammon:
            if oppCount <= 1 {
                out.append(BackgammonStep(from: Int8(point), to: Int8(target), die: die, isHit: oppCount == 1))
            }
        case .longNarde:
            if oppCount == 0 {
                out.append(BackgammonStep(from: Int8(point), to: Int8(target), die: die, isHit: false))
            }
        }
    }

    private func highestOwnHomePoint() -> Int {
        for point in stride(from: 6, through: 1, by: -1) where ownPoints[point - 1] > 0 {
            return point
        }
        return 0
    }

    mutating func applySingleStep(_ step: BackgammonStep) {
        if step.from == 25 {
            ownBar -= 1
        } else {
            ownPoints[Int(step.from) - 1] -= 1
        }
        if step.to == 0 {
            ownBorneOff += 1
        } else {
            let dst = Int(step.to) - 1
            if step.isHit {
                oppPoints[dst] = 0
                oppBar += 1
            }
            ownPoints[dst] += 1
        }
    }

    private func finalizeTransitions(
        candidates: [(steps: [BackgammonStep], endEnv: BackgammonNardeEnv)],
        roll: BackgammonDiceRoll
    ) -> [BackgammonTransition] {
        let maxDice = candidates.reduce(0) { max($0, $1.steps.count) }
        if maxDice == 0 {
            let passEnv = finishTurn(from: self)
            let passMove = BackgammonTurnMove(steps: [], resultingHash: passEnv.zobristHash)
            return [BackgammonTransition(move: passMove, nextEnv: passEnv)]
        }
        var filtered = candidates.filter { $0.steps.count == maxDice }
        if !roll.isDouble && maxDice == 1 {
            let usesHigh = filtered.filter { $0.steps[0].die == roll.high }
            if !usesHigh.isEmpty { filtered = usesHigh }
        }
        var byHash: [UInt64: [BackgammonTransition]] = [:]
        var unique: [BackgammonTransition] = []
        for cand in filtered {
            let nextEnv = finishTurn(from: cand.endEnv)
            let hash = nextEnv.zobristHash
            if let bucket = byHash[hash], bucket.contains(where: { $0.nextEnv == nextEnv }) {
                continue
            }
            let move = BackgammonTurnMove(steps: cand.steps, resultingHash: hash)
            let tr = BackgammonTransition(move: move, nextEnv: nextEnv)
            byHash[hash, default: []].append(tr)
            unique.append(tr)
        }
        unique.sort { $0.move.notation < $1.move.notation }
        return unique
    }

    private func finishTurn(from state: BackgammonNardeEnv) -> BackgammonNardeEnv {
        var done = state
        done.ply += 1
        let terminal = done.evaluateTerminalOutcome()
        if terminal.isTerminal {
            done.outcome = terminal
            return done
        }
        var flipped = done.flippedPerspective()
        flipped.outcome = .ongoing
        return flipped
    }
}
