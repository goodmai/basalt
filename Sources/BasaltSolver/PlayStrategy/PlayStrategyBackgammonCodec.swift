import BasaltEnvs
import Foundation

public enum PlayStrategyBackgammonPhase: Sendable, Equatable {
    case awaitingRoll
    case awaitingMoves(roll: BackgammonDiceRoll, playedSteps: [BackgammonStep], remainingDice: [UInt8])
    case awaitingEndTurn(roll: BackgammonDiceRoll, playedSteps: [BackgammonStep])
    case awaitingCubeResponse(offeredBy: BackgammonPlayer)
    case finished
}

public struct PlayStrategyBackgammonReplayState: Sendable, Equatable {
    public var env: BackgammonNardeEnv
    public var turnStartEnv: BackgammonNardeEnv
    public var phase: PlayStrategyBackgammonPhase
    public var cubeOwner: BackgammonPlayer?

    public var activePlayer: BackgammonPlayer? {
        switch phase {
        case .finished:
            return nil
        case .awaitingCubeResponse(let offerer):
            return offerer.opponent
        case .awaitingRoll, .awaitingMoves, .awaitingEndTurn:
            return env.outcome.isTerminal ? nil : env.sideToMove
        }
    }

    public init(env: BackgammonNardeEnv, phase: PlayStrategyBackgammonPhase = .awaitingRoll, cubeOwner: BackgammonPlayer? = nil) {
        self.env = env
        self.turnStartEnv = env
        self.phase = env.outcome.isTerminal ? .finished : phase
        self.cubeOwner = cubeOwner
    }
}

public enum PlayStrategyCubePolicy {
    public static func decideTake<E: BackgammonLeafEvaluator>(
        env: BackgammonNardeEnv,
        receiver: BackgammonPlayer,
        evaluator: E = BackgammonHeuristicEvaluator(),
        takeEquityThreshold: Double = -0.50
    ) -> PlayStrategyBackgammonAction {
        let perspectiveEnv = env.sideToMove == receiver ? env : env.flippedPerspective()
        let equity = evaluator.evaluate(perspectiveEnv).cubelessEquity
        return equity >= takeEquityThreshold ? .cubeAccept : .cubeReject
    }
}

public enum PlayStrategyBackgammonCodec {
    public static func initialPosition(
        variant: PlayStrategyVariantKey = .backgammon,
        initialFen: String = "startpos"
    ) throws(PlayStrategyBotError) -> BackgammonNardeEnv {
        let trimmed = initialFen.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty || trimmed.lowercased() == "startpos" {
            return try standardStart(variant: variant)
        }
        return try parseFEN(trimmed)
    }

    public static func encodeStep(
        _ step: BackgammonStep,
        sideToMove: BackgammonPlayer
    ) throws(PlayStrategyBotError) -> PlayStrategyBackgammonAction {
        if step.from == 25 {
            guard let dest = PlayStrategyBackgammonPoint.fromRelativePoint(Int(step.to), for: sideToMove) else {
                throw .invalidNotation("Invalid bar drop target \(step.to)")
            }
            return .drop(to: dest, isHit: step.isHit)
        }
        guard let orig = PlayStrategyBackgammonPoint.fromRelativePoint(Int(step.from), for: sideToMove) else {
            throw .invalidNotation("Invalid source point \(step.from)")
        }
        if step.to == 0 {
            return .lift(from: orig, die: nil)
        }
        guard let dest = PlayStrategyBackgammonPoint.fromRelativePoint(Int(step.to), for: sideToMove) else {
            throw .invalidNotation("Invalid destination point \(step.to)")
        }
        return .move(from: orig, to: dest, isHit: step.isHit)
    }

    public static func encodeTurn(
        _ move: BackgammonTurnMove,
        sideToMove: BackgammonPlayer,
        appendEndTurn: Bool = true
    ) throws(PlayStrategyBotError) -> [PlayStrategyBackgammonAction] {
        var actions: [PlayStrategyBackgammonAction] = []
        actions.reserveCapacity(move.steps.count + (appendEndTurn ? 1 : 0))
        for step in move.steps {
            actions.append(try encodeStep(step, sideToMove: sideToMove))
        }
        if appendEndTurn {
            actions.append(.endTurn)
        }
        return actions
    }

    public static func encodeWireMoves(
        _ move: BackgammonTurnMove,
        sideToMove: BackgammonPlayer,
        appendEndTurn: Bool = true
    ) throws(PlayStrategyBotError) -> [String] {
        try encodeTurn(move, sideToMove: sideToMove, appendEndTurn: appendEndTurn).map(\.uci)
    }

    public static func finishesGame(
        _ move: BackgammonTurnMove,
        from env: BackgammonNardeEnv
    ) -> Bool {
        let lifts = move.steps.reduce(0) { $0 + ($1.to == 0 ? 1 : 0) }
        return Int(env.ownBorneOff) + lifts >= Int(BackgammonNardeEnv.checkersPerSide)
    }

    public static func reconstruct(
        variant: PlayStrategyVariantKey = .backgammon,
        initialFen: String = "startpos",
        moves: [String]
    ) throws(PlayStrategyBotError) -> PlayStrategyBackgammonReplayState {
        let startEnv = try initialPosition(variant: variant, initialFen: initialFen)
        var state = PlayStrategyBackgammonReplayState(env: startEnv)
        for raw in moves {
            for part in raw.split(separator: ",", omittingEmptySubsequences: true) {
                let trimmed = part.trimmingCharacters(in: .whitespacesAndNewlines)
                guard !trimmed.isEmpty else { continue }
                let action = try PlayStrategyBackgammonAction.parse(trimmed)
                try apply(action, to: &state)
            }
        }
        return state
    }

    public static func apply(
        _ action: PlayStrategyBackgammonAction,
        to state: inout PlayStrategyBackgammonReplayState
    ) throws(PlayStrategyBotError) {
        guard state.phase != .finished else {
            throw .illegalMove(move: action.uci, detail: "game already finished")
        }
        switch action {
        case .roll:
            if case .awaitingEndTurn = state.phase { try finalizeTurn(&state) }
            guard case .awaitingRoll = state.phase else {
                throw .illegalMove(move: action.uci, detail: "unexpected roll in phase \(state.phase)")
            }
        case .diceRoll(let d1, let d2):
            try applyDiceRoll(die1: d1, die2: d2, to: &state)
        case .move(let orig, let dest, _):
            try applyCheckerMove(from: orig, to: dest, rawUCI: action.uci, to: &state)
        case .drop(let dest, _):
            try applyBarDrop(to: dest, rawUCI: action.uci, to: &state)
        case .lift(let orig, let explicitDie):
            try applyLift(from: orig, explicitDie: explicitDie, rawUCI: action.uci, to: &state)
        case .endTurn:
            try applyEndTurn(to: &state)
        case .cubeOffer:
            try applyCubeOffer(to: &state)
        case .cubeAccept:
            try applyCubeAccept(to: &state)
        case .cubeReject:
            try applyCubeReject(to: &state)
        }
    }
}

extension PlayStrategyBackgammonCodec {
    public static func remainingTurnMoves(
        for state: PlayStrategyBackgammonReplayState,
        config: BackgammonSearchConfig,
        table: inout BackgammonTranspositionTable
    ) throws(PlayStrategyBotError) -> [String] {
        switch state.phase {
        case .finished:
            return []
        case .awaitingRoll:
            return ["roll"]
        case .awaitingEndTurn:
            return ["endturn"]
        case .awaitingCubeResponse(let offerer):
            return [PlayStrategyCubePolicy.decideTake(env: state.env, receiver: offerer.opponent).uci]
        case .awaitingMoves(let roll, let playedSteps, _):
            if playedSteps.isEmpty {
                let result = BackgammonExpectiminimax.search(
                    position: state.env, roll: roll, config: config, table: &table
                )
                let endsGame = finishesGame(result.bestMove, from: state.env)
                return try encodeWireMoves(
                    result.bestMove, sideToMove: state.env.sideToMove, appendEndTurn: !endsGame
                )
            }
            return try completePartialTurn(
                turnStart: state.turnStartEnv,
                roll: roll,
                playedSteps: playedSteps,
                sideToMove: state.env.sideToMove
            )
        }
    }

    private static func completePartialTurn(
        turnStart: BackgammonNardeEnv,
        roll: BackgammonDiceRoll,
        playedSteps: [BackgammonStep],
        sideToMove: BackgammonPlayer
    ) throws(PlayStrategyBotError) -> [String] {
        let transitions = turnStart.legalTransitions(for: roll)
        let matching = transitions.filter { tr in
            tr.move.steps.count >= playedSteps.count
                && Array(tr.move.steps.prefix(playedSteps.count)) == playedSteps
        }
        guard !matching.isEmpty else { return ["endturn"] }
        let evaluator = BackgammonHeuristicEvaluator()
        var best = matching[0]
        var bestEquity = -Double.infinity
        for tr in matching {
            let eq = evaluator.evaluate(tr.nextEnv).negated().cubelessEquity
            if eq > bestEquity {
                bestEquity = eq
                best = tr
            }
        }
        let suffix = Array(best.move.steps.dropFirst(playedSteps.count))
        var out: [String] = []
        for step in suffix {
            out.append(try encodeStep(step, sideToMove: sideToMove).uci)
        }
        if !finishesGame(best.move, from: turnStart) {
            out.append("endturn")
        }
        return out
    }

    private static func standardStart(variant: PlayStrategyVariantKey) throws(PlayStrategyBotError) -> BackgammonNardeEnv {
        switch variant {
        case .backgammon:
            return BackgammonNardeEnv(variant: .shortBackgammon)
        case .nackgammon:
            var own = [UInt8](repeating: 0, count: 24)
            var opp = [UInt8](repeating: 0, count: 24)
            own[23] = 2; own[22] = 2; own[12] = 4; own[7] = 3; own[5] = 4
            opp[0] = 2; opp[1] = 2; opp[11] = 4; opp[16] = 3; opp[18] = 4
            let snap = BackgammonBoardSnapshot(variant: .shortBackgammon, ownPoints: own, oppPoints: opp)
            do {
                return try BackgammonNardeEnv(snapshot: snap)
            } catch {
                throw .invalidPosition("Nackgammon startpos: \(error)")
            }
        default:
            throw .unsupportedVariant(variant.rawValue)
        }
    }
}

extension PlayStrategyBackgammonCodec {
    private static func applyDiceRoll(
        die1: Int,
        die2: Int,
        to state: inout PlayStrategyBackgammonReplayState
    ) throws(PlayStrategyBotError) {
        if case .awaitingEndTurn = state.phase { try finalizeTurn(&state) }
        guard case .awaitingRoll = state.phase else {
            throw .illegalMove(move: "\(die1)/\(die2)", detail: "dice roll received outside awaitingRoll")
        }
        let roll: BackgammonDiceRoll
        do {
            roll = try BackgammonDiceRoll(die1: die1, die2: die2)
        } catch {
            throw .invalidNotation("Invalid dice \(die1)/\(die2): \(error)")
        }
        state.turnStartEnv = state.env
        let legal = state.env.legalMoves(for: roll)
        if legal.isEmpty || (legal.count == 1 && legal[0].isPass) {
            state.phase = .awaitingEndTurn(roll: roll, playedSteps: [])
            return
        }
        let dice = roll.subDice.map(UInt8.init)
        state.phase = .awaitingMoves(roll: roll, playedSteps: [], remainingDice: dice)
    }

    private static func applyCheckerMove(
        from orig: PlayStrategyBackgammonPoint,
        to dest: PlayStrategyBackgammonPoint,
        rawUCI: String,
        to state: inout PlayStrategyBackgammonReplayState
    ) throws(PlayStrategyBotError) {
        guard case .awaitingMoves(let roll, var steps, var remaining) = state.phase else {
            throw .illegalMove(move: rawUCI, detail: "checker move without active dice roll")
        }
        let side = state.env.sideToMove
        let fromRel = orig.relativePoint(for: side)
        let toRel = dest.relativePoint(for: side)
        let die = fromRel - toRel
        guard (1 ... 6).contains(die),
              let dieIdx = remaining.firstIndex(of: UInt8(die)),
              state.env.ownBar == 0,
              state.env.ownPoints[fromRel - 1] > 0,
              state.env.oppPoints[toRel - 1] <= 1
        else {
            throw .illegalMove(move: rawUCI, detail: "illegal board move \(fromRel)->\(toRel)")
        }
        let isHit = state.env.oppPoints[toRel - 1] == 1
        state.env.ownPoints[fromRel - 1] -= 1
        if isHit {
            state.env.oppPoints[toRel - 1] = 0
            state.env.oppBar += 1
        }
        state.env.ownPoints[toRel - 1] += 1
        remaining.remove(at: dieIdx)
        steps.append(BackgammonStep(from: Int8(fromRel), to: Int8(toRel), die: UInt8(die), isHit: isHit))
        updatePhaseAfterStep(roll: roll, steps: steps, remaining: remaining, state: &state)
    }

    private static func applyBarDrop(
        to dest: PlayStrategyBackgammonPoint,
        rawUCI: String,
        to state: inout PlayStrategyBackgammonReplayState
    ) throws(PlayStrategyBotError) {
        guard case .awaitingMoves(let roll, var steps, var remaining) = state.phase else {
            throw .illegalMove(move: rawUCI, detail: "bar drop without active dice roll")
        }
        let toRel = dest.relativePoint(for: state.env.sideToMove)
        let die = 25 - toRel
        guard (1 ... 6).contains(die),
              let dieIdx = remaining.firstIndex(of: UInt8(die)),
              state.env.ownBar > 0,
              state.env.oppPoints[toRel - 1] <= 1
        else {
            throw .illegalMove(move: rawUCI, detail: "illegal bar drop to \(toRel)")
        }
        let isHit = state.env.oppPoints[toRel - 1] == 1
        state.env.ownBar -= 1
        if isHit {
            state.env.oppPoints[toRel - 1] = 0
            state.env.oppBar += 1
        }
        state.env.ownPoints[toRel - 1] += 1
        remaining.remove(at: dieIdx)
        steps.append(BackgammonStep(from: 25, to: Int8(toRel), die: UInt8(die), isHit: isHit))
        updatePhaseAfterStep(roll: roll, steps: steps, remaining: remaining, state: &state)
    }

    private static func applyLift(
        from orig: PlayStrategyBackgammonPoint,
        explicitDie: Int?,
        rawUCI: String,
        to state: inout PlayStrategyBackgammonReplayState
    ) throws(PlayStrategyBotError) {
        guard case .awaitingMoves(let roll, var steps, var remaining) = state.phase else {
            throw .illegalMove(move: rawUCI, detail: "bear-off lift without active dice roll")
        }
        let fromRel = orig.relativePoint(for: state.env.sideToMove)
        guard state.env.allOwnInHome,
              (1 ... 6).contains(fromRel),
              state.env.ownPoints[fromRel - 1] > 0,
              let dieIdx = resolveLiftDieIndex(
                  fromRel: fromRel, explicitDie: explicitDie, env: state.env, remaining: remaining
              )
        else {
            throw .illegalMove(move: rawUCI, detail: "illegal bear-off lift from \(fromRel)")
        }
        let usedDie = remaining.remove(at: dieIdx)
        state.env.ownPoints[fromRel - 1] -= 1
        state.env.ownBorneOff += 1
        steps.append(BackgammonStep(from: Int8(fromRel), to: 0, die: usedDie, isHit: false))
        updatePhaseAfterStep(roll: roll, steps: steps, remaining: remaining, state: &state)
    }
}

extension PlayStrategyBackgammonCodec {
    private static func resolveLiftDieIndex(
        fromRel: Int,
        explicitDie: Int?,
        env: BackgammonNardeEnv,
        remaining: [UInt8]
    ) -> Int? {
        let highest = highestHomePoint(in: env)
        if let explicitDie {
            guard let idx = remaining.firstIndex(of: UInt8(explicitDie)) else { return nil }
            return (explicitDie == fromRel || (explicitDie > fromRel && fromRel == highest)) ? idx : nil
        }
        if let exact = remaining.firstIndex(of: UInt8(fromRel)) { return exact }
        guard fromRel == highest else { return nil }
        var bestIdx: Int?
        var bestDie: UInt8 = 255
        for (idx, die) in remaining.enumerated() where Int(die) > fromRel && die < bestDie {
            bestDie = die
            bestIdx = idx
        }
        return bestIdx
    }

    private static func updatePhaseAfterStep(
        roll: BackgammonDiceRoll,
        steps: [BackgammonStep],
        remaining: [UInt8],
        state: inout PlayStrategyBackgammonReplayState
    ) {
        if state.env.ownBorneOff == BackgammonNardeEnv.checkersPerSide
            || remaining.isEmpty
            || !hasPlayableStep(env: state.env, remaining: remaining)
        {
            state.phase = .awaitingEndTurn(roll: roll, playedSteps: steps)
        } else {
            state.phase = .awaitingMoves(roll: roll, playedSteps: steps, remainingDice: remaining)
        }
    }

    private static func hasPlayableStep(env: BackgammonNardeEnv, remaining: [UInt8]) -> Bool {
        let uniqueDice = Set(remaining)
        for die in uniqueDice {
            let d = Int(die)
            if env.ownBar > 0 {
                if env.oppPoints[25 - d - 1] <= 1 { return true }
                continue
            }
            let canBear = env.allOwnInHome
            let highest = canBear ? highestHomePoint(in: env) : 0
            for pt in 1 ... 24 where env.ownPoints[pt - 1] > 0 {
                let target = pt - d
                if target >= 1, env.oppPoints[target - 1] <= 1 { return true }
                if target <= 0, canBear, target == 0 || pt == highest { return true }
            }
        }
        return false
    }

    private static func highestHomePoint(in env: BackgammonNardeEnv) -> Int {
        for pt in stride(from: 6, through: 1, by: -1) where env.ownPoints[pt - 1] > 0 {
            return pt
        }
        return 0
    }

    private static func applyEndTurn(to state: inout PlayStrategyBackgammonReplayState) throws(PlayStrategyBotError) {
        switch state.phase {
        case .awaitingEndTurn, .awaitingMoves:
            try finalizeTurn(&state)
        case .awaitingRoll, .awaitingCubeResponse, .finished:
            throw .illegalMove(move: "endturn", detail: "unexpected endturn in phase \(state.phase)")
        }
    }

    private static func finalizeTurn(_ state: inout PlayStrategyBackgammonReplayState) throws(PlayStrategyBotError) {
        state.env.ply += 1
        if state.env.ownBorneOff == BackgammonNardeEnv.checkersPerSide {
            do {
                state.env = try BackgammonNardeEnv(snapshot: state.env.snapshot)
            } catch {
                throw .invalidPosition("Failed to finalize Backgammon win: \(error)")
            }
            state.turnStartEnv = state.env
            state.phase = .finished
            return
        }
        state.env = state.env.flippedPerspective()
        state.turnStartEnv = state.env
        state.phase = .awaitingRoll
    }

    private static func applyCubeOffer(to state: inout PlayStrategyBackgammonReplayState) throws(PlayStrategyBotError) {
        if case .awaitingEndTurn = state.phase { try finalizeTurn(&state) }
        guard case .awaitingRoll = state.phase else {
            throw .illegalMove(move: "cubeo", detail: "cube offer only legal before rolling")
        }
        let offerer = state.env.sideToMove
        if let owner = state.cubeOwner, owner != offerer {
            throw .illegalMove(move: "cubeo", detail: "player does not own doubling cube")
        }
        state.phase = .awaitingCubeResponse(offeredBy: offerer)
    }

    private static func applyCubeAccept(to state: inout PlayStrategyBackgammonReplayState) throws(PlayStrategyBotError) {
        guard case .awaitingCubeResponse(let offerer) = state.phase else {
            throw .illegalMove(move: "cubey", detail: "no pending cube offer to accept")
        }
        state.env.doublingCube = min(64, state.env.doublingCube * 2)
        state.cubeOwner = offerer.opponent
        state.phase = .awaitingRoll
    }

    private static func applyCubeReject(to state: inout PlayStrategyBackgammonReplayState) throws(PlayStrategyBotError) {
        guard case .awaitingCubeResponse(let offerer) = state.phase else {
            throw .illegalMove(move: "cuben", detail: "no pending cube offer to reject")
        }
        state.env.outcome = .won(winner: offerer, kind: .single, points: state.env.doublingCube)
        state.phase = .finished
    }
}
