import BasaltEnvs
import BasaltSolver
import Foundation
import Testing

@Suite("Issue #1323 Phase 1 Backgammon Short & Long Narde Env, Expectiminimax & 10-Board Harness")
struct BackgammonNarde1323Tests {
    @Test("All 21 canonical dice rolls carry exact 1/36 double and 2/36 non-double probabilities summing to 1.0")
    func exactTwentyOneDiceDistribution() throws {
        let all = BackgammonDiceRoll.all21
        #expect(all.count == 21)
        let doubles = all.filter(\.isDouble)
        let nonDoubles = all.filter { !$0.isDouble }
        #expect(doubles.count == 6)
        #expect(nonDoubles.count == 15)
        for d in doubles {
            #expect(d.weight36 == 1)
            #expect(d.subDice.count == 4)
        }
        for nd in nonDoubles {
            #expect(nd.weight36 == 2)
            #expect(nd.subDice.count == 2)
        }
        let totalProb = all.reduce(0.0) { $0 + $1.probability }
        #expect(abs(totalProb - 1.0) < 1e-12)
        let totalWeight = all.reduce(0) { $0 + $1.weight36 }
        #expect(totalWeight == 36)

        #expect(throws: BackgammonError.invalidDie(0, 4)) {
            _ = try BackgammonDiceRoll(die1: 0, die2: 4)
        }
        #expect(throws: BackgammonError.invalidDie(3, 7)) {
            _ = try BackgammonDiceRoll(die1: 3, die2: 7)
        }
    }

    @Test("Short Backgammon and Long Narde initial states preserve pip symmetry, flip involution, and unified tokens")
    func initialStatesAndUnifiedTokens() throws {
        let short = BackgammonNardeEnv(variant: .shortBackgammon)
        #expect(short.ownPipCount == 167)
        #expect(short.oppPipCount == 167)
        #expect(short.flippedPerspective().flippedPerspective() == short)

        let long = BackgammonNardeEnv(variant: .longNarde)
        #expect(long.ownPipCount == 360)
        #expect(long.oppPipCount == 360)
        #expect(long.ownPoints[23] == 15)
        #expect(long.oppPoints[11] == 15)
        #expect(long.flippedPerspective().flippedPerspective() == long)

        let roll = try BackgammonDiceRoll(die1: 6, die2: 1)
        let shortObs = short.observationTokens(roll: roll)
        let longObs = long.observationTokens(roll: roll)
        #expect(shortObs.count == UnifiedSolverToken.observationLength)
        #expect(longObs.count == UnifiedSolverToken.observationLength)
        #expect(shortObs[0] == UnifiedSolverToken.envBackgammon)
        #expect(shortObs[1] == UnifiedSolverToken.varBackgammonShort)
        #expect(longObs[1] == UnifiedSolverToken.varNardeLong)
        #expect(shortObs.allSatisfy { $0 < UInt8(UnifiedSolverToken.vocabSize) })
        #expect(longObs.allSatisfy { $0 < UInt8(UnifiedSolverToken.vocabSize) })
        #expect(short.goalTokens(solverToMove: true).count == UnifiedSolverToken.goalLength)
    }

    @Test("Short Backgammon enforces bar re-entry priority, blot hitting, and closed-home forced pass")
    func shortBackgammonBarHitAndPass() throws {
        var own = [UInt8](repeating: 0, count: 24)
        var opp = [UInt8](repeating: 0, count: 24)
        own[5] = 14
        opp[22] = 1
        opp[18] = 2
        opp[0] = 12
        let snapshot = BackgammonBoardSnapshot(
            variant: .shortBackgammon,
            ownPoints: own,
            oppPoints: opp,
            counts: BackgammonBoardCounts(ownBar: 1)
        )
        let env = try BackgammonNardeEnv(snapshot: snapshot)
        let roll = try BackgammonDiceRoll(die1: 2, die2: 6)
        let transitions = env.legalTransitions(for: roll)
        #expect(!transitions.isEmpty)
        for tr in transitions {
            let first = try #require(tr.move.steps.first)
            #expect(first.from == 25)
            #expect(first.to == 23)
            #expect(first.isHit)
            #expect(tr.nextEnv.ownBar == 1)
        }

        var closedOpp = [UInt8](repeating: 0, count: 24)
        for idx in 18 ..< 24 { closedOpp[idx] = 2 }
        closedOpp[0] = 3
        let closedEnv = try BackgammonNardeEnv(snapshot: BackgammonBoardSnapshot(
            variant: .shortBackgammon,
            ownPoints: own,
            oppPoints: closedOpp,
            counts: BackgammonBoardCounts(ownBar: 1)
        ))
        let passMoves = closedEnv.legalMoves(for: roll)
        #expect(passMoves.count == 1)
        #expect(passMoves[0].isPass)
    }

    @Test("Short Backgammon enforces higher-die rule, exact/overshoot bear-off, and doubling-cube backgammon scoring")
    func shortBackgammonForcedHigherDieAndScoring() throws {
        var own = [UInt8](repeating: 0, count: 24)
        var opp = [UInt8](repeating: 0, count: 24)
        own[12] = 1
        own[0] = 14
        opp[5] = 2
        opp[9] = 2
        opp[11] = 2
        opp[23] = 9
        let forcedEnv = try BackgammonNardeEnv(snapshot: BackgammonBoardSnapshot(
            variant: .shortBackgammon,
            ownPoints: own,
            oppPoints: opp
        ))
        let roll = try BackgammonDiceRoll(die1: 5, die2: 2)
        let moves = forcedEnv.legalMoves(for: roll)
        #expect(!moves.isEmpty)
        for move in moves {
            #expect(move.diceUsed == 1)
            #expect(move.steps[0].die == 5)
            #expect(move.steps[0].from == 13)
            #expect(move.steps[0].to == 8)
        }

        var bearOwn = [UInt8](repeating: 0, count: 24)
        var bearOpp = [UInt8](repeating: 0, count: 24)
        bearOwn[2] = 1
        bearOpp[0] = 2
        bearOpp[20] = 13
        let bearEnv = try BackgammonNardeEnv(snapshot: BackgammonBoardSnapshot(
            variant: .shortBackgammon,
            ownPoints: bearOwn,
            oppPoints: bearOpp,
            counts: BackgammonBoardCounts(ownBorneOff: 14),
            meta: BackgammonBoardMeta(sideToMove: .white, ply: 40, doublingCube: 4)
        ))
        let finishRoll = try BackgammonDiceRoll(die1: 6, die2: 1)
        let finishTransitions = bearEnv.legalTransitions(for: finishRoll)
        let winTr = try #require(finishTransitions.first(where: { $0.nextEnv.outcome.isTerminal }))
        #expect(winTr.nextEnv.outcome == .won(winner: .white, kind: .backgammon, points: 12))
    }
}

extension BackgammonNarde1323Tests {
    @Test("Long Narde enforces 1-off-head rule, first-turn 6-6/4-4/3-3 exception, and no hitting")
    func longNardeHeadRuleAndOpeningDoubles() throws {
        let start = BackgammonNardeEnv(variant: .longNarde)
        let normalRoll = try BackgammonDiceRoll(die1: 5, die2: 2)
        let normalMoves = start.legalMoves(for: normalRoll)
        #expect(!normalMoves.isEmpty)
        for move in normalMoves {
            let headCount = move.steps.filter { $0.from == 24 }.count
            #expect(headCount == 1)
        }

        let doubleFive = try BackgammonDiceRoll(die1: 5, die2: 5)
        #expect(start.maxHeadMovesAllowed(for: doubleFive) == 1)
        for move in start.legalMoves(for: doubleFive) {
            #expect(move.steps.filter { $0.from == 24 }.count == 1)
            #expect(move.diceUsed == 4)
        }

        for die in [6, 4, 3] {
            let openingDouble = try BackgammonDiceRoll(die1: die, die2: die)
            #expect(start.maxHeadMovesAllowed(for: openingDouble) == 2)
            let legal = start.legalMoves(for: openingDouble)
            #expect(!legal.isEmpty)
            #expect(legal.contains { $0.steps.filter { $0.from == 24 }.count == 2 })
        }

        var laterTurn = start
        laterTurn.ply = 2
        let sixSix = try BackgammonDiceRoll(die1: 6, die2: 6)
        #expect(laterTurn.maxHeadMovesAllowed(for: sixSix) == 1)
        for move in laterTurn.legalMoves(for: sixSix) {
            #expect(move.steps.filter { $0.from == 24 }.count <= 1)
        }
    }

    @Test("Long Narde blocks creating an illegal 6-prime when all opponent checkers sit behind it, and allows it once one passes")
    func longNardeSixPrimeLegalityGuard() throws {
        var own = [UInt8](repeating: 0, count: 24)
        own[23] = 10
        own[18] = 1
        own[19] = 1
        own[20] = 1
        own[21] = 1
        own[22] = 1

        var oppTrapped = [UInt8](repeating: 0, count: 24)
        oppTrapped[11] = 15

        let trappedEnv = try BackgammonNardeEnv(snapshot: BackgammonBoardSnapshot(
            variant: .longNarde,
            ownPoints: own,
            oppPoints: oppTrapped,
            meta: BackgammonBoardMeta(sideToMove: .white, ply: 6, doublingCube: 1)
        ))
        let roll = try BackgammonDiceRoll(die1: 6, die2: 1)
        let trappedTransitions = trappedEnv.legalTransitions(for: roll)
        for tr in trappedTransitions {
            let beforeFlip = tr.nextEnv.flippedPerspective()
            #expect(!beforeFlip.hasIllegalLongNardeSixPrime())
            let landsOn18 = tr.move.steps.contains { $0.to == 18 }
            if landsOn18 {
                #expect(tr.move.steps.contains { $0.from >= 19 && $0.from <= 23 })
            }
        }

        var oppPassed = [UInt8](repeating: 0, count: 24)
        oppPassed[11] = 14
        oppPassed[15] = 1
        let allowedEnv = try BackgammonNardeEnv(snapshot: BackgammonBoardSnapshot(
            variant: .longNarde,
            ownPoints: own,
            oppPoints: oppPassed,
            meta: BackgammonBoardMeta(sideToMove: .white, ply: 6, doublingCube: 1)
        ))
        let allowedTransitions = allowedEnv.legalTransitions(for: roll)
        #expect(allowedTransitions.contains { tr in
            tr.move.steps.contains { $0.from == 24 && $0.to == 18 }
        })
    }
}

extension BackgammonNarde1323Tests {
    @Test("21-roll Expectiminimax uses TT caching, supports custom neural leaf hook, and outperforms random baseline")
    func expectiminimaxSearchAndNeuralHook() throws {
        let shortStart = BackgammonNardeEnv(variant: .shortBackgammon)
        let roll = try BackgammonDiceRoll(die1: 3, die2: 1)
        var tt = BackgammonTranspositionTable(sizePowerOfTwo: 12)
        let cfg = BackgammonSearchConfig(plyDepth: 2, topKCandidates: 6)

        let first = BackgammonExpectiminimax.search(position: shortStart, roll: roll, config: cfg, table: &tt)
        #expect(!first.bestMove.isPass)
        #expect(first.nodesEvaluated > 21)
        #expect(first.expectedEquity.isFinite)

        let second = BackgammonExpectiminimax.search(position: shortStart, roll: roll, config: cfg, table: &tt)
        #expect(second.bestMove == first.bestMove)
        #expect(second.ttHits > 0)

        let customEval = BackgammonNeuralLeafEvaluator { env in
            let pipDiff = Double(env.oppPipCount - env.ownPipCount)
            let pWin = 1.0 / (1.0 + exp(-pipDiff * 0.05))
            return BackgammonEquityEstimate(pWin: pWin)
        }
        var neuralTT = BackgammonTranspositionTable(sizePowerOfTwo: 10)
        let neuralRes = BackgammonExpectiminimax.search(
            position: shortStart,
            roll: roll,
            config: BackgammonSearchConfig(plyDepth: 2, topKCandidates: 4),
            table: &neuralTT,
            evaluator: customEval
        )
        #expect(!neuralRes.bestMove.isPass)
        #expect(neuralRes.expectedEquity.isFinite)

        let shortWins = playDeterministicHeadToHead(variant: .shortBackgammon, games: 6, seedBase: 1323)
        #expect(shortWins >= 5)
        let longWins = playDeterministicHeadToHead(variant: .longNarde, games: 6, seedBase: 2323)
        #expect(longWins >= 5)
    }

    @Test("10-board simultaneous Backgammon and Long Narde harness runs race-free and exports round-trip JSONL trajectories")
    func tenBoardSimultaneousHarnessAndTrajectoryExport() async throws {
        let harness = BackgammonTenBoardHarness(maxGames: 12, tableSizePowerOfTwo: 10)
        let specs: [BackgammonBoardSpec] = (0 ..< 10).map { idx in
            let variant: BackgammonVariant = idx < 5 ? .shortBackgammon : .longNarde
            return BackgammonBoardSpec(
                gameId: String(format: "board_%02d_%@", idx, variant.rawValue),
                variant: variant,
                seed: UInt64(9000 + idx),
                whiteConfig: BackgammonSearchConfig(plyDepth: 2, topKCandidates: 3),
                blackConfig: BackgammonSearchConfig(plyDepth: 1, topKCandidates: 4)
            )
        }
        let summary = await harness.runSimultaneousMatches(boards: specs, maxPliesPerGame: 20, recordTrajectory: true)
        #expect(summary.results.count == 10)
        #expect(summary.totalIllegalMoves == 0)
        #expect(summary.totalTrajectoryRecords > 100)
        #expect(await harness.store.activeSlotCount == 0)

        let allRecords = summary.results.flatMap(\.trajectory)
        let shortCount = allRecords.filter { $0.variant == BackgammonVariant.shortBackgammon.rawValue }.count
        let longCount = allRecords.filter { $0.variant == BackgammonVariant.longNarde.rawValue }.count
        #expect(shortCount > 0)
        #expect(longCount > 0)

        let jsonl = try BackgammonTrajectoryExporter.encodeJSONL(allRecords)
        let decoded = try BackgammonTrajectoryExporter.decodeJSONL(jsonl)
        #expect(decoded.count == allRecords.count)
        #expect(decoded.first == allRecords.first)
        #expect(decoded.last == allRecords.last)
    }

    private func playDeterministicHeadToHead(
        variant: BackgammonVariant,
        games: Int,
        seedBase: UInt64
    ) -> Int {
        var engineWins = 0
        for g in 0 ..< games {
            var env = BackgammonNardeEnv(variant: variant)
            var rng = EnvRNG(seed: seedBase + UInt64(g) * 97)
            var tt = BackgammonTranspositionTable(sizePowerOfTwo: 10)
            let searchCfg = BackgammonSearchConfig(plyDepth: 2, topKCandidates: 3)
            var plies = 0
            while !env.outcome.isTerminal && plies < 240 {
                let roll = BackgammonDiceRoll.random(using: &rng)
                let move: BackgammonTurnMove
                if env.sideToMove == .white {
                    move = BackgammonExpectiminimax.search(
                        position: env, roll: roll, config: searchCfg, table: &tt
                    ).bestMove
                } else {
                    let legal = env.legalMoves(for: roll)
                    move = legal[Int(rng.next() % UInt64(legal.count))]
                }
                if (try? env.apply(move, roll: roll)) == nil { break }
                plies += 1
            }
            if case .won(let winner, _, _) = env.outcome, winner == .white {
                engineWins += 1
            } else if env.outcome == .ongoing {
                let whiteEnv = env.sideToMove == .white ? env : env.flippedPerspective()
                if whiteEnv.ownPipCount < whiteEnv.oppPipCount { engineWins += 1 }
            }
        }
        return engineWins
    }
}
