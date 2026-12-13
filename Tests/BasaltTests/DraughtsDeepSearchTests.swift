import BasaltEnvs
import BasaltSolver
import Testing

@Suite("Deep bitboard tactical engine for Draughts100 and Checkers with 10-board simultaneous play")
struct DraughtsDeepSearchTests {
    static func bits64(_ squares: [Int]) -> UInt64 {
        squares.reduce(0) { $0 | (UInt64(1) << UInt64($1)) }
    }

    static func bits32(_ squares: [Int]) -> UInt32 {
        squares.reduce(0) { $0 | (UInt32(1) << UInt32($1)) }
    }

    @Test("Evaluators scale king values from middlegame to endgame and score positional advantages accurately")
    func evaluatorsScaleAndScorePositionally() {
        #expect(Draughts100Evaluator.kingValue(totalPieces: 40) == 320)
        #expect(Draughts100Evaluator.kingValue(totalPieces: 8) == 380)
        #expect(CheckersEvaluator.kingValue(totalPieces: 24) == 165)
        #expect(CheckersEvaluator.kingValue(totalPieces: 6) == 195)

        let d100Start = Draughts100()
        #expect(abs(Draughts100Evaluator.evaluate(d100Start)) <= 10)
        let d100Center = Draughts100(
            ownMen: Self.bits64([22, 27, 2]), ownKings: 0,
            opponentMen: Self.bits64([40, 39, 49]), opponentKings: 0)
        #expect(Draughts100Evaluator.evaluate(d100Center) > 40)

        let d100Breakthrough = Draughts100(
            ownMen: Self.bits64([42]), ownKings: 0,
            opponentMen: Self.bits64([48]), opponentKings: 0)
        #expect(Draughts100Evaluator.evaluate(d100Breakthrough) > 60)

        let cStart = Checkers()
        #expect(abs(CheckersEvaluator.evaluate(cStart)) <= 10)
        let cBridgeCenter = Checkers(
            ownMen: Self.bits32([1, 3, 13, 14]), ownKings: 0,
            opponentMen: Self.bits32([24, 23, 31, 15]), opponentKings: 0)
        #expect(CheckersEvaluator.evaluate(cBridgeCenter) > 40)

        let cKingAdvantage = Checkers(
            ownMen: 0, ownKings: Self.bits32([13, 14]),
            opponentMen: 0, opponentKings: Self.bits32([31]))
        #expect(CheckersEvaluator.evaluate(cKingAdvantage) > 200)
    }

    @Test("Transposition table normalizes mate distances, honors exact/lower/upper bounds, and enforces power-of-2 capacity")
    func transpositionTableBoundsAndMateNormalization() {
        var tt = DraughtsTranspositionTable(capacity: 1000)
        #expect(tt.capacity == 1024)

        let winAtPly4 = DraughtsTranspositionTable.winScore - 4
        tt.store(key: 0xDEAD_BEEF, score: winAtPly4, bestAction: 42, depth: 6, ply: 4, bound: .exact)
        let probeSame = tt.probe(key: 0xDEAD_BEEF, depth: 6, ply: 4, alpha: -1000, beta: 1000)
        #expect(probeSame.hit && probeSame.usable)
        #expect(probeSame.score == winAtPly4)
        #expect(probeSame.bestAction == 42)

        let probeShallower = tt.probe(key: 0xDEAD_BEEF, depth: 6, ply: 2, alpha: -1000, beta: 1000)
        #expect(probeShallower.hit && probeShallower.usable)
        #expect(probeShallower.score == DraughtsTranspositionTable.winScore - 2)

        tt.store(key: 0x1234_5678, score: 120, bestAction: 7, depth: 5, ply: 1, bound: .lower)
        #expect(tt.probe(key: 0x1234_5678, depth: 5, ply: 1, alpha: 0, beta: 100).usable)
        #expect(!tt.probe(key: 0x1234_5678, depth: 5, ply: 1, alpha: 0, beta: 150).usable)

        tt.store(key: 0x8765_4321, score: -90, bestAction: 9, depth: 5, ply: 1, bound: .upper)
        #expect(tt.probe(key: 0x8765_4321, depth: 5, ply: 1, alpha: -80, beta: 50).usable)
        #expect(!tt.probe(key: 0x8765_4321, depth: 5, ply: 1, alpha: -120, beta: 50).usable)
    }

    @Test("Draughts100 deep search solves verified forced wins, majority captures, flying-king traps, and avoids repetition")
    func draughts100TacticalPuzzlesAndRepetition() throws {
        let cfg = DraughtsSearchConfig(maxDepth: 12, timeLimit: .milliseconds(150))

        let majorityWin = try Draughts100(pdn: "W:W32:B18,28")
        let forcedLine = try #require(Draughts100ForcedWinSolver.forcedWinActions(from: majorityWin, maxTurns: 5))
        let resMaj = DraughtsDeepSearch.search(majorityWin, config: cfg)
        #expect(resMaj.bestAction == forcedLine[0])
        #expect(resMaj.score >= DraughtsTranspositionTable.winThreshold)

        let trap = try Draughts100(pdn: "W:W17,K16:B6")
        let trapExpected = try trap.action(pdnHop: "16-11")
        let resTrap = DraughtsDeepSearch.search(trap, config: cfg)
        #expect(resTrap.bestAction == trapExpected)
        #expect(resTrap.score >= DraughtsTranspositionTable.winThreshold)

        let multiJump = try Draughts100(pdn: "W:W31,35:B26,30,19")
        let resJump = DraughtsDeepSearch.search(multiJump, config: cfg)
        #expect(resJump.bestAction == (try multiJump.action(pdnHop: "35x24")))

        let promo = try Draughts100(pdn: "W:W7:B16")
        let resPromo = DraughtsDeepSearch.search(promo, config: cfg)
        let promoMove = try #require(resPromo.bestAction)
        #expect(promo.legalMask.contains(promoMove))
        #expect(resPromo.score > 150)

        let repPos = try Draughts100(pdn: "W:WK46,K47:BK4")
        let repeatMove = try repPos.action(pdnHop: "46-41")
        var afterRepeat = repPos
        _ = try afterRepeat.step(repeatMove)
        let repeatHash = DraughtsDeepSearch.repetitionHash(for: afterRepeat)
        let resNoRep = DraughtsDeepSearch.search(repPos, config: cfg, historyHashes: [repeatHash, repeatHash])
        let chosen = try #require(resNoRep.bestAction)
        #expect(chosen != repeatMove)
        #expect(resNoRep.score > 150)
    }

    @Test("Checkers deep search solves verified forced wins, multi-jumps, endgames, and avoids repetition")
    func checkersTacticalPuzzlesAndRepetition() throws {
        let cfg = DraughtsSearchConfig(maxDepth: 14, timeLimit: .milliseconds(150))

        let trapPos = Checkers(
            ownMen: 0, ownKings: Self.bits32([1, 14]),
            opponentMen: 0, opponentKings: Self.bits32([0]))
        let forcedLine = try #require(CheckersForcedWinSolver.forcedWinActions(from: trapPos, maxTurns: 5))
        let resTrap = DraughtsDeepSearch.search(trapPos, config: cfg)
        #expect(resTrap.bestAction == forcedLine[0])
        #expect(resTrap.score >= DraughtsTranspositionTable.winThreshold)

        let multiJump = Checkers(
            ownMen: Self.bits32([1, 3]), ownKings: 0,
            opponentMen: Self.bits32([5, 13, 31]), opponentKings: 0)
        let resJump = DraughtsDeepSearch.search(multiJump, config: cfg)
        let firstJump = try #require(resJump.bestAction)
        #expect(multiJump.legalMask.contains(firstJump))
        var afterJump = multiJump
        let jumpStep = try afterJump.step(firstJump)
        #expect(!jumpStep.sideToMoveChanged)
        #expect(resJump.score > 150)

        let endgameWin = Checkers(
            ownMen: Self.bits32([25]), ownKings: Self.bits32([14]),
            opponentMen: Self.bits32([19]), opponentKings: 0)
        let resEndgame = DraughtsDeepSearch.search(endgameWin, config: cfg)
        #expect(resEndgame.score > 150)

        let repPos = Checkers(
            ownMen: 0, ownKings: Self.bits32([13, 18]),
            opponentMen: 0, opponentKings: Self.bits32([28]))
        let firstLegal = try #require(repPos.legalMask.action(atRank: 0))
        var afterFirst = repPos
        _ = try afterFirst.step(firstLegal)
        let repHash = DraughtsDeepSearch.repetitionHash(for: afterFirst)
        let resNoRep = DraughtsDeepSearch.search(repPos, config: cfg, historyHashes: [repHash, repHash])
        let avoided = try #require(resNoRep.bestAction)
        #expect(avoided != firstLegal)
        #expect(resNoRep.score > 100)
    }
}

extension DraughtsDeepSearchTests {
    @Test("Draughts100 deep search dominates naive depth-3 material baseline in 6-game head-to-head match")
    func draughts100HeadToHeadGauntlet() throws {
        let openings = try DraughtsMatchHarness.draughts100BalancedOpenings()
        var totalScore = 0.0
        var losses = 0
        var totalDepth = 0
        var totalMoves = 0
        var decisionDepth = 0
        var decisionMoves = 0
        var totalNodes = 0
        var totalSec = 0.0

        for opening in openings {
            for deepIsWhite in [true, false] {
                let outcome = try DraughtsMatchHarness.playDraughts100Match(
                    start: opening, deepIsWhite: deepIsWhite, timeLimit: .milliseconds(30))
                totalScore += outcome.deepScore
                if outcome.deepScore == 0.0 { losses += 1 }
                totalDepth += outcome.totalDepth
                totalMoves += outcome.deepMoves
                decisionDepth += outcome.decisionDepth
                decisionMoves += outcome.decisionMoves
                totalNodes += outcome.totalNodes
                totalSec += outcome.totalSeconds
            }
        }
        let avgDepth = totalMoves > 0 ? ((Double(totalDepth) / Double(totalMoves)) * 100).rounded() / 100 : 0
        let decDepth = decisionMoves > 0 ? ((Double(decisionDepth) / Double(decisionMoves)) * 100).rounded() / 100 : 0
        let nps = totalSec > 0 ? Int(Double(totalNodes) / totalSec) : 0
        print(
            "Draughts100 H2H (6 games, 30ms/move): score=\(totalScore)/6.0 losses=\(losses) "
                + "decisionAvgDepth=\(decDepth) allMovesAvgDepth=\(avgDepth) nps=\(nps)")
        #expect(losses == 0)
        #expect(totalScore >= 4.5)
        #expect(decDepth >= 2.5)
    }

    @Test("Checkers deep search dominates naive depth-3 material baseline in 6-game head-to-head match")
    func checkersHeadToHeadGauntlet() throws {
        let ballots = Array(CheckersBallots.standard156().prefix(3))
        var totalScore = 0.0
        var losses = 0
        var totalDepth = 0
        var totalMoves = 0
        var decisionDepth = 0
        var decisionMoves = 0
        var totalNodes = 0
        var totalSec = 0.0

        for ballot in ballots {
            for deepIsWhite in [true, false] {
                let outcome = try DraughtsMatchHarness.playCheckersMatch(
                    start: ballot.start, deepIsWhite: deepIsWhite, timeLimit: .milliseconds(30))
                totalScore += outcome.deepScore
                if outcome.deepScore == 0.0 { losses += 1 }
                totalDepth += outcome.totalDepth
                totalMoves += outcome.deepMoves
                decisionDepth += outcome.decisionDepth
                decisionMoves += outcome.decisionMoves
                totalNodes += outcome.totalNodes
                totalSec += outcome.totalSeconds
            }
        }
        let avgDepth = totalMoves > 0 ? ((Double(totalDepth) / Double(totalMoves)) * 100).rounded() / 100 : 0
        let decDepth = decisionMoves > 0 ? ((Double(decisionDepth) / Double(decisionMoves)) * 100).rounded() / 100 : 0
        let nps = totalSec > 0 ? Int(Double(totalNodes) / totalSec) : 0
        print(
            "Checkers H2H (6 games, 30ms/move): score=\(totalScore)/6.0 losses=\(losses) "
                + "decisionAvgDepth=\(decDepth) allMovesAvgDepth=\(avgDepth) nps=\(nps)")
        #expect(losses == 0)
        #expect(totalScore >= 4.5)
        #expect(decDepth >= 3.0)
    }

    @Test("Multi-board engine scales clock budgets cleanly and enforces LRU table cap")
    func multiBoardClockScalingAndLRU() async {
        let single = DraughtsMultiBoardEngine.scaledTimeLimit(base: .milliseconds(100), activeGameCount: 1)
        let ten = DraughtsMultiBoardEngine.scaledTimeLimit(base: .milliseconds(100), activeGameCount: 10)
        #expect(single == .milliseconds(100))
        #expect(ten < single)
        #expect(ten >= .milliseconds(5))

        let store = DraughtsTableStore(maxGames: 2, tableCapacity: 256)
        let l1 = await store.checkout(gameId: "g1")
        await store.checkin(gameId: "g1", table: l1.table, epoch: l1.epoch)
        let l2 = await store.checkout(gameId: "g2")
        await store.checkin(gameId: "g2", table: l2.table, epoch: l2.epoch)
        let l3 = await store.checkout(gameId: "g3")
        await store.checkin(gameId: "g3", table: l3.table, epoch: l3.epoch)
        #expect(await store.activeSlotCount == 2)
        #expect(await !store.hasSlot(for: "g1"))
        #expect(await store.hasSlot(for: "g3"))

        let stale = await store.checkout(gameId: "g3")
        await store.finishGame(gameId: "g3")
        await store.checkin(gameId: "g3", table: stale.table, epoch: stale.epoch)
        #expect(await !store.hasSlot(for: "g3"))
    }
}

extension DraughtsDeepSearchTests {
    @Test("Ten simultaneous boards (5 Draughts100 + 5 Checkers) run in parallel with zero corruption and clean TT eviction")
    func tenBoardSimultaneousConcurrencyStress() async throws {
        let engine = DraughtsMultiBoardEngine(maxGames: 16, tableCapacity: 16_384, defaultMaxDepth: 12)
        let meter = DraughtsConcurrencyBarrierMeter(target: 10)
        let ballots = Array(CheckersBallots.standard156().prefix(5))

        let results = try await withThrowingTaskGroup(of: (String, Int, Bool).self) { group in
            for idx in 0 ..< 5 {
                let gameId = "d100-\(idx)"
                group.addTask {
                    let plies = try await Self.runConcurrentDraughts100Board(
                        engine: engine, meter: meter, gameId: gameId, openingIndex: idx)
                    return (gameId, plies, true)
                }
            }
            for idx in 0 ..< 5 {
                let gameId = "chk-\(idx)"
                let start = ballots[idx].start
                group.addTask {
                    let plies = try await Self.runConcurrentCheckersBoard(
                        engine: engine, meter: meter, gameId: gameId, start: start)
                    return (gameId, plies, true)
                }
            }
            var collected: [(String, Int, Bool)] = []
            for try await item in group {
                collected.append(item)
            }
            return collected
        }

        #expect(results.count == 10)
        for (_, plies, legal) in results {
            #expect(legal)
            #expect(plies >= 8)
        }
        #expect(await meter.peak == 10)
        #expect(await meter.currentActive == 0)
        #expect(await engine.store.activeSlotCount == 10)

        for (gameId, _, _) in results {
            await engine.finishGame(gameId: gameId)
        }
        #expect(await engine.store.activeSlotCount == 0)
    }

    private static func runConcurrentDraughts100Board(
        engine: DraughtsMultiBoardEngine,
        meter: DraughtsConcurrencyBarrierMeter,
        gameId: String,
        openingIndex: Int
    ) async throws -> Int {
        var pos = Draughts100()
        if let first = pos.legalMask.action(atRank: openingIndex % max(1, pos.legalMask.count)) {
            _ = try pos.step(first)
        }
        var history: [UInt64] = [DraughtsDeepSearch.repetitionHash(for: pos)]
        var plies = 0
        for stepIdx in 0 ..< 16 where pos.outcome == .ongoing {
            if stepIdx == 0 {
                await meter.enterAtBarrier()
            } else {
                await meter.enter()
            }
            let req = Draughts100MoveRequest(
                gameId: gameId,
                position: pos,
                historyHashes: history,
                baseTimeLimit: .milliseconds(35),
                activeGameCount: 10,
                maxDepth: 10)
            let res = await engine.selectDraughts100Move(request: req)
            await meter.leave()
            let action = try #require(res.bestAction)
            #expect(pos.legalMask.contains(action))
            let beforeTotal = (pos.ownMen | pos.ownKings | pos.opponentMen | pos.opponentKings).nonzeroBitCount
            let step = try pos.step(action)
            let afterTotal = (pos.ownMen | pos.ownKings | pos.opponentMen | pos.opponentKings).nonzeroBitCount
            #expect(afterTotal <= beforeTotal)
            if step.sideToMoveChanged {
                history.append(DraughtsDeepSearch.repetitionHash(for: pos))
            }
            plies += 1
        }
        return plies
    }

    private static func runConcurrentCheckersBoard(
        engine: DraughtsMultiBoardEngine,
        meter: DraughtsConcurrencyBarrierMeter,
        gameId: String,
        start: Checkers
    ) async throws -> Int {
        var pos = start
        var history: [UInt64] = [DraughtsDeepSearch.repetitionHash(for: pos)]
        var plies = 0
        for stepIdx in 0 ..< 16 where pos.outcome == .ongoing {
            if stepIdx == 0 {
                await meter.enterAtBarrier()
            } else {
                await meter.enter()
            }
            let req = CheckersMoveRequest(
                gameId: gameId,
                position: pos,
                historyHashes: history,
                baseTimeLimit: .milliseconds(35),
                activeGameCount: 10,
                maxDepth: 10)
            let res = await engine.selectCheckersMove(request: req)
            await meter.leave()
            let action = try #require(res.bestAction)
            #expect(pos.legalMask.contains(action))
            let beforeTotal = (pos.ownMen | pos.ownKings | pos.opponentMen | pos.opponentKings).nonzeroBitCount
            let step = try pos.step(action)
            let afterTotal = (pos.ownMen | pos.ownKings | pos.opponentMen | pos.opponentKings).nonzeroBitCount
            #expect(afterTotal <= beforeTotal)
            if step.sideToMoveChanged {
                history.append(DraughtsDeepSearch.repetitionHash(for: pos))
            }
            plies += 1
        }
        return plies
    }
}
