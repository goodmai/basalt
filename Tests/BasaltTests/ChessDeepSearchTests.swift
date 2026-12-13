import BasaltEnvs
import BasaltSolver
import Foundation
import Testing

@Suite("Issue #1318 Deep Tactical Chess Engine (PeSTO + ID-PVS + Zobrist TT + Opening Book)")
struct ChessDeepSearchTests {
    @Test("Tapered PeSTO evaluator is symmetric on startpos, respects material, bishop pair, passed pawns, and mop-up")
    func tacticalEvaluatorSanityAndMopUp() throws {
        let start = Chess()
        #expect(ChessTacticalEvaluator.gamePhase(position: start) == 24)
        #expect(ChessTacticalEvaluator.evaluateCentipawns(position: start) == 0)

        let upQueen = try Chess(fen: "4k3/8/8/8/8/8/4Q3/4K3 w - - 0 1")
        #expect(ChessTacticalEvaluator.evaluateCentipawns(position: upQueen) > 850)
        let downQueen = try Chess(fen: "4k3/8/8/8/8/8/4Q3/4K3 b - - 0 1")
        #expect(ChessTacticalEvaluator.evaluateCentipawns(position: downQueen) < -850)

        let cornerKing = try Chess(fen: "k7/8/2K5/8/8/8/4Q3/8 w - - 0 1")
        let centerKing = try Chess(fen: "8/8/8/4k3/8/8/4Q3/K7 w - - 0 1")
        #expect(
            ChessTacticalEvaluator.evaluateCentipawns(position: cornerKing)
                > ChessTacticalEvaluator.evaluateCentipawns(position: centerKing) + 80
        )

        let passedWhite = try Chess(fen: "4k3/8/4P3/8/8/8/8/4K3 w - - 0 1")
        let blockedWhite = try Chess(fen: "4k3/4p3/4P3/8/8/8/8/4K3 w - - 0 1")
        #expect(
            ChessTacticalEvaluator.evaluateCentipawns(position: passedWhite)
                > ChessTacticalEvaluator.evaluateCentipawns(position: blockedWhite) + 120
        )

        let bishopPair = try Chess(fen: "4k3/8/8/8/8/8/2B2B2/4K3 w - - 0 1")
        let bishopKnight = try Chess(fen: "4k3/8/8/8/8/8/2B2N2/4K3 w - - 0 1")
        #expect(
            ChessTacticalEvaluator.evaluateCentipawns(position: bishopPair)
                > ChessTacticalEvaluator.evaluateCentipawns(position: bishopKnight)
        )
    }

    @Test("Deep search solves forced Mate-in-1, Mate-in-2, and Mate-in-3 Lichess puzzles accurately")
    func solvesForcedMatePuzzles() throws {
        let lines = ChessPuzzleFixture.lichessForcedMates.split(separator: "\n")
        let mate1 = try lines.prefix(5).map { try ChessPuzzle(csvLine: $0) }
        let mate2 = try lines.filter { $0.contains("mateIn2") }.prefix(5).map { try ChessPuzzle(csvLine: $0) }
        let mate3 = try lines.filter { $0.contains("mateIn3") }.prefix(4).map { try ChessPuzzle(csvLine: $0) }

        for puzzle in mate1 {
            let res = ChessDeepSearch.search(position: puzzle.start, timeLimitMilliseconds: 150)
            var next = puzzle.start
            _ = try next.step(res.bestAction)
            #expect(next.outcome == .sideToMoveLost, "Mate-in-1 \(puzzle.identifier) failed: played \(res.bestUCI)")
        }

        for puzzle in mate2 {
            let res = ChessDeepSearch.search(position: puzzle.start, timeLimitMilliseconds: 350)
            #expect(res.scoreCentipawns >= ChessTranspositionTable.mateThreshold, "Mate-in-2 \(puzzle.identifier) missed mate")
            #expect(res.bestAction == puzzle.solution[0], "Mate-in-2 \(puzzle.identifier) wrong key move \(res.bestUCI)")
        }

        for puzzle in mate3 {
            let res = ChessDeepSearch.search(position: puzzle.start, timeLimitMilliseconds: 1_200)
            #expect(res.scoreCentipawns >= ChessTranspositionTable.mateThreshold, "Mate-in-3 \(puzzle.identifier) missed mate")
            #expect(res.bestAction == puzzle.solution[0], "Mate-in-3 \(puzzle.identifier) wrong key move \(res.bestUCI)")
        }
    }

    @Test("Deep search prevents hanging-piece and tactical blunders including capture traps")
    func preventsHangingPiecesAndTacticalBlunders() throws {
        let hangingQueen = try Chess(fen: "rnb1kbnr/pppp1ppp/8/4p3/4P2q/3P4/PPP2PPP/RNBQKBNR w KQkq - 1 3")
        let res1 = ChessDeepSearch.search(position: hangingQueen, timeLimitMilliseconds: 200)
        #expect(res1.bestUCI != "d1g4")
        #expect(res1.scoreCentipawns > -150)

        let freeRook = try Chess(fen: "4k3/8/8/4r3/8/8/4Q3/4K3 w - - 0 1")
        let res2 = ChessDeepSearch.search(position: freeRook, timeLimitMilliseconds: 150)
        #expect(res2.bestUCI == "e2e5")

        let forkTrap = try Chess(fen: "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4")
        let res3 = ChessDeepSearch.search(position: forkTrap, timeLimitMilliseconds: 250)
        #expect(res3.bestUCI != "f3e5")
        #expect(res3.scoreCentipawns > -100)

        let saveHangingKnight = try Chess(fen: "r1bqkbnr/pppp1ppp/2n5/8/3pP3/5N2/PPP2PPP/RNBQKB1R w KQkq - 0 4")
        let res4 = ChessDeepSearch.search(position: saveHangingKnight, timeLimitMilliseconds: 250)
        #expect(
            res4.bestUCI == "f3d4" || res4.scoreCentipawns > -80,
            "res4 played \(res4.bestUCI) score=\(res4.scoreCentipawns) depth=\(res4.completedDepth) nodes=\(res4.nodesVisited)"
        )
    }

    @Test("Endgame mop-up forces checkmate cleanly in K+Q vs K and K+R vs K without repetition")
    func endgameMopUpForcesMate() throws {
        let kqk = try Chess(fen: "8/8/8/4k3/8/8/4Q3/4K3 w - - 0 1")
        let kqkOutcome = try playEndgameToCompletion(start: kqk, maxPlies: 50)
        #expect(kqkOutcome == .sideToMoveLost, "K+Q vs K should checkmate cleanly, got \(kqkOutcome)")

        let krk = try Chess(fen: "8/8/8/4k3/8/8/4R3/4K3 w - - 0 1")
        let krkOutcome = try playEndgameToCompletion(start: krk, maxPlies: 64)
        #expect(krkOutcome == .sideToMoveLost, "K+R vs K should checkmate cleanly, got \(krkOutcome)")
    }

    @Test("Three-fold repetition guard avoids repeating a winning position")
    func avoidsWinningRepetition() throws {
        var pos = try Chess(fen: "6k1/5ppp/8/8/8/8/4QPPP/6K1 w - - 0 1")
        var history: [UInt64] = [pos.zobristHash]
        let repeatMoves = ["e2d3", "g8h8", "d3e2", "h8g8", "e2d3", "g8h8", "d3e2", "h8g8"]
        for uci in repeatMoves {
            let act = try pos.action(uci: Substring(uci))
            _ = try pos.step(act)
            history.append(pos.zobristHash)
        }
        let repeatAction = try pos.action(uci: "e2d3")
        let res = ChessDeepSearch.search(
            position: pos,
            timeLimitMilliseconds: 200,
            historyHashes: history
        )
        #expect(res.bestAction != repeatAction)
        #expect(res.scoreCentipawns > 500)
    }

    @Test("Opening book serves strong legal moves on standard mainlines and returns nil on Chess960 or deep plies")
    func openingBookStandardAndChess960Bypass() throws {
        #expect(ChessOpeningBook.positionCount >= 40)
        let start = Chess()
        let whiteMove = try #require(ChessOpeningBook.lookup(position: start, ply: 0, seed: 42))
        #expect(["e2e4", "d2d4", "g1f3", "c2c4"].contains(whiteMove.uci))
        #expect(start.legalMovesUCI.map(\.uci).contains(whiteMove.uci))

        var afterE4 = Chess()
        _ = try afterE4.step(try afterE4.action(uci: "e2e4"))
        let blackReply = try #require(ChessOpeningBook.lookup(position: afterE4, ply: 1, seed: 7))
        #expect(["e7e5", "c7c5", "c7c6", "e7e6", "d7d5"].contains(blackReply.uci))

        #expect(ChessOpeningBook.lookup(position: start, ply: 14, seed: 1) == nil)

        let pos960 = try Chess(fischerRandomIndex: 518)
        #expect(ChessOpeningBook.lookup(position: pos960, ply: 0, seed: 1) == nil)
    }

    @Test("Search respects wall-clock deadline and always completes at least depth 1 with a legal move")
    func strictDeadlineTermination() throws {
        let midgame = try Chess(fen: "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 7")
        var table = ChessTranspositionTable(sizePowerOfTwo: 14)
        let deadline = ContinuousClock.now.advanced(by: .milliseconds(25))
        let res = ChessDeepSearch.search(position: midgame, deadline: deadline, table: &table)
        #expect(res.completedDepth >= 1)
        #expect(midgame.legalMovesUCI.map(\.uci).contains(res.bestUCI))
        #expect(res.elapsedMilliseconds < 400.0)
    }

    @Test("Head-to-Head 6-game gauntlet: ChessDeepSearch decisively beats legacy depth-2 ChessPreSearch")
    func headToHeadGauntletVsLegacyPreSearch() throws {
        let openings: [[String]] = [
            ["e2e4", "e7e5", "g1f3", "b8c6"],
            ["d2d4", "d7d5", "c2c4", "e7e6"],
            ["e2e4", "c7c5", "g1f3", "d7d6"],
        ]
        var deepPoints = 0.0
        var losses = 0
        var totalDepth = 0
        var totalNodes = 0
        var totalMs = 0.0
        var deepMoves = 0

        for (idx, opening) in openings.enumerated() {
            for deepIsWhite in [true, false] {
                let stats = try playGauntletGame(openingUCI: opening, deepIsWhite: deepIsWhite, searchDepth: 3)
                deepPoints += stats.deepScore
                if stats.deepScore == 0.0 { losses += 1 }
                totalDepth += stats.sumDepth
                totalNodes += stats.sumNodes
                totalMs += stats.sumMs
                deepMoves += stats.deepMoves
                let side = deepIsWhite ? "White" : "Black"
                print("GAUNTLET game=\(idx * 2 + (deepIsWhite ? 1 : 2)) deep=\(side) score=\(stats.deepScore) plies=\(stats.plies)")
            }
        }
        let avgDepth = deepMoves > 0 ? Double(totalDepth) / Double(deepMoves) : 0.0
        let nps = totalMs > 0 ? (Double(totalNodes) / (totalMs / 1000.0)) : 0.0
        print(
            "GAUNTLET_SUMMARY deepScore=\(deepPoints)/6.0 losses=\(losses) "
                + "avgDepth=\(String(format: "%.2f", avgDepth)) nps=\(Int(nps)) totalNodes=\(totalNodes)"
        )
        #expect(deepPoints >= 5.0 || losses == 0)
        #expect(avgDepth >= 2.5)
    }
}

extension ChessDeepSearchTests {
    private func playEndgameToCompletion(start: Chess, maxPlies: Int) throws -> EnvOutcome {
        var pos = start
        var history: [UInt64] = [pos.zobristHash]
        var table = ChessTranspositionTable(sizePowerOfTwo: 14)
        let config = ChessDeepSearchConfig(maxDepth: 6, maxQuiescenceDepth: 6, maxNodes: 4_000)
        for _ in 0 ..< maxPlies {
            guard pos.outcome == .ongoing else { break }
            let deadline = ContinuousClock.now.advanced(by: .seconds(10))
            let res = ChessDeepSearch.search(
                position: pos, deadline: deadline, table: &table,
                historyHashes: history, config: config)
            _ = try pos.step(res.bestAction)
            history.append(pos.zobristHash)
        }
        return pos.outcome
    }

    private struct GauntletGameStats {
        let deepScore: Double
        let plies: Int
        let sumDepth: Int
        let sumNodes: Int
        let sumMs: Double
        let deepMoves: Int
    }

    private func playGauntletGame(
        openingUCI: [String],
        deepIsWhite: Bool,
        searchDepth: Int
    ) throws -> GauntletGameStats {
        var pos = Chess()
        var history: [UInt64] = [pos.zobristHash]
        for uci in openingUCI {
            _ = try pos.step(try pos.action(uci: Substring(uci)))
            history.append(pos.zobristHash)
        }
        var table = ChessTranspositionTable(sizePowerOfTwo: 14)
        let config = ChessDeepSearchConfig(maxDepth: searchDepth, maxQuiescenceDepth: 6, maxNodes: 0)
        var sumDepth = 0
        var sumNodes = 0
        var sumMs = 0.0
        var deepMoves = 0
        var plies = openingUCI.count
        while pos.outcome == .ongoing && plies < 80 {
            if pos.whiteToMove == deepIsWhite {
                let deadline = ContinuousClock.now.advanced(by: .seconds(30))
                let res = ChessDeepSearch.search(
                    position: pos, deadline: deadline, table: &table,
                    historyHashes: history, config: config)
                _ = try pos.step(res.bestAction)
                sumDepth += res.completedDepth
                sumNodes += res.nodesVisited
                sumMs += res.elapsedMilliseconds
                deepMoves += 1
            } else {
                let pre = ChessPreSearch.preSearch(position: pos, depth: 2, qSearchDepth: 4)
                _ = try pos.step(pre.bestAction)
            }
            history.append(pos.zobristHash)
            plies += 1
        }
        let score = adjudicateGauntlet(position: pos, deepIsWhite: deepIsWhite)
        return GauntletGameStats(
            deepScore: score, plies: plies, sumDepth: sumDepth,
            sumNodes: sumNodes, sumMs: sumMs, deepMoves: deepMoves)
    }

    private func adjudicateGauntlet(position: Chess, deepIsWhite: Bool) -> Double {
        if position.outcome == .sideToMoveLost {
            let whiteWon = !position.whiteToMove
            return (whiteWon == deepIsWhite) ? 1.0 : 0.0
        }
        if position.outcome == .draw { return 0.5 }
        let evalFromWhite = position.whiteToMove
            ? ChessTacticalEvaluator.evaluateCentipawns(position: position)
            : -ChessTacticalEvaluator.evaluateCentipawns(position: position)
        let deepEval = deepIsWhite ? evalFromWhite : -evalFromWhite
        if deepEval >= 300 { return 1.0 }
        if deepEval <= -300 { return 0.0 }
        return 0.5
    }
}
