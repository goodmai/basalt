import BasaltEnvs
import BasaltSolver
import Foundation
import Testing

@Suite("Issue #1322 Trained TS-21 Chess NNUE, GM Alpha-Beta Pruning, and Rating-Aware AutoMatch")
struct TrainedChessNNUEAndSearchTests {
    @Test("Chess.applyingNullMove preserves piece layout, clears en passant, flips turn, and updates Zobrist hash")
    func applyingNullMovePreservesBoardAndFlipsSide() throws {
        let pos = try Chess(fen: "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 2")
        #expect(pos.whiteToMove)
        #expect(pos.enPassantSquare >= 0)

        let afterNull = pos.applyingNullMove()
        #expect(!afterNull.whiteToMove)
        #expect(afterNull.enPassantSquare < 0)
        #expect(afterNull.pieceCount == pos.pieceCount)
        #expect(afterNull.materialCentipawns == -pos.materialCentipawns)
        #expect(afterNull.fastZobristHash != pos.fastZobristHash)

        let back = afterNull.applyingNullMove()
        #expect(back.whiteToMove)
        #expect(back.pieceCount == pos.pieceCount)
        #expect(back.fastZobristHash != afterNull.fastZobristHash)
    }

    @Test("TrainedChessNNUE loads synthetic safetensors header + I16/I32 weights and matches integer SCReLU parity")
    func syntheticSafetensorsRoundTripMatchesExactIntegerSCReLU() throws {
        let halfKAWeightCount = TrainedChessNNUE.halfKAFeatureCount * TrainedChessNNUE.halfKADims
        let halfKAOutWeightCount = TrainedChessNNUE.phaseBucketCount * TrainedChessNNUE.halfKADims * 2
        let threatsWeightCount = TrainedChessNNUE.threatsFeatureCount * TrainedChessNNUE.threatsDims
        let threatsOutWeightCount = TrainedChessNNUE.phaseBucketCount * TrainedChessNNUE.threatsDims * 2

        var halfKAWeights = [Int16](repeating: 0, count: halfKAWeightCount)
        let halfKABias = [Int16](repeating: 10, count: TrainedChessNNUE.halfKADims)
        var halfKAOutWeights = [Int16](repeating: 0, count: halfKAOutWeightCount)
        var halfKAOutBias = [Int32](repeating: 0, count: TrainedChessNNUE.phaseBucketCount)
        let threatsWeights = [Int16](repeating: 0, count: threatsWeightCount)
        let threatsBias = [Int16](repeating: 0, count: TrainedChessNNUE.threatsDims)
        let threatsOutWeights = [Int16](repeating: 0, count: threatsOutWeightCount)
        let threatsOutBias = [Int32](repeating: 0, count: TrainedChessNNUE.phaseBucketCount)

        let pos = try Chess(fen: "4k3/8/8/8/8/8/4Q3/4K3 w - - 0 1")
        let queenFeat = try #require(
            ChessHalfKAv2Accumulator.featureIndex(
                piece: ChessPiece.queen,
                square: 12,
                kingSquare: 4,
                whitePerspective: true
            )
        )
        halfKAWeights[queenFeat * TrainedChessNNUE.halfKADims] = 40
        halfKAOutWeights[7 * TrainedChessNNUE.halfKADims * 2] = 64
        halfKAOutWeights[0] = 64
        halfKAOutBias[0] = 200

        let blob = try Self.encodeSafetensorsBlob(
            metadata: ["qa": "255", "qb": "128", "scale": "400"],
            i16Tensors: [
                ("halfka.ft.weight", [TrainedChessNNUE.halfKAFeatureCount, TrainedChessNNUE.halfKADims], halfKAWeights),
                ("halfka.ft.bias", [TrainedChessNNUE.halfKADims], halfKABias),
                ("halfka.out.weight", [TrainedChessNNUE.phaseBucketCount, TrainedChessNNUE.halfKADims * 2], halfKAOutWeights),
                ("threats.ft.weight", [TrainedChessNNUE.threatsFeatureCount, TrainedChessNNUE.threatsDims], threatsWeights),
                ("threats.ft.bias", [TrainedChessNNUE.threatsDims], threatsBias),
                ("threats.out.weight", [TrainedChessNNUE.phaseBucketCount, TrainedChessNNUE.threatsDims * 2], threatsOutWeights),
            ],
            i32Tensors: [
                ("halfka.out.bias", [TrainedChessNNUE.phaseBucketCount], halfKAOutBias),
                ("threats.out.bias", [TrainedChessNNUE.phaseBucketCount], threatsOutBias),
            ]
        )

        let nnue = try TrainedChessNNUE.load(fromSafetensorsData: blob)
        let cp = nnue.evaluateCentipawns(position: pos)
        let acc = 50
        let rawOut = ((acc * acc * 64) / 255) + 200
        let expected = (rawOut * 400) / (255 * 128)
        #expect(Int(cp) == expected)

        let flippedPos = try Chess(fen: "4k3/8/8/8/8/8/4Q3/4K3 b - - 0 1")
        let blackCp = nnue.evaluateCentipawns(position: flippedPos)
        #expect(blackCp < cp)
    }

    @Test("GM search pruning (NMP, RFP, IIR, LMP, Log-LMR) solves forced Mate-in-2 and Mate-in-3 cleanly")
    func gmSearchPruningSolvesMatesCleanly() throws {
        let lines = ChessPuzzleFixture.lichessForcedMates.split(separator: "\n")
        let mate2 = try lines.filter { $0.contains("mateIn2") }.prefix(5).map { try ChessPuzzle(csvLine: $0) }
        let mate3 = try lines.filter { $0.contains("mateIn3") }.prefix(4).map { try ChessPuzzle(csvLine: $0) }
        let cfg = ChessDeepSearchConfig(maxDepth: 12, maxQuiescenceDepth: 8)
        var table = ChessTranspositionTable(sizePowerOfTwo: 18)

        for puzzle in mate2 {
            let deadline = ContinuousClock.now.advanced(by: .milliseconds(350))
            let res = ChessDeepSearch.search(position: puzzle.start, deadline: deadline, table: &table, config: cfg)
            #expect(res.scoreCentipawns >= ChessTranspositionTable.mateThreshold)
            #expect(res.bestAction == puzzle.solution[0])
        }
        for puzzle in mate3 {
            let deadline = ContinuousClock.now.advanced(by: .milliseconds(1_200))
            let res = ChessDeepSearch.search(position: puzzle.start, deadline: deadline, table: &table, config: cfg)
            #expect(res.scoreCentipawns >= ChessTranspositionTable.mateThreshold)
            #expect(res.bestAction == puzzle.solution[0])
        }
    }

    @Test("Rating-filtered auto-match filters out-of-band bots and challenges ascending from minRating")
    func ratingFilteredAutoMatchSortsAscendingWithinBand() async throws {
        let transport = AutoMatchStubTransport()
        let client = try LichessBotClient(baseURLString: "https://lichess.org", token: "lip_stub", transport: transport)
        var filter = LichessChallengeFilterConfig(botsOnly: true, allowedVariants: [.standard], maxConcurrentGames: 2)
        filter.minChallengerRating = 2050
        filter.maxChallengerRating = 2500
        var sessionCfg = LichessMatchSessionConfig(
            filter: filter, autoMatchCount: 2, maxGames: 2, ratedChallenges: true, scorecardPath: nil
        )
        sessionCfg.outgoingTimeControl = LichessTimeControlSpec(initialSeconds: 180, incrementSeconds: 2)
        let runner = LichessBotRunner(
            client: client, moveSelector: FirstLegalAutoMatchSelector(), config: sessionCfg, logHandler: { _ in }
        )
        await #expect(throws: LichessBotError.self) {
            _ = try await runner.runSession()
        }
        let challenged = await transport.challengedUsers
        #expect(challenged == ["midbot2120", "strongbot2480"])
    }

    @Test("Real TS-21 chess_nnue.safetensors loads and evaluates material imbalance accurately when cached")
    func realTS21WeightsSanityWhenCached() throws {
        let home = FileManager.default.homeDirectoryForCurrentUser
        let candidates = [
            home.appending(path: ".cache/basalt/ts21/chess_nnue.safetensors"),
            home.appending(path: ".cache/huggingface/hub/models--goodmai--basalt-ts-v3-solver/snapshots/ff531e3ec867c15d960357487f640e538122051d/chess_nnue.safetensors"),
        ]
        guard let url = candidates.first(where: { FileManager.default.fileExists(atPath: $0.path) }) else { return }
        let nnue = try TrainedChessNNUE.load(from: url)
        let start = Chess()
        let startCp = nnue.evaluateCentipawns(position: start)
        #expect(startCp >= -80 && startCp <= 100)

        let upQueen = try Chess(fen: "4k3/8/8/8/8/8/4Q3/4K3 w - - 0 1")
        let downQueen = try Chess(fen: "4k3/8/8/8/8/8/4Q3/4K3 b - - 0 1")
        #expect(nnue.evaluateCentipawns(position: upQueen) > 500)
        #expect(nnue.evaluateCentipawns(position: downQueen) < -500)
    }

    @Test("TrainedChessNNUE refuses corrupted and truncated safetensors data explicitly without fallback (#1322, DJ-3)")
    func corruptSafetensorsExplicitRefusal() throws {
        #expect(throws: TrainedChessNNUEError.self) {
            _ = try TrainedChessNNUE.load(fromSafetensorsData: Data([0x01, 0x02, 0x03]))
        }
        let header = Data("{\"halfka.ft.weight\":{\"dtype\":\"I16\",\"shape\":[2,8],\"data_offsets\":[0,32]}}".utf8)
        var truncated = Data()
        var len = UInt64(header.count).littleEndian
        withUnsafeBytes(of: &len) { truncated.append(contentsOf: $0) }
        truncated.append(header)
        #expect(throws: TrainedChessNNUEError.self) {
            _ = try TrainedChessNNUE.load(fromSafetensorsData: truncated)
        }
    }
}

@Suite("Issue #1322 Incremental HalfKAv2 Stack, Bitboard SEE, and Lazy SMP")
struct TrainedChessHalfKAIncrementalAndSMPTests {
    @Test("HalfKAAccumStack lazy incremental eval matches from-scratch TrainedChessNNUE at 0 cp drift")
    func halfKAAccumStackMatchesFromScratchExactZeroDrift() throws {
        let nnue = try Self.makeDeterministicSyntheticNNUE()
        let scenarios: [(fen: String, uciLine: [String])] = [
            ("rnbqk2r/pppp1ppp/5n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4", ["e1g1", "d7d6", "f1e1", "e8g8"]),
            ("rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 2", ["e5d6", "g8f6", "d6c7", "f6e4"]),
            ("4k3/2P5/8/8/8/8/8/4K2R w K - 0 1", ["c7c8q", "e8f7", "c8h3", "f7g6"]),
        ]
        for scenario in scenarios {
            var pos = try Chess(fen: scenario.fen)
            var stack = HalfKAAccumStack(maxPly: 16)
            stack.reset(rootPosition: pos, nnue: nnue)
            #expect(stack.evaluateCentipawns(ply: 0, position: pos, bitboards: ChessBitboardState(board: pos.board), nnue: nnue) == nnue.evaluateCentipawns(position: pos))

            var ply = 0
            for uci in scenario.uciLine {
                let move = try Self.searchMove(uci, in: pos)
                let delta = pos.fastDelta(for: move)
                ply += 1
                stack.pushChild(ply: ply, delta: delta)
                pos = pos.applyingSearchMove(move)
                let incCp = stack.evaluateCentipawns(ply: ply, position: pos, bitboards: ChessBitboardState(board: pos.board), nnue: nnue)
                #expect(incCp == nnue.evaluateCentipawns(position: pos))
            }
            let nullPos = pos.applyingNullMove()
            ply += 1
            stack.pushNullMove(ply: ply)
            let nullInc = stack.evaluateCentipawns(ply: ply, position: nullPos, bitboards: ChessBitboardState(board: nullPos.board), nnue: nnue)
            #expect(nullInc == nnue.evaluateCentipawns(position: nullPos))
        }
    }

    @Test("HalfKAAccumStack matches cached TS-21 weights at 0 cp drift when available")
    func halfKAAccumStackMatchesCachedTS21ExactZeroDrift() throws {
        let home = FileManager.default.homeDirectoryForCurrentUser
        let candidates = [
            home.appending(path: ".cache/basalt/ts21/chess_nnue.safetensors"),
            home.appending(path: ".cache/huggingface/hub/models--goodmai--basalt-ts-v3-solver/snapshots/ff531e3ec867c15d960357487f640e538122051d/chess_nnue.safetensors"),
        ]
        guard let cachedURL = candidates.first(where: { FileManager.default.fileExists(atPath: $0.path) }) else { return }
        let realNNUE = try TrainedChessNNUE.load(from: cachedURL)
        var pos = Chess()
        var stack = HalfKAAccumStack(maxPly: 16)
        stack.reset(rootPosition: pos, nnue: realNNUE)
        for (idx, uci) in ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6"].enumerated() {
            let move = try Self.searchMove(uci, in: pos)
            stack.pushChild(ply: idx + 1, delta: pos.fastDelta(for: move))
            pos = pos.applyingSearchMove(move)
            let inc = stack.evaluateCentipawns(ply: idx + 1, position: pos, bitboards: ChessBitboardState(board: pos.board), nnue: realNNUE)
            #expect(inc == realNNUE.evaluateCentipawns(position: pos))
        }
    }

    @Test("Bitboard Static Exchange Evaluation distinguishes winning captures from defended traps")
    func bitboardSEEComputesExchangeGains() throws {
        let pos = try Chess(fen: "4k3/8/3p4/4r3/3Q4/5N2/8/4K3 w - - 0 1")
        let bb = ChessBitboardState(board: pos.board)
        let knightTake = try Self.searchMove("f3e5", in: pos)
        let queenTake = try Self.searchMove("d4e5", in: pos)
        #expect(bb.staticExchangeEvaluation(board: pos.board, move: knightTake) >= 0)
        #expect(bb.staticExchangeEvaluation(board: pos.board, move: queenTake) < 0)
    }

    @Test("Lazy SMP 4-thread search with SharedChessTranspositionTable solves forced mates")
    func lazySMPParallelSearchSolvesForcedMate() async throws {
        let lines = ChessPuzzleFixture.lichessForcedMates.split(separator: "\n")
        let mate2 = try #require(lines.first { $0.contains("mateIn2") }.map { try ChessPuzzle(csvLine: $0) })
        let table = SharedChessTranspositionTable(totalSizePowerOfTwo: 16, stripeCountPowerOfTwo: 5)
        let cfg = ChessDeepSearchConfig(maxDepth: 10, maxQuiescenceDepth: 6, threads: 4)
        let deadline = ContinuousClock.now.advanced(by: .milliseconds(800))
        let res = await ChessDeepSearch.searchParallel(
            position: mate2.start,
            deadline: deadline,
            sharedTable: table,
            config: cfg
        )
        #expect(res.scoreCentipawns >= ChessTranspositionTable.mateThreshold)
        #expect(res.bestAction == mate2.solution[0])
        #expect(res.nodesVisited > 0)
    }

    private static func makeDeterministicSyntheticNNUE() throws -> TrainedChessNNUE {
        let halfKAWeights = (0 ..< TrainedChessNNUE.halfKAFeatureCount * TrainedChessNNUE.halfKADims).map { idx in
            Int16(((idx &* 131 + 17) % 19) - 9)
        }
        let halfKABias = (0 ..< TrainedChessNNUE.halfKADims).map { Int16(($0 % 11) - 5) }
        let halfKAOutWeights = (0 ..< TrainedChessNNUE.phaseBucketCount * TrainedChessNNUE.halfKADims * 2).map { idx in
            Int16(((idx &* 73 + 5) % 15) - 7)
        }
        let halfKAOutBias = [Int32](repeating: 14, count: TrainedChessNNUE.phaseBucketCount)
        let threatsWeights = (0 ..< TrainedChessNNUE.threatsFeatureCount * TrainedChessNNUE.threatsDims).map { idx in
            Int16(((idx &* 97 + 11) % 13) - 6)
        }
        let threatsBias = (0 ..< TrainedChessNNUE.threatsDims).map { Int16(($0 % 7) - 3) }
        let threatsOutWeights = (0 ..< TrainedChessNNUE.phaseBucketCount * TrainedChessNNUE.threatsDims * 2).map { idx in
            Int16(((idx &* 43 + 3) % 11) - 5)
        }
        let threatsOutBias = [Int32](repeating: -8, count: TrainedChessNNUE.phaseBucketCount)

        let blob = try TrainedChessNNUEAndSearchTests.encodeSafetensorsBlob(
            metadata: ["qa": "255", "qb": "128", "scale": "400"],
            i16Tensors: [
                ("halfka.ft.weight", [TrainedChessNNUE.halfKAFeatureCount, TrainedChessNNUE.halfKADims], halfKAWeights),
                ("halfka.ft.bias", [TrainedChessNNUE.halfKADims], halfKABias),
                ("halfka.out.weight", [TrainedChessNNUE.phaseBucketCount, TrainedChessNNUE.halfKADims * 2], halfKAOutWeights),
                ("threats.ft.weight", [TrainedChessNNUE.threatsFeatureCount, TrainedChessNNUE.threatsDims], threatsWeights),
                ("threats.ft.bias", [TrainedChessNNUE.threatsDims], threatsBias),
                ("threats.out.weight", [TrainedChessNNUE.phaseBucketCount, TrainedChessNNUE.threatsDims * 2], threatsOutWeights),
            ],
            i32Tensors: [
                ("halfka.out.bias", [TrainedChessNNUE.phaseBucketCount], halfKAOutBias),
                ("threats.out.bias", [TrainedChessNNUE.phaseBucketCount], threatsOutBias),
            ]
        )
        return try TrainedChessNNUE.load(fromSafetensorsData: blob)
    }

    private static func searchMove(_ uci: String, in pos: Chess) throws -> ChessMove {
        let moves = pos.allSearchMoves()
        for i in 0 ..< moves.count where pos.uciString(for: moves[i]) == uci {
            return moves[i]
        }
        return try #require(nil as ChessMove?)
    }
}

extension TrainedChessHalfKAIncrementalAndSMPTests {
    @Test("HalfKAAccumStack lazy multi-ply skip, null-move aliasing, sibling backtrack, and king refresh keep exact 0 cp parity")
    func halfKAAccumStackLazySkipNullAliasAndBacktrackZeroDrift() throws {
        let nnue = try Self.makeDeterministicSyntheticNNUE()
        let root = try Chess(fen: "r3k2r/ppp2ppp/2n2n2/3pp3/2B1P3/2N2N2/PPPP1PPP/R3K2R w KQkq - 0 6")
        var stack = HalfKAAccumStack(maxPly: 16)
        stack.reset(rootPosition: root, nnue: nnue)

        var pos = root
        var ply1Pos = root
        for (idx, uci) in ["e1g1", "f6e4", "c3e4", "d5e4"].enumerated() {
            let move = try Self.searchMove(uci, in: pos)
            stack.pushChild(ply: idx + 1, delta: pos.fastDelta(for: move))
            pos = pos.applyingSearchMove(move)
            if idx == 0 { ply1Pos = pos }
        }
        let lazyPly4 = stack.evaluateCentipawns(ply: 4, position: pos, bitboards: ChessBitboardState(board: pos.board), nnue: nnue)
        #expect(lazyPly4 == nnue.evaluateCentipawns(position: pos))

        let nullPos = pos.applyingNullMove()
        stack.pushNullMove(ply: 5)
        let nullEval = stack.evaluateCentipawns(ply: 5, position: nullPos, bitboards: ChessBitboardState(board: nullPos.board), nnue: nnue)
        #expect(nullEval == nnue.evaluateCentipawns(position: nullPos))

        let afterNullMove = try Self.searchMove("c6d4", in: nullPos)
        stack.pushChild(ply: 6, delta: nullPos.fastDelta(for: afterNullMove))
        let ply6Pos = nullPos.applyingSearchMove(afterNullMove)
        let ply6Eval = stack.evaluateCentipawns(ply: 6, position: ply6Pos, bitboards: ChessBitboardState(board: ply6Pos.board), nnue: nnue)
        #expect(ply6Eval == nnue.evaluateCentipawns(position: ply6Pos))

        var altPos = ply1Pos
        for (offset, uci) in ["e8g8", "e4d5"].enumerated() {
            let move = try Self.searchMove(uci, in: altPos)
            stack.pushChild(ply: 2 + offset, delta: altPos.fastDelta(for: move))
            altPos = altPos.applyingSearchMove(move)
        }
        let altEval = stack.evaluateCentipawns(ply: 3, position: altPos, bitboards: ChessBitboardState(board: altPos.board), nnue: nnue)
        #expect(altEval == nnue.evaluateCentipawns(position: altPos))
    }

    @Test("TrainedChessNNUE high-qa (>255) overflow-safe fallback matches exact incremental parity")
    func highQaOverflowSafeFallbackMatchesExactParity() throws {
        let halfKAWeights = (0 ..< TrainedChessNNUE.halfKAFeatureCount * TrainedChessNNUE.halfKADims).map { idx in
            Int16(((idx &* 53 + 11) % 21) - 10)
        }
        let halfKABias = [Int16](repeating: 15, count: TrainedChessNNUE.halfKADims)
        let halfKAOutWeights = (0 ..< TrainedChessNNUE.phaseBucketCount * TrainedChessNNUE.halfKADims * 2).map { idx in
            Int16(((idx &* 31 + 7) % 17) - 8)
        }
        let halfKAOutBias = [Int32](repeating: 24, count: TrainedChessNNUE.phaseBucketCount)
        let threatsWeights = (0 ..< TrainedChessNNUE.threatsFeatureCount * TrainedChessNNUE.threatsDims).map { idx in
            Int16(((idx &* 29 + 5) % 15) - 7)
        }
        let threatsBias = [Int16](repeating: 6, count: TrainedChessNNUE.threatsDims)
        let threatsOutWeights = (0 ..< TrainedChessNNUE.phaseBucketCount * TrainedChessNNUE.threatsDims * 2).map { idx in
            Int16(((idx &* 19 + 3) % 11) - 5)
        }
        let threatsOutBias = [Int32](repeating: -12, count: TrainedChessNNUE.phaseBucketCount)
        let blob = try TrainedChessNNUEAndSearchTests.encodeSafetensorsBlob(
            metadata: ["qa": "300", "qb": "128", "scale": "400"],
            i16Tensors: [
                ("halfka.ft.weight", [TrainedChessNNUE.halfKAFeatureCount, TrainedChessNNUE.halfKADims], halfKAWeights),
                ("halfka.ft.bias", [TrainedChessNNUE.halfKADims], halfKABias),
                ("halfka.out.weight", [TrainedChessNNUE.phaseBucketCount, TrainedChessNNUE.halfKADims * 2], halfKAOutWeights),
                ("threats.ft.weight", [TrainedChessNNUE.threatsFeatureCount, TrainedChessNNUE.threatsDims], threatsWeights),
                ("threats.ft.bias", [TrainedChessNNUE.threatsDims], threatsBias),
                ("threats.out.weight", [TrainedChessNNUE.phaseBucketCount, TrainedChessNNUE.threatsDims * 2], threatsOutWeights),
            ],
            i32Tensors: [
                ("halfka.out.bias", [TrainedChessNNUE.phaseBucketCount], halfKAOutBias),
                ("threats.out.bias", [TrainedChessNNUE.phaseBucketCount], threatsOutBias),
            ]
        )
        let nnue = try TrainedChessNNUE.load(fromSafetensorsData: blob)
        let pos = try Chess(fen: "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2N2N2/PPPP1PPP/R1BQK2R b KQkq - 6 5")
        var stack = HalfKAAccumStack(maxPly: 8)
        stack.reset(rootPosition: pos, nnue: nnue)
        let direct = nnue.evaluateCentipawns(position: pos)
        let inc = stack.evaluateCentipawns(ply: 0, position: pos, bitboards: ChessBitboardState(board: pos.board), nnue: nnue)
        #expect(inc == direct)
    }
}

extension TrainedChessHalfKAIncrementalAndSMPTests {
    @Test("TrainedChessNNUE direct and incremental saturate extreme qa/qb/scale via Int128 without Int32 or Int64 overflow")
    func extremeQaScaleSaturatesViaInt128WithoutOverflow() throws {
        let pos = try Chess(fen: "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2N2N2/PPPP1PPP/R1BQK2R b KQkq - 6 5")
        let zeroFT = [SIMD8<Int16>](repeating: .zero, count: TrainedChessNNUE.halfKAFeatureCount * TrainedChessNNUE.halfKAVecs)
        let maxBias = [SIMD8<Int16>](repeating: SIMD8<Int16>(repeating: Int16.max), count: TrainedChessNNUE.halfKAVecs)
        var extremeOutW = [SIMD8<Int16>](repeating: .zero, count: TrainedChessNNUE.phaseBucketCount * TrainedChessNNUE.halfKAVecs * 2)
        for bucket in 0 ..< TrainedChessNNUE.phaseBucketCount {
            extremeOutW[bucket * 64] = SIMD8<Int16>(repeating: Int16.max)
            extremeOutW[bucket * 64 + 1] = SIMD8<Int16>(repeating: Int16.max)
        }
        let extremeHalfKA = try TrainedHalfKAWeights(
            featureWeights: zeroFT, featureBias: maxBias, outputWeights: extremeOutW,
            outputBias: [Int32](repeating: 0, count: TrainedChessNNUE.phaseBucketCount)
        )
        let zeroThreats = try TrainedThreatsWeights(
            featureWeights: [SIMD8<Int16>](repeating: .zero, count: TrainedChessNNUE.threatsFeatureCount * TrainedChessNNUE.threatsVecs),
            featureBias: [SIMD8<Int16>](repeating: .zero, count: TrainedChessNNUE.threatsVecs),
            outputWeights: [SIMD8<Int16>](repeating: .zero, count: TrainedChessNNUE.phaseBucketCount * TrainedChessNNUE.threatsVecs * 2),
            outputBias: [Int32](repeating: 0, count: TrainedChessNNUE.phaseBucketCount)
        )
        for (qa, qb, scale) in [(Int32(32_767), Int32(128), Int32.max), (Int32(65_536), Int32(65_536), Int32(400))] {
            let extNNUE = try TrainedChessNNUE(qa: qa, qb: qb, scale: scale, halfKA: extremeHalfKA, threats: zeroThreats)
            var extStack = HalfKAAccumStack(maxPly: 4)
            extStack.reset(rootPosition: pos, nnue: extNNUE)
            let extDirect = extNNUE.evaluateCentipawns(position: pos)
            let extInc = extStack.evaluateCentipawns(ply: 0, position: pos, bitboards: ChessBitboardState(board: pos.board), nnue: extNNUE)
            let lane = Int128(min(Int32(Int16.max), qa))
            let rawSum = Int128(16) * lane * lane * Int128(Int16.max)
            let expected = Int32(max(Int128(-15_000), min(Int128(15_000), ((rawSum / Int128(qa)) * Int128(scale)) / (Int128(qa) * Int128(qb)))))
            #expect(extDirect == expected && extInc == expected)
        }
    }
}

extension TrainedChessHalfKAIncrementalAndSMPTests {

    @Test("ChessBitboardTables flat slider rays match scalar stepping across corners, edges, and blocked occupancies")
    func flatSliderRaysMatchScalarReference() {
        let occupancies: [UInt64] = [0, 0x0081_4224_1824_4281, 0xFF00_0018_1800_00FF, 0x8000_0000_0000_0001]
        for sq in [0, 7, 27, 35, 56, 63] {
            for occ in occupancies {
                let refBishop = Self.scalarSliderAttacks(square: sq, occ: occ, dirs: [(1, 1), (-1, 1), (1, -1), (-1, -1)])
                let refRook = Self.scalarSliderAttacks(square: sq, occ: occ, dirs: [(1, 0), (-1, 0), (0, 1), (0, -1)])
                #expect(ChessBitboardTables.bishopAttacks(square: sq, occupancy: occ) == refBishop)
                #expect(ChessBitboardTables.rookAttacks(square: sq, occupancy: occ) == refRook)
            }
        }
    }

    @Test("ChessDeepSearch with TrainedChessNNUE is deterministic under fixed maxNodes and solves Mate-in-2")
    func chessDeepSearchWithNNUEDeterministicAndSolvesMate() throws {
        let nnue = try Self.makeDeterministicSyntheticNNUE()
        let midgame = try Chess(fen: "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 7")
        let cfg = ChessDeepSearchConfig(maxDepth: 8, maxQuiescenceDepth: 6, maxNodes: 8_000, nnue: nnue)
        var t1 = ChessTranspositionTable(sizePowerOfTwo: 14)
        var t2 = ChessTranspositionTable(sizePowerOfTwo: 14)
        let deadline = ContinuousClock.now.advanced(by: .seconds(10))
        let r1 = ChessDeepSearch.search(position: midgame, deadline: deadline, table: &t1, config: cfg)
        let r2 = ChessDeepSearch.search(position: midgame, deadline: deadline, table: &t2, config: cfg)
        #expect(r1.bestAction == r2.bestAction)
        #expect(r1.scoreCentipawns == r2.scoreCentipawns)
        #expect(r1.nodesVisited == r2.nodesVisited)
        #expect(r1.completedDepth >= 2)

        let lines = ChessPuzzleFixture.lichessForcedMates.split(separator: "\n")
        let mate2 = try #require(lines.first { $0.contains("mateIn2") }.map { try ChessPuzzle(csvLine: $0) })
        let mateCfg = ChessDeepSearchConfig(maxDepth: 8, maxQuiescenceDepth: 6, nnue: nnue)
        let mateRes = ChessDeepSearch.search(position: mate2.start, timeLimitMilliseconds: 600, config: mateCfg)
        #expect(mateRes.scoreCentipawns >= ChessTranspositionTable.mateThreshold)
        #expect(mateRes.bestAction == mate2.solution[0])
    }

    private static func scalarSliderAttacks(square: Int, occ: UInt64, dirs: [(Int, Int)]) -> UInt64 {
        var mask: UInt64 = 0
        for (df, dr) in dirs {
            var f = (square & 7) + df
            var r = (square >> 3) + dr
            while (0 ..< 8).contains(f) && (0 ..< 8).contains(r) {
                let bit = UInt64(1) << (r * 8 + f)
                mask |= bit
                if (occ & bit) != 0 { break }
                f += df
                r += dr
            }
        }
        return mask
    }
}

extension TrainedChessNNUEAndSearchTests {
    static func encodeSafetensorsBlob(
        metadata: [String: String],
        i16Tensors: [(String, [Int], [Int16])],
        i32Tensors: [(String, [Int], [Int32])]
    ) throws -> Data {
        var header: [String: Any] = ["__metadata__": metadata]
        var body = Data()
        for (name, shape, values) in i16Tensors {
            let start = body.count
            for val in values {
                var le = val.littleEndian
                withUnsafeBytes(of: &le) { body.append(contentsOf: $0) }
            }
            header[name] = ["dtype": "I16", "shape": shape, "data_offsets": [start, body.count]]
        }
        for (name, shape, values) in i32Tensors {
            let start = body.count
            for val in values {
                var le = val.littleEndian
                withUnsafeBytes(of: &le) { body.append(contentsOf: $0) }
            }
            header[name] = ["dtype": "I32", "shape": shape, "data_offsets": [start, body.count]]
        }
        let jsonData = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
        var out = Data()
        var lenLE = UInt64(jsonData.count).littleEndian
        withUnsafeBytes(of: &lenLE) { out.append(contentsOf: $0) }
        out.append(jsonData)
        out.append(body)
        return out
    }
}

private struct FirstLegalAutoMatchSelector: LichessMoveSelector {
    func selectMove(for request: LichessMoveRequest) async throws -> LichessMoveChoice {
        guard let uci = request.position.legalMovesUCI.first?.uci else {
            throw LichessBotError.invalidPosition("no legal moves")
        }
        return LichessMoveChoice(uci: uci, elapsedMs: 1.0)
    }
}

private actor AutoMatchStubTransport: LichessTransport {
    private(set) var challengedUsers: [String] = []

    func data(for request: URLRequest) async throws -> LichessHTTPResponse {
        let path = request.url?.path ?? ""
        if path == "/api/account" {
            let body = Data(#"{"id":"basaltbot","username":"BasaltBot","title":"BOT"}"#.utf8)
            return LichessHTTPResponse(statusCode: 200, body: body)
        }
        if path == "/api/bot/online" {
            let lines = [
                #"{"id":"lowbot","username":"lowbot","title":"BOT","perfs":{"blitz":{"rating":1700}}}"#,
                #"{"id":"strongbot2480","username":"strongbot2480","title":"BOT","perfs":{"blitz":{"rating":2480}}}"#,
                #"{"id":"midbot2120","username":"midbot2120","title":"BOT","perfs":{"blitz":{"rating":2120}}}"#,
                #"{"id":"monsterbot","username":"monsterbot","title":"BOT","perfs":{"blitz":{"rating":2900}}}"#,
            ].joined(separator: "\n")
            return LichessHTTPResponse(statusCode: 200, body: Data(lines.utf8))
        }
        if path.hasPrefix("/api/challenge/") {
            let target = String(path.dropFirst("/api/challenge/".count))
            challengedUsers.append(target)
            return LichessHTTPResponse(statusCode: 400, body: Data(#"{"error":"declined"}"#.utf8))
        }
        return LichessHTTPResponse(statusCode: 200, body: Data())
    }

    func lineStream(for request: URLRequest) async throws -> (
        statusCode: Int,
        headers: [String: String],
        lines: AsyncThrowingStream<String, Error>
    ) {
        let stream = AsyncThrowingStream<String, Error> { continuation in
            continuation.finish()
        }
        return (200, [:], stream)
    }
}
