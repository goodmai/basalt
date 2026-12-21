import BasaltSolver
import Foundation
import Testing

@Suite("Fairy-Stockfish Variant Search & UCI/USI/UCCI Protocol Parity (#1365)")
struct FairyStockfishSearchAndUCITests {
    private static func makeNetwork(spec: VariantNNUESpec, seed: UInt64) throws -> FairyStockfishVariantNNUENetwork {
        try FairyStockfishVariantNNUENetwork(weights: try FairyStockfishVariantNNUEWeights.synthetic(spec: spec, seed: seed))
    }

    private static func makeCrazyhouseChain() -> (VariantBoardPosition, [VariantSearchMove]) {
        var pos = VariantBoardPosition(
            geometry: .crazyhouse, pockets: [[1, 2, 0, 0, 0], [0, 1, 1, 0, 0]],
            sideToMove: .first, kingSquares: [4, 60]
        )
        pos.squares[4] = VariantBoardPiece(side: .first, kind: 5)
        pos.squares[12] = VariantBoardPiece(side: .first, kind: 0)
        pos.squares[60] = VariantBoardPiece(side: .second, kind: 5)
        pos.squares[57] = VariantBoardPiece(side: .second, kind: 1)
        let moves: [VariantSearchMove] = [
            VariantSearchMove(notation: "e2e4", delta: VariantMoveDelta(
                boardChanges: [
                    VariantBoardChange(square: 12, before: pos.squares[12], after: nil),
                    VariantBoardChange(square: 28, before: nil, after: VariantBoardPiece(side: .first, kind: 0)),
                ], nextSideToMove: .second)),
            VariantSearchMove(notation: "b8e4", delta: VariantMoveDelta(
                boardChanges: [
                    VariantBoardChange(square: 57, before: pos.squares[57], after: nil),
                    VariantBoardChange(square: 28, before: VariantBoardPiece(side: .first, kind: 0), after: VariantBoardPiece(side: .second, kind: 1)),
                ],
                pocketChanges: [VariantPocketChange(side: .second, pieceType: 0, beforeCount: 0, afterCount: 1)],
                nextSideToMove: .first), isCapture: true),
            VariantSearchMove(notation: "N@d4", delta: VariantMoveDelta(
                boardChanges: [VariantBoardChange(square: 27, before: nil, after: VariantBoardPiece(side: .first, kind: 1))],
                pocketChanges: [VariantPocketChange(side: .first, pieceType: 1, beforeCount: 2, afterCount: 1)],
                nextSideToMove: .second)),
            VariantSearchMove(notation: "e8f8", delta: VariantMoveDelta(
                boardChanges: [
                    VariantBoardChange(square: 60, before: pos.squares[60], after: nil),
                    VariantBoardChange(square: 61, before: nil, after: VariantBoardPiece(side: .second, kind: 5)),
                ], nextSideToMove: .first, nextKingSquares: [4, 61])),
        ]
        return (pos, moves)
    }

    private static func makeShogiChain() -> (VariantBoardPosition, [VariantSearchMove]) {
        var pos = VariantBoardPosition(
            geometry: .shogi, pockets: [[2, 1, 0, 0, 0, 0, 0], [1, 0, 1, 0, 0, 0, 0]],
            sideToMove: .first, kingSquares: [4, 76]
        )
        pos.squares[4] = VariantBoardPiece(side: .first, kind: 7)
        pos.squares[20] = VariantBoardPiece(side: .first, kind: 0)
        pos.squares[76] = VariantBoardPiece(side: .second, kind: 7)
        pos.squares[60] = VariantBoardPiece(side: .second, kind: 1)
        let moves: [VariantSearchMove] = [
            VariantSearchMove(notation: "7g7f", delta: VariantMoveDelta(
                boardChanges: [
                    VariantBoardChange(square: 20, before: pos.squares[20], after: nil),
                    VariantBoardChange(square: 29, before: nil, after: VariantBoardPiece(side: .first, kind: 0)),
                ], nextSideToMove: .second)),
            VariantSearchMove(notation: "P*5e", delta: VariantMoveDelta(
                boardChanges: [VariantBoardChange(square: 40, before: nil, after: VariantBoardPiece(side: .second, kind: 0))],
                pocketChanges: [VariantPocketChange(side: .second, pieceType: 0, beforeCount: 1, afterCount: 0)],
                nextSideToMove: .first)),
            VariantSearchMove(notation: "5i4h", delta: VariantMoveDelta(
                boardChanges: [
                    VariantBoardChange(square: 4, before: pos.squares[4], after: nil),
                    VariantBoardChange(square: 12, before: nil, after: VariantBoardPiece(side: .first, kind: 7)),
                ], nextSideToMove: .second, nextKingSquares: [12, 76])),
        ]
        return (pos, moves)
    }

    private static func makeXiangqiChain() -> (VariantBoardPosition, [VariantSearchMove]) {
        var pos = VariantBoardPosition(geometry: .xiangqi, sideToMove: .first, kingSquares: [4, 85])
        pos.squares[4] = VariantBoardPiece(side: .first, kind: 6)
        pos.squares[19] = VariantBoardPiece(side: .first, kind: 4)
        pos.squares[85] = VariantBoardPiece(side: .second, kind: 6)
        pos.squares[70] = VariantBoardPiece(side: .second, kind: 4)
        let moves: [VariantSearchMove] = [
            VariantSearchMove(notation: "h2e2", delta: VariantMoveDelta(
                boardChanges: [
                    VariantBoardChange(square: 19, before: pos.squares[19], after: nil),
                    VariantBoardChange(square: 22, before: nil, after: VariantBoardPiece(side: .first, kind: 4)),
                ], nextSideToMove: .second)),
            VariantSearchMove(notation: "h9g7", delta: VariantMoveDelta(
                boardChanges: [
                    VariantBoardChange(square: 70, before: pos.squares[70], after: nil),
                    VariantBoardChange(square: 52, before: nil, after: VariantBoardPiece(side: .second, kind: 4)),
                ], nextSideToMove: .first)),
            VariantSearchMove(notation: "e0e1", delta: VariantMoveDelta(
                boardChanges: [
                    VariantBoardChange(square: 4, before: pos.squares[4], after: nil),
                    VariantBoardChange(square: 13, before: nil, after: VariantBoardPiece(side: .first, kind: 6)),
                ], nextSideToMove: .second, nextKingSquares: [13, 85])),
        ]
        return (pos, moves)
    }

    private static func makeCapablancaChain() -> (VariantBoardPosition, [VariantSearchMove]) {
        var pos = VariantBoardPosition(geometry: .capablanca, sideToMove: .first, kingSquares: [5, 75])
        pos.squares[5] = VariantBoardPiece(side: .first, kind: 7)
        pos.squares[2] = VariantBoardPiece(side: .first, kind: 6)
        pos.squares[75] = VariantBoardPiece(side: .second, kind: 7)
        pos.squares[72] = VariantBoardPiece(side: .second, kind: 6)
        let moves: [VariantSearchMove] = [
            VariantSearchMove(notation: "c1f4", delta: VariantMoveDelta(
                boardChanges: [
                    VariantBoardChange(square: 2, before: pos.squares[2], after: nil),
                    VariantBoardChange(square: 35, before: nil, after: VariantBoardPiece(side: .first, kind: 6)),
                ], nextSideToMove: .second)),
            VariantSearchMove(notation: "c8f5", delta: VariantMoveDelta(
                boardChanges: [
                    VariantBoardChange(square: 72, before: pos.squares[72], after: nil),
                    VariantBoardChange(square: 45, before: nil, after: VariantBoardPiece(side: .second, kind: 6)),
                ], nextSideToMove: .first)),
            VariantSearchMove(notation: "f1g1", delta: VariantMoveDelta(
                boardChanges: [
                    VariantBoardChange(square: 5, before: pos.squares[5], after: nil),
                    VariantBoardChange(square: 6, before: nil, after: VariantBoardPiece(side: .first, kind: 7)),
                ], nextSideToMove: .second, nextKingSquares: [6, 75])),
        ]
        return (pos, moves)
    }

    private static func generateTacticalXiangqiMoves(_ pos: VariantBoardPosition) -> [VariantSearchMove] {
        if pos.sideToMove == .first, let rook = pos.squares[20] {
            return [
                VariantSearchMove(notation: "quiet_a", delta: VariantMoveDelta(
                    boardChanges: [
                        VariantBoardChange(square: 20, before: rook, after: nil),
                        VariantBoardChange(square: 21, before: nil, after: rook),
                    ], nextSideToMove: .second)),
            ]
        }
        if pos.sideToMove == .second, let target = pos.squares[21], let attacker = pos.squares[40] {
            return [
                VariantSearchMove(notation: "cap_21", delta: VariantMoveDelta(
                    boardChanges: [
                        VariantBoardChange(square: 40, before: attacker, after: nil),
                        VariantBoardChange(square: 21, before: target, after: attacker),
                    ], nextSideToMove: .first), isCapture: true),
            ]
        }
        return []
    }
}

extension FairyStockfishSearchAndUCITests {
    @Test("Incremental vs fresh accumulator parity holds exactly across Crazyhouse, Shogi, Xiangqi, and Capablanca make/unmake chains")
    func incrementalAccumulatorExactParityAcrossVariants() throws {
        let setups: [(VariantNNUESpec, UInt64, (VariantBoardPosition, [VariantSearchMove]))] = [
            (.crazyhouse(halfKADim: 32, kingBucketCount: 8, l2Dim: 16, l3Dim: 16), 101, Self.makeCrazyhouseChain()),
            (.shogi(halfKADim: 32, kingBucketCount: 9, l2Dim: 16, l3Dim: 16), 202, Self.makeShogiChain()),
            (.xiangqi(halfKADim: 32, kingBucketCount: 9, l2Dim: 16, l3Dim: 16), 303, Self.makeXiangqiChain()),
            (.capablanca(halfKADim: 32, kingBucketCount: 8, l2Dim: 16, l3Dim: 16), 404, Self.makeCapablancaChain()),
        ]
        for (spec, seed, pair) in setups {
            let core = FairyStockfishVariantSearchCore(network: try Self.makeNetwork(spec: spec, seed: seed))
            let summary = core.verifyIncrementalParity(initial: pair.0, moves: pair.1)
            #expect(summary.isExact)
            #expect(summary.stepsChecked == pair.1.count * 2 + 1)
            #expect(summary.maxCentipawnDiff == 0)
            #expect(summary.maxAccumulatorLaneDiff == 0)
            #expect(summary.maxPsqtDiff == 0)
        }
    }

    @Test("Alpha-beta search is deterministic, enforces node budget caps, and records ordered principal variations with zero drift")
    func alphaBetaDeterminismBudgetAndPV() throws {
        let spec = VariantNNUESpec.crazyhouse(halfKADim: 32, kingBucketCount: 4, l2Dim: 16, l3Dim: 16)
        let core = FairyStockfishVariantSearchCore(network: try Self.makeNetwork(spec: spec, seed: 777))
        var root = VariantBoardPosition(geometry: .crazyhouse, sideToMove: .first, kingSquares: [4, 60])
        root.squares[4] = VariantBoardPiece(side: .first, kind: 5)
        root.squares[60] = VariantBoardPiece(side: .second, kind: 5)
        root.squares[12] = VariantBoardPiece(side: .first, kind: 0)
        root.squares[52] = VariantBoardPiece(side: .second, kind: 0)

        let generator: (VariantBoardPosition) -> [VariantSearchMove] = { pos in
            let side = pos.sideToMove
            let targets = side == .first ? [20, 28, 27] : [44, 36, 35]
            let src = side == .first ? 12 : 52
            guard let mover = pos.squares[src], mover.side == side else { return [] }
            return targets.compactMap { dst in
                guard pos.squares[dst] == nil else { return nil }
                return VariantSearchMove(notation: "s\(src)t\(dst)", delta: VariantMoveDelta(
                    boardChanges: [
                        VariantBoardChange(square: src, before: mover, after: nil),
                        VariantBoardChange(square: dst, before: nil, after: mover),
                    ], nextSideToMove: side.opponent))
            }
        }

        let cfg = VariantSearchNodeConfig(maxDepth: 3, maxQuiescenceDepth: 2, maxNodes: 256, transpositionTableCapacity: 256, verifyAccumulatorParity: true)
        let first = core.search(position: root, config: cfg, moveGenerator: generator)
        let second = core.search(position: root, config: cfg, moveGenerator: generator)
        #expect(first == second)
        #expect(first.bestMove != nil)
        #expect(first.depthReached == 3)
        #expect(first.accumulatorDriftMaxAbs == 0)
        #expect(first.principalVariation.first == first.bestMove?.notation)
        #expect(first.principalVariation.count >= 2)

        let tight = VariantSearchNodeConfig(maxDepth: 4, maxQuiescenceDepth: 2, maxNodes: 3, transpositionTableCapacity: 64, verifyAccumulatorParity: true)
        let capped = core.search(position: root, config: tight, moveGenerator: generator)
        #expect(capped.nodesVisited <= 3 && capped.nodesVisited >= 1)
        #expect(capped.accumulatorDriftMaxAbs == 0)
    }

    @Test("Quiescence search resolves hanging captures beyond nominal depth 1")
    func quiescenceCaptureResolution() throws {
        let spec = VariantNNUESpec.xiangqi(halfKADim: 32, kingBucketCount: 4, l2Dim: 16, l3Dim: 16)
        let network = try Self.makeNetwork(spec: spec, seed: 919)
        let core = FairyStockfishVariantSearchCore(network: network)
        var root = VariantBoardPosition(geometry: .xiangqi, sideToMove: .first, kingSquares: [4, 85])
        root.squares[4] = VariantBoardPiece(side: .first, kind: 6)
        root.squares[85] = VariantBoardPiece(side: .second, kind: 6)
        root.squares[20] = VariantBoardPiece(side: .first, kind: 4)
        root.squares[40] = VariantBoardPiece(side: .second, kind: 3)

        let noQ = core.search(
            position: root,
            config: VariantSearchNodeConfig(maxDepth: 1, maxQuiescenceDepth: 0, maxNodes: 64, verifyAccumulatorParity: true),
            moveGenerator: Self.generateTacticalXiangqiMoves
        )
        let withQ = core.search(
            position: root,
            config: VariantSearchNodeConfig(maxDepth: 1, maxQuiescenceDepth: 3, maxNodes: 64, verifyAccumulatorParity: true),
            moveGenerator: Self.generateTacticalXiangqiMoves
        )
        #expect(noQ.principalVariation == ["quiet_a"])
        #expect(withQ.nodesVisited > noQ.nodesVisited)
        #expect(withQ.accumulatorDriftMaxAbs == 0)

        var afterQuiet = root
        let m1 = try #require(Self.generateTacticalXiangqiMoves(afterQuiet).first)
        _ = afterQuiet.apply(m1.delta)
        let standPat = -network.evaluateCentipawns(position: afterQuiet)
        let m2 = try #require(Self.generateTacticalXiangqiMoves(afterQuiet).first)
        _ = afterQuiet.apply(m2.delta)
        let afterRecap = network.evaluateCentipawns(position: afterQuiet)
        #expect(withQ.scoreCentipawns == min(standPat, afterRecap))
    }
}

extension FairyStockfishSearchAndUCITests {
    @Test("Protocol dialects map every Fairy-Stockfish variant family to UCI, USI, or UCCI")
    func protocolDialectVariantMapping() {
        #expect(FairyProtocolDialect.forVariant(.crazyhouse) == .uci)
        #expect(FairyProtocolDialect.forVariant(.atomic) == .uci)
        #expect(FairyProtocolDialect.forVariant(.antichess) == .uci)
        #expect(FairyProtocolDialect.forVariant(.horde) == .uci)
        #expect(FairyProtocolDialect.forVariant(.threeCheck) == .uci)
        #expect(FairyProtocolDialect.forVariant(.kingOfTheHill) == .uci)
        #expect(FairyProtocolDialect.forVariant(.racingKings) == .uci)
        #expect(FairyProtocolDialect.forVariant(.shogi) == .usi)
        #expect(FairyProtocolDialect.forVariant(.xiangqi) == .ucci)
        #expect(FairyProtocolDialect.forVariant(.janggi) == .ucci)
        #expect(FairyProtocolDialect.forVariantName("3-check") == .uci)
        #expect(FairyProtocolDialect.forVariantName("shogi") == .usi)
        #expect(FairyProtocolDialect.forVariantName("Xiangqi") == .ucci)
        #expect(FairyProtocolDialect.uci.setOptionCommand(name: "UCI_Variant", value: "crazyhouse") == "setoption name UCI_Variant value crazyhouse")
        #expect(FairyProtocolDialect.ucci.setOptionCommand(name: "UCI_Variant", value: "xiangqi") == "setoption UCI_Variant xiangqi")
    }

    @Test("UCI and USI protocol transcripts parse info, WDL, perft, and emit pass/fail parity verdicts")
    func uciAndUsiParityVerdicts() throws {
        let spec = VariantNNUESpec.shogi(halfKADim: 32, kingBucketCount: 9, l2Dim: 16, l3Dim: 16)
        let network = try Self.makeNetwork(spec: spec, seed: 512)
        let (pos, _) = Self.makeShogiChain()
        let nativeCp = network.evaluateCentipawns(position: pos)
        let nativeWDL = FairyProtocolParser.logisticWDL(centipawns: nativeCp)
        let w = Int((nativeWDL.win * 1000.0).rounded())
        let d = Int((nativeWDL.draw * 1000.0).rounded())
        let l = max(0, 1000 - w - d)

        let uciText = "info depth 8 score cp \(nativeCp + 2) wdl \(w) \(d) \(l) nodes 1420 pv e2e4 e7e5 g1f3\nbestmove e2e4 ponder e7e5\nNodes searched: 197281"
        let uciParsed = FairyProtocolParser.parseTranscript(uciText, dialect: .uci)
        #expect(uciParsed.bestMove == "e2e4" && uciParsed.ponderMove == "e7e5")
        #expect(uciParsed.latestPrincipalVariation == ["e2e4", "e7e5", "g1f3"])
        let passReport = FairyProtocolParser.compareParity(
            transcript: uciParsed, position: pos, network: network, expectedPerftNodes: 197281,
            tolerance: FairyProtocolParityTolerance(maxCentipawnDiff: 5, maxWDLDiff: 0.02, requireExactPerft: true)
        )
        #expect(passReport.passed && passReport.centipawnDiff == 2 && passReport.perftMatched == true)

        let usiText = "info depth 6 nodes 880 score cp \(nativeCp + 40) pv 7g7f 3c3d\nbestmove 7g7f ponder 3c3d"
        let failReport = FairyProtocolParser.compareParity(
            transcript: FairyProtocolParser.parseTranscript(usiText, dialect: .usi),
            position: pos, network: network, expectedPerftNodes: 500,
            tolerance: FairyProtocolParityTolerance(maxCentipawnDiff: 5, maxWDLDiff: 0.02, requireExactPerft: true)
        )
        #expect(!failReport.passed && failReport.centipawnDiff == 40 && failReport.perftMatched == false)
        #expect(failReport.failureReasons.count == 2)
    }

    @Test("UCCI transcript parses bare score, eval line, and passes exact native parity")
    func ucciProtocolParsingAndParity() throws {
        let spec = VariantNNUESpec.xiangqi(halfKADim: 32, kingBucketCount: 9, l2Dim: 16, l3Dim: 16)
        let network = try Self.makeNetwork(spec: spec, seed: 613)
        let (pos, _) = Self.makeXiangqiChain()
        let nativeCp = network.evaluateCentipawns(position: pos)
        let ucciText = "info depth 7 score \(nativeCp) nodes 512 pv h2e2 h9g7\nFinal evaluation       +0.35 (white side)\nbestmove h2e2 ponder h9g7"
        let parsed = FairyProtocolParser.parseTranscript(ucciText, dialect: .ucci)
        #expect(parsed.dialect == .ucci)
        #expect(parsed.latestScoreCentipawns == nativeCp)
        #expect(parsed.staticEvalCentipawns == 35)
        #expect(parsed.bestMove == "h2e2" && parsed.ponderMove == "h9g7")
        let report = FairyProtocolParser.compareParity(transcript: parsed, position: pos, network: network)
        #expect(report.passed && report.centipawnDiff == 0)
    }
}
