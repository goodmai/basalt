import BasaltEnvs
import Foundation

struct LateQuietCheck {
    let isPV: Bool
    let inCheck: Bool
    let isTactical: Bool
    let isKiller: Bool
    let childInCheck: Bool
    let bestScore: Int32
    let depth: Int
    let moveIndex: Int

    var isLMREligible: Bool {
        moveIndex >= 3 && !isTactical && !isKiller && !childInCheck
    }
}

extension DeepSearchContext {
    private static let lmrTable: [Int] = {
        var table = [Int](repeating: 0, count: 32 * 64)
        for d in 1 ..< 32 {
            for m in 1 ..< 64 {
                let raw = Int(0.75 + log(Double(d)) * log(Double(m)) / 2.25)
                table[d * 64 + m] = min(d - 1, max(1, raw))
            }
        }
        return table
    }()

    mutating func evaluateLeaf(_ position: Chess, ply: Int, bitboards: ChessBitboardState? = nil) -> Int32 {
        if let nativeNNUE = config.nativeNNUE {
            return nativeNNUE.evaluateCentipawns(position: position)
        }
        guard let nnue = config.nnue else {
            return ChessTacticalEvaluator.evaluateCentipawns(position: position)
        }
        if nnueStack != nil {
            let bb = bitboards ?? ChessBitboardState(board: position.board)
            return nnueStack!.evaluateCentipawns(ply: ply, position: position, bitboards: bb, nnue: nnue)
        }
        return nnue.evaluateCentipawns(position: position)
    }

    static func lmrReduction(depth: Int, moveIndex: Int) -> Int {
        guard depth >= 1, moveIndex >= 1 else { return 0 }
        let d = min(31, depth)
        let m = min(63, moveIndex)
        return lmrTable[d * 64 + m]
    }

    static func shouldPruneLateQuiet(_ check: LateQuietCheck) -> Bool {
        guard check.bestScore > -Self.mateThreshold, !check.isPV, !check.inCheck else {
            return false
        }
        guard !check.isTactical, !check.isKiller, !check.childInCheck else {
            return false
        }
        guard check.depth >= 1, check.depth <= 3 else { return false }
        return check.moveIndex >= 5 + check.depth * check.depth
    }

    mutating func pushNNUEChild(before: Chess, move: ChessMove, childPly: Int) {
        guard nnueStack != nil else { return }
        nnueStack?.pushChild(ply: childPly, delta: before.fastDelta(for: move))
    }

    mutating func recordQuietCutoffsAndMalus(
        cutoffMove: ChessMove,
        triedQuiets: borrowing InlineArray<32, UInt16>,
        triedCount: Int,
        whiteToMove: Bool,
        ply: Int,
        depth: Int
    ) {
        recordQuietCutoff(move: cutoffMove, whiteToMove: whiteToMove, ply: ply, depth: depth)
        let cutoffPacked = UInt16(cutoffMove.from) << 6 | UInt16(cutoffMove.to)
        let sideBase = whiteToMove ? 0 : 4096
        let malus = Int32(min(400, depth * depth))
        for i in 0 ..< triedCount {
            let packed = triedQuiets[i]
            guard packed != cutoffPacked else { continue }
            let idx = sideBase + Int(packed)
            historyScores[idx] = max(-200_000, historyScores[idx] - malus)
        }
    }

    static func initialAspirationDelta(
        base: Int32,
        depth: Int,
        prevScore: Int32,
        prevPrevScore: Int32
    ) -> Int32 {
        guard depth >= 5, abs(prevScore) < 25_000, abs(prevPrevScore) < 25_000 else {
            return base
        }
        let oscillation = abs(prevScore - prevPrevScore)
        guard oscillation > base else { return base }
        return min(160, oscillation + 15)
    }

    mutating func tryNullMoveAndRFP(
        position: Chess,
        window: SearchWindow,
        isPV: Bool,
        bitboards: inout ChessBitboardState?,
        table: inout ChessTTAccessor
    ) -> Int32? {
        guard !isPV, !window.inCheck, window.depth >= 1, abs(window.beta) < 25_000 else {
            return nil
        }
        if nnueStack != nil && bitboards == nil {
            bitboards = ChessBitboardState(board: position.board)
        }
        let staticEval = evaluateLeaf(position, ply: window.ply, bitboards: bitboards)
        if window.depth <= 4 && staticEval - Int32(window.depth) * 115 >= window.beta {
            return staticEval
        }
        guard window.allowNullMove,
              window.depth >= 3,
              !position.isZugzwangProne,
              staticEval >= window.beta else {
            return nil
        }
        let reduction = 3 + window.depth / 6 + (staticEval - window.beta >= 200 ? 1 : 0)
        let nextDepth = max(0, window.depth - 1 - reduction)
        let nullPos = position.applyingNullMove()
        nnueStack?.pushNullMove(ply: window.ply + 1)
        let nullWin = SearchWindow(
            depth: nextDepth,
            ply: window.ply + 1,
            alpha: -window.beta,
            beta: -window.beta + 1,
            inCheck: false,
            allowNullMove: false
        )
        let nullScore = -negamax(position: nullPos, window: nullWin, table: &table)
        guard !timedOut, nullScore >= window.beta else { return nil }
        return nullScore >= Self.mateThreshold ? window.beta : nullScore
    }
}

extension DeepSearchContext {
    mutating func quiescence(position: Chess, window: SearchWindow) -> Int32 {
        checkBudget()
        if timedOut || position.isRuleDraw { return 0 }
        let inCheck = position.isChecked
        let depthLimitReached = window.depth <= 0 || window.ply >= Self.maxPly
        let cachedBB = nnueStack != nil ? ChessBitboardState(board: position.board) : nil
        var alpha = window.alpha
        var standPat: Int32 = -Self.mateScore
        if !inCheck {
            if isEndgameStalemate(position) { return 0 }
            standPat = evaluateLeaf(position, ply: window.ply, bitboards: cachedBB)
            if standPat >= window.beta { return window.beta }
            if standPat > alpha { alpha = standPat }
            if depthLimitReached { return alpha }
        }
        var moves = inCheck ? position.allSearchMoves() : position.tacticalSearchMoves()
        if moves.count == 0 { return inCheck ? -(Self.mateScore - Int32(window.ply)) : alpha }
        let resolvedBitboards = cachedBB ?? ChessBitboardState(board: position.board)
        if inCheck && depthLimitReached {
            return evaluateLeaf(position, ply: window.ply, bitboards: resolvedBitboards)
        }
        let narrowed = SearchWindow(depth: window.depth, ply: window.ply, alpha: alpha, beta: window.beta)
        return searchQuiescenceMoves(
            position: position, moves: &moves, bitboards: resolvedBitboards,
            window: narrowed, standPat: standPat, inCheck: inCheck)
    }

    private mutating func searchQuiescenceMoves(
        position: Chess,
        moves: inout ChessSearchMoves,
        bitboards: ChessBitboardState,
        window: SearchWindow,
        standPat: Int32,
        inCheck: Bool
    ) -> Int32 {
        var alpha = window.alpha
        var scores = moves.count > 1 ? scoreQuiescenceMoves(position: position, moves: moves) : InlineArray<256, Int32>(repeating: 0)
        for index in 0 ..< moves.count {
            if moves.count > 1 { pickNextMove(at: index, moves: &moves, scores: &scores) }
            let move = moves[index]
            if shouldPruneQuiescenceMove(
                move: move, position: position, bitboards: bitboards,
                standPat: standPat, alpha: alpha, inCheck: inCheck
            ) {
                continue
            }
            pushNNUEChild(before: position, move: move, childPly: window.ply + 1)
            let child = position.applyingSearchMove(move)
            let nextWin = SearchWindow(depth: window.depth - 1, ply: window.ply + 1, alpha: -window.beta, beta: -alpha)
            let score = -quiescence(position: child, window: nextWin)
            if timedOut { return 0 }
            if score >= window.beta { return window.beta }
            if score > alpha { alpha = score }
        }
        return alpha
    }

    private func shouldPruneQuiescenceMove(
        move: ChessMove,
        position: Chess,
        bitboards: ChessBitboardState,
        standPat: Int32,
        alpha: Int32,
        inCheck: Bool
    ) -> Bool {
        guard !inCheck, move.promotion == 0 else { return false }
        let gain = Chess.pieceCentipawns(kind: position.capturedPieceKind(for: move))
        if standPat + gain + 200 < alpha { return true }
        return bitboards.staticExchangeEvaluation(board: position.board, move: move) < 0
    }
}
