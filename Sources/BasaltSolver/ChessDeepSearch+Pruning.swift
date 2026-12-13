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

    func evaluateLeaf(_ position: Chess) -> Int32 {
        if let nnue = config.nnue {
            return nnue.evaluateCentipawns(position: position)
        }
        return ChessTacticalEvaluator.evaluateCentipawns(position: position)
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

    mutating func tryNullMoveAndRFP(
        position: Chess,
        window: SearchWindow,
        inCheck: Bool,
        isPV: Bool,
        table: inout ChessTranspositionTable
    ) -> Int32? {
        guard !isPV, !inCheck, window.depth >= 1, abs(window.beta) < 25_000 else {
            return nil
        }
        let staticEval = evaluateLeaf(position)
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
        guard !timedOut, nullScore >= window.beta else { return nil }
        return nullScore >= Self.mateThreshold ? window.beta : nullScore
    }

    mutating func quiescence(position: Chess, window: SearchWindow) -> Int32 {
        checkBudget()
        if timedOut || position.isRuleDraw { return 0 }
        let inCheck = position.isChecked
        var alpha = window.alpha
        var standPat: Int32 = -Self.mateScore
        if !inCheck {
            if isEndgameStalemate(position) { return 0 }
            standPat = evaluateLeaf(position)
            if standPat >= window.beta { return window.beta }
            if standPat > alpha { alpha = standPat }
            if window.depth <= 0 || window.ply >= Self.maxPly { return alpha }
        }
        var moves = inCheck ? position.allSearchMoves() : position.tacticalSearchMoves()
        if moves.count == 0 { return inCheck ? -(Self.mateScore - Int32(window.ply)) : alpha }
        if inCheck && (window.depth <= 0 || window.ply >= Self.maxPly) {
            return evaluateLeaf(position)
        }
        let narrowed = SearchWindow(depth: window.depth, ply: window.ply, alpha: alpha, beta: window.beta)
        return searchQuiescenceMoves(position: position, moves: &moves, window: narrowed, standPat: standPat, inCheck: inCheck)
    }

    private mutating func searchQuiescenceMoves(
        position: Chess,
        moves: inout ChessSearchMoves,
        window: SearchWindow,
        standPat: Int32,
        inCheck: Bool
    ) -> Int32 {
        var alpha = window.alpha
        var scores = moves.count > 1 ? scoreQuiescenceMoves(position: position, moves: moves) : InlineArray<256, Int32>(repeating: 0)
        for index in 0 ..< moves.count {
            if moves.count > 1 { pickNextMove(at: index, moves: &moves, scores: &scores) }
            let move = moves[index]
            if shouldDeltaPrune(move: move, position: position, standPat: standPat, alpha: alpha, inCheck: inCheck) {
                continue
            }
            let child = position.applyingSearchMove(move)
            let nextWin = SearchWindow(depth: window.depth - 1, ply: window.ply + 1, alpha: -window.beta, beta: -alpha)
            let score = -quiescence(position: child, window: nextWin)
            if timedOut { return 0 }
            if score >= window.beta { return window.beta }
            if score > alpha { alpha = score }
        }
        return alpha
    }

    private func shouldDeltaPrune(
        move: ChessMove,
        position: Chess,
        standPat: Int32,
        alpha: Int32,
        inCheck: Bool
    ) -> Bool {
        guard !inCheck, move.promotion == 0 else { return false }
        let gain = Chess.pieceCentipawns(kind: position.capturedPieceKind(for: move))
        return standPat + gain + 200 < alpha
    }
}
