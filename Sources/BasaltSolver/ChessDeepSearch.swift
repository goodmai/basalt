import BasaltEnvs
import Foundation

public struct ChessDeepSearchConfig: Sendable, Equatable {
    public var maxDepth: Int
    public var maxQuiescenceDepth: Int
    public var aspirationWindowCp: Int32
    public var maxNodes: Int

    public init(
        maxDepth: Int = 16,
        maxQuiescenceDepth: Int = 8,
        aspirationWindowCp: Int32 = 50,
        maxNodes: Int = 0
    ) {
        self.maxDepth = max(1, min(32, maxDepth))
        self.maxQuiescenceDepth = max(0, min(16, maxQuiescenceDepth))
        self.aspirationWindowCp = max(15, aspirationWindowCp)
        self.maxNodes = max(0, maxNodes)
    }
}

public struct ChessDeepSearchResult: Sendable, Equatable {
    public let bestAction: Int
    public let bestUCI: String
    public let scoreCentipawns: Int32
    public let completedDepth: Int
    public let nodesVisited: Int
    public let ttHits: Int
    public let timedOut: Bool
    public let elapsedMilliseconds: Double
}

public enum ChessDeepSearch {
    public static func search(
        position: Chess,
        deadline: ContinuousClock.Instant,
        table: inout ChessTranspositionTable,
        historyHashes: [UInt64] = [],
        rootPriors: [Int: Float] = [:],
        config: ChessDeepSearchConfig = ChessDeepSearchConfig()
    ) -> ChessDeepSearchResult {
        let start = ContinuousClock.now
        table.newSearchGeneration()
        var ctx = DeepSearchContext(
            deadline: deadline,
            historyHashes: historyHashes,
            rootPriors: rootPriors,
            config: config
        )
        let outcome = ctx.iterativeDeepening(position: position, table: &table)
        let elapsed = start.duration(to: .now)
        let ms = Double(elapsed.components.seconds) * 1000.0
            + Double(elapsed.components.attoseconds) / 1_000_000_000_000_000.0
        return ChessDeepSearchResult(
            bestAction: outcome.bestAction,
            bestUCI: outcome.bestUCI,
            scoreCentipawns: outcome.score,
            completedDepth: outcome.completedDepth,
            nodesVisited: ctx.nodesVisited,
            ttHits: ctx.ttHits,
            timedOut: ctx.timedOut,
            elapsedMilliseconds: ms
        )
    }

    public static func search(
        position: Chess,
        timeLimitMilliseconds: Int,
        historyHashes: [UInt64] = [],
        rootPriors: [Int: Float] = [:],
        config: ChessDeepSearchConfig = ChessDeepSearchConfig()
    ) -> ChessDeepSearchResult {
        var table = ChessTranspositionTable(sizePowerOfTwo: 14)
        let deadline = ContinuousClock.now.advanced(by: .milliseconds(max(1, timeLimitMilliseconds)))
        return search(
            position: position,
            deadline: deadline,
            table: &table,
            historyHashes: historyHashes,
            rootPriors: rootPriors,
            config: config
        )
    }
}

private struct SearchWindow {
    let depth: Int
    let ply: Int
    var alpha: Int32
    let beta: Int32
    let inCheck: Bool

    init(depth: Int, ply: Int, alpha: Int32, beta: Int32, inCheck: Bool = false) {
        self.depth = depth
        self.ply = ply
        self.alpha = alpha
        self.beta = beta
        self.inCheck = inCheck
    }
}

private struct DeepSearchContext {
    static let mateScore: Int32 = ChessTranspositionTable.mateScore
    static let mateThreshold: Int32 = ChessTranspositionTable.mateThreshold
    static let maxPly = 64

    let deadline: ContinuousClock.Instant
    let config: ChessDeepSearchConfig
    let historySet: Set<UInt64>
    let rootPriors: [Int: Float]

    var nodesVisited = 0
    var ttHits = 0
    var timedOut = false
    var currentIterDepth = 1
    var pathHashes = InlineArray<72, UInt64>(repeating: 0)
    var killersPrimary = InlineArray<72, UInt16>(repeating: 0)
    var killersSecondary = InlineArray<72, UInt16>(repeating: 0)
    var historyScores: [Int32]

    init(
        deadline: ContinuousClock.Instant,
        historyHashes: [UInt64],
        rootPriors: [Int: Float],
        config: ChessDeepSearchConfig
    ) {
        self.deadline = deadline
        self.config = config
        self.historySet = Set(historyHashes)
        self.rootPriors = rootPriors
        self.historyScores = [Int32](repeating: 0, count: 2 * 4096)
    }

    mutating func iterativeDeepening(
        position: Chess,
        table: inout ChessTranspositionTable
    ) -> (bestAction: Int, bestUCI: String, score: Int32, completedDepth: Int) {
        let rootMoves = position.allSearchMoves()
        guard rootMoves.count > 0 else {
            let terminal: Int32 = position.isChecked ? -Self.mateScore : 0
            return (0, "", terminal, 0)
        }
        var bestMove = rootMoves[0]
        var bestScore: Int32 = 0
        var completedDepth = 0
        pathHashes[0] = position.fastZobristHash
        if rootMoves.count == 1 {
            let child = position.applyingSearchMove(bestMove)
            let score = -ChessTacticalEvaluator.evaluateCentipawns(position: child)
            return (bestMove.action, position.uciString(for: bestMove), score, 1)
        }
        for depth in 1 ... config.maxDepth {
            currentIterDepth = depth
            let iter = searchIteration(
                position: position, depth: depth, prevScore: bestScore,
                bestMoveSoFar: bestMove, table: &table)
            if timedOut && depth > 1 { break }
            bestMove = iter.move
            bestScore = iter.score
            completedDepth = depth
            if abs(bestScore) >= Self.mateThreshold && depth >= 3 { break }
            if ContinuousClock.now >= deadline { break }
        }
        return (bestMove.action, position.uciString(for: bestMove), bestScore, completedDepth)
    }

    private mutating func searchIteration(
        position: Chess,
        depth: Int,
        prevScore: Int32,
        bestMoveSoFar: ChessMove,
        table: inout ChessTranspositionTable
    ) -> (score: Int32, move: ChessMove) {
        let ttBest: Int32 = depth == 1 ? -1 : Int32(bestMoveSoFar.action)
        guard depth >= 4 && abs(prevScore) < 25_000 else {
            let full = SearchWindow(depth: depth, ply: 0, alpha: -Self.mateScore, beta: Self.mateScore)
            return searchRootWindow(position: position, window: full, ttBestAction: ttBest, table: &table)
        }
        var delta = config.aspirationWindowCp
        var alpha = max(-Self.mateScore, prevScore - delta)
        var beta = min(Self.mateScore, prevScore + delta)
        while true {
            let win = SearchWindow(depth: depth, ply: 0, alpha: alpha, beta: beta)
            let res = searchRootWindow(position: position, window: win, ttBestAction: ttBest, table: &table)
            if timedOut { return res }
            if res.score <= alpha {
                alpha = delta >= 400 ? -Self.mateScore : max(-Self.mateScore, alpha - delta)
                delta *= 2
            } else if res.score >= beta {
                beta = delta >= 400 ? Self.mateScore : min(Self.mateScore, beta + delta)
                delta *= 2
            } else {
                return res
            }
        }
    }

    private mutating func searchRootWindow(
        position: Chess,
        window: SearchWindow,
        ttBestAction: Int32,
        table: inout ChessTranspositionTable
    ) -> (score: Int32, move: ChessMove) {
        var moves = position.allSearchMoves()
        var scores = scoreMoves(position: position, moves: moves, ttBestAction: ttBestAction, ply: 0)
        var alpha = window.alpha
        var bestScore = -Self.mateScore - 1
        var bestMove = moves[0]
        let inCheck = position.isChecked
        let ext = inCheck ? 1 : 0
        for index in 0 ..< moves.count {
            pickNextMove(at: index, moves: &moves, scores: &scores)
            let move = moves[index]
            let child = position.applyingSearchMove(move)
            let childWin = SearchWindow(
                depth: window.depth - 1 + ext, ply: 1, alpha: alpha,
                beta: window.beta, inCheck: child.isChecked)
            let score = searchChild(child: child, window: childWin, moveIndex: index, allowLMR: false, table: &table)
            if timedOut && currentIterDepth > 1 { break }
            if score > bestScore {
                bestScore = score
                bestMove = move
            }
            if score > alpha { alpha = score }
            if alpha >= window.beta { break }
        }
        if !timedOut {
            let bound: ChessTTBound = bestScore <= window.alpha ? .upper : (bestScore >= window.beta ? .lower : .exact)
            table.store(
                hash: position.fastZobristHash, depth: window.depth, score: bestScore,
                bound: bound, bestAction: Int32(bestMove.action), ply: 0)
        }
        return (bestScore, bestMove)
    }

    mutating func negamax(
        position: Chess,
        window: SearchWindow,
        table: inout ChessTranspositionTable
    ) -> Int32 {
        checkBudget()
        if timedOut { return 0 }
        let hash = position.fastZobristHash
        if window.ply > 0 && (position.isRuleDraw || isRepetition(hash: hash, ply: window.ply)) {
            return 0
        }
        if window.ply >= Self.maxPly {
            return ChessTacticalEvaluator.evaluateCentipawns(position: position)
        }
        let isPV = (window.beta - window.alpha) > 1
        let ttResult = table.probe(hash: hash, ply: window.ply)
        let allowStaleCutoff = position.halfmoveClock < 4 && historySet.isEmpty
        if let cutoff = probeTTCutoff(ttResult, window: window, isPV: isPV, allowStale: allowStaleCutoff) {
            return cutoff
        }
        let inCheck = window.inCheck
        if let leafScore = tryLeafOrStaticPrune(position: position, window: window, inCheck: inCheck, isPV: isPV) {
            return leafScore
        }
        var moves = position.allSearchMoves()
        if moves.count == 0 { return inCheck ? -(Self.mateScore - Int32(window.ply)) : 0 }
        pathHashes[window.ply] = hash
        return searchMoves(
            position: position, moves: &moves, window: window,
            inCheck: inCheck, ttAction: ttResult?.bestAction ?? -1, table: &table)
    }

    private mutating func probeTTCutoff(
        _ ttResult: ChessTTProbeResult?,
        window: SearchWindow,
        isPV: Bool,
        allowStale: Bool
    ) -> Int32? {
        guard let hit = ttResult else { return nil }
        ttHits += 1
        guard !isPV, hit.depth >= window.depth, hit.isCurrentGeneration || allowStale else { return nil }
        return ttCutoffScore(hit: hit, window: window)
    }

    private mutating func tryLeafOrStaticPrune(
        position: Chess,
        window: SearchWindow,
        inCheck: Bool,
        isPV: Bool
    ) -> Int32? {
        if window.depth <= 0 && !inCheck {
            let qWin = SearchWindow(
                depth: config.maxQuiescenceDepth, ply: window.ply,
                alpha: window.alpha, beta: window.beta, inCheck: false)
            return quiescence(position: position, window: qWin)
        }
        if !isPV && !inCheck && window.depth <= 2 && abs(window.beta) < 25_000 {
            let staticEval = ChessTacticalEvaluator.evaluateCentipawns(position: position)
            if staticEval - Int32(window.depth) * 150 >= window.beta { return staticEval }
        }
        return nil
    }
}

extension DeepSearchContext {
    private mutating func searchMoves(
        position: Chess,
        moves: inout ChessSearchMoves,
        window: SearchWindow,
        inCheck: Bool,
        ttAction: Int32,
        table: inout ChessTranspositionTable
    ) -> Int32 {
        var scores = scoreMoves(position: position, moves: moves, ttBestAction: ttAction, ply: window.ply)
        var alpha = window.alpha
        var bestScore = -Self.mateScore - 1
        var bestAction: Int32 = -1
        let ext = inCheck && window.ply < Self.maxPly - 4 ? 1 : 0
        let allowLMRBase = window.depth >= 3 && !inCheck && !position.isZugzwangProne
        for index in 0 ..< moves.count {
            pickNextMove(at: index, moves: &moves, scores: &scores)
            let move = moves[index]
            let isTactical = position.isCaptureOrPromotion(move)
            let isKiller = scores[index] >= 890_000
            let child = position.applyingSearchMove(move)
            let childInCheck = child.isChecked
            let allowLMR = allowLMRBase && index >= 3 && !isTactical && !isKiller && !childInCheck
            let childWin = SearchWindow(
                depth: window.depth - 1 + ext, ply: window.ply + 1,
                alpha: alpha, beta: window.beta, inCheck: childInCheck)
            let score = searchChild(child: child, window: childWin, moveIndex: index, allowLMR: allowLMR, table: &table)
            if timedOut { return 0 }
            if score > bestScore {
                bestScore = score
                bestAction = Int32(move.action)
            }
            if score > alpha { alpha = score }
            if alpha >= window.beta {
                if !isTactical { recordQuietCutoff(move: move, whiteToMove: position.whiteToMove, ply: window.ply, depth: window.depth) }
                break
            }
        }
        storeTTNode(hash: position.fastZobristHash, window: window, bestScore: bestScore, bestAction: bestAction, table: &table)
        return bestScore
    }

    private func storeTTNode(
        hash: UInt64,
        window: SearchWindow,
        bestScore: Int32,
        bestAction: Int32,
        table: inout ChessTranspositionTable
    ) {
        let bound: ChessTTBound = bestScore <= window.alpha ? .upper : (bestScore >= window.beta ? .lower : .exact)
        table.store(
            hash: hash, depth: window.depth, score: bestScore,
            bound: bound, bestAction: bestAction, ply: window.ply)
    }

    private mutating func searchChild(
        child: Chess,
        window: SearchWindow,
        moveIndex: Int,
        allowLMR: Bool,
        table: inout ChessTranspositionTable
    ) -> Int32 {
        if moveIndex == 0 {
            let full = SearchWindow(
                depth: window.depth, ply: window.ply, alpha: -window.beta,
                beta: -window.alpha, inCheck: window.inCheck)
            return -negamax(position: child, window: full, table: &table)
        }
        let reduction = allowLMR ? (moveIndex >= 8 && window.depth >= 4 ? 2 : 1) : 0
        let scout = SearchWindow(
            depth: max(0, window.depth - reduction), ply: window.ply,
            alpha: -window.alpha - 1, beta: -window.alpha, inCheck: window.inCheck)
        var score = -negamax(position: child, window: scout, table: &table)
        if !timedOut && score > window.alpha && reduction > 0 {
            let fullDepthScout = SearchWindow(
                depth: window.depth, ply: window.ply, alpha: -window.alpha - 1,
                beta: -window.alpha, inCheck: window.inCheck)
            score = -negamax(position: child, window: fullDepthScout, table: &table)
        }
        if !timedOut && score > window.alpha && score < window.beta {
            let full = SearchWindow(
                depth: window.depth, ply: window.ply, alpha: -window.beta,
                beta: -window.alpha, inCheck: window.inCheck)
            score = -negamax(position: child, window: full, table: &table)
        }
        return score
    }

    private mutating func quiescence(position: Chess, window: SearchWindow) -> Int32 {
        checkBudget()
        if timedOut || position.isRuleDraw { return 0 }
        let inCheck = position.isChecked
        var alpha = window.alpha
        var standPat: Int32 = -Self.mateScore
        if !inCheck {
            if isEndgameStalemate(position) { return 0 }
            standPat = ChessTacticalEvaluator.evaluateCentipawns(position: position)
            if standPat >= window.beta { return window.beta }
            if standPat > alpha { alpha = standPat }
            if window.depth <= 0 || window.ply >= Self.maxPly { return alpha }
        }
        var moves = inCheck ? position.allSearchMoves() : position.tacticalSearchMoves()
        if moves.count == 0 { return inCheck ? -(Self.mateScore - Int32(window.ply)) : alpha }
        if inCheck && (window.depth <= 0 || window.ply >= Self.maxPly) {
            return ChessTacticalEvaluator.evaluateCentipawns(position: position)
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

extension DeepSearchContext {
    private func scoreMoves(
        position: Chess,
        moves: borrowing ChessSearchMoves,
        ttBestAction: Int32,
        ply: Int
    ) -> InlineArray<256, Int32> {
        var scores = InlineArray<256, Int32>(repeating: 0)
        let ttFrom = ttBestAction >= 0 ? Int(ttBestAction) / 73 : -1
        let k0 = ply < 72 ? killersPrimary[ply] : 0
        let k1 = ply < 72 ? killersSecondary[ply] : 0
        let sideBase = position.whiteToMove ? 0 : 4096
        for index in 0 ..< moves.count {
            let move = moves[index]
            if Int(move.from) == ttFrom && Int32(move.action) == ttBestAction {
                scores[index] = 2_000_000
                continue
            }
            if move.promotion != 0 {
                scores[index] = 1_500_000 + Chess.pieceCentipawns(kind: move.promotion)
                continue
            }
            let victim = position.capturedPieceKind(for: move)
            if victim != 0 {
                let attacker = position.board[Int(move.from)]
                scores[index] = 1_000_000 + Chess.pieceCentipawns(kind: victim) * 10 - Chess.pieceCentipawns(kind: attacker)
                continue
            }
            let packed = UInt16(move.from) << 6 | UInt16(move.to)
            if packed == k0 {
                scores[index] = 900_000
            } else if packed == k1 {
                scores[index] = 890_000
            } else {
                var quietScore = historyScores[sideBase + Int(packed)]
                if ply == 0, !rootPriors.isEmpty, let prior = rootPriors[move.action] {
                    quietScore += Int32(min(1.0, max(0.0, prior)) * 40_000.0)
                }
                scores[index] = quietScore
            }
        }
        return scores
    }

    private func scoreQuiescenceMoves(
        position: Chess,
        moves: borrowing ChessSearchMoves
    ) -> InlineArray<256, Int32> {
        var scores = InlineArray<256, Int32>(repeating: 0)
        for index in 0 ..< moves.count {
            let move = moves[index]
            if move.promotion != 0 {
                scores[index] = 100_000 + Chess.pieceCentipawns(kind: move.promotion)
            } else {
                let victim = position.capturedPieceKind(for: move)
                let attacker = position.board[Int(move.from)]
                scores[index] = Chess.pieceCentipawns(kind: victim) * 10 - Chess.pieceCentipawns(kind: attacker)
            }
        }
        return scores
    }

    private func pickNextMove(
        at start: Int,
        moves: inout ChessSearchMoves,
        scores: inout InlineArray<256, Int32>
    ) {
        var bestIdx = start
        var bestVal = scores[start]
        var idx = start + 1
        while idx < moves.count {
            if scores[idx] > bestVal {
                bestVal = scores[idx]
                bestIdx = idx
            }
            idx += 1
        }
        if bestIdx != start {
            moves.swapAt(start, bestIdx)
            let tmp = scores[start]
            scores[start] = scores[bestIdx]
            scores[bestIdx] = tmp
        }
    }

    private mutating func recordQuietCutoff(move: ChessMove, whiteToMove: Bool, ply: Int, depth: Int) {
        let packed = UInt16(move.from) << 6 | UInt16(move.to)
        if ply < 72 && killersPrimary[ply] != packed {
            killersSecondary[ply] = killersPrimary[ply]
            killersPrimary[ply] = packed
        }
        let sideBase = whiteToMove ? 0 : 4096
        let bonus = Int32(min(400, depth * depth))
        let idx = sideBase + Int(packed)
        historyScores[idx] = min(200_000, historyScores[idx] + bonus)
    }

    private func isEndgameStalemate(_ position: Chess) -> Bool {
        position.isZugzwangProne && !position.hasAnyLegalMove
    }

    private func isRepetition(hash: UInt64, ply: Int) -> Bool {
        if historySet.contains(hash) { return true }
        var idx = ply - 2
        while idx >= 0 {
            if pathHashes[idx] == hash { return true }
            idx -= 2
        }
        return false
    }

    private func ttCutoffScore(hit: ChessTTProbeResult, window: SearchWindow) -> Int32? {
        switch hit.bound {
        case .exact: return hit.score
        case .lower: return hit.score >= window.beta ? hit.score : nil
        case .upper: return hit.score <= window.alpha ? hit.score : nil
        case .none: return nil
        }
    }

    private mutating func checkBudget() {
        nodesVisited += 1
        if config.maxNodes > 0 && nodesVisited >= config.maxNodes && currentIterDepth > 1 {
            timedOut = true
            return
        }
        if (nodesVisited & 1023) == 0 && currentIterDepth > 1 && ContinuousClock.now >= deadline {
            timedOut = true
        }
    }
}
