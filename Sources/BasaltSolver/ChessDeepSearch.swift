import BasaltEnvs
import Foundation
import Synchronization

public struct ChessDeepSearchConfig: Sendable, Equatable {
    public var maxDepth: Int
    public var maxQuiescenceDepth: Int
    public var aspirationWindowCp: Int32
    public var maxNodes: Int
    public var nnue: TrainedChessNNUE?
    public var nativeNNUE: NativeChessNNUEEvaluator?
    public var threads: Int

    public init(
        maxDepth: Int = 16,
        maxQuiescenceDepth: Int = 8,
        aspirationWindowCp: Int32 = 50,
        maxNodes: Int = 0,
        nnue: TrainedChessNNUE? = nil,
        threads: Int = 1
    ) {
        self.maxDepth = max(1, min(32, maxDepth))
        self.maxQuiescenceDepth = max(0, min(16, maxQuiescenceDepth))
        self.aspirationWindowCp = max(15, aspirationWindowCp)
        self.maxNodes = max(0, maxNodes)
        self.nnue = nnue
        self.nativeNNUE = nil
        self.threads = max(1, min(12, threads))
    }

    public init(
        maxDepth: Int = 16,
        maxQuiescenceDepth: Int = 8,
        aspirationWindowCp: Int32 = 50,
        maxNodes: Int = 0,
        nativeNNUE: NativeChessNNUEEvaluator,
        threads: Int = 1
    ) {
        self.init(
            maxDepth: maxDepth,
            maxQuiescenceDepth: maxQuiescenceDepth,
            aspirationWindowCp: aspirationWindowCp,
            maxNodes: maxNodes,
            nnue: nil,
            threads: threads
        )
        self.nativeNNUE = nativeNNUE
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
        table.newSearchGeneration()
        var accessor = ChessTTAccessor(local: table)
        table = ChessTranspositionTable(sizePowerOfTwo: 8)
        let res = runContext(
            position: position,
            accessor: &accessor,
            historyHashes: historyHashes,
            rootPriors: rootPriors,
            config: config,
            control: SearchRunControl(deadline: deadline)
        )
        if let updated = accessor.takeLocal() {
            table = updated
        }
        return res
    }

    static func runContext(
        position: Chess,
        accessor: inout ChessTTAccessor,
        historyHashes: [UInt64],
        rootPriors: [Int: Float],
        config: ChessDeepSearchConfig,
        control: SearchRunControl
    ) -> ChessDeepSearchResult {
        let start = ContinuousClock.now
        var ctx = DeepSearchContext(
            rootPosition: position,
            historyHashes: historyHashes,
            rootPriors: rootPriors,
            config: config,
            control: control
        )
        let outcome = ctx.iterativeDeepening(position: position, table: &accessor)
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

struct SearchWindow {
    let depth: Int
    let ply: Int
    var alpha: Int32
    let beta: Int32
    let inCheck: Bool
    let allowNullMove: Bool

    init(
        depth: Int,
        ply: Int,
        alpha: Int32,
        beta: Int32,
        inCheck: Bool = false,
        allowNullMove: Bool = true
    ) {
        self.depth = depth
        self.ply = ply
        self.alpha = alpha
        self.beta = beta
        self.inCheck = inCheck
        self.allowNullMove = allowNullMove
    }
}

struct DeepSearchContext {
    static let mateScore: Int32 = ChessTranspositionTable.mateScore
    static let mateThreshold: Int32 = ChessTranspositionTable.mateThreshold
    static let maxPly = 64

    let deadline: ContinuousClock.Instant
    let config: ChessDeepSearchConfig
    let historySet: Set<UInt64>
    let rootPriors: [Int: Float]
    let stopFlag: SMPStopSignal?
    let startDepth: Int

    var nodesVisited = 0
    var ttHits = 0
    var timedOut = false
    var currentIterDepth = 1
    var pathHashes = InlineArray<72, UInt64>(repeating: 0)
    var killersPrimary = InlineArray<72, UInt16>(repeating: 0)
    var killersSecondary = InlineArray<72, UInt16>(repeating: 0)
    var historyScores: [Int32]
    var nnueStack: HalfKAAccumStack?

    init(
        rootPosition: Chess,
        historyHashes: [UInt64],
        rootPriors: [Int: Float],
        config: ChessDeepSearchConfig,
        control: SearchRunControl
    ) {
        self.deadline = control.deadline
        self.config = config
        self.historySet = Set(historyHashes)
        self.rootPriors = rootPriors
        self.stopFlag = control.stopFlag
        self.startDepth = max(1, min(config.maxDepth, control.startDepth))
        self.historyScores = [Int32](repeating: 0, count: 2 * 4096)
        if let nnue = config.nnue {
            var stack = HalfKAAccumStack(maxPly: 72)
            stack.reset(rootPosition: rootPosition, nnue: nnue)
            self.nnueStack = stack
        } else {
            self.nnueStack = nil
        }
    }

    mutating func iterativeDeepening(
        position: Chess,
        table: inout ChessTTAccessor
    ) -> (bestAction: Int, bestUCI: String, score: Int32, completedDepth: Int) {
        let rootMoves = position.allSearchMoves()
        guard rootMoves.count > 0 else {
            let terminal: Int32 = position.isChecked ? -Self.mateScore : 0
            return (0, "", terminal, 0)
        }
        var bestMove = rootMoves[0]
        var bestScore: Int32 = 0
        var prevPrevScore: Int32 = 0
        var completedDepth = 0
        pathHashes[0] = position.fastZobristHash
        if rootMoves.count == 1 {
            pushNNUEChild(before: position, move: bestMove, childPly: 1)
            let child = position.applyingSearchMove(bestMove)
            let score = -evaluateLeaf(child, ply: 1)
            return (bestMove.action, position.uciString(for: bestMove), score, 1)
        }
        for depth in startDepth ... config.maxDepth {
            currentIterDepth = depth
            let initDelta = Self.initialAspirationDelta(
                base: config.aspirationWindowCp, depth: depth,
                prevScore: bestScore, prevPrevScore: prevPrevScore)
            let iter = searchIteration(
                position: position, depth: depth, prevScore: bestScore,
                aspirationDelta: initDelta, bestMoveSoFar: bestMove, table: &table)
            if timedOut && (completedDepth > 0 || depth > startDepth) { break }
            prevPrevScore = bestScore
            bestMove = iter.move
            bestScore = iter.score
            completedDepth = depth
            if abs(bestScore) >= Self.mateThreshold && depth >= 3 { break }
            if ContinuousClock.now >= deadline || stopFlag?.isStopped == true { break }
        }
        return (bestMove.action, position.uciString(for: bestMove), bestScore, completedDepth)
    }
}

extension DeepSearchContext {
    private mutating func searchIteration(
        position: Chess,
        depth: Int,
        prevScore: Int32,
        aspirationDelta: Int32,
        bestMoveSoFar: ChessMove,
        table: inout ChessTTAccessor
    ) -> (score: Int32, move: ChessMove) {
        let ttBest: Int32 = depth == 1 ? -1 : Int32(bestMoveSoFar.action)
        guard depth >= 4 && abs(prevScore) < 25_000 else {
            let full = SearchWindow(depth: depth, ply: 0, alpha: -Self.mateScore, beta: Self.mateScore)
            return searchRootWindow(position: position, window: full, ttBestAction: ttBest, table: &table)
        }
        var delta = aspirationDelta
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
        table: inout ChessTTAccessor
    ) -> (score: Int32, move: ChessMove) {
        var moves = position.allSearchMoves()
        let bitboards = ChessBitboardState(board: position.board)
        var scores = scoreMoves(position: position, moves: moves, bitboards: bitboards, ttBestAction: ttBestAction, ply: 0)
        var alpha = window.alpha
        var bestScore = -Self.mateScore - 1
        var bestMove = moves[0]
        let inCheck = position.isChecked
        let ext = inCheck ? 1 : 0
        for index in 0 ..< moves.count {
            pickNextMove(at: index, moves: &moves, scores: &scores)
            let move = moves[index]
            pushNNUEChild(before: position, move: move, childPly: 1)
            let child = position.applyingSearchMove(move)
            let childWin = SearchWindow(
                depth: window.depth - 1 + ext, ply: 1, alpha: alpha,
                beta: window.beta, inCheck: child.isChecked)
            let score = searchChild(child: child, window: childWin, moveIndex: index, allowLMR: false, table: &table)
            if timedOut && currentIterDepth > startDepth { break }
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
        table: inout ChessTTAccessor
    ) -> Int32 {
        checkBudget()
        if timedOut { return 0 }
        let hash = position.fastZobristHash
        if window.ply > 0 && (position.isRuleDraw || isRepetition(hash: hash, ply: window.ply)) {
            return 0
        }
        if window.ply >= Self.maxPly {
            return evaluateLeaf(position, ply: window.ply)
        }
        let isPV = (window.beta - window.alpha) > 1
        let ttResult = table.probe(hash: hash, ply: window.ply)
        let allowStaleCutoff = position.halfmoveClock < 4 && historySet.isEmpty
        if let cutoff = probeTTCutoff(ttResult, window: window, isPV: isPV, allowStale: allowStaleCutoff) {
            return cutoff
        }
        let inCheck = window.inCheck
        var bitboards: ChessBitboardState?
        if let leafScore = tryLeafOrStaticPrune(
            position: position, window: window, isPV: isPV, bitboards: &bitboards, table: &table
        ) {
            return leafScore
        }
        var moves = position.allSearchMoves()
        if moves.count == 0 { return inCheck ? -(Self.mateScore - Int32(window.ply)) : 0 }
        pathHashes[window.ply] = hash
        let ttAction = ttResult?.bestAction ?? -1
        let reducedDepth = (window.depth >= 4 && ttAction < 0) ? (window.depth - 1) : window.depth
        let searchWindow = reducedDepth == window.depth
            ? window
            : SearchWindow(
                depth: reducedDepth, ply: window.ply, alpha: window.alpha,
                beta: window.beta, inCheck: window.inCheck, allowNullMove: window.allowNullMove)
        return searchMoves(
            position: position, moves: &moves, window: searchWindow,
            ttAction: ttAction, cachedBitboards: bitboards, table: &table)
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
        isPV: Bool,
        bitboards: inout ChessBitboardState?,
        table: inout ChessTTAccessor
    ) -> Int32? {
        if window.depth <= 0 && !window.inCheck {
            let qWin = SearchWindow(
                depth: config.maxQuiescenceDepth, ply: window.ply,
                alpha: window.alpha, beta: window.beta, inCheck: false, allowNullMove: false)
            return quiescence(position: position, window: qWin)
        }
        return tryNullMoveAndRFP(position: position, window: window, isPV: isPV, bitboards: &bitboards, table: &table)
    }
}

extension DeepSearchContext {
    private mutating func searchMoves(
        position: Chess,
        moves: inout ChessSearchMoves,
        window: SearchWindow,
        ttAction: Int32,
        cachedBitboards: ChessBitboardState?,
        table: inout ChessTTAccessor
    ) -> Int32 {
        let isPV = (window.beta - window.alpha) > 1
        let inCheck = window.inCheck
        let bitboards = cachedBitboards ?? ChessBitboardState(board: position.board)
        var scores = scoreMoves(position: position, moves: moves, bitboards: bitboards, ttBestAction: ttAction, ply: window.ply)
        var alpha = window.alpha
        var bestScore = -Self.mateScore - 1
        var bestAction: Int32 = -1
        let ext = inCheck && window.ply < Self.maxPly - 4 ? 1 : 0
        let allowLMRBase = window.depth >= 3 && !inCheck && !position.isZugzwangProne
        var triedQuiets = InlineArray<32, UInt16>(repeating: 0)
        var triedCount = 0
        for index in 0 ..< moves.count {
            pickNextMove(at: index, moves: &moves, scores: &scores)
            let move = moves[index]
            let isTactical = position.isCaptureOrPromotion(move)
            let isKiller = scores[index] >= 890_000
            let child = position.applyingSearchMove(move)
            let childInCheck = child.isChecked
            let quietCheck = LateQuietCheck(
                isPV: isPV, inCheck: inCheck, isTactical: isTactical, isKiller: isKiller,
                childInCheck: childInCheck, bestScore: bestScore, depth: window.depth, moveIndex: index
            )
            if Self.shouldPruneLateQuiet(quietCheck) { continue }
            pushNNUEChild(before: position, move: move, childPly: window.ply + 1)
            let allowLMR = allowLMRBase && quietCheck.isLMREligible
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
                if !isTactical {
                    recordQuietCutoffsAndMalus(
                        cutoffMove: move, triedQuiets: triedQuiets, triedCount: triedCount,
                        whiteToMove: position.whiteToMove, ply: window.ply, depth: window.depth)
                }
                break
            }
            if !isTactical && triedCount < 32 {
                triedQuiets[triedCount] = UInt16(move.from) << 6 | UInt16(move.to)
                triedCount += 1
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
        table: inout ChessTTAccessor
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
        table: inout ChessTTAccessor
    ) -> Int32 {
        if moveIndex == 0 {
            let full = SearchWindow(
                depth: window.depth, ply: window.ply, alpha: -window.beta,
                beta: -window.alpha, inCheck: window.inCheck)
            return -negamax(position: child, window: full, table: &table)
        }
        let reduction = allowLMR ? Self.lmrReduction(depth: window.depth, moveIndex: moveIndex) : 0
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
}

extension DeepSearchContext {
    private func scoreMoves(
        position: Chess,
        moves: borrowing ChessSearchMoves,
        bitboards: ChessBitboardState,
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
                let mvv = Chess.pieceCentipawns(kind: victim) * 10 - Chess.pieceCentipawns(kind: attacker)
                let see = bitboards.staticExchangeEvaluation(board: position.board, move: move)
                scores[index] = see >= 0 ? (1_000_000 + see + mvv) : (-100_000 + see)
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

    func scoreQuiescenceMoves(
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
}
