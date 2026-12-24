import BasaltEnvs

public struct DraughtsBookBitbaseOptions: Sendable {
    public var ply: Int
    public var historyHashes: [UInt64]
    public var book: DraughtsOpeningBook?
    public var bitbase: DraughtsEndgameBitbase?
    public var seed: UInt64
    public var nnue: DraughtsNNUE?

    public init(
        ply: Int = 0,
        historyHashes: [UInt64] = [],
        book: DraughtsOpeningBook? = nil,
        bitbase: DraughtsEndgameBitbase? = nil,
        seed: UInt64 = 0,
        nnue: DraughtsNNUE? = nil
    ) {
        self.ply = ply
        self.historyHashes = historyHashes
        self.book = book
        self.bitbase = bitbase
        self.seed = seed
        self.nnue = nnue
    }
}

private protocol DraughtsBitbaseProbeBoard: DraughtsSearchBoard {
    static var boardVariant: DraughtsBoardVariant { get }
    var pieceCount: Int { get }
    func probeBitbase(_ bitbase: DraughtsEndgameBitbase) -> DraughtsEndgameProbe?
    func lookupBook(_ book: DraughtsOpeningBook, ply: Int, seed: UInt64) -> DraughtsOpeningBookMove?
}

extension Draughts100: DraughtsBitbaseProbeBoard {
    static var boardVariant: DraughtsBoardVariant { .draughts100 }
    var pieceCount: Int {
        ownMen.nonzeroBitCount + ownKings.nonzeroBitCount
            + (opponentMen & ~capturedMask).nonzeroBitCount
            + (opponentKings & ~capturedMask).nonzeroBitCount
    }

    func probeBitbase(_ bitbase: DraughtsEndgameBitbase) -> DraughtsEndgameProbe? { bitbase.probe(self) }

    func lookupBook(_ book: DraughtsOpeningBook, ply: Int, seed: UInt64) -> DraughtsOpeningBookMove? {
        book.lookup(position: self, ply: ply, seed: seed)
    }
}

extension Checkers: DraughtsBitbaseProbeBoard {
    static var boardVariant: DraughtsBoardVariant { .checkers }
    var pieceCount: Int {
        ownMen.nonzeroBitCount + ownKings.nonzeroBitCount
            + opponentMen.nonzeroBitCount + opponentKings.nonzeroBitCount
    }

    func probeBitbase(_ bitbase: DraughtsEndgameBitbase) -> DraughtsEndgameProbe? { bitbase.probe(self) }

    func lookupBook(_ book: DraughtsOpeningBook, ply: Int, seed: UInt64) -> DraughtsOpeningBookMove? {
        book.lookup(position: self, ply: ply, seed: seed)
    }
}

private struct BitbaseSearchFrame {
    let depth: Int
    let ply: Int
    let alpha: Int
    let beta: Int
    let key: UInt64
}

private enum DraughtsRootBitbaseResolver {
    static func score(for probe: DraughtsEndgameProbe, ply: Int) -> Int {
        let clampedDTC = min(probe.dtc, 500)
        return switch probe.wdl {
        case .win: DraughtsTranspositionTable.winScore - ply - clampedDTC
        case .draw: 0
        case .loss: -DraughtsTranspositionTable.winScore + ply + clampedDTC
        }
    }

    static func resolve<Board: DraughtsBitbaseProbeBoard>(
        position: Board,
        bitbase: DraughtsEndgameBitbase,
        start: ContinuousClock.Instant
    ) -> DraughtsSearchResult? {
        guard !position.isMidCaptureChain, bitbase.variant == Board.boardVariant, position.pieceCount <= bitbase.maxPieces else {
            return nil
        }
        var actions: [Int] = []
        position.legalMask.forEach { actions.append($0) }
        guard !actions.isEmpty else { return nil }
        var probed = 0
        var bestAction = actions[0]
        var bestScore = -30_000
        var bestDTC = 0
        for action in actions {
            var next = position
            guard let step = try? next.step(action),
                  let outcome = evaluateTurn(next, sideChanged: step.sideToMoveChanged, bitbase: bitbase, probed: &probed) else {
                return nil
            }
            if outcome.score > bestScore {
                bestScore = outcome.score
                bestDTC = outcome.dtc
                bestAction = action
            }
        }
        return DraughtsSearchResult(
            bestAction: bestAction,
            score: bestScore,
            depth: max(1, bestDTC),
            nodes: probed,
            elapsedSeconds: durationSeconds(ContinuousClock.now - start)
        )
    }

    static func durationSeconds(_ duration: Duration) -> Double {
        let c = duration.components
        return Double(c.seconds) + Double(c.attoseconds) * 1e-18
    }

    private static func evaluateTurn<Board: DraughtsBitbaseProbeBoard>(
        _ pos: Board,
        sideChanged: Bool,
        bitbase: DraughtsEndgameBitbase,
        probed: inout Int
    ) -> (score: Int, dtc: Int)? {
        if sideChanged {
            probed += 1
            if pos.outcome == .sideToMoveLost { return (DraughtsTranspositionTable.winScore - 1, 1) }
            guard let probe = pos.probeBitbase(bitbase) else { return nil }
            return (-score(for: probe, ply: 1), probe.dtc + 1)
        }
        var actions: [Int] = []
        pos.legalMask.forEach { actions.append($0) }
        var best: (score: Int, dtc: Int)?
        for action in actions {
            var next = pos
            guard let step = try? next.step(action),
                  let child = evaluateTurn(next, sideChanged: step.sideToMoveChanged, bitbase: bitbase, probed: &probed) else {
                return nil
            }
            if let current = best {
                if child.score > current.score { best = child }
            } else {
                best = child
            }
        }
        return best
    }
}

private struct DraughtsBitbaseSearch<Board: DraughtsBitbaseProbeBoard> {
    static var maxPly: Int { 64 }
    static var infinity: Int { 30_000 }
    static var winScore: Int { DraughtsTranspositionTable.winScore }

    let config: DraughtsSearchConfig
    let deadline: ContinuousClock.Instant
    let historyHashes: [UInt64]
    let bitbase: DraughtsEndgameBitbase
    let incrementalNNUE: DraughtsIncrementalNNUE?
    var nodes = 0
    var stopped = false
    var allowStop = false
    var rootBestAction = -1
    var searchPath = InlineArray<64, UInt64>(repeating: 0)
    var searchPathValid = InlineArray<64, Bool>(repeating: false)

    mutating func run(position: Board, table: inout DraughtsTranspositionTable, start: ContinuousClock.Instant) -> DraughtsSearchResult {
        var actions: [Int] = []
        position.legalMask.forEach { actions.append($0) }
        guard !actions.isEmpty else {
            return DraughtsSearchResult(bestAction: nil, score: 0, depth: 0, nodes: 0, elapsedSeconds: 0)
        }
        incrementalNNUE?.setRoot(position.nnuePlanes)
        table.newSearch()
        var bestAction = actions[0]
        var bestScore = 0
        var completedDepth = 0
        let targetDepth = actions.count == 1 ? 1 : config.maxDepth
        for depth in 1 ... targetDepth {
            allowStop = depth > config.minDepth
            let value = searchNode(position: position, depth: depth, ply: 0, alpha: -Self.infinity, beta: Self.infinity, table: &table)
            if stopped { break }
            bestScore = value
            if rootBestAction >= 0 { bestAction = rootBestAction }
            completedDepth = depth
            if abs(bestScore) >= DraughtsTranspositionTable.winThreshold { break }
            if depth >= config.minDepth, ContinuousClock.now >= deadline || nodes >= config.maxNodes { break }
        }
        return DraughtsSearchResult(
            bestAction: bestAction,
            score: bestScore,
            depth: completedDepth,
            nodes: nodes,
            elapsedSeconds: DraughtsRootBitbaseResolver.durationSeconds(ContinuousClock.now - start)
        )
    }

    private mutating func searchNode(
        position: Board,
        depth: Int,
        ply: Int,
        alpha: Int,
        beta: Int,
        table: inout DraughtsTranspositionTable
    ) -> Int {
        checkStop()
        if stopped { return 0 }
        if position.outcome == .sideToMoveLost { return -Self.winScore + ply }
        if position.outcome == .draw { return 0 }
        let repHash = position.repetitionHash
        if ply > 0, !position.isMidCaptureChain, isRepetition(repHash: repHash, ply: ply) { return 0 }
        if ply > 0, !position.isMidCaptureChain, position.pieceCount <= bitbase.maxPieces,
           let probe = position.probeBitbase(bitbase) {
            return DraughtsRootBitbaseResolver.score(for: probe, ply: ply)
        }
        if ply >= Self.maxPly - 1 { return evaluateLeaf(position, ply: ply) }
        if depth <= 0 { return quiescence(position: position, qDepth: config.quiescenceDepth, ply: ply, alpha: alpha, beta: beta) }
        let key = position.positionHash
        let tt = table.probe(key: key, depth: depth, ply: ply, alpha: alpha, beta: beta)
        if ply > 0, tt.usable { return tt.score }
        let ordered = orderedMoves(position: position, ttAction: tt.bestAction)
        guard !ordered.isEmpty else { return -Self.winScore + ply }
        searchPath[ply] = repHash
        searchPathValid[ply] = !position.isMidCaptureChain
        let frame = BitbaseSearchFrame(depth: depth, ply: ply, alpha: alpha, beta: beta, key: key)
        return expandMoves(position: position, moves: ordered, frame: frame, table: &table)
    }

    private mutating func expandMoves(
        position: Board,
        moves: [Int],
        frame: BitbaseSearchFrame,
        table: inout DraughtsTranspositionTable
    ) -> Int {
        var low = frame.alpha
        var best = -Self.infinity
        var bestMove = moves[0]
        for action in moves {
            var next = position
            guard let step = try? next.step(action) else { continue }
            incrementalNNUE?.pushChild(ply: frame.ply, from: position.nnuePlanes, to: next.nnuePlanes, sideToMoveChanged: step.sideToMoveChanged)
            let val = step.sideToMoveChanged
                ? -searchNode(position: next, depth: frame.depth - 1, ply: frame.ply + 1, alpha: -frame.beta, beta: -low, table: &table)
                : searchNode(position: next, depth: frame.depth, ply: frame.ply + 1, alpha: low, beta: frame.beta, table: &table)
            if stopped { return 0 }
            if val > best {
                best = val
                bestMove = action
            }
            if val > low { low = val }
            if low >= frame.beta { break }
        }
        if frame.ply == 0 { rootBestAction = bestMove }
        let bound: DraughtsTTBound = best <= frame.alpha ? .upper : (best >= frame.beta ? .lower : .exact)
        table.store(key: frame.key, score: best, bestAction: bestMove, depth: frame.depth, ply: frame.ply, bound: bound)
        return best
    }
}

extension DraughtsBitbaseSearch {
    private mutating func quiescence(position: Board, qDepth: Int, ply: Int, alpha: Int, beta: Int) -> Int {
        checkStop()
        if stopped { return 0 }
        if position.outcome == .sideToMoveLost { return -Self.winScore + ply }
        if position.outcome == .draw { return 0 }
        if !position.isMidCaptureChain, position.pieceCount <= bitbase.maxPieces,
           let probe = position.probeBitbase(bitbase) {
            return DraughtsRootBitbaseResolver.score(for: probe, ply: ply)
        }
        if ply >= Self.maxPly - 1 { return evaluateLeaf(position, ply: ply) }
        let forced = position.hasAnyCapture()
        var low = alpha
        if !forced {
            let standPat = evaluateLeaf(position, ply: ply)
            if standPat >= beta { return beta }
            if standPat > low { low = standPat }
            if qDepth <= 0 || !position.hasQuietPromotionCandidate { return low }
        } else if qDepth <= 0 && !position.isMidCaptureChain {
            return evaluateLeaf(position, ply: ply)
        }
        return expandQuiescence(position: position, frame: BitbaseSearchFrame(depth: qDepth, ply: ply, alpha: low, beta: beta, key: forced ? 1 : 0))
    }

    private mutating func expandQuiescence(position: Board, frame: BitbaseSearchFrame) -> Int {
        let forced = frame.key == 1
        var low = frame.alpha
        var best = forced ? -Self.infinity : low
        var actions: [Int] = []
        position.legalMask.forEach { actions.append($0) }
        for action in actions where forced || position.isTactical(action) {
            var next = position
            guard let step = try? next.step(action) else { continue }
            incrementalNNUE?.pushChild(ply: frame.ply, from: position.nnuePlanes, to: next.nnuePlanes, sideToMoveChanged: step.sideToMoveChanged)
            let val = step.sideToMoveChanged
                ? -quiescence(position: next, qDepth: frame.depth - 1, ply: frame.ply + 1, alpha: -frame.beta, beta: -low)
                : quiescence(position: next, qDepth: frame.depth, ply: frame.ply + 1, alpha: low, beta: frame.beta)
            if stopped { return 0 }
            if val > best { best = val }
            if val > low { low = val }
            if low >= frame.beta { return frame.beta }
        }
        return best
    }

    private func orderedMoves(position: Board, ttAction: Int) -> [Int] {
        var moves: [Int] = []
        position.legalMask.forEach { moves.append($0) }
        moves.sort { lhs, rhs in
            movePriority(lhs, position: position, ttAction: ttAction) > movePriority(rhs, position: position, ttAction: ttAction)
        }
        return moves
    }

    private func movePriority(_ action: Int, position: Board, ttAction: Int) -> Int {
        if action == ttAction { return 3 }
        if position.isCaptureAction(action) { return 2 }
        return position.isTactical(action) ? 1 : 0
    }

    private func evaluateLeaf(_ position: Board, ply: Int) -> Int {
        if let incrementalNNUE { return incrementalNNUE.evaluate(ply: ply, planes: position.nnuePlanes) }
        return position.staticEvaluate()
    }

    private func isRepetition(repHash: UInt64, ply: Int) -> Bool {
        for idx in 0 ..< ply where searchPathValid[idx] && searchPath[idx] == repHash { return true }
        var prior = 0
        for h in historyHashes where h == repHash {
            prior += 1
            if prior >= 2 { return true }
        }
        return false
    }

    private mutating func checkStop() {
        nodes += 1
        guard allowStop, (nodes & 1023) == 0 else { return }
        if nodes >= config.maxNodes || ContinuousClock.now >= deadline { stopped = true }
    }
}

extension DraughtsDeepSearch {
    public static func searchWithBookAndBitbase(
        _ position: Draughts100,
        config: DraughtsSearchConfig = DraughtsSearchConfig(),
        options: DraughtsBookBitbaseOptions = DraughtsBookBitbaseOptions(),
        table: inout DraughtsTranspositionTable
    ) -> DraughtsSearchResult {
        runWithBookAndBitbase(position: position, config: config, options: options, table: &table, variantNNUE: options.nnue?.draughts100) {
            search(position, config: config, historyHashes: options.historyHashes, table: &$0, nnue: options.nnue)
        }
    }

    public static func searchWithBookAndBitbase(
        _ position: Draughts100,
        config: DraughtsSearchConfig = DraughtsSearchConfig(),
        options: DraughtsBookBitbaseOptions = DraughtsBookBitbaseOptions()
    ) -> DraughtsSearchResult {
        var table = DraughtsTranspositionTable()
        return searchWithBookAndBitbase(position, config: config, options: options, table: &table)
    }

    public static func searchWithBookAndBitbase(
        _ position: Checkers,
        config: DraughtsSearchConfig = DraughtsSearchConfig(),
        options: DraughtsBookBitbaseOptions = DraughtsBookBitbaseOptions(),
        table: inout DraughtsTranspositionTable
    ) -> DraughtsSearchResult {
        runWithBookAndBitbase(position: position, config: config, options: options, table: &table, variantNNUE: options.nnue?.checkers) {
            search(position, config: config, historyHashes: options.historyHashes, table: &$0, nnue: options.nnue)
        }
    }

    public static func searchWithBookAndBitbase(
        _ position: Checkers,
        config: DraughtsSearchConfig = DraughtsSearchConfig(),
        options: DraughtsBookBitbaseOptions = DraughtsBookBitbaseOptions()
    ) -> DraughtsSearchResult {
        var table = DraughtsTranspositionTable()
        return searchWithBookAndBitbase(position, config: config, options: options, table: &table)
    }

    private static func runWithBookAndBitbase<Board: DraughtsBitbaseProbeBoard>(
        position: Board,
        config: DraughtsSearchConfig,
        options: DraughtsBookBitbaseOptions,
        table: inout DraughtsTranspositionTable,
        variantNNUE: DraughtsVariantNNUE?,
        fallback: (inout DraughtsTranspositionTable) -> DraughtsSearchResult
    ) -> DraughtsSearchResult {
        let start = ContinuousClock.now
        guard position.outcome == .ongoing else {
            return DraughtsSearchResult(bestAction: nil, score: 0, depth: 0, nodes: 0, elapsedSeconds: 0)
        }
        if !position.isMidCaptureChain,
           let book = options.book,
           let move = position.lookupBook(book, ply: options.ply, seed: options.seed),
           position.legalMask.contains(move.action) {
            return DraughtsSearchResult(
                bestAction: move.action,
                score: 0,
                depth: 0,
                nodes: 0,
                elapsedSeconds: DraughtsRootBitbaseResolver.durationSeconds(ContinuousClock.now - start)
            )
        }
        guard let bitbase = options.bitbase, bitbase.variant == Board.boardVariant else {
            return fallback(&table)
        }
        if let exact = DraughtsRootBitbaseResolver.resolve(position: position, bitbase: bitbase, start: start) {
            return exact
        }
        let deadline = ContinuousClock.now.advanced(by: config.timeLimit)
        var engine = DraughtsBitbaseSearch<Board>(
            config: config,
            deadline: deadline,
            historyHashes: options.historyHashes,
            bitbase: bitbase,
            incrementalNNUE: variantNNUE.map { DraughtsIncrementalNNUE(variant: $0, maxPly: DraughtsBitbaseSearch<Board>.maxPly) }
        )
        return engine.run(position: position, table: &table, start: start)
    }
}
