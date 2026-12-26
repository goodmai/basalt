import BasaltEnvs

public struct DraughtsSearchConfig: Sendable, Equatable {
    public var maxDepth: Int
    public var minDepth: Int
    public var timeLimit: Duration
    public var maxNodes: Int
    public var quiescenceDepth: Int
    public var aspirationWindow: Int

    public init(
        maxDepth: Int = 20,
        minDepth: Int = 1,
        timeLimit: Duration = .milliseconds(100),
        maxNodes: Int = Int.max,
        quiescenceDepth: Int = 12,
        aspirationWindow: Int = 45
    ) {
        self.maxDepth = max(1, maxDepth)
        self.minDepth = max(1, min(minDepth, self.maxDepth))
        self.timeLimit = timeLimit
        self.maxNodes = max(1, maxNodes)
        self.quiescenceDepth = max(0, quiescenceDepth)
        self.aspirationWindow = max(10, aspirationWindow)
    }
}

public struct DraughtsSearchResult: Sendable, Equatable {
    public let bestAction: Int?
    public let score: Int
    public let depth: Int
    public let nodes: Int
    public let elapsedSeconds: Double

    public var nodesPerSecond: Double {
        elapsedSeconds > 0 ? Double(nodes) / elapsedSeconds : Double(nodes)
    }

    public init(
        bestAction: Int?,
        score: Int,
        depth: Int,
        nodes: Int,
        elapsedSeconds: Double
    ) {
        self.bestAction = bestAction
        self.score = score
        self.depth = depth
        self.nodes = nodes
        self.elapsedSeconds = elapsedSeconds
    }
}

private final class DraughtsMoveSlot {
    var buffer = DraughtsMoveBuffer()
}

private struct DraughtsMoveBuffer {
    var actions = InlineArray<192, Int16>(repeating: 0)
    var scores = InlineArray<192, Int32>(repeating: 0)
    var count = 0

    mutating func populate(from mask: ActionMask, wordCount: Int) {
        count = 0
        for index in 0 ..< wordCount {
            var word = mask.words[index]
            let base = index << 6
            while word != 0 {
                if count < 192 {
                    actions[count] = Int16(base | word.trailingZeroBitCount)
                    count += 1
                }
                word &= word - 1
            }
        }
    }

    mutating func pickBest(startingAt index: Int) -> Int {
        var bestIdx = index
        var bestScore = scores[index]
        var cursor = index + 1
        while cursor < count {
            if scores[cursor] > bestScore {
                bestScore = scores[cursor]
                bestIdx = cursor
            }
            cursor += 1
        }
        if bestIdx != index {
            let tmpA = actions[index]
            actions[index] = actions[bestIdx]
            actions[bestIdx] = tmpA
            let tmpS = scores[index]
            scores[index] = scores[bestIdx]
            scores[bestIdx] = tmpS
        }
        return Int(actions[index])
    }
}

private struct SearchFrame {
    let depth: Int
    let ply: Int
    let alpha: Int
    let beta: Int
    let extensionPly: Int
    let key: UInt64
}

private struct ChildMoveFrame {
    let action: Int
    let moveIndex: Int
    let depth: Int
    let ply: Int
    let low: Int
    let beta: Int
    let extensionPly: Int
}

private struct DraughtsSearchState<Board: DraughtsSearchBoard> {
    static var maxPly: Int { 64 }
    static var infinity: Int { 30_000 }
    static var winScore: Int { DraughtsTranspositionTable.winScore }
    static var winThreshold: Int { DraughtsTranspositionTable.winThreshold }

    let config: DraughtsSearchConfig
    let deadline: ContinuousClock.Instant
    let repeatedHistory: Set<UInt64>
    let moveSlots: [DraughtsMoveSlot]
    let incrementalNNUE: DraughtsIncrementalNNUE?
    var nodes = 0
    var stopped = false
    var allowStop = false
    var rootBestAction = -1
    var searchPath = InlineArray<64, UInt64>(repeating: 0)
    var searchPathValid = InlineArray<64, Bool>(repeating: false)
    var killer1 = InlineArray<64, Int16>(repeating: -1)
    var killer2 = InlineArray<64, Int16>(repeating: -1)
    var historyTable: [Int32]

    init(
        config: DraughtsSearchConfig,
        deadline: ContinuousClock.Instant,
        historyHashes: [UInt64],
        variantNNUE: DraughtsVariantNNUE? = nil
    ) {
        self.config = config
        self.deadline = deadline
        self.repeatedHistory = DraughtsDeepSearch.repeatedHistorySet(historyHashes)
        self.moveSlots = (0 ..< Self.maxPly).map { _ in DraughtsMoveSlot() }
        self.incrementalNNUE = variantNNUE.map { DraughtsIncrementalNNUE(variant: $0, maxPly: Self.maxPly) }
        self.historyTable = [Int32](repeating: 0, count: Board.actionSpaceSize)
    }

    mutating func run(position: Board, table: inout DraughtsTranspositionTable) -> DraughtsSearchResult {
        let start = ContinuousClock.now
        let rootSlot = moveSlots[0]
        rootSlot.buffer.populate(from: position.legalMask, wordCount: Board.maskWordCount)
        guard position.outcome == .ongoing, rootSlot.buffer.count > 0 else {
            return DraughtsSearchResult(bestAction: nil, score: 0, depth: 0, nodes: 0, elapsedSeconds: 0)
        }
        incrementalNNUE?.setRoot(position.nnuePlanes)
        table.newSearch()
        var bestAction = Int(rootSlot.buffer.actions[0])
        var bestScore = 0
        var prevPrevScore = 0
        var completedDepth = 0
        let targetDepth = rootSlot.buffer.count == 1 ? 1 : config.maxDepth

        for depth in 1 ... targetDepth {
            allowStop = depth > config.minDepth
            let delta = Self.initialAspirationDelta(
                base: config.aspirationWindow, depth: depth, prevScore: bestScore, prevPrevScore: prevPrevScore)
            let score = aspirationSearch(position: position, depth: depth, prevScore: bestScore, initialDelta: delta, table: &table)
            if stopped { break }
            prevPrevScore = bestScore
            bestScore = score
            if rootBestAction >= 0 { bestAction = rootBestAction }
            completedDepth = depth
            if abs(bestScore) >= Self.winThreshold { break }
            if depth >= config.minDepth, ContinuousClock.now >= deadline || nodes >= config.maxNodes { break }
        }
        let elapsed = durationSeconds(ContinuousClock.now - start)
        return DraughtsSearchResult(
            bestAction: bestAction,
            score: bestScore,
            depth: completedDepth,
            nodes: nodes,
            elapsedSeconds: elapsed
        )
    }

    private mutating func aspirationSearch(
        position: Board,
        depth: Int,
        prevScore: Int,
        initialDelta: Int,
        table: inout DraughtsTranspositionTable
    ) -> Int {
        if depth < 4 || abs(prevScore) >= Self.winThreshold {
            return searchNode(position: position, depth: depth, ply: 0, alpha: -Self.infinity, beta: Self.infinity, table: &table)
        }
        var delta = initialDelta
        var alpha = max(-Self.infinity, prevScore - delta)
        var beta = min(Self.infinity, prevScore + delta)
        while true {
            let score = searchNode(position: position, depth: depth, ply: 0, alpha: alpha, beta: beta, table: &table)
            if stopped { return score }
            if score <= alpha {
                alpha = delta >= 600 ? -Self.infinity : max(-Self.infinity, alpha - delta)
                delta *= 2
            } else if score >= beta {
                beta = delta >= 600 ? Self.infinity : min(Self.infinity, beta + delta)
                delta *= 2
            } else {
                return score
            }
        }
    }

    mutating func searchNode(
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
        if ply >= Self.maxPly - 1 { return evaluateLeaf(position, ply: ply) }
        if depth <= 0 {
            return quiescence(
                position: position, qDepth: config.quiescenceDepth, ply: ply, alpha: alpha, beta: beta)
        }

        let key = position.positionHash
        let probe = table.probe(key: key, depth: depth, ply: ply, alpha: alpha, beta: beta)
        if ply > 0, probe.usable { return probe.score }
        if let pruned = tryStaticPruning(position: position, depth: depth, ply: ply, alpha: alpha, beta: beta) {
            return pruned
        }

        let slot = moveSlots[ply]
        slot.buffer.populate(from: position.legalMask, wordCount: Board.maskWordCount)
        if slot.buffer.count == 0 { return -Self.winScore + ply }

        scoreMoves(&slot.buffer, position: position, ttAction: probe.bestAction, ply: ply)
        searchPath[ply] = repHash
        searchPathValid[ply] = !position.isMidCaptureChain
        let extensionPly = (slot.buffer.count == 1 && !position.isMidCaptureChain && ply < 32) ? 1 : 0
        let frame = SearchFrame(
            depth: depth, ply: ply, alpha: alpha, beta: beta, extensionPly: extensionPly, key: key)
        return searchMoves(position: position, slot: slot, frame: frame, table: &table)
    }

    private mutating func searchMoves(
        position: Board,
        slot: DraughtsMoveSlot,
        frame: SearchFrame,
        table: inout DraughtsTranspositionTable
    ) -> Int {
        var low = frame.alpha
        var best = -Self.infinity
        var bestMove = Int(slot.buffer.actions[0])

        for idx in 0 ..< slot.buffer.count {
            let action = slot.buffer.pickBest(startingAt: idx)
            let child = ChildMoveFrame(
                action: action, moveIndex: idx, depth: frame.depth, ply: frame.ply,
                low: low, beta: frame.beta, extensionPly: frame.extensionPly)
            let score = evaluateChild(position: position, child: child, table: &table)
            if stopped { return 0 }
            if score > best {
                best = score
                bestMove = action
            }
            if score > low { low = score }
            if low >= frame.beta {
                recordCutoff(action: action, depth: frame.depth, ply: frame.ply, isTactical: position.isTactical(action))
                break
            }
        }
        if frame.ply == 0 { rootBestAction = bestMove }
        let bound: DraughtsTTBound = best <= frame.alpha ? .upper : (best >= frame.beta ? .lower : .exact)
        table.store(key: frame.key, score: best, bestAction: bestMove, depth: frame.depth, ply: frame.ply, bound: bound)
        return best
    }
}

extension DraughtsSearchState {
    @inline(never)
    private func advanceChild(position: Board, action: Int, ply: Int) -> (next: Board, sideToMoveChanged: Bool)? {
        var next = position
        guard let step = try? next.step(action) else { return nil }
        incrementalNNUE?.pushChild(
            ply: ply, from: position.nnuePlanes, to: next.nnuePlanes, sideToMoveChanged: step.sideToMoveChanged
        )
        return (next, step.sideToMoveChanged)
    }

    private mutating func evaluateChild(
        position: Board,
        child: ChildMoveFrame,
        table: inout DraughtsTranspositionTable
    ) -> Int {
        guard let stepped = advanceChild(position: position, action: child.action, ply: child.ply) else {
            return -Self.infinity
        }
        if !stepped.sideToMoveChanged {
            return searchNode(
                position: stepped.next, depth: child.depth, ply: child.ply + 1,
                alpha: child.low, beta: child.beta, table: &table)
        }
        let nextDepth = max(0, child.depth - 1 + child.extensionPly)
        if child.moveIndex == 0 {
            return -searchNode(
                position: stepped.next, depth: nextDepth, ply: child.ply + 1,
                alpha: -child.beta, beta: -child.low, table: &table)
        }
        let reduction = lmrReduction(position: position, child: child)
        return searchLateChild(next: stepped.next, child: child, nextDepth: nextDepth, reduction: reduction, table: &table)
    }

    private func lmrReduction(position: Board, child: ChildMoveFrame) -> Int {
        guard child.depth >= 4, child.moveIndex >= 4, child.extensionPly == 0,
              !position.isMidCaptureChain, !position.isTactical(child.action)
        else { return 0 }
        return (child.depth >= 7 && child.moveIndex >= 7) ? 2 : 1
    }

    private mutating func searchLateChild(
        next: Board,
        child: ChildMoveFrame,
        nextDepth: Int,
        reduction: Int,
        table: inout DraughtsTranspositionTable
    ) -> Int {
        let probeDepth = reduction > 0 ? max(2, nextDepth - reduction) : nextDepth
        let nullVal = -searchNode(
            position: next, depth: probeDepth, ply: child.ply + 1,
            alpha: -child.low - 1, beta: -child.low, table: &table)
        guard !stopped, nullVal > child.low else { return nullVal }
        if reduction == 0, nullVal >= child.beta { return nullVal }
        return -searchNode(
            position: next, depth: nextDepth, ply: child.ply + 1,
            alpha: -child.beta, beta: -child.low, table: &table)
    }

    mutating func quiescence(
        position: Board,
        qDepth: Int,
        ply: Int,
        alpha: Int,
        beta: Int
    ) -> Int {
        checkStop()
        if stopped { return 0 }
        if position.outcome == .sideToMoveLost { return -Self.winScore + ply }
        if position.outcome == .draw { return 0 }
        if ply >= Self.maxPly - 1 { return evaluateLeaf(position, ply: ply) }

        let forcedCapture = position.hasAnyCapture()
        var low = alpha
        if !forcedCapture {
            let standPat = evaluateLeaf(position, ply: ply)
            if standPat >= beta { return beta }
            if standPat > low { low = standPat }
            if qDepth <= 0 || !position.hasQuietPromotionCandidate { return low }
        } else if qDepth <= 0 && !position.isMidCaptureChain {
            return evaluateLeaf(position, ply: ply)
        }

        let slot = moveSlots[ply]
        slot.buffer.populate(from: position.legalMask, wordCount: Board.maskWordCount)
        if slot.buffer.count == 0 { return -Self.winScore + ply }

        let frame = SearchFrame(depth: qDepth, ply: ply, alpha: low, beta: beta, extensionPly: forcedCapture ? 1 : 0, key: 0)
        return searchQuiescenceMoves(position: position, slot: slot, frame: frame)
    }

    private mutating func searchQuiescenceMoves(
        position: Board,
        slot: DraughtsMoveSlot,
        frame: SearchFrame
    ) -> Int {
        let forcedCapture = frame.extensionPly == 1
        var currentLow = frame.alpha
        var best = forcedCapture ? -Self.infinity : frame.alpha
        for idx in 0 ..< slot.buffer.count {
            let action = Int(slot.buffer.actions[idx])
            if !forcedCapture && !position.isTactical(action) { continue }
            guard let stepped = advanceChild(position: position, action: action, ply: frame.ply) else { continue }
            let score = stepped.sideToMoveChanged
                ? -quiescence(position: stepped.next, qDepth: frame.depth - 1, ply: frame.ply + 1, alpha: -frame.beta, beta: -currentLow)
                : quiescence(position: stepped.next, qDepth: frame.depth, ply: frame.ply + 1, alpha: currentLow, beta: frame.beta)
            if stopped { return 0 }
            if score > best { best = score }
            if score > currentLow { currentLow = score }
            if currentLow >= frame.beta { return frame.beta }
        }
        return best
    }
}

extension DraughtsSearchState {
    func scoreMoves(_ moves: inout DraughtsMoveBuffer, position: Board, ttAction: Int, ply: Int) {
        let k1 = Int(killer1[ply])
        let k2 = Int(killer2[ply])
        for idx in 0 ..< moves.count {
            let action = Int(moves.actions[idx])
            if action == ttAction {
                moves.scores[idx] = 1_000_000
            } else if position.isCaptureAction(action) {
                moves.scores[idx] = 600_000 + historyTable[action]
            } else if position.isTactical(action) {
                moves.scores[idx] = 520_000 + historyTable[action]
            } else if action == k1 {
                moves.scores[idx] = 400_000
            } else if action == k2 {
                moves.scores[idx] = 390_000
            } else {
                moves.scores[idx] = historyTable[action]
            }
        }
    }

    mutating func recordCutoff(action: Int, depth: Int, ply: Int, isTactical: Bool) {
        guard !isTactical else { return }
        let act16 = Int16(action)
        if killer1[ply] != act16 {
            killer2[ply] = killer1[ply]
            killer1[ply] = act16
        }
        let bonus = Int32(depth * depth)
        historyTable[action] = min(historyTable[action] + bonus, 250_000)
    }

    func isRepetition(repHash: UInt64, ply: Int) -> Bool {
        for idx in 0 ..< ply where searchPathValid[idx] && searchPath[idx] == repHash {
            return true
        }
        return !repeatedHistory.isEmpty && repeatedHistory.contains(repHash)
    }

    static func initialAspirationDelta(base: Int, depth: Int, prevScore: Int, prevPrevScore: Int) -> Int {
        guard depth >= 5, abs(prevScore) < Self.winThreshold, abs(prevPrevScore) < Self.winThreshold else {
            return base
        }
        let oscillation = abs(prevScore - prevPrevScore)
        guard oscillation > base else { return base }
        return min(240, oscillation + 15)
    }

    mutating func checkStop() {
        nodes += 1
        guard allowStop, (nodes & 1023) == 0 else { return }
        if nodes >= config.maxNodes || ContinuousClock.now >= deadline {
            stopped = true
        }
    }

    func durationSeconds(_ duration: Duration) -> Double {
        let c = duration.components
        return Double(c.seconds) + Double(c.attoseconds) * 1e-18
    }

    private func evaluateLeaf(_ position: Board, ply: Int) -> Int {
        if let incrementalNNUE { return incrementalNNUE.evaluate(ply: ply, planes: position.nnuePlanes) }
        return position.staticEvaluate()
    }

    private mutating func tryStaticPruning(
        position: Board,
        depth: Int,
        ply: Int,
        alpha: Int,
        beta: Int
    ) -> Int? {
        guard beta - alpha == 1,
              ply > 0,
              depth <= 4,
              !position.isMidCaptureChain,
              !position.hasAnyCapture(),
              abs(beta) < Self.winThreshold
        else { return nil }
        let staticEval = evaluateLeaf(position, ply: ply)
        if staticEval - 95 * depth >= beta { return staticEval }
        if depth == 1, staticEval + 180 <= alpha {
            let qScore = quiescence(
                position: position, qDepth: config.quiescenceDepth, ply: ply, alpha: alpha, beta: beta)
            if stopped || qScore <= alpha { return qScore }
        }
        return nil
    }
}

public enum DraughtsDeepSearch {
    public static func search(
        _ position: Draughts100,
        config: DraughtsSearchConfig = DraughtsSearchConfig(),
        historyHashes: [UInt64] = [],
        table: inout DraughtsTranspositionTable,
        nnue: DraughtsNNUE? = nil
    ) -> DraughtsSearchResult {
        let deadline = ContinuousClock.now.advanced(by: config.timeLimit)
        var state = DraughtsSearchState<Draughts100>(
            config: config, deadline: deadline, historyHashes: historyHashes, variantNNUE: nnue?.draughts100)
        return state.run(position: position, table: &table)
    }

    public static func search(
        _ position: Draughts100,
        config: DraughtsSearchConfig = DraughtsSearchConfig(),
        historyHashes: [UInt64] = [],
        nnue: DraughtsNNUE? = nil
    ) -> DraughtsSearchResult {
        var table = DraughtsTranspositionTable()
        return search(position, config: config, historyHashes: historyHashes, table: &table, nnue: nnue)
    }

    public static func search(
        _ position: Checkers,
        config: DraughtsSearchConfig = DraughtsSearchConfig(),
        historyHashes: [UInt64] = [],
        table: inout DraughtsTranspositionTable,
        nnue: DraughtsNNUE? = nil
    ) -> DraughtsSearchResult {
        let deadline = ContinuousClock.now.advanced(by: config.timeLimit)
        var state = DraughtsSearchState<Checkers>(
            config: config, deadline: deadline, historyHashes: historyHashes, variantNNUE: nnue?.checkers)
        return state.run(position: position, table: &table)
    }

    public static func search(
        _ position: Checkers,
        config: DraughtsSearchConfig = DraughtsSearchConfig(),
        historyHashes: [UInt64] = [],
        nnue: DraughtsNNUE? = nil
    ) -> DraughtsSearchResult {
        var table = DraughtsTranspositionTable()
        return search(position, config: config, historyHashes: historyHashes, table: &table, nnue: nnue)
    }

    public static func repetitionHash(for position: Draughts100) -> UInt64 {
        DraughtsPositionHash.repetitionHash(draughts100: position)
    }

    public static func repetitionHash(for position: Checkers) -> UInt64 {
        DraughtsPositionHash.repetitionHash(checkers: position)
    }

    static func repeatedHistorySet(_ hashes: [UInt64]) -> Set<UInt64> {
        guard hashes.count >= 2 else { return [] }
        var seen: Set<UInt64> = []
        seen.reserveCapacity(hashes.count)
        var repeated: Set<UInt64> = []
        for h in hashes where !seen.insert(h).inserted {
            repeated.insert(h)
        }
        return repeated
    }
}
