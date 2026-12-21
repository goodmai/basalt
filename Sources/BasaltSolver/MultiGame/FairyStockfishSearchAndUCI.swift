import Foundation

public enum FairyVariantFamily: String, Sendable, Codable, CaseIterable, Equatable, Hashable {
    case crazyhouse, atomic, antichess, horde
    case threeCheck = "3check"
    case kingOfTheHill = "kingofthehill"
    case racingKings = "racingkings"
    case capablanca, shogi, xiangqi, janggi
}

public enum FairyProtocolDialect: String, Sendable, Codable, CaseIterable, Equatable, Hashable {
    case uci, usi, ucci

    public var initCommand: String { rawValue }
    public var readyCommand: String { "isready" }
    public var readyResponse: String { "readyok" }

    public func setOptionCommand(name: String, value: String) -> String {
        self == .ucci ? "setoption \(name) \(value)" : "setoption name \(name) value \(value)"
    }

    public static func forVariant(_ family: FairyVariantFamily) -> FairyProtocolDialect {
        switch family {
        case .crazyhouse, .atomic, .antichess, .horde, .threeCheck, .kingOfTheHill, .racingKings, .capablanca: return .uci
        case .shogi: return .usi
        case .xiangqi, .janggi: return .ucci
        }
    }

    public static func forVariantName(_ rawName: String) -> FairyProtocolDialect {
        let key = rawName.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            .replacingOccurrences(of: "-", with: "").replacingOccurrences(of: "_", with: "").replacingOccurrences(of: " ", with: "")
        switch key {
        case "shogi", "minishogi", "kyotoshogi", "dobutsu": return .usi
        case "xiangqi", "janggi", "minixiangqi": return .ucci
        default: return .uci
        }
    }
}

public struct VariantSearchNodeConfig: Sendable, Codable, Equatable {
    public let maxDepth: Int; public let maxQuiescenceDepth: Int; public let maxNodes: Int
    public let transpositionTableCapacity: Int; public let verifyAccumulatorParity: Bool

    public init(
        maxDepth: Int = 4, maxQuiescenceDepth: Int = 4, maxNodes: Int = 4_096,
        transpositionTableCapacity: Int = 4_096, verifyAccumulatorParity: Bool = false
    ) {
        self.maxDepth = max(1, maxDepth); self.maxQuiescenceDepth = max(0, maxQuiescenceDepth)
        self.maxNodes = max(1, maxNodes); self.transpositionTableCapacity = max(0, transpositionTableCapacity)
        self.verifyAccumulatorParity = verifyAccumulatorParity
    }
}

public struct VariantSearchMove: Sendable, Equatable {
    public let notation: String; public let delta: VariantMoveDelta
    public let isCapture: Bool; public let isCheck: Bool

    public init(notation: String, delta: VariantMoveDelta, isCapture: Bool = false, isCheck: Bool = false) {
        self.notation = notation; self.delta = delta; self.isCapture = isCapture; self.isCheck = isCheck
    }
}

public struct VariantSearchResult: Sendable, Equatable {
    public let bestMove: VariantSearchMove?; public let scoreCentipawns: Int32
    public let nodesVisited: Int; public let depthReached: Int
    public let accumulatorDriftMaxAbs: Int32; public let principalVariation: [String]

    public init(
        bestMove: VariantSearchMove?, scoreCentipawns: Int32, nodesVisited: Int,
        depthReached: Int, accumulatorDriftMaxAbs: Int32, principalVariation: [String]
    ) {
        self.bestMove = bestMove; self.scoreCentipawns = scoreCentipawns; self.nodesVisited = nodesVisited
        self.depthReached = depthReached; self.accumulatorDriftMaxAbs = accumulatorDriftMaxAbs
        self.principalVariation = principalVariation
    }
}

public struct AccumulatorParitySummary: Sendable, Equatable {
    public let stepsChecked: Int; public let maxCentipawnDiff: Int32
    public let maxAccumulatorLaneDiff: Int32; public let maxPsqtDiff: Int32
    public var isExact: Bool { maxCentipawnDiff == 0 && maxAccumulatorLaneDiff == 0 && maxPsqtDiff == 0 }

    public init(stepsChecked: Int, maxCentipawnDiff: Int32, maxAccumulatorLaneDiff: Int32, maxPsqtDiff: Int32) {
        self.stepsChecked = stepsChecked; self.maxCentipawnDiff = maxCentipawnDiff
        self.maxAccumulatorLaneDiff = maxAccumulatorLaneDiff; self.maxPsqtDiff = maxPsqtDiff
    }
}

enum TranspositionBound: Sendable, Equatable { case exact, lower, upper }
struct TranspositionEntry: Sendable, Equatable {
    let key: UInt64; let depth: Int; let score: Int32; let bound: TranspositionBound; let bestNotation: String?
}
struct SearchNodeEval: Sendable, Equatable { let score: Int32; let pv: [String] }

struct SearchWorkingState {
    var position: VariantBoardPosition; var accumulator: FairyStockfishVariantAccumulator
    let config: VariantSearchNodeConfig; var table: [TranspositionEntry?]
    var nodesVisited: Int = 0; var maxDrift: Int32 = 0; var aborted: Bool = false

    func probe(key: UInt64) -> TranspositionEntry? {
        guard !table.isEmpty else { return nil }
        let entry = table[Int(key % UInt64(table.count))]
        return entry?.key == key ? entry : nil
    }

    mutating func store(_ entry: TranspositionEntry) {
        guard !table.isEmpty else { return }
        let idx = Int(entry.key % UInt64(table.count))
        if let existing = table[idx], existing.key == entry.key, existing.depth > entry.depth { return }
        table[idx] = entry
    }
}

public struct FairyStockfishVariantSearchCore: Sendable {
    public let network: FairyStockfishVariantNNUENetwork
    private static let searchBound: Int32 = 30_000

    public init(network: FairyStockfishVariantNNUENetwork) { self.network = network }

    public static func positionHash(for position: VariantBoardPosition) -> UInt64 {
        var h = mix(0xA1B2C3D4E5F60718 ^ UInt64(bitPattern: Int64(position.geometry.width)))
        h ^= mix(0x1001_0000 &+ UInt64(bitPattern: Int64(position.geometry.height)))
        h ^= mix(0x2002_0000 &+ UInt64(bitPattern: Int64(position.geometry.pocketPieceTypes)))
        h ^= mix(0x3003_0000 &+ UInt64(bitPattern: Int64(position.sideToMove.rawValue)))
        for idx in 0 ..< min(2, position.kingSquares.count) {
            h ^= mix(0x4004_0000 &+ UInt64(idx) &* 0x1000 &+ UInt64(bitPattern: Int64(position.kingSquares[idx])))
        }
        for sq in 0 ..< position.squares.count {
            if let p = position.squares[sq] {
                h ^= mix(0x5005_0000_0000 &+ UInt64(sq) &* 4096 &+ UInt64(p.side.rawValue) &* 256 &+ UInt64(max(0, p.kind)))
            }
        }
        for sIdx in 0 ..< min(2, position.pockets.count) {
            for pType in 0 ..< position.pockets[sIdx].count where position.pockets[sIdx][pType] > 0 {
                h ^= mix(0x6006_0000_0000 &+ UInt64(sIdx) &* 65536 &+ UInt64(pType) &* 256 &+ UInt64(position.pockets[sIdx][pType]))
            }
        }
        return h
    }

    public func verifyIncrementalParity(initial: VariantBoardPosition, moves: [VariantSearchMove]) -> AccumulatorParitySummary {
        verifyIncrementalParity(initial: initial, deltas: moves.map(\.delta))
    }

    public func verifyIncrementalParity(initial: VariantBoardPosition, deltas: [VariantMoveDelta]) -> AccumulatorParitySummary {
        var pos = initial
        var acc = FairyStockfishVariantAccumulator()
        acc.reset(position: pos, network: network)
        var maxCp: Int32 = 0; var maxLane: Int32 = 0; var maxPsqt: Int32 = 0
        compareStep(pos: pos, acc: acc, maxCp: &maxCp, maxLane: &maxLane, maxPsqt: &maxPsqt)
        var undos: [VariantPositionUndo] = []
        undos.reserveCapacity(deltas.count)
        for delta in deltas {
            undos.append(pos.apply(delta))
            acc.makeMove(delta: delta, positionAfter: pos, network: network)
            compareStep(pos: pos, acc: acc, maxCp: &maxCp, maxLane: &maxLane, maxPsqt: &maxPsqt)
        }
        for undo in undos.reversed() {
            pos.revert(undo)
            acc.unmakeMove(network: network)
            compareStep(pos: pos, acc: acc, maxCp: &maxCp, maxLane: &maxLane, maxPsqt: &maxPsqt)
        }
        return AccumulatorParitySummary(
            stepsChecked: deltas.count * 2 + 1, maxCentipawnDiff: maxCp,
            maxAccumulatorLaneDiff: maxLane, maxPsqtDiff: maxPsqt
        )
    }

    public func search(
        position: VariantBoardPosition, config: VariantSearchNodeConfig = VariantSearchNodeConfig(),
        moveGenerator: (VariantBoardPosition) -> [VariantSearchMove]
    ) -> VariantSearchResult {
        var acc = FairyStockfishVariantAccumulator()
        acc.reset(position: position, network: network)
        var state = SearchWorkingState(
            position: position, accumulator: acc, config: config,
            table: [TranspositionEntry?](repeating: nil, count: config.transpositionTableCapacity)
        )
        let rootMoves = moveGenerator(position)
        if rootMoves.isEmpty {
            return VariantSearchResult(
                bestMove: nil, scoreCentipawns: evaluateNode(state: &state), nodesVisited: 1,
                depthReached: 0, accumulatorDriftMaxAbs: state.maxDrift, principalVariation: []
            )
        }
        return runIterativeDeepening(state: &state, rootMoves: rootMoves, moveGenerator: moveGenerator)
    }
}

extension FairyStockfishVariantSearchCore {
    private static func mix(_ value: UInt64) -> UInt64 {
        var z = value &+ 0x9E3779B97F4A7C15
        z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
        z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
        return z ^ (z >> 31)
    }

    private func compareStep(
        pos: VariantBoardPosition, acc: FairyStockfishVariantAccumulator,
        maxCp: inout Int32, maxLane: inout Int32, maxPsqt: inout Int32
    ) {
        let incCp = acc.evaluateCentipawns(sideToMove: pos.sideToMove, network: network)
        maxCp = max(maxCp, abs(incCp - network.evaluateCentipawns(position: pos)))
        var fresh = FairyStockfishVariantAccumulator()
        fresh.reset(position: pos, network: network)
        maxPsqt = max(maxPsqt, max(abs(acc.firstPsqt - fresh.firstPsqt), abs(acc.secondPsqt - fresh.secondPsqt)))
        maxLane = max(maxLane, max(maxSIMD8Diff(acc.firstAcc, fresh.firstAcc), maxSIMD8Diff(acc.secondAcc, fresh.secondAcc)))
    }

    private func maxSIMD8Diff(_ lhs: [SIMD8<Int16>], _ rhs: [SIMD8<Int16>]) -> Int32 {
        var maxDiff: Int32 = 0
        for idx in 0 ..< min(lhs.count, rhs.count) {
            for lane in 0 ..< 8 {
                let diff = abs(Int32(lhs[idx][lane]) - Int32(rhs[idx][lane]))
                if diff > maxDiff { maxDiff = diff }
            }
        }
        return maxDiff
    }

    private func evaluateNode(state: inout SearchWorkingState) -> Int32 {
        let incCp = state.accumulator.evaluateCentipawns(sideToMove: state.position.sideToMove, network: network)
        if state.config.verifyAccumulatorParity {
            state.maxDrift = max(state.maxDrift, abs(incCp - network.evaluateCentipawns(position: state.position)))
        }
        return incCp
    }

    private func orderMoves(_ moves: [VariantSearchMove], preferred: String?) -> [VariantSearchMove] {
        moves.enumerated().sorted { lhs, rhs in
            let lp = movePriority(lhs.element, preferred: preferred)
            let rp = movePriority(rhs.element, preferred: preferred)
            return lp != rp ? lp < rp : lhs.offset < rhs.offset
        }.map(\.element)
    }

    private func movePriority(_ move: VariantSearchMove, preferred: String?) -> Int {
        if let preferred, move.notation == preferred { return 0 }
        if move.isCheck && move.isCapture { return 1 }
        return move.isCapture ? 2 : (move.isCheck ? 3 : 4)
    }

    private func runIterativeDeepening(
        state: inout SearchWorkingState, rootMoves: [VariantSearchMove],
        moveGenerator: (VariantBoardPosition) -> [VariantSearchMove]
    ) -> VariantSearchResult {
        var bestMove = rootMoves[0]; var bestScore = evaluateNode(state: &state)
        var bestPV = [rootMoves[0].notation]; var depthReached = 0
        state.nodesVisited = 1
        for depth in 1 ... state.config.maxDepth {
            if state.nodesVisited >= state.config.maxNodes { break }
            let iter = searchRootIteration(
                state: &state, depth: depth, rootMoves: rootMoves,
                preferred: bestMove.notation, moveGenerator: moveGenerator
            )
            if (!state.aborted || depthReached == 0), let candidate = iter.bestMove {
                bestMove = candidate; bestScore = iter.score; bestPV = iter.pv
            }
            if state.aborted { break }
            depthReached = depth
        }
        let rootInc = state.accumulator.evaluateCentipawns(sideToMove: state.position.sideToMove, network: network)
        state.maxDrift = max(state.maxDrift, abs(rootInc - network.evaluateCentipawns(position: state.position)))
        return VariantSearchResult(
            bestMove: bestMove, scoreCentipawns: bestScore, nodesVisited: state.nodesVisited,
            depthReached: depthReached, accumulatorDriftMaxAbs: state.maxDrift, principalVariation: bestPV
        )
    }

    private func searchRootIteration(
        state: inout SearchWorkingState, depth: Int, rootMoves: [VariantSearchMove],
        preferred: String?, moveGenerator: (VariantBoardPosition) -> [VariantSearchMove]
    ) -> (bestMove: VariantSearchMove?, score: Int32, pv: [String]) {
        var alpha = -Self.searchBound; var bestMove: VariantSearchMove?
        var bestScore = -Self.searchBound; var bestPV: [String] = []
        for move in orderMoves(rootMoves, preferred: preferred) {
            if state.nodesVisited >= state.config.maxNodes { state.aborted = true; break }
            let child = probeChildMove(state: &state, move: move, depth: depth - 1, alpha: alpha, beta: Self.searchBound, moveGenerator: moveGenerator)
            if state.aborted && bestMove != nil { break }
            if bestMove == nil || child.score > bestScore { bestMove = move; bestScore = child.score; bestPV = [move.notation] + child.pv }
            if bestScore > alpha { alpha = bestScore }
            if state.aborted { break }
        }
        if !state.aborted, let bestMove {
            state.store(TranspositionEntry(key: Self.positionHash(for: state.position), depth: depth, score: bestScore, bound: .exact, bestNotation: bestMove.notation))
        }
        return (bestMove, bestScore, bestPV)
    }
}

extension FairyStockfishVariantSearchCore {
    private func probeChildMove(
        state: inout SearchWorkingState, move: VariantSearchMove, depth: Int,
        alpha: Int32, beta: Int32, moveGenerator: (VariantBoardPosition) -> [VariantSearchMove]
    ) -> SearchNodeEval {
        let prevSide = state.position.sideToMove
        let undo = state.position.apply(move.delta)
        state.accumulator.makeMove(delta: move.delta, positionAfter: state.position, network: network)
        let eval: SearchNodeEval
        if move.delta.nextSideToMove == prevSide {
            eval = alphaBeta(state: &state, depth: depth, alpha: alpha, beta: beta, moveGenerator: moveGenerator)
        } else {
            let neg = alphaBeta(state: &state, depth: depth, alpha: -beta, beta: -alpha, moveGenerator: moveGenerator)
            eval = SearchNodeEval(score: -neg.score, pv: neg.pv)
        }
        state.accumulator.unmakeMove(network: network)
        state.position.revert(undo)
        return eval
    }

    private func alphaBeta(
        state: inout SearchWorkingState, depth: Int, alpha: Int32, beta: Int32,
        moveGenerator: (VariantBoardPosition) -> [VariantSearchMove]
    ) -> SearchNodeEval {
        if depth <= 0 {
            return quiescence(state: &state, qDepth: state.config.maxQuiescenceDepth, alpha: alpha, beta: beta, moveGenerator: moveGenerator)
        }
        if state.nodesVisited >= state.config.maxNodes {
            state.aborted = true
            return SearchNodeEval(score: evaluateNode(state: &state), pv: [])
        }
        state.nodesVisited += 1
        var localAlpha = alpha; var localBeta = beta
        let key = Self.positionHash(for: state.position)
        let ttEntry = state.probe(key: key)
        if let hit = applyTTProbe(ttEntry, depth: depth, alpha: &localAlpha, beta: &localBeta) { return hit }
        let moves = moveGenerator(state.position)
        if moves.isEmpty { return SearchNodeEval(score: evaluateNode(state: &state), pv: []) }
        let eval = searchChildren(
            state: &state, depth: depth, alpha: &localAlpha, beta: localBeta,
            ordered: orderMoves(moves, preferred: ttEntry?.bestNotation), moveGenerator: moveGenerator
        )
        if !state.aborted {
            let bound: TranspositionBound = eval.score <= alpha ? .upper : (eval.score >= localBeta ? .lower : .exact)
            state.store(TranspositionEntry(key: key, depth: depth, score: eval.score, bound: bound, bestNotation: eval.pv.first))
        }
        return eval
    }

    private func applyTTProbe(_ entry: TranspositionEntry?, depth: Int, alpha: inout Int32, beta: inout Int32) -> SearchNodeEval? {
        guard let entry, entry.depth >= depth else { return nil }
        let pv = entry.bestNotation.map { [$0] } ?? []
        switch entry.bound {
        case .exact: return SearchNodeEval(score: entry.score, pv: pv)
        case .lower: alpha = max(alpha, entry.score)
        case .upper: beta = min(beta, entry.score)
        }
        return alpha >= beta ? SearchNodeEval(score: entry.score, pv: pv) : nil
    }

    private func searchChildren(
        state: inout SearchWorkingState, depth: Int, alpha: inout Int32, beta: Int32,
        ordered: [VariantSearchMove], moveGenerator: (VariantBoardPosition) -> [VariantSearchMove]
    ) -> SearchNodeEval {
        var bestScore = -Self.searchBound; var bestPV: [String] = []
        for move in ordered {
            let child = probeChildMove(state: &state, move: move, depth: depth - 1, alpha: alpha, beta: beta, moveGenerator: moveGenerator)
            if state.aborted { break }
            if child.score > bestScore { bestScore = child.score; bestPV = [move.notation] + child.pv }
            if bestScore > alpha { alpha = bestScore }
            if alpha >= beta { break }
        }
        return bestScore == -Self.searchBound ? SearchNodeEval(score: evaluateNode(state: &state), pv: []) : SearchNodeEval(score: bestScore, pv: bestPV)
    }

    private func quiescence(
        state: inout SearchWorkingState, qDepth: Int, alpha: Int32, beta: Int32,
        moveGenerator: (VariantBoardPosition) -> [VariantSearchMove]
    ) -> SearchNodeEval {
        if state.nodesVisited >= state.config.maxNodes {
            state.aborted = true
            return SearchNodeEval(score: evaluateNode(state: &state), pv: [])
        }
        state.nodesVisited += 1
        let standPat = evaluateNode(state: &state)
        if standPat >= beta { return SearchNodeEval(score: beta, pv: []) }
        var localAlpha = max(alpha, standPat); var bestScore = standPat; var bestPV: [String] = []
        if qDepth <= 0 { return SearchNodeEval(score: bestScore, pv: bestPV) }
        for move in orderMoves(moveGenerator(state.position).filter { $0.isCapture || $0.isCheck }, preferred: nil) {
            let prevSide = state.position.sideToMove
            let undo = state.position.apply(move.delta)
            state.accumulator.makeMove(delta: move.delta, positionAfter: state.position, network: network)
            let child: SearchNodeEval
            if move.delta.nextSideToMove == prevSide {
                child = quiescence(state: &state, qDepth: qDepth - 1, alpha: localAlpha, beta: beta, moveGenerator: moveGenerator)
            } else {
                let neg = quiescence(state: &state, qDepth: qDepth - 1, alpha: -beta, beta: -localAlpha, moveGenerator: moveGenerator)
                child = SearchNodeEval(score: -neg.score, pv: neg.pv)
            }
            state.accumulator.unmakeMove(network: network)
            state.position.revert(undo)
            if state.aborted { break }
            if child.score > bestScore { bestScore = child.score; bestPV = [move.notation] + child.pv }
            if bestScore > localAlpha { localAlpha = bestScore }
            if localAlpha >= beta { break }
        }
        return SearchNodeEval(score: bestScore, pv: bestPV)
    }
}

public struct FairyProtocolScore: Sendable, Codable, Equatable {
    public let centipawns: Int32?
    public let mateIn: Int?
    public init(centipawns: Int32? = nil, mateIn: Int? = nil) { self.centipawns = centipawns; self.mateIn = mateIn }
}

public struct FairyProtocolInfoLine: Sendable, Codable, Equatable {
    public let dialect: FairyProtocolDialect; public let depth: Int?; public let score: FairyProtocolScore?
    public let wdl: MultiGameWDL?; public let nodes: Int?; public let principalVariation: [String]
    public var scoreCentipawns: Int32? { score?.centipawns }
    public var mateIn: Int? { score?.mateIn }

    public init(
        dialect: FairyProtocolDialect, depth: Int? = nil, score: FairyProtocolScore? = nil,
        wdl: MultiGameWDL? = nil, nodes: Int? = nil, principalVariation: [String] = []
    ) {
        self.dialect = dialect; self.depth = depth; self.score = score
        self.wdl = wdl; self.nodes = nodes; self.principalVariation = principalVariation
    }
}

public struct FairyProtocolTranscript: Sendable, Codable, Equatable {
    public let dialect: FairyProtocolDialect; public let infoLines: [FairyProtocolInfoLine]
    public let bestMove: String?; public let ponderMove: String?
    public let staticEvalCentipawns: Int32?; public let perftNodes: Int?
    public var latestScoreCentipawns: Int32? { infoLines.last(where: { $0.scoreCentipawns != nil })?.scoreCentipawns ?? staticEvalCentipawns }
    public var latestWDL: MultiGameWDL? { infoLines.last(where: { $0.wdl != nil })?.wdl }
    public var latestPrincipalVariation: [String] { infoLines.last(where: { !$0.principalVariation.isEmpty })?.principalVariation ?? [] }

    public init(
        dialect: FairyProtocolDialect, infoLines: [FairyProtocolInfoLine] = [], bestMove: String? = nil,
        ponderMove: String? = nil, staticEvalCentipawns: Int32? = nil, perftNodes: Int? = nil
    ) {
        self.dialect = dialect; self.infoLines = infoLines; self.bestMove = bestMove
        self.ponderMove = ponderMove; self.staticEvalCentipawns = staticEvalCentipawns; self.perftNodes = perftNodes
    }
}

public struct FairyProtocolParityTolerance: Sendable, Codable, Equatable {
    public let maxCentipawnDiff: Int32; public let maxWDLDiff: Float; public let requireExactPerft: Bool

    public init(maxCentipawnDiff: Int32 = 5, maxWDLDiff: Float = 0.02, requireExactPerft: Bool = true) {
        self.maxCentipawnDiff = max(0, maxCentipawnDiff); self.maxWDLDiff = max(0, maxWDLDiff)
        self.requireExactPerft = requireExactPerft
    }
}

public struct FairyProtocolParityReport: Sendable, Codable, Equatable {
    public let dialect: FairyProtocolDialect; public let nativeCentipawns: Int32; public let externalCentipawns: Int32?
    public let wdlMaxAbsDiff: Float?; public let perftMatched: Bool?; public let failureReasons: [String]
    public var centipawnDiff: Int32? { externalCentipawns.map { abs(nativeCentipawns - $0) } }
    public var passed: Bool { failureReasons.isEmpty }

    public init(
        dialect: FairyProtocolDialect, nativeCentipawns: Int32, externalCentipawns: Int32?,
        wdlMaxAbsDiff: Float?, perftMatched: Bool?, failureReasons: [String]
    ) {
        self.dialect = dialect; self.nativeCentipawns = nativeCentipawns; self.externalCentipawns = externalCentipawns
        self.wdlMaxAbsDiff = wdlMaxAbsDiff; self.perftMatched = perftMatched; self.failureReasons = failureReasons
    }
}

public enum FairyProtocolParser: Sendable {
    public static func parseInfoLine(_ line: String, dialect: FairyProtocolDialect = .uci) -> FairyProtocolInfoLine? {
        let tokens = line.split(whereSeparator: \.isWhitespace).map(String.init)
        guard tokens.first == "info" else { return nil }
        var depth: Int?; var score: FairyProtocolScore?; var wdl: MultiGameWDL?; var nodes: Int?; var pv: [String] = []
        var idx = 1
        while idx < tokens.count {
            let tok = tokens[idx]
            if tok == "depth", idx + 1 < tokens.count { depth = Int(tokens[idx + 1]); idx += 2 }
            else if tok == "nodes", idx + 1 < tokens.count { nodes = Int(tokens[idx + 1]); idx += 2 }
            else if tok == "score" { idx = parseScoreTokens(tokens, start: idx + 1, score: &score) }
            else if tok == "wdl" { idx = parseWDLTokens(tokens, start: idx + 1, wdl: &wdl) }
            else if tok == "pv" { pv = Array(tokens[(idx + 1)...]); break }
            else { idx += 1 }
        }
        return FairyProtocolInfoLine(dialect: dialect, depth: depth, score: score, wdl: wdl, nodes: nodes, principalVariation: pv)
    }

    public static func parseBestMoveLine(_ line: String) -> (bestMove: String, ponderMove: String?)? {
        let tokens = line.split(whereSeparator: \.isWhitespace).map(String.init)
        guard let first = tokens.first else { return nil }
        if first == "nobestmove" { return ("nobestmove", nil) }
        guard first == "bestmove", tokens.count >= 2 else { return nil }
        return (tokens[1], (tokens.count >= 4 && tokens[2] == "ponder") ? tokens[3] : nil)
    }

    public static func parseEvalLine(_ line: String) -> Int32? {
        let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.lowercased().contains("eval") else { return nil }
        let tokens = trimmed.split(whereSeparator: \.isWhitespace).map(String.init)
        for idx in 0 ..< tokens.count where tokens[idx].lowercased() == "cp" && idx + 1 < tokens.count {
            if let cp = Int32(tokens[idx + 1]) { return cp }
        }
        for tok in tokens {
            let cleaned = tok.trimmingCharacters(in: CharacterSet(charactersIn: ":,()"))
            if let val = Double(cleaned) { return cleaned.contains(".") ? Int32((val * 100.0).rounded()) : Int32(val) }
        }
        return nil
    }

    public static func parsePerftLine(_ line: String) -> Int? {
        let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
        let lower = trimmed.lowercased()
        guard lower.hasPrefix("nodes searched:") || lower.hasPrefix("perft ") else { return nil }
        return trimmed.split(whereSeparator: \.isWhitespace).last.flatMap { Int($0) }
    }

    public static func parseTranscript(_ output: String, dialect: FairyProtocolDialect = .uci) -> FairyProtocolTranscript {
        var infoLines: [FairyProtocolInfoLine] = []; var bestMove: String?; var ponderMove: String?
        var staticEval: Int32?; var perftNodes: Int?
        for rawLine in output.split(whereSeparator: \.isNewline) {
            let line = String(rawLine).trimmingCharacters(in: .whitespaces)
            if line.isEmpty { continue }
            if let info = parseInfoLine(line, dialect: dialect) { infoLines.append(info) }
            else if let bm = parseBestMoveLine(line) { bestMove = bm.bestMove; ponderMove = bm.ponderMove }
            else if let perft = parsePerftLine(line) { perftNodes = perft }
            else if let evalCp = parseEvalLine(line) { staticEval = evalCp }
        }
        return FairyProtocolTranscript(
            dialect: dialect, infoLines: infoLines, bestMove: bestMove,
            ponderMove: ponderMove, staticEvalCentipawns: staticEval, perftNodes: perftNodes
        )
    }

    public static func compareParity(
        transcript: FairyProtocolTranscript, position: VariantBoardPosition,
        network: FairyStockfishVariantNNUENetwork, nativeWDL: MultiGameWDL? = nil,
        expectedPerftNodes: Int? = nil, tolerance: FairyProtocolParityTolerance = FairyProtocolParityTolerance()
    ) -> FairyProtocolParityReport {
        let nativeCp = network.evaluateCentipawns(position: position)
        let extCp = transcript.latestScoreCentipawns
        var failures: [String] = []
        if let extCp {
            let diff = abs(nativeCp - extCp)
            if diff > tolerance.maxCentipawnDiff { failures.append("centipawn diff \(diff) exceeds tolerance \(tolerance.maxCentipawnDiff)") }
        } else { failures.append("missing external centipawn score") }
        let wdlDiff = evaluateWDLParity(external: transcript.latestWDL, native: nativeWDL ?? logisticWDL(centipawns: nativeCp), tolerance: tolerance.maxWDLDiff, failures: &failures)
        let perftMatched = evaluatePerftParity(externalPerft: transcript.perftNodes, expectedPerft: expectedPerftNodes, requireExact: tolerance.requireExactPerft, failures: &failures)
        return FairyProtocolParityReport(dialect: transcript.dialect, nativeCentipawns: nativeCp, externalCentipawns: extCp, wdlMaxAbsDiff: wdlDiff, perftMatched: perftMatched, failureReasons: failures)
    }

    public static func logisticWDL(centipawns: Int32) -> MultiGameWDL {
        let expected = Float(1.0 / (1.0 + Foundation.exp(-Double(centipawns) / 200.0)))
        let draw = max(0.0, 1.0 - abs(2.0 * expected - 1.0)) * 0.5
        let win = max(0.0, expected - 0.5 * draw)
        return MultiGameWDL(win: win, draw: draw, loss: max(0.0, 1.0 - win - draw))
    }

    private static func parseScoreTokens(_ tokens: [String], start: Int, score: inout FairyProtocolScore?) -> Int {
        guard start < tokens.count else { return start }
        let kind = tokens[start]
        if kind == "cp", start + 1 < tokens.count { score = FairyProtocolScore(centipawns: Int32(tokens[start + 1])); return start + 2 }
        if kind == "mate", start + 1 < tokens.count { score = FairyProtocolScore(mateIn: Int(tokens[start + 1])); return start + 2 }
        if let direct = Int32(kind) { score = FairyProtocolScore(centipawns: direct); return start + 1 }
        return start
    }

    private static func parseWDLTokens(_ tokens: [String], start: Int, wdl: inout MultiGameWDL?) -> Int {
        guard start + 2 < tokens.count, let w = Float(tokens[start]),
              let d = Float(tokens[start + 1]), let l = Float(tokens[start + 2]) else { return start }
        let sum = w + d + l
        wdl = sum > 1.5 ? MultiGameWDL(win: w / sum, draw: d / sum, loss: l / sum) : MultiGameWDL(win: w, draw: d, loss: l)
        return start + 3
    }

    private static func evaluateWDLParity(
        external: MultiGameWDL?, native: MultiGameWDL, tolerance: Float, failures: inout [String]
    ) -> Float? {
        guard let external else { return nil }
        let diff = max(abs(external.win - native.win), max(abs(external.draw - native.draw), abs(external.loss - native.loss)))
        if diff > tolerance { failures.append("wdl diff \(diff) exceeds tolerance \(tolerance)") }
        return diff
    }

    private static func evaluatePerftParity(
        externalPerft: Int?, expectedPerft: Int?, requireExact: Bool, failures: inout [String]
    ) -> Bool? {
        guard let expectedPerft else { return nil }
        guard let externalPerft else {
            if requireExact { failures.append("missing external perft count") }
            return false
        }
        let matched = externalPerft == expectedPerft
        if requireExact && !matched { failures.append("perft mismatch external=\(externalPerft) expected=\(expectedPerft)") }
        return matched
    }
}
