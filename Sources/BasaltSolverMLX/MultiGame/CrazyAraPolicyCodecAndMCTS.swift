import BasaltSolver
import Foundation
import MLX

public enum CrazyAraActionSpace: String, Sendable, Codable, CaseIterable, Equatable {
    case lc0_1858 = "lc0_1858", classicAra_2272 = "classicara_2272", crazyAra_4992 = "crazyara_4992"
    public var policyDimension: Int {
        switch self {
        case .lc0_1858: 1858
        case .classicAra_2272: 2272
        case .crazyAra_4992: 4992
        }
    }
    public var supportsDrops: Bool { self != .lc0_1858 }
}
public enum CrazyAraPromotion: Int, Sendable, Codable, CaseIterable, Equatable, Hashable { case knight = 0, bishop, rook, queen }
public enum CrazyAraDropPiece: Int, Sendable, Codable, CaseIterable, Equatable, Hashable { case pawn = 0, knight, bishop, rook, queen }
public enum CrazyAraPolicyMove: Sendable, Codable, Equatable, Hashable {
    case normal(from: Int, to: Int, promotion: CrazyAraPromotion? = nil)
    case drop(piece: CrazyAraDropPiece, to: Int)
}

public struct CrazyAraPolicyCodec: Sendable, Equatable {
    public let actionSpace: CrazyAraActionSpace
    public var policyDimension: Int { actionSpace.policyDimension }
    public init(actionSpace: CrazyAraActionSpace) { self.actionSpace = actionSpace }
    public func encode(_ move: CrazyAraPolicyMove) -> Int? {
        switch actionSpace {
        case .lc0_1858: Self.lc0Table.indexByMove[move]
        case .classicAra_2272: Self.classicAraTable.indexByMove[move]
        case .crazyAra_4992: Self.encodePolicyMap(move)
        }
    }
    public func decode(_ index: Int) -> CrazyAraPolicyMove? {
        guard index >= 0, index < policyDimension else { return nil }
        switch actionSpace {
        case .lc0_1858: return Self.lc0Table.moves[index]
        case .classicAra_2272: return Self.classicAraTable.moves[index]
        case .crazyAra_4992: return Self.decodePolicyMap(index)
        }
    }
    public func encodeStrict(_ move: CrazyAraPolicyMove) throws(MultiGameModelError) -> Int {
        guard let idx = encode(move) else { throw .invalidSpecification("Move \(move) out of range for \(actionSpace.rawValue)") }
        return idx
    }
    public func decodeStrict(_ index: Int) throws(MultiGameModelError) -> CrazyAraPolicyMove {
        guard let move = decode(index) else { throw .invalidSpecification("Index \(index) out of range for \(actionSpace.rawValue)") }
        return move
    }
}

extension CrazyAraPolicyCodec {
    private struct DenseTable: Sendable {
        let moves: [CrazyAraPolicyMove]
        let indexByMove: [CrazyAraPolicyMove: Int]
        init(_ moves: [CrazyAraPolicyMove]) {
            self.moves = moves
            self.indexByMove = Dictionary(uniqueKeysWithValues: moves.enumerated().map { ($1, $0) })
        }
    }
    private static let queenDirs: [(Int, Int)] = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]
    private static let knightDeltas: [(Int, Int)] = [(2, 1), (1, 2), (-1, 2), (-2, 1), (-2, -1), (-1, -2), (1, -2), (2, -1)]
    private static let lc0Table = DenseTable(
        buildSlidingAndKnightMoves() + buildPromotions(fromRank: 6, toRank: 7, includeQueen: false)
    )
    private static let classicAraTable = DenseTable(
        buildSlidingAndKnightMoves() + buildPromotions(fromRank: 6, toRank: 7, includeQueen: true)
            + buildPromotions(fromRank: 1, toRank: 0, includeQueen: true) + buildDrops()
    )

    private static func buildSlidingAndKnightMoves() -> [CrazyAraPolicyMove] {
        var queen: [CrazyAraPolicyMove] = [], knight: [CrazyAraPolicyMove] = []
        queen.reserveCapacity(1456); knight.reserveCapacity(336)
        for from in 0 ..< 64 {
            let r0 = from / 8, c0 = from % 8
            for (dr, dc) in queenDirs {
                for dist in 1 ... 7 {
                    let r1 = r0 + dr * dist, c1 = c0 + dc * dist
                    guard (0 ..< 8).contains(r1), (0 ..< 8).contains(c1) else { break }
                    queen.append(.normal(from: from, to: r1 * 8 + c1, promotion: nil))
                }
            }
            for (dr, dc) in knightDeltas where (0 ..< 8).contains(r0 + dr) && (0 ..< 8).contains(c0 + dc) {
                knight.append(.normal(from: from, to: (r0 + dr) * 8 + c0 + dc, promotion: nil))
            }
        }
        return queen + knight
    }

    private static func buildPromotions(fromRank: Int, toRank: Int, includeQueen: Bool) -> [CrazyAraPolicyMove] {
        let pieces: [CrazyAraPromotion] = includeQueen ? CrazyAraPromotion.allCases : [.knight, .bishop, .rook]
        var out: [CrazyAraPolicyMove] = []
        for c0 in 0 ..< 8 {
            for dc in -1 ... 1 where (0 ..< 8).contains(c0 + dc) {
                for p in pieces { out.append(.normal(from: fromRank * 8 + c0, to: toRank * 8 + c0 + dc, promotion: p)) }
            }
        }
        return out
    }

    private static func buildDrops() -> [CrazyAraPolicyMove] {
        var out: [CrazyAraPolicyMove] = []; out.reserveCapacity(304)
        for piece in CrazyAraDropPiece.allCases {
            for r in (piece == .pawn ? 1 ... 6 : 0 ... 7) {
                for c in 0 ..< 8 { out.append(.drop(piece: piece, to: r * 8 + c)) }
            }
        }
        return out
    }
}

extension CrazyAraPolicyCodec {
    private static func encodePolicyMap(_ move: CrazyAraPolicyMove) -> Int? {
        switch move {
        case .drop(let piece, let to):
            guard (0 ..< 64).contains(to), piece != .pawn || (1 ... 6).contains(to / 8) else { return nil }
            return (73 + piece.rawValue) * 64 + to
        case .normal(let from, let to, let promo):
            guard (0 ..< 64).contains(from), (0 ..< 64).contains(to), from != to else { return nil }
            if let promo { return encodeUnderpromo(from: from, to: to, promo: promo) }
            return encodeRayOrKnight(from: from, to: to)
        }
    }

    private static func encodeUnderpromo(from: Int, to: Int, promo: CrazyAraPromotion) -> Int? {
        guard promo != .queen else { return nil }
        let r0 = from / 8, r1 = to / 8, dc = (to % 8) - (from % 8)
        guard ((r0 == 6 && r1 == 7) || (r0 == 1 && r1 == 0)), (-1 ... 1).contains(dc) else { return nil }
        return (64 + (dc + 1) * 3 + promo.rawValue) * 64 + from
    }

    private static func encodeRayOrKnight(from: Int, to: Int) -> Int? {
        let dr = (to / 8) - (from / 8), dc = (to % 8) - (from % 8)
        if dr == 0 || dc == 0 || abs(dr) == abs(dc) {
            let step = (dr == 0 ? 0 : (dr > 0 ? 1 : -1), dc == 0 ? 0 : (dc > 0 ? 1 : -1))
            guard let dirIdx = queenDirs.firstIndex(where: { $0 == step }) else { return nil }
            return (dirIdx * 7 + max(abs(dr), abs(dc)) - 1) * 64 + from
        }
        guard let kIdx = knightDeltas.firstIndex(where: { $0 == (dr, dc) }) else { return nil }
        return (56 + kIdx) * 64 + from
    }

    private static func decodePolicyMap(_ index: Int) -> CrazyAraPolicyMove? {
        let plane = index / 64, sq = index % 64, r0 = sq / 8, c0 = sq % 8
        if plane < 56 {
            let (dr, dc) = queenDirs[plane / 7], dist = (plane % 7) + 1
            let r1 = r0 + dr * dist, c1 = c0 + dc * dist
            guard (0 ..< 8).contains(r1), (0 ..< 8).contains(c1) else { return nil }
            return .normal(from: sq, to: r1 * 8 + c1, promotion: nil)
        }
        if plane < 64 {
            let (dr, dc) = knightDeltas[plane - 56], r1 = r0 + dr, c1 = c0 + dc
            guard (0 ..< 8).contains(r1), (0 ..< 8).contains(c1) else { return nil }
            return .normal(from: sq, to: r1 * 8 + c1, promotion: nil)
        }
        if plane < 73 {
            let off = plane - 64, c1 = c0 + (off / 3) - 1, r1 = r0 == 6 ? 7 : (r0 == 1 ? 0 : -1)
            guard (0 ..< 8).contains(c1), r1 >= 0, let promo = CrazyAraPromotion(rawValue: off % 3) else { return nil }
            return .normal(from: sq, to: r1 * 8 + c1, promotion: promo)
        }
        guard let piece = CrazyAraDropPiece(rawValue: plane - 73), piece != .pawn || (1 ... 6).contains(r0) else { return nil }
        return .drop(piece: piece, to: sq)
    }
}

public enum CrazyAraTensorLayout: String, Sendable, Codable, CaseIterable, Equatable { case nchw, nhwc }

public struct CrazyAraPlaneEncodingSpec: Sendable, Codable, Equatable {
    public static let minChannels = 34, maxChannels = 52
    public static let classic34 = CrazyAraPlaneEncodingSpec(unchecked: 34, layout: .nhwc, maxPocketNorm: 16.0)
    public static let multiAra52 = CrazyAraPlaneEncodingSpec(unchecked: 52, layout: .nhwc, maxPocketNorm: 16.0)
    public let channelCount: Int
    public let layout: CrazyAraTensorLayout
    public let maxPocketNorm: Float
    public var variantPlaneCount: Int { channelCount - Self.minChannels }

    private init(unchecked: Int, layout: CrazyAraTensorLayout, maxPocketNorm: Float) {
        self.channelCount = unchecked; self.layout = layout; self.maxPocketNorm = maxPocketNorm
    }

    public init(channelCount: Int = 52, layout: CrazyAraTensorLayout = .nhwc, maxPocketNorm: Float = 16.0) throws(MultiGameModelError) {
        guard (Self.minChannels ... Self.maxChannels).contains(channelCount) else {
            throw .invalidSpecification("channelCount (\(channelCount)) must be in \(Self.minChannels)...\(Self.maxChannels)")
        }
        guard maxPocketNorm.isFinite, maxPocketNorm > 0 else {
            throw .invalidSpecification("maxPocketNorm (\(maxPocketNorm)) must be finite and positive")
        }
        self.channelCount = channelCount; self.layout = layout; self.maxPocketNorm = maxPocketNorm
    }
}

public struct CrazyAraCastlingRights: Sendable, Codable, Equatable, Hashable {
    public let firstKingside, firstQueenside, secondKingside, secondQueenside: Bool
    public init(firstKingside: Bool = true, firstQueenside: Bool = true, secondKingside: Bool = true, secondQueenside: Bool = true) {
        self.firstKingside = firstKingside; self.firstQueenside = firstQueenside
        self.secondKingside = secondKingside; self.secondQueenside = secondQueenside
    }
}

public struct CrazyAraBoardState: Sendable, Equatable {
    public var position: VariantBoardPosition
    public var repetitionCount, variantIndex, noProgressCount, fullmoveCount: Int
    public var castlingRights: CrazyAraCastlingRights
    public var enPassantSquare: Int?
    public var promotedSquares: Set<Int>

    public init(
        position: VariantBoardPosition, repetitionCount: Int = 0,
        castlingRights: CrazyAraCastlingRights = CrazyAraCastlingRights(),
        enPassantSquare: Int? = nil, promotedSquares: Set<Int> = [], variantIndex: Int = 0
    ) {
        self.position = position; self.repetitionCount = max(0, repetitionCount)
        self.castlingRights = castlingRights; self.enPassantSquare = enPassantSquare
        self.promotedSquares = promotedSquares; self.variantIndex = max(0, variantIndex)
        self.noProgressCount = 0; self.fullmoveCount = 1
    }
}

public struct CrazyAraBoardTensorEncoder: Sendable, Equatable {
    public let spec: CrazyAraPlaneEncodingSpec
    public init(spec: CrazyAraPlaneEncodingSpec = .multiAra52) { self.spec = spec }
    public func encode(_ state: CrazyAraBoardState, layout: CrazyAraTensorLayout? = nil) throws(MultiGameModelError) -> MLXArray {
        try encodeBatch([state], layout: layout)
    }

    public func encodeBatch(_ states: [CrazyAraBoardState], layout: CrazyAraTensorLayout? = nil) throws(MultiGameModelError) -> MLXArray {
        guard !states.isEmpty else { throw .invalidTensorShape("Cannot encode an empty CrazyAraBoardState batch") }
        let target = layout ?? spec.layout
        var flat: [Float] = []; flat.reserveCapacity(states.count * spec.channelCount * 64)
        for state in states { flat.append(contentsOf: try encodeBuffer(state, layout: target)) }
        return target == .nchw
            ? MLXArray(flat).reshaped(states.count, spec.channelCount, 8, 8)
            : MLXArray(flat).reshaped(states.count, 8, 8, spec.channelCount)
    }

    private func writeCell(_ buf: inout [Float], layout: CrazyAraTensorLayout, plane: Int, sq: Int, val: Float) {
        buf[layout == .nchw ? (plane * 64 + sq) : (sq * spec.channelCount + plane)] = val
    }
    private func fillPlane(_ buf: inout [Float], layout: CrazyAraTensorLayout, plane: Int, val: Float) {
        guard val != 0 else { return }
        for sq in 0 ..< 64 { writeCell(&buf, layout: layout, plane: plane, sq: sq, val: val) }
    }

    private func encodeBuffer(_ state: CrazyAraBoardState, layout: CrazyAraTensorLayout) throws(MultiGameModelError) -> [Float] {
        let geom = state.position.geometry
        guard geom.width == 8, geom.height == 8, state.position.squares.count == 64 else {
            throw .invalidTensorShape("CrazyAra encoder requires 8x8 board, got \(geom.width)x\(geom.height)")
        }
        var buf = [Float](repeating: 0, count: spec.channelCount * 64)
        let us = state.position.sideToMove
        for sq in 0 ..< 64 {
            if let piece = state.position.squares[sq], (0 ..< 6).contains(piece.kind) {
                writeCell(&buf, layout: layout, plane: (piece.side == us ? 0 : 6) + piece.kind, sq: sq, val: 1.0)
                if state.promotedSquares.contains(sq) { writeCell(&buf, layout: layout, plane: piece.side == us ? 32 : 33, sq: sq, val: 1.0) }
            }
        }
        if state.repetitionCount >= 1 { fillPlane(&buf, layout: layout, plane: 12, val: 1.0) }
        if state.repetitionCount >= 2 { fillPlane(&buf, layout: layout, plane: 13, val: 1.0) }
        writePocketsAndMeta(state: state, layout: layout, buf: &buf)
        return buf
    }

    private func writePocketsAndMeta(state: CrazyAraBoardState, layout: CrazyAraTensorLayout, buf: inout [Float]) {
        let us = state.position.sideToMove, them = us.opponent
        let pCount = state.position.pockets.count == 2
            ? min(5, min(state.position.pockets[us.rawValue].count, state.position.pockets[them.rawValue].count)) : 0
        for p in 0 ..< pCount {
            fillPlane(&buf, layout: layout, plane: 14 + p, val: min(Float(state.position.pockets[us.rawValue][p]), spec.maxPocketNorm) / spec.maxPocketNorm)
            fillPlane(&buf, layout: layout, plane: 19 + p, val: min(Float(state.position.pockets[them.rawValue][p]), spec.maxPocketNorm) / spec.maxPocketNorm)
        }
        if let ep = state.enPassantSquare, (0 ..< 64).contains(ep) { writeCell(&buf, layout: layout, plane: 24, sq: ep, val: 1.0) }
        if us == .first { fillPlane(&buf, layout: layout, plane: 25, val: 1.0) }
        let cr = state.castlingRights
        let flags = us == .first
            ? [cr.firstKingside, cr.firstQueenside, cr.secondKingside, cr.secondQueenside]
            : [cr.secondKingside, cr.secondQueenside, cr.firstKingside, cr.firstQueenside]
        for (idx, flag) in flags.enumerated() where flag { fillPlane(&buf, layout: layout, plane: 26 + idx, val: 1.0) }
        fillPlane(&buf, layout: layout, plane: 30, val: min(Float(max(0, state.noProgressCount)), 100.0) / 100.0)
        fillPlane(&buf, layout: layout, plane: 31, val: min(Float(max(0, state.fullmoveCount)), 200.0) / 200.0)
        if state.variantIndex < spec.variantPlaneCount {
            fillPlane(&buf, layout: layout, plane: CrazyAraPlaneEncodingSpec.minChannels + state.variantIndex, val: 1.0)
        }
    }
}

public struct CrazyAraSplitMix64: Sendable, Equatable {
    private var state: UInt64
    public init(seed: UInt64) { self.state = seed }
    public mutating func next() -> UInt64 {
        state &+= 0x9E3779B97F4A7C15
        var z = (state ^ (state >> 30)) &* 0xBF58476D1CE4E5B9
        z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
        return z ^ (z >> 31)
    }
    public mutating func nextUnitDouble() -> Double { Double(next() >> 11) * (1.0 / 9007199254740992.0) }
    public mutating func nextGaussian() -> Double {
        let u1 = max(1e-12, nextUnitDouble()), u2 = nextUnitDouble()
        return Foundation.sqrt(-2.0 * Foundation.log(u1)) * Foundation.cos(2.0 * Double.pi * u2)
    }
    public mutating func sampleGamma(alpha: Double) -> Double {
        guard alpha > 0 else { return 1.0 }
        if alpha < 1.0 {
            let g = sampleGamma(alpha: alpha + 1.0), u = max(1e-12, nextUnitDouble())
            return g * Foundation.pow(u, 1.0 / alpha)
        }
        let d = alpha - (1.0 / 3.0), c = 1.0 / Foundation.sqrt(9.0 * d)
        for _ in 0 ..< 128 {
            let x = nextGaussian(), v = 1.0 + c * x
            guard v > 0 else { continue }
            let v3 = v * v * v, u = nextUnitDouble(), x2 = x * x
            if u < 1.0 - 0.0331 * x2 * x2 { return d * v3 }
            if Foundation.log(max(1e-12, u)) < 0.5 * x2 + d * (1.0 - v3 + Foundation.log(v3)) { return d * v3 }
        }
        return d
    }
    public mutating func sampleDirichlet(alpha: Float, count: Int) -> [Float] {
        guard count > 0 else { return [] }
        let safeAlpha = Double(max(1e-3, alpha))
        var samples: [Double] = [], sum = 0.0; samples.reserveCapacity(count)
        for _ in 0 ..< count { let s = max(1e-12, sampleGamma(alpha: safeAlpha)); samples.append(s); sum += s }
        guard sum.isFinite, sum > 0 else { return [Float](repeating: 1.0 / Float(count), count: count) }
        return samples.map { Float($0 / sum) }
    }
}

public struct CrazyAraExplorationSpec: Sendable, Codable, Equatable {
    public let cPuct, fpuReduction, virtualLoss, dirichletAlpha, dirichletEpsilon: Float
    public init(
        cPuct: Float = 2.5, fpuReduction: Float = 0.25, virtualLoss: Float = 1.0,
        dirichletAlpha: Float = 0.3, dirichletEpsilon: Float = 0.25
    ) {
        self.cPuct = max(0, cPuct); self.fpuReduction = max(0, fpuReduction)
        self.virtualLoss = max(0, virtualLoss); self.dirichletAlpha = max(1e-3, dirichletAlpha)
        self.dirichletEpsilon = min(1.0, max(0, dirichletEpsilon))
    }
}

public struct CrazyAraMCTSConfig: Sendable, Codable, Equatable {
    public let simulations, batchSize: Int
    public let exploration: CrazyAraExplorationSpec
    public let temperature: Float
    public let seed: UInt64
    public var cPuct: Float { exploration.cPuct }
    public var fpuReduction: Float { exploration.fpuReduction }
    public var virtualLoss: Float { exploration.virtualLoss }
    public var dirichletAlpha: Float { exploration.dirichletAlpha }
    public var dirichletEpsilon: Float { exploration.dirichletEpsilon }
    public init(
        simulations: Int = 64, batchSize: Int = 8, exploration: CrazyAraExplorationSpec = CrazyAraExplorationSpec(),
        temperature: Float = 1.0, seed: UInt64 = 42
    ) {
        self.simulations = max(1, simulations); self.batchSize = max(1, batchSize)
        self.exploration = exploration; self.temperature = max(0, temperature); self.seed = seed
    }
}

public protocol CrazyAraSearchState: Sendable {
    var transpositionKey: UInt64 { get }
    var terminalValue: Float? { get }
    func legalActionIndices() -> [Int]
    func applying(actionIndex: Int) -> Self
    func encodePlanes() -> MLXArray
}

public typealias CrazyAraBatchEvaluator = (MLXArray) -> (policyLogits: MLXArray, value: MLXArray)

public struct CrazyAraMCTSSearchResult: Sendable, Equatable {
    public let selectedAction: Int?
    public let policyDistribution: [Int: Float]
    public let visitCounts: [Int: Int]
    public let rootQValue: Float
    public let totalSimulations, batchEvaluations, dagNodeCount, dagReuseHits: Int
    public let virtualLossApplications, virtualLossReversions, maxRemainingVirtualLoss: Int
}

private struct CrazyAraDAGEdge {
    let actionIndex: Int; var prior: Float; var visitCount = 0, virtualLossCount = 0; var valueSum = 0.0; var childNodeID: Int?
}

private struct CrazyAraDAGNode {
    let key: UInt64; var isExpanded = false, isTerminal = false; var terminalValue: Float = 0
    var visitCount = 0, virtualLossCount = 0; var valueSum = 0.0; var edges: [CrazyAraDAGEdge] = []
}

private struct CrazyAraDAGWorkspace<State: CrazyAraSearchState> {
    var nodes: [CrazyAraDAGNode] = [], transpositionTable: [UInt64: Int] = [:]
    var dagReuseHits = 0, vlApplied = 0, vlReverted = 0, batchEvals = 0

    mutating func internNode(state: State) -> Int {
        if let existing = transpositionTable[state.transpositionKey] { dagReuseHits += 1; return existing }
        let id = nodes.count
        var node = CrazyAraDAGNode(key: state.transpositionKey)
        if let term = state.terminalValue { node.isTerminal = true; node.terminalValue = term }
        nodes.append(node); transpositionTable[state.transpositionKey] = id
        return id
    }

    mutating func expandNode(_ nodeID: Int, legalActions: [Int], logits: [Float]) {
        guard !nodes[nodeID].isExpanded else { return }
        if legalActions.isEmpty { nodes[nodeID].isTerminal = true; nodes[nodeID].terminalValue = 0; nodes[nodeID].isExpanded = true; return }
        let priors = CrazyAraBatchedMCTS.maskedSoftmax(logits: logits, legalActions: legalActions)
        nodes[nodeID].edges = zip(legalActions, priors).map { CrazyAraDAGEdge(actionIndex: $0, prior: $1) }
        nodes[nodeID].isExpanded = true
    }

    mutating func backup(path: [(Int, Int)], leafNodeID: Int, leafValue: Float) {
        nodes[leafNodeID].visitCount += 1; nodes[leafNodeID].valueSum += Double(leafValue)
        var v = -leafValue
        for (nodeID, edgeIdx) in path.reversed() {
            nodes[nodeID].virtualLossCount -= 1; nodes[nodeID].edges[edgeIdx].virtualLossCount -= 1
            nodes[nodeID].edges[edgeIdx].visitCount += 1; nodes[nodeID].edges[edgeIdx].valueSum += Double(v)
            nodes[nodeID].visitCount += 1; nodes[nodeID].valueSum += Double(v)
            vlReverted += 1; v = -v
        }
    }

    func maxRemainingVirtualLoss() -> Int {
        var worst = 0
        for node in nodes {
            worst = max(worst, abs(node.virtualLossCount))
            for edge in node.edges { worst = max(worst, abs(edge.virtualLossCount)) }
        }
        return worst
    }
}

public struct CrazyAraBatchedMCTS: Sendable {
    public let config: CrazyAraMCTSConfig
    public init(config: CrazyAraMCTSConfig = CrazyAraMCTSConfig()) { self.config = config }
    public static func evaluator(for model: CrazyAraRISEv2Model) -> CrazyAraBatchEvaluator {
        { let out = model($0); return (out.policyLogits, out.value) }
    }
    public static func evaluator(for model: CrazyAraAlphaVileModel) -> CrazyAraBatchEvaluator {
        { let out = model($0); return (out.policyLogits, out.value) }
    }

    public static func maskedSoftmax(logits: [Float], legalActions: [Int]) -> [Float] {
        guard !legalActions.isEmpty else { return [] }
        var maxLogit = -Float.infinity
        for a in legalActions where (0 ..< logits.count).contains(a) && logits[a].isFinite && logits[a] > maxLogit { maxLogit = logits[a] }
        guard maxLogit.isFinite else { return [Float](repeating: 1.0 / Float(legalActions.count), count: legalActions.count) }
        var weights = [Double](repeating: 0, count: legalActions.count), sum = 0.0
        for (i, a) in legalActions.enumerated() where (0 ..< logits.count).contains(a) && logits[a].isFinite {
            let w = Foundation.exp(Double(logits[a] - maxLogit)); weights[i] = w; sum += w
        }
        guard sum.isFinite, sum > 0 else { return [Float](repeating: 1.0 / Float(legalActions.count), count: legalActions.count) }
        return weights.map { Float($0 / sum) }
    }

    public func search<State: CrazyAraSearchState>(rootState: State, evaluateBatch: CrazyAraBatchEvaluator) -> CrazyAraMCTSSearchResult {
        var rng = CrazyAraSplitMix64(seed: config.seed), ws = CrazyAraDAGWorkspace<State>()
        let rootID = ws.internNode(state: rootState)
        if ws.nodes[rootID].isTerminal { return finalizeResult(ws: ws, rootID: rootID, simulations: 0, rng: &rng) }
        let rootEval = runBatchEval(states: [rootState], evaluateBatch: evaluateBatch, ws: &ws)
        ws.expandNode(rootID, legalActions: rootState.legalActionIndices(), logits: rootEval[0].logits)
        ws.nodes[rootID].visitCount = 1; ws.nodes[rootID].valueSum = Double(rootEval[0].value)
        applyRootDirichletNoise(ws: &ws, rootID: rootID, rng: &rng)
        if ws.nodes[rootID].isTerminal { return finalizeResult(ws: ws, rootID: rootID, simulations: 0, rng: &rng) }
        var completed = 0
        while completed < config.simulations {
            let step = min(config.batchSize, config.simulations - completed)
            runSimulationBatch(rootState: rootState, rootID: rootID, count: step, ws: &ws, evaluateBatch: evaluateBatch)
            completed += step
        }
        return finalizeResult(ws: ws, rootID: rootID, simulations: completed, rng: &rng)
    }
}

extension CrazyAraBatchedMCTS {
    private func runBatchEval<State: CrazyAraSearchState>(
        states: [State], evaluateBatch: CrazyAraBatchEvaluator, ws: inout CrazyAraDAGWorkspace<State>
    ) -> [(logits: [Float], value: Float)] {
        let tensors = states.map { $0.encodePlanes() }
        let raw = evaluateBatch(tensors.count == 1 ? tensors[0] : MLX.concatenated(tensors, axis: 0))
        let pol32 = raw.policyLogits.asType(.float32), val32 = raw.value.asType(.float32)
        MLX.eval([pol32, val32]); ws.batchEvals += 1
        let polArr = pol32.asArray(Float.self), valArr = val32.asArray(Float.self), dim = polArr.count / max(1, states.count)
        return (0 ..< states.count).map { i in
            (Array(polArr[(i * dim) ..< ((i + 1) * dim)]), i < valArr.count && valArr[i].isFinite ? valArr[i] : 0)
        }
    }

    private func selectBestEdge(node: CrazyAraDAGNode) -> Int {
        let sqrtTotal = Foundation.sqrt(Float(max(1, node.visitCount + node.virtualLossCount)))
        let fpu = (node.visitCount > 0 ? Float(node.valueSum / Double(node.visitCount)) : 0) - config.fpuReduction
        var bestIdx = 0, bestScore = -Float.infinity
        for (i, edge) in node.edges.enumerated() {
            let effN = edge.visitCount + edge.virtualLossCount
            let effW = edge.valueSum - Double(edge.virtualLossCount) * Double(config.virtualLoss)
            let score = (effN > 0 ? Float(effW / Double(effN)) : fpu) + config.cPuct * edge.prior * sqrtTotal / Float(1 + effN)
            if score > bestScore { bestScore = score; bestIdx = i }
        }
        return bestIdx
    }

    private func selectTrajectory<State: CrazyAraSearchState>(
        rootState: State, rootID: Int, ws: inout CrazyAraDAGWorkspace<State>
    ) -> (path: [(Int, Int)], leafID: Int, immediateValue: Float?, leafState: State) {
        var curID = rootID, curState = rootState, path: [(Int, Int)] = [], visited: Set<Int> = [rootID]
        while ws.nodes[curID].isExpanded, !ws.nodes[curID].isTerminal, !ws.nodes[curID].edges.isEmpty {
            let edgeIdx = selectBestEdge(node: ws.nodes[curID])
            ws.nodes[curID].virtualLossCount += 1; ws.nodes[curID].edges[edgeIdx].virtualLossCount += 1; ws.vlApplied += 1
            path.append((curID, edgeIdx))
            curState = curState.applying(actionIndex: ws.nodes[curID].edges[edgeIdx].actionIndex)
            let nextID: Int
            if let existing = ws.nodes[curID].edges[edgeIdx].childNodeID { nextID = existing } else {
                let id = ws.internNode(state: curState); ws.nodes[curID].edges[edgeIdx].childNodeID = id; nextID = id
            }
            if !visited.insert(nextID).inserted { return (path, nextID, 0, curState) }
            curID = nextID
        }
        return (path, curID, ws.nodes[curID].isTerminal ? ws.nodes[curID].terminalValue : nil, curState)
    }

    private func runSimulationBatch<State: CrazyAraSearchState>(
        rootState: State, rootID: Int, count: Int, ws: inout CrazyAraDAGWorkspace<State>, evaluateBatch: CrazyAraBatchEvaluator
    ) {
        var trajectories: [(path: [(Int, Int)], leafID: Int, immediateValue: Float?)] = []; trajectories.reserveCapacity(count)
        var pendingIDs: [Int] = [], pendingStates: [State] = [], seen: Set<Int> = []
        for _ in 0 ..< count {
            let (path, leafID, imm, leafState) = selectTrajectory(rootState: rootState, rootID: rootID, ws: &ws)
            trajectories.append((path, leafID, imm))
            if imm == nil, seen.insert(leafID).inserted { pendingIDs.append(leafID); pendingStates.append(leafState) }
        }
        var evalValues: [Int: Float] = [:]
        if !pendingStates.isEmpty {
            let outputs = runBatchEval(states: pendingStates, evaluateBatch: evaluateBatch, ws: &ws)
            for (i, nodeID) in pendingIDs.enumerated() {
                ws.expandNode(nodeID, legalActions: pendingStates[i].legalActionIndices(), logits: outputs[i].logits)
                evalValues[nodeID] = outputs[i].value
            }
        }
        for traj in trajectories {
            ws.backup(path: traj.path, leafNodeID: traj.leafID, leafValue: traj.immediateValue ?? evalValues[traj.leafID] ?? 0)
        }
    }
}

extension CrazyAraBatchedMCTS {
    private func applyRootDirichletNoise<State: CrazyAraSearchState>(
        ws: inout CrazyAraDAGWorkspace<State>, rootID: Int, rng: inout CrazyAraSplitMix64
    ) {
        let eps = config.dirichletEpsilon, n = ws.nodes[rootID].edges.count
        guard eps > 0, n > 1 else { return }
        let noise = rng.sampleDirichlet(alpha: config.dirichletAlpha, count: n)
        var total: Float = 0
        for i in 0 ..< n {
            let mixed = (1.0 - eps) * ws.nodes[rootID].edges[i].prior + eps * noise[i]
            ws.nodes[rootID].edges[i].prior = mixed; total += mixed
        }
        guard total > 0 else { return }
        for i in 0 ..< n { ws.nodes[rootID].edges[i].prior /= total }
    }

    private func rootPolicyProbabilities(edges: [CrazyAraDAGEdge]) -> [Float] {
        if config.temperature <= 1e-6 {
            let bestIdx = edges.indices.max { a, b in
                edges[a].visitCount != edges[b].visitCount ? edges[a].visitCount < edges[b].visitCount : edges[a].prior < edges[b].prior
            } ?? 0
            return edges.indices.map { $0 == bestIdx ? 1.0 : 0.0 }
        }
        let invTemp = 1.0 / Double(config.temperature)
        let scores = edges.map { $0.visitCount > 0 ? invTemp * Foundation.log(Double($0.visitCount)) : -Double.infinity }
        guard let maxScore = scores.max(), maxScore.isFinite else { return edges.map { $0.prior } }
        let exps = scores.map { $0.isFinite ? Foundation.exp($0 - maxScore) : 0.0 }
        let total = exps.reduce(0.0, +)
        return total > 0 ? exps.map { Float($0 / total) } : edges.map { $0.prior }
    }

    private func sampleAction(edges: [CrazyAraDAGEdge], probs: [Float], rng: inout CrazyAraSplitMix64) -> Int {
        let draw = Float(rng.nextUnitDouble())
        var acc: Float = 0
        for (i, edge) in edges.enumerated() { acc += probs[i]; if draw <= acc { return edge.actionIndex } }
        return edges[edges.count - 1].actionIndex
    }

    private func finalizeResult<State: CrazyAraSearchState>(
        ws: CrazyAraDAGWorkspace<State>, rootID: Int, simulations: Int, rng: inout CrazyAraSplitMix64
    ) -> CrazyAraMCTSSearchResult {
        let root = ws.nodes[rootID]
        let rootQ: Float = root.visitCount > 0 ? Float(root.valueSum / Double(root.visitCount)) : root.terminalValue
        var visits: [Int: Int] = [:], dist: [Int: Float] = [:], selected: Int?
        if !root.edges.isEmpty {
            let probs = rootPolicyProbabilities(edges: root.edges)
            for (i, edge) in root.edges.enumerated() { visits[edge.actionIndex] = edge.visitCount; dist[edge.actionIndex] = probs[i] }
            selected = sampleAction(edges: root.edges, probs: probs, rng: &rng)
        }
        return CrazyAraMCTSSearchResult(
            selectedAction: selected, policyDistribution: dist, visitCounts: visits, rootQValue: rootQ,
            totalSimulations: simulations, batchEvaluations: ws.batchEvals, dagNodeCount: ws.nodes.count,
            dagReuseHits: ws.dagReuseHits, virtualLossApplications: ws.vlApplied,
            virtualLossReversions: ws.vlReverted, maxRemainingVirtualLoss: ws.maxRemainingVirtualLoss()
        )
    }
}
