public enum ChessTTBound: UInt8, Sendable, Equatable {
    case none = 0
    case exact = 1
    case lower = 2
    case upper = 3
}

public struct ChessTTEntry: Sendable, Equatable {
    public var hash: UInt64
    public var bestAction: Int32
    public var score: Int16
    public var depth: Int8
    public var bound: UInt8
    public var generation: UInt8

    public static let empty = ChessTTEntry(
        hash: 0, bestAction: -1, score: 0, depth: -1, bound: ChessTTBound.none.rawValue, generation: 0)

    public init(hash: UInt64, bestAction: Int32, score: Int16, depth: Int8, bound: UInt8, generation: UInt8) {
        self.hash = hash
        self.bestAction = bestAction
        self.score = score
        self.depth = depth
        self.bound = bound
        self.generation = generation
    }
}

public struct ChessTTProbeResult: Sendable, Equatable {
    public let score: Int32
    public let bestAction: Int32
    public let depth: Int
    public let bound: ChessTTBound
    public let isCurrentGeneration: Bool
}

public struct ChessTranspositionTable: Sendable {
    public static let mateScore: Int32 = 29_000
    public static let mateThreshold: Int32 = 28_000

    private var entries: [ChessTTEntry]
    private let mask: UInt64
    private var generation: UInt8 = 1

    public init(sizePowerOfTwo: Int = 16) {
        let clampedPower = max(8, min(22, sizePowerOfTwo))
        let count = 1 << clampedPower
        self.entries = [ChessTTEntry](repeating: .empty, count: count)
        self.mask = UInt64(count - 1)
    }

    public var capacity: Int { entries.count }

    public var approximateMemoryBytes: Int {
        entries.count * MemoryLayout<ChessTTEntry>.stride
    }

    public mutating func newSearchGeneration() {
        generation &+= 1
        if generation == 0 { generation = 1 }
    }

    public mutating func clear() {
        for index in entries.indices {
            entries[index] = .empty
        }
        generation = 1
    }

    public func probe(hash: UInt64, ply: Int) -> ChessTTProbeResult? {
        let index = Int(hash & mask)
        let entry = entries[index]
        guard entry.bound != ChessTTBound.none.rawValue, entry.hash == hash else { return nil }
        guard let bound = ChessTTBound(rawValue: entry.bound) else { return nil }
        let score = Self.decodeScore(Int32(entry.score), ply: ply)
        return ChessTTProbeResult(
            score: score,
            bestAction: entry.bestAction,
            depth: Int(entry.depth),
            bound: bound,
            isCurrentGeneration: entry.generation == generation
        )
    }

    public mutating func store(
        hash: UInt64,
        depth: Int,
        score: Int32,
        bound: ChessTTBound,
        bestAction: Int32,
        ply: Int
    ) {
        let index = Int(hash & mask)
        let existing = entries[index]
        let clampedDepth = Int8(clamping: max(0, depth))
        let samePosition = existing.bound != ChessTTBound.none.rawValue && existing.hash == hash
        let shouldReplace = existing.bound == ChessTTBound.none.rawValue
            || existing.generation != generation
            || clampedDepth >= existing.depth
            || (samePosition && bound == .exact)
        guard shouldReplace else { return }
        let normalized = Self.encodeScore(score, ply: ply)
        let keepAction = bestAction >= 0 ? bestAction : (samePosition ? existing.bestAction : -1)
        entries[index] = ChessTTEntry(
            hash: hash,
            bestAction: keepAction,
            score: Int16(clamping: normalized),
            depth: clampedDepth,
            bound: bound.rawValue,
            generation: generation
        )
    }

    private static func encodeScore(_ score: Int32, ply: Int) -> Int32 {
        if score >= mateThreshold { return score + Int32(ply) }
        if score <= -mateThreshold { return score - Int32(ply) }
        return score
    }

    private static func decodeScore(_ score: Int32, ply: Int) -> Int32 {
        if score >= mateThreshold { return score - Int32(ply) }
        if score <= -mateThreshold { return score + Int32(ply) }
        return score
    }
}
