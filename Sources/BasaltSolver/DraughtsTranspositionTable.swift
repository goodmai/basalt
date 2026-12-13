import BasaltEnvs

public enum DraughtsTTBound: UInt8, Sendable, Equatable {
    case empty = 0
    case exact = 1
    case lower = 2
    case upper = 3
}

public struct DraughtsTTEntry: Sendable, Equatable {
    public var key: UInt64
    public var score: Int16
    public var bestAction: Int16
    public var depth: Int8
    public var bound: UInt8
    public var generation: UInt8
    public var flags: UInt8

    public init(
        key: UInt64 = 0,
        score: Int16 = 0,
        bestAction: Int16 = -1,
        depth: Int8 = 0,
        bound: UInt8 = 0,
        generation: UInt8 = 0
    ) {
        self.key = key
        self.score = score
        self.bestAction = bestAction
        self.depth = depth
        self.bound = bound
        self.generation = generation
        self.flags = 0
    }
}

public struct DraughtsTTProbe: Sendable, Equatable {
    public let hit: Bool
    public let usable: Bool
    public let score: Int
    public let bestAction: Int

    public init(hit: Bool, usable: Bool, score: Int, bestAction: Int) {
        self.hit = hit
        self.usable = usable
        self.score = score
        self.bestAction = bestAction
    }
}

public struct DraughtsTranspositionTable: Sendable {
    public static let defaultCapacity = 65_536
    public static let winScore = 20_000
    public static let winThreshold = 19_000

    private var entries: ContiguousArray<DraughtsTTEntry>
    private let indexMask: Int
    public private(set) var generation: UInt8 = 1

    public var capacity: Int { entries.count }

    public init(capacity: Int = DraughtsTranspositionTable.defaultCapacity) {
        let size = Self.normalizedPowerOfTwo(capacity)
        self.entries = ContiguousArray(repeating: DraughtsTTEntry(), count: size)
        self.indexMask = size - 1
    }

    public mutating func newSearch() {
        generation &+= 1
        if generation == 0 { generation = 1 }
    }

    public mutating func clear() {
        for idx in 0 ..< entries.count {
            entries[idx] = DraughtsTTEntry()
        }
        generation = 1
    }

    public func probe(key: UInt64, depth: Int, ply: Int, alpha: Int, beta: Int) -> DraughtsTTProbe {
        let entry = entries[Int(truncatingIfNeeded: key) & indexMask]
        guard entry.bound != DraughtsTTBound.empty.rawValue, entry.key == key else {
            return DraughtsTTProbe(hit: false, usable: false, score: 0, bestAction: -1)
        }
        let decoded = Self.decodeScore(entry.score, ply: ply)
        let action = Int(entry.bestAction)
        guard Int(entry.depth) >= depth else {
            return DraughtsTTProbe(hit: true, usable: false, score: decoded, bestAction: action)
        }
        let usable: Bool
        switch DraughtsTTBound(rawValue: entry.bound) {
        case .exact:
            usable = true
        case .lower:
            usable = decoded >= beta
        case .upper:
            usable = decoded <= alpha
        default:
            usable = false
        }
        return DraughtsTTProbe(hit: true, usable: usable, score: decoded, bestAction: action)
    }

    public mutating func store(
        key: UInt64,
        score: Int,
        bestAction: Int,
        depth: Int,
        ply: Int,
        bound: DraughtsTTBound
    ) {
        let idx = Int(truncatingIfNeeded: key) & indexMask
        let existing = entries[idx]
        let clampedDepth = Int8(clamping: max(0, depth))
        let shouldReplace = existing.bound == DraughtsTTBound.empty.rawValue
            || existing.generation != generation
            || (existing.key == key && (clampedDepth >= existing.depth || bound == .exact))
            || clampedDepth >= existing.depth - 1
        guard shouldReplace else { return }
        let keptAction: Int16
        if bestAction >= 0 {
            keptAction = Int16(clamping: bestAction)
        } else if existing.key == key {
            keptAction = existing.bestAction
        } else {
            keptAction = -1
        }
        entries[idx] = DraughtsTTEntry(
            key: key,
            score: Self.encodeScore(score, ply: ply),
            bestAction: keptAction,
            depth: clampedDepth,
            bound: bound.rawValue,
            generation: generation
        )
    }

    public static func encodeScore(_ score: Int, ply: Int) -> Int16 {
        let clamped = min(max(score, -30_000), 30_000)
        if clamped >= winThreshold {
            return Int16(clamping: min(clamped + ply, 30_000))
        }
        if clamped <= -winThreshold {
            return Int16(clamping: max(clamped - ply, -30_000))
        }
        return Int16(clamped)
    }

    public static func decodeScore(_ score: Int16, ply: Int) -> Int {
        let value = Int(score)
        if value >= winThreshold { return value - ply }
        if value <= -winThreshold { return value + ply }
        return value
    }

    private static func normalizedPowerOfTwo(_ requested: Int) -> Int {
        let clamped = min(max(requested, 64), 1 << 20)
        var size = 64
        while size < clamped { size <<= 1 }
        return size
    }
}

public enum DraughtsPositionHash {
    public static func hash(key: Draughts100Key) -> UInt64 {
        var h = splitMix64(key.ownMen ^ 0x243F_6A88_85A3_08D3)
        h ^= splitMix64(key.ownKings ^ 0x1319_8A2E_0370_7344)
        h ^= splitMix64(key.opponentMen ^ 0xA409_3822_299F_31D0)
        h ^= splitMix64(key.opponentKings ^ 0x082E_FA98_EC4E_6C89)
        return splitMix64(h)
    }

    public static func hash(draughts100 position: Draughts100) -> UInt64 {
        var h = hash(key: position.key)
        if position.activeCaptureSquare >= 0 {
            h ^= splitMix64(position.capturedMask ^ 0x4528_21E6_38D0_1377)
            h ^= splitMix64(UInt64(position.activeCaptureSquare + 1) &* 0x9E37_79B9_7F4A_7C15)
            h = splitMix64(h)
        }
        return h
    }

    public static func repetitionHash(draughts100 position: Draughts100) -> UInt64 {
        let base = hash(draughts100: position)
        return position.firstPlayerToMove ? splitMix64(base ^ 0xA076_1D64_78BD_642F) : base
    }

    public static func hash(key: CheckersKey) -> UInt64 {
        let own = UInt64(key.ownMen) | (UInt64(key.ownKings) << 32)
        let opp = UInt64(key.opponentMen) | (UInt64(key.opponentKings) << 32)
        let h = splitMix64(own ^ 0x243F_6A88_85A3_08D3) ^ splitMix64(opp ^ 0xA409_3822_299F_31D0)
        return splitMix64(h)
    }

    public static func hash(checkers position: Checkers) -> UInt64 {
        var h = hash(key: position.key)
        if position.activeJumpSquare >= 0 {
            h ^= splitMix64(UInt64(position.activeJumpSquare + 1) &* 0x9E37_79B9_7F4A_7C15)
            h = splitMix64(h)
        }
        return h
    }

    public static func repetitionHash(checkers position: Checkers) -> UInt64 {
        let base = hash(checkers: position)
        return position.firstPlayerToMove ? splitMix64(base ^ 0xA076_1D64_78BD_642F) : base
    }

    @inline(__always)
    private static func splitMix64(_ x: UInt64) -> UInt64 {
        var z = x &+ 0x9E37_79B9_7F4A_7C15
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
}
