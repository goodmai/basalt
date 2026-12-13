import Foundation

extension UnifiedSolverToken {
    public static let envBackgammon: UInt8 = 117
    public static let varBackgammonShort: UInt8 = 118
    public static let varNardeLong: UInt8 = 119
}

public enum BackgammonVariant: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case shortBackgammon = "narde_short"
    case longNarde = "narde_long"

    public var tokenID: UInt8 {
        switch self {
        case .shortBackgammon: UnifiedSolverToken.varBackgammonShort
        case .longNarde: UnifiedSolverToken.varNardeLong
        }
    }
}

public enum BackgammonPlayer: UInt8, Sendable, Codable, Equatable, Hashable {
    case white = 0
    case black = 1

    public var opponent: BackgammonPlayer {
        switch self {
        case .white: .black
        case .black: .white
        }
    }
}

public enum BackgammonError: Error, Sendable, Equatable {
    case invalidDie(Int, Int)
    case episodeOver
    case illegalMove(String)
    case invalidBoardState(String)
    case invalidDoublingCube(Int)
}

public struct BackgammonDiceRoll: Sendable, Codable, Equatable, Hashable {
    public let high: UInt8
    public let low: UInt8

    public init(die1: Int, die2: Int) throws(BackgammonError) {
        guard (1 ... 6).contains(die1), (1 ... 6).contains(die2) else {
            throw .invalidDie(die1, die2)
        }
        self.high = UInt8(max(die1, die2))
        self.low = UInt8(min(die1, die2))
    }

    init(uncheckedHigh: UInt8, low: UInt8) {
        self.high = uncheckedHigh
        self.low = low
    }

    public var isDouble: Bool { high == low }
    public var weight36: Int { isDouble ? 1 : 2 }
    public var probability: Double { Double(weight36) / 36.0 }

    public var subDice: [Int] {
        if isDouble {
            let v = Int(high)
            return [v, v, v, v]
        }
        return [Int(high), Int(low)]
    }

    public static let all21: [BackgammonDiceRoll] = {
        var rolls: [BackgammonDiceRoll] = []
        rolls.reserveCapacity(21)
        for h in UInt8(1) ... UInt8(6) {
            for l in UInt8(1) ... h {
                rolls.append(BackgammonDiceRoll(uncheckedHigh: h, low: l))
            }
        }
        return rolls
    }()

    public static func random(using rng: inout EnvRNG) -> BackgammonDiceRoll {
        let d1 = UInt8(rng.next() % 6) + 1
        let d2 = UInt8(rng.next() % 6) + 1
        return BackgammonDiceRoll(uncheckedHigh: max(d1, d2), low: min(d1, d2))
    }
}

public struct BackgammonStep: Sendable, Codable, Equatable, Hashable {
    public let from: Int8
    public let to: Int8
    public let die: UInt8
    public let isHit: Bool

    public init(from: Int8, to: Int8, die: UInt8, isHit: Bool = false) {
        self.from = from
        self.to = to
        self.die = die
        self.isHit = isHit
    }

    public var notation: String {
        let src = from == 25 ? "bar" : "\(from)"
        let dst = to == 0 ? "off" : "\(to)"
        return isHit ? "\(src)/\(dst)*" : "\(src)/\(dst)"
    }
}

public struct BackgammonTurnMove: Sendable, Codable, Equatable, Hashable {
    public let steps: [BackgammonStep]
    public let resultingHash: UInt64

    public init(steps: [BackgammonStep], resultingHash: UInt64) {
        self.steps = steps
        self.resultingHash = resultingHash
    }

    public var isPass: Bool { steps.isEmpty }
    public var diceUsed: Int { steps.count }

    public var notation: String {
        steps.isEmpty ? "pass" : steps.map(\.notation).joined(separator: " ")
    }
}

public enum BackgammonWinKind: String, Sendable, Codable, Equatable, Hashable {
    case single
    case gammon
    case backgammon

    public var multiplier: Int {
        switch self {
        case .single: 1
        case .gammon: 2
        case .backgammon: 3
        }
    }
}

public enum BackgammonOutcome: Sendable, Codable, Equatable, Hashable {
    case ongoing
    case won(winner: BackgammonPlayer, kind: BackgammonWinKind, points: Int)

    public var isTerminal: Bool {
        switch self {
        case .ongoing: false
        case .won: true
        }
    }
}

enum BackgammonZobrist {
    static let tableSize = 2 + 2 + 24 * 16 * 2 + 16 * 4 + 2 + 7

    static let keys: [UInt64] = {
        var rng = EnvRNG(seed: 0xBACC_6A11_4A8D_E022)
        return (0 ..< tableSize).map { _ in rng.next() }
    }()

    static func hash(_ env: borrowing BackgammonNardeEnv) -> UInt64 {
        var h = keys[env.variant == .shortBackgammon ? 0 : 1]
        h ^= keys[2 + Int(env.sideToMove.rawValue)]
        let base = 4
        for idx in 0 ..< 24 {
            let own = Int(min(env.ownPoints[idx], 15))
            let opp = Int(min(env.oppPoints[idx], 15))
            if own > 0 { h ^= keys[base + idx * 16 + own] }
            if opp > 0 { h ^= keys[base + 384 + idx * 16 + opp] }
        }
        let meta = base + 768
        h ^= keys[meta + Int(min(env.ownBar, 15))]
        h ^= keys[meta + 16 + Int(min(env.oppBar, 15))]
        h ^= keys[meta + 32 + Int(min(env.ownBorneOff, 15))]
        h ^= keys[meta + 48 + Int(min(env.oppBorneOff, 15))]
        h ^= keys[meta + 64 + (env.isOwnFirstTurn ? 1 : 0)]
        h ^= keys[meta + 66 + cubeIndex(env.doublingCube)]
        return h
    }

    static func cubeIndex(_ cube: Int) -> Int {
        switch cube {
        case 1: 0
        case 2: 1
        case 4: 2
        case 8: 3
        case 16: 4
        case 32: 5
        default: 6
        }
    }
}

public struct BackgammonBoardCounts: Sendable, Codable, Equatable {
    public let ownBar: UInt8
    public let oppBar: UInt8
    public let ownBorneOff: UInt8
    public let oppBorneOff: UInt8

    public init(ownBar: UInt8 = 0, oppBar: UInt8 = 0, ownBorneOff: UInt8 = 0, oppBorneOff: UInt8 = 0) {
        self.ownBar = ownBar
        self.oppBar = oppBar
        self.ownBorneOff = ownBorneOff
        self.oppBorneOff = oppBorneOff
    }

    public static let zero = BackgammonBoardCounts()
}

public struct BackgammonBoardMeta: Sendable, Codable, Equatable {
    public let sideToMove: BackgammonPlayer
    public let ply: Int
    public let doublingCube: Int

    public init(sideToMove: BackgammonPlayer = .white, ply: Int = 0, doublingCube: Int = 1) {
        self.sideToMove = sideToMove
        self.ply = max(0, ply)
        self.doublingCube = doublingCube
    }

    public static let initial = BackgammonBoardMeta()
}

public struct BackgammonBoardSnapshot: Sendable, Codable, Equatable {
    public let variant: BackgammonVariant
    public let ownPoints: [UInt8]
    public let oppPoints: [UInt8]
    public let ownBar: UInt8
    public let oppBar: UInt8
    public let ownBorneOff: UInt8
    public let oppBorneOff: UInt8
    public let sideToMove: BackgammonPlayer
    public let ply: Int
    public let doublingCube: Int

    public init(
        variant: BackgammonVariant,
        ownPoints: [UInt8],
        oppPoints: [UInt8],
        counts: BackgammonBoardCounts = .zero,
        meta: BackgammonBoardMeta = .initial
    ) {
        self.variant = variant
        self.ownPoints = ownPoints
        self.oppPoints = oppPoints
        self.ownBar = counts.ownBar
        self.oppBar = counts.oppBar
        self.ownBorneOff = counts.ownBorneOff
        self.oppBorneOff = counts.oppBorneOff
        self.sideToMove = meta.sideToMove
        self.ply = meta.ply
        self.doublingCube = meta.doublingCube
    }
}

public struct BackgammonNardeEnv: Sendable, Equatable {
    public static let checkersPerSide: UInt8 = 15

    public let variant: BackgammonVariant
    public var ownPoints: InlineArray<24, UInt8>
    public var oppPoints: InlineArray<24, UInt8>
    public var ownBar: UInt8
    public var oppBar: UInt8
    public var ownBorneOff: UInt8
    public var oppBorneOff: UInt8
    public var sideToMove: BackgammonPlayer
    public var ply: Int
    public var doublingCube: Int
    public var outcome: BackgammonOutcome

    public init(variant: BackgammonVariant, doublingCube: Int = 1) {
        self.variant = variant
        self.ownPoints = InlineArray(repeating: 0)
        self.oppPoints = InlineArray(repeating: 0)
        self.ownBar = 0
        self.oppBar = 0
        self.ownBorneOff = 0
        self.oppBorneOff = 0
        self.sideToMove = .white
        self.ply = 0
        self.doublingCube = Self.validCube(doublingCube) ? doublingCube : 1
        self.outcome = .ongoing
        switch variant {
        case .shortBackgammon:
            self.ownPoints[23] = 2
            self.ownPoints[12] = 5
            self.ownPoints[7] = 3
            self.ownPoints[5] = 5
            self.oppPoints[0] = 2
            self.oppPoints[11] = 5
            self.oppPoints[16] = 3
            self.oppPoints[18] = 5
        case .longNarde:
            self.ownPoints[23] = 15
            self.oppPoints[11] = 15
        }
    }

    public init(snapshot: BackgammonBoardSnapshot) throws(BackgammonError) {
        guard snapshot.ownPoints.count == 24, snapshot.oppPoints.count == 24 else {
            throw .invalidBoardState("Board must have exactly 24 points per player")
        }
        guard Self.validCube(snapshot.doublingCube) else {
            throw .invalidDoublingCube(snapshot.doublingCube)
        }
        if snapshot.variant == .longNarde, snapshot.ownBar > 0 || snapshot.oppBar > 0 {
            throw .invalidBoardState("Long Narde does not allow checkers on the bar")
        }
        var ownArr = InlineArray<24, UInt8>(repeating: 0)
        var oppArr = InlineArray<24, UInt8>(repeating: 0)
        var ownSum = Int(snapshot.ownBar) + Int(snapshot.ownBorneOff)
        var oppSum = Int(snapshot.oppBar) + Int(snapshot.oppBorneOff)
        for i in 0 ..< 24 {
            if snapshot.ownPoints[i] > 0 && snapshot.oppPoints[i] > 0 {
                throw .invalidBoardState("Point \(i + 1) cannot hold both players' checkers")
            }
            ownArr[i] = snapshot.ownPoints[i]
            oppArr[i] = snapshot.oppPoints[i]
            ownSum += Int(snapshot.ownPoints[i])
            oppSum += Int(snapshot.oppPoints[i])
        }
        guard ownSum == Int(Self.checkersPerSide), oppSum == Int(Self.checkersPerSide) else {
            throw .invalidBoardState("Each side must have 15 checkers (own=\(ownSum), opp=\(oppSum))")
        }
        self.variant = snapshot.variant
        self.ownPoints = ownArr
        self.oppPoints = oppArr
        self.ownBar = snapshot.ownBar
        self.oppBar = snapshot.oppBar
        self.ownBorneOff = snapshot.ownBorneOff
        self.oppBorneOff = snapshot.oppBorneOff
        self.sideToMove = snapshot.sideToMove
        self.ply = max(0, snapshot.ply)
        self.doublingCube = snapshot.doublingCube
        self.outcome = .ongoing
        self.outcome = evaluateTerminalOutcome()
    }

    public var snapshot: BackgammonBoardSnapshot {
        BackgammonBoardSnapshot(
            variant: variant,
            ownPoints: (0 ..< 24).map { ownPoints[$0] },
            oppPoints: (0 ..< 24).map { oppPoints[$0] },
            counts: BackgammonBoardCounts(
                ownBar: ownBar, oppBar: oppBar, ownBorneOff: ownBorneOff, oppBorneOff: oppBorneOff
            ),
            meta: BackgammonBoardMeta(sideToMove: sideToMove, ply: ply, doublingCube: doublingCube)
        )
    }

    public static func == (lhs: BackgammonNardeEnv, rhs: BackgammonNardeEnv) -> Bool {
        guard lhs.variant == rhs.variant,
            lhs.ownBar == rhs.ownBar,
            lhs.oppBar == rhs.oppBar,
            lhs.ownBorneOff == rhs.ownBorneOff,
            lhs.oppBorneOff == rhs.oppBorneOff,
            lhs.sideToMove == rhs.sideToMove,
            lhs.ply == rhs.ply,
            lhs.doublingCube == rhs.doublingCube,
            lhs.outcome == rhs.outcome
        else { return false }
        for i in 0 ..< 24 {
            if lhs.ownPoints[i] != rhs.ownPoints[i] || lhs.oppPoints[i] != rhs.oppPoints[i] {
                return false
            }
        }
        return true
    }

    static func validCube(_ cube: Int) -> Bool {
        cube == 1 || cube == 2 || cube == 4 || cube == 8 || cube == 16 || cube == 32 || cube == 64
    }
}

extension BackgammonNardeEnv {
    public var isOwnFirstTurn: Bool { ply < 2 }
    public var zobristHash: UInt64 { BackgammonZobrist.hash(self) }

    public var ownPipCount: Int {
        var total = Int(ownBar) * 25
        for i in 0 ..< 24 { total += Int(ownPoints[i]) * (i + 1) }
        return total
    }

    public var oppPipCount: Int {
        var total = Int(oppBar) * 25
        for i in 0 ..< 24 {
            let dist = variant == .shortBackgammon ? (24 - i) : (((i + 12) % 24) + 1)
            total += Int(oppPoints[i]) * dist
        }
        return total
    }

    public var allOwnInHome: Bool {
        guard ownBar == 0 else { return false }
        for i in 6 ..< 24 where ownPoints[i] > 0 { return false }
        return true
    }

    public var isPureRace: Bool {
        switch variant {
        case .shortBackgammon:
            guard ownBar == 0, oppBar == 0 else { return false }
            var highestOwn = 0
            var lowestOpp = 25
            for i in 0 ..< 24 {
                if ownPoints[i] > 0 { highestOwn = max(highestOwn, i + 1) }
                if oppPoints[i] > 0 { lowestOpp = min(lowestOpp, i + 1) }
            }
            return highestOwn < lowestOpp
        case .longNarde:
            return ownPoints[23] == 0 && oppPoints[11] == 0 && allOwnInHome
        }
    }

    public func flippedPerspective() -> BackgammonNardeEnv {
        var next = self
        var newOwn = InlineArray<24, UInt8>(repeating: 0)
        var newOpp = InlineArray<24, UInt8>(repeating: 0)
        for i in 0 ..< 24 {
            let mapped = variant == .shortBackgammon ? (23 - i) : ((i + 12) % 24)
            newOwn[mapped] = oppPoints[i]
            newOpp[mapped] = ownPoints[i]
        }
        next.ownPoints = newOwn
        next.oppPoints = newOpp
        next.ownBar = oppBar
        next.oppBar = ownBar
        next.ownBorneOff = oppBorneOff
        next.oppBorneOff = ownBorneOff
        next.sideToMove = sideToMove.opponent
        return next
    }

    public func writeObservation(into tokens: inout [UInt8], at offset: Int, roll: BackgammonDiceRoll? = nil) {
        let len = UnifiedSolverToken.observationLength
        for i in 0 ..< len { tokens[offset + i] = 0 }
        tokens[offset] = UnifiedSolverToken.envBackgammon
        tokens[offset + 1] = variant.tokenID
        for i in 0 ..< 24 {
            tokens[offset + 2 + i] = min(ownPoints[i], 15) + 1
            tokens[offset + 26 + i] = min(oppPoints[i], 15) + 20
        }
        tokens[offset + 50] = min(ownBar, 15) + 40
        tokens[offset + 51] = min(oppBar, 15) + 56
        tokens[offset + 52] = min(ownBorneOff, 15) + 72
        tokens[offset + 53] = min(oppBorneOff, 15) + 88
        tokens[offset + 54] = sideToMove == .white ? 104 : 105
        tokens[offset + 55] = UInt8(106 + BackgammonZobrist.cubeIndex(doublingCube))
        if let roll {
            tokens[offset + 56] = roll.high
            tokens[offset + 57] = roll.low
        }
    }

    public func observationTokens(roll: BackgammonDiceRoll? = nil) -> [UInt8] {
        var tokens = [UInt8](repeating: 0, count: UnifiedSolverToken.observationLength)
        writeObservation(into: &tokens, at: 0, roll: roll)
        return tokens
    }

    public func goalTokens(solverToMove: Bool = true) -> [UInt8] {
        var goal = [UInt8](repeating: 0, count: UnifiedSolverToken.goalLength)
        goal[0] = UnifiedSolverToken.envBackgammon
        goal[1] = variant.tokenID
        goal[2] = solverToMove ? 104 : 105
        goal[3] = 87
        return goal
    }

    func evaluateTerminalOutcome() -> BackgammonOutcome {
        if ownBorneOff == Self.checkersPerSide {
            let kind = winKindForCurrentSide()
            return .won(winner: sideToMove, kind: kind, points: doublingCube * kind.multiplier)
        }
        if oppBorneOff == Self.checkersPerSide {
            let flipped = flippedPerspective()
            let kind = flipped.winKindForCurrentSide()
            return .won(winner: sideToMove.opponent, kind: kind, points: doublingCube * kind.multiplier)
        }
        return .ongoing
    }

    private func winKindForCurrentSide() -> BackgammonWinKind {
        if oppBorneOff > 0 { return .single }
        if variant == .longNarde { return .gammon }
        if oppBar > 0 { return .backgammon }
        for i in 0 ..< 6 where oppPoints[i] > 0 {
            return .backgammon
        }
        return .gammon
    }
}
