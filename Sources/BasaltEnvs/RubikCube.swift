public struct CubeKey: Hashable, Sendable {
    public let low: UInt64
    public let middle: UInt64
    public let high: UInt64
}

enum CubeGeometry {
    struct Sticker: Equatable {
        var position: [Int]
        var normal: [Int]
    }

    static let stickers: [Sticker] = {
        var all: [Sticker] = []
        for face in 0 ..< 6 {
            let axis = face / 2
            let sign = face % 2 == 0 ? 1 : -1
            for first in -1 ... 1 {
                for second in -1 ... 1 where first != 0 || second != 0 {
                    var position = [0, 0, 0]
                    position[axis] = sign
                    position[(axis + 1) % 3] = first
                    position[(axis + 2) % 3] = second
                    var normal = [0, 0, 0]
                    normal[axis] = sign
                    all.append(Sticker(position: position, normal: normal))
                }
            }
        }
        return all
    }()

    static let moves: [UInt8] = {
        var table: [UInt8] = []
        for face in 0 ..< 6 {
            let quarter = quarterTurn(face: face)
            let half = quarter.map { quarter[Int($0)] }
            let threeQuarters = half.map { quarter[Int($0)] }
            table += quarter + half + threeQuarters
        }
        return table
    }()

    static func rotated(_ vector: [Int], around axis: Int) -> [Int] {
        var result = vector
        let first = (axis + 1) % 3
        let second = (axis + 2) % 3
        result[first] = -vector[second]
        result[second] = vector[first]
        return result
    }

    static func quarterTurn(face: Int) -> [UInt8] {
        let axis = face / 2
        let sign = face % 2 == 0 ? 1 : -1
        var source = (0 ..< 48).map { UInt8($0) }
        for (index, sticker) in stickers.enumerated() where sticker.position[axis] == sign {
            let moved = Sticker(
                position: rotated(sticker.position, around: axis),
                normal: rotated(sticker.normal, around: axis))
            guard let destination = stickers.firstIndex(of: moved) else { continue }
            source[destination] = UInt8(index)
        }
        return source
    }
}

public struct RubikCube: TaskEnvironment {
    public static let spec = EnvSpec(
        actionCount: 18, observationLength: 48, vocabSize: 6,
        goalLength: 48, goalVocabSize: 6, isTwoPlayer: false)

    public private(set) var stickers: InlineArray<48, UInt8>

    public init() {
        stickers = InlineArray { UInt8($0 / 8) }
    }

    public var isSolved: Bool {
        for index in 0 ..< 48 where stickers[index] != UInt8(index / 8) { return false }
        return true
    }

    public var outcome: EnvOutcome { isSolved ? .solved : .ongoing }

    public var legalMask: ActionMask { isSolved ? ActionMask() : ActionMask(first: 18) }

    public var key: CubeKey {
        var low: UInt64 = 0
        var middle: UInt64 = 0
        var high: UInt64 = 0
        for index in 0 ..< 16 { low |= UInt64(stickers[index]) << UInt64(index * 3) }
        for index in 0 ..< 16 { middle |= UInt64(stickers[index + 16]) << UInt64(index * 3) }
        for index in 0 ..< 16 { high |= UInt64(stickers[index + 32]) << UInt64(index * 3) }
        return CubeKey(low: low, middle: middle, high: high)
    }

    public func writeObservation(into tokens: inout [UInt8], at offset: Int) {
        for index in 0 ..< 48 { tokens[offset + index] = stickers[index] }
    }

    public func goalTokens(solverToMove: Bool) -> [UInt8] {
        (0 ..< 48).map { UInt8($0 / 8) }
    }

    public mutating func step(_ action: Int) throws(EnvError) -> StepResult {
        guard outcome == .ongoing else { throw .episodeOver }
        guard action >= 0, action < 18 else { throw .illegalAction(action) }
        apply(action)
        return StepResult(outcome: outcome, sideToMoveChanged: false)
    }

    public mutating func apply(_ action: Int) {
        guard action >= 0, action < 18 else { return }
        let previous = stickers
        let base = action * 48
        for index in 0 ..< 48 {
            stickers[index] = previous[Int(CubeGeometry.moves[base + index])]
        }
    }
}

extension RubikCube {
    public static func inverse(_ action: Int) -> Int {
        guard action >= 0, action < 18 else { return -1 }
        return action / 3 * 3 + (2 - action % 3)
    }

    public static func isCanonical(_ action: Int, after previous: Int?) -> Bool {
        guard let previous else { return true }
        let face = action / 3
        let lastFace = previous / 3
        return face != lastFace && !(face / 2 == lastFace / 2 && face < lastFace)
    }

    public static func scramble(
        depth: Int, using rng: inout some RandomNumberGenerator
    ) -> (cube: RubikCube, moves: [Int]) {
        var cube = RubikCube()
        guard depth > 0 else { return (cube, []) }
        var moves: [Int] = []
        moves.reserveCapacity(depth)
        while moves.count < depth {
            let action = Int.random(in: 0 ..< 18, using: &rng)
            guard isCanonical(action, after: moves.last) else { continue }
            cube.apply(action)
            moves.append(action)
        }
        return (cube, moves)
    }

    public static func solution(ofScramble moves: [Int]) -> [Int] {
        moves.reversed().map(inverse)
    }

    public static func canonicalSequenceCount(length: Int) -> Int {
        var endingAt = [Int](repeating: 1, count: 18)
        for _ in 1 ..< max(1, length) {
            endingAt = (0 ..< 18).map { action in
                (0 ..< 18).reduce(0) { $0 + (isCanonical(action, after: $1) ? endingAt[$1] : 0) }
            }
        }
        return length < 1 ? 1 : endingAt.reduce(0, +)
    }

    public static func exactDistances(maxDepth: Int) -> [CubeKey: UInt8] {
        var distances: [CubeKey: UInt8] = [RubikCube().key: 0]
        guard maxDepth > 0 else { return distances }
        var frontier = [RubikCube()]
        for depth in 0 ..< min(maxDepth, 254) {
            var next: [RubikCube] = []
            for cube in frontier {
                for action in 0 ..< 18 {
                    var moved = cube
                    moved.apply(action)
                    let key = moved.key
                    guard distances[key] == nil else { continue }
                    distances[key] = UInt8(depth + 1)
                    next.append(moved)
                }
            }
            frontier = next
        }
        return distances
    }
}
