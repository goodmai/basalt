import BasaltEnvs

public struct PhaseOneBatch: Sendable, Equatable {
    public static let macroHorizons = 2 ... 4

    public let batchSize: Int
    public let horizon: Int
    public let observationLength: Int
    public private(set) var tokens: [UInt8]
    public private(set) var actions: [Int32]
    public private(set) var turnChanged: [UInt8]
    public private(set) var validTransition: [UInt8]
    public private(set) var validMacro: [UInt8]
    public private(set) var validTerminal: [UInt8]
    public private(set) var terminalIndex: [Int32]
    public private(set) var winnerToMove: [UInt8]
    public private(set) var loserToMove: [UInt8]

    init(batchSize: Int, horizon: Int, observationLength: Int) {
        self.batchSize = batchSize
        self.horizon = horizon
        self.observationLength = observationLength
        tokens = [UInt8](repeating: 0, count: batchSize * (horizon + 1) * observationLength)
        actions = [Int32](repeating: 0, count: batchSize * horizon)
        turnChanged = [UInt8](repeating: 0, count: batchSize * horizon)
        validTransition = [UInt8](repeating: 0, count: batchSize * horizon)
        validMacro = [UInt8](repeating: 0, count: batchSize * Self.macroHorizons.count)
        validTerminal = [UInt8](repeating: 0, count: batchSize)
        terminalIndex = [Int32](repeating: -1, count: batchSize)
        winnerToMove = [UInt8](repeating: 0, count: batchSize * (horizon + 1))
        loserToMove = [UInt8](repeating: 0, count: batchSize * (horizon + 1))
    }

    public static func sample(
        from trajectories: [Trajectory], batchSize: Int, horizon: Int,
        using rng: inout some RandomNumberGenerator
    ) -> PhaseOneBatch? {
        let usable = trajectories.filter { $0.stepCount > 0 }
        guard let first = usable.first, batchSize > 0, horizon > 0,
            usable.allSatisfy({ $0.observationLength == first.observationLength })
        else { return nil }
        var batch = PhaseOneBatch(batchSize: batchSize, horizon: horizon, observationLength: first.observationLength)
        for row in 0 ..< batchSize {
            let trajectory = usable[Int.random(in: 0 ..< usable.count, using: &rng)]
            batch.fill(row: row, from: trajectory, start: Int.random(in: 0 ..< trajectory.stepCount, using: &rng))
        }
        return batch
    }

    mutating func fill(row: Int, from trajectory: Trajectory, start: Int) {
        let last = trajectory.stepCount
        for offset in 0 ... horizon {
            let index = min(start + offset, last)
            let base = (row * (horizon + 1) + offset) * observationLength
            tokens.replaceSubrange(base ..< base + observationLength, with: trajectory.observation(at: index))
            guard start + offset <= last, let winner = trajectory.winnerToMove(at: index) else { continue }
            winnerToMove[row * (horizon + 1) + offset] = winner ? 1 : 0
            loserToMove[row * (horizon + 1) + offset] = winner ? 0 : 1
        }
        for offset in 0 ..< horizon where start + offset < last {
            actions[row * horizon + offset] = trajectory.actions[start + offset]
            turnChanged[row * horizon + offset] = trajectory.turnChanged[start + offset] ? 1 : 0
            validTransition[row * horizon + offset] = 1
        }
        for (slot, length) in Self.macroHorizons.enumerated() where length <= horizon && start + length <= last {
            validMacro[row * Self.macroHorizons.count + slot] = 1
        }
        if trajectory.isDecisive, last - start <= horizon {
            validTerminal[row] = 1
            terminalIndex[row] = Int32(last - start)
        }
    }
}
