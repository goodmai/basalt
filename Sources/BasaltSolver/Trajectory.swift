import BasaltEnvs

public struct Trajectory: Sendable, Equatable {
    public let observationLength: Int
    public private(set) var tokens: [UInt8]
    public private(set) var actions: [Int32] = []
    public private(set) var turnChanged: [Bool] = []
    public private(set) var outcome: EnvOutcome

    public var stepCount: Int { actions.count }

    public var isDecisive: Bool { outcome == .solved || outcome == .sideToMoveLost }

    init<Environment: TaskEnvironment>(start: Environment) {
        observationLength = Environment.spec.observationLength
        tokens = start.observation
        outcome = start.outcome
    }

    mutating func append<Environment: TaskEnvironment>(action: Int, result: StepResult, state: Environment) {
        actions.append(Int32(action))
        turnChanged.append(result.sideToMoveChanged)
        tokens += state.observation
        outcome = result.outcome
    }

    public func observation(at index: Int) -> ArraySlice<UInt8> {
        tokens[index * observationLength ..< (index + 1) * observationLength]
    }

    public func winnerToMove(at index: Int) -> Bool? {
        guard isDecisive else { return nil }
        guard outcome == .sideToMoveLost else { return true }
        var sameSideAsLoser = true
        for step in index ..< stepCount where turnChanged[step] { sameSideAsLoser.toggle() }
        return !sameSideAsLoser
    }
}

public enum TrajectoryGenerator {
    public static func play<Environment: TaskEnvironment>(
        from start: Environment, maxSteps: Int, tacticalProbability: Double,
        using rng: inout some RandomNumberGenerator
    ) -> Trajectory {
        var state = start
        var trajectory = Trajectory(start: start)
        while trajectory.stepCount < maxSteps, state.outcome == .ongoing {
            let legal = state.legalMask
            var tactical = ActionMask()
            legal.forEach { if state.isTactical($0) { tactical.insert($0) } }
            let preferTactical = !tactical.isEmpty && Double.random(in: 0 ..< 1, using: &rng) < tacticalProbability
            guard let action = (preferTactical ? tactical : legal).randomAction(using: &rng),
                let result = try? state.step(action)
            else { break }
            trajectory.append(action: action, result: result, state: state)
        }
        return trajectory
    }

    public static func cubeSolution(depth: Int, using rng: inout some RandomNumberGenerator) -> Trajectory {
        let (scrambled, moves) = RubikCube.scramble(depth: depth, using: &rng)
        var state = scrambled
        var trajectory = Trajectory(start: scrambled)
        for action in RubikCube.solution(ofScramble: moves) {
            guard let result = try? state.step(action) else { break }
            trajectory.append(action: action, result: result, state: state)
        }
        return trajectory
    }
}
