import BasaltEnvs
import BasaltSolver
import Testing

@Suite("Phase one data: tactical playouts, trajectories and batches with three masks")
struct PhaseOneDataTests {
    static func pieces(_ tokens: [UInt8], in range: ClosedRange<UInt8>, count: Int) -> Int {
        tokens.prefix(count).count { range.contains($0) }
    }

    @Test("In chess a move is tactical exactly when it removes an opponent piece or promotes a pawn", arguments: [1, 2, 3] as [UInt64])
    func chessTacticalMatchesTheBoard(seed: UInt64) throws {
        var rng = EnvRNG(seed: seed)
        var game = Chess()
        var checked = 0
        while game.outcome == .ongoing, checked < 4000 {
            let before = game.observation
            let mask = game.legalMask
            mask.forEach { action in
                var next = game
                guard (try? next.step(action)) != nil else { return }
                let after = next.observation
                let captured = Self.pieces(after, in: 1 ... 6, count: 64) < Self.pieces(before, in: 7 ... 12, count: 64)
                let promoted = after.prefix(64).count { $0 == 7 } < before.prefix(64).count { $0 == 1 }
                #expect(game.isTactical(action) == (captured || promoted))
                checked += 1
            }
            _ = try game.step(try #require(mask.randomAction(using: &rng)))
        }
        #expect(checked > 1000)
        #expect(!game.isTactical(-1))
        #expect(!game.isTactical(4672))
    }

    @Test("In checkers a move is tactical exactly when it jumps or crowns a man", arguments: [4, 5] as [UInt64])
    func checkersTacticalMatchesTheBoard(seed: UInt64) throws {
        var rng = EnvRNG(seed: seed)
        var tactical = 0
        for _ in 0 ..< 40 {
            var game = Checkers()
            while game.outcome == .ongoing, let action = game.legalMask.randomAction(using: &rng) {
                let opponents = (game.opponentMen | game.opponentKings).nonzeroBitCount
                let kings = game.ownKings.nonzeroBitCount
                var next = game
                let result = try next.step(action)
                let remaining = result.sideToMoveChanged ? next.ownMen | next.ownKings : next.opponentMen | next.opponentKings
                let kingsAfter = result.sideToMoveChanged ? next.opponentKings : next.ownKings
                let expected = remaining.nonzeroBitCount < opponents || kingsAfter.nonzeroBitCount > kings
                #expect(game.isTactical(action) == expected)
                tactical += expected ? 1 : 0
                game = next
            }
        }
        #expect(tactical > 100)
        #expect(!RubikCube().isTactical(0))
    }

    @Test("The same seed replays the same playout, and a tactical policy captures more often per move than a random one")
    func tacticalPolicyIsDeterministicAndCapturesMore() {
        func playouts(_ probability: Double) -> [Trajectory] {
            var rng = EnvRNG(seed: 11)
            return (0 ..< 30).map { _ in
                TrajectoryGenerator.play(from: Chess(), maxSteps: 300, tacticalProbability: probability, using: &rng)
            }
        }
        func capturesPerStep(_ games: [Trajectory]) -> Double {
            var captures = 0
            var steps = 0
            for game in games {
                for step in 0 ..< game.stepCount {
                    let before = game.observation(at: step).prefix(64).count { $0 != 0 }
                    let after = game.observation(at: step + 1).prefix(64).count { $0 != 0 }
                    captures += after < before ? 1 : 0
                }
                steps += game.stepCount
            }
            return Double(captures) / Double(max(1, steps))
        }
        #expect(playouts(0.5) == playouts(0.5))
        #expect(playouts(0.5) != playouts(0))
        #expect(capturesPerStep(playouts(0.5)) > capturesPerStep(playouts(0)))
    }

    @Test("A trajectory records one observation more than its steps and knows which side is the winner at every state")
    func trajectoryTracksTheWinner() throws {
        var rng = EnvRNG(seed: 2)
        var decisive: Trajectory?
        while decisive == nil {
            let game = TrajectoryGenerator.play(from: Checkers(), maxSteps: 400, tacticalProbability: 0.5, using: &rng)
            if game.outcome == .sideToMoveLost { decisive = game }
        }
        let game = try #require(decisive)
        #expect(game.tokens.count == (game.stepCount + 1) * Checkers.spec.observationLength)
        #expect(game.winnerToMove(at: game.stepCount) == false)
        var winnerMoves = game.winnerToMove(at: game.stepCount) == true
        for step in stride(from: game.stepCount - 1, through: 0, by: -1) {
            if game.turnChanged[step] { winnerMoves.toggle() }
            #expect(game.winnerToMove(at: step) == winnerMoves)
        }
        #expect(game.winnerToMove(at: game.stepCount - 1) == true)
    }

    @Test("A cube solution trajectory ends solved after exactly its depth and every state belongs to the solver", arguments: [1, 7, 20])
    func cubeSolutionEndsSolved(depth: Int) {
        var rng = EnvRNG(seed: UInt64(depth))
        let solution = TrajectoryGenerator.cubeSolution(depth: depth, using: &rng)
        #expect(solution.stepCount == depth)
        #expect(solution.outcome == .solved)
        #expect(solution.turnChanged.allSatisfy { !$0 })
        #expect(solution.winnerToMove(at: 0) == true)
        #expect(Array(solution.observation(at: depth)) == RubikCube().observation)
    }

    @Test("A window past the end of a trajectory has no valid transitions there, yet keeps its terminal state for the goal loss")
    func masksSeparateTransitionsFromTerminals() throws {
        var rng = EnvRNG(seed: 9)
        let solution = TrajectoryGenerator.cubeSolution(depth: 3, using: &rng)
        let batch = try #require(PhaseOneBatch.sample(from: [solution], batchSize: 64, horizon: 8, using: &rng))
        let length = RubikCube.spec.observationLength
        for row in 0 ..< 64 {
            let valid = (0 ..< 8).map { batch.validTransition[row * 8 + $0] }
            let steps = valid.count { $0 == 1 }
            #expect((1 ... 3).contains(steps))
            #expect(valid == [UInt8](repeating: 1, count: steps) + [UInt8](repeating: 0, count: 8 - steps))
            #expect(batch.validTerminal[row] == 1)
            #expect(batch.terminalIndex[row] == Int32(steps))
            #expect((0 ..< 3).map { batch.validMacro[row * 3 + $0] } == [2, 3, 4].map { $0 <= steps ? 1 : 0 })
            let terminal = (row * 9 + steps) * length
            #expect(Array(batch.tokens[terminal ..< terminal + length]) == RubikCube().observation)
            let padded = (row * 9 + 8) * length
            #expect(Array(batch.tokens[padded ..< padded + length]) == RubikCube().observation)
            #expect((0 ... 8).map { batch.winnerToMove[row * 9 + $0] } == (0 ... 8).map { $0 <= steps ? 1 : 0 })
        }
    }

    @Test("A long undecided game gives full windows with no terminal and no winner marks")
    func undecidedGamesHaveNoTerminal() throws {
        var rng = EnvRNG(seed: 5)
        let game = TrajectoryGenerator.play(from: Chess(), maxSteps: 40, tacticalProbability: 0.5, using: &rng)
        try #require(game.outcome == .ongoing)
        #expect(game.winnerToMove(at: 0) == nil)
        let batch = try #require(PhaseOneBatch.sample(from: [game], batchSize: 32, horizon: 8, using: &rng))
        #expect(batch.validTerminal.allSatisfy { $0 == 0 })
        #expect(batch.terminalIndex.allSatisfy { $0 == -1 })
        #expect(batch.winnerToMove.allSatisfy { $0 == 0 })
        #expect(batch.loserToMove.allSatisfy { $0 == 0 })
        #expect(batch.validTransition.contains(1))
        #expect(batch.turnChanged.enumerated().allSatisfy { $0.element == batch.validTransition[$0.offset] })
    }

    @Test("Winner and loser marks never overlap and mark only states inside the game")
    func winnerAndLoserMarksAreDisjoint() throws {
        var rng = EnvRNG(seed: 13)
        let games = (0 ..< 30).map { _ in
            TrajectoryGenerator.play(from: Checkers(), maxSteps: 300, tacticalProbability: 0.5, using: &rng)
        }
        let batch = try #require(PhaseOneBatch.sample(from: games, batchSize: 256, horizon: 8, using: &rng))
        #expect(zip(batch.winnerToMove, batch.loserToMove).allSatisfy { $0 + $1 <= 1 })
        for row in 0 ..< 256 where batch.validTerminal[row] == 1 {
            let terminal = Int(batch.terminalIndex[row])
            #expect(batch.loserToMove[row * 9 + terminal] == 1)
            #expect((terminal + 1 ..< 9).allSatisfy { batch.winnerToMove[row * 9 + $0] + batch.loserToMove[row * 9 + $0] == 0 })
        }
        #expect(batch.validTerminal.contains(1))
    }

    @Test("Sampling refuses an empty set, a zero batch and trajectories of different environments")
    func samplingRejectsBadInput() {
        var rng = EnvRNG(seed: 1)
        let cube = TrajectoryGenerator.cubeSolution(depth: 2, using: &rng)
        let chess = TrajectoryGenerator.play(from: Chess(), maxSteps: 4, tacticalProbability: 0, using: &rng)
        #expect(PhaseOneBatch.sample(from: [], batchSize: 4, horizon: 8, using: &rng) == nil)
        #expect(PhaseOneBatch.sample(from: [cube], batchSize: 0, horizon: 8, using: &rng) == nil)
        #expect(PhaseOneBatch.sample(from: [cube, chess], batchSize: 4, horizon: 8, using: &rng) == nil)
        #expect(PhaseOneBatch.sample(from: [cube], batchSize: 4, horizon: 1, using: &rng)?.validMacro.allSatisfy { $0 == 0 } == true)
    }
}

@Suite("Phase one schedules and model configuration")
struct PhaseOneScheduleTests {
    @Test("Target momentum rises from 0.99 to 0.999 along a cosine and stays there")
    func momentumFollowsCosine() {
        #expect(abs(PhaseOneSchedule.targetMomentum(step: 0, totalSteps: 100) - 0.99) < 1e-12)
        #expect(abs(PhaseOneSchedule.targetMomentum(step: 50, totalSteps: 100) - 0.9945) < 1e-12)
        #expect(abs(PhaseOneSchedule.targetMomentum(step: 100, totalSteps: 100) - 0.999) < 1e-12)
        #expect(abs(PhaseOneSchedule.targetMomentum(step: 500, totalSteps: 100) - 0.999) < 1e-12)
        #expect(PhaseOneSchedule.targetMomentum(step: 3, totalSteps: 0) == 0.999)
    }

    @Test("The rollout horizon warms up through one, four and eight steps")
    func rolloutHorizonWarmsUp() {
        #expect([0, 33, 34, 66, 67, 100, 200].map { PhaseOneSchedule.rolloutHorizon(step: $0, totalSteps: 100) } == [1, 1, 4, 4, 8, 8, 8])
    }

    @Test("Rollout weights sum to one at every horizon, so the loss scale does not jump when the horizon grows", arguments: [1, 4, 8])
    func rolloutWeightsAreNormalized(horizon: Int) {
        let weights = PhaseOneSchedule.rolloutWeights(horizon: horizon, discount: 0.9)
        #expect(weights.count == horizon)
        #expect(abs(weights.reduce(0, +) - 1) < 1e-12)
        #expect(zip(weights, weights.dropFirst()).allSatisfy { abs($1 / $0 - 0.9) < 1e-12 })
        #expect(PhaseOneSchedule.rolloutWeights(horizon: 0, discount: 0.9).isEmpty)
    }

    @Test("A model configuration takes its sizes from the environment and rejects inconsistent dimensions")
    func configurationFollowsTheEnvironment() throws {
        var config = SolverModelConfig(spec: Chess.spec)
        #expect(config.vocabSize == 37)
        #expect(config.observationLength == 71)
        #expect(config.actionCount == 4672)
        #expect(config.isTwoPlayer)
        try config.validate()
        config.latentDimensions = 250
        #expect(throws: SolverConfigError.self) { try config.validate() }
        config.latentDimensions = 256
        config.operatorDimensions = 256
        #expect(throws: SolverConfigError.self) { try config.validate() }
        config.operatorDimensions = 64
        config.rolloutHorizon = 3
        #expect(throws: SolverConfigError.self) { try config.validate() }
        #expect(SolverModelConfig(spec: RubikCube.spec).goalLength == 48)
    }
}
