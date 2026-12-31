import BasaltCore
import Foundation
import MLX
import MLXNN

public struct JEPAVisualFrame: Sendable, Codable, Equatable {
    public let pixels: [Float]
    public let shape: [Int]

    public init(pixels: [Float], shape: [Int]) throws(BasaltError) {
        try Self.validate(pixels: pixels, shape: shape)
        self.pixels = pixels
        self.shape = shape
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let decodedPixels = try container.decode([Float].self, forKey: .pixels)
        let decodedShape = try container.decode([Int].self, forKey: .shape)
        try Self.validate(pixels: decodedPixels, shape: decodedShape)
        self.pixels = decodedPixels
        self.shape = decodedShape
    }

    func toMLXArray() -> MLXArray {
        MLXArray(pixels, shape)
    }

    private static func validate(pixels: [Float], shape: [Int]) throws(BasaltError) {
        guard (shape.count == 4 || shape.count == 5), shape[0] == 1 else {
            throw .invalidRequestStructure(details: "lajepa_runner: frame shape must be 4D [1, H, W, C] or 5D [1, T, H, W, C], got \(shape)")
        }
        var elementCount = 1
        for dim in shape {
            guard dim > 0 else {
                throw .invalidRequestStructure(details: "lajepa_runner: frame dimensions must be strictly positive, got \(shape)")
            }
            let (next, overflow) = elementCount.multipliedReportingOverflow(by: dim)
            guard !overflow else {
                throw .invalidRequestStructure(details: "lajepa_runner: frame element count overflows Int")
            }
            elementCount = next
        }
        guard pixels.count == elementCount else {
            throw .invalidRequestStructure(details: "lajepa_runner: frame pixel count \(pixels.count) does not match shape \(shape) (\(elementCount))")
        }
        for value in pixels where !value.isFinite {
            throw .nonFiniteLogits
        }
    }
}

public struct JEPAEnvironmentObservation: Sendable, Codable, Equatable {
    public let currentFrame: JEPAVisualFrame
    public let goalFrame: JEPAVisualFrame
    public let goalDistance: Double
    public let reward: Double
    public let isTerminal: Bool
    public let isSuccess: Bool
    public var textGoal: [Float]?
    public var simReadyGoal: JEPASimReadyGoalMetadata?

    public init(
        currentFrame: JEPAVisualFrame,
        goalFrame: JEPAVisualFrame,
        goalDistance: Double,
        reward: Double = 0.0,
        isTerminal: Bool = false,
        isSuccess: Bool = false
    ) {
        self.currentFrame = currentFrame
        self.goalFrame = goalFrame
        self.goalDistance = goalDistance
        self.reward = reward
        self.isTerminal = isTerminal
        self.isSuccess = isSuccess
        self.textGoal = nil
        self.simReadyGoal = nil
    }

    public func withContext(
        textGoal: [Float]? = nil,
        simReadyGoal: JEPASimReadyGoalMetadata? = nil
    ) -> Self {
        var copy = self
        copy.textGoal = textGoal
        copy.simReadyGoal = simReadyGoal
        return copy
    }

    public func validated(expectedTextDim: Int?) throws(BasaltError) -> Self {
        guard goalDistance.isFinite, goalDistance >= 0.0, reward.isFinite else {
            throw .nonFiniteLogits
        }
        if let textGoal {
            if let expectedTextDim, textGoal.count != expectedTextDim {
                throw .invalidRequestStructure(details: "lajepa_runner: textGoal length \(textGoal.count) does not match expected \(expectedTextDim)")
            }
            for value in textGoal where !value.isFinite {
                throw .nonFiniteLogits
            }
        }
        if let simReadyGoal { _ = try simReadyGoal.validated() }
        return self
    }
}

public protocol JEPAInteractiveEnvironment: Sendable {
    func reset(task: JEPAEpisodeTaskSpec) async throws -> JEPAEnvironmentObservation
    func step(action: [Float]) async throws -> JEPAEnvironmentObservation
    func close() async
}

public struct VisualLAJEPARunnerConfig: Sendable, Codable, Equatable {
    public var planner: LAJEPAMPCPlanner = LAJEPAMPCPlanner()
    public var budget: JEPAEpisodeBudget = JEPAEpisodeBudget()
    public var collapseThresholds: JEPACollapseThresholds = JEPACollapseThresholds()
    public var policyMode: JEPAEpisodePolicyMode = .mpcPlanner
    public var constantAction: [Float]? = nil
    public var stopOnCollapse: Bool = false

    public init(_ configure: (inout Self) -> Void = { _ in }) { configure(&self) }

    public func validated(actionDim: Int) throws(BasaltError) -> Self {
        guard actionDim > 0 else {
            throw .invalidRequestStructure(details: "lajepa_runner: actionDim must be positive")
        }
        let validPlanner = try planner.validated()
        let validBudget = try budget.validated()
        _ = try collapseThresholds.validated()
        guard validPlanner.iterations <= validBudget.maxPlannerIterationsPerStep else {
            throw .invalidRequestStructure(
                details: "lajepa_runner: planner.iterations (\(validPlanner.iterations)) exceeds maxPlannerIterationsPerStep (\(validBudget.maxPlannerIterationsPerStep))"
            )
        }
        if policyMode == .constantAction, let constant = constantAction {
            guard constant.count == actionDim else {
                throw .invalidRequestStructure(details: "lajepa_runner: constantAction length \(constant.count) does not match actionDim \(actionDim)")
            }
            for value in constant where !value.isFinite { throw .nonFiniteLogits }
        }
        return self
    }
}

public actor VisualLAJEPARunnerActor {
    private let agent: VisualLAJEPAGameAgent
    private var runEpoch: UInt64 = 0
    private var closed: Bool = false

    public init(agent: sending VisualLAJEPAGameAgent) {
        self.agent = agent
    }

    public init(config: VisualLAJEPAConfig, seed: UInt64? = nil) throws(BasaltError) {
        self.agent = try Self.buildAgent(config: config, seed: seed)
    }

    public var agentConfig: VisualLAJEPAConfig { agent.config }
    public var activeEpoch: UInt64 { runEpoch }
    public var isClosed: Bool { closed }

    public func close() {
        closed = true
        runEpoch &+= 1
        Memory.clearCache()
    }

    public func evaluateEpisode(
        environment: any JEPAInteractiveEnvironment,
        task: JEPAEpisodeTaskSpec,
        config: VisualLAJEPARunnerConfig = VisualLAJEPARunnerConfig()
    ) async throws -> JEPAEpisodeSummary {
        let validTask = try task.validated()
        let validConfig = try config.validated(actionDim: agent.config.actionDim)
        try ensureOpen()
        runEpoch &+= 1
        let epoch = runEpoch
        defer {
            await withTaskCancellationShield { await environment.close() }
            Memory.clearCache()
        }
        return try await runSingleEpisode(
            environment: environment,
            task: validTask,
            config: validConfig,
            maxStepsAllowed: validConfig.budget.maxStepsPerEpisode,
            epoch: epoch
        )
    }

    public func evaluateHeldOutSuite(
        suiteID: String,
        environment: any JEPAInteractiveEnvironment,
        tasks: [JEPAEpisodeTaskSpec],
        config: VisualLAJEPARunnerConfig = VisualLAJEPARunnerConfig()
    ) async throws -> JEPAHeldOutSuiteReport {
        let validTasks = try Self.validateSuiteInputs(suiteID: suiteID, tasks: tasks)
        let validConfig = try config.validated(actionDim: agent.config.actionDim)
        try ensureOpen()
        runEpoch &+= 1
        let epoch = runEpoch
        defer {
            await withTaskCancellationShield { await environment.close() }
            Memory.clearCache()
        }
        var remainingSteps = validConfig.budget.maxTotalSteps
        var summaries: [JEPAEpisodeSummary] = []
        summaries.reserveCapacity(validTasks.count)
        for task in validTasks {
            try Task.checkCancellation()
            try ensureEpoch(epoch)
            guard remainingSteps > 0 else { break }
            let cap = Swift.min(validConfig.budget.maxStepsPerEpisode, remainingSteps)
            let summary = try await runSingleEpisode(
                environment: environment,
                task: task,
                config: validConfig,
                maxStepsAllowed: cap,
                epoch: epoch
            )
            remainingSteps -= summary.stepsExecuted
            summaries.append(summary)
        }
        return try JEPAEpisodeEvaluator.aggregateSuite(
            suiteID: suiteID,
            policyMode: validConfig.policyMode,
            episodes: summaries,
            requestedEpisodeCount: validTasks.count,
            thresholds: validConfig.collapseThresholds
        )
    }
}

extension VisualLAJEPARunnerActor {
    private static func buildAgent(
        config: VisualLAJEPAConfig,
        seed: UInt64?
    ) throws(BasaltError) -> sending VisualLAJEPAGameAgent {
        let built: VisualLAJEPAGameAgent
        if let seed {
            let outcome: Result<VisualLAJEPAGameAgent, BasaltError> = withRandomState(MLXRandom.RandomState(seed: seed)) {
                do throws(BasaltError) { return .success(try VisualLAJEPAGameAgent(config: config)) } catch { return .failure(error) }
            }
            switch outcome {
            case .success(let value): built = value
            case .failure(let error): throw error
            }
        } else {
            built = try VisualLAJEPAGameAgent(config: config)
        }
        MLX.eval(built)
        return built
    }

    private func ensureOpen() throws(BasaltError) {
        guard !closed else { throw .modelNotLoaded }
    }

    private func ensureEpoch(_ epoch: UInt64) throws(BasaltError) {
        guard !closed, epoch == runEpoch else { throw .cancelled }
    }

    private static func validateSuiteInputs(
        suiteID: String,
        tasks: [JEPAEpisodeTaskSpec]
    ) throws(BasaltError) -> [JEPAEpisodeTaskSpec] {
        guard !suiteID.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw .invalidRequestStructure(details: "lajepa_runner: suiteID must be non-empty")
        }
        guard !tasks.isEmpty else {
            throw .invalidRequestStructure(details: "lajepa_runner: held-out task list must not be empty")
        }
        var seen: Set<String> = []
        var validated: [JEPAEpisodeTaskSpec] = []
        validated.reserveCapacity(tasks.count)
        for task in tasks {
            let valid = try task.validated()
            guard seen.insert(valid.episodeID).inserted else {
                throw .invalidRequestStructure(details: "lajepa_runner: duplicate episodeID '\(valid.episodeID)'")
            }
            validated.append(valid)
        }
        return validated
    }

    private func runSingleEpisode(
        environment: any JEPAInteractiveEnvironment, task: JEPAEpisodeTaskSpec,
        config: VisualLAJEPARunnerConfig, maxStepsAllowed: Int, epoch: UInt64
    ) async throws -> JEPAEpisodeSummary {
        try Task.checkCancellation()
        let rawInitial = try await environment.reset(task: task)
        let initialObs = try rawInitial.validated(expectedTextDim: agent.config.textDim)
        try ensureEpoch(epoch)
        try Task.checkCancellation()
        let effectiveTask = resolveTaskGoal(task: task, observation: initialObs)
        if let immediate = immediateTermination(observation: initialObs, threshold: config.budget.successDistanceThreshold) {
            let trace = JEPAEpisodeRolloutTrace(
                task: effectiveTask, policyMode: config.policyMode,
                initialGoalDistance: initialObs.goalDistance, steps: [], terminationReason: immediate
            )
            return try JEPAEpisodeEvaluator.summarizeEpisode(trace, thresholds: config.collapseThresholds)
        }
        let rollout = try await executeSteps(
            environment: environment, initialObs: initialObs, task: effectiveTask,
            config: config, maxStepsAllowed: maxStepsAllowed, epoch: epoch
        )
        let trace = JEPAEpisodeRolloutTrace(
            task: effectiveTask, policyMode: config.policyMode,
            initialGoalDistance: initialObs.goalDistance, steps: rollout.steps, terminationReason: rollout.reason
        )
        return try JEPAEpisodeEvaluator.summarizeEpisode(trace, thresholds: config.collapseThresholds)
    }

    private func executeSteps(
        environment: any JEPAInteractiveEnvironment, initialObs: JEPAEnvironmentObservation,
        task: JEPAEpisodeTaskSpec, config: VisualLAJEPARunnerConfig, maxStepsAllowed: Int, epoch: UInt64
    ) async throws -> (steps: [JEPAEpisodeStepRecord], reason: JEPAEpisodeTerminationReason) {
        var currentObs = initialObs
        var records: [JEPAEpisodeStepRecord] = [], actions: [[Double]] = []
        records.reserveCapacity(maxStepsAllowed); actions.reserveCapacity(maxStepsAllowed)
        var reason: JEPAEpisodeTerminationReason = maxStepsAllowed < config.budget.maxStepsPerEpisode
            ? .totalBudgetExhausted : .stepBudgetExhausted
        for stepIndex in 0 ..< maxStepsAllowed {
            try Task.checkCancellation(); try ensureEpoch(epoch)
            let chosen = try selectAction(observation: currentObs, stepIndex: stepIndex, taskSeed: task.seed, config: config)
            let rawNext = try await environment.step(action: chosen.values)
            let nextObs = try rawNext.validated(expectedTextDim: agent.config.textDim)
            try ensureEpoch(epoch); try Task.checkCancellation()
            let reachedGoal = nextObs.isSuccess || nextObs.goalDistance <= config.budget.successDistanceThreshold
            let actionDouble = chosen.values.map(Double.init)
            let outcome = JEPAEpisodeStepOutcome(
                goalDistanceBefore: currentObs.goalDistance, goalDistanceAfter: nextObs.goalDistance,
                reward: nextObs.reward, isTerminal: nextObs.isTerminal, isSuccess: reachedGoal
            )
            records.append(JEPAEpisodeStepRecord(
                stepIndex: stepIndex, action: actionDouble, plannedEnergy: Double(chosen.plannedEnergy),
                plannerIterations: chosen.iterations, outcome: outcome
            ))
            actions.append(actionDouble); currentObs = nextObs
            if reachedGoal { reason = .goalReached; break }
            if nextObs.isTerminal { reason = .environmentTerminal; break }
            if config.stopOnCollapse,
               try JEPAEpisodeEvaluator.evaluatePolicyHealth(actions: actions, thresholds: config.collapseThresholds).isCollapsed {
                reason = .policyCollapsed; break
            }
        }
        return (records, reason)
    }

    private func immediateTermination(
        observation: JEPAEnvironmentObservation,
        threshold: Double
    ) -> JEPAEpisodeTerminationReason? {
        if observation.isSuccess || observation.goalDistance <= threshold { return .goalReached }
        return observation.isTerminal ? .environmentTerminal : nil
    }

    private func resolveTaskGoal(
        task: JEPAEpisodeTaskSpec,
        observation: JEPAEnvironmentObservation
    ) -> JEPAEpisodeTaskSpec {
        guard task.simReadyGoal == nil, let goal = observation.simReadyGoal else { return task }
        return JEPAEpisodeTaskSpec(
            episodeID: task.episodeID, taskName: task.taskName, seed: task.seed,
            split: task.split, sourceAssetID: task.sourceAssetID ?? goal.assetID, simReadyGoal: goal
        )
    }
}

extension VisualLAJEPARunnerActor {
    private struct ChosenAction {
        let values: [Float]
        let plannedEnergy: Float
        let iterations: Int
    }

    private func selectAction(
        observation: JEPAEnvironmentObservation,
        stepIndex: Int,
        taskSeed: UInt64,
        config: VisualLAJEPARunnerConfig
    ) throws(BasaltError) -> ChosenAction {
        let stepSeed = taskSeed &+ UInt64(stepIndex) &* 0x9E37_79B9_7F4A_7C15
        switch config.policyMode {
        case .mpcPlanner:
            let textTensor = observation.textGoal.map { MLXArray($0, [1, $0.count]) }
            let plan = try agent.planAction(
                currentFrame: observation.currentFrame.toMLXArray(),
                goalFrame: observation.goalFrame.toMLXArray(),
                textGoal: textTensor,
                planner: config.planner,
                seed: stepSeed
            )
            MLX.eval(plan.firstAction)
            let values = plan.firstAction.asType(.float32).asArray(Float.self)
            try validateActionVector(values, energy: plan.energy)
            return ChosenAction(values: values, plannedEnergy: plan.energy, iterations: plan.iterationsExecuted)
        case .randomBaseline:
            let values = sampleRandomAction(stepSeed: stepSeed, planner: config.planner)
            let energy = try evaluateActionEnergy(observation: observation, action: values, planner: config.planner)
            return ChosenAction(values: values, plannedEnergy: energy, iterations: 0)
        case .constantAction:
            let values = config.constantAction ?? Array(repeating: Float(0.0), count: agent.config.actionDim)
            let energy = try evaluateActionEnergy(observation: observation, action: values, planner: config.planner)
            return ChosenAction(values: values, plannedEnergy: energy, iterations: 0)
        }
    }

    private func sampleRandomAction(stepSeed: UInt64, planner: LAJEPAMPCPlanner) -> [Float] {
        var rng = SplitMix64(seed: stepSeed ^ 0x517C_C1B7_2722_0A95)
        let dim = agent.config.actionDim
        var values: [Float] = []
        values.reserveCapacity(dim)
        switch planner.actionMode {
        case .continuous:
            for _ in 0 ..< dim {
                let unit = Float(rng.next() & 0x00FF_FFFF) / Float(0x0100_0000)
                values.append((unit * 2.0 - 1.0) * planner.actionBound)
            }
            return values
        case .discrete:
            var sum: Float = 0.0
            for _ in 0 ..< dim {
                let weight = Float(rng.next() & 0x00FF_FFFF) / Float(0x0100_0000) + 1e-4
                values.append(weight)
                sum += weight
            }
            return values.map { $0 / sum }
        }
    }

    private func evaluateActionEnergy(
        observation: JEPAEnvironmentObservation,
        action: [Float],
        planner: LAJEPAMPCPlanner
    ) throws(BasaltError) -> Float {
        let zCurr = try agent.encodeFrame(observation.currentFrame.toMLXArray())
        let zGoal = try agent.encodeFrame(observation.goalFrame.toMLXArray())
        let textTensor = observation.textGoal.map { MLXArray($0, [1, $0.count]) }
        let zPred = try agent.worldPredictor(stateLatent: zCurr, action: MLXArray(action, [1, action.count]), textGoal: textTensor)
        let energyTensor = try planner.energy(predicted: zPred, goal: zGoal)
        MLX.eval(energyTensor)
        guard let energy = energyTensor.asType(.float32).asArray(Float.self).first, energy.isFinite else {
            throw .nonFiniteLogits
        }
        return energy
    }

    private func validateActionVector(_ values: [Float], energy: Float) throws(BasaltError) {
        guard values.count == agent.config.actionDim else {
            throw .invalidRequestStructure(details: "lajepa_runner: planned action width \(values.count) != actionDim \(agent.config.actionDim)")
        }
        guard energy.isFinite else { throw .nonFiniteLogits }
        for value in values where !value.isFinite { throw .nonFiniteLogits }
    }
}
