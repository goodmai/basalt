import Foundation
import MLX
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("W55VisualLAJEPARunnerTests", .serialized)
struct W55VisualLAJEPARunnerTests {
    @Test("SimReady 3D goal metadata extraction respects upAxis, validates physics bounds, and enforces held-out split isolation")
    func simReadyGoalMetadataAndSplitIsolation() throws {
        let manifestY = Self.makeSimReadyManifest(assetID: "mug_heldout_y", upAxis: .y)
        let goalY = try JEPASimReadyGoalMetadata.from(manifest: manifestY, targetPrimPath: "/World/Mug", goalToleranceMeters: 0.12)
        #expect(goalY.assetID == "mug_heldout_y")
        #expect(goalY.targetPrimPath == "/World/Mug")
        #expect(goalY.semanticClass == "ceramic_mug")
        #expect(goalY.jointCount == 1)
        #expect(Swift.abs(goalY.targetCenterMeters.x - 0.30) < 1e-9)
        #expect(Swift.abs(goalY.targetCenterMeters.y - (-0.50)) < 1e-9)
        #expect(Swift.abs(goalY.targetCenterMeters.z - 0.40) < 1e-9)
        #expect(goalY.isPositionWithinGoal(WorldVec3(x: 0.35, y: -0.50, z: 0.40)))
        #expect(!goalY.isPositionWithinGoal(WorldVec3(x: 0.90, y: -0.50, z: 0.40)))

        let manifestZ = Self.makeSimReadyManifest(assetID: "mug_heldout_z", upAxis: .z)
        let goalZ = try JEPASimReadyGoalMetadata.from(manifest: manifestZ, goalToleranceMeters: 0.08)
        #expect(Swift.abs(goalZ.targetCenterMeters.y - 0.40) < 1e-9)
        #expect(Swift.abs(goalZ.targetCenterMeters.z - 0.50) < 1e-9)

        let taskA = JEPAEpisodeTaskSpec(episodeID: "ep_held_1", taskName: "reach_mug", seed: 101, simReadyGoal: goalY)
        let taskB = JEPAEpisodeTaskSpec(episodeID: "ep_held_2", taskName: "reach_mug_z", seed: 102, simReadyGoal: goalZ)
        #expect(JEPAEpisodeEvaluator.checkSplitIsolation(trainingEpisodeIDs: ["ep_train_1"], trainingAssetIDs: ["mug_train"], heldOutTasks: [taskA, taskB]))
        #expect(!JEPAEpisodeEvaluator.checkSplitIsolation(trainingEpisodeIDs: ["ep_held_1"], trainingAssetIDs: ["mug_train"], heldOutTasks: [taskA]))
        #expect(!JEPAEpisodeEvaluator.checkSplitIsolation(trainingEpisodeIDs: ["ep_train_1"], trainingAssetIDs: ["mug_heldout_y"], heldOutTasks: [taskA]))

        #expect(throws: BasaltError.self) {
            _ = try JEPASimReadyGoalMetadata.from(manifest: manifestY, targetPrimPath: "/World/Missing")
        }
        #expect(throws: BasaltError.self) {
            _ = try JEPASimReadyGoalMetadata(
                assetID: "mug", targetPrimPath: "/World/Mug",
                targetCenterMeters: WorldVec3(x: 0, y: 0, z: 0),
                targetExtentsMeters: WorldVec3(x: 0, y: 1, z: 1),
                goalToleranceMeters: 0.1
            ).validated()
        }
    }

    @Test("Collapse detector catches constant-action loops, dimensional collapse, ragged vectors, and NaN while passing healthy trajectories")
    func collapseDetectorDiagnosticsAndFailClosedGuards() throws {
        let constantActions = Array(repeating: [0.25, -0.5, 0.1, 0.0], count: 6)
        let constantHealth = try JEPAEpisodeEvaluator.evaluatePolicyHealth(actions: constantActions)
        #expect(constantHealth.isCollapsed)
        #expect(constantHealth.reasons.contains(.lowActionVariance))
        #expect(constantHealth.reasons.contains(.deadActionDimensions))
        #expect(constantHealth.reasons.contains(.zeroEntropyPolicyLoop))
        #expect(constantHealth.uniqueActionBucketCount == 1)
        #expect(constantHealth.actionEntropyNats < 1e-9)

        let partialCollapse: [[Double]] = [
            [0.8, 0.0, 0.0, 0.0, 0.0], [-0.7, 0.0, 0.0, 0.0, 0.0],
            [0.5, 0.0, 0.0, 0.0, 0.0], [-0.3, 0.0, 0.0, 0.0, 0.0],
        ]
        let partialHealth = try JEPAEpisodeEvaluator.evaluatePolicyHealth(actions: partialCollapse)
        #expect(partialHealth.isCollapsed)
        #expect(partialHealth.reasons.contains(.deadActionDimensions))
        #expect(partialHealth.activeDimensionCount == 1)

        let nanHealth = try JEPAEpisodeEvaluator.evaluatePolicyHealth(actions: [[0.1, .nan], [0.2, 0.3], [0.4, 0.5]])
        #expect(nanHealth.isCollapsed)
        #expect(nanHealth.reasons == [.nonFiniteActionValues])

        let raggedHealth = try JEPAEpisodeEvaluator.evaluatePolicyHealth(actions: [[0.1, 0.2], [0.3]])
        #expect(raggedHealth.isCollapsed)
        #expect(raggedHealth.reasons == [.raggedActionDimensions])

        let healthyActions: [[Double]] = [
            [-0.90, 0.80, -0.60, 0.40], [-0.70, 0.55, -0.42, 0.25],
            [-0.45, 0.32, -0.20, 0.14], [-0.18, 0.12, -0.08, 0.05],
        ]
        let healthyReport = try JEPAEpisodeEvaluator.evaluatePolicyHealth(actions: healthyActions)
        #expect(!healthyReport.isCollapsed)
        #expect(healthyReport.reasons.isEmpty)
        #expect(healthyReport.activeDimensionCount == 4)
        #expect(healthyReport.uniqueActionBucketCount == 4)
        #expect(healthyReport.actionEntropyNats > 1.0)
    }

    @Test("VisualLAJEPARunnerActor MPC planner beats random baseline on held-out visual SimReady episodes and encodes clean JSON report")
    func mpcPlannerBeatsRandomBaselineOnHeldOutSuite() async throws {
        let tasks = Self.makeHeldOutTasks()
        let plannerEnv = SimReadyVisualReachingEnvironment(episodes: Self.makeEpisodeConfigs())
        let randomEnv = SimReadyVisualReachingEnvironment(episodes: Self.makeEpisodeConfigs())
        let plannerRunner = try CalibratedLAJEPAFixture.makeRunner()
        let randomRunner = try CalibratedLAJEPAFixture.makeRunner()

        let plannerConfig = VisualLAJEPARunnerConfig {
            $0.planner = Self.makeFastMPCPlanner()
            $0.budget = JEPAEpisodeBudget {
                $0.maxStepsPerEpisode = 14
                $0.maxTotalSteps = 128
                $0.maxPlannerIterationsPerStep = 8
                $0.successDistanceThreshold = 0.20
            }
            $0.policyMode = .mpcPlanner
        }
        var randomConfig = plannerConfig
        randomConfig.policyMode = .randomBaseline

        let plannerReport = try await plannerRunner.evaluateHeldOutSuite(
            suiteID: "held_out_simready_v1", environment: plannerEnv, tasks: tasks, config: plannerConfig
        )
        let randomReport = try await randomRunner.evaluateHeldOutSuite(
            suiteID: "held_out_simready_v1", environment: randomEnv, tasks: tasks, config: randomConfig
        )

        #expect(plannerReport.episodeCount == tasks.count)
        #expect(randomReport.episodeCount == tasks.count)
        #expect(plannerReport.meanGoalDistanceReduction > randomReport.meanGoalDistanceReduction + 0.5)
        #expect(plannerReport.meanFinalGoalDistance < randomReport.meanFinalGoalDistance)
        #expect(plannerReport.meanReturn > randomReport.meanReturn)
        #expect(plannerReport.successRate > randomReport.successRate)
        #expect(plannerReport.successRate >= 0.75)
        #expect(!plannerReport.aggregatePolicyHealth.isCollapsed)
        #expect(plannerReport.episodes.allSatisfy { !$0.policyHealth.isCollapsed })
        #expect(plannerReport.episodes.allSatisfy { $0.simReadyGoal != nil })

        let plannerCloses = await plannerEnv.closeCount
        let randomCloses = await randomEnv.closeCount
        #expect(plannerCloses == 1)
        #expect(randomCloses == 1)

        let jsonData = try plannerReport.encodedJSON(prettyPrinted: true)
        let decoded = try JSONDecoder().decode(JEPAHeldOutSuiteReport.self, from: jsonData)
        #expect(decoded == plannerReport)
    }
}

extension W55VisualLAJEPARunnerTests {
    @Test("Constant-action policy triggers runner collapse detection and early stopOnCollapse termination")
    func constantActionPolicyTriggersCollapseDetection() async throws {
        let task = try #require(Self.makeHeldOutTasks().first)
        let runner = try CalibratedLAJEPAFixture.makeRunner()
        let earlyEnv = SimReadyVisualReachingEnvironment(episodes: Self.makeEpisodeConfigs())
        let earlyConfig = VisualLAJEPARunnerConfig {
            $0.planner = Self.makeFastMPCPlanner()
            $0.budget = JEPAEpisodeBudget { $0.maxStepsPerEpisode = 10; $0.maxTotalSteps = 40; $0.successDistanceThreshold = 0.05 }
            $0.policyMode = .constantAction
            $0.constantAction = [0.1, -0.1, 0.0, 0.0]
            $0.stopOnCollapse = true
        }
        let earlySummary = try await runner.evaluateEpisode(environment: earlyEnv, task: task, config: earlyConfig)
        #expect(earlySummary.terminationReason == .policyCollapsed)
        #expect(earlySummary.stepsExecuted == 3)
        #expect(earlySummary.policyHealth.isCollapsed)
        #expect(earlySummary.policyHealth.reasons.contains(.lowActionVariance))
        #expect(earlySummary.policyHealth.reasons.contains(.zeroEntropyPolicyLoop))

        let fullEnv = SimReadyVisualReachingEnvironment(episodes: Self.makeEpisodeConfigs())
        var fullConfig = earlyConfig
        fullConfig.stopOnCollapse = false
        let suiteReport = try await runner.evaluateHeldOutSuite(
            suiteID: "collapse_probe", environment: fullEnv, tasks: [task], config: fullConfig
        )
        #expect(suiteReport.collapsedEpisodeCount == 1)
        #expect(suiteReport.collapseRate == 1.0)
        #expect(suiteReport.aggregatePolicyHealth.isCollapsed)
        #expect(suiteReport.episodes[0].terminationReason == .stepBudgetExhausted)
    }

    @Test("Bounded rollout budgets cap total steps across held-out episodes and reject invalid runner configurations or closed actors")
    func boundedBudgetsAndValidationGuards() async throws {
        let tasks = Self.makeHeldOutTasks()
        let env = SimReadyVisualReachingEnvironment(episodes: Self.makeEpisodeConfigs())
        let runner = try CalibratedLAJEPAFixture.makeRunner()
        let tightConfig = VisualLAJEPARunnerConfig {
            $0.planner = Self.makeFastMPCPlanner()
            $0.budget = JEPAEpisodeBudget {
                $0.maxStepsPerEpisode = 4
                $0.maxTotalSteps = 6
                $0.maxPlannerIterationsPerStep = 8
                $0.successDistanceThreshold = 0.01
            }
            $0.policyMode = .randomBaseline
        }
        let report = try await runner.evaluateHeldOutSuite(suiteID: "tight_budget", environment: env, tasks: tasks, config: tightConfig)
        #expect(report.totalStepsExecuted == 6)
        #expect(report.episodeCount == 2)
        #expect(report.requestedEpisodeCount == tasks.count)
        #expect(report.budgetExhausted)
        #expect(report.episodes[1].terminationReason == .totalBudgetExhausted)

        let badConfig = VisualLAJEPARunnerConfig {
            $0.planner = LAJEPAMPCPlanner { $0.iterations = 12 }
            $0.budget = JEPAEpisodeBudget { $0.maxPlannerIterationsPerStep = 4 }
        }
        await #expect(throws: BasaltError.self) {
            _ = try await runner.evaluateEpisode(environment: env, task: tasks[0], config: badConfig)
        }
        await #expect(throws: BasaltError.self) {
            _ = try await runner.evaluateHeldOutSuite(suiteID: "dup", environment: env, tasks: [tasks[0], tasks[0]], config: tightConfig)
        }

        let seededRunner = try VisualLAJEPARunnerActor(config: CalibratedLAJEPAFixture.makeConfig(), seed: 5542)
        let seededConfig = await seededRunner.agentConfig
        #expect(seededConfig.actionDim == 4)

        await runner.close()
        let closedFlag = await runner.isClosed
        #expect(closedFlag)
        await #expect(throws: BasaltError.self) {
            _ = try await runner.evaluateEpisode(environment: env, task: tasks[0], config: tightConfig)
        }
    }

    @Test("Cooperative cancellation terminates episode cleanly and runs cancellation-shielded environment teardown")
    func cooperativeCancellationRunsShieldedTeardown() async throws {
        let task = try #require(Self.makeHeldOutTasks().first)
        let runner = try CalibratedLAJEPAFixture.makeRunner()
        let baseEnv = SimReadyVisualReachingEnvironment(episodes: Self.makeEpisodeConfigs())
        let gatedEnv = CancellableGateEnvironment(pauseAfterSteps: 1, backing: baseEnv)
        let config = VisualLAJEPARunnerConfig {
            $0.planner = Self.makeFastMPCPlanner()
            $0.budget = JEPAEpisodeBudget { $0.maxStepsPerEpisode = 12; $0.maxTotalSteps = 24; $0.successDistanceThreshold = 0.05 }
            $0.policyMode = .mpcPlanner
        }

        let episodeTask = Task {
            try await runner.evaluateEpisode(environment: gatedEnv, task: task, config: config)
        }
        await gatedEnv.waitUntilPaused()
        episodeTask.cancel()
        await gatedEnv.releasePause()

        await #expect(throws: CancellationError.self) {
            _ = try await episodeTask.value
        }
        let stats = await gatedEnv.snapshot()
        #expect(stats.closeCount == 1)
        #expect(stats.closeObservedUnshieldedCancel == false)
        #expect(stats.stepsExecuted == 1)

        let recoveryEnv = SimReadyVisualReachingEnvironment(episodes: Self.makeEpisodeConfigs())
        let recovery = try await runner.evaluateEpisode(environment: recoveryEnv, task: task, config: config)
        #expect(recovery.stepsExecuted > 0)
        #expect(recovery.goalDistanceReduction > 0.5)
    }
}

extension W55VisualLAJEPARunnerTests {
    private static func makeSimReadyManifest(assetID: String, upAxis: SimReadyUpAxis) -> SimReadySceneManifest {
        let material = SimReadyPhysicsMaterial(staticFriction: 0.65, dynamicFriction: 0.45, restitution: 0.15)
        let mug = SimReadyPrimNode(
            primPath: "/World/Mug", partIndex: 0, primitiveHint: .cylinder,
            sizeMeters: SIMD3<Double>(0.09, 0.11, 0.09), centerMeters: SIMD3<Double>(0.30, 0.40, 0.50)
        ).withPhysics(massKg: 0.35, material: material).withSemantics(semanticClass: "ceramic_mug", wikidataID: "Q81727")
        let joint = SimReadyJointSpec(
            id: "mug_handle", kind: .fixed, parentPrimPath: "/World/Mug",
            childPrimPath: "/World/Mug/Handle", axis: SIMD3<Double>(0, 1, 0)
        )
        return SimReadySceneManifest(
            assetID: assetID, upAxis: upAxis, metersPerUnit: 1.0,
            parts: [mug], joints: [joint], sourceFileBytes: ["asset.usda": 512]
        )
    }

    private static func makeFastMPCPlanner() -> LAJEPAMPCPlanner {
        LAJEPAMPCPlanner {
            $0.horizon = 3; $0.populationSize = 24; $0.eliteCount = 5; $0.iterations = 4
            $0.initialStd = 0.6; $0.minStd = 0.05; $0.actionBound = 1.0; $0.cosineEnergyWeight = 0.25
        }
    }

    private static func makeEpisodeConfigs() -> [String: EpisodeFixtureSpec] {
        let specs: [(String, [Float], [Float])] = [
            ("ep_hold_1", [1.0, -0.8, 0.6, -0.4], [-0.2, 0.4, -0.2, 0.2]),
            ("ep_hold_2", [-0.9, 0.7, -0.6, 0.5], [0.3, -0.3, 0.4, -0.3]),
            ("ep_hold_3", [0.8, 0.9, -0.5, -0.6], [-0.4, -0.2, 0.3, 0.4]),
            ("ep_hold_4", [-0.7, -0.8, 0.9, 0.4], [0.4, 0.3, -0.3, -0.2]),
        ]
        var table: [String: EpisodeFixtureSpec] = [:]
        for (index, item) in specs.enumerated() {
            let g = item.2
            let goalMeta = JEPASimReadyGoalMetadata(
                assetID: "simready_heldout_\(index + 1)",
                targetPrimPath: "/World/Target\(index + 1)",
                targetCenterMeters: WorldVec3(x: Double(g[0]), y: Double(g[1]), z: Double(g[2])),
                targetExtentsMeters: WorldVec3(x: 0.12, y: 0.12, z: 0.12),
                goalToleranceMeters: 0.20
            ).withPhysics(
                massKg: 0.5,
                material: SimReadyPhysicsMaterial(staticFriction: 0.6, dynamicFriction: 0.4, restitution: 0.1),
                jointCount: 1,
                semanticClass: "rigid_target"
            )
            table[item.0] = EpisodeFixtureSpec(
                episodeID: item.0, start: item.1, goal: g,
                textGoal: [Float(index + 1) * 0.1, -0.2, 0.3, 0.1], simReadyGoal: goalMeta
            )
        }
        return table
    }

    private static func makeHeldOutTasks() -> [JEPAEpisodeTaskSpec] {
        let configs = makeEpisodeConfigs()
        var tasks: [JEPAEpisodeTaskSpec] = []
        for (offset, key) in configs.keys.sorted().enumerated() {
            guard let spec = configs[key] else { continue }
            tasks.append(JEPAEpisodeTaskSpec(
                episodeID: spec.episodeID, taskName: "simready_visual_reach_\(offset + 1)",
                seed: UInt64(5500 + offset), split: "held_out",
                sourceAssetID: spec.simReadyGoal.assetID, simReadyGoal: spec.simReadyGoal
            ))
        }
        return tasks
    }
}

private struct EpisodeFixtureSpec: Sendable {
    let episodeID: String
    let start: [Float]
    let goal: [Float]
    let textGoal: [Float]
    let simReadyGoal: JEPASimReadyGoalMetadata
}

private actor SimReadyVisualReachingEnvironment: JEPAInteractiveEnvironment {
    private let episodes: [String: EpisodeFixtureSpec]
    private var currentSpec: EpisodeFixtureSpec?
    private var state: [Float] = [0, 0, 0, 0]
    private(set) var closeCount: Int = 0

    init(episodes: [String: EpisodeFixtureSpec]) { self.episodes = episodes }

    func reset(task: JEPAEpisodeTaskSpec) async throws -> JEPAEnvironmentObservation {
        guard let spec = episodes[task.episodeID] else {
            throw BasaltError.invalidRequestStructure(details: "unknown fixture episode \(task.episodeID)")
        }
        currentSpec = spec
        state = spec.start
        return try makeObservation(spec: spec, reward: 0.0)
    }

    func step(action: [Float]) async throws -> JEPAEnvironmentObservation {
        guard let spec = currentSpec else {
            throw BasaltError.invalidRequestStructure(details: "environment step called before reset")
        }
        let prevDistance = Self.euclideanDistance(state, spec.goal)
        for idx in 0 ..< 4 {
            let clamped = Swift.max(Float(-1.0), Swift.min(Float(1.0), action[idx]))
            state[idx] += Float(0.25) * clamped
        }
        let nextDistance = Self.euclideanDistance(state, spec.goal)
        return try makeObservation(spec: spec, reward: (prevDistance - nextDistance) - 0.02)
    }

    func close() async { closeCount += 1 }

    private func makeObservation(spec: EpisodeFixtureSpec, reward: Double) throws -> JEPAEnvironmentObservation {
        let distance = Self.euclideanDistance(state, spec.goal)
        let reached = distance <= spec.simReadyGoal.goalToleranceMeters
        return JEPAEnvironmentObservation(
            currentFrame: try CalibratedLAJEPAFixture.renderFrame(state: state),
            goalFrame: try CalibratedLAJEPAFixture.renderFrame(state: spec.goal),
            goalDistance: distance, reward: reward, isTerminal: reached, isSuccess: reached
        ).withContext(textGoal: spec.textGoal, simReadyGoal: spec.simReadyGoal)
    }

    private static func euclideanDistance(_ lhs: [Float], _ rhs: [Float]) -> Double {
        var sum = 0.0
        for idx in 0 ..< lhs.count {
            let d = Double(lhs[idx] - rhs[idx])
            sum += d * d
        }
        return Foundation.sqrt(sum)
    }
}

private actor CancellableGateEnvironment: JEPAInteractiveEnvironment {
    struct Snapshot: Sendable {
        let closeCount: Int
        let closeObservedUnshieldedCancel: Bool
        let stepsExecuted: Int
    }

    private let pauseAfterSteps: Int
    private let backing: SimReadyVisualReachingEnvironment
    private var stepsExecuted = 0
    private var paused = false
    private var released = false
    private var pauseWaiter: CheckedContinuation<Void, Never>?
    private var releaseWaiter: CheckedContinuation<Void, Never>?
    private var closeCount = 0
    private var closeObservedUnshieldedCancel = false

    init(pauseAfterSteps: Int, backing: SimReadyVisualReachingEnvironment) {
        self.pauseAfterSteps = pauseAfterSteps
        self.backing = backing
    }

    func reset(task: JEPAEpisodeTaskSpec) async throws -> JEPAEnvironmentObservation {
        try await backing.reset(task: task)
    }

    func step(action: [Float]) async throws -> JEPAEnvironmentObservation {
        let observation = try await backing.step(action: action)
        stepsExecuted += 1
        if stepsExecuted == pauseAfterSteps {
            paused = true
            pauseWaiter?.resume()
            pauseWaiter = nil
            if !released {
                await withCheckedContinuation { continuation in releaseWaiter = continuation }
            }
        }
        return observation
    }

    func close() async {
        closeCount += 1
        if Task.isCancelled { closeObservedUnshieldedCancel = true }
        await backing.close()
    }

    func waitUntilPaused() async {
        if paused { return }
        await withCheckedContinuation { continuation in pauseWaiter = continuation }
    }

    func releasePause() {
        released = true
        releaseWaiter?.resume()
        releaseWaiter = nil
    }

    func snapshot() -> Snapshot {
        Snapshot(closeCount: closeCount, closeObservedUnshieldedCancel: closeObservedUnshieldedCancel, stepsExecuted: stepsExecuted)
    }
}

private enum CalibratedLAJEPAFixture {
    static let anchor: Float = 10.0
    static let sigmaZero: Float = Float(Foundation.sqrt(20.0))

    static func renderFrame(state: [Float]) throws -> JEPAVisualFrame {
        var pixels = Array(repeating: Float(0.0), count: 8 * 8 * 3)
        for gh in 0 ..< 2 {
            for gw in 0 ..< 2 {
                let baseH = gh * 4
                let baseW = gw * 4
                let p0 = (baseH * 8 + baseW) * 3
                pixels[p0] = state[0]
                pixels[p0 + 1] = state[1]
                pixels[p0 + 2] = state[2]
                let p1 = (baseH * 8 + (baseW + 1)) * 3
                pixels[p1] = state[3]
                pixels[p1 + 1] = 1.0
            }
        }
        return try JEPAVisualFrame(pixels: pixels, shape: [1, 8, 8, 3])
    }

    static func makeConfig() -> VisualLAJEPAConfig {
        VisualLAJEPAConfig {
            $0.visionConfig = VisionJEPAConfiguration {
                $0.inChannels = 3; $0.frameCount = 1; $0.imageHeight = 8; $0.imageWidth = 8
                $0.patchSize = 4; $0.tubeletSize = 1; $0.embedDim = 10; $0.predictorDim = 4
                $0.numHeads = 2; $0.encoderLayers = 1; $0.predictorLayers = 1
            }
            $0.latentDim = 4; $0.actionDim = 4; $0.textDim = 4; $0.hiddenDim = 10; $0.actionMode = .continuous
        }
    }

    static func makeRunner() throws -> VisualLAJEPARunnerActor {
        let agent = try VisualLAJEPAGameAgent(config: makeConfig())
        try installCalibratedWeights(in: agent)
        MLX.eval(agent)
        return VisualLAJEPARunnerActor(agent: agent)
    }

    private static func installCalibratedWeights(in agent: VisualLAJEPAGameAgent) throws {
        var patchW = Array(repeating: Float(0.0), count: 10 * 48)
        for idx in 0 ..< 4 {
            patchW[idx * 48 + idx] = 1.0
            patchW[(idx + 4) * 48 + idx] = -1.0
        }
        let patchB: [Float] = [0, 0, 0, 0, 0, 0, 0, 0, anchor, -anchor]
        try agent.visionEncoder.patchEmbed.projection.update(
            parameters: ModuleParameters.unflattened(["weight": MLXArray(patchW, [10, 48]), "bias": MLXArray(patchB, [10])]),
            verify: .all
        )
        try agent.visionEncoder.patchEmbed.update(
            parameters: ModuleParameters.unflattened(["pos_embed": MLXArray.zeros([1, 4, 10], dtype: .float32)]),
            verify: .noUnusedKeys
        )
        try agent.visionEncoder.blocks[0].oProj.update(
            parameters: ModuleParameters.unflattened(["weight": MLXArray.zeros([10, 10], dtype: .float32), "bias": MLXArray.zeros([10], dtype: .float32)]),
            verify: .all
        )
        try agent.visionEncoder.blocks[0].fc2.update(
            parameters: ModuleParameters.unflattened(["weight": MLXArray.zeros([10, 40], dtype: .float32), "bias": MLXArray.zeros([10], dtype: .float32)]),
            verify: .all
        )
        var visW = Array(repeating: Float(0.0), count: 4 * 10)
        for idx in 0 ..< 4 { visW[idx * 10 + idx] = sigmaZero }
        try agent.visualProj.update(
            parameters: ModuleParameters.unflattened(["weight": MLXArray(visW, [4, 10]), "bias": MLXArray.zeros([4], dtype: .float32)]),
            verify: .all
        )
        try installPredictorWeights(in: agent.worldPredictor)
    }

    private static func installPredictorWeights(in predictor: LAJEPAWorldPredictor) throws {
        var actW = Array(repeating: Float(0.0), count: 10 * 4)
        for idx in 0 ..< 4 {
            actW[idx * 4 + idx] = 1.0
            actW[(idx + 4) * 4 + idx] = -1.0
        }
        let actB: [Float] = [0, 0, 0, 0, 0, 0, 0, 0, anchor, -anchor]
        var deltaW = Array(repeating: Float(0.0), count: 4 * 10)
        let gain = Float(0.25) * sigmaZero
        for idx in 0 ..< 4 {
            deltaW[idx * 10 + idx] = gain
            deltaW[idx * 10 + (idx + 4)] = -gain
        }
        try predictor.stateProj.update(
            parameters: ModuleParameters.unflattened(["weight": MLXArray.zeros([10, 4], dtype: .float32), "bias": MLXArray.zeros([10], dtype: .float32)]),
            verify: .all
        )
        try predictor.actionProj.update(
            parameters: ModuleParameters.unflattened(["weight": MLXArray(actW, [10, 4]), "bias": MLXArray(actB, [10])]),
            verify: .all
        )
        try predictor.textProj.update(
            parameters: ModuleParameters.unflattened(["weight": MLXArray.zeros([10, 4], dtype: .float32), "bias": MLXArray.zeros([10], dtype: .float32)]),
            verify: .all
        )
        try predictor.deltaProj.update(
            parameters: ModuleParameters.unflattened(["weight": MLXArray(deltaW, [4, 10]), "bias": MLXArray.zeros([4], dtype: .float32)]),
            verify: .all
        )
    }
}
