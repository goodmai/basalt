import Foundation

public struct JEPASimReadyGoalMetadata: Sendable, Codable, Equatable {
    public let assetID: String
    public let targetPrimPath: String
    public let targetCenterMeters: WorldVec3
    public let targetExtentsMeters: WorldVec3
    public let goalToleranceMeters: Double
    public var semanticClass: String?
    public var targetMassKg: Double?
    public var material: SimReadyPhysicsMaterial?
    public var jointCount: Int

    public init(
        assetID: String, targetPrimPath: String,
        targetCenterMeters: WorldVec3, targetExtentsMeters: WorldVec3,
        goalToleranceMeters: Double = 0.05
    ) {
        self.assetID = assetID; self.targetPrimPath = targetPrimPath
        self.targetCenterMeters = targetCenterMeters; self.targetExtentsMeters = targetExtentsMeters
        self.goalToleranceMeters = goalToleranceMeters
        self.semanticClass = nil; self.targetMassKg = nil; self.material = nil; self.jointCount = 0
    }

    public func withPhysics(
        massKg: Double?, material: SimReadyPhysicsMaterial?,
        jointCount: Int = 0, semanticClass: String? = nil
    ) -> Self {
        var copy = self
        copy.targetMassKg = massKg; copy.material = material
        copy.jointCount = jointCount; copy.semanticClass = semanticClass
        return copy
    }

    public func validated() throws(BasaltError) -> Self {
        guard !assetID.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
              !targetPrimPath.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw .invalidRequestStructure(details: "jepa_eval: simReadyGoal assetID and targetPrimPath must be non-empty")
        }
        guard targetCenterMeters.isFinite, targetExtentsMeters.isFinite,
              targetExtentsMeters.x > 0.0, targetExtentsMeters.y > 0.0, targetExtentsMeters.z > 0.0 else {
            throw .invalidRequestStructure(details: "jepa_eval: simReadyGoal center must be finite and extents strictly positive")
        }
        guard goalToleranceMeters.isFinite, goalToleranceMeters > 0.0, jointCount >= 0 else {
            throw .invalidRequestStructure(details: "jepa_eval: simReadyGoal tolerance must be finite > 0 and jointCount >= 0")
        }
        if let mass = targetMassKg, !(mass.isFinite && mass >= 0.0) {
            throw .invalidRequestStructure(details: "jepa_eval: simReadyGoal targetMassKg must be finite >= 0")
        }
        if let mat = material {
            guard mat.staticFriction.isFinite, mat.staticFriction >= 0.0,
                  mat.dynamicFriction.isFinite, mat.dynamicFriction >= 0.0,
                  mat.restitution.isFinite, (0.0 ... 1.0).contains(mat.restitution) else {
                throw .invalidRequestStructure(details: "jepa_eval: simReadyGoal material coefficients out of valid range")
            }
        }
        return self
    }

    public func isPositionWithinGoal(_ position: WorldVec3) -> Bool {
        position.isFinite && position.subtracting(targetCenterMeters).norm <= goalToleranceMeters
    }

    public static func from(
        manifest: SimReadySceneManifest, targetPrimPath: String? = nil, goalToleranceMeters: Double = 0.05
    ) throws(BasaltError) -> Self {
        guard !manifest.parts.isEmpty else {
            throw .invalidRequestStructure(details: "jepa_eval: SimReadySceneManifest has no parts")
        }
        let chosen = try resolvePart(in: manifest, targetPrimPath: targetPrimPath)
        let c = chosen.centerMeters, s = chosen.sizeMeters
        let center = manifest.upAxis == .y ? WorldVec3(x: c.x, y: -c.z, z: c.y) : WorldVec3(x: c.x, y: c.y, z: c.z)
        let extents = manifest.upAxis == .y ? WorldVec3(x: s.x, y: s.z, z: s.y) : WorldVec3(x: s.x, y: s.y, z: s.z)
        let meta = JEPASimReadyGoalMetadata(
            assetID: manifest.assetID, targetPrimPath: chosen.primPath,
            targetCenterMeters: center, targetExtentsMeters: extents, goalToleranceMeters: goalToleranceMeters
        ).withPhysics(
            massKg: chosen.massKg, material: chosen.material,
            jointCount: manifest.joints.count, semanticClass: chosen.semanticClass ?? chosen.wikidataID
        )
        return try meta.validated()
    }

    private static func resolvePart(
        in manifest: SimReadySceneManifest, targetPrimPath: String?
    ) throws(BasaltError) -> SimReadyPrimNode {
        if let requested = targetPrimPath {
            guard let found = manifest.parts.first(where: { $0.primPath == requested }) else {
                throw .invalidRequestStructure(details: "jepa_eval: targetPrimPath '\(requested)' not found in manifest '\(manifest.assetID)'")
            }
            return found
        }
        let sorted = manifest.parts.sorted { lhs, rhs in
            if lhs.partIndex != rhs.partIndex { return lhs.partIndex < rhs.partIndex }
            return lhs.primPath < rhs.primPath
        }
        return sorted[0]
    }
}

public struct JEPAEpisodeTaskSpec: Sendable, Codable, Equatable {
    public let episodeID, taskName, split: String
    public let seed: UInt64
    public let sourceAssetID: String?
    public let simReadyGoal: JEPASimReadyGoalMetadata?

    public init(
        episodeID: String, taskName: String, seed: UInt64,
        split: String = "held_out", sourceAssetID: String? = nil, simReadyGoal: JEPASimReadyGoalMetadata? = nil
    ) {
        self.episodeID = episodeID; self.taskName = taskName; self.seed = seed; self.split = split
        self.sourceAssetID = sourceAssetID ?? simReadyGoal?.assetID; self.simReadyGoal = simReadyGoal
    }

    public func validated() throws(BasaltError) -> Self {
        guard !episodeID.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
              !taskName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
              !split.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw .invalidRequestStructure(details: "jepa_eval: episodeID, taskName, and split must be non-empty")
        }
        if let simReadyGoal { _ = try simReadyGoal.validated() }
        return self
    }
}

public struct JEPAEpisodeBudget: Sendable, Codable, Equatable {
    public static let hardMaxStepsPerEpisode = 4_096
    public static let hardMaxTotalSteps = 1_000_000
    public static let hardMaxPlannerIterations = 256

    public var maxStepsPerEpisode: Int = 32
    public var maxTotalSteps: Int = 1_024
    public var maxPlannerIterationsPerStep: Int = 8
    public var successDistanceThreshold: Double = 0.15

    public init(_ configure: (inout Self) -> Void = { _ in }) { configure(&self) }

    public func validated() throws(BasaltError) -> Self {
        guard (1 ... Self.hardMaxStepsPerEpisode).contains(maxStepsPerEpisode) else {
            throw .invalidRequestStructure(details: "jepa_eval: maxStepsPerEpisode must be in 1...\(Self.hardMaxStepsPerEpisode)")
        }
        guard (1 ... Self.hardMaxTotalSteps).contains(maxTotalSteps), maxTotalSteps >= maxStepsPerEpisode else {
            throw .invalidRequestStructure(details: "jepa_eval: maxTotalSteps must be in \(maxStepsPerEpisode)...\(Self.hardMaxTotalSteps)")
        }
        guard (1 ... Self.hardMaxPlannerIterations).contains(maxPlannerIterationsPerStep) else {
            throw .invalidRequestStructure(details: "jepa_eval: maxPlannerIterationsPerStep must be in 1...\(Self.hardMaxPlannerIterations)")
        }
        guard successDistanceThreshold.isFinite, successDistanceThreshold >= 0.0 else {
            throw .invalidRequestStructure(details: "jepa_eval: successDistanceThreshold must be finite >= 0")
        }
        return self
    }
}

public enum JEPAEpisodePolicyMode: String, Sendable, Codable, Equatable, CaseIterable {
    case mpcPlanner = "mpc_planner"
    case randomBaseline = "random_baseline"
    case constantAction = "constant_action"
}

public enum JEPAEpisodeTerminationReason: String, Sendable, Codable, Equatable, CaseIterable {
    case goalReached = "goal_reached"
    case environmentTerminal = "environment_terminal"
    case stepBudgetExhausted = "step_budget_exhausted"
    case totalBudgetExhausted = "total_budget_exhausted"
    case cancelled = "cancelled"
    case policyCollapsed = "policy_collapsed"
}

public struct JEPAEpisodeStepOutcome: Sendable, Codable, Equatable {
    public let goalDistanceBefore, goalDistanceAfter, reward: Double
    public let isTerminal, isSuccess: Bool

    public init(goalDistanceBefore: Double, goalDistanceAfter: Double, reward: Double, isTerminal: Bool, isSuccess: Bool) {
        self.goalDistanceBefore = goalDistanceBefore; self.goalDistanceAfter = goalDistanceAfter
        self.reward = reward; self.isTerminal = isTerminal; self.isSuccess = isSuccess
    }
}

public struct JEPAEpisodeStepRecord: Sendable, Codable, Equatable {
    public let stepIndex, plannerIterations: Int
    public let action: [Double]
    public let plannedEnergy, goalDistanceBefore, goalDistanceAfter, reward: Double
    public let isTerminal, isSuccess: Bool

    public var distanceReduction: Double { goalDistanceBefore - goalDistanceAfter }

    public init(stepIndex: Int, action: [Double], plannedEnergy: Double, plannerIterations: Int, outcome: JEPAEpisodeStepOutcome) {
        self.stepIndex = stepIndex; self.action = action
        self.plannedEnergy = plannedEnergy; self.plannerIterations = plannerIterations
        self.goalDistanceBefore = outcome.goalDistanceBefore; self.goalDistanceAfter = outcome.goalDistanceAfter
        self.reward = outcome.reward; self.isTerminal = outcome.isTerminal; self.isSuccess = outcome.isSuccess
    }

    public func validated() throws(BasaltError) -> Self {
        guard stepIndex >= 0, plannerIterations >= 0, !action.isEmpty else {
            throw .invalidRequestStructure(details: "jepa_eval: stepIndex/plannerIterations must be >= 0 and action non-empty")
        }
        guard plannedEnergy.isFinite, reward.isFinite,
              goalDistanceBefore.isFinite, goalDistanceBefore >= 0.0,
              goalDistanceAfter.isFinite, goalDistanceAfter >= 0.0 else {
            throw .nonFiniteLogits
        }
        for value in action where !value.isFinite { throw .nonFiniteLogits }
        return self
    }
}

public enum JEPACollapseReason: String, Sendable, Codable, Equatable, CaseIterable {
    case lowActionVariance = "low_action_variance"
    case deadActionDimensions = "dead_action_dimensions"
    case zeroEntropyPolicyLoop = "zero_entropy_policy_loop"
    case nonFiniteActionValues = "non_finite_action_values"
    case raggedActionDimensions = "ragged_action_dimensions"
}

public struct JEPACollapseThresholds: Sendable, Codable, Equatable {
    public var minActionStdDev: Double = 1e-3
    public var minActiveDimensionRatio: Double = 0.25
    public var minActionEntropyNats: Double = 0.15
    public var maxDominantActionShare: Double = 0.90
    public var quantizationStep: Double = 1e-3
    public var minStepsForCheck: Int = 3

    public init(_ configure: (inout Self) -> Void = { _ in }) { configure(&self) }

    public func validated() throws(BasaltError) -> Self {
        guard minActionStdDev.isFinite, minActionStdDev > 0.0,
              minActiveDimensionRatio.isFinite, minActiveDimensionRatio > 0.0, minActiveDimensionRatio <= 1.0,
              minActionEntropyNats.isFinite, minActionEntropyNats >= 0.0,
              maxDominantActionShare.isFinite, maxDominantActionShare > 0.0, maxDominantActionShare <= 1.0,
              quantizationStep.isFinite, quantizationStep > 0.0,
              minStepsForCheck >= 2 else {
            throw .invalidRequestStructure(details: "jepa_eval: invalid collapse detection thresholds")
        }
        return self
    }
}

public struct JEPAPolicyHealthReport: Sendable, Codable, Equatable {
    public var stepCount: Int = 0
    public var actionDim: Int = 0
    public var meanActionStdDev: Double = 0.0
    public var minActionStdDev: Double = 0.0
    public var activeDimensionCount: Int = 0
    public var activeDimensionRatio: Double = 0.0
    public var actionEntropyNats: Double = 0.0
    public var uniqueActionBucketCount: Int = 0
    public var dominantActionShare: Double = 0.0
    public var isCollapsed: Bool = false
    public var reasons: [JEPACollapseReason] = []

    public init(_ configure: (inout Self) -> Void = { _ in }) { configure(&self) }
}

public struct JEPAEpisodeRolloutTrace: Sendable, Codable, Equatable {
    public let task: JEPAEpisodeTaskSpec
    public let policyMode: JEPAEpisodePolicyMode
    public let initialGoalDistance: Double
    public let steps: [JEPAEpisodeStepRecord]
    public let terminationReason: JEPAEpisodeTerminationReason

    public init(
        task: JEPAEpisodeTaskSpec, policyMode: JEPAEpisodePolicyMode, initialGoalDistance: Double,
        steps: [JEPAEpisodeStepRecord], terminationReason: JEPAEpisodeTerminationReason
    ) {
        self.task = task; self.policyMode = policyMode; self.initialGoalDistance = initialGoalDistance
        self.steps = steps; self.terminationReason = terminationReason
    }
}

public struct JEPAEpisodeSummary: Sendable, Codable, Equatable {
    public var episodeID: String = ""
    public var taskName: String = ""
    public var split: String = "held_out"
    public var seed: UInt64 = 0
    public var policyMode: JEPAEpisodePolicyMode = .mpcPlanner
    public var sourceAssetID: String? = nil
    public var simReadyGoal: JEPASimReadyGoalMetadata? = nil
    public var initialGoalDistance: Double = 0.0
    public var finalGoalDistance: Double = 0.0
    public var goalDistanceReduction: Double = 0.0
    public var relativeDistanceReduction: Double = 0.0
    public var totalReturn: Double = 0.0
    public var meanPlannedEnergy: Double = 0.0
    public var stepsExecuted: Int = 0
    public var succeeded: Bool = false
    public var terminationReason: JEPAEpisodeTerminationReason = .stepBudgetExhausted
    public var policyHealth: JEPAPolicyHealthReport = JEPAPolicyHealthReport()
    public var steps: [JEPAEpisodeStepRecord] = []

    public init(_ configure: (inout Self) -> Void = { _ in }) { configure(&self) }
}

public struct JEPAHeldOutSuiteReport: Sendable, Codable, Equatable {
    public var suiteID: String = ""
    public var policyMode: JEPAEpisodePolicyMode = .mpcPlanner
    public var requestedEpisodeCount: Int = 0
    public var episodeCount: Int = 0
    public var succeededEpisodeCount: Int = 0
    public var collapsedEpisodeCount: Int = 0
    public var successRate: Double = 0.0
    public var collapseRate: Double = 0.0
    public var meanReturn: Double = 0.0
    public var meanInitialGoalDistance: Double = 0.0
    public var meanFinalGoalDistance: Double = 0.0
    public var meanGoalDistanceReduction: Double = 0.0
    public var meanRelativeDistanceReduction: Double = 0.0
    public var meanStepsPerEpisode: Double = 0.0
    public var totalStepsExecuted: Int = 0
    public var budgetExhausted: Bool = false
    public var aggregatePolicyHealth: JEPAPolicyHealthReport = JEPAPolicyHealthReport()
    public var episodes: [JEPAEpisodeSummary] = []

    public init(_ configure: (inout Self) -> Void = { _ in }) { configure(&self) }

    public func encodedJSON(prettyPrinted: Bool = false) throws(BasaltError) -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = prettyPrinted ? [.prettyPrinted, .sortedKeys] : [.sortedKeys]
        encoder.nonConformingFloatEncodingStrategy = .convertToString(
            positiveInfinity: "inf", negativeInfinity: "-inf", nan: "nan"
        )
        do {
            return try encoder.encode(self)
        } catch {
            throw .invalidRequestStructure(details: "jepa_eval: failed to encode suite report JSON: \(error.localizedDescription)")
        }
    }
}

public enum JEPAEpisodeEvaluator: Sendable {
    public static func evaluatePolicyHealth(
        actions: [[Double]],
        thresholds: JEPACollapseThresholds = JEPACollapseThresholds()
    ) throws(BasaltError) -> JEPAPolicyHealthReport {
        let cfg = try thresholds.validated()
        guard let first = actions.first else { return JEPAPolicyHealthReport() }
        let dim = first.count
        guard dim > 0, actions.allSatisfy({ $0.count == dim }) else {
            return JEPAPolicyHealthReport {
                $0.stepCount = actions.count; $0.actionDim = dim; $0.isCollapsed = true; $0.reasons = [.raggedActionDimensions]
            }
        }
        for row in actions {
            for value in row where !value.isFinite {
                return JEPAPolicyHealthReport {
                    $0.stepCount = actions.count; $0.actionDim = dim; $0.isCollapsed = true; $0.reasons = [.nonFiniteActionValues]
                }
            }
        }
        let spread = computeActionSpread(actions: actions, dim: dim, minStdDev: cfg.minActionStdDev)
        guard spread.meanStd.isFinite else { throw .nonFiniteLogits }
        let entropy = computeActionEntropy(actions: actions, quantizationStep: cfg.quantizationStep)
        let reasons = collectCollapseReasons(stepCount: actions.count, spread: spread, entropy: entropy, thresholds: cfg)
        return JEPAPolicyHealthReport {
            $0.stepCount = actions.count; $0.actionDim = dim
            $0.meanActionStdDev = spread.meanStd; $0.minActionStdDev = spread.minStd
            $0.activeDimensionCount = spread.activeDims; $0.activeDimensionRatio = spread.activeRatio
            $0.actionEntropyNats = entropy.entropyNats; $0.uniqueActionBucketCount = entropy.uniqueBuckets
            $0.dominantActionShare = entropy.dominantShare
            $0.isCollapsed = !reasons.isEmpty; $0.reasons = reasons
        }
    }

    public static func summarizeEpisode(
        _ trace: JEPAEpisodeRolloutTrace,
        thresholds: JEPACollapseThresholds = JEPACollapseThresholds()
    ) throws(BasaltError) -> JEPAEpisodeSummary {
        let validTask = try trace.task.validated()
        guard trace.initialGoalDistance.isFinite, trace.initialGoalDistance >= 0.0 else { throw .nonFiniteLogits }
        var totalReturn = 0.0, totalEnergy = 0.0
        var actions: [[Double]] = []
        actions.reserveCapacity(trace.steps.count)
        for step in trace.steps {
            let valid = try step.validated()
            totalReturn += valid.reward; totalEnergy += valid.plannedEnergy
            actions.append(valid.action)
        }
        let finalDistance = trace.steps.last?.goalDistanceAfter ?? trace.initialGoalDistance
        let reduction = trace.initialGoalDistance - finalDistance
        let relativeReduction = trace.initialGoalDistance > 1e-12
            ? reduction / trace.initialGoalDistance
            : (finalDistance <= trace.initialGoalDistance ? 1.0 : 0.0)
        guard totalReturn.isFinite, totalEnergy.isFinite, relativeReduction.isFinite else {
            throw .nonFiniteLogits
        }
        let health = try evaluatePolicyHealth(actions: actions, thresholds: thresholds)
        let succeeded = trace.terminationReason == .goalReached || (trace.steps.last?.isSuccess ?? false)
        return JEPAEpisodeSummary {
            $0.episodeID = validTask.episodeID; $0.taskName = validTask.taskName
            $0.split = validTask.split; $0.seed = validTask.seed
            $0.policyMode = trace.policyMode; $0.sourceAssetID = validTask.sourceAssetID
            $0.simReadyGoal = validTask.simReadyGoal
            $0.initialGoalDistance = trace.initialGoalDistance; $0.finalGoalDistance = finalDistance
            $0.goalDistanceReduction = reduction; $0.relativeDistanceReduction = relativeReduction
            $0.totalReturn = totalReturn
            $0.meanPlannedEnergy = trace.steps.isEmpty ? 0.0 : totalEnergy / Double(trace.steps.count)
            $0.stepsExecuted = trace.steps.count; $0.succeeded = succeeded
            $0.terminationReason = trace.terminationReason; $0.policyHealth = health; $0.steps = trace.steps
        }
    }

    public static func aggregateSuite(
        suiteID: String, policyMode: JEPAEpisodePolicyMode, episodes: [JEPAEpisodeSummary],
        requestedEpisodeCount: Int? = nil, thresholds: JEPACollapseThresholds = JEPACollapseThresholds()
    ) throws(BasaltError) -> JEPAHeldOutSuiteReport {
        guard !suiteID.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw .invalidRequestStructure(details: "jepa_eval: suiteID must be non-empty")
        }
        let requested = requestedEpisodeCount ?? episodes.count
        guard requested >= episodes.count, requested >= 0 else {
            throw .invalidRequestStructure(details: "jepa_eval: requestedEpisodeCount must be >= episodes.count")
        }
        var seenIDs: Set<String> = []
        var allActions: [[Double]] = []
        var totals = SuiteMetricTotals()
        for ep in episodes {
            guard seenIDs.insert(ep.episodeID).inserted else {
                throw .invalidRequestStructure(details: "jepa_eval: duplicate episodeID '\(ep.episodeID)' in suite '\(suiteID)'")
            }
            try totals.accumulate(ep)
            for step in ep.steps { allActions.append(step.action) }
        }
        let aggregateHealth = try evaluatePolicyHealth(actions: allActions, thresholds: thresholds)
        let invCount = episodes.isEmpty ? 0.0 : 1.0 / Double(episodes.count)
        let anyTotalBudgetHit = episodes.contains { $0.terminationReason == .totalBudgetExhausted }
        return JEPAHeldOutSuiteReport {
            $0.suiteID = suiteID; $0.policyMode = policyMode
            $0.requestedEpisodeCount = requested; $0.episodeCount = episodes.count
            $0.succeededEpisodeCount = totals.succeeded; $0.collapsedEpisodeCount = totals.collapsed
            $0.successRate = Double(totals.succeeded) * invCount; $0.collapseRate = Double(totals.collapsed) * invCount
            $0.meanReturn = totals.returns * invCount; $0.meanInitialGoalDistance = totals.initialDist * invCount
            $0.meanFinalGoalDistance = totals.finalDist * invCount; $0.meanGoalDistanceReduction = totals.reduction * invCount
            $0.meanRelativeDistanceReduction = totals.relativeReduction * invCount
            $0.meanStepsPerEpisode = Double(totals.totalSteps) * invCount; $0.totalStepsExecuted = totals.totalSteps
            $0.budgetExhausted = anyTotalBudgetHit || episodes.count < requested
            $0.aggregatePolicyHealth = aggregateHealth; $0.episodes = episodes
        }
    }

    public static func checkSplitIsolation(
        trainingEpisodeIDs: Set<String>, trainingAssetIDs: Set<String>, heldOutTasks: [JEPAEpisodeTaskSpec]
    ) -> Bool {
        for task in heldOutTasks {
            if trainingEpisodeIDs.contains(task.episodeID) { return false }
            if let asset = task.sourceAssetID, trainingAssetIDs.contains(asset) { return false }
            if let goalAsset = task.simReadyGoal?.assetID, trainingAssetIDs.contains(goalAsset) { return false }
        }
        return true
    }
}

extension JEPAEpisodeEvaluator {
    private struct ActionSpreadStats { let meanStd, minStd, activeRatio: Double; let activeDims: Int }
    private struct ActionEntropyStats { let entropyNats, dominantShare: Double; let uniqueBuckets: Int }

    private struct SuiteMetricTotals {
        var succeeded = 0, collapsed = 0, totalSteps = 0
        var returns = 0.0, initialDist = 0.0, finalDist = 0.0, reduction = 0.0, relativeReduction = 0.0

        mutating func accumulate(_ episode: JEPAEpisodeSummary) throws(BasaltError) {
            let (nextSteps, overflow) = totalSteps.addingReportingOverflow(episode.stepsExecuted)
            guard !overflow, episode.stepsExecuted == episode.steps.count else {
                throw .invalidRequestStructure(details: "jepa_eval: invalid episode step count")
            }
            if episode.succeeded { succeeded += 1 }
            if episode.policyHealth.isCollapsed { collapsed += 1 }
            totalSteps = nextSteps; returns += episode.totalReturn
            initialDist += episode.initialGoalDistance; finalDist += episode.finalGoalDistance
            reduction += episode.goalDistanceReduction; relativeReduction += episode.relativeDistanceReduction
            guard returns.isFinite, initialDist.isFinite, finalDist.isFinite, reduction.isFinite,
                  relativeReduction.isFinite, episode.meanPlannedEnergy.isFinite else {
                throw .nonFiniteLogits
            }
        }
    }

    private static func computeActionSpread(actions: [[Double]], dim: Int, minStdDev: Double) -> ActionSpreadStats {
        let count = actions.count
        guard count >= 2 else { return ActionSpreadStats(meanStd: 0.0, minStd: 0.0, activeRatio: 0.0, activeDims: 0) }
        let invCount = 1.0 / Double(count), invBessel = 1.0 / Double(count - 1)
        var stdSum = 0.0, minStd = Double.infinity, activeDims = 0
        for col in 0 ..< dim {
            var mean = 0.0
            for row in 0 ..< count { mean += actions[row][col] }
            mean *= invCount
            var sqSum = 0.0
            for row in 0 ..< count { let delta = actions[row][col] - mean; sqSum += delta * delta }
            let std = Foundation.sqrt(Swift.max(sqSum * invBessel, 0.0))
            stdSum += std
            if std < minStd { minStd = std }
            if std >= minStdDev { activeDims += 1 }
        }
        return ActionSpreadStats(
            meanStd: stdSum / Double(dim), minStd: minStd.isFinite ? minStd : 0.0,
            activeRatio: Double(activeDims) / Double(dim), activeDims: activeDims
        )
    }

    private static func computeActionEntropy(actions: [[Double]], quantizationStep: Double) -> ActionEntropyStats {
        var bucketCounts: [String: Int] = [:]
        bucketCounts.reserveCapacity(actions.count)
        for row in actions { bucketCounts[quantizedSignature(row, step: quantizationStep), default: 0] += 1 }
        let total = Double(actions.count)
        var entropy = 0.0, maxCount = 0
        for count in bucketCounts.values {
            if count > maxCount { maxCount = count }
            let prob = Double(count) / total
            if prob > 0.0 { entropy -= prob * Foundation.log(prob) }
        }
        return ActionEntropyStats(
            entropyNats: Swift.max(0.0, entropy), dominantShare: total > 0.0 ? Double(maxCount) / total : 0.0,
            uniqueBuckets: bucketCounts.count
        )
    }

    private static func quantizedSignature(_ values: [Double], step: Double) -> String {
        let maxSafe = Double(Int64.max / 2)
        var parts: [String] = []
        parts.reserveCapacity(values.count)
        for value in values {
            let scaled = (value / step).rounded()
            if scaled.isFinite, Swift.abs(scaled) <= maxSafe { parts.append(String(Int64(scaled))) }
            else { parts.append(String(format: "%.6e", value)) }
        }
        return parts.joined(separator: ",")
    }

    private static func collectCollapseReasons(
        stepCount: Int, spread: ActionSpreadStats, entropy: ActionEntropyStats, thresholds: JEPACollapseThresholds
    ) -> [JEPACollapseReason] {
        guard stepCount >= thresholds.minStepsForCheck else { return [] }
        var reasons: [JEPACollapseReason] = []
        if spread.meanStd < thresholds.minActionStdDev { reasons.append(.lowActionVariance) }
        if spread.activeRatio < thresholds.minActiveDimensionRatio { reasons.append(.deadActionDimensions) }
        if entropy.entropyNats < thresholds.minActionEntropyNats || entropy.dominantShare > thresholds.maxDominantActionShare {
            reasons.append(.zeroEntropyPolicyLoop)
        }
        return reasons
    }
}
