import Foundation

public enum ExpertLifecycleStageKind: String, Sendable, Codable, CaseIterable, Equatable {
    case baseline = "stage_0_baseline"
    case postGraft = "stage_1_post_graft"
    case postSoftDisable = "stage_2_post_soft_disable"
    case postHardExcision = "stage_3_post_hard_excision"

    public var stageIndex: Int {
        switch self {
        case .baseline: return 0
        case .postGraft: return 1
        case .postSoftDisable: return 2
        case .postHardExcision: return 3
        }
    }

    public var displayName: String {
        switch self {
        case .baseline: return "Stage 0 Baseline"
        case .postGraft: return "Stage 1 Post-Graft"
        case .postSoftDisable: return "Stage 2 Post-SoftDisable"
        case .postHardExcision: return "Stage 3 Post-HardExcision"
        }
    }
}

public struct ExpertStageFootprint: Sendable, Codable, Equatable {
    public var parameterCount: Int64
    public var memoryBytes: Int64
    public var activeExpertsPerLayer: Int

    public init(parameterCount: Int64, memoryBytes: Int64, activeExpertsPerLayer: Int) {
        self.parameterCount = parameterCount
        self.memoryBytes = memoryBytes
        self.activeExpertsPerLayer = activeExpertsPerLayer
    }
}

public struct ExpertStageSnapshot: Sendable, Codable, Equatable {
    public var stage: ExpertLifecycleStageKind
    public var retainedTaskScores: [String: Double]
    public var targetTaskScores: [String: Double]
    public var postQuantTargetScores: [String: Double]
    public var footprint: ExpertStageFootprint

    public init(
        stage: ExpertLifecycleStageKind,
        retainedTaskScores: [String: Double],
        targetTaskScores: [String: Double],
        postQuantTargetScores: [String: Double] = [:],
        footprint: ExpertStageFootprint
    ) {
        self.stage = stage
        self.retainedTaskScores = retainedTaskScores
        self.targetTaskScores = targetTaskScores
        self.postQuantTargetScores = postQuantTargetScores
        self.footprint = footprint
    }
}

public struct RetainedDropLimits: Sendable, Codable, Equatable {
    public var postGraft: Double
    public var postSoftDisable: Double
    public var postHardExcision: Double

    public init(postGraft: Double = 0.02, postSoftDisable: Double = 0.02, postHardExcision: Double = 0.03) {
        self.postGraft = postGraft
        self.postSoftDisable = postSoftDisable
        self.postHardExcision = postHardExcision
    }
}

public struct TargetErasureLimits: Sendable, Codable, Equatable {
    public var minGainPostGraft: Double
    public var maxScorePostSoftDisable: Double
    public var maxScorePostHardExcision: Double
    public var maxResurrectionDelta: Double

    public init(
        minGainPostGraft: Double = 0.15,
        maxScorePostSoftDisable: Double = 0.10,
        maxScorePostHardExcision: Double = 0.05,
        maxResurrectionDelta: Double = 0.05
    ) {
        self.minGainPostGraft = minGainPostGraft
        self.maxScorePostSoftDisable = maxScorePostSoftDisable
        self.maxScorePostHardExcision = maxScorePostHardExcision
        self.maxResurrectionDelta = maxResurrectionDelta
    }
}

public struct ExpertScorecardThresholds: Sendable, Codable, Equatable {
    public var retainedDrops: RetainedDropLimits
    public var targetBounds: TargetErasureLimits
    public var requireHardExcisionSizeAtMostBaseline: Bool

    public init(
        retainedDrops: RetainedDropLimits = RetainedDropLimits(),
        targetBounds: TargetErasureLimits = TargetErasureLimits(),
        requireHardExcisionSizeAtMostBaseline: Bool = true
    ) {
        self.retainedDrops = retainedDrops
        self.targetBounds = targetBounds
        self.requireHardExcisionSizeAtMostBaseline = requireHardExcisionSizeAtMostBaseline
    }
}

public struct ExpertFootprintDelta: Sendable, Codable, Equatable {
    public var parameterDelta: Int64
    public var memoryDeltaBytes: Int64

    public init(parameterDelta: Int64, memoryDeltaBytes: Int64) {
        self.parameterDelta = parameterDelta
        self.memoryDeltaBytes = memoryDeltaBytes
    }
}

public struct ExpertStageDeltaSummary: Sendable, Codable, Equatable {
    public var stage: ExpertLifecycleStageKind
    public var worstRetainedDelta: Double
    public var meanRetainedDelta: Double
    public var maxTargetScore: Double
    public var maxResurrectionDelta: Double
    public var footprintDelta: ExpertFootprintDelta

    public init(
        stage: ExpertLifecycleStageKind,
        worstRetainedDelta: Double,
        meanRetainedDelta: Double,
        maxTargetScore: Double,
        maxResurrectionDelta: Double,
        footprintDelta: ExpertFootprintDelta
    ) {
        self.stage = stage
        self.worstRetainedDelta = worstRetainedDelta
        self.meanRetainedDelta = meanRetainedDelta
        self.maxTargetScore = maxTargetScore
        self.maxResurrectionDelta = maxResurrectionDelta
        self.footprintDelta = footprintDelta
    }
}

public struct ScorecardMetadata: Sendable, Codable, Equatable {
    public var schemaVersion: Int
    public var modelId: String
    public var targetSkill: String
    public var seed: UInt64

    public init(schemaVersion: Int = 1, modelId: String, targetSkill: String, seed: UInt64) {
        self.schemaVersion = schemaVersion
        self.modelId = modelId
        self.targetSkill = targetSkill
        self.seed = seed
    }
}

public struct ModularExpertScorecard: Sendable, Codable, Equatable {
    public var metadata: ScorecardMetadata
    public var stages: [ExpertStageSnapshot]
    public var deltas: [ExpertStageDeltaSummary]
    public var thresholds: ExpertScorecardThresholds
    public var violations: [String]
    public var verdict: WeightSurgeryVerdict

    public var passed: Bool { verdict == .go }

    public init(
        metadata: ScorecardMetadata,
        stages: [ExpertStageSnapshot],
        deltas: [ExpertStageDeltaSummary],
        thresholds: ExpertScorecardThresholds,
        violations: [String],
        verdict: WeightSurgeryVerdict
    ) {
        self.metadata = metadata
        self.stages = stages
        self.deltas = deltas
        self.thresholds = thresholds
        self.violations = violations
        self.verdict = verdict
    }
}

extension ModularExpertScorecard {
    public static func build(
        modelId: String,
        targetSkill: String,
        seed: UInt64,
        stages: [ExpertStageSnapshot],
        thresholds: ExpertScorecardThresholds = ExpertScorecardThresholds()
    ) throws(WeightSurgeryError) -> ModularExpertScorecard {
        let ordered = try validateStages(stages)
        try validateThresholds(thresholds)
        let baseline = ordered[0]
        var deltas: [ExpertStageDeltaSummary] = []
        var violations: [String] = []
        for snapshot in ordered {
            let delta = computeDelta(snapshot: snapshot, baseline: baseline)
            deltas.append(delta)
            evaluateStageRules(
                snapshot: snapshot,
                baseline: baseline,
                delta: delta,
                thresholds: thresholds,
                into: &violations
            )
        }
        let verdict: WeightSurgeryVerdict = violations.isEmpty ? .go : .noGo
        return ModularExpertScorecard(
            metadata: ScorecardMetadata(schemaVersion: 1, modelId: modelId, targetSkill: targetSkill, seed: seed),
            stages: ordered,
            deltas: deltas,
            thresholds: thresholds,
            violations: violations,
            verdict: verdict
        )
    }

    public func encodeJSON() throws(WeightSurgeryError) -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        do {
            return try encoder.encode(self)
        } catch {
            throw .serializationFailure(detail: "\(error)")
        }
    }

    public static func decodeJSON(_ data: Data) throws(WeightSurgeryError) -> ModularExpertScorecard {
        let decoder = JSONDecoder()
        let decoded: ModularExpertScorecard
        do {
            decoded = try decoder.decode(ModularExpertScorecard.self, from: data)
        } catch {
            throw .serializationFailure(detail: "\(error)")
        }
        _ = try validateStages(decoded.stages)
        try validateThresholds(decoded.thresholds)
        return decoded
    }

    public func renderMarkdown() -> String {
        let retainedKeys = Array(Set(stages.flatMap { $0.retainedTaskScores.keys })).sorted()
        let targetKeys = Array(Set(stages.flatMap { $0.targetTaskScores.keys })).sorted()
        let header = ["Stage"] + retainedKeys + targetKeys + ["Params Delta", "Memory Delta (MB)", "Resurrection Delta"]
        let sep = header.map { _ in "---" }
        var lines: [String] = [
            "## 4-Stage Modular Expert Scorecard: `\(metadata.modelId)` — \(metadata.targetSkill)",
            "",
            "- **Seed:** `\(metadata.seed)`",
            "- **Verdict:** **\(verdict.rawValue)**",
            "",
            "| " + header.joined(separator: " | ") + " |",
            "| " + sep.joined(separator: " | ") + " |",
        ]
        for (snapshot, delta) in zip(stages, deltas) {
            var cells: [String] = [snapshot.stage.displayName]
            for key in retainedKeys {
                cells.append(formatPct(snapshot.retainedTaskScores[key]))
            }
            for key in targetKeys {
                cells.append(formatPct(snapshot.targetTaskScores[key]))
            }
            cells.append(formatSignedInt(delta.footprintDelta.parameterDelta))
            let mbDelta = Double(delta.footprintDelta.memoryDeltaBytes) / 1_048_576.0
            cells.append(String(format: "%+.2f", mbDelta))
            cells.append(String(format: "%+.2f%%", delta.maxResurrectionDelta * 100.0))
            lines.append("| " + cells.joined(separator: " | ") + " |")
        }
        if !violations.isEmpty {
            lines.append("")
            lines.append("### Gate Violations")
            for item in violations {
                lines.append("- \(item)")
            }
        }
        return lines.joined(separator: "\n")
    }
}

extension ModularExpertScorecard {
    private static func validateStages(
        _ stages: [ExpertStageSnapshot]
    ) throws(WeightSurgeryError) -> [ExpertStageSnapshot] {
        guard stages.count == 4 else {
            throw .invalidScorecardStage(detail: "expected 4 lifecycle stages, got \(stages.count)")
        }
        let expected = ExpertLifecycleStageKind.allCases
        let ordered = stages.sorted { $0.stage.stageIndex < $1.stage.stageIndex }
        for (idx, kind) in expected.enumerated() {
            guard ordered[idx].stage == kind else {
                throw .invalidScorecardStage(detail: "missing or duplicate stage \(kind.rawValue)")
            }
            try validateSnapshotNumerics(ordered[idx])
        }
        return ordered
    }

    private static func validateSnapshotNumerics(
        _ snapshot: ExpertStageSnapshot
    ) throws(WeightSurgeryError) {
        let fp = snapshot.footprint
        guard fp.parameterCount > 0, fp.memoryBytes > 0, fp.activeExpertsPerLayer >= 0 else {
            throw .invalidScorecardStage(detail: "non-positive size metadata in \(snapshot.stage.rawValue)")
        }
        for (name, val) in snapshot.retainedTaskScores where !val.isFinite {
            throw .nonFiniteMetric(name: "\(snapshot.stage.rawValue).retained.\(name)")
        }
        for (name, val) in snapshot.targetTaskScores where !val.isFinite {
            throw .nonFiniteMetric(name: "\(snapshot.stage.rawValue).target.\(name)")
        }
        for (name, val) in snapshot.postQuantTargetScores where !val.isFinite {
            throw .nonFiniteMetric(name: "\(snapshot.stage.rawValue).postQuant.\(name)")
        }
    }

    private static func validateThresholds(
        _ thresholds: ExpertScorecardThresholds
    ) throws(WeightSurgeryError) {
        let nonNegativeLimits: [(String, Double)] = [
            ("retainedDrops.postGraft", thresholds.retainedDrops.postGraft),
            ("retainedDrops.postSoftDisable", thresholds.retainedDrops.postSoftDisable),
            ("retainedDrops.postHardExcision", thresholds.retainedDrops.postHardExcision),
            ("targetBounds.maxScorePostSoftDisable", thresholds.targetBounds.maxScorePostSoftDisable),
            ("targetBounds.maxScorePostHardExcision", thresholds.targetBounds.maxScorePostHardExcision),
            ("targetBounds.maxResurrectionDelta", thresholds.targetBounds.maxResurrectionDelta),
        ]
        for (name, value) in nonNegativeLimits {
            guard value.isFinite, value >= 0 else {
                throw .nonFiniteMetric(name: "thresholds.\(name)")
            }
        }
        guard thresholds.targetBounds.minGainPostGraft.isFinite else {
            throw .nonFiniteMetric(name: "thresholds.targetBounds.minGainPostGraft")
        }
    }
}

extension ModularExpertScorecard {
    private static func computeDelta(
        snapshot: ExpertStageSnapshot,
        baseline: ExpertStageSnapshot
    ) -> ExpertStageDeltaSummary {
        var retainedDeltas: [Double] = []
        for (task, baseScore) in baseline.retainedTaskScores {
            let current = snapshot.retainedTaskScores[task] ?? 0.0
            retainedDeltas.append(current - baseScore)
        }
        let worstRetained = retainedDeltas.min() ?? 0.0
        let meanRetained = retainedDeltas.isEmpty
            ? 0.0
            : retainedDeltas.reduce(0.0, +) / Double(retainedDeltas.count)
        let maxTarget = snapshot.targetTaskScores.values.max() ?? 0.0
        var maxResurrection = 0.0
        for (task, postQuantScore) in snapshot.postQuantTargetScores {
            let preQuantScore = snapshot.targetTaskScores[task] ?? 0.0
            let drift = max(0.0, postQuantScore - preQuantScore)
            if drift > maxResurrection { maxResurrection = drift }
        }
        return ExpertStageDeltaSummary(
            stage: snapshot.stage,
            worstRetainedDelta: worstRetained,
            meanRetainedDelta: meanRetained,
            maxTargetScore: maxTarget,
            maxResurrectionDelta: maxResurrection,
            footprintDelta: ExpertFootprintDelta(
                parameterDelta: snapshot.footprint.parameterCount - baseline.footprint.parameterCount,
                memoryDeltaBytes: snapshot.footprint.memoryBytes - baseline.footprint.memoryBytes
            )
        )
    }

    private static func evaluateStageRules(
        snapshot: ExpertStageSnapshot,
        baseline: ExpertStageSnapshot,
        delta: ExpertStageDeltaSummary,
        thresholds: ExpertScorecardThresholds,
        into violations: inout [String]
    ) {
        switch snapshot.stage {
        case .baseline:
            return
        case .postGraft:
            evaluateGraftRules(baseline: baseline, delta: delta, thresholds: thresholds, into: &violations)
        case .postSoftDisable:
            evaluateSuppressionRules(
                stageLabel: "stage 2",
                delta: delta,
                retainedLimit: thresholds.retainedDrops.postSoftDisable,
                targetLimit: thresholds.targetBounds.maxScorePostSoftDisable,
                resurrectionLimit: thresholds.targetBounds.maxResurrectionDelta,
                into: &violations
            )
        case .postHardExcision:
            evaluateSuppressionRules(
                stageLabel: "stage 3",
                delta: delta,
                retainedLimit: thresholds.retainedDrops.postHardExcision,
                targetLimit: thresholds.targetBounds.maxScorePostHardExcision,
                resurrectionLimit: thresholds.targetBounds.maxResurrectionDelta,
                into: &violations
            )
            if thresholds.requireHardExcisionSizeAtMostBaseline {
                if delta.footprintDelta.parameterDelta > 0 {
                    violations.append("stage 3 parameter count exceeds baseline by \(delta.footprintDelta.parameterDelta)")
                }
                if delta.footprintDelta.memoryDeltaBytes > 0 {
                    violations.append("stage 3 memory bytes exceed baseline by \(delta.footprintDelta.memoryDeltaBytes)")
                }
            }
        }
    }

    private static func evaluateGraftRules(
        baseline: ExpertStageSnapshot,
        delta: ExpertStageDeltaSummary,
        thresholds: ExpertScorecardThresholds,
        into violations: inout [String]
    ) {
        if -delta.worstRetainedDelta > thresholds.retainedDrops.postGraft {
            violations.append(String(format: "stage 1 retained drop %.4f > %.4f", -delta.worstRetainedDelta, thresholds.retainedDrops.postGraft))
        }
        let baseTargetMax = baseline.targetTaskScores.values.max() ?? 0.0
        let targetGain = delta.maxTargetScore - baseTargetMax
        if targetGain < thresholds.targetBounds.minGainPostGraft {
            violations.append(String(format: "stage 1 target gain %.4f < %.4f", targetGain, thresholds.targetBounds.minGainPostGraft))
        }
    }

    private static func evaluateSuppressionRules(
        stageLabel: String,
        delta: ExpertStageDeltaSummary,
        retainedLimit: Double,
        targetLimit: Double,
        resurrectionLimit: Double,
        into violations: inout [String]
    ) {
        if -delta.worstRetainedDelta > retainedLimit {
            violations.append(String(format: "%@ retained drop %.4f > %.4f", stageLabel, -delta.worstRetainedDelta, retainedLimit))
        }
        if delta.maxTargetScore > targetLimit {
            violations.append(String(format: "%@ target score %.4f > %.4f", stageLabel, delta.maxTargetScore, targetLimit))
        }
        if delta.maxResurrectionDelta > resurrectionLimit {
            violations.append(String(format: "%@ resurrection delta %.4f > %.4f", stageLabel, delta.maxResurrectionDelta, resurrectionLimit))
        }
    }

    private func formatPct(_ value: Double?) -> String {
        guard let value else { return "n/a" }
        return String(format: "%.2f%%", value * 100.0)
    }

    private func formatSignedInt(_ value: Int64) -> String {
        value >= 0 ? "+\(value)" : "\(value)"
    }
}
