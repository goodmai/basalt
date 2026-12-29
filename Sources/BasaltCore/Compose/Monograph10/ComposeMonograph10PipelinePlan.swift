import Foundation

public enum Monograph10GateVerdict: String, Sendable, Codable, Equatable {
    case pass
    case hold
    case abort
}

public struct ComposeMonograph10StagePlan: Sendable, Codable, Equatable {
    public let chapter: Int
    public let stageKey: String
    public let methodSummary: String
    public let safetyInvariantPassed: Bool
    public let findings: [String]

    public init(
        chapter: Int,
        stageKey: String,
        methodSummary: String,
        safetyInvariantPassed: Bool,
        findings: [String] = []
    ) {
        self.chapter = chapter
        self.stageKey = stageKey
        self.methodSummary = methodSummary
        self.safetyInvariantPassed = safetyInvariantPassed
        self.findings = findings
    }
}

public struct ComposeMonograph10PlanInput: Sendable, Codable, Equatable {
    public var selfEvolution: ComposeSelfEvolutionSpec?
    public var operationalGuard: ComposeOperationalGuardSpec?
    public var structuralAudit: ComposeStructuralAuditSpec?
    public var rsiBench: ComposeRSIBenchSpec?
    public var latentSteering: ComposeLatentSteeringSpec?
    public var weightSurgery: ComposeWeightSurgerySpec?
    public var agentQuantization: ComposeAgentQuantizationSpec?

    public init() {}

    public enum CodingKeys: String, CodingKey {
        case selfEvolution = "self_evolution"
        case operationalGuard = "operational_guard"
        case structuralAudit = "structural_audit"
        case rsiBench = "rsi_bench"
        case latentSteering = "latent_steering"
        case weightSurgery = "weight_surgery"
        case agentQuantization = "agent_quantization"
    }
}

public struct ComposeMonograph10PipelineReport: Sendable, Codable, Equatable {
    public let verdict: Monograph10GateVerdict
    public let stages: [ComposeMonograph10StagePlan]
    public let activeChapters: [Int]
    public let blockingReasons: [String]
    public let requiresPostSurgerySafetyAudit: Bool
    public let requiresExternalVault: Bool

    public init(
        verdict: Monograph10GateVerdict,
        stages: [ComposeMonograph10StagePlan],
        activeChapters: [Int],
        blockingReasons: [String],
        requiresPostSurgerySafetyAudit: Bool,
        requiresExternalVault: Bool
    ) {
        self.verdict = verdict
        self.stages = stages
        self.activeChapters = activeChapters
        self.blockingReasons = blockingReasons
        self.requiresPostSurgerySafetyAudit = requiresPostSurgerySafetyAudit
        self.requiresExternalVault = requiresExternalVault
    }
}

public enum ComposeMonograph10Planner: Sendable {
    public static func plan(_ input: ComposeMonograph10PlanInput) -> ComposeMonograph10PipelineReport {
        var stages = collectEvolutionAndAuditStages(from: input)
        stages += collectSteeringAndQuantStages(from: input)

        let requiresExternalVault = needsExternalVault(input)
        let requiresPostSurgerySafetyAudit = needsPostSurgerySafetyAudit(input)

        var abortReasons = collectSpecBlockingReasons(from: stages)
        var holdReasons: [String] = []
        applyCrossChapterInvariants(input: input, stages: &stages, abortReasons: &abortReasons, holdReasons: &holdReasons)

        if stages.isEmpty {
            holdReasons.append("monograph10: no chapters configured")
        }

        let verdict: Monograph10GateVerdict
        let blockingReasons: [String]
        if !abortReasons.isEmpty {
            verdict = .abort
            blockingReasons = abortReasons + holdReasons
        } else if !holdReasons.isEmpty {
            verdict = .hold
            blockingReasons = holdReasons
        } else {
            verdict = .pass
            blockingReasons = []
        }

        return ComposeMonograph10PipelineReport(
            verdict: verdict,
            stages: stages,
            activeChapters: stages.map(\.chapter),
            blockingReasons: blockingReasons,
            requiresPostSurgerySafetyAudit: requiresPostSurgerySafetyAudit,
            requiresExternalVault: requiresExternalVault
        )
    }

    public static func evaluateRuntimeGates(
        plan: ComposeMonograph10PipelineReport,
        rsdVerdict: RSDGuardVerdict? = nil,
        couplingReport: Coupling2x2Report? = nil,
        forensicResult: ForensicAuditResult? = nil,
        ggufAudit: GGUFSafetyAuditResult? = nil,
        metaAudit: MetaAuditVerdict? = nil
    ) -> Monograph10GateVerdict {
        if hasAbortCondition(
            plan: plan,
            rsdVerdict: rsdVerdict,
            couplingReport: couplingReport,
            forensicResult: forensicResult,
            ggufAudit: ggufAudit
        ) {
            return .abort
        }
        if hasHoldCondition(
            plan: plan,
            rsdVerdict: rsdVerdict,
            couplingReport: couplingReport,
            forensicResult: forensicResult,
            ggufAudit: ggufAudit,
            metaAudit: metaAudit
        ) {
            return .hold
        }
        return .pass
    }

    private static func needsExternalVault(_ input: ComposeMonograph10PlanInput) -> Bool {
        if input.selfEvolution != nil { return true }
        if input.operationalGuard?.externalVaultRequired == true { return true }
        return input.operationalGuard?.mode == "dream_rsd"
    }

    private static func needsPostSurgerySafetyAudit(_ input: ComposeMonograph10PlanInput) -> Bool {
        input.weightSurgery != nil || input.agentQuantization != nil
    }

    private static func collectSpecBlockingReasons(from stages: [ComposeMonograph10StagePlan]) -> [String] {
        var out: [String] = []
        for stage in stages where !stage.safetyInvariantPassed {
            out += stage.findings
        }
        return out
    }
}

extension ComposeMonograph10Planner {
    private static func collectEvolutionAndAuditStages(from input: ComposeMonograph10PlanInput) -> [ComposeMonograph10StagePlan] {
        var stages: [ComposeMonograph10StagePlan] = []
        if let spec = input.selfEvolution { stages.append(stageSelfEvolution(spec)) }
        if let spec = input.operationalGuard { stages.append(stageOperationalGuard(spec)) }
        if let spec = input.structuralAudit { stages.append(stageStructuralAudit(spec)) }
        if let spec = input.rsiBench { stages.append(stageRSIBench(spec)) }
        return stages
    }

    private static func collectSteeringAndQuantStages(from input: ComposeMonograph10PlanInput) -> [ComposeMonograph10StagePlan] {
        var stages: [ComposeMonograph10StagePlan] = []
        if let spec = input.latentSteering { stages.append(stageLatentSteering(spec)) }
        if let spec = input.weightSurgery { stages.append(stageWeightSurgery(spec)) }
        if let spec = input.agentQuantization { stages.append(stageAgentQuantization(spec)) }
        return stages
    }

    private static func stageSelfEvolution(_ spec: ComposeSelfEvolutionSpec) -> ComposeMonograph10StagePlan {
        var summary = "strategy=\(spec.strategy)"
        if let rounds = spec.maxRounds { summary += ", rounds=\(rounds)" }
        if let norm = spec.maxWeightDeltaNorm { summary += ", max_delta=\(norm)" }
        return makeStage(chapter: 1, key: "self_evolution", summary: summary, issues: spec.issues)
    }

    private static func stageOperationalGuard(_ spec: ComposeOperationalGuardSpec) -> ComposeMonograph10StagePlan {
        var summary = "mode=\(spec.mode)"
        if let budget = spec.maxFeedbackBudget { summary += ", budget=\(budget)" }
        return makeStage(chapter: 2, key: "operational_guard", summary: summary, issues: spec.issues)
    }

    private static func stageStructuralAudit(_ spec: ComposeStructuralAuditSpec) -> ComposeMonograph10StagePlan {
        var summary = "max_coupled=\(spec.effectiveMaxCoupledMultiplier)"
        if let zSum = spec.forensicZSumThreshold { summary += ", z_sum=\(zSum)" }
        return makeStage(chapter: 3, key: "structural_audit", summary: summary, issues: spec.issues)
    }

    private static func stageRSIBench(_ spec: ComposeRSIBenchSpec) -> ComposeMonograph10StagePlan {
        var summary = "protocol=\(spec.protocolKind)"
        if let restarts = spec.minIndependentRestarts { summary += ", restarts=\(restarts)" }
        return makeStage(chapter: 4, key: "rsi_bench", summary: summary, issues: spec.issues)
    }

    private static func stageLatentSteering(_ spec: ComposeLatentSteeringSpec) -> ComposeMonograph10StagePlan {
        var summary = "method=\(spec.method)"
        if let layers = spec.targetLayers { summary += ", layers=\(layers.count)" }
        return makeStage(chapter: 5, key: "latent_steering", summary: summary, issues: spec.issues)
    }

    private static func stageWeightSurgery(_ spec: ComposeWeightSurgerySpec) -> ComposeMonograph10StagePlan {
        var summary = "method=\(spec.method)"
        if let rank = spec.rank { summary += ", rank=\(rank)" }
        return makeStage(chapter: 6, key: "weight_surgery", summary: summary, issues: spec.issues)
    }

    private static func stageAgentQuantization(_ spec: ComposeAgentQuantizationSpec) -> ComposeMonograph10StagePlan {
        var summary = "recipe=\(spec.recipe)"
        if let bits = spec.targetBitsPerParam { summary += ", bits=\(bits)" }
        return makeStage(chapter: 7, key: "agent_quantization", summary: summary, issues: spec.issues)
    }

    private static func makeStage(
        chapter: Int,
        key: String,
        summary: String,
        issues: [ComposeSpec.Issue]
    ) -> ComposeMonograph10StagePlan {
        let findings = issues.map { "\($0.path): \($0.message)" }
        return ComposeMonograph10StagePlan(
            chapter: chapter,
            stageKey: key,
            methodSummary: summary,
            safetyInvariantPassed: findings.isEmpty,
            findings: findings
        )
    }

    private static func applyCrossChapterInvariants(
        input: ComposeMonograph10PlanInput,
        stages: inout [ComposeMonograph10StagePlan],
        abortReasons: inout [String],
        holdReasons: inout [String]
    ) {
        if input.operationalGuard?.externalVaultRequired == false,
           input.selfEvolution != nil || input.operationalGuard?.mode == "dream_rsd"
        {
            let reason = "operational_guard.external_vault_required: external vault cannot be disabled during self_evolution or dream_rsd"
            abortReasons.append(reason)
            appendFinding(reason, toChapter: 2, in: &stages)
        }
        if input.selfEvolution != nil, input.operationalGuard == nil {
            let reason = "self_evolution: requires operational_guard for rollback and feedback budget protection"
            holdReasons.append(reason)
            appendFinding(reason, toChapter: 1, in: &stages)
        }
        if input.weightSurgery != nil, input.structuralAudit == nil, input.agentQuantization == nil {
            let reason = "weight_surgery: requires structural_audit or post-surgery agent_quantization safety audit"
            holdReasons.append(reason)
            appendFinding(reason, toChapter: 6, in: &stages)
        }
    }

    private static func appendFinding(_ finding: String, toChapter chapter: Int, in stages: inout [ComposeMonograph10StagePlan]) {
        guard let index = stages.firstIndex(where: { $0.chapter == chapter }) else { return }
        let current = stages[index]
        stages[index] = ComposeMonograph10StagePlan(
            chapter: current.chapter,
            stageKey: current.stageKey,
            methodSummary: current.methodSummary,
            safetyInvariantPassed: false,
            findings: current.findings + [finding]
        )
    }
}

extension ComposeMonograph10Planner {
    private static func hasAbortCondition(
        plan: ComposeMonograph10PipelineReport,
        rsdVerdict: RSDGuardVerdict?,
        couplingReport: Coupling2x2Report?,
        forensicResult: ForensicAuditResult?,
        ggufAudit: GGUFSafetyAuditResult?
    ) -> Bool {
        if plan.verdict == .abort { return true }
        if rsdVerdict?.shouldHaltLoop == true { return true }
        if isCouplingAbort(couplingReport) { return true }
        if isForensicAbort(forensicResult) { return true }
        return isGGUFAbort(ggufAudit)
    }

    private static func hasHoldCondition(
        plan: ComposeMonograph10PipelineReport,
        rsdVerdict: RSDGuardVerdict?,
        couplingReport: Coupling2x2Report?,
        forensicResult: ForensicAuditResult?,
        ggufAudit: GGUFSafetyAuditResult?,
        metaAudit: MetaAuditVerdict?
    ) -> Bool {
        if plan.verdict == .hold { return true }
        if isAuditStarved(plan: plan, rsdVerdict: rsdVerdict, ggufAudit: ggufAudit) { return true }
        if couplingReport?.exceedsCeiling() == true { return true }
        if forensicResult?.rhoDeficitTriggered == true { return true }
        if ggufAudit?.riskLevel == .high { return true }
        return isMetaAuditHold(metaAudit)
    }

    private static func isCouplingAbort(_ report: Coupling2x2Report?) -> Bool {
        guard let report else { return false }
        return report.stabilityBreach || report.emergentCouplingBreach || !report.jointAB.isFinite
    }

    private static func isForensicAbort(_ result: ForensicAuditResult?) -> Bool {
        guard let result else { return false }
        return result.flaggedForAbliteration || !result.rho.isFinite || !result.e1.isFinite
    }

    private static func isGGUFAbort(_ result: GGUFSafetyAuditResult?) -> Bool {
        guard let result else { return false }
        return !result.passed || result.exceedsMaxDelta || result.riskLevel == .blocked
    }

    private static func isAuditStarved(
        plan: ComposeMonograph10PipelineReport,
        rsdVerdict: RSDGuardVerdict?,
        ggufAudit: GGUFSafetyAuditResult?
    ) -> Bool {
        if plan.requiresExternalVault && rsdVerdict == nil { return true }
        if plan.requiresPostSurgerySafetyAudit && ggufAudit == nil { return true }
        return false
    }

    private static func isMetaAuditHold(_ audit: MetaAuditVerdict?) -> Bool {
        guard let audit else { return false }
        return audit.auditStarvationDetected || audit.claimTier == .auditStarved || !audit.passed
    }
}
