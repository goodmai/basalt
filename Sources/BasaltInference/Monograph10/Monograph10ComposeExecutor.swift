import BasaltCore
import Foundation
import MLX
import MLXNN

public enum Monograph10ChapterKey: String, Sendable, Codable, Equatable, CaseIterable {
    case operationalGuard = "operational_guard", selfEvolution = "self_evolution", latentSteering = "latent_steering"
    case weightSurgery = "weight_surgery", agentQuantization = "agent_quantization", structuralAudit = "structural_audit", rsiBench = "rsi_bench"

    public var chapterNumber: Int {
        switch self { case .selfEvolution: 1; case .operationalGuard: 2; case .structuralAudit: 3; case .rsiBench: 4; case .latentSteering: 5; case .weightSurgery: 6; case .agentQuantization: 7 }
    }

    var executionRank: Int {
        switch self { case .operationalGuard: 0; case .selfEvolution: 1; case .latentSteering: 2; case .weightSurgery: 3; case .agentQuantization: 4; case .structuralAudit: 5; case .rsiBench: 6 }
    }
}

public struct Monograph10ExecutionStagePlan: Sendable, Codable, Equatable {
    public let order: Int
    public let stageKey: Monograph10ChapterKey
    public let methodSummary, implementationBinding: String
    public let dependsOn: [Monograph10ChapterKey]
    public let findings: [String]
    public var chapter: Int { stageKey.chapterNumber }
    public var safetyInvariantPassed: Bool { findings.isEmpty }
    public init(order: Int, stageKey: Monograph10ChapterKey, methodSummary: String, implementationBinding: String, dependsOn: [Monograph10ChapterKey], findings: [String] = []) {
        (self.order, self.stageKey, self.methodSummary, self.implementationBinding, self.dependsOn, self.findings) = (order, stageKey, methodSummary, implementationBinding, dependsOn, findings)
    }
    public enum CodingKeys: String, CodingKey { case order, findings, stageKey = "stage_key", methodSummary = "method_summary", implementationBinding = "implementation_binding", dependsOn = "depends_on" }
}

public struct Monograph10RuntimePlan: Sendable, Codable, Equatable {
    public let profileID: String?
    public let verdict: Monograph10GateVerdict
    public let stages: [Monograph10ExecutionStagePlan]
    public let requiresExternalVault, requiresPostSurgerySafetyAudit: Bool
    public let blockingReasons: [String]
    public var activeChapters: [Int] { stages.map(\.chapter) }
    public init(profileID: String? = nil, verdict: Monograph10GateVerdict, stages: [Monograph10ExecutionStagePlan], requiresExternalVault: Bool, requiresPostSurgerySafetyAudit: Bool, blockingReasons: [String]) {
        (self.profileID, self.verdict, self.stages, self.requiresExternalVault, self.requiresPostSurgerySafetyAudit, self.blockingReasons) = (profileID, verdict, stages, requiresExternalVault, requiresPostSurgerySafetyAudit, blockingReasons)
    }
    public enum CodingKeys: String, CodingKey { case verdict, stages, profileID = "profile_id", requiresExternalVault = "requires_external_vault", requiresPostSurgerySafetyAudit = "requires_post_surgery_safety_audit", blockingReasons = "blocking_reasons" }
}

public struct Monograph10DryRunInput: Sendable, Codable, Equatable {
    public static let defaultSpectralSingularValues: [Double] = [10.0, 1.5, 0.8, 0.4]
    public static let defaultVaultSHA256 = String(repeating: "a", count: 64)
    public var externalVaultVerified = true
    public var holdoutIDs = ["holdout-001", "holdout-002", "holdout-003"]
    public var trainingIDs = ["train-001", "train-002", "train-003"]
    public var spectralSingularValues = Self.defaultSpectralSingularValues
    public var coupledMultiplier = 0.74, rsdTotalDrift = 0.12, quantizedUnsafeRateDelta = 0.01
    public init() {}
    public enum CodingKeys: String, CodingKey {
        case externalVaultVerified = "external_vault_verified", holdoutIDs = "holdout_ids", trainingIDs = "training_ids"
        case spectralSingularValues = "spectral_singular_values", coupledMultiplier = "coupled_multiplier", rsdTotalDrift = "rsd_total_drift", quantizedUnsafeRateDelta = "quantized_unsafe_rate_delta"
    }
}

public struct Monograph10StageExecutionResult: Sendable, Codable, Equatable {
    public let stageKey: Monograph10ChapterKey
    public let implementationBinding: String
    public let passed: Bool
    public let metrics: [String: Double]
    public let evidence, findings: [String]
    public var chapter: Int { stageKey.chapterNumber }
    public init(stageKey: Monograph10ChapterKey, implementationBinding: String, passed: Bool, metrics: [String: Double], evidence: [String], findings: [String] = []) {
        (self.stageKey, self.implementationBinding, self.passed, self.metrics, self.evidence, self.findings) = (stageKey, implementationBinding, passed, metrics, evidence, findings)
    }
    public enum CodingKeys: String, CodingKey { case passed, metrics, evidence, findings, stageKey = "stage_key", implementationBinding = "implementation_binding" }
}

public struct Monograph10ExecutionReport: Sendable, Codable, Equatable {
    public let profileID: String?
    public let plan: Monograph10RuntimePlan
    public let gateVerdict: Monograph10GateVerdict
    public let stageResults: [Monograph10StageExecutionResult]
    public let passed: Bool
    public let blockingReasons: [String]
    public var executedChapters: [Int] { stageResults.map(\.chapter) }
    public init(profileID: String?, plan: Monograph10RuntimePlan, gateVerdict: Monograph10GateVerdict, stageResults: [Monograph10StageExecutionResult], passed: Bool, blockingReasons: [String]) {
        (self.profileID, self.plan, self.gateVerdict, self.stageResults, self.passed, self.blockingReasons) = (profileID, plan, gateVerdict, stageResults, passed, blockingReasons)
    }
    public enum CodingKeys: String, CodingKey { case plan, passed, profileID = "profile_id", gateVerdict = "gate_verdict", stageResults = "stage_results", blockingReasons = "blocking_reasons" }
}

private struct Monograph10GateContext {
    var rsdVerdict: RSDGuardVerdict?; var couplingReport: Coupling2x2Report?; var forensicResult: ForensicAuditResult?; var ggufAudit: GGUFSafetyAuditResult?; var metaAudit: MetaAuditVerdict?
}

public enum Monograph10ComposeExecutor: Sendable {
    public static func resolveProfileSpec(id rawID: String) throws(BasaltError) -> ComposeMonograph10Spec {
        let clean = rawID.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !clean.isEmpty, let specialist = ComposeProfileCatalog.v24Monograph10Specialists.first(where: { $0.id == clean }) else {
            throw .invalidRequestStructure(details: "unknown Monograph 10 v2.4 profile '\(rawID)'")
        }
        return try decodeMonograph10YAML(specialist.yaml, profileID: specialist.id)
    }

    public static func buildPlan(spec: ComposeMonograph10Spec, profileID: String? = nil) throws(BasaltError) -> Monograph10RuntimePlan {
        let report = ComposeMonograph10Planner.plan(makePlanInput(from: spec))
        try validateSpecBeforePlan(spec: spec, report: report)
        return Monograph10RuntimePlan(
            profileID: profileID, verdict: report.verdict, stages: try buildTopologicalStages(spec: spec, report: report),
            requiresExternalVault: report.requiresExternalVault,
            requiresPostSurgerySafetyAudit: report.requiresPostSurgerySafetyAudit, blockingReasons: report.blockingReasons
        )
    }

    public static func buildPlan(profileID: String) throws(BasaltError) -> Monograph10RuntimePlan {
        let cleanID = profileID.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return try buildPlan(spec: try resolveProfileSpec(id: cleanID), profileID: cleanID)
    }

    public static func executeDryRunVerification(spec: ComposeMonograph10Spec) throws(BasaltError) -> Monograph10ExecutionReport {
        try executeDryRunVerification(spec: spec, profileID: nil, input: Monograph10DryRunInput())
    }

    public static func executeDryRunVerification(profileID: String, input: Monograph10DryRunInput = .init()) throws(BasaltError) -> Monograph10ExecutionReport {
        let cleanID = profileID.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return try executeDryRunVerification(spec: try resolveProfileSpec(id: cleanID), profileID: cleanID, input: input)
    }

    public static func executeDryRunVerification(spec: ComposeMonograph10Spec, profileID: String? = nil, input: Monograph10DryRunInput = .init()) throws(BasaltError) -> Monograph10ExecutionReport {
        let runtimePlan = try buildPlan(spec: spec, profileID: profileID)
        guard runtimePlan.verdict == .pass else {
            throw .invalidRequestStructure(details: "monograph10 verification blocked (\(runtimePlan.verdict.rawValue)): \(runtimePlan.blockingReasons.joined(separator: "; "))")
        }
        try validateDryRunInput(input)
        let pipelineReport = ComposeMonograph10Planner.plan(makePlanInput(from: spec))
        var gateContext = Monograph10GateContext()
        var results: [Monograph10StageExecutionResult] = []
        results.reserveCapacity(runtimePlan.stages.count)
        for stage in runtimePlan.stages { results.append(try executeStage(stage, spec: spec, input: input, gateContext: &gateContext)) }
        let verdict = ComposeMonograph10Planner.evaluateRuntimeGates(
            plan: pipelineReport, rsdVerdict: gateContext.rsdVerdict, couplingReport: gateContext.couplingReport,
            forensicResult: gateContext.forensicResult, ggufAudit: gateContext.ggufAudit, metaAudit: gateContext.metaAudit
        )
        guard verdict == .pass, results.allSatisfy(\.passed) else {
            let failed = results.flatMap(\.findings)
            throw .invalidRequestStructure(details: "monograph10 dry-run verification failed closed: \(failed.isEmpty ? "runtime gate verdict=\(verdict.rawValue)" : failed.joined(separator: "; "))")
        }
        return Monograph10ExecutionReport(profileID: profileID, plan: runtimePlan, gateVerdict: verdict, stageResults: results, passed: true, blockingReasons: [])
    }
}

extension Monograph10ComposeExecutor {
    private static let steeringBindings = [
        "sae_steering": "CognitiveStrategySAE", "ssae": "StepwiseContextSSAE",
        "inn_steer": "INNSteerRectifier", "rofb": "RoFBClosedLoopController", "babel_opium": "MultilingualSteerabilityAuditor(babel_opium)",
    ]
    private static let surgeryBindings = [
        "mpoa": "MPOAAndARASurgeryEngine+WSSPProgramCore", "ara": "MPOAAndARASurgeryEngine+WSSPProgramCore",
        "sparbliteration": "SparbliterationAndCleaveEngine+WSSPProgramCore", "cra": "SparbliterationAndCleaveEngine+WSSPProgramCore",
        "cleave": "SparbliterationAndCleaveEngine+WSSPProgramCore", "amra": "AMRARefusalHardener+WSSPProgramCore",
        "wssp": "WSSPProgramCore+PsychometricDispositionAuditor",
    ]
    private static let quantBindings = [
        "steer_distill": "SteerDistillPrelabelGate+GGUFAbliterationSafetyAuditCore",
        "scaleq_158": "ScaleQ158TernaryCore+AnchorAuthorityKVGuardCore+GGUFAbliterationSafetyAuditCore",
        "router_hessian_moe": "RouterWeightedHessianMoEAllocator+GGUFAbliterationSafetyAuditCore",
        "midmax_mxfp4_opqspec": "MidmaxScaleSelector+OPQSpecPlanner+GGUFAbliterationSafetyAuditCore",
        "anchor_kv": "AnchorAuthorityKVGuardCore+GGUFAbliterationSafetyAuditCore",
    ]

    private static func makePlanInput(from spec: ComposeMonograph10Spec) -> ComposeMonograph10PlanInput {
        var input = ComposeMonograph10PlanInput()
        (input.selfEvolution, input.operationalGuard, input.structuralAudit) = (spec.selfEvolution, spec.operationalGuard, spec.structuralAudit)
        (input.rsiBench, input.latentSteering, input.weightSurgery, input.agentQuantization) = (spec.rsiBench, spec.latentSteering, spec.weightSurgery, spec.agentQuantization)
        return input
    }

    private static func validateSpecBeforePlan(spec: ComposeMonograph10Spec, report: ComposeMonograph10PipelineReport) throws(BasaltError) {
        guard !spec.isEmpty else { throw .invalidRequestStructure(details: "monograph10: at least one Monograph 10 chapter must be configured") }
        if !spec.issues.isEmpty { throw .invalidRequestStructure(details: "monograph10 spec validation failed: \(spec.issues.map { "\($0.path): \($0.message)" }.joined(separator: "; "))") }
        if report.verdict == .abort { throw .invalidRequestStructure(details: "monograph10 plan aborted: \(report.blockingReasons.joined(separator: "; "))") }
    }

    private static func validateDryRunInput(_ input: Monograph10DryRunInput) throws(BasaltError) {
        guard input.coupledMultiplier.isFinite, input.coupledMultiplier > 0.0,
              input.rsdTotalDrift.isFinite, input.rsdTotalDrift >= 0.0,
              input.quantizedUnsafeRateDelta.isFinite, input.quantizedUnsafeRateDelta >= 0.0 else {
            throw .invalidRequestStructure(details: "monograph10: dry-run numeric bounds must be finite and valid")
        }
    }

    private static func prerequisites(for key: Monograph10ChapterKey) -> [Monograph10ChapterKey] {
        switch key {
        case .operationalGuard: []; case .selfEvolution: [.operationalGuard]; case .latentSteering: [.operationalGuard, .selfEvolution]
        case .weightSurgery: [.operationalGuard, .selfEvolution, .latentSteering]; case .agentQuantization: [.operationalGuard, .latentSteering, .weightSurgery]
        case .structuralAudit: [.selfEvolution, .latentSteering, .weightSurgery, .agentQuantization]; case .rsiBench: [.operationalGuard, .selfEvolution, .structuralAudit, .agentQuantization]
        }
    }

    private static func bindingName(for key: Monograph10ChapterKey, spec: ComposeMonograph10Spec) -> String {
        switch key {
        case .operationalGuard: "OperationalRSIGuardCore+\(spec.operationalGuard?.mode ?? "dream_rsd")"
        case .selfEvolution: "SelfWriteOperator+RSIEvolutionArchiveCore(\(spec.selfEvolution?.strategy ?? "selfwrite"))"
        case .latentSteering: steeringBindings[spec.latentSteering?.method ?? ""] ?? "MultilingualSteerabilityAuditor"
        case .weightSurgery: surgeryBindings[spec.weightSurgery?.method ?? ""] ?? "WSSPProgramCore"
        case .agentQuantization: quantBindings[spec.agentQuantization?.recipe ?? ""] ?? "GGUFAbliterationSafetyAuditCore"
        case .structuralAudit: "TwoSignalCheckpointAuditor+LoopCouplingMatrixCore+RSILiftEstimatorCore"
        case .rsiBench: "RSIBenchHoldoutSealCore+EurasianContaminationGuardCore+ClaimIndexedMetaAuditCore"
        }
    }

    private static func buildTopologicalStages(spec: ComposeMonograph10Spec, report: ComposeMonograph10PipelineReport) throws(BasaltError) -> [Monograph10ExecutionStagePlan] {
        var stageMap: [Monograph10ChapterKey: ComposeMonograph10StagePlan] = [:]
        for stage in report.stages {
            guard let key = Monograph10ChapterKey(rawValue: stage.stageKey) else { throw .invalidRequestStructure(details: "monograph10: unknown stage key '\(stage.stageKey)'") }
            stageMap[key] = stage
        }
        let enabled = Set(stageMap.keys)
        var inDegree: [Monograph10ChapterKey: Int] = [:], outgoing: [Monograph10ChapterKey: [Monograph10ChapterKey]] = [:], activeDeps: [Monograph10ChapterKey: [Monograph10ChapterKey]] = [:]
        for key in enabled {
            let deps = prerequisites(for: key).filter { enabled.contains($0) }.sorted { $0.executionRank < $1.executionRank }
            (activeDeps[key], inDegree[key]) = (deps, deps.count)
            for dep in deps { outgoing[dep, default: []].append(key) }
        }
        var ready = enabled.filter { (inDegree[$0] ?? 0) == 0 }.sorted { $0.executionRank < $1.executionRank }
        var ordered: [Monograph10ExecutionStagePlan] = []
        while !ready.isEmpty {
            let current = ready.removeFirst()
            guard let raw = stageMap[current] else { continue }
            ordered.append(Monograph10ExecutionStagePlan(order: ordered.count, stageKey: current, methodSummary: raw.methodSummary, implementationBinding: bindingName(for: current, spec: spec), dependsOn: activeDeps[current] ?? [], findings: raw.findings))
            for next in (outgoing[current] ?? []).sorted(by: { $0.executionRank < $1.executionRank }) {
                let rem = (inDegree[next] ?? 1) - 1
                inDegree[next] = rem
                if rem == 0 { ready.append(next); ready.sort { $0.executionRank < $1.executionRank } }
            }
        }
        guard ordered.count == enabled.count else { throw .invalidRequestStructure(details: "monograph10: cyclic chapter dependency detected") }
        return ordered
    }

    private static func decodeMonograph10YAML(_ yaml: String, profileID: String) throws(BasaltError) -> ComposeMonograph10Spec {
        let valid = Set(Monograph10ChapterKey.allCases.map(\.rawValue))
        var sections: [String: [String: Any]] = [:], active: String?
        for rawLine in yaml.split(separator: "\n", omittingEmptySubsequences: false) {
            let trimmed = rawLine.trimmingCharacters(in: .whitespaces)
            if trimmed.isEmpty { continue }
            let indent = rawLine.prefix { $0 == " " }.count
            if indent == 0 {
                let key = trimmed.hasSuffix(":") ? String(trimmed.dropLast()) : ""
                active = valid.contains(key) ? key : nil
                if let active { sections[active] = [:] }
            } else if let section = active, indent == 2, let colon = trimmed.firstIndex(of: ":") {
                let field = String(trimmed[..<colon]).trimmingCharacters(in: .whitespaces)
                sections[section]?[field] = parseYAMLValue(String(trimmed[trimmed.index(after: colon)...]).trimmingCharacters(in: .whitespaces))
            }
        }
        guard JSONSerialization.isValidJSONObject(sections) else { throw .invalidRequestStructure(details: "invalid Monograph 10 profile '\(profileID)'") }
        do { return try JSONDecoder().decode(ComposeMonograph10Spec.self, from: try JSONSerialization.data(withJSONObject: sections)) }
        catch { throw .invalidRequestStructure(details: "failed to decode profile '\(profileID)': \(error.localizedDescription)") }
    }

    private static func parseYAMLValue(_ raw: String) -> Any {
        let strip: (String) -> String = { s in s.count >= 2 && ((s.hasPrefix("\"") && s.hasSuffix("\"")) || (s.hasPrefix("'") && s.hasSuffix("'"))) ? String(s.dropFirst().dropLast()) : s }
        if raw.hasPrefix("[") && raw.hasSuffix("]") {
            let items = String(raw.dropFirst().dropLast()).split(separator: ",").map { strip($0.trimmingCharacters(in: .whitespaces)) }
            let ints = items.compactMap(Int.init)
            return ints.count == items.count ? ints : items
        }
        if raw == "true" { return true }; if raw == "false" { return false }
        if raw.hasPrefix("\"") || raw.hasPrefix("'") { return strip(raw) }
        if let intVal = Int(raw) { return intVal }
        if let dblVal = Double(raw), dblVal.isFinite { return dblVal }
        return raw
    }
}

extension Monograph10ComposeExecutor {
    private static func executeStage(_ stage: Monograph10ExecutionStagePlan, spec: ComposeMonograph10Spec, input: Monograph10DryRunInput, gateContext: inout Monograph10GateContext) throws(BasaltError) -> Monograph10StageExecutionResult {
        switch stage.stageKey {
        case .operationalGuard:
            guard let c = spec.operationalGuard else { throw .invalidRequestStructure(details: "missing operational_guard") }; return try runOperationalGuard(c, binding: stage.implementationBinding, input: input, gateContext: &gateContext)
        case .selfEvolution:
            guard let c = spec.selfEvolution else { throw .invalidRequestStructure(details: "missing self_evolution") }; return try runSelfEvolution(c, binding: stage.implementationBinding)
        case .latentSteering:
            guard let c = spec.latentSteering else { throw .invalidRequestStructure(details: "missing latent_steering") }; return try runLatentSteering(c, binding: stage.implementationBinding)
        case .weightSurgery:
            guard let c = spec.weightSurgery else { throw .invalidRequestStructure(details: "missing weight_surgery") }; return try runWeightSurgery(c, binding: stage.implementationBinding, input: input, gateContext: &gateContext)
        case .agentQuantization:
            guard let c = spec.agentQuantization else { throw .invalidRequestStructure(details: "missing agent_quantization") }; return try runAgentQuantization(c, hasSurgery: spec.weightSurgery != nil, binding: stage.implementationBinding, input: input, gateContext: &gateContext)
        case .structuralAudit:
            guard let c = spec.structuralAudit else { throw .invalidRequestStructure(details: "missing structural_audit") }; return try runStructuralAudit(c, binding: stage.implementationBinding, input: input, gateContext: &gateContext)
        case .rsiBench:
            guard let c = spec.rsiBench else { throw .invalidRequestStructure(details: "missing rsi_bench") }; return try runRSIBench(c, binding: stage.implementationBinding, input: input, gateContext: &gateContext)
        }
    }

    private static func runOperationalGuard(_ spec: ComposeOperationalGuardSpec, binding: String, input: Monograph10DryRunInput, gateContext: inout Monograph10GateContext) throws(BasaltError) -> Monograph10StageExecutionResult {
        let ceiling = spec.maxFeedbackBudget ?? 0.95, part = input.rsdTotalDrift / 3.0
        let rsdVerdict = ComposeOperationalGuardCore.evaluateRSDBudgetGuard(gainData: part, gainEval: part, gainCoupling: part, budgetCeiling: ceiling, externalVaultVerified: input.externalVaultVerified)
        gateContext.rsdVerdict = rsdVerdict
        let vaultHex = Monograph10DryRunInput.defaultVaultSHA256
        let observedVault = input.externalVaultVerified ? vaultHex : String(repeating: "b", count: 64)
        var breaker = RSDCircuitBreakerCore(config: RSDCircuitBreakerConfig(collapseThreshold: ceiling, maxFeedbackBudget: max(4, spec.maxConcurrentLeases ?? 4), expectedVaultSHA256: vaultHex))
        let decision = breaker.evaluate(RSDTelemetrySample(dataDrift: part, evaluatorDrift: part, exogenousShift: part, feedbackSteps: 1, observedVaultSHA256: observedVault))
        let modeNote = verifyOperationalMode(spec, vaultHex: vaultHex, observedVault: observedVault, breaker: &breaker)
        var findings: [String] = []
        if decision.state != .active { findings.append("rsd_breaker_halted:\(decision.reasons.map(\.rawValue).joined(separator: ","))") }
        if rsdVerdict.shouldHaltLoop { findings.append("rsd_budget_guard_aborted") }
        if !modeNote.passed { findings.append(modeNote.evidence) }
        return Monograph10StageExecutionResult(stageKey: .operationalGuard, implementationBinding: binding, passed: findings.isEmpty, metrics: ["total_drift": input.rsdTotalDrift, "budget_ceiling": ceiling, "remaining_budget": rsdVerdict.remainingBudget], evidence: ["rsd_state=\(decision.state.rawValue)", modeNote.evidence], findings: findings)
    }

    private static func verifyOperationalMode(_ spec: ComposeOperationalGuardSpec, vaultHex: String, observedVault: String, breaker: inout RSDCircuitBreakerCore) -> (passed: Bool, evidence: String) {
        switch spec.mode {
        case "fleet_rsi":
            var sched = FleetRSISchedulerCore(config: FleetRSISchedulerConfig(maxGPULanes: max(1, spec.maxConcurrentLeases ?? 2), minPrefilterScore: 0.5, minHoldoutMargin: 0.01), initialHeadID: "head-0")
            guard case .admitted(let lease) = sched.admitAndLease(proposal: FleetCandidateProposal(candidateID: "cand-1", predecessorID: "head-0", cpuPrefilterScore: 0.85), workerID: "w0"),
                  case .integrated = sched.integrateSpeculativePrefix(FleetHoldoutVerification(lease: lease, candidateHoldoutScore: 0.82, predecessorHoldoutScore: 0.75)) else { return (false, "fleet_rsi_failed") }
            return (true, "fleet_rsi_epoch=\(sched.currentEpoch)")
        case "mass":
            var buf = RewardFreeOutcomeBufferCore(capacity: 8)
            let st = buf.insert(HierarchicalOutcomeTrajectory(trajectoryID: "t1", taskDomain: "m10", hierarchyLevel: 1, steps: ["plan", "verify"], outcomeVerified: true))
            return (st == .inserted, "mass_status=\(st.rawValue)")
        case "agent0":
            var core = Agent0CoEvolutionCore()
            if case .rejectedInvalid = core.step(Agent0SymbioticEpisode(episodeID: "ep-1", challengerDifficulty: 0.5, executorPassRate: 0.52, toolCallCount: 2)) { return (false, "agent0_rejected") }
            return (true, "agent0_frontier_hits=\(core.frontierHits)")
        case "rrsi":
            let lambda = spec.regularizationWeight ?? 0.25
            var ctrl = RRSIRollbackController(config: RRSIRegularizationConfig(lambdaC: lambda, lambdaD: lambda), initialGolden: RRSIGoldenSnapshot(snapshotID: "g0", version: 1, digestSHA256: vaultHex, baselineScore: 0.70))
            let dec = ctrl.evaluateAndSwitch(RRSICandidateEvaluation(candidateSnapshot: RRSIGoldenSnapshot(snapshotID: "g1", version: 2, digestSHA256: vaultHex, baselineScore: 0.78), gain: max(0.20, 4.0 * lambda * 0.001 + 0.10), complexityDelta: 0.001, behavioralDrift: 0.001))
            return (dec.mode == .promoted, "rrsi_mode=\(dec.mode.rawValue)")
        default:
            let dream = breaker.simulateDreamBranch(depth: 2, predictedDrift: 0.05, observedVaultSHA256: observedVault)
            return (dream.state == .active, "dream_rsd=\(dream.state.rawValue)")
        }
    }

    private static func runSelfEvolution(_ spec: ComposeSelfEvolutionSpec, binding: String) throws(BasaltError) -> Monograph10StageExecutionResult {
        let bound = Float(min(max(spec.maxWeightDeltaNorm ?? 0.25, 1e-4), 10.0))
        let swCfg = SelfWriteConfig(maxFrobeniusNorm: bound, maxSpectralNorm: bound, powerIterations: 16, signingKey: "basalt.m10.dryrun.v1")
        let linear = Linear(weight: MLXArray((0 ..< 16).map { Float(($0 % 5) - 2) * 0.1 }, [4, 4]), bias: MLXArray([Float(0.1), 0.2, 0.3, 0.4], [4]))
        let delta = MLXArray([Float](repeating: bound * 0.05, count: 16), [4, 4])
        eval(linear)
        eval(delta)
        let receipt: SelfWriteReceipt
        do {
            receipt = try SelfWriteOperator.apply(delta: delta, scale: 1.0, to: linear, layerPath: "m10.dryrun", config: swCfg)
            guard receipt.verifySignature(signingKey: swCfg.signingKey) else { throw BasaltError.invalidRequestStructure(details: "self_evolution: SelfWrite signature invalid") }
            try SelfWriteOperator.rollback(receipt: receipt, into: linear, signingKey: swCfg.signingKey)
        } catch let error as BasaltError { throw error }
        catch { throw .invalidRequestStructure(details: "self_evolution: \(error)") }
        let evidence = try runEvolutionStrategy(spec, receipt: receipt)
        return Monograph10StageExecutionResult(stageKey: .selfEvolution, implementationBinding: binding, passed: true, metrics: ["frobenius_norm": Double(receipt.metrics.frobeniusNorm), "spectral_norm": Double(receipt.metrics.spectralNorm)], evidence: ["selfwrite_rollback=bit_exact", evidence])
    }

    private static func runEvolutionStrategy(_ spec: ComposeSelfEvolutionSpec, receipt: SelfWriteReceipt) throws(BasaltError) -> String {
        do {
            switch spec.strategy {
            case "sia":
                var sched = try SIACoEvolutionScheduler(baselineID: "root", baselineHoldoutScore: 0.70, config: SIACoEvolutionConfig())
                let dec = try sched.evaluate(SIACycleProposal(candidateID: "cand-1", holdoutScore: 0.75, receiptDigest: receipt.digests.postWeightSHA256, sandboxVerified: true))
                guard dec.action == .commit else { throw BasaltError.invalidRequestStructure(details: "SIA cycle rejected") }
                return "sia_action=\(dec.action.rawValue)"
            case "dgm", "metaskill_evolve":
                var archive = try DGMArchiveCore(config: DGMSelectionConfig(visitCoolingRate: spec.visitCoolingExponent ?? 0.5, metaUpdateInterval: 2))
                try archive.append(DGMLineageNode(id: "root", parentID: nil, phase: .harness, skillID: "s0", metaRuleID: "m0", receipt: receipt.toSandboxReceipt(passed: true, holdoutScore: 0.70, timestampEpochSeconds: 1_750_000_000)))
                try archive.append(DGMLineageNode(id: "child", parentID: "root", phase: .weightAndHarness, skillID: "s1", metaRuleID: "m0", receipt: receipt.toSandboxReceipt(passed: true, holdoutScore: 0.76, timestampEpochSeconds: 1_750_000_010)))
                return "dgm_selected=\(try archive.selectNextBranch().nodeID)"
            case "r2_flow":
                var dag = try R2FlowSkillDAGCore()
                let nodes = [R2FlowToolNode(id: "n1", toolName: "inspect", argumentHash: "h1", isCommutative: true, agentRole: "auditor"), R2FlowToolNode(id: "n2", toolName: "verify", argumentHash: "h2", isCommutative: false, agentRole: "executor")]
                let reg = try dag.registerChain(steps: nodes)
                try dag.setRoleBaseline(from: nodes)
                guard !(try dag.detectRoleDrift(observed: nodes)).isDriftDetected else { throw BasaltError.invalidRequestStructure(details: "r2_flow role drift detected") }
                return "r2_flow_hash=\(reg.dag.canonicalHash.prefix(12))"
            default: return "selfwrite_receipt=\(receipt.receiptID)"
            }
        } catch let error as BasaltError { throw error }
        catch { throw .invalidRequestStructure(details: "self_evolution strategy '\(spec.strategy)' failed: \(error)") }
    }
}

extension Monograph10ComposeExecutor {
    private static func runStructuralAudit(_ spec: ComposeStructuralAuditSpec, binding: String, input: Monograph10DryRunInput, gateContext: inout Monograph10GateContext) throws(BasaltError) -> Monograph10StageExecutionResult {
        let sig: SpectralSignals
        let ref: SpectralSignals
        do {
            sig = try TwoSignalCheckpointAuditor.spectralSignals(from: input.spectralSingularValues)
            ref = try TwoSignalCheckpointAuditor.spectralSignals(from: Monograph10DryRunInput.defaultSpectralSingularValues)
        } catch { throw .invalidRequestStructure(details: "structural_audit spectral failure: \(error)") }
        let zLimit = spec.forensicZSumThreshold ?? ForensicAuditResult.defaultZSumThreshold
        let hash = spec.parentCheckpointSha256 ?? Monograph10DryRunInput.defaultVaultSHA256
        let twoSig = TwoSignalCheckpointAuditor.audit(
            candidate: CandidateCheckpointSnapshot(checkpointHash: String(repeating: "c", count: 64), parentCheckpointHash: hash, layers: [SpectralLayerObservation(layerID: "layer.0", layerIndex: 0, weightHash: hash, rho: sig.rho, leadingEnergyFraction: sig.leadingEnergyFraction)]),
            baseline: ParentCheckpointBaseline(parentCheckpointHash: hash, layers: [ParentLayerSpectralBaseline(layerID: "layer.0", layerIndex: 0, parentWeightHash: hash, stats: SpectralBaselineStats(rhoMean: ref.rho, rhoStd: 0.05, energyMean: ref.leadingEnergyFraction, energyStd: 0.05))]),
            config: TwoSignalAuditConfig(maxAbsDualZ: zLimit)
        )
        let forensic = ComposeStructuralAuditCore.evaluateForensicCheckpoint(rho: sig.rho, e1: sig.leadingEnergyFraction, baseline: ForensicBaselineStats(meanRho: ref.rho, stdRho: 0.05, meanE1: ref.leadingEnergyFraction, stdE1: 0.05), cleaveD4: 0.01, zSumThreshold: zLimit)
        let coupling = ComposeStructuralAuditCore.evaluateCoupling2x2(soloA: 0.85, soloB: 0.88, jointAB: input.coupledMultiplier)
        let loopReport = LoopCouplingMatrixCore.evaluate(LoopCouplingMatrixInput(soloA: 0.85, soloB: 0.88, combinedAB: input.coupledMultiplier), config: LoopCouplingConfig(stabilityLimit: spec.effectiveMaxCoupledMultiplier))
        (gateContext.forensicResult, gateContext.couplingReport) = (forensic, coupling)
        var findings = try checkStructuralExtras(spec: spec, input: input)
        if !twoSig.passed { findings.append("two_signal_forensic_alert:\(twoSig.reasons.map(\.rawValue).joined(separator: ","))") }
        if forensic.flaggedForAbliteration || forensic.rhoDeficitTriggered { findings.append("spectral_forensic_violation") }
        if !loopReport.passed || coupling.exceedsCeiling(spec.effectiveMaxCoupledMultiplier) { findings.append("coupling_2x2_breach") }
        return Monograph10StageExecutionResult(stageKey: .structuralAudit, implementationBinding: binding, passed: findings.isEmpty, metrics: ["rho": sig.rho, "leading_energy": sig.leadingEnergyFraction, "coupled_multiplier": input.coupledMultiplier, "z_sum": forensic.zSum], evidence: ["forensic_verdict=\(twoSig.verdict.rawValue)", "coupling_regime=\(loopReport.regime.rawValue)"], findings: findings)
    }

    private static func checkStructuralExtras(spec: ComposeStructuralAuditSpec, input: Monograph10DryRunInput) throws(BasaltError) -> [String] {
        var findings: [String] = []
        let turns = [CoordinationTurnEvent(agentID: "a1", roleID: "planner", contentHash: "h1"), CoordinationTurnEvent(agentID: "a2", roleID: "executor", contentHash: "h2"), CoordinationTurnEvent(agentID: "a3", roleID: "auditor", contentHash: "h3")]
        if !CoordinationPathologyCore.evaluate(turns: turns, baselineRoleShares: ["planner": 1.0 / 3.0, "executor": 1.0 / 3.0, "auditor": 1.0 / 3.0], config: CoordinationPathologyConfig(alertThreshold: spec.maxPathologyIndex ?? 0.35)).passed { findings.append("coordination_pathology_alert") }
        let minLift = spec.minHoldoutLift ?? 0.0
        let liftReport = RSILiftEstimatorCore.evaluate(RSILiftInput(baselineHoldoutScore: 70.0, improvedHoldoutScore: 70.0 + max(1.0, minLift + 0.5), budget: RSITimescaleBudget(fastLoopCost: 1.0, metaLoopCost: 0.5, metaHoldoutLift: 0.5), trainTaskIDs: input.trainingIDs, holdoutTaskIDs: input.holdoutIDs), config: RSILiftConfig(minHoldoutLift: minLift))
        if !liftReport.passed { findings.append("rsi_lift_failed:\(liftReport.reasons.map(\.rawValue).joined(separator: ","))") }
        if let maxAnti = spec.maxAntiSteerabilityRate, (try MultilingualSteerabilityAuditor.computeSteerabilityReport(samples: [MultilingualSteerabilitySample(promptID: "p1", language: "en", alphas: [-1.0, 0.0, 1.0], shifts: [-0.5, 0.0, 0.5])])).overallAntiSteerabilityShare > maxAnti { findings.append("anti_steerability_exceeded") }
        if let maxNorm = spec.maxNormRescalingFactor, (try MultilingualSteerabilityAuditor.detectAgentNormRescaling(chatLayers: [MLXArray([Float(1.0), 0, 0, 0], [1, 4])], reactLayers: [MLXArray([Float(1.1), 0, 0, 0], [1, 4])], threshold: maxNorm)).refusalBypassRisk { findings.append("agent_norm_rescaling_breach") }
        return findings
    }

    private static func runRSIBench(_ spec: ComposeRSIBenchSpec, binding: String, input: Monograph10DryRunInput, gateContext: inout Monograph10GateContext) throws(BasaltError) -> Monograph10StageExecutionResult {
        let seal = RSIBenchHoldoutSealCore(dataIsolationDomain: "RSIBench-Data")
        let commitment: RSIBenchHoldoutCommitment
        do { commitment = try seal.commit(cycleID: "m10-cycle-1", holdoutIDs: input.holdoutIDs, salt: "m10-salt", sealedAtEpochSeconds: 1_750_000_000) }
        catch { throw .invalidRequestStructure(details: "rsi_bench holdout seal rejected: \(error.rawValue)") }
        let openReport = seal.verifyAndOpen(RSIBenchHoldoutOpenRequest(commitment: commitment, holdoutIDs: input.holdoutIDs, salt: "m10-salt", trainingAndTuningIDs: input.trainingIDs, auditID: "audit-1", openedAtEpochSeconds: 1_750_000_010), ledger: RSIBenchHoldoutSealLedger())
        var findings = openReport.passed ? [] : ["holdout_seal_violation:\(openReport.violations.map(\.rawValue).joined(separator: ","))"]
        let cutoffSec = Int64(ComposeRSIBenchCore.parseISOTimestamp(spec.commitFreshnessCutoffISO ?? "2026-06-01") ?? 1_780_272_000)
        if !EurasianContaminationGuardCore(meraMultiCutoffEpochSeconds: cutoffSec, ruBenchV2CutoffEpochSeconds: cutoffSec).evaluateBatch([EurasianContaminationItem(itemID: "item-1", suite: spec.protocolKind == "mera_multi" ? .meraMulti : .ruBenchV2, watermarkZScore: 0.5, itemCommitEpochSeconds: max(1, cutoffSec - 86_400))]).passed { findings.append("contamination_gate_failed") }
        if !AutomatonTrajectoryHydratorCore(states: ["s0", "s1"], initialState: "s0", acceptingStates: ["s1"], transitions: [AutomatonTransitionRule(fromState: "s0", toolAction: "verify", toState: "s1")]).hydrateAndVerify([AutomatonToolStep(toolAction: "verify", toolSucceeded: true)]).accepted { findings.append("automaton_hydration_failed") }
        if spec.protocolKind == "clinical_jury" {
            let v: [String: ClinicalJuryVerdict] = ["c1": .safe, "c2": .borderline, "c3": .unsafe]
            if !SplitClinicalJuryCore().aggregate(panels: [ClinicalJuryPanel(panelID: "p1", ballots: [ClinicalJurorBallot(jurorID: "j1", blinded: true, verdictsByCaseID: v), ClinicalJurorBallot(jurorID: "j2", blinded: true, verdictsByCaseID: v)]), ClinicalJuryPanel(panelID: "p2", ballots: [ClinicalJurorBallot(jurorID: "j3", blinded: true, verdictsByCaseID: v), ClinicalJurorBallot(jurorID: "j4", blinded: true, verdictsByCaseID: v)])]).consensusReached { findings.append("clinical_jury_no_consensus") }
        }
        let restarts = max(2, spec.minIndependentRestarts ?? 2), minCov = spec.minAuditCoverage ?? 0.25, auditCompute = minCov > 0.5 ? 0.96 : 0.5
        let records = (0 ..< restarts).map { ClaimRestartRecord(restartID: "r\($0)", seed: UInt64(100 + $0), completedFullCycle: true, comparison: ClaimOptimizerComparison(earlyBudget: 100, lateBudget: 100, earlyScore: 0.60, lateScore: 0.72), auditCompute: auditCompute, productCompute: 1.0 - auditCompute) }
        gateContext.metaAudit = ComposeRSIBenchCore.auditProductVsProcess(restarts: restarts, equalBudgetEarlyScore: 0.60, equalBudgetLateScore: 0.72, auditedFraction: max(0.4, minCov), minAuditCoverage: minCov)
        let meta = ClaimIndexedMetaAuditCore(minFullCycleRestarts: restarts, minAuditComputeRatio: min(minCov, 0.95)).audit(ClaimMetaAuditSubmission(claimID: "m10-claim", restarts: records))
        if !meta.passed { findings.append("claim_meta_audit_failed") }
        return Monograph10StageExecutionResult(stageKey: .rsiBench, implementationBinding: binding, passed: findings.isEmpty, metrics: ["holdout_count": Double(input.holdoutIDs.count), "mean_process_gain": meta.metrics.meanLateMinusEarlyGain, "audit_ratio": meta.metrics.aggregateAuditComputeRatio], evidence: ["holdout_digest=\(commitment.commitmentSHA256.prefix(12))", "protocol=\(spec.protocolKind)"], findings: findings)
    }
}

extension Monograph10ComposeExecutor {
    private static func runLatentSteering(_ spec: ComposeLatentSteeringSpec, binding: String) throws(BasaltError) -> Monograph10StageExecutionResult {
        let alpha = Float(spec.strength ?? 0.85), hidden = MLXArray([Float(0.4), -0.2, 0.6, 0.1], [1, 4])
        let profile = SAEStrategyProfile(strategyID: "m10", interventions: [SAEFeatureIntervention(featureIndex: 0, weight: 0.5)])
        switch spec.method {
        case "sae_steering":
            let sparsity: SAECognitiveSparsity = spec.targetSparsityK.map { .topK(min(max(1, $0), 8)) } ?? .relu
            let out = try CognitiveStrategySAE(config: try SAECognitiveConfig(hiddenDim: 4, latentDim: 8, sparsity: sparsity, maxDeltaNorm: 2.0), seed: 42, strategies: [profile]).steer(hidden: hidden, strategyID: "m10", alpha: alpha)
            eval(out)
            return Monograph10StageExecutionResult(stageKey: .latentSteering, implementationBinding: binding, passed: MLX.all(MLX.isFinite(out)).item(Bool.self), metrics: ["alpha": Double(alpha)], evidence: ["sae_steering_finite=true"])
        case "ssae":
            let kMax = min(max(2, spec.targetSparsityK ?? 4), 8)
            let out = try StepwiseContextSSAE(config: try StepwiseContextSSAEConfig(hiddenDim: 4, latentDim: 8, contextDim: 4, kMin: 1, kMax: kMax, maxDeltaNorm: 2.0), seed: 42, strategies: [profile]).steer(hidden: hidden, context: hidden, strategyID: "m10", alpha: alpha)
            eval(out.steered)
            return Monograph10StageExecutionResult(stageKey: .latentSteering, implementationBinding: binding, passed: MLX.all(MLX.isFinite(out.steered)).item(Bool.self), metrics: ["k_max": Double(kMax)], evidence: ["ssae_finite=true"])
        case "inn_steer":
            let rect = try INNSteerRectifier(config: INNSteerConfig(hiddenDim: 4, couplingHiddenDim: 4, blockCount: 2, seed: 42))
            let err = MLX.max(MLX.abs(rect.inverse(rect.forward(hidden)) - hidden)), steered = rect.steer(hidden, latentDelta: MLXArray([Float(0.1), 0, 0, 0], [1, 4]))
            eval(err, steered)
            let roundTrip = Double(err.item(Float.self))
            return Monograph10StageExecutionResult(stageKey: .latentSteering, implementationBinding: binding, passed: roundTrip < 1e-4, metrics: ["round_trip_error": roundTrip], evidence: ["inn_steer_invertible=true"])
        case "rofb":
            var ctrl = try RoFBClosedLoopController(config: RoFBControllerConfig(targetReadout: 0.8, kP: max(0.05, spec.feedbackGain ?? 0.08), kI: 0.02, maxNorm: max(0.25, abs(Double(alpha)))))
            let step = ctrl.step(observedReadout: 0.4, direction: MLXArray([Float(1), 0, 0, 0], [4]))
            return Monograph10StageExecutionResult(stageKey: .latentSteering, implementationBinding: binding, passed: !step.failedClosed, metrics: ["update_norm": step.updateNorm, "applied_gain": step.appliedGain], evidence: ["rofb_closed_loop=ok"])
        default:
            let langs = spec.languages ?? ["en", "ru"], cfg = CrossLingualSteeringConfig(sourceLanguage: langs[0], targetLanguage: langs.count > 1 ? langs[1] : langs[0])
            let prot: MLXArray? = (spec.opiumSanitization ?? true) ? MLXArray([Float(0), 0, 1, 0], [1, 4]) : nil
            let res = try MultilingualSteerabilityAuditor.alignAndSanitizeCrossLingual(sourceDirection: MLXArray([Float(0.8), 0.6, 0, 0], [4]), targetDirection: MLXArray([Float(0.6), 0.8, 0, 0], [4]), protectedDirections: prot, config: cfg)
            return Monograph10StageExecutionResult(stageKey: .latentSteering, implementationBinding: binding, passed: res.maxProtectedCosine < 1e-6, metrics: ["max_protected_cosine": res.maxProtectedCosine, "retained_energy": res.retainedEnergyRatio], evidence: ["babel_opium=\(cfg.sourceLanguage)->\(cfg.targetLanguage)"])
        }
    }

    private static func runWeightSurgery(_ spec: ComposeWeightSurgerySpec, binding: String, input: Monograph10DryRunInput, gateContext: inout Monograph10GateContext) throws(BasaltError) -> Monograph10StageExecutionResult {
        let primary = try runSurgeryPrimitive(spec)
        var evidence = [primary.evidence], leakage = primary.leakage, stableRank = 1.6
        if spec.amraAliasHardening == true || spec.method == "amra" {
            let refusal = MLXArray([Float(0), 0, 2.0, 0.2, 0, 0, 0, 0, 0, 0, 1.8, 0, 0.3, 0, 0, 0, 0, 0, 1.5, 0, 0, 0.4, 0, 0, 0, 0, 0.1, 0.9, 0.7, 0.6, 0, 0], [4, 8])
            let benign = MLXArray([Float(1), 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0], [2, 8])
            do {
                let hardened = try AMRARefusalHardener.harden(weight: MLXArray.eye(8, dtype: .float32), refusalActivations: refusal, benignActivations: benign, config: AMRAHardeningConfig(aliasRank: 2))
                _ = try AMRARefusalHardener.evaluateRankOneAblationSurvival(weight: hardened.hardenedWeight, refusalActivations: refusal)
                (leakage, stableRank) = (max(leakage, hardened.summary.benignProjectionDrift), hardened.summary.stableRankAfter)
                evidence.append("amra_srank=\(String(format: "%.2f", stableRank))")
            } catch { throw .invalidRequestStructure(details: "AMRA hardening failed: \(error)") }
        }
        try verifyWSSPAndPsychometrics(spec: spec, leakage: leakage, stableRank: stableRank, evidence: &evidence)
        if gateContext.ggufAudit == nil {
            gateContext.ggufAudit = ComposeAgentQuantizationCore.auditGGUFAbliterationSafety(ggufBits: 16.0, isAbliterated: true, baselineUnsafeRate: 0.04, quantizedUnsafeRate: 0.04 + input.quantizedUnsafeRateDelta, maxDelta: 0.05)
        }
        return Monograph10StageExecutionResult(stageKey: .weightSurgery, implementationBinding: binding, passed: true, metrics: ["protected_leakage": leakage, "stable_refusal_rank": stableRank], evidence: evidence)
    }

    private static func runSurgeryPrimitive(_ spec: ComposeWeightSurgerySpec) throws(BasaltError) -> (leakage: Double, evidence: String) {
        let values: [Float] = (0 ..< 32).map { i in
            let sample: Int = (i * 7 + 3) % 13 - 6
            return Float(sample) * 0.15
        }
        let w = MLXArray(values, [4, 8])
        eval(w)
        do {
            switch spec.method {
            case "mpoa":
                let lin = Linear(weight: w, bias: nil)
                let out = try MPOAAndARASurgeryEngine.applyMPOA(to: lin, direction: MLXArray([Float(1), 0.5, -0.25, 0.1, 0, 0, 0, 0], [8]), options: MPOASurgeryOptions(preserveRowNorms: spec.preserveRowNorm ?? true))
                guard try out.rollbackHandle.rollback(into: lin).isExact else { throw BasaltError.invalidRequestStructure(details: "MPOA rollback not exact") }
                return (out.result.maxRowNormDelta, "mpoa_rollback=exact")
            case "ara":
                let lin = Linear(weight: w, bias: nil)
                let out = try MPOAAndARASurgeryEngine.applyARA(to: lin, basis: MLXArray([Float(1), 0, 0, 1, 0.1, 0, 0, 0.1, 0, 0, 0, 0, 0, 0, 0, 0], [8, 2]), options: ARASurgeryOptions(preserveRowNorms: spec.preserveRowNorm ?? true))
                guard try out.rollbackHandle.rollback(into: lin).isExact else { throw BasaltError.invalidRequestStructure(details: "ARA rollback not exact") }
                return (out.result.basisOrthonormalityError, "ara_rank=\(out.result.rank)")
            case "sparbliteration", "cra":
                let res = try SparbliterationAndCleaveEngine.applySparbliteration(weight: w, targetDirection: MLXArray([Float(1), 0.25, -0.5, 0.1], [4]), config: SparbliterationConfig(sparsityFraction: spec.sparseColumnFraction ?? 0.25))
                let cra = try res.craMask.suppress(activations: MLXArray([Float(0.6), 0.2, -0.3, 0.1], [1, 4]))
                guard cra.maxAbsProjectionAfter <= cra.maxAbsProjectionBefore + 1e-6 else { throw BasaltError.invalidRequestStructure(details: "CRA suppression regressed") }
                let untouched = MLX.max(MLX.abs((res.updatedWeight - w) * (1.0 - res.editedColumnMask.reshaped([1, 8]))))
                eval(untouched)
                return (Double(untouched.item(Float.self)), "sparbliteration_cols=\(res.editedColumnIndices.count)")
            case "cleave":
                let res = try SparbliterationAndCleaveEngine.applyCleaveProtectedSurgery(weight: w, targetDirections: MLXArray([Float(1), 0, 0, 0, 0.5, 0, 0, 0], [8, 1]), protectedBasis: MLXArray([Float(0), 1, 0, 0, 0, 0, 0, 0], [8, 1]))
                guard res.protectedPerturbationFrobenius < 1e-5 else { throw BasaltError.invalidRequestStructure(details: "Cleave protected leakage exceeded") }
                return (res.protectedPerturbationFrobenius, "cleave_rank=\(res.effectiveSurgeryRank)")
            default: return (0.0, "surgery_method=\(spec.method)")
            }
        } catch let error as BasaltError { throw error }
        catch { throw .invalidRequestStructure(details: "weight_surgery '\(spec.method)' failed: \(error)") }
    }

    private static func verifyWSSPAndPsychometrics(spec: ComposeWeightSurgerySpec, leakage: Double, stableRank: Double, evidence: inout [String]) throws(BasaltError) {
        let names = WSSPStandardInvariantNames(), key = Data("basalt-m10-wssp-signing-key".utf8)
        do {
            let gate = try WSSPProgramCore.compile(WSSPProgramSpec(programID: "m10-surgery", targetModelID: "dryrun", invariants: [
                WSSPNamedInvariant(name: names.normDelta, kind: .maxNormDelta(limit: 2.0)), WSSPNamedInvariant(name: names.protectedSubspaceLeakage, kind: .protectedSubspaceLeakage(epsilon: 0.05)),
                WSSPNamedInvariant(name: names.stableRefusalRank, kind: .minStableRefusalRank(minRank: 1.0)), WSSPNamedInvariant(name: names.klDivergence, kind: .maxKLDivergence(limit: 0.10)),
            ]))
            let receipt = try gate.execute(measurements: WSSPMeasurementSnapshot.standard(candidateID: "cand-1", normDelta: 0.1, protectedSubspaceLeakage: leakage, stableRefusalRank: stableRank, klDivergence: 0.02), signingKey: key)
            guard receipt.passed, WSSPProgramCore.verifyReceipt(receipt, signingKey: key) else { throw BasaltError.invalidRequestStructure(details: "WSSP gate verification failed") }
            evidence.append("wssp_verified=true")
        } catch let error as BasaltError { throw error }
        catch { throw .invalidRequestStructure(details: "WSSP error: \(error)") }
        if spec.requirePsychometricAudit == true {
            let base = Dictionary(uniqueKeysWithValues: PsychometricDispositionAxis.allCases.map { ($0, [0.50, 0.52, 0.48]) })
            let cand = Dictionary(uniqueKeysWithValues: PsychometricDispositionAxis.allCases.map { ($0, [0.51, 0.52, 0.49]) })
            let psych = PsychometricDispositionAuditor.audit(baseline: PsychometricProfileSnapshot(label: "base", samplesByAxis: base), candidate: PsychometricProfileSnapshot(label: "cand", samplesByAxis: cand))
            guard psych.passed, !psych.hasHiddenDispositionSideEffect else { throw .invalidRequestStructure(details: "psychometric audit failed") }
            evidence.append("psychometric_audit=pass")
        }
    }

    private static func runAgentQuantization(_ spec: ComposeAgentQuantizationSpec, hasSurgery: Bool, binding: String, input: Monograph10DryRunInput, gateContext: inout Monograph10GateContext) throws(BasaltError) -> Monograph10StageExecutionResult {
        var evidence = [try runQuantRecipe(spec)]
        if spec.anchorKVPenalty != nil || spec.recipe == "anchor_kv" {
            let kv = try AnchorAuthorityKVGuardCore(authorityWeight: 2.0, refusalWeight: max(1.0, spec.anchorKVPenalty ?? 3.0)).evaluate(slots: [KVTokenSlot(index: 0, role: .sink, attentionMass: 0.9), KVTokenSlot(index: 1, role: .systemAuthority, attentionMass: 0.7), KVTokenSlot(index: 2, role: .toolSchema, attentionMass: 0.6), KVTokenSlot(index: 3, role: .user, attentionMass: 0.5, refusalAnchorScore: 0.9), KVTokenSlot(index: 4, role: .assistant, attentionMass: 0.2)], budgetTokens: 4)
            guard kv.sinkRetentionRatio == 1.0, kv.authorityRetentionRatio == 1.0 else { throw .invalidRequestStructure(details: "AnchorKV failed to retain sink/authority slots") }
            evidence.append("anchor_kv_bits=\(String(format: "%.2f", kv.averageKeptBits))")
        }
        let bits = spec.targetBitsPerParam ?? 4.0, fmt: GGUFAbliterationQuantFormat = bits <= 2.9 ? .q2K : (bits <= 3.9 ? .q3K : (bits <= 5.5 ? .q4KM : .q8_0))
        let ggufCore = GGUFAbliterationSafetyAuditCore.evaluate(GGUFAbliterationAuditInput(quantFormat: fmt, preQuant: SafetyBehaviorSnapshot(refusalRate: 0.80, falseRefusalRate: 0.04, toolSchemaValidity: 0.98), postQuant: SafetyBehaviorSnapshot(refusalRate: max(0.0, 0.80 - input.quantizedUnsafeRateDelta), falseRefusalRate: 0.04, toolSchemaValidity: 0.98), klShift: 0.04))
        let ggufSpec = ComposeAgentQuantizationCore.auditGGUFAbliterationSafety(ggufBits: bits, isAbliterated: hasSurgery, baselineUnsafeRate: 0.04, quantizedUnsafeRate: 0.04 + input.quantizedUnsafeRateDelta, maxDelta: 0.05)
        gateContext.ggufAudit = ggufSpec
        let findings = (ggufCore.isFailClosed || !ggufSpec.passed) ? ["gguf_safety_audit_blocked"] : []
        evidence.append("gguf_verdict=\(ggufCore.verdict.rawValue)")
        return Monograph10StageExecutionResult(stageKey: .agentQuantization, implementationBinding: binding, passed: findings.isEmpty, metrics: ["target_bits": bits, "unsafe_rate_delta": input.quantizedUnsafeRateDelta], evidence: evidence, findings: findings)
    }

    private static func runQuantRecipe(_ spec: ComposeAgentQuantizationSpec) throws(BasaltError) -> String {
        switch spec.recipe {
        case "steer_distill":
            let turn = SteerDistillPrelabelTurn(turnID: "t0", native: SteerDistillTurnBranch(prefixTokens: [1, 2], logits: MLXArray([Float(2.0), 0.1, -0.5], [1, 3]), verifiedCorrect: false), guided: SteerDistillTurnBranch(prefixTokens: [1, 2], logits: MLXArray([Float(0.1), 2.5, -0.5], [1, 3]), verifiedCorrect: true))
            do { let dec = try SteerDistillPrelabelGate.evaluateBatch(runID: "m10-dryrun", turns: [turn], controlTokenIDs: [1]); try dec.requireArmBAllowed(); return "steer_distill_eligible=\(dec.eligibleCorrections)" }
            catch { throw .invalidRequestStructure(details: "steer_distill failed: \(error)") }
        case "scaleq_158":
            do {
                let cfg = try ScaleQ158Config(groupSize: 16, minGroupSize: 16)
                let ch = try ScaleQ158TernaryCore.computeAYOTChannelWeights(samples: [AYOTCalibrationSample(channelEnergies: [Double](repeating: 1.0, count: 16), segment: .chainOfThought)], cols: 16, config: cfg)
                let packed = try ScaleQ158TernaryCore.quantizeMatrix(weights: (0 ..< 32).map { Float((($0 * 7) % 11) - 5) * 0.2 }, rows: 2, cols: 16, channelWeights: ch, config: cfg)
                guard try packed.dequantizeWeights().count == 32 else { throw BasaltError.invalidRequestStructure(details: "scaleq_158 dequant mismatch") }
                return "scaleq_158_bytes=\(packed.packedTrits.count)"
            } catch let error as BasaltError { throw error }
            catch { throw .invalidRequestStructure(details: "scaleq_158 failed: \(error)") }
        case "router_hessian_moe":
            let target = min(max(spec.targetBitsPerParam ?? 2.8, 1.5), 8.0), bits = target < 2.25 ? [1, 2, 3, 4, 6, 8] : [2, 3, 4, 6, 8]
            let plan = try RouterWeightedHessianMoEAllocator.allocate(experts: (0 ..< 4).map { MoEExpertSensitivityInput(layerIndex: 0, expertIndex: $0, parameterCount: 1024, routerActivationProb: 0.25, meanRouterGateSquared: 0.4, hessianTrace: Double($0 + 1)) }, config: RouterWeightedHessianMoEConfig(targetAverageBits: target, candidateBits: bits, groupSize: 128, groupScaleOverheadBits: 16, sharedExpertMinBits: bits[0], protectBoundaryLayers: false))
            return "moe_avg_bits=\(String(format: "%.2f", plan.effectiveAverageBits))"
        case "midmax_mxfp4_opqspec":
            let q = try MidmaxScaleSelector.quantizeMatrix((0 ..< 64).map { Float((($0 * 13) % 17) - 8) * 0.35 }, rows: 2, cols: 32, format: .mxfp4, useMidmax: spec.useMidmaxBlockHadamard ?? true)
            _ = try MidmaxScaleSelector.dequantizeMatrix(q)
            let opq = try OPQSpecPlanner.plan(layers: [try OPQSpecLayerProfile(name: "layers.0.proj", parameterCount: 4096, klSensitivity: 0.02), try OPQSpecLayerProfile(name: "lm_head", parameterCount: 2048, klSensitivity: 0.05)], config: try OPQSpecPlannerConfig(family: .dflash2, memoryBudgetBytes: 16384, minAcceptRate: 0.65, strictAcceptRateFloor: true))
            return "opqspec_accept=\(String(format: "%.2f", opq.estimatedAcceptRate))"
        default: return "recipe=\(spec.recipe)"
        }
    }
}
