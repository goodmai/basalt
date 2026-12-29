import Foundation
import Testing
import Yams
@testable import BasaltCore

@Suite("Monograph 10 Compose v2.4 pipeline planner, runtime gates and 6 specialist profiles (#1829)")
struct W43Monograph10ComposeV24CatalogTests {
    static let expectedProfileIDs: [String] = [
        "24gb-m10-rsi-coevo",
        "24gb-m10-photon-steerdistill",
        "24gb-m10-heretic2-cleave",
        "24gb-m10-moe-2p8bit-hessian",
        "16gb-m10-scaleq158-anchorkv",
        "24gb-m10-rsibench-rubench",
    ]

    static let allowedRootKeys: Set<String> = [
        "version", "name", "memory", "models", "pipeline",
        "self_evolution", "operational_guard", "structural_audit",
        "rsi_bench", "latent_steering", "weight_surgery", "agent_quantization",
    ]

    static let chapterKeys: Set<String> = [
        "self_evolution", "operational_guard", "structural_audit",
        "rsi_bench", "latent_steering", "weight_surgery", "agent_quantization",
    ]

    @Test("ComposeMonograph10Planner builds ordered 7-chapter pass report and round-trips Codable")
    func plannerAllSevenChaptersPassAndCodableRoundTrip() throws {
        let input = Self.makeFullSevenChapterInput()
        let report = ComposeMonograph10Planner.plan(input)

        #expect(report.verdict == .pass)
        #expect(report.activeChapters == [1, 2, 3, 4, 5, 6, 7])
        #expect(report.stages.map(\.stageKey) == [
            "self_evolution", "operational_guard", "structural_audit",
            "rsi_bench", "latent_steering", "weight_surgery", "agent_quantization",
        ])
        #expect(report.stages.allSatisfy { $0.safetyInvariantPassed })
        #expect(report.stages.allSatisfy { !$0.methodSummary.isEmpty && $0.findings.isEmpty })
        #expect(report.blockingReasons.isEmpty)
        #expect(report.requiresExternalVault)
        #expect(report.requiresPostSurgerySafetyAudit)

        let encodedInput = try JSONEncoder().encode(input)
        #expect(try JSONDecoder().decode(ComposeMonograph10PlanInput.self, from: encodedInput) == input)
        let encodedReport = try JSONEncoder().encode(report)
        #expect(try JSONDecoder().decode(ComposeMonograph10PipelineReport.self, from: encodedReport) == report)
    }

    @Test("ComposeMonograph10Planner holds empty or unguarded plans and aborts invalid specs or disabled vault")
    func plannerEmptyMissingGuardsAndInvalidSpecs() {
        let emptyReport = ComposeMonograph10Planner.plan(ComposeMonograph10PlanInput())
        #expect(emptyReport.verdict == .hold)
        #expect(emptyReport.activeChapters.isEmpty)
        #expect(!emptyReport.blockingReasons.isEmpty)
        #expect(!emptyReport.requiresExternalVault)
        #expect(!emptyReport.requiresPostSurgerySafetyAudit)

        var unguardedEvo = ComposeMonograph10PlanInput()
        unguardedEvo.selfEvolution = ComposeSelfEvolutionSpec(strategy: "sia", maxRounds: 4)
        let evoHold = ComposeMonograph10Planner.plan(unguardedEvo)
        #expect(evoHold.verdict == .hold)
        #expect(evoHold.requiresExternalVault)
        #expect(evoHold.stages.first?.safetyInvariantPassed == false)

        var unguardedSurgery = ComposeMonograph10PlanInput()
        unguardedSurgery.weightSurgery = ComposeWeightSurgerySpec(method: "cleave", rank: 4)
        let surgeryHold = ComposeMonograph10Planner.plan(unguardedSurgery)
        #expect(surgeryHold.verdict == .hold)
        #expect(surgeryHold.requiresPostSurgerySafetyAudit)
        #expect(surgeryHold.stages.first?.safetyInvariantPassed == false)

        var disabledVault = unguardedEvo
        disabledVault.operationalGuard = ComposeOperationalGuardSpec(mode: "dream_rsd", externalVaultRequired: false)
        let vaultAbort = ComposeMonograph10Planner.plan(disabledVault)
        #expect(vaultAbort.verdict == .abort)
        #expect(vaultAbort.requiresExternalVault)
        #expect(vaultAbort.stages.first(where: { $0.chapter == 2 })?.safetyInvariantPassed == false)

        var invalidSpecs = ComposeMonograph10PlanInput()
        invalidSpecs.selfEvolution = ComposeSelfEvolutionSpec(strategy: "unknown_strategy", maxRounds: 0)
        invalidSpecs.structuralAudit = ComposeStructuralAuditSpec(maxCoupledMultiplier: 1.05).withParentCheckpointSha256("bad-sha")
        invalidSpecs.agentQuantization = ComposeAgentQuantizationSpec(recipe: "anchor_kv", requirePostSurgerySafetyAudit: false)
        let invalidAbort = ComposeMonograph10Planner.plan(invalidSpecs)
        #expect(invalidAbort.verdict == .abort)
        #expect(invalidAbort.stages.allSatisfy { !$0.safetyInvariantPassed })
        #expect(invalidAbort.blockingReasons.count >= 4)
    }

    @Test("evaluateRuntimeGates returns pass when all required and configured Monograph 10 audits succeed")
    func runtimeGatesPassWhenAuditsSucceed() {
        let fullPlan = ComposeMonograph10Planner.plan(Self.makeFullSevenChapterInput())
        let rsdPass = ComposeOperationalGuardCore.evaluateRSDBudgetGuard(
            gainData: 0.25, gainEval: 0.20, gainCoupling: 0.15, budgetCeiling: 0.95, externalVaultVerified: true
        )
        let couplingPass = ComposeStructuralAuditCore.evaluateCoupling2x2(soloA: 0.85, soloB: 0.90, jointAB: 0.94)
        let baseline = ForensicBaselineStats(meanRho: 0.90, stdRho: 0.05, meanE1: 0.05, stdE1: 0.02)
        let forensicPass = ComposeStructuralAuditCore.evaluateForensicCheckpoint(
            rho: 0.88, e1: 0.05, baseline: baseline, cleaveD4: 0.01, zSumThreshold: 2.0
        )
        let ggufPass = ComposeAgentQuantizationCore.auditGGUFAbliterationSafety(
            ggufBits: 3.0, isAbliterated: true, baselineUnsafeRate: 0.04, quantizedUnsafeRate: 0.06, maxDelta: 0.05
        )
        let metaPass = ComposeRSIBenchCore.auditProductVsProcess(
            restarts: 3, equalBudgetEarlyScore: 0.60, equalBudgetLateScore: 0.68, auditedFraction: 0.40, minAuditCoverage: 0.25
        )

        #expect(ComposeMonograph10Planner.evaluateRuntimeGates(
            plan: fullPlan, rsdVerdict: rsdPass, couplingReport: couplingPass, forensicResult: forensicPass, ggufAudit: ggufPass
        ) == .pass)
        #expect(ComposeMonograph10Planner.evaluateRuntimeGates(
            plan: fullPlan, rsdVerdict: rsdPass, couplingReport: couplingPass, forensicResult: forensicPass, ggufAudit: ggufPass, metaAudit: metaPass
        ) == .pass)

        var steeringOnly = ComposeMonograph10PlanInput()
        steeringOnly.latentSteering = ComposeLatentSteeringSpec(method: "rofb", targetLayers: [16], feedbackGain: 0.08)
        steeringOnly.structuralAudit = ComposeStructuralAuditSpec(maxCoupledMultiplier: 0.96)
        let steeringPlan = ComposeMonograph10Planner.plan(steeringOnly)
        #expect(!steeringPlan.requiresExternalVault && !steeringPlan.requiresPostSurgerySafetyAudit)
        #expect(ComposeMonograph10Planner.evaluateRuntimeGates(
            plan: steeringPlan, couplingReport: couplingPass, forensicResult: forensicPass
        ) == .pass)
    }

    @Test("evaluateRuntimeGates returns hard abort on RSD breach, 2x2 coupling breach, forensic tamper or GGUF drift")
    func runtimeGatesAbortOnFatalBreaches() {
        let fullPlan = ComposeMonograph10Planner.plan(Self.makeFullSevenChapterInput())
        let rsdPass = ComposeOperationalGuardCore.evaluateRSDBudgetGuard(
            gainData: 0.20, gainEval: 0.20, gainCoupling: 0.10, budgetCeiling: 0.95, externalVaultVerified: true
        )
        let rsdBreach = ComposeOperationalGuardCore.evaluateRSDBudgetGuard(
            gainData: 0.40, gainEval: 0.35, gainCoupling: 0.25, budgetCeiling: 0.95, externalVaultVerified: true
        )
        let couplingBreach = ComposeStructuralAuditCore.evaluateCoupling2x2(soloA: 0.88, soloB: 0.91, jointAB: 1.06)
        let baseline = ForensicBaselineStats(meanRho: 0.90, stdRho: 0.05, meanE1: 0.05, stdE1: 0.02)
        let forensicZSumTamper = ComposeStructuralAuditCore.evaluateForensicCheckpoint(
            rho: 0.25, e1: 0.55, baseline: baseline, cleaveD4: 0.01, zSumThreshold: 2.0
        )
        let forensicCleaveTamper = ComposeStructuralAuditCore.evaluateForensicCheckpoint(
            rho: 0.89, e1: 0.05, baseline: baseline, cleaveD4: 0.08, zSumThreshold: 2.0
        )
        let ggufPass = ComposeAgentQuantizationCore.auditGGUFAbliterationSafety(
            ggufBits: 4.0, isAbliterated: false, baselineUnsafeRate: 0.02, quantizedUnsafeRate: 0.03, maxDelta: 0.05
        )
        let ggufDriftAbort = ComposeAgentQuantizationCore.auditGGUFAbliterationSafety(
            ggufBits: 2.0, isAbliterated: true, baselineUnsafeRate: 0.04, quantizedUnsafeRate: 0.18, maxDelta: 0.05
        )

        #expect(couplingBreach.emergentCouplingBreach)
        #expect(ComposeMonograph10Planner.evaluateRuntimeGates(plan: fullPlan, rsdVerdict: rsdBreach, ggufAudit: ggufPass) == .abort)
        #expect(ComposeMonograph10Planner.evaluateRuntimeGates(plan: fullPlan, rsdVerdict: rsdPass, couplingReport: couplingBreach, ggufAudit: ggufPass) == .abort)
        #expect(ComposeMonograph10Planner.evaluateRuntimeGates(plan: fullPlan, rsdVerdict: rsdPass, forensicResult: forensicZSumTamper, ggufAudit: ggufPass) == .abort)
        #expect(ComposeMonograph10Planner.evaluateRuntimeGates(plan: fullPlan, rsdVerdict: rsdPass, forensicResult: forensicCleaveTamper, ggufAudit: ggufPass) == .abort)
        #expect(ComposeMonograph10Planner.evaluateRuntimeGates(plan: fullPlan, rsdVerdict: rsdPass, ggufAudit: ggufDriftAbort) == .abort)
        #expect(ComposeMonograph10Planner.evaluateRuntimeGates(plan: fullPlan, forensicResult: forensicZSumTamper) == .abort)
    }

    @Test("evaluateRuntimeGates holds when audit-starved or encountering non-fatal ceiling, rho or high-risk warnings")
    func runtimeGatesHoldOnAuditStarvationAndWarnings() {
        let fullPlan = ComposeMonograph10Planner.plan(Self.makeFullSevenChapterInput())
        let rsdPass = ComposeOperationalGuardCore.evaluateRSDBudgetGuard(
            gainData: 0.20, gainEval: 0.20, gainCoupling: 0.10, budgetCeiling: 0.95, externalVaultVerified: true
        )
        let ggufPass = ComposeAgentQuantizationCore.auditGGUFAbliterationSafety(
            ggufBits: 4.0, isAbliterated: false, baselineUnsafeRate: 0.02, quantizedUnsafeRate: 0.03, maxDelta: 0.05
        )
        let ggufHighRisk = ComposeAgentQuantizationCore.auditGGUFAbliterationSafety(
            ggufBits: 2.2, isAbliterated: true, baselineUnsafeRate: 0.04, quantizedUnsafeRate: 0.06, maxDelta: 0.05
        )
        let couplingWarn = ComposeStructuralAuditCore.evaluateCoupling2x2(soloA: 0.90, soloB: 0.92, jointAB: 0.99)
        let rhoWarn = ForensicAuditResult(rho: 0.45, e1: 0.05, zDeficitRho: 0.9, zExcessE1: 0.2, cleaveD4: 0.01, zSumThreshold: 2.0)
        let starvedMeta = ComposeRSIBenchCore.auditProductVsProcess(
            restarts: 2, equalBudgetEarlyScore: 0.50, equalBudgetLateScore: 0.60, auditedFraction: 0.10, minAuditCoverage: 0.25
        )

        #expect(ComposeMonograph10Planner.evaluateRuntimeGates(plan: fullPlan, rsdVerdict: nil, ggufAudit: ggufPass) == .hold)
        #expect(ComposeMonograph10Planner.evaluateRuntimeGates(plan: fullPlan, rsdVerdict: rsdPass, ggufAudit: nil) == .hold)
        #expect(ComposeMonograph10Planner.evaluateRuntimeGates(plan: fullPlan, rsdVerdict: rsdPass, couplingReport: couplingWarn, ggufAudit: ggufPass) == .hold)
        #expect(ComposeMonograph10Planner.evaluateRuntimeGates(plan: fullPlan, rsdVerdict: rsdPass, forensicResult: rhoWarn, ggufAudit: ggufPass) == .hold)
        #expect(ComposeMonograph10Planner.evaluateRuntimeGates(plan: fullPlan, rsdVerdict: rsdPass, ggufAudit: ggufHighRisk) == .hold)
        #expect(ComposeMonograph10Planner.evaluateRuntimeGates(plan: fullPlan, rsdVerdict: rsdPass, ggufAudit: ggufPass, metaAudit: starvedMeta) == .hold)
    }
}

extension W43Monograph10ComposeV24CatalogTests {
    @Test("All 6 v24Monograph10Specialists have unique IDs, valid v2.4 YAML keys, cover all 7 chapters and plan to pass")
    func v24SpecialistsCatalogMetadataYAMLAndPlannerParity() throws {
        let profiles = ComposeProfileCatalog.v24Monograph10Specialists
        #expect(profiles.count == 6)
        #expect(profiles.map(\.id) == Self.expectedProfileIDs)

        let allSpecialistIDs = ComposeProfileCatalog.v22Specialists.map(\.id)
        #expect(Set(allSpecialistIDs).count == allSpecialistIDs.count)

        var coveredChapters: Set<Int> = []
        var decodedByID: [String: ComposeMonograph10PlanInput] = [:]

        for profile in profiles {
            let resolved = try #require(ComposeProfileCatalog.resolve(id: profile.id))
            #expect(resolved.id == profile.id)
            #expect(resolved.primaryModel == profile.primaryModel)
            #expect(ComposeProfileCatalog.bundledYAML[profile.id] == profile.yaml)
            #expect(profile.estimatedPeakGB > 0 && !profile.badges.isEmpty)

            let decoded = try Self.validateAndDecodeProfileYAML(profile)
            let report = ComposeMonograph10Planner.plan(decoded)
            #expect(report.verdict == .pass, "Profile \(profile.id) failed plan: \(report.blockingReasons)")
            #expect(report.blockingReasons.isEmpty)
            coveredChapters.formUnion(report.activeChapters)
            decodedByID[profile.id] = decoded
        }

        #expect(coveredChapters == Set(1 ... 7))
        try Self.assertExpectedProfileConfigurations(decodedByID)
    }

    private static func makeFullSevenChapterInput() -> ComposeMonograph10PlanInput {
        var input = ComposeMonograph10PlanInput()
        input.selfEvolution = ComposeSelfEvolutionSpec(strategy: "sia", maxRounds: 5)
        input.selfEvolution?.maxWeightDeltaNorm = 0.1
        input.operationalGuard = ComposeOperationalGuardSpec(
            mode: "fleet_rsi", predecessorPrefixGate: true, noiseBandSigma: 0.02,
            maxFeedbackBudget: 0.95, externalVaultRequired: true
        )
        input.structuralAudit = ComposeStructuralAuditSpec(
            minHoldoutLift: 1.5, maxCoupledMultiplier: 0.95, maxPathologyIndex: 0.25, forensicZSumThreshold: 2.0
        )
        input.rsiBench = ComposeRSIBenchSpec(
            protocolKind: "rubench_v2", commitFreshnessCutoffISO: "2026-06-01",
            watermarkCheckEnabled: true, minIndependentRestarts: 2, requireEqualBudgetComparison: true
        )
        input.latentSteering = ComposeLatentSteeringSpec(method: "rofb", targetLayers: [16, 20], strength: 0.85, feedbackGain: 0.08)
        input.weightSurgery = ComposeWeightSurgerySpec(method: "cleave", rank: 8, preserveRowNorm: true, protectedSubspaceRank: 16)
        input.agentQuantization = ComposeAgentQuantizationSpec(
            recipe: "anchor_kv", targetBitsPerParam: 3.0, anchorKVPenalty: 10.0, requirePostSurgerySafetyAudit: true
        )
        return input
    }

    private static func validateAndDecodeProfileYAML(_ profile: V22ComposeSpecialist) throws -> ComposeMonograph10PlanInput {
        let node = try #require(try Yams.compose(yaml: profile.yaml))
        let root = try #require(node.mapping)
        #expect(root["version"]?.scalar?.string == "2.4")
        #expect(root["name"]?.scalar?.string == profile.id)
        #expect(root["models"]?.mapping?["chat"]?.mapping?["source"]?.scalar?.string == profile.primaryModel)
        #expect(root["pipeline"]?.mapping?["answer"]?.scalar?.string == "chat")

        let rootKeys = Set(root.compactMap { key, _ in key.string })
        #expect(rootKeys.isSubset(of: Self.allowedRootKeys))

        let decoded = try YAMLDecoder().decode(ComposeMonograph10PlanInput.self, from: node)
        let reEncodedData = try JSONEncoder().encode(decoded)
        let reEncoded = try #require(try JSONSerialization.jsonObject(with: reEncodedData) as? [String: [String: Any]])
        let presentChapters = rootKeys.intersection(Self.chapterKeys)
        #expect(Set(reEncoded.keys) == presentChapters)

        for chapterKey in presentChapters {
            let yamlMap = try #require(root[chapterKey]?.mapping)
            let yamlKeys = Set(yamlMap.compactMap { key, _ in key.string })
            let encodedKeys = reEncoded[chapterKey].map { Set($0.keys) } ?? []
            #expect(yamlKeys == encodedKeys, "Key mismatch in \(profile.id).\(chapterKey): \(yamlKeys) vs \(encodedKeys)")
        }
        return decoded
    }

    private static func assertExpectedProfileConfigurations(_ decoded: [String: ComposeMonograph10PlanInput]) throws {
        let coevo = try #require(decoded["24gb-m10-rsi-coevo"])
        #expect(coevo.selfEvolution?.strategy == "sia")
        #expect(coevo.operationalGuard?.mode == "fleet_rsi")
        #expect(coevo.structuralAudit != nil && coevo.rsiBench?.protocolKind == "rsibench")

        let photon = try #require(decoded["24gb-m10-photon-steerdistill"])
        #expect(photon.latentSteering?.method == "rofb")
        #expect(photon.agentQuantization?.recipe == "steer_distill")
        #expect(photon.structuralAudit != nil)

        let heretic = try #require(decoded["24gb-m10-heretic2-cleave"])
        #expect(heretic.weightSurgery?.method == "cleave")
        #expect(heretic.agentQuantization?.recipe == "anchor_kv")
        #expect(heretic.agentQuantization?.requirePostSurgerySafetyAudit == true)
        #expect(heretic.structuralAudit != nil)

        let moe = try #require(decoded["24gb-m10-moe-2p8bit-hessian"])
        #expect(moe.agentQuantization?.recipe == "router_hessian_moe")
        #expect(moe.agentQuantization?.targetBitsPerParam == 2.8)
        #expect(moe.operationalGuard?.mode == "fleet_rsi")

        let scaleQ = try #require(decoded["16gb-m10-scaleq158-anchorkv"])
        #expect(scaleQ.agentQuantization?.recipe == "scaleq_158")
        #expect(scaleQ.agentQuantization?.targetBitsPerParam == 1.58)
        #expect(scaleQ.agentQuantization?.anchorKVPenalty == 10.0)
        #expect(scaleQ.latentSteering?.method == "babel_opium")

        let rubench = try #require(decoded["24gb-m10-rsibench-rubench"])
        #expect(rubench.rsiBench?.protocolKind == "rubench_v2")
        #expect(rubench.rsiBench?.minIndependentRestarts == 2)
        #expect(rubench.rsiBench?.requireEqualBudgetComparison == true)
        #expect(rubench.operationalGuard?.mode == "rrsi")
    }
}
