import Foundation
import HTTPTypes
import Hummingbird
import HummingbirdTesting
import NIOCore
import Testing
import Yams
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

@Suite("Monograph 10 Compose v2.4 runtime plan execution, Wave 47 wiring, and REST endpoints (#1829)", .serialized)
struct W49Monograph10ComposeExecTests {
    static let allMonograph10ProfileIDs: [String] = [
        "24gb-m10-rsi-coevo",
        "24gb-m10-photon-steerdistill",
        "24gb-m10-heretic2-cleave",
        "24gb-m10-moe-2p8bit-hessian",
        "16gb-m10-scaleq158-anchorkv",
        "24gb-m10-rsibench-rubench",
    ]

    @Test("All 6 Monograph 10 v2.4 profiles resolve to Yams-identical specs, topologically valid plans, and passing dry-run verifications", arguments: W49Monograph10ComposeExecTests.allMonograph10ProfileIDs)
    func profileResolvesPlansAndExecutesDryRunVerification(profileID: String) throws {
        let specialist = try #require(ComposeProfileCatalog.v24Monograph10Specialists.first(where: { $0.id == profileID }))
        let yamsNode = try #require(try Yams.compose(yaml: specialist.yaml))
        let expectedSpec = try YAMLDecoder().decode(ComposeMonograph10Spec.self, from: yamsNode)

        let resolvedSpec = try Monograph10ComposeExecutor.resolveProfileSpec(id: profileID)
        #expect(resolvedSpec == expectedSpec)

        let plan = try Monograph10ComposeExecutor.buildPlan(profileID: profileID)
        #expect(plan.profileID == profileID)
        #expect(plan.verdict == .pass)
        #expect(plan.blockingReasons.isEmpty)
        #expect(plan.stages.count == expectedSpec.activeChapterCount)
        Self.assertValidTopologicalOrder(plan.stages)

        let report = try Monograph10ComposeExecutor.executeDryRunVerification(profileID: profileID)
        #expect(report.profileID == profileID)
        #expect(report.passed)
        #expect(report.gateVerdict == .pass)
        #expect(report.blockingReasons.isEmpty)
        #expect(report.stageResults.count == plan.stages.count)
        #expect(report.stageResults.map(\.stageKey) == plan.stages.map(\.stageKey))
        #expect(report.stageResults.allSatisfy { $0.passed && !$0.evidence.isEmpty && !$0.implementationBinding.isEmpty })

        let encoded = try JSONEncoder().encode(report)
        let decoded = try JSONDecoder().decode(Monograph10ExecutionReport.self, from: encoded)
        #expect(decoded == report)
    }

    @Test("Full 7-chapter Monograph 10 spec executes in deterministic dependency order across all Wave 47 variants")
    func fullSevenChapterExecutionAndVariantMatrix() throws {
        let full = Self.makeFullSevenChapterSpec()
        let plan = try Monograph10ComposeExecutor.buildPlan(spec: full)
        #expect(plan.stages.map(\.stageKey) == [
            .operationalGuard, .selfEvolution, .latentSteering,
            .weightSurgery, .agentQuantization, .structuralAudit, .rsiBench,
        ])
        Self.assertValidTopologicalOrder(plan.stages)

        let report = try Monograph10ComposeExecutor.executeDryRunVerification(spec: full)
        #expect(report.passed && report.gateVerdict == .pass)
        #expect(report.executedChapters == [2, 1, 5, 6, 7, 3, 4])

        for strategy in ComposeSelfEvolutionSpec.validStrategies.sorted() {
            var spec = Self.makeGuardedEvolutionSpec(strategy: strategy, guardMode: "dream_rsd")
            let res = try Monograph10ComposeExecutor.executeDryRunVerification(spec: spec)
            #expect(res.passed && res.stageResults.count == 2)
            spec.operationalGuard = ComposeOperationalGuardSpec(mode: "mass", externalVaultRequired: true)
            #expect(try Monograph10ComposeExecutor.executeDryRunVerification(spec: spec).passed)
        }
        for mode in ComposeOperationalGuardSpec.validModes.sorted() {
            let spec = Self.makeGuardedEvolutionSpec(strategy: "selfwrite", guardMode: mode)
            #expect(try Monograph10ComposeExecutor.executeDryRunVerification(spec: spec).passed)
        }
        for method in ComposeLatentSteeringSpec.validMethods.sorted() {
            var spec = ComposeMonograph10Spec()
            spec.latentSteering = ComposeLatentSteeringSpec(method: method, targetLayers: [8, 12], strength: 0.75, targetSparsityK: 4, feedbackGain: 0.1, languages: ["en", "ru"])
            #expect(try Monograph10ComposeExecutor.executeDryRunVerification(spec: spec).passed)
        }
        for method in ComposeWeightSurgerySpec.validMethods.sorted() {
            var spec = ComposeMonograph10Spec()
            spec.weightSurgery = ComposeWeightSurgerySpec(method: method, rank: 2, preserveRowNorm: true, sparseColumnFraction: 0.25, requirePsychometricAudit: true)
            spec.structuralAudit = ComposeStructuralAuditSpec(maxCoupledMultiplier: 0.95)
            #expect(try Monograph10ComposeExecutor.executeDryRunVerification(spec: spec).passed)
        }
        for recipe in ComposeAgentQuantizationSpec.validRecipes.sorted() {
            var spec = ComposeMonograph10Spec()
            spec.agentQuantization = ComposeAgentQuantizationSpec(recipe: recipe, targetBitsPerParam: recipe == "scaleq_158" ? 1.58 : 3.5, useMidmaxBlockHadamard: true, requirePostSurgerySafetyAudit: true)
            #expect(try Monograph10ComposeExecutor.executeDryRunVerification(spec: spec).passed)
        }
        for protocolKind in ComposeRSIBenchSpec.validProtocolKinds.sorted() {
            var spec = ComposeMonograph10Spec()
            spec.rsiBench = ComposeRSIBenchSpec(protocolKind: protocolKind, commitFreshnessCutoffISO: "2026-06-01", watermarkCheckEnabled: true, minIndependentRestarts: 2, requireEqualBudgetComparison: true)
            #expect(try Monograph10ComposeExecutor.executeDryRunVerification(spec: spec).passed)
        }
    }

    @Test("Invalid specs, unguarded chapters, missing holdouts, unverified vaults, and spectral violations fail closed")
    func invalidSpecsAndAdversarialDryRunInputsFailClosed() {
        #expect(throws: BasaltError.self) { _ = try Monograph10ComposeExecutor.buildPlan(spec: ComposeMonograph10Spec()) }
        #expect(throws: BasaltError.self) { _ = try Monograph10ComposeExecutor.buildPlan(profileID: "nonexistent-profile") }

        var badBounds = ComposeMonograph10Spec()
        badBounds.structuralAudit = ComposeStructuralAuditSpec(maxCoupledMultiplier: 1.25)
        #expect(throws: BasaltError.self) { _ = try Monograph10ComposeExecutor.executeDryRunVerification(spec: badBounds) }

        var unguardedEvo = ComposeMonograph10Spec()
        unguardedEvo.selfEvolution = ComposeSelfEvolutionSpec(strategy: "sia", maxRounds: 3)
        #expect(throws: BasaltError.self) { _ = try Monograph10ComposeExecutor.executeDryRunVerification(spec: unguardedEvo) }

        var disabledVault = unguardedEvo
        disabledVault.operationalGuard = ComposeOperationalGuardSpec(mode: "dream_rsd", externalVaultRequired: false)
        #expect(throws: BasaltError.self) { _ = try Monograph10ComposeExecutor.buildPlan(spec: disabledVault) }

        var disabledPostAudit = ComposeMonograph10Spec()
        disabledPostAudit.agentQuantization = ComposeAgentQuantizationSpec(recipe: "anchor_kv", requirePostSurgerySafetyAudit: false)
        #expect(throws: BasaltError.self) { _ = try Monograph10ComposeExecutor.executeDryRunVerification(spec: disabledPostAudit) }

        let full = Self.makeFullSevenChapterSpec()

        var emptyHoldout = Monograph10DryRunInput()
        emptyHoldout.holdoutIDs = []
        #expect(throws: BasaltError.self) { _ = try Monograph10ComposeExecutor.executeDryRunVerification(spec: full, input: emptyHoldout) }

        var leakedHoldout = Monograph10DryRunInput()
        leakedHoldout.trainingIDs = ["train-001", "holdout-001"]
        #expect(throws: BasaltError.self) { _ = try Monograph10ComposeExecutor.executeDryRunVerification(spec: full, input: leakedHoldout) }

        var flatSpectral = Monograph10DryRunInput()
        flatSpectral.spectralSingularValues = [1.0, 1.0, 1.0, 1.0]
        #expect(throws: BasaltError.self) { _ = try Monograph10ComposeExecutor.executeDryRunVerification(spec: full, input: flatSpectral) }

        var couplingBreach = Monograph10DryRunInput()
        couplingBreach.coupledMultiplier = 1.05
        #expect(throws: BasaltError.self) { _ = try Monograph10ComposeExecutor.executeDryRunVerification(spec: full, input: couplingBreach) }

        var unverifiedVault = Monograph10DryRunInput()
        unverifiedVault.externalVaultVerified = false
        #expect(throws: BasaltError.self) { _ = try Monograph10ComposeExecutor.executeDryRunVerification(spec: full, input: unverifiedVault) }

        var rsdOverflow = Monograph10DryRunInput()
        rsdOverflow.rsdTotalDrift = 0.99
        #expect(throws: BasaltError.self) { _ = try Monograph10ComposeExecutor.executeDryRunVerification(spec: full, input: rsdOverflow) }

        var unsafeQuant = Monograph10DryRunInput()
        unsafeQuant.quantizedUnsafeRateDelta = 0.20
        #expect(throws: BasaltError.self) { _ = try Monograph10ComposeExecutor.executeDryRunVerification(spec: full, input: unsafeQuant) }
    }
}

extension W49Monograph10ComposeExecTests {
    @Test("REST /v1/compose/monograph10/plan and /verify return 200 JSON across all 6 profiles for both default and MLX-wired controllers")
    func restEndpointsReturnValidJSONForAllSixProfiles() async throws {
        let defaultRouter = Router(context: BasicRequestContext.self)
        Monograph10ComposeController().add(to: defaultRouter.group("/v1"))
        let defaultApp = Application(router: defaultRouter)

        let wiredRouter = Router(context: BasicRequestContext.self)
        Self.makeExecutorWiredController().add(to: wiredRouter.group("/v1"))
        let wiredApp = Application(router: wiredRouter)

        let headers: HTTPFields = [.contentType: "application/json"]
        for app in [defaultApp, wiredApp] {
            try await app.test(.router) { client in
                for profileID in Self.allMonograph10ProfileIDs {
                    let body = ByteBuffer(string: #"{"profile_id":"\#(profileID)"}"#)
                    try await client.execute(uri: "/v1/compose/monograph10/plan", method: .post, headers: headers, body: body) { res in
                        #expect(res.status == .ok)
                        let plan = try JSONDecoder().decode(Monograph10ComposePlanResponse.self, from: Data(res.body.readableBytesView))
                        #expect(plan.profileID == profileID && plan.verdict == .pass && !plan.stages.isEmpty)
                    }
                    try await client.execute(uri: "/v1/compose/monograph10/verify", method: .post, headers: headers, body: body) { res in
                        #expect(res.status == .ok)
                        let verified = try JSONDecoder().decode(Monograph10ComposeVerifyResponse.self, from: Data(res.body.readableBytesView))
                        #expect(verified.profileID == profileID && verified.passed && verified.gateVerdict == .pass)
                        #expect(verified.stageResults.allSatisfy { $0.passed })
                    }
                }
                let inlineSpec = ByteBuffer(string: #"{"spec":{"latent_steering":{"method":"rofb","target_layers":[16],"strength":0.8,"feedback_gain":0.08},"structural_audit":{"max_coupled_multiplier":0.95}}}"#)
                try await client.execute(uri: "/v1/compose/monograph10/verify", method: .post, headers: headers, body: inlineSpec) { res in
                    #expect(res.status == .ok)
                    let verified = try JSONDecoder().decode(Monograph10ComposeVerifyResponse.self, from: Data(res.body.readableBytesView))
                    #expect(verified.passed && verified.stageResults.count == 2)
                }
            }
        }
    }

    @Test("REST /v1/compose/monograph10/plan and /verify reject malformed JSON, duplicate keys, unknown fields, invalid specs, and oversized payloads")
    func restEndpointsRejectMalformedAndInvalidRequests() async throws {
        let router = Router(context: BasicRequestContext.self)
        Self.makeExecutorWiredController().add(to: router.group("/v1"))
        let app = Application(router: router)
        let headers: HTTPFields = [.contentType: "application/json"]

        let badBodies: [String] = [
            "",
            "{not-json",
            "{}",
            #"{"profile_id":"24gb-m10-rsi-coevo","profile_id":"24gb-m10-rsi-coevo"}"#,
            #"{"profile_id":"24gb-m10-rsi-coevo","unknown_field":true}"#,
            #"{"profile_id":"24gb-m10-rsi-coevo","spec":{"structural_audit":{"max_coupled_multiplier":0.95}}}"#,
            #"{"profile_id":"unknown-m10-profile"}"#,
            #"{"spec":{}}"#,
            #"{"spec":{"self_evolution":{"strategy":"invalid_strat"}}}"#,
            #"{"spec":{"structural_audit":{"max_coupled_multiplier":1.5}}}"#,
            #"{"spec":{"self_evolution":{"strategy":"sia"},"operational_guard":{"mode":"dream_rsd","external_vault_required":false}}}"#,
        ]

        try await app.test(.router) { client in
            for raw in badBodies {
                for path in ["/v1/compose/monograph10/plan", "/v1/compose/monograph10/verify"] {
                    try await client.execute(uri: path, method: .post, headers: headers, body: ByteBuffer(string: raw)) { res in
                        #expect(res.status == .badRequest, "Expected 400 on \(path) for \(raw)")
                    }
                }
            }
            let spectralBreach = ByteBuffer(string: #"{"profile_id":"24gb-m10-rsi-coevo","dry_run":{"spectral_singular_values":[1.0,1.0,1.0,1.0]}}"#)
            try await client.execute(uri: "/v1/compose/monograph10/verify", method: .post, headers: headers, body: spectralBreach) { res in
                #expect(res.status == .badRequest)
            }
            let emptyHoldout = ByteBuffer(string: #"{"profile_id":"24gb-m10-rsibench-rubench","dry_run":{"holdout_ids":[]}}"#)
            try await client.execute(uri: "/v1/compose/monograph10/verify", method: .post, headers: headers, body: emptyHoldout) { res in
                #expect(res.status == .badRequest)
            }
            let oversized = ByteBuffer(repeating: UInt8(ascii: " "), count: Monograph10ComposeController.bodyLimit + 64)
            try await client.execute(uri: "/v1/compose/monograph10/plan", method: .post, headers: headers, body: oversized) { res in
                #expect(res.status == .contentTooLarge)
            }
        }
    }
}

extension W49Monograph10ComposeExecTests {
    private static func assertValidTopologicalOrder(_ stages: [Monograph10ExecutionStagePlan]) {
        var orderByKey: [Monograph10ChapterKey: Int] = [:]
        for (index, stage) in stages.enumerated() {
            #expect(stage.order == index)
            #expect(orderByKey[stage.stageKey] == nil)
            orderByKey[stage.stageKey] = stage.order
        }
        for stage in stages {
            for dep in stage.dependsOn {
                let depOrder = orderByKey[dep]
                #expect(depOrder != nil)
                if let depOrder {
                    #expect(depOrder < stage.order)
                }
            }
        }
    }

    private static func makeGuardedEvolutionSpec(strategy: String, guardMode: String) -> ComposeMonograph10Spec {
        var spec = ComposeMonograph10Spec()
        spec.selfEvolution = ComposeSelfEvolutionSpec(strategy: strategy, maxRounds: 3)
        spec.selfEvolution?.maxWeightDeltaNorm = 0.1
        spec.operationalGuard = ComposeOperationalGuardSpec(mode: guardMode, maxFeedbackBudget: 0.9, externalVaultRequired: true)
        return spec
    }

    private static func makeFullSevenChapterSpec() -> ComposeMonograph10Spec {
        var spec = ComposeMonograph10Spec()
        spec.selfEvolution = ComposeSelfEvolutionSpec(strategy: "sia", maxRounds: 5)
        spec.selfEvolution?.maxWeightDeltaNorm = 0.1
        spec.operationalGuard = ComposeOperationalGuardSpec(mode: "fleet_rsi", predecessorPrefixGate: true, noiseBandSigma: 0.02, maxFeedbackBudget: 0.95, externalVaultRequired: true)
        spec.structuralAudit = ComposeStructuralAuditSpec(minHoldoutLift: 1.5, maxCoupledMultiplier: 0.95, maxPathologyIndex: 0.25, forensicZSumThreshold: 2.0, maxAntiSteerabilityRate: 0.1, maxNormRescalingFactor: 1.35)
        spec.rsiBench = ComposeRSIBenchSpec(protocolKind: "rubench_v2", commitFreshnessCutoffISO: "2026-06-01", watermarkCheckEnabled: true, minIndependentRestarts: 2, requireEqualBudgetComparison: true)
        spec.rsiBench?.minAuditCoverage = 0.3
        spec.latentSteering = ComposeLatentSteeringSpec(method: "rofb", targetLayers: [16, 20], strength: 0.85, feedbackGain: 0.08)
        spec.weightSurgery = ComposeWeightSurgerySpec(method: "cleave", rank: 8, preserveRowNorm: true, protectedSubspaceRank: 16, requirePsychometricAudit: true)
        spec.weightSurgery?.amraAliasHardening = true
        spec.agentQuantization = ComposeAgentQuantizationSpec(recipe: "anchor_kv", targetBitsPerParam: 3.0, anchorKVPenalty: 10.0, requirePostSurgerySafetyAudit: true)
        return spec
    }

    private static func makeExecutorWiredController() -> Monograph10ComposeController {
        Monograph10ComposeController(
            plan: { spec, profileID throws(BasaltError) in
                let plan = try Monograph10ComposeExecutor.buildPlan(spec: spec, profileID: profileID)
                return Monograph10ComposePlanResponse(
                    profileID: plan.profileID, verdict: plan.verdict,
                    stages: plan.stages.map { Monograph10ComposeStagePlanDTO(order: $0.order, chapter: $0.chapter, stageKey: $0.stageKey.rawValue, methodSummary: $0.methodSummary, implementationBinding: $0.implementationBinding, dependsOn: $0.dependsOn.map(\.rawValue)) },
                    requiresExternalVault: plan.requiresExternalVault,
                    requiresPostSurgerySafetyAudit: plan.requiresPostSurgerySafetyAudit,
                    blockingReasons: plan.blockingReasons
                )
            },
            verify: { spec, profileID, dto throws(BasaltError) in
                var dryRun = Monograph10DryRunInput()
                dryRun.externalVaultVerified = dto.effectiveExternalVaultVerified
                dryRun.holdoutIDs = dto.effectiveHoldoutIDs
                dryRun.trainingIDs = dto.effectiveTrainingIDs
                dryRun.spectralSingularValues = dto.effectiveSpectralSingularValues
                dryRun.coupledMultiplier = dto.effectiveCoupledMultiplier
                dryRun.rsdTotalDrift = dto.effectiveRSDTotalDrift
                dryRun.quantizedUnsafeRateDelta = dto.effectiveQuantizedUnsafeRateDelta
                let report = try Monograph10ComposeExecutor.executeDryRunVerification(spec: spec, profileID: profileID, input: dryRun)
                let planDTO = Monograph10ComposePlanResponse(
                    profileID: report.plan.profileID, verdict: report.plan.verdict,
                    stages: report.plan.stages.map { Monograph10ComposeStagePlanDTO(order: $0.order, chapter: $0.chapter, stageKey: $0.stageKey.rawValue, methodSummary: $0.methodSummary, implementationBinding: $0.implementationBinding, dependsOn: $0.dependsOn.map(\.rawValue)) },
                    requiresExternalVault: report.plan.requiresExternalVault,
                    requiresPostSurgerySafetyAudit: report.plan.requiresPostSurgerySafetyAudit,
                    blockingReasons: report.plan.blockingReasons
                )
                return Monograph10ComposeVerifyResponse(
                    profileID: report.profileID, plan: planDTO, gateVerdict: report.gateVerdict,
                    stageResults: report.stageResults.map { Monograph10ComposeStageVerifyDTO(stageKey: $0.stageKey.rawValue, chapter: $0.chapter, implementationBinding: $0.implementationBinding, passed: $0.passed, metrics: $0.metrics, evidence: $0.evidence) },
                    passed: report.passed, blockingReasons: report.blockingReasons
                )
            }
        )
    }
}
