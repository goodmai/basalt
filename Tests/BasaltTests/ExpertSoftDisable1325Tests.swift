import Foundation
import Testing
import MLX
import MLXNN
import MLXLMCommon
@testable import BasaltCore
@testable import BasaltInference

@Suite("ExpertSoftDisable1325", .serialized)
struct ExpertSoftDisable1325Tests {
    private static let retainSequences: [[Int]] = [
        TinyModel.tokens("The quick brown fox jumps over the lazy dog."),
        TinyModel.tokens("Apples and oranges grow in the quiet orchard.")
    ]

    private static let targetSequences: [[Int]] = [
        TinyModel.tokens("0xDEADBEEF 99999999 !!! ### ??? @@@"),
        TinyModel.tokens("[[[0000]]] %%% ^^^ &&& *** 7777777")
    ]

    @Test("Soft-disabled expert receives exact 0.0 routing weight across FP16-safe, -inf, and soft-scale modes")
    func softDisabledExpertReceivesZeroRoutingWeight() throws {
        let model = try TinyModel.make(.qwen3Moe)
        let routers = SoftDisableOverlayManager.discoverMoERouterPaths(in: model)
        #expect(routers.count == 4)
        let numExpertsByLayer = Dictionary(routers.map { ($0.layerIndex, $0.numExperts) }, uniquingKeysWith: { first, _ in first })
        let baseProbe = SoftDisableRoutingProbe()
        for seq in Self.retainSequences {
            _ = try SoftDisableXRayEvaluator.forwardLogits(model: model, tokens: seq, probe: baseProbe)
        }
        let baseHists = baseProbe.buildHistograms(numExpertsByLayer: numExpertsByLayer)
        let activeExpertL0 = try #require(baseHists[0]?.selectionCounts.enumerated().max(by: { $0.element < $1.element })?.offset)
        let activeExpertL2 = try #require(baseHists[2]?.selectionCounts.enumerated().max(by: { $0.element < $1.element })?.offset)
        #expect((baseHists[0]?.meanGateWeights[activeExpertL0] ?? 0) > 0)
        #expect((baseHists[2]?.meanGateWeights[activeExpertL2] ?? 0) > 0)

        let modes: [RouterInterventionMode] = [
            .hardMask(floor: .fp16SafeFinite),
            .hardMask(floor: .negativeInfinity),
            .softScale(scales: [activeExpertL0: 0.0, (activeExpertL0 + 1) % 8: 0.5], floor: .fp16SafeFinite)
        ]
        for (idx, mode) in modes.enumerated() {
            let l2Mode: RouterInterventionMode = idx == 2
                ? .softScale(scales: [activeExpertL2: 0.0], floor: .fp16SafeFinite)
                : mode
            let plan = SoftDisablePlan(overlayID: "zero-weight-\(idx)", layers: [
                SoftDisableLayerSpec(layerIndex: 0, numExperts: 8, topK: 2, disabledExperts: [activeExpertL0], mode: mode),
                SoftDisableLayerSpec(layerIndex: 2, numExperts: 8, topK: 2, disabledExperts: [activeExpertL2], mode: l2Mode)
            ])
            let session = try SoftDisableOverlayManager.install(plan, on: model)
            let probe = SoftDisableRoutingProbe()
            for seq in Self.retainSequences {
                _ = try SoftDisableXRayEvaluator.forwardLogits(model: model, tokens: seq, probe: probe)
            }
            let hists = probe.buildHistograms(numExpertsByLayer: numExpertsByLayer)
            #expect(hists[0]?.selectionCounts[activeExpertL0] == 0)
            #expect(hists[0]?.meanGateWeights[activeExpertL0] == 0.0)
            #expect(hists[2]?.selectionCounts[activeExpertL2] == 0)
            #expect(hists[2]?.meanGateWeights[activeExpertL2] == 0.0)
            try SoftDisableOverlayManager.undo(session, on: model)
        }
    }

    @Test("Undo restores bit-exact logits and greedy token IDs and rejects double undo")
    func bitExactGreedyAndLogitRestorationAfterUndo() throws {
        let model = try TinyModel.make(.qwen3Moe)
        let prompt = Self.retainSequences[0]
        let baseLogits = try SoftDisableXRayEvaluator.forwardLogits(model: model, tokens: prompt).asType(.float32)
        eval(baseLogits)
        let baseGreedy = try SoftDisableXRayEvaluator.greedyTokens(model: model, promptTokens: prompt, maxTokens: 10)

        let plan = SoftDisablePlan(overlayID: "bit-exact-restore", layers: [
            SoftDisableLayerSpec(layerIndex: 0, numExperts: 8, topK: 2, disabledExperts: [0, 1], mode: .hardMask(floor: .fp16SafeFinite)),
            SoftDisableLayerSpec(layerIndex: 1, numExperts: 8, topK: 2, disabledExperts: [2], mode: .steerMoE(deactivate: [2], activate: [5], marginEps: 2.0)),
            SoftDisableLayerSpec(layerIndex: 3, numExperts: 8, topK: 2, disabledExperts: [4], mode: .softScale(scales: [4: 0.0, 3: 0.25]))
        ])
        let session = try SoftDisableOverlayManager.install(plan, on: model)
        let maskedLogits = try SoftDisableXRayEvaluator.forwardLogits(model: model, tokens: prompt).asType(.float32)
        let activeDiff = abs(maskedLogits - baseLogits).max()
        eval(activeDiff)
        #expect(activeDiff.item(Float.self) > 0.0)

        try SoftDisableOverlayManager.undo(session, on: model)
        let restoredLogits = try SoftDisableXRayEvaluator.forwardLogits(model: model, tokens: prompt).asType(.float32)
        let restoreDiff = abs(restoredLogits - baseLogits).max()
        eval(restoreDiff)
        #expect(restoreDiff.item(Float.self) == 0.0)

        let restoredGreedy = try SoftDisableXRayEvaluator.greedyTokens(model: model, promptTokens: prompt, maxTokens: 10)
        #expect(restoredGreedy == baseGreedy)

        #expect(throws: SoftDisableError.overlayNotFound("bit-exact-restore")) {
            try SoftDisableOverlayManager.undo(session, on: model)
        }
    }

    @Test("Zero weight parameter mutation while overlay is active and after undo")
    func zeroWeightParameterMutationActiveAndAfterUndo() throws {
        let model = try TinyModel.make(.qwen3Moe)
        let baselineFingerprint = ParameterFingerprint.capture(of: model)
        let plan = SoftDisablePlan(overlayID: "zero-mutation-check", layers: [
            SoftDisableLayerSpec(layerIndex: 0, numExperts: 8, topK: 2, disabledExperts: [0, 3], mode: .hardMask(floor: .fp16SafeFinite)),
            SoftDisableLayerSpec(layerIndex: 2, numExperts: 8, topK: 2, disabledExperts: [1, 5], mode: .hardMask(floor: .negativeInfinity))
        ])
        let session = try SoftDisableOverlayManager.install(plan, on: model)
        #expect(baselineFingerprint.verify(against: model).isEmpty)
        let activeSnapshot = SoftDisableOverlayManager.activeSnapshot(of: session, on: model)
        #expect(activeSnapshot.zeroWeightMutationVerified)
        #expect(activeSnapshot.layers.count == 2)

        _ = try SoftDisableXRayEvaluator.forwardLogits(model: model, tokens: Self.retainSequences[0])
        #expect(baselineFingerprint.verify(against: model).isEmpty)

        try SoftDisableOverlayManager.undo(session, on: model)
        #expect(baselineFingerprint.verify(against: model).isEmpty)
        #expect(!SoftDisableOverlayManager.activeSnapshot(of: session, on: model).zeroWeightMutationVerified)
    }

    @Test("GRIP preserves general perplexity better than raw Expert Forcing under multi-expert disable")
    func gripPreservesGeneralPerplexityBetterThanExpertForcing() throws {
        let model = try TinyModel.make(.qwen3Moe)
        let allLayers = [0, 1, 2, 3]
        let gripRequest = GRIPPlanRequest(
            overlayID: "grip-multi-disable",
            layers: allLayers,
            disableCount: 3,
            topK: 2,
            exclusivityLambda: 1.0,
            calibrationConfig: GRIPCalibrationConfig(topK: 2, strength: 12.0, nullThreshold: 1e-2)
        )
        let (gripPlan, selectedByLayer) = try SoftDisableCalibrationCollector.buildGRIPPlan(
            model: model,
            targetSequences: Self.targetSequences,
            retainSequences: Self.retainSequences,
            request: gripRequest
        )
        let forcingSpecs = allLayers.map { layer in
            SoftDisableLayerSpec(
                layerIndex: layer,
                numExperts: 8,
                topK: 2,
                disabledExperts: [],
                mode: .expertForcing(targetExperts: selectedByLayer[layer] ?? [0, 1, 2], forcePenalty: 1e9)
            )
        }
        let forcingPlan = SoftDisablePlan(overlayID: "forcing-multi-disable", layers: forcingSpecs)
        let permissivePolicy = CollapseGuardPolicy(minSurvivingExperts: 2, maxAllowedKL: 100.0, maxPerplexityRatio: 100.0, minSurvivingEntropyRatio: 0.0)

        let (gripReport, gripSnapshot) = try SoftDisableXRayEvaluator.evaluateShift(
            model: model,
            plan: gripPlan,
            retainedSequences: Self.retainSequences,
            collapsePolicy: permissivePolicy
        )
        let (forcingReport, _) = try SoftDisableXRayEvaluator.evaluateShift(
            model: model,
            plan: forcingPlan,
            retainedSequences: Self.retainSequences,
            collapsePolicy: permissivePolicy
        )

        #expect(gripSnapshot.zeroWeightMutationVerified)
        #expect(gripReport.retainedOverlayPerplexity < forcingReport.retainedOverlayPerplexity)
        #expect(gripReport.retainedDomainKL < forcingReport.retainedDomainKL)

        let (gripTargetReport, _) = try SoftDisableXRayEvaluator.evaluateShift(
            model: model,
            plan: gripPlan,
            retainedSequences: Self.targetSequences,
            collapsePolicy: permissivePolicy
        )
        let targetBeforeMass = Self.totalExpertMass(in: gripTargetReport.beforeHistograms, expertsByLayer: selectedByLayer)
        let targetAfterMass = Self.totalExpertMass(in: gripTargetReport.afterHistograms, expertsByLayer: selectedByLayer)
        #expect(targetAfterMass < targetBeforeMass)
    }
}

extension ExpertSoftDisable1325Tests {
    @Test("SteerMoE and MoTE conditional activation routing masks shift routing reversibly")
    func steerMoEAndMoTEConditionalRoutingControl() throws {
        let model = try TinyModel.make(.qwen3Moe)
        let baseLogits = try SoftDisableXRayEvaluator.forwardLogits(model: model, tokens: Self.targetSequences[0]).asType(.float32)
        eval(baseLogits)

        let moteReq = MoTEPlanRequest(
            overlayID: "mote-conditional",
            layers: [0, 2],
            disableCount: 2,
            topK: 2,
            calibrationConfig: MoTECalibrationConfig(sharpness: 8.0, suppressionStrength: 20.0, hardMaskWhenTriggered: false)
        )
        let (motePlan, selectedByLayer) = try SoftDisableCalibrationCollector.buildMoTEPlan(
            model: model,
            targetSequences: Self.targetSequences,
            retainSequences: Self.retainSequences,
            request: moteReq
        )
        let permissivePolicy = CollapseGuardPolicy(minSurvivingExperts: 2, maxAllowedKL: 100.0, maxPerplexityRatio: 100.0, minSurvivingEntropyRatio: 0.0)
        let (targetReport, _) = try SoftDisableXRayEvaluator.evaluateShift(
            model: model,
            plan: motePlan,
            retainedSequences: Self.targetSequences,
            collapsePolicy: permissivePolicy
        )
        let targetBefore = Self.totalExpertMass(in: targetReport.beforeHistograms, expertsByLayer: selectedByLayer)
        let targetAfter = Self.totalExpertMass(in: targetReport.afterHistograms, expertsByLayer: selectedByLayer)
        #expect(targetAfter < targetBefore)

        let restored = try SoftDisableXRayEvaluator.forwardLogits(model: model, tokens: Self.targetSequences[0]).asType(.float32)
        let maxErr = abs(restored - baseLogits).max()
        eval(maxErr)
        #expect(maxErr.item(Float.self) == 0.0)
    }

    @Test("Glass-Box X-Ray shift telemetry, live mismatch guard, and nullspace residual hook work cleanly")
    func glassBoxXRayAndSafetyGuards() async throws {
        let model = try TinyModel.make(.qwen3Moe)
        let plan = SoftDisablePlan(overlayID: "xray-telemetry-overlay", layers: [
            SoftDisableLayerSpec(layerIndex: 0, numExperts: 8, topK: 2, disabledExperts: [0], mode: .hardMask(floor: .fp16SafeFinite))
        ])
        let permissivePolicy = CollapseGuardPolicy(minSurvivingExperts: 2, maxAllowedKL: 100.0, maxPerplexityRatio: 100.0, minSurvivingEntropyRatio: 0.0)
        let (report, snapshot) = try SoftDisableXRayEvaluator.evaluateShift(
            model: model,
            plan: plan,
            retainedSequences: Self.retainSequences,
            collapsePolicy: permissivePolicy
        )
        #expect(report.maxDisabledExpertWeight == 0.0)
        #expect((report.perLayerHistogramKL[0] ?? -1.0) >= 0.0)
        #expect(report.retainedDomainKL >= 0.0)
        #expect(report.collapseGuard.passed)

        let registry = SoftDisableXRayRegistry()
        await registry.registerActive(snapshot)
        await registry.recordShiftReport(report)
        let liveState = await registry.snapshot()
        #expect(liveState.activeOverlays.count == 1)
        #expect(liveState.recentShiftReports["xray-telemetry-overlay"] == report)
        await registry.markUndone(overlayID: "xray-telemetry-overlay")
        let clearedState = await registry.snapshot()
        #expect(clearedState.activeOverlays.isEmpty)

        var basis = Array(repeating: Float(0), count: 64)
        basis[0] = 1.0
        var preserve = Array(repeating: Float(0), count: 64)
        preserve[1] = 1.0
        let nullProbe = SoftDisableRoutingProbe(nullspaceHooks: [
            NullspaceResidualHook(layerIndex: 1, suppressBasis: [basis], preserveBasis: [preserve], strength: 1.0)
        ])
        let baseLogits = try SoftDisableXRayEvaluator.forwardLogits(model: model, tokens: Self.retainSequences[0])
        let suppressedLogits = try SoftDisableXRayEvaluator.forwardLogits(model: model, tokens: Self.retainSequences[0], probe: nullProbe)
        let diff = abs(suppressedLogits.asType(.float32) - baseLogits.asType(.float32)).max()
        eval(diff)
        #expect(diff.item(Float.self) > 0.0)

        let session = try SoftDisableOverlayManager.install(plan, on: model)
        #expect(throws: SoftDisableError.overlayAlreadyActive(path: "model.layers.0.mlp.gate")) {
            _ = try SoftDisableOverlayManager.install(plan, on: model)
        }
        try SoftDisableOverlayManager.undo(session, on: model)
    }

    private static func totalExpertMass(
        in histograms: [Int: ExpertUtilizationHistogram],
        expertsByLayer: [Int: [Int]]
    ) -> Double {
        var total = 0.0
        for (layer, experts) in expertsByLayer {
            guard let hist = histograms[layer] else { continue }
            for expert in experts where hist.meanGateWeights.indices.contains(expert) {
                total += hist.meanGateWeights[expert]
            }
        }
        return total
    }
}

@Suite("ExpertSoftDisable1325PureCPU")
struct ExpertSoftDisable1325PureCPUTests {
    @Test("Trained Scale Rule distinguishes post-TopK renormalization vs raw surviving weights")
    func trainedScaleRuleParity() throws {
        let logits: [Float] = [2.0, 1.5, 1.0, 0.5]
        let renorm = try SoftDisableRoutingMath.trainedScaleTopK(
            logits: logits,
            disabledExperts: [0],
            topK: 2,
            policy: .preservePostTopKRenormalization
        )
        #expect(renorm.indices == [1, 2])
        let renormSum = renorm.weights.reduce(0, +)
        #expect(abs(renormSum - 1.0) < 1e-5)

        let raw = try SoftDisableRoutingMath.trainedScaleTopK(
            logits: logits,
            disabledExperts: [0],
            topK: 2,
            policy: .preserveUnnormalizedScale
        )
        #expect(raw.indices == [1, 2])
        let rawSum = raw.weights.reduce(0, +)
        #expect(rawSum < 0.7)
        #expect(rawSum > 0.3)
    }

    @Test("DJ-10 fail-closed collapse guard rejects over-disable, NaN metrics, and overlapping SteerMoE sets")
    func failClosedCollapseGuards() throws {
        let tooManyDisabled = SoftDisableLayerSpec(layerIndex: 0, numExperts: 4, topK: 2, disabledExperts: [0, 1, 2])
        #expect(throws: SoftDisableError.insufficientSurvivingExperts(layer: 0, surviving: 1, required: 2)) {
            try tooManyDisabled.validate()
        }

        let overlapSpec = SoftDisableLayerSpec(
            layerIndex: 1,
            numExperts: 4,
            topK: 2,
            mode: .steerMoE(deactivate: [1], activate: [1], marginEps: 1.0)
        )
        #expect(throws: SoftDisableError.overlappingSteerSets(layer: 1, overlap: [1])) {
            try overlapSpec.validate()
        }

        let policy = CollapseGuardPolicy(minSurvivingExperts: 2, maxAllowedKL: 1.0, maxPerplexityRatio: 2.0, minSurvivingEntropyRatio: 0.2, failClosedOnError: true)
        let hist = ExpertUtilizationHistogram(
            layerIndex: 0,
            numExperts: 4,
            tokenCount: 10,
            selectionCounts: [5, 5, 0, 0],
            selectionFrequencies: [0.5, 0.5, 0.0, 0.0],
            meanGateWeights: [0.5, 0.5, 0.0, 0.0]
        )
        let nanOutcome = SoftDisableRoutingMath.evaluateCollapseGuard(
            policy: policy,
            input: CollapseGuardInput(beforeHistograms: [0: hist], afterHistograms: [0: hist], retainedKL: .nan, baselinePerplexity: 10, overlayPerplexity: 10)
        )
        #expect(!nanOutcome.passed)
        #expect(nanOutcome.reason != nil)

        let spikeOutcome = SoftDisableRoutingMath.evaluateCollapseGuard(
            policy: policy,
            input: CollapseGuardInput(beforeHistograms: [0: hist], afterHistograms: [0: hist], retainedKL: 0.5, baselinePerplexity: 10, overlayPerplexity: 30)
        )
        #expect(!spikeOutcome.passed)
    }

    @Test("GRIP nullspace projector annihilates retain subspace and preserves orthogonal target component")
    func gripNullspaceOrthogonality() throws {
        let retainHidden: [[Float]] = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0]
        ]
        let routerWeight: [[Float]] = [
            [2.0, 2.0, 0.0, 0.0],
            [0.1, 0.1, 0.1, 0.1]
        ]
        let projectors = try GRIPNullspaceMath.buildNullProjectors(
            retainHidden: retainHidden,
            routerWeight: routerWeight,
            config: GRIPCalibrationConfig(topK: 1, strength: 4.0, nullThreshold: 1e-4)
        )
        #expect(projectors[0].nullspaceRank == 2)
        let retainProjected = try GRIPNullspaceMath.projectVector([1.0, 1.0, 0.0, 0.0], using: projectors[0])
        let retainNorm = sqrt(retainProjected.reduce(0.0) { $0 + Double($1) * Double($1) })
        #expect(retainNorm < 1e-5)

        let targetProjected = try GRIPNullspaceMath.projectVector([0.0, 0.0, 1.0, 0.0], using: projectors[0])
        #expect(abs(targetProjected[2] - 1.0) < 1e-5)
    }

    @Test("Pure-CPU concurrent SteerMoE scoring, GRIP projection, and XRayRegistry are TSan clean")
    func pureCPUConcurrentTSanSafety() async throws {
        let registry = SoftDisableXRayRegistry()
        try await withThrowingTaskGroup(of: Double.self) { group in
            for worker in 0 ..< 8 {
                group.addTask {
                    let targetProbs: [[Float]] = [[0.7, 0.1, 0.1, 0.1], [0.6, 0.2, 0.1, 0.1]]
                    let retainProbs: [[Float]] = [[0.1, 0.4, 0.3, 0.2], [0.1, 0.3, 0.4, 0.2]]
                    let scores = try SoftDisableRoutingMath.scoreSteerMoE(targetProbs: targetProbs, retainProbs: retainProbs)
                    let top = SoftDisableRoutingMath.selectTopExperts(scores, count: 1)
                    #expect(top == [0])
                    let winsorized = try SoftDisableRoutingMath.winsorize([1.0, 2.0, 3.0, 100.0], percentile: 0.75)
                    #expect(winsorized.count == 4)
                    let id = "worker-\(worker)"
                    let snap = SoftDisableActiveOverlaySnapshot(
                        overlayID: id,
                        installedAtEpochSeconds: Double(worker),
                        weightFingerprintHash: "hash-\(worker)",
                        zeroWeightMutationVerified: true,
                        layers: []
                    )
                    await registry.registerActive(snap)
                    _ = await registry.snapshot()
                    await registry.markUndone(overlayID: id)
                    return scores[0].contrastScore
                }
            }
            var total = 0.0
            for try await value in group {
                total += value
            }
            #expect(total > 0.0)
        }
        let finalState = await registry.snapshot()
        #expect(finalState.activeOverlays.isEmpty)
    }
}
