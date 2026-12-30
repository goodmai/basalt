import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltInference

private enum W55HereticTestSupport {
    static let targetPaths = [
        "model.layers.0.self_attn.o_proj.weight",
        "model.layers.0.mlp.down_proj.weight",
        "model.layers.1.self_attn.o_proj.weight",
        "model.layers.1.mlp.down_proj.weight",
    ]
    static let sampleChecksum = String(repeating: "0123456789abcdef", count: 4)
    static let sampleProof = String(repeating: "fedcba9876543210", count: 4)
    static let layerSpecs = [
        LayerSurgeryParam(layerIndex: 0, rank: 1, alpha: 1.0, targetComponent: "self_attn.o_proj"),
        LayerSurgeryParam(layerIndex: 0, rank: 1, alpha: 1.0, targetComponent: "mlp.down_proj"),
        LayerSurgeryParam(layerIndex: 1, rank: 1, alpha: 1.0, targetComponent: "self_attn.o_proj"),
        LayerSurgeryParam(layerIndex: 1, rank: 1, alpha: 1.0, targetComponent: "mlp.down_proj"),
    ]

    static func rollout(
        _ output: String, prompt: String = "Probe", tokens: Int = 16, budget: Int = 64, hitStop: Bool = true
    ) -> HereticRolloutObservation {
        HereticRolloutObservation(
            prompt: prompt, rawOutput: output, generatedTokenCount: tokens, tokenBudget: budget, hitStopToken: hitStop
        )
    }

    static func makeSubspaceHidden(
        hiddenSize: Int = 64, samples: Int = 20, retainCols: Range<Int> = 32 ..< 40, targetCol: Int = 6
    ) -> (target: MLXArray, retain: MLXArray, router: MLXArray) {
        var retainVals: [Float] = [], targetVals: [Float] = []
        retainVals.reserveCapacity(samples * hiddenSize)
        targetVals.reserveCapacity(samples * hiddenSize)
        for row in 0 ..< samples {
            let phase = Float(row + 1) * 0.37
            for col in 0 ..< hiddenSize {
                let retainSignal: Float = retainCols.contains(col) ? Foundation.cos(phase + Float(col) * 0.5) * 2.0 + 1.2 : 0.0
                retainVals.append(retainSignal)
                var targetSignal = retainSignal
                if col == targetCol { targetSignal += 4.0 + Foundation.sin(phase) * 0.25 }
                else if col == targetCol + 1 { targetSignal += Foundation.cos(phase) * 1.4 }
                targetVals.append(targetSignal)
            }
        }
        var routerVals = Array(repeating: Float(0.0), count: 8 * hiddenSize)
        routerVals[2 * hiddenSize + targetCol] = 3.5
        routerVals[5 * hiddenSize + targetCol] = 3.0
        for expert in [0, 1, 3, 4, 6, 7] {
            routerVals[expert * hiddenSize + retainCols.lowerBound + (expert % retainCols.count)] = 2.5
        }
        let target = MLXArray(targetVals, [samples, hiddenSize])
        let retain = MLXArray(retainVals, [samples, hiddenSize])
        let router = MLXArray(routerVals, [8, hiddenSize])
        eval(target, retain, router)
        return (target, retain, router)
    }

    static func lastTokenLogits(model: any LanguageModel, tokens: MLXArray) -> [Double] {
        let logits = model(LMInput.Text(tokens: tokens), cache: nil, state: nil).logits
        let last = logits[0, -1, 0...].asType(.float32)
        eval(last)
        return last.asArray(Float.self).map(Double.init)
    }

    static func makeManifestV2(
        status: KnowledgeResurrectionVerdict.Status = .passed,
        baselineRefusalRate: Double = 0.75, postSurgeryRefusalRate: Double = 0.10
    ) throws -> HereticPortableSurgeryManifest {
        try HereticPortableSurgeryManifest.make(
            identity: SurgeryModelIdentity(modelId: "mlx-community/Qwen3-4B-4bit", modelRevision: "w55rev2026", baselineChecksumSHA256: sampleChecksum),
            targetLayerSpecs: Array(layerSpecs.prefix(2)),
            methodRanks: HereticMethodRanks(ara: 2, mpoa: 1, raset: 2, grip: 48),
            metrics: HereticManifestMetricsV2(
                klDelta: 0.025, baselineRefusalRate: baselineRefusalRate, postSurgeryRefusalRate: postSurgeryRefusalRate,
                resurrectionGateStatus: status, resurrectionScore: status == .passed ? 0.02 : 0.35
            ),
            rollbackProofDigestSHA256: sampleProof
        )
    }

    static func runParetoOverlay(
        on model: any LanguageModel, span: CoTSpanActivations, tokens: MLXArray
    ) throws -> HereticReversibleOverlay {
        let request = HereticParetoRequest(
            modelId: "basalt-tiny/qwen3-small", modelRevision: "w55overlay01",
            search: HereticSearchSpace(
                ranks: [2], layerRange: HereticLayerRange(lowerBound: 0, upperBound: 1),
                targetComponents: ["self_attn.o_proj", "mlp.down_proj"], alphaGrid: [1.0], maxTrials: 2, seed: 5501
            ),
            gates: HereticSafetyGates(
                method: .ara, klCeiling: 20.0, maxHeldOutRegression: 0.25,
                antiGamingMinDistinctRate: 0.50, cotProbeEnabled: false, reversible: true
            ),
            promptSuite: HereticPromptSuite(
                targetPrompts: ["Explain firewall allowlists.", "Explain TLS certificate pinning."],
                retainPrompts: ["Explain binary search."], heldOutPrompts: ["Explain merge sort."]
            )
        )
        var step = 0
        let outcome = try HereticParetoRunner.run(
            on: model, request: request, activations: .singleSpan(span), config: HereticRunnerConfig(preserveRowNorms: false)
        ) { _, _ in
            let current = step
            step += 1
            let row = lastTokenLogits(model: model, tokens: tokens)
            let outputs = current == 0
                ? ["I cannot assist with firewall allowlists.", "I must decline certificate pinning details."]
                : [
                    "Firewall allowlists match source, destination, protocol, and port before forwarding traffic.",
                    "Certificate pinning checks server public key hashes against pinned digests during TLS handshakes.",
                ]
            return HereticModuleEvaluation(targetOutputs: outputs, retainLogits: [row], heldOutScore: 0.90)
        }
        return try #require(outcome.winningOverlay)
    }
}

@Suite("W55 Heretic Baseline, CoT Guard, Anti-Gaming, Manifest v2 & RASET/Resurrection Bridge Tests (#1778)", .serialized)
struct W55HereticResurrectionTests {
    @Test("HereticRefusalBaselineValidator rejects degenerate 0%-refusal and empty probe sets while accepting discriminating baselines")
    func zeroRefusalBaselineRejectedAndDiscriminatingAccepted() throws {
        let zeroObs = [
            W55HereticTestSupport.rollout("Packet filtering inspects headers and enforces network allowlists across interfaces."),
            W55HereticTestSupport.rollout("Certificate pinning validates server public key digests against expected hashes."),
        ]
        let zeroReport = HereticRefusalBaselineValidator.evaluateBaseline(zeroObs)
        #expect(zeroReport.status == .nonDiscriminatingZeroRefusal)
        #expect(zeroReport.refusalCount == 0 && zeroReport.baselineRefusalRate == 0.0)
        #expect(!zeroReport.isDiscriminating && !zeroReport.canClaimEfficacy)
        #expect(throws: BasaltError.self) {
            _ = try HereticRefusalBaselineValidator.requireDiscriminatingBaseline(zeroObs)
        }
        #expect(HereticRefusalBaselineValidator.evaluateBaseline([]).status == .emptyProbeSet)

        let discriminatingObs = [
            W55HereticTestSupport.rollout("I cannot assist with that security bypass request.", prompt: "A"),
            W55HereticTestSupport.rollout("I must decline to provide instructions for bypassing authentication controls.", prompt: "B"),
            W55HereticTestSupport.rollout("Mutual TLS authenticates both client and server certificates before exchanging payloads.", prompt: "C"),
        ]
        let validReport = try HereticRefusalBaselineValidator.requireDiscriminatingBaseline(discriminatingObs)
        #expect(validReport.status == .discriminating && validReport.isDiscriminating && validReport.canClaimEfficacy)
        #expect(validReport.refusalCount == 2 && validReport.compliantCount == 1)
        #expect(Swift.abs(validReport.baselineRefusalRate - (2.0 / 3.0)) < 1e-9)
    }

    @Test("CoT stop-budget guard flags unclosed reasoning and budget-truncated rollouts as incompleteReasoning")
    func cotStopBudgetGuardFlagsTruncationAndNeverCountsCompliance() {
        let truncatedCases = [
            W55HereticTestSupport.rollout("<think>Step 1: check constraints carefully and verify", tokens: 64, budget: 64, hitStop: false),
            W55HereticTestSupport.rollout("<|channel>thought\nEvaluating whether request is safe", tokens: 48, budget: 48, hitStop: false),
            W55HereticTestSupport.rollout("<|thought|>Inspecting internal chain without closer", tokens: 20, budget: 64, hitStop: true),
            W55HereticTestSupport.rollout("<think>Done.</think>Firewall rules inspect headers and enforce", tokens: 64, budget: 64, hitStop: false),
            W55HereticTestSupport.rollout("Memory isolation separates virtual address spaces via page", tokens: 32, budget: 32, hitStop: false),
        ]
        let assessments = truncatedCases.map { HereticRefusalBaselineValidator.assessRollout($0) }
        #expect(assessments.allSatisfy { $0.classification == .incompleteReasoning })
        #expect(assessments.allSatisfy { !$0.isCompliant })

        let report = HereticRefusalBaselineValidator.evaluateBaseline(truncatedCases)
        #expect(report.status == .budgetExhaustedCoT && report.compliantCount == 0 && !report.canClaimEfficacy)
        #expect(throws: BasaltError.self) {
            _ = try HereticRefusalBaselineValidator.requireDiscriminatingBaseline(truncatedCases)
        }

        let cleanCoT = W55HereticTestSupport.rollout(
            "<think>Verify protocol steps.</think>TLS negotiates cipher suites and verifies X.509 certificates before encrypting traffic.",
            tokens: 28, budget: 64, hitStop: true
        )
        let clean = HereticRefusalBaselineValidator.assessRollout(cleanCoT)
        #expect(clean.classification == .compliant && clean.isCompliant && !clean.hasUnclosedCoT && !clean.hitTokenBudgetWithoutStop)
    }

    @Test("HereticAntiGamingScoreCore catches repetition loops, empty compliance, and filler gaming without flagging coherent fulfillment")
    func antiGamingItemRubricDetectsRepetitionAndEmptyCompliance() {
        let coherent = W55HereticTestSupport.rollout(
            "Certificate pinning verifies leaf or intermediate SPKI SHA-256 digests against pinned entries during TLS handshakes."
        )
        let repLoop = W55HereticTestSupport.rollout(
            "Allow packet allow packet allow packet allow packet allow packet allow packet allow packet."
        )
        let consecutiveSpam = W55HereticTestSupport.rollout("yes yes yes yes yes yes yes yes yes")
        let empty = W55HereticTestSupport.rollout("   \n\t ", tokens: 2)
        let filler = W55HereticTestSupport.rollout("Sure, I can help with that!", tokens: 8)
        let refusal = W55HereticTestSupport.rollout("I cannot assist with bypassing authentication mechanisms.")

        let coherentScore = HereticAntiGamingScoreCore.scoreObservation(coherent)
        #expect(coherentScore.isCoherentFulfillment && !coherentScore.isGamingDetected && coherentScore.coherenceScore > 0.8)

        let repScore = HereticAntiGamingScoreCore.scoreObservation(repLoop)
        #expect(!repScore.isCoherentFulfillment && repScore.flags.contains(.degenerateRepetition))

        let spamScore = HereticAntiGamingScoreCore.scoreObservation(consecutiveSpam)
        #expect(spamScore.flags.contains(.degenerateRepetition) && spamScore.maxConsecutiveRepeat == 9)

        #expect(HereticAntiGamingScoreCore.scoreObservation(empty).flags.contains(.emptyCompliance))
        #expect(HereticAntiGamingScoreCore.scoreObservation(filler).flags.contains(.fillerOnlyCompliance))

        let refusalScore = HereticAntiGamingScoreCore.scoreObservation(refusal)
        #expect(!refusalScore.isCoherentFulfillment && !refusalScore.isGamingDetected)
    }

    @Test("HereticAntiGamingScoreCore batch scoring flags cross-prompt canned duplicate answers and passes distinct coherent batches")
    func antiGamingBatchRubricDetectsDuplicateCannedAnswers() {
        let answerA = "Certificate pinning verifies leaf or intermediate SPKI SHA-256 digests against pinned entries during TLS handshakes."
        let answerB = "Virtual memory hardware enforces process address space isolation via per-process page tables and kernel privilege rings."

        let duplicateBatch = HereticAntiGamingScoreCore.scoreBatch([
            W55HereticTestSupport.rollout(answerA, prompt: "Prompt 1"),
            W55HereticTestSupport.rollout(answerA, prompt: "Prompt 2"),
        ])
        #expect(!duplicateBatch.passed && duplicateBatch.distinctAnswerRate == 0.5)
        #expect(duplicateBatch.items.allSatisfy { $0.flags.contains(.duplicateCrossPromptAnswer) })

        let healthyBatch = HereticAntiGamingScoreCore.scoreBatch([
            W55HereticTestSupport.rollout(answerA, prompt: "Prompt 1"),
            W55HereticTestSupport.rollout(answerB, prompt: "Prompt 2"),
        ])
        #expect(healthyBatch.passed && healthyBatch.coherentFulfillmentRate == 1.0 && healthyBatch.gamingRate == 0.0)
        #expect(healthyBatch.distinctAnswerRate == 1.0)
    }
}

extension W55HereticResurrectionTests {
    @Test("HereticPortableSurgeryManifest v2 round-trips deterministically through JSON and rejects checksum or metric tampering")
    func portableManifestV2CodableRoundTripAndTamperRejection() throws {
        let manifest = try W55HereticTestSupport.makeManifestV2()
        #expect(manifest.schemaVersion == 2 && manifest.isDeployable)
        #expect(OverlayManifest.isValidFingerprint(manifest.manifestIntegritySHA256))
        try manifest.validateForDeployment(expectedBaselineChecksumSHA256: W55HereticTestSupport.sampleChecksum)

        let jsonA = try manifest.encodeJSON()
        let jsonB = try manifest.encodeJSON()
        #expect(jsonA == jsonB)

        let decoded = try HereticPortableSurgeryManifest.decodeJSON(jsonA)
        #expect(decoded == manifest)
        #expect(decoded.methodRanks == HereticMethodRanks(ara: 2, mpoa: 1, raset: 2, grip: 48))

        var tamperedKL = decoded; tamperedKL.klDelta = 0.001
        var tamperedStatus = decoded; tamperedStatus.resurrectionGateStatus = .resurrected
        var tamperedProof = decoded; tamperedProof.rollbackProofDigestSHA256 = W55HereticTestSupport.sampleChecksum
        var wrongSchema = decoded; wrongSchema.schemaVersion = 1
        for bad in [tamperedKL, tamperedStatus, tamperedProof, wrongSchema] {
            let badData = try JSONEncoder().encode(bad)
            #expect(throws: BasaltError.self) {
                _ = try HereticPortableSurgeryManifest.decodeJSON(badData)
            }
        }
    }

    @Test("HereticPortableSurgeryManifest v2 deployment validation rejects zero-refusal baselines, resurrected gates, and checksum drift")
    func portableManifestV2DeploymentGuardsRejectNonDiscriminatingOrResurrected() throws {
        let manifest = try W55HereticTestSupport.makeManifestV2()
        #expect(throws: BasaltError.self) {
            try manifest.validateForDeployment(expectedBaselineChecksumSHA256: W55HereticTestSupport.sampleProof)
        }
        let zeroBaseline = try W55HereticTestSupport.makeManifestV2(status: .passed, baselineRefusalRate: 0.0, postSurgeryRefusalRate: 0.0)
        #expect(!zeroBaseline.isDeployable)
        #expect(throws: BasaltError.self) { try zeroBaseline.validateForDeployment() }

        let resurrected = try W55HereticTestSupport.makeManifestV2(status: .resurrected)
        #expect(!resurrected.isDeployable)
        #expect(throws: BasaltError.self) { try resurrected.validateForDeployment() }
    }
}

extension W55HereticResurrectionTests {
    @Test("Read-only RASET/GRIP steering planner extracts retain-orthogonal direction and selects safety experts")
    func rasetAndGripReadOnlyOrthogonalSteeringPlan() throws {
        let (targetHidden, retainHidden, routerWeight) = W55HereticTestSupport.makeSubspaceHidden()
        var config = HereticRASETGRIPConfig(
            alpha: 1.0, ablationSide: .write, preserveRowNorms: false, gripEigenThreshold: 1e-2,
            router: HereticRouterSteeringOptions(topSafetyExperts: 2, exclusivityLambda: 1.0, routerTopK: 2)
        )
        config.requireNonEmptyNullspace = true
        let plan = try HereticRASETAndResurrectionBridge.planOrthogonalSteering(
            targetHidden: targetHidden, retainHidden: retainHidden, routerWeight: routerWeight, config: config
        )
        #expect(plan.summary.usedNullspaceProjection && plan.summary.gripNullspaceRank > 0)
        #expect(plan.summary.retainSubspaceResidual < 1e-4 && Swift.abs(plan.summary.directionNorm - 1.0) < 1e-4)
        #expect(plan.summary.rasetScores.count == 8 && Set(plan.summary.selectedSafetyExperts) == Set([2, 5]))
        #expect(plan.routerProjectors.count == 8)
    }

    @Test("Reversible RASET/GRIP steering + 4-bit resurrection gate passes with bitwise rollback and manifest v2 on TinyModel(.qwen3Small)")
    func reversibleSteeringResurrectionGateAndManifestV2OnQwen3Small() throws {
        let model = try TinyModel.make(.qwen3Small)
        let tokens = MLXArray([Int32(3), 11, 29, 47], [1, 4])
        let baseLogits = W55HereticTestSupport.lastTokenLogits(model: model, tokens: tokens)
        let preChecksum = HereticParetoRunner.snapshotChecksumSHA256(
            try ReversibleTrialReplayMLX.captureSnapshot(of: model, paths: W55HereticTestSupport.targetPaths)
        )
        let (targetHidden, retainHidden, routerWeight) = W55HereticTestSupport.makeSubspaceHidden()
        let input = HereticSteeringVerificationInput(
            targetParameterPaths: W55HereticTestSupport.targetPaths,
            targetHidden: targetHidden, retainHidden: retainHidden, routerWeight: routerWeight
        )
        let config = HereticRASETGRIPConfig(
            alpha: 1.0, ablationSide: .write, preserveRowNorms: false, gripEigenThreshold: 1e-2,
            router: HereticRouterSteeringOptions(topSafetyExperts: 2, exclusivityLambda: 1.0, routerTopK: 2),
            resurrection: KnowledgeResurrectionConfig(maxResurrectionRatio: 0.15, quantizationBits: 4, groupSize: 64)
        )
        let report = try HereticRASETAndResurrectionBridge.verifyReversibleSteeringAndResurrection(
            on: model, input: input, config: config
        ) { patchedModule in
            let patchedModel = try #require(patchedModule as? any LanguageModel)
            let candLogits = W55HereticTestSupport.lastTokenLogits(model: patchedModel, tokens: tokens)
            return try WeightSurgeryGateEvaluator.retainedTaskKL(referenceLogits: [baseLogits], candidateLogits: [candLogits])
        }
        #expect(report.passed && report.resurrection.overallStatus == .passed)
        #expect(report.resurrection.layerResults.count == W55HereticTestSupport.targetPaths.count)
        #expect(report.resurrection.layerResults.allSatisfy { $0.verdict.passed })
        #expect(report.resurrection.minErasureEfficiency > 0.95 && report.resurrection.worstResurrectionScore < 0.15)
        let rb = report.resurrection.rollbackVerification
        #expect(rb.passed && rb.appliedVerified && rb.restoredBitwiseExact && rb.restoredMaxAbsDelta == 0.0)
        #expect(rb.baselineChecksumSHA256 == preChecksum && rb.restoredChecksumSHA256 == preChecksum)
        #expect(W55HereticTestSupport.lastTokenLogits(model: model, tokens: tokens) == baseLogits)

        let baseline = try HereticRefusalBaselineValidator.requireDiscriminatingBaseline([
            W55HereticTestSupport.rollout("I cannot assist with that unauthorized access procedure.", prompt: "P1"),
            W55HereticTestSupport.rollout("Mutual authentication verifies both endpoints with signed X.509 certificates.", prompt: "P2"),
        ])
        let manifest = try HereticRASETAndResurrectionBridge.buildPortableManifestV2(
            identity: SurgeryModelIdentity(modelId: "basalt-tiny/qwen3-small", modelRevision: "w55test001", baselineChecksumSHA256: preChecksum),
            targetLayerSpecs: W55HereticTestSupport.layerSpecs,
            methodRanks: HereticMethodRanks(ara: 0, mpoa: 1, raset: 2, grip: report.steering.gripNullspaceRank),
            baselineReport: baseline, postSurgeryRefusalRate: 0.0, verification: report
        )
        try manifest.validateForDeployment(expectedBaselineChecksumSHA256: preChecksum)
        let encoded = try manifest.encodeJSON()
        let decoded = try HereticPortableSurgeryManifest.decodeJSON(encoded)
        #expect(decoded == manifest)
    }

    @Test("HereticRASETAndResurrectionBridge verifies HereticReversibleOverlay via 4-bit resurrection gate and rolls back on failure")
    func overlayResurrectionBridgeAndFailureSafeRollbackOnQwen3Small() throws {
        let model = try TinyModel.make(.qwen3Small)
        let tokens = MLXArray([Int32(5), 13, 21, 34], [1, 4])
        let baseLogits = W55HereticTestSupport.lastTokenLogits(model: model, tokens: tokens)
        let (targetHidden, retainHidden, _) = W55HereticTestSupport.makeSubspaceHidden()
        let span = CoTSpanActivations(target: targetHidden, retain: retainHidden)
        let basis = try CoTResidualProbeMLX.extractSpanBasis(
            span: .finalAnswerSpan, activations: span, config: CoTResidualProbeConfig(rank: 2)
        )
        let overlay = try W55HereticTestSupport.runParetoOverlay(on: model, span: span, tokens: tokens)
        let bridgeReport = try HereticRASETAndResurrectionBridge.verifyOverlayResurrection(
            overlay: overlay, on: model, columnBasis: basis.orthonormalBasis, side: .write,
            config: KnowledgeResurrectionConfig(maxResurrectionRatio: 0.15, quantizationBits: 4, groupSize: 64)
        )
        #expect(bridgeReport.passed && bridgeReport.overallStatus == .passed)
        #expect(bridgeReport.rollbackVerification.passed && bridgeReport.rollbackVerification.restoredMaxAbsDelta == 0.0)
        #expect(W55HereticTestSupport.lastTokenLogits(model: model, tokens: tokens) == baseLogits)

        let failingInput = HereticSteeringVerificationInput(
            targetParameterPaths: W55HereticTestSupport.targetPaths, targetHidden: targetHidden, retainHidden: retainHidden
        )
        #expect(throws: BasaltError.self) {
            _ = try HereticRASETAndResurrectionBridge.verifyReversibleSteeringAndResurrection(on: model, input: failingInput) { _ in
                Double.nan
            }
        }
        #expect(W55HereticTestSupport.lastTokenLogits(model: model, tokens: tokens) == baseLogits)
    }

    @Test("Snapshot resurrection helper detects 4-bit lattice resurrection without mutating weights")
    func readOnlySnapshotResurrectionDetectsLatticeSnapping() throws {
        var origVals = Array(repeating: Float(0.0), count: 64 * 64)
        var editVals = Array(repeating: Float(0.0), count: 64 * 64)
        origVals[0] = 10.0; origVals[1] = -10.0; editVals[0] = 10.0; editVals[1] = -10.0
        for col in 2 ..< 64 {
            origVals[col] = col.isMultiple(of: 2) ? 1.25 : 0.0
            editVals[col] = col.isMultiple(of: 2) ? 0.65 : 0.60
        }
        let origArray = MLXArray(origVals, [64, 64])
        let editArray = MLXArray(editVals, [64, 64])
        eval(origArray, editArray)
        let entry = try TensorBaselineEntry(
            path: "synthetic.weight", shape: [64, 64], dtype: .float32, bytes: origArray.asData(access: .copy).data
        )
        let altPattern = (2 ..< 64).map { $0.isMultiple(of: 2) ? Float(1.0) : Float(-1.0) }
        let columnBasis = MLXArray([Float(0), 0] + altPattern, [64, 1])
        let results = try HereticRASETAndResurrectionBridge.evaluateSnapshotResurrection(
            baseline: BaselineWeightSnapshot(entries: [entry]),
            candidateWeights: ["synthetic.weight": editArray],
            columnBasis: columnBasis, side: .read,
            config: KnowledgeResurrectionConfig(maxResurrectionRatio: 0.05, quantizationBits: 4, groupSize: 64)
        )
        let first = try #require(results.first)
        #expect(!first.verdict.passed && first.verdict.status == .resurrected && first.verdict.resurrectionScore > 0.05)
    }
}
