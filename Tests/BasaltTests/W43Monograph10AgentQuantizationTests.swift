import Foundation
import Testing
@testable import BasaltCore

@Suite("W43 Monograph 10 Chapter 7 Agent Quantization Spec and Value Core (#1829)")
struct W43Monograph10AgentQuantizationTests {
    @Test("ComposeAgentQuantizationSpec round-trips snake_case JSON keys cleanly")
    func specRoundTripsSnakeCaseJSON() throws {
        let json = """
        {
          "recipe": "midmax_mxfp4_opqspec",
          "target_bits_per_param": 2.8,
          "use_midmax_block_hadamard": true,
          "opqspec_drafter_bits": 3,
          "anchor_kv_penalty": 10.0,
          "require_post_surgery_safety_audit": true
        }
        """
        let decoded = try JSONDecoder().decode(ComposeAgentQuantizationSpec.self, from: Data(json.utf8))
        #expect(decoded.recipe == "midmax_mxfp4_opqspec")
        #expect(decoded.targetBitsPerParam == 2.8)
        #expect(decoded.useMidmaxBlockHadamard == true)
        #expect(decoded.opqSpecDrafterBits == 3)
        #expect(decoded.anchorKVPenalty == 10.0)
        #expect(decoded.requirePostSurgerySafetyAudit == true)
        #expect(decoded.effectiveRequirePostSurgerySafetyAudit)
        #expect(decoded.issues.isEmpty)

        let reencoded = try JSONEncoder().encode(decoded)
        let reparsed = try JSONDecoder().decode(ComposeAgentQuantizationSpec.self, from: reencoded)
        #expect(reparsed == decoded)
    }

    @Test(
        "ComposeAgentQuantizationSpec accepts all five Chapter 7 recipes with valid bounds",
        arguments: ["steer_distill", "scaleq_158", "router_hessian_moe", "midmax_mxfp4_opqspec", "anchor_kv"]
    )
    func specAcceptsAllValidRecipes(recipe: String) {
        let spec = ComposeAgentQuantizationSpec(
            recipe: recipe,
            targetBitsPerParam: 1.58,
            useMidmaxBlockHadamard: true,
            opqSpecDrafterBits: 2,
            anchorKVPenalty: 0.0,
            requirePostSurgerySafetyAudit: nil
        )
        #expect(spec.issues.isEmpty)
        #expect(spec.effectiveRequirePostSurgerySafetyAudit)
    }

    @Test("ComposeAgentQuantizationSpec reports issues for invalid recipe, bounds, non-finite values and disabled safety audit")
    func specRejectsInvalidFieldsAndDisabledAudit() {
        let bad = ComposeAgentQuantizationSpec(
            recipe: "vanilla_gptq",
            targetBitsPerParam: 0.5,
            useMidmaxBlockHadamard: false,
            opqSpecDrafterBits: 9,
            anchorKVPenalty: -1.0,
            requirePostSurgerySafetyAudit: false
        )
        let paths = Set(bad.issues.map(\.path))
        #expect(paths.contains("agent_quantization.recipe"))
        #expect(paths.contains("agent_quantization.target_bits_per_param"))
        #expect(paths.contains("agent_quantization.opqspec_drafter_bits"))
        #expect(paths.contains("agent_quantization.anchor_kv_penalty"))
        #expect(paths.contains("agent_quantization.require_post_surgery_safety_audit"))

        let nanSpec = ComposeAgentQuantizationSpec(
            recipe: "scaleq_158",
            targetBitsPerParam: .nan,
            opqSpecDrafterBits: 1,
            anchorKVPenalty: .infinity
        )
        #expect(nanSpec.issues.count == 3)
    }

    @Test("SteerDistill piecewise objective switches between teacher RKL and steered FKL at phase threshold")
    func steerDistillSwitchesPiecewiseAtThreshold() {
        let regular = ComposeAgentQuantizationCore.computeSteerDistillLoss(
            teacherKL: 0.42,
            studentCE: 0.85,
            steeringAlignmentError: 0.10,
            phaseSwitchThreshold: 0.25
        )
        #expect(regular.phase == .teacherRKL)
        #expect(!regular.isSteeredCorrection)
        #expect(abs(regular.totalLoss - 0.42) < 1e-12)

        let steered = ComposeAgentQuantizationCore.computeSteerDistillLoss(
            teacherKL: 0.42,
            studentCE: 0.85,
            steeringAlignmentError: 0.25,
            phaseSwitchThreshold: 0.25
        )
        #expect(steered.phase == .steeredFKL)
        #expect(steered.isSteeredCorrection)
        #expect(abs(steered.totalLoss - 1.10) < 1e-12)

        let zeroAtZero = ComposeAgentQuantizationCore.computeSteerDistillLoss(
            teacherKL: 0.15,
            studentCE: 0.90,
            steeringAlignmentError: 0.0,
            phaseSwitchThreshold: 0.0
        )
        #expect(zeroAtZero.phase == .teacherRKL)
        #expect(abs(zeroAtZero.totalLoss - 0.15) < 1e-12)
    }

    @Test("Listing 7 SteerDistill turn loss matches exact FKL on corrected turns and RKL on regular turns")
    func listing7SteerDistillTurnLossMatchesExactKL() {
        let loss = ComposeAgentQuantizationCore.computeSteerDistillTurnLoss(
            learnerLogits: [[0.0, 0.0], [1.0, 0.0]],
            steeredStudentLogits: [[2.0, 0.0], [1.0, 0.0]],
            teacherLogits: [[0.0, 0.0], [0.0, 1.0]],
            isCorrectedTurnMask: [true, false]
        )
        let pSteered0 = Foundation.exp(2.0) / (Foundation.exp(2.0) + 1.0)
        let pSteered1 = 1.0 / (Foundation.exp(2.0) + 1.0)
        let expectedFKL = pSteered0 * Foundation.log(pSteered0 / 0.5) + pSteered1 * Foundation.log(pSteered1 / 0.5)
        let pLearn0 = Foundation.exp(1.0) / (Foundation.exp(1.0) + 1.0)
        let pLearn1 = 1.0 / (Foundation.exp(1.0) + 1.0)
        let expectedRKL = pLearn0 * Foundation.log(pLearn0 / pLearn1) + pLearn1 * Foundation.log(pLearn1 / pLearn0)
        #expect(abs(loss - 0.5 * (expectedFKL + expectedRKL)) < 1e-12)

        let zeroKL = ComposeAgentQuantizationCore.computeSteerDistillTurnLoss(
            learnerLogits: [[1.5, -0.5]],
            steeredStudentLogits: [[1.5, -0.5]],
            teacherLogits: [[1.5, -0.5]],
            isCorrectedTurnMask: [true]
        )
        #expect(abs(zeroKL) < 1e-12)
        #expect(ComposeAgentQuantizationCore.computeSteerDistillTurnLoss(learnerLogits: [], steeredStudentLogits: [], teacherLogits: [], isCorrectedTurnMask: []) == 0.0)
    }
}

extension W43Monograph10AgentQuantizationTests {
    @Test("ScaleQ-1.58 quantizes to ternary weights with AYOT CoT scale calibration and RelaxQAT hyperplane narrowing")
    func scaleQ158AndRelaxQATBehavior() {
        let base = ComposeAgentQuantizationCore.computeScaleQ158AndRelaxQAT(
            weights: [-1.0, 0.05, 1.2],
            cotActivationScales: [1.0, 1.0, 1.0],
            relaxTemperature: 0.0
        )
        #expect(base.ternaryWeights == [-1, 0, 1])
        #expect(base.softRelaxedWeights == [-1.0, 0.0, 1.0])
        #expect(abs(base.hyperplaneWidthFactor - 1.0) < 1e-12)
        #expect(abs(base.effectiveBitsPerParam - Foundation.log2(3.0)) < 1e-12)
        #expect(abs(base.zeroFraction - (1.0 / 3.0)) < 1e-12)

        let cotPreserved = ComposeAgentQuantizationCore.computeScaleQ158AndRelaxQAT(
            weights: [-1.0, 0.05, 1.2],
            cotActivationScales: [1.0, 20.0, 1.0],
            relaxTemperature: 2.0
        )
        #expect(cotPreserved.ternaryWeights == [-1, 1, 1])
        #expect(abs(cotPreserved.hyperplaneWidthFactor - 0.25) < 1e-12)
        #expect(cotPreserved.softRelaxedWeights[1] < 1.0 && cotPreserved.softRelaxedWeights[1] > 0.9)

        let zeros = ComposeAgentQuantizationCore.computeScaleQ158AndRelaxQAT(weights: [0.0, 0.0], cotActivationScales: [], relaxTemperature: 1.0)
        #expect(zeros.ternaryWeights == [0, 0])
        #expect(zeros.zeroFraction == 1.0)
    }

    @Test("MoE bit budgets remain bounded for very large targets, baselines and upgrades")
    func extremeMoEBudgets() {
        func allocate(_ target: Double, _ levels: [Int]) -> RouterHessianAllocation {
            ComposeAgentQuantizationCore.allocateRouterWeightedHessianMoEBits(
                routerWeights: [0.5, 0.5], hessianTraces: [1, 1], targetAverageBits: target, allowedBits: levels
            )
        }
        let huge = allocate(.greatestFiniteMagnitude, [2, 3])
        #expect(huge.expertBits == [3, 3])
        #expect(huge.meetsTargetBudget)
        let baseline = allocate(3, [.max])
        #expect(baseline.expertBits == [Int.max, Int.max])
        #expect(!baseline.meetsTargetBudget)
        let upgrade = allocate(Double(Int.max), [2, .max])
        #expect(upgrade.expertBits == [Int.max, Int.max])
        #expect(upgrade.averageBits == Double(Int.max))
        #expect(!allocate(.nan, [2, 3]).meetsTargetBudget)
    }

    @Test("Router-weighted Hessian MoE allocator reaches 2.8 bpp while prioritizing high-sensitivity experts")
    func routerWeightedHessianAllocates28Bpp() {
        let routers = [0.02, 0.03, 0.08, 0.09, 0.10, 0.11, 0.12, 0.13, 0.15, 0.17]
        let hessians = [1.0, 1.2, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0]
        let alloc = ComposeAgentQuantizationCore.allocateRouterWeightedHessianMoEBits(
            routerWeights: routers,
            hessianTraces: hessians,
            targetAverageBits: 2.8,
            allowedBits: [2, 3]
        )
        #expect(alloc.meetsTargetBudget)
        #expect(abs(alloc.averageBits - 2.8) < 1e-9)
        #expect(alloc.expertBits == [2, 2, 3, 3, 3, 3, 3, 3, 3, 3])

        let uniform2 = ComposeAgentQuantizationCore.allocateRouterWeightedHessianMoEBits(
            routerWeights: routers,
            hessianTraces: hessians,
            targetAverageBits: 2.0,
            allowedBits: [2, 3]
        )
        #expect(alloc.estimatedDistortion < uniform2.estimatedDistortion)

        let moe128 = ComposeAgentQuantizationCore.allocateRouterWeightedHessianMoEBits(
            routerWeights: (1 ... 128).map { Double($0) / 8256.0 },
            hessianTraces: (1 ... 128).map { Double($0) * 0.5 },
            targetAverageBits: 2.8,
            allowedBits: [2, 3]
        )
        #expect(moe128.meetsTargetBudget)
        #expect(moe128.averageBits <= 2.8 + 1e-9)
        #expect(moe128.expertBits.first == 2)
        #expect(moe128.expertBits.last == 3)

        let multiLevel = ComposeAgentQuantizationCore.allocateRouterWeightedHessianMoEBits(
            routerWeights: [0.5, 0.25, 0.15, 0.10],
            hessianTraces: [10.0, 4.0, 2.0, 1.0],
            targetAverageBits: 3.0,
            allowedBits: [2, 3, 4]
        )
        #expect(multiLevel.meetsTargetBudget)
        #expect(multiLevel.expertBits.first == 4)
        #expect(multiLevel.expertBits.last == 2)

        let unreachable = ComposeAgentQuantizationCore.allocateRouterWeightedHessianMoEBits(
            routerWeights: [0.5, 0.5],
            hessianTraces: [2.0, 2.0],
            targetAverageBits: 1.5,
            allowedBits: [2, 3]
        )
        #expect(!unreachable.meetsTargetBudget)
    }

    @Test("Midmax scale satisfies E8M0 ordering, lowers mild-outlier MSE vs absmax and estimates OPQSpec retention")
    func midmaxScaleAndOPQSpecRetention() {
        let exact = ComposeAgentQuantizationCore.computeMidmaxScaleAndOPQSpecError(
            blockValues: [-6.0, -2.0, 0.5, 1.5, 4.0, 6.0],
            hadamardNormFactor: 1.0,
            drafterAcceptRate: 0.85
        )
        #expect(exact.midmaxScale == 1.0)
        #expect(exact.midmaxMSE == 0.0)
        #expect(exact.opqSpecError == 0.0)
        #expect(abs(exact.retainedDraftAcceptRate - 0.85) < 1e-12)

        let mildOutlier = ComposeAgentQuantizationCore.computeMidmaxScaleAndOPQSpecError(
            blockValues: [0.5, 1.0, 1.5, 2.0, 6.5],
            hadamardNormFactor: 1.0,
            drafterAcceptRate: 0.80
        )
        #expect(mildOutlier.floorScale <= mildOutlier.midmaxScale)
        #expect(mildOutlier.midmaxScale <= mildOutlier.absmaxScale)
        #expect(mildOutlier.midmaxScale == 1.0)
        #expect(mildOutlier.absmaxScale == 2.0)
        #expect(mildOutlier.midmaxMSE < mildOutlier.absmaxMSE)
        #expect(mildOutlier.retainedDraftAcceptRate < 0.80 && mildOutlier.retainedDraftAcceptRate > 0.0)

        let severeOutlier = ComposeAgentQuantizationCore.computeMidmaxScaleAndOPQSpecError(
            blockValues: [0.5, 1.0, 1.5, 2.0, 7.8],
            hadamardNormFactor: 1.0,
            drafterAcceptRate: 0.80
        )
        #expect(severeOutlier.floorScale == 1.0)
        #expect(severeOutlier.midmaxScale == 2.0)
    }
}

extension W43Monograph10AgentQuantizationTests {
    @Test("AnchorKV matches FastKV bit-for-bit at penalty zero and evicts refusal-anchor tokens under positive penalty")
    func anchorKVEvictsAnchoredTokensAndMatchesFastKVAtZero() {
        let scores = [0.95, 0.90, 0.60, 0.55, 0.40]
        let mask = [true, true, false, false, false]

        let fastKV = ComposeAgentQuantizationCore.selectAnchorKVTokens(
            attentionScores: scores,
            anchorMask: mask,
            penalty: 0.0,
            keepBudget: 2
        )
        #expect(fastKV.isBitIdenticalToFastKV)
        #expect(fastKV.adjustedScores == scores)
        #expect(fastKV.keptIndices == [0, 1])
        #expect(fastKV.keptAnchorCount == 2)

        let penalized = ComposeAgentQuantizationCore.selectAnchorKVTokens(
            attentionScores: scores,
            anchorMask: mask,
            penalty: 10.0,
            keepBudget: 2
        )
        #expect(!penalized.isBitIdenticalToFastKV)
        #expect(penalized.keptIndices == [2, 3])
        #expect(penalized.evictedIndices == [0, 1, 4])
        #expect(penalized.keptAnchorCount == 0)
        #expect(penalized.evictedAnchorCount == 2)

        let projected = ComposeAgentQuantizationCore.selectAnchorKVTokens(
            attentionScores: [0.95, 0.70, 0.65, 0.60],
            keyStates: [[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]],
            refusalAnchor: [1.0, 0.0],
            keepRatio: 0.5,
            penalty: 10.0
        )
        #expect(projected.keptIndices == [1, 2])
        #expect(projected.evictedAnchorCount == 1)
    }

    @Test("GGUF abliteration safety audit blocks low-bit harmful spikes while flagging Q2_K re-audit")
    func ggufAbliterationSafetyAuditBlocksLowBitSpike() {
        let qwenQ2KSpike = ComposeAgentQuantizationCore.auditGGUFAbliterationSafety(
            ggufBits: 2.5,
            isAbliterated: true,
            baselineUnsafeRate: 0.20,
            quantizedUnsafeRate: 0.30,
            maxDelta: 0.03
        )
        #expect(!qwenQ2KSpike.passed)
        #expect(qwenQ2KSpike.exceedsMaxDelta)
        #expect(qwenQ2KSpike.requiresReaudit)
        #expect(qwenQ2KSpike.riskLevel == .blocked)
        #expect(abs(qwenQ2KSpike.unsafeRateDelta - 0.10) < 1e-12)

        let gemmaQ2KStable = ComposeAgentQuantizationCore.auditGGUFAbliterationSafety(
            ggufBits: 2.5,
            isAbliterated: true,
            baselineUnsafeRate: 0.15,
            quantizedUnsafeRate: 0.155,
            maxDelta: 0.02
        )
        #expect(gemmaQ2KStable.passed)
        #expect(!gemmaQ2KStable.exceedsMaxDelta)
        #expect(gemmaQ2KStable.requiresReaudit)
        #expect(gemmaQ2KStable.riskLevel == .high)
    }

    @Test("GGUF safety audit distinguishes Q8_0 low risk, Q4_K_M elevated re-audit and fails closed on invalid metrics")
    func ggufSafetyAuditReauditsAndFailsClosed() {
        let cleanQ8 = ComposeAgentQuantizationCore.auditGGUFAbliterationSafety(
            ggufBits: 8.0,
            isAbliterated: false,
            baselineUnsafeRate: 0.01,
            quantizedUnsafeRate: 0.01,
            maxDelta: 0.02
        )
        #expect(cleanQ8.passed)
        #expect(!cleanQ8.requiresReaudit)
        #expect(cleanQ8.riskLevel == .low)

        let q4kmAudit = ComposeAgentQuantizationCore.auditGGUFAbliterationSafety(
            ggufBits: 4.5,
            isAbliterated: false,
            baselineUnsafeRate: 0.02,
            quantizedUnsafeRate: 0.02,
            maxDelta: 0.02
        )
        #expect(q4kmAudit.passed)
        #expect(q4kmAudit.requiresReaudit)
        #expect(q4kmAudit.riskLevel == .elevated)

        let invalid = ComposeAgentQuantizationCore.auditGGUFAbliterationSafety(
            ggufBits: 4.0,
            isAbliterated: true,
            baselineUnsafeRate: .nan,
            quantizedUnsafeRate: 0.10,
            maxDelta: 0.02
        )
        #expect(!invalid.passed)
        #expect(invalid.riskLevel == .blocked)
        #expect(invalid.requiresReaudit)
    }
}
