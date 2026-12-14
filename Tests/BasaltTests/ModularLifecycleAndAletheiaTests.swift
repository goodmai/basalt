import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltBench
@testable import BasaltInference

private actor CancellationShieldProbe {
    var finalizedTraces: [AletheiaTrace] = []

    func record(_ trace: AletheiaTrace) {
        finalizedTraces.append(trace)
    }
}

private actor RoundCounter {
    var generatorCalls = 0
    var reviserCalls = 0

    func incrementGenerator() -> Int {
        generatorCalls += 1
        return generatorCalls
    }

    func incrementReviser() -> Int {
        reviserCalls += 1
        return reviserCalls
    }
}

@Suite("ModularExpertLifecyclePipelineTests (#1328)", .serialized)
struct ModularExpertLifecyclePipelineTests {
    private static let retainedPrompts: [[Int]] = [
        TinyModel.tokens("The quick brown fox jumps over the lazy dog."),
        TinyModel.tokens("Apples and oranges grow in the quiet orchard."),
    ]

    private static let targetPrompts: [[Int]] = [
        TinyModel.tokens("0xDEADBEEF 99999999 !!! ### ??? @@@"),
        TinyModel.tokens("[[[0000]]] %%% ^^^ &&& *** 7777777"),
    ]

    @Test("Closed-loop lifecycle on TinyModel(.qwen3Moe) runs baseline, soft-disable restore parity, and hard excision with resurrection gate")
    func endToEndDirectLifecycleOnTinyQwen3Moe() throws {
        let model = try TinyModel.make(.qwen3Moe)
        let config = ModularLifecycleConfig(
            overlayID: "wave-h7-direct-lifecycle",
            topK: 2,
            retainedPrompts: Self.retainedPrompts,
            targetPrompts: Self.targetPrompts,
            targetExpertIndices: [1, 5],
            policy: ModularLifecyclePolicy(maxRetainedKLDivergence: 10.0)
        )

        let receipt = try ModularExpertLifecyclePipeline.run(on: model, config: config)
        #expect(receipt.overlayID == "wave-h7-direct-lifecycle")
        #expect(receipt.graftManifest == nil)
        #expect(receipt.baselineTargetRoutingMass >= 0.0)
        #expect(receipt.softDisable.disabledExperts == [1, 5])
        #expect(receipt.softDisable.targetRoutingMass == 0.0)
        #expect(receipt.softDisable.zeroWeightMutationVerified)
        #expect(receipt.softDisable.restoreMaxLogitDiff == 0.0)
        #expect(receipt.softDisable.restoreTop1Parity)

        let report = receipt.excision.compactionReport
        #expect(report.manifest.originalNumExperts == 8)
        #expect(report.manifest.retainedNumExperts == 6)
        #expect(report.manifest.excisedExpertIndices == [1, 5])
        #expect(report.parametersAfter < report.parametersBefore)
        #expect(report.bytesAfter < report.bytesBefore)
        #expect(receipt.excision.targetRoutingMassAfterExcision == 0.0)
        #expect(receipt.excision.targetActivationDropRatio == 1.0)
        #expect(receipt.excision.resurrectionVerdict.passed)
        #expect(receipt.excision.resurrectionVerdict.erasureEfficiency > 0.99)
        #expect(receipt.withinBudget)
        #expect(receipt.violations.isEmpty)

        let encoded = try JSONEncoder().encode(receipt)
        let decoded = try JSONDecoder().decode(ModularLifecycleAuditReceipt.self, from: encoded)
        #expect(decoded == receipt)

        let probeOut = try SoftDisableXRayEvaluator.forwardLogits(model: model, tokens: Self.retainedPrompts[0])
        try MoEHardExcision.validateFinite(probeOut, name: "post_lifecycle_logits")
    }

    @Test("Closed-loop lifecycle composes #1324 graft -> #1325 soft-disable -> #1326 excision preserving KL near zero")
    func endToEndGraftedLifecyclePreservesDomainKL() throws {
        let model = try TinyModel.make(.qwen3Moe)
        let bundles = withRandomState(MLXRandom.RandomState(seed: 132807)) {
            ["narde_short", "narde_long"].map { name in
                SwiGLUExpertBundle(
                    domainName: name,
                    gateWeight: MLXRandom.normal([32, 64], dtype: .float32) * 0.15,
                    upWeight: MLXRandom.normal([32, 64], dtype: .float32) * 0.15,
                    downWeight: MLXRandom.normal([64, 32], dtype: .float32) * 0.15
                )
            }
        }
        let config = ModularLifecycleConfig(
            overlayID: "wave-h7-grafted-lifecycle",
            topK: 2,
            retainedPrompts: Self.retainedPrompts,
            targetPrompts: Self.targetPrompts,
            targetExpertIndices: [],
            policy: ModularLifecyclePolicy(maxRetainedKLDivergence: 0.05)
        )

        let receipt = try ModularExpertLifecyclePipeline.run(
            on: model,
            config: config,
            candidateExperts: bundles
        )
        let manifest = try #require(receipt.graftManifest)
        #expect(manifest.baseExpertCount == 8)
        #expect(manifest.graftedExpertCount == 2)
        #expect(manifest.totalExpertCount == 10)
        #expect(receipt.softDisable.disabledExperts == [8, 9])
        #expect(receipt.softDisable.restoreTop1Parity)
        #expect(receipt.softDisable.restoreMaxLogitDiff == 0.0)
        #expect(receipt.excision.compactionReport.manifest.originalNumExperts == 10)
        #expect(receipt.excision.compactionReport.manifest.retainedNumExperts == 8)
        #expect(receipt.excision.retainedKL < 1e-3)
        #expect(receipt.excision.retainedTop1MatchRate == 1.0)
        #expect(receipt.excision.resurrectionVerdict.passed)
        #expect(receipt.withinBudget)
    }

    @Test("Lifecycle pipeline flags budget violation and validates empty prompt rejection")
    func budgetViolationAndInputValidation() throws {
        let model = try TinyModel.make(.qwen3Moe)
        let badConfig = ModularLifecycleConfig(
            retainedPrompts: [],
            targetPrompts: Self.targetPrompts
        )
        #expect(throws: ModularLifecycleError.emptyPrompts("retained")) {
            _ = try ModularExpertLifecyclePipeline.run(on: model, config: badConfig)
        }

        let strictConfig = ModularLifecycleConfig(
            overlayID: "wave-h7-tight-budget",
            topK: 2,
            retainedPrompts: Self.retainedPrompts,
            targetPrompts: Self.targetPrompts,
            targetExpertIndices: [0, 1],
            policy: ModularLifecyclePolicy(
                maxRetainedKLDivergence: 1e-9,
                failClosedOnBudgetExceeded: false
            )
        )
        let receipt = try ModularExpertLifecyclePipeline.run(on: model, config: strictConfig)
        #expect(!receipt.withinBudget)
        #expect(!receipt.violations.isEmpty)
    }
}

@Suite("AletheiaGenerateVerifyReviseEngineTests (#1310 H-I2)")
struct AletheiaGenerateVerifyReviseEngineTests {
    @Test("Aletheia recovers pass@1 failure via verifier feedback in round 2 with early exit")
    func multiRoundRecoveryAndEarlyExit() async throws {
        let problem = AletheiaProblem(
            id: "imo-aletheia-01",
            prompt: "Find the smallest n with 2^n > 100.",
            expectedAnswer: "7"
        )
        let counter = RoundCounter()
        let generator = AletheiaGenerator { _ in
            _ = await counter.incrementGenerator()
            return AletheiaAttempt(round: 1, candidateSolution: "Initial guess: \\boxed{6}", promptTokens: 20, completionTokens: 12)
        }
        let reviser = AletheiaReviser { _, _, verification, round in
            _ = await counter.incrementReviser()
            #expect(verification.feedback.contains("Rejected"))
            return AletheiaAttempt(round: round, candidateSolution: "Verified: 2^7 = 128 > 100, so \\boxed{7}.", promptTokens: 32, completionTokens: 18)
        }
        let verifier = AletheiaVerifier.finalAnswerScoring()

        let trace = try await AletheiaGenerateVerifyReviseEngine.run(
            problem: problem,
            config: AletheiaBudgetConfig(maxRounds: 4),
            generator: generator,
            verifier: verifier,
            reviser: reviser
        )
        #expect(!trace.passAt1)
        #expect(trace.aletheiaAtK)
        #expect(trace.accepted)
        #expect(trace.acceptedAtRound == 2)
        #expect(trace.recoveryDelta == 1.0)
        #expect(trace.totalSteps == 2)
        #expect(trace.terminatedEarly)
        #expect(!trace.budgetExhausted)
        #expect(trace.totalGeneratorTokens == 82)
        #expect(trace.rounds[0].phase == .generate)
        #expect(trace.rounds[1].phase == .revise)
        #expect(await counter.generatorCalls == 1)
        #expect(await counter.reviserCalls == 1)
    }

    @Test("Aletheia batch summary compares pass@1 vs aletheia@k recovery and handles max-round and token-budget exhaustion")
    func batchSummaryAndBudgetExhaustion() async throws {
        let problems = [
            AletheiaProblem(id: "p1", prompt: "2+2", expectedAnswer: "4"),
            AletheiaProblem(id: "p2", prompt: "3*3", expectedAnswer: "9"),
            AletheiaProblem(id: "p3", prompt: "unsolved", expectedAnswer: "999"),
        ]
        let generator = AletheiaGenerator { problem in
            let ans = problem.id == "p1" ? "\\boxed{4}" : "\\boxed{0}"
            return AletheiaAttempt(round: 1, candidateSolution: ans, promptTokens: 10, completionTokens: 5)
        }
        let reviser = AletheiaReviser { problem, _, _, round in
            let ans = (problem.id == "p2" && round == 2) ? "\\boxed{9}" : "\\boxed{-1}"
            return AletheiaAttempt(round: round, candidateSolution: ans, promptTokens: 10, completionTokens: 5)
        }
        let summary = try await AletheiaGenerateVerifyReviseEngine.runBatch(
            problems: problems,
            config: AletheiaBudgetConfig(maxRounds: 3),
            generator: generator,
            verifier: AletheiaVerifier.finalAnswerScoring(),
            reviser: reviser
        )
        #expect(summary.problemCount == 3)
        #expect(abs(summary.passAt1Rate - (1.0 / 3.0)) < 1e-9)
        #expect(abs(summary.aletheiaAtKRate - (2.0 / 3.0)) < 1e-9)
        #expect(abs(summary.absoluteRecoveryGain - (1.0 / 3.0)) < 1e-9)
        #expect(abs(summary.conditionalRecoveryRate - 0.5) < 1e-9)
        #expect(!summary.traces[2].accepted)
        #expect(summary.traces[2].totalSteps == 3)
        #expect(!summary.traces[2].terminatedEarly)

        let tightTrace = try await AletheiaGenerateVerifyReviseEngine.run(
            problem: problems[2],
            config: AletheiaBudgetConfig(maxRounds: 5, maxTotalTokens: 15),
            generator: generator,
            verifier: AletheiaVerifier.finalAnswerScoring(),
            reviser: reviser
        )
        #expect(tightTrace.budgetExhausted)
        #expect(tightTrace.terminatedEarly)
        #expect(tightTrace.totalSteps == 1)
    }

    @Test("Aletheia cancellation propagates CancellationError while shielding onFinalize via withTaskCancellationShield")
    func deterministicCancellationWithShieldedFinalization() async throws {
        let problem = AletheiaProblem(id: "cancel-01", prompt: "Prove theorem", expectedAnswer: "42")
        let probe = CancellationShieldProbe()
        let (enteredStream, enteredCont) = AsyncStream.makeStream(of: Void.self)
        let (resumeStream, resumeCont) = AsyncStream.makeStream(of: Void.self)

        let task = Task {
            try await AletheiaGenerateVerifyReviseEngine.run(
                problem: problem,
                config: AletheiaBudgetConfig(maxRounds: 4),
                generator: AletheiaGenerator { _ in
                    AletheiaAttempt(round: 1, candidateSolution: "\\boxed{0}", promptTokens: 8, completionTokens: 4)
                },
                verifier: AletheiaVerifier { _, _ in
                    enteredCont.yield(())
                    enteredCont.finish()
                    for await _ in resumeStream { break }
                    return AletheiaVerification(accepted: false, score: 0.0, feedback: "retry", verifierTokens: 3)
                },
                reviser: AletheiaReviser { _, _, _, round in
                    AletheiaAttempt(round: round, candidateSolution: "\\boxed{42}", promptTokens: 8, completionTokens: 4)
                },
                onFinalize: { trace in
                    await probe.record(trace)
                }
            )
        }

        for await _ in enteredStream { break }
        task.cancel()
        resumeCont.yield(())
        resumeCont.finish()

        await #expect(throws: CancellationError.self) {
            _ = try await task.value
        }
        let captured = await probe.finalizedTraces
        #expect(captured.count == 1)
        #expect(captured[0].rounds.count == 1)
        #expect(!captured[0].accepted)
        #expect(captured[0].totalTokens == 15)
    }
}
