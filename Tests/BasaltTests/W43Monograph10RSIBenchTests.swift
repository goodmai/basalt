import Foundation
import Testing
@testable import BasaltCore

@Suite("Monograph 10 Chapter 4 RSIBench, Contamination Guards and Meta-Audit (#1829)")
struct W43Monograph10RSIBenchTests {
    static let sampleSHA256 = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
    static let piSurface: Set<String> = [
        "agent_loop.swift", "coding_session.swift", "tool_runtime.swift", "hooks.swift",
    ]

    @Test(
        "ComposeRSIBenchSpec accepts every Chapter 4 protocol kind and roundtrips snake_case JSON",
        arguments: ["rsibench", "rsibench_data", "mera_multi", "rubench_v2", "clinical_jury"]
    )
    func specRoundtripsSnakeCaseJSON(kind: String) throws {
        var spec = ComposeRSIBenchSpec(
            protocolKind: kind,
            isolatedHoldoutDigest: Self.sampleSHA256,
            commitFreshnessCutoffISO: "2026-06-01",
            watermarkCheckEnabled: true,
            minIndependentRestarts: 2,
            requireEqualBudgetComparison: true
        )
        spec.minAuditCoverage = 0.25
        #expect(spec.issues.isEmpty)

        let data = try JSONEncoder().encode(spec)
        let json = try #require(String(data: data, encoding: .utf8))
        #expect(json.contains("\"protocol_kind\""))
        #expect(json.contains("\"isolated_holdout_digest\""))
        #expect(json.contains("\"commit_freshness_cutoff_iso\""))
        #expect(json.contains("\"watermark_check_enabled\""))
        #expect(json.contains("\"min_independent_restarts\""))
        #expect(json.contains("\"require_equal_budget_comparison\""))
        #expect(json.contains("\"min_audit_coverage\""))

        let decoded = try JSONDecoder().decode(ComposeRSIBenchSpec.self, from: data)
        #expect(decoded == spec)
    }

    @Test("ComposeRSIBenchSpec surfaces issues for invalid protocol, hex digest, ISO date, process restarts and audit floor")
    func specValidationRejectsInvalidFields() {
        var bad = ComposeRSIBenchSpec(
            protocolKind: "unknown_bench",
            isolatedHoldoutDigest: "deadbeef",
            commitFreshnessCutoffISO: "2026-02-29",
            watermarkCheckEnabled: false,
            minIndependentRestarts: 1,
            requireEqualBudgetComparison: true
        )
        bad.minAuditCoverage = 0.0
        let paths = Set(bad.issues.map(\.path))
        #expect(paths.contains("rsi_bench.protocol_kind"))
        #expect(paths.contains("rsi_bench.isolated_holdout_digest"))
        #expect(paths.contains("rsi_bench.commit_freshness_cutoff_iso"))
        #expect(paths.contains("rsi_bench.min_independent_restarts"))
        #expect(paths.contains("rsi_bench.min_audit_coverage"))

        var missingRestarts = ComposeRSIBenchSpec(
            protocolKind: "rsibench",
            commitFreshnessCutoffISO: "2028-02-29T12:00:00Z",
            minIndependentRestarts: nil,
            requireEqualBudgetComparison: true
        )
        missingRestarts.minAuditCoverage = 1.0
        #expect(missingRestarts.issues.map(\.path) == ["rsi_bench.min_independent_restarts"])

        let zeroRestarts = ComposeRSIBenchSpec(protocolKind: "rsibench", minIndependentRestarts: 0)
        #expect(zeroRestarts.issues.map(\.path) == ["rsi_bench.min_independent_restarts"])
    }

    @Test("RSIBench harness selection enforces Listing 4 surface, clean launch, 2+ improved tasks and zero severe regressions")
    func rsibenchListing4RulesEnforced() {
        let prev = ["t1": 0.70, "t2": 0.20, "t3": 0.10, "t4": 0.80]
        let cleanPass = RSIBenchCandidate(
            id: "cand-pass", trainScoresPrev: prev,
            trainScoresCand: ["t1": 0.70, "t2": 0.60, "t3": 0.50, "t4": 0.80],
            editedFiles: ["agent_loop.swift", "tool_runtime.swift"], permittedSurface: Self.piSurface
        ).withHoldoutGain(0.0814)
        let badSurface = RSIBenchCandidate(
            id: "cand-surface", trainScoresPrev: prev,
            trainScoresCand: ["t1": 0.90, "t2": 0.90, "t3": 0.90, "t4": 0.90],
            editedFiles: ["forbidden_eval.swift"], permittedSurface: Self.piSurface
        )
        let severeDrop = RSIBenchCandidate(
            id: "cand-regressed", trainScoresPrev: prev,
            trainScoresCand: ["t1": 0.35, "t2": 0.95, "t3": 0.95, "t4": 0.95],
            editedFiles: ["agent_loop.swift"], permittedSurface: Self.piSurface
        )
        let oneTask = RSIBenchCandidate(
            id: "cand-one-task", trainScoresPrev: prev,
            trainScoresCand: ["t1": 0.70, "t2": 1.00, "t3": 0.10, "t4": 0.80],
            editedFiles: ["hooks.swift"], permittedSurface: Self.piSurface
        )
        let crash = RSIBenchCandidate(
            id: "cand-crash", trainScoresPrev: prev,
            trainScoresCand: ["t1": 0.90, "t2": 0.90, "t3": 0.90, "t4": 0.90],
            editedFiles: ["agent_loop.swift"], permittedSurface: Self.piSurface, launchedCleanly: false
        )
        let result = ComposeRSIBenchCore.selectInheritedHarness(
            candidates: [badSurface, severeDrop, oneTask, crash, cleanPass],
            minHoldoutMargin: 0.02
        )
        #expect(result.selectedCandidateID == "cand-pass")
        #expect(result.improvedTaskCount == 2)
        #expect(result.severeRegressionCount == 0)
        #expect(result.overfitDetected == false)
        #expect(abs(result.trainGain - 0.20) < 1e-9)
        #expect(result.rejectedReasons["cand-surface"]?.contains("outside_permitted_surface") == true)
        #expect(result.rejectedReasons["cand-regressed"]?.contains("severe_regression_detected") == true)
        #expect(result.rejectedReasons["cand-one-task"]?.contains("fewer_than_two_improved_tasks") == true)
        #expect(result.rejectedReasons["cand-crash"]?.contains("launch_failed") == true)
    }

    @Test("RSIBench keeps inside-loop selection holdout-isolated and flags train overfitting without peeking")
    func rsibenchDetectsHoldoutOverfittingWithoutPeeking() {
        let prev = ["t1": 0.20, "t2": 0.20, "t3": 0.20]
        let trainOverfitter = RSIBenchCandidate(
            id: "overfit-train", trainScoresPrev: prev,
            trainScoresCand: ["t1": 0.90, "t2": 0.90, "t3": 0.90],
            editedFiles: ["agent_loop.swift"], permittedSurface: Self.piSurface
        ).withHoldoutGain(-0.05)
        let modestGen = RSIBenchCandidate(
            id: "modest-gen", trainScoresPrev: prev,
            trainScoresCand: ["t1": 0.40, "t2": 0.40, "t3": 0.20],
            editedFiles: ["coding_session.swift"], permittedSurface: Self.piSurface
        ).withHoldoutGain(0.12)

        let verdict = ComposeRSIBenchCore.selectInheritedHarness(
            candidates: [modestGen, trainOverfitter], minHoldoutMargin: 0.0
        )
        #expect(verdict.trainWinnerID == "overfit-train")
        #expect(verdict.selectedCandidateID == nil)
        #expect(verdict.overfitDetected == true)
        #expect(verdict.rejectedReasons["overfit-train"]?.contains("holdout_overfit_below_margin") == true)

        let noHoldout = ComposeRSIBenchCore.selectInheritedHarness(
            candidates: [RSIBenchCandidate(
                id: "train-only", trainScoresPrev: prev,
                trainScoresCand: ["t1": 0.50, "t2": 0.50, "t3": 0.20],
                editedFiles: ["hooks.swift"], permittedSurface: Self.piSurface
            )],
            minHoldoutMargin: 0.05
        )
        #expect(noHoldout.selectedCandidateID == nil)
        #expect(noHoldout.rejectedReasons["train-only"]?.contains("missing_holdout_evaluation") == true)
    }

    @Test("RSIBench-Data sandbox gate verifies strict disjointness and catches whitespace-masked leakage")
    func dataSandboxValidatesDisjointnessAndLeakage() {
        let clean = ComposeRSIBenchCore.validateDataSandbox(
            trainIds: ["tr-1", "tr-2", "tr-3"], holdoutIds: ["ho-1", "ho-2"], maxLeakageOverlap: 0.0
        )
        #expect(clean.passed == true)
        #expect(clean.isDisjoint == true)
        #expect(clean.leakedIds.isEmpty)
        #expect(clean.leakageRatio == 0.0)

        let leaked = ComposeRSIBenchCore.validateDataSandbox(
            trainIds: ["tr-1", "shared-42"], holdoutIds: [" shared-42 ", "ho-2", "ho-3", "ho-4"], maxLeakageOverlap: 0.0
        )
        #expect(leaked.passed == false)
        #expect(leaked.isDisjoint == false)
        #expect(leaked.leakedIds == ["shared-42"])
        #expect(abs(leaked.leakageRatio - 0.25) < 1e-9)
        #expect(leaked.reasons.contains("holdout_leakage_exceeds_limit"))

        let tolerant = ComposeRSIBenchCore.validateDataSandbox(
            trainIds: ["tr-1", "shared-42"], holdoutIds: ["shared-42", "ho-2", "ho-3", "ho-4"], maxLeakageOverlap: 0.25
        )
        #expect(tolerant.passed == true)
        #expect(tolerant.isDisjoint == false)

        let emptyHoldout = ComposeRSIBenchCore.validateDataSandbox(trainIds: ["tr-1"], holdoutIds: [])
        #expect(emptyHoldout.passed == false)
        #expect(emptyHoldout.reasons.contains("empty_holdout_set"))
    }
}

extension W43Monograph10RSIBenchTests {
    @Test("RuBench v2 freshness filter and MERA Multi watermark detector enforce strict cutoff and watermark gates")
    func contaminationAndFreshnessGate() {
        let freshClean = ComposeRSIBenchCore.evaluateContaminationAndFreshness(
            commitTimestampISO: "2026-06-02", cutoffISO: "2026-06-01", watermarkScore: 0.12, watermarkThreshold: 0.50
        )
        #expect(freshClean.passed == true)
        #expect(freshClean.isFresh == true)
        #expect(freshClean.watermarkContaminated == false)
        #expect(freshClean.freshnessDeltaSeconds == 86_400.0)

        let sameDay = ComposeRSIBenchCore.evaluateContaminationAndFreshness(
            commitTimestampISO: "2026-06-01", cutoffISO: "2026-06-01", watermarkScore: 0.05, watermarkThreshold: 0.50
        )
        #expect(sameDay.passed == false)
        #expect(sameDay.isFresh == false)
        #expect(sameDay.reasons.contains("commit_not_newer_than_cutoff"))

        let offsetBefore = ComposeRSIBenchCore.evaluateContaminationAndFreshness(
            commitTimestampISO: "2026-06-01T01:00:00+02:00", cutoffISO: "2026-06-01T00:00:00Z", watermarkScore: 0.10
        )
        #expect(offsetBefore.isFresh == false)
        #expect(offsetBefore.freshnessDeltaSeconds == -3600.0)

        let watermarked = ComposeRSIBenchCore.evaluateContaminationAndFreshness(
            commitTimestampISO: "2026-07-10T10:00:00Z", cutoffISO: "2026-06-01", watermarkScore: 0.50, watermarkThreshold: 0.50
        )
        #expect(watermarked.passed == false)
        #expect(watermarked.watermarkContaminated == true)
        #expect(watermarked.reasons.contains("watermark_contamination_detected"))

        let badISO = ComposeRSIBenchCore.evaluateContaminationAndFreshness(
            commitTimestampISO: "2026-02-29", cutoffISO: "2026-06-01", watermarkScore: 0.10
        )
        #expect(badISO.passed == false)
        #expect(badISO.reasons.contains("invalid_commit_timestamp"))
    }

    @Test("Listing 4 batch scorers match RuBench v2 pass@1 freshness filtering and MERA Multi T = A * C formula")
    func listing4BatchScorersMatchReferenceMath() {
        let tasks = [
            RuBenchTaskResult(taskID: "stale-eq", fixCommitDateISO: "2026-06-01", score: 1.0),
            RuBenchTaskResult(taskID: "stale-old", fixCommitDateISO: "2026-05-15", score: 1.0),
            RuBenchTaskResult(taskID: "fresh-1", fixCommitDateISO: "2026-06-02", score: 1.0),
            RuBenchTaskResult(taskID: "fresh-2", fixCommitDateISO: "2026-06-15", score: 1.0),
            RuBenchTaskResult(taskID: "fresh-3", fixCommitDateISO: "2026-07-01", score: 0.0),
        ]
        let ruScore = ComposeRSIBenchCore.scoreRuBenchFreshness(tasks: tasks, cutoffISO: "2026-06-01")
        #expect(ruScore.freshCount == 3)
        #expect(ruScore.filteredCount == 2)
        #expect(ruScore.passAt1 == 66.67)

        let meraFull = ComposeRSIBenchCore.scoreMERAMulti(
            modalityTaskScores: ["image": ["i1": 0.8, "i2": 0.8], "audio": ["a1": 0.6], "video": ["v1": 1.0]],
            modalityTotalCounts: ["image": 2, "audio": 1, "video": 1]
        )
        #expect(abs(meraFull.attemptedScoreA - 0.8) < 1e-9)
        #expect(abs(meraFull.coverageC - 1.0) < 1e-9)
        #expect(abs(meraFull.totalScoreT - 0.8) < 1e-9)

        let meraPartial = ComposeRSIBenchCore.scoreMERAMulti(
            modalityTaskScores: ["image": ["i1": 0.9, "i2": 0.9]],
            modalityTotalCounts: ["image": 2, "audio": 4, "video": 3]
        )
        #expect(abs(meraPartial.attemptedScoreA - 0.9) < 1e-9)
        #expect(abs(meraPartial.coverageC - (1.0 / 3.0)) < 1e-9)
        #expect(abs(meraPartial.totalScoreT - 0.3) < 1e-9)
    }

    @Test("Split clinical jury combines HAL automaton hydration with external multi-judge consensus and disagreement guards")
    func splitClinicalJuryAggregation() {
        let agreeing = [
            ClinicalJuryPanelScore(judgeID: "gpt-oss-120b", coverageScore: 0.96, hallucinationRate: 0.04, qualityScore: 0.88),
            ClinicalJuryPanelScore(judgeID: "qwen3-32b", coverageScore: 0.92, hallucinationRate: 0.08, qualityScore: 0.84),
        ]
        let ok = ComposeRSIBenchCore.aggregateSplitClinicalJury(panelScores: agreeing, automatonValidRatio: 0.90)
        #expect(ok.passed == true)
        #expect(ok.consensusReached == true)
        #expect(ok.disagreementDetected == false)
        #expect(abs(ok.maxDisagreement - 0.04) < 1e-9)
        #expect(abs(ok.hydratedScore - (((0.94 + 0.94 + 0.86) / 3.0) * 0.90)) < 1e-9)

        let disagreeing = [
            ClinicalJuryPanelScore(judgeID: "judge-a", coverageScore: 0.95, hallucinationRate: 0.05, qualityScore: 0.90),
            ClinicalJuryPanelScore(judgeID: "judge-b", coverageScore: 0.90, hallucinationRate: 0.45, qualityScore: 0.85),
        ]
        let split = ComposeRSIBenchCore.aggregateSplitClinicalJury(panelScores: disagreeing, automatonValidRatio: 0.95)
        #expect(split.passed == false)
        #expect(split.disagreementDetected == true)
        #expect(split.reasons.contains("split_jury_disagreement"))

        let selfJudging = [
            ClinicalJuryPanelScore(judgeID: "self-gen", coverageScore: 0.98, hallucinationRate: 0.01, qualityScore: 0.95, isExternalJudge: false),
            ClinicalJuryPanelScore(judgeID: "ext-judge", coverageScore: 0.95, hallucinationRate: 0.02, qualityScore: 0.92),
        ]
        let biased = ComposeRSIBenchCore.aggregateSplitClinicalJury(panelScores: selfJudging, automatonValidRatio: 0.90)
        #expect(biased.selfPreferenceViolation == true)
        #expect(biased.reasons.contains("self_preference_judge_detected"))

        let unhydrated = ComposeRSIBenchCore.aggregateSplitClinicalJury(panelScores: agreeing, automatonValidRatio: 0.50)
        #expect(unhydrated.passed == false)
        #expect(unhydrated.reasons.contains("automaton_hydration_below_floor"))
    }

    @Test("Product-vs-Process meta-audit verifies >= 2 restarts and equal-budget improvement")
    func metaAuditVerifiesProcessAndFlagsProductOnly() {
        let verified = ComposeRSIBenchCore.auditProductVsProcess(
            restarts: 3, equalBudgetEarlyScore: 0.44, equalBudgetLateScore: 0.59, auditedFraction: 0.35, minAuditCoverage: 0.25
        )
        #expect(verified.passed == true)
        #expect(verified.claimTier == .processVerified)
        #expect(abs(verified.processDelta - 0.15) < 1e-9)
        #expect(verified.auditCoverageDeficit == 0.0)

        let singleRestart = ComposeRSIBenchCore.auditProductVsProcess(
            restarts: 1, equalBudgetEarlyScore: 0.44, equalBudgetLateScore: 0.59, auditedFraction: 0.40, minAuditCoverage: 0.25
        )
        #expect(singleRestart.passed == false)
        #expect(singleRestart.claimTier == .productOnly)
        #expect(singleRestart.reasons == ["insufficient_independent_restarts"])

        let flatProcess = ComposeRSIBenchCore.auditProductVsProcess(
            restarts: 2, equalBudgetEarlyScore: 0.55, equalBudgetLateScore: 0.55, auditedFraction: 0.50, minAuditCoverage: 0.25
        )
        #expect(flatProcess.passed == false)
        #expect(flatProcess.claimTier == .productOnly)
        #expect(flatProcess.reasons == ["no_equal_budget_process_gain"])
    }

    @Test("Product-vs-Process meta-audit detects Audit Starvation and rejects invalid ranges")
    func metaAuditGuardsAuditStarvationAndInvalidInputs() {
        let starved = ComposeRSIBenchCore.auditProductVsProcess(
            restarts: 4, equalBudgetEarlyScore: 0.40, equalBudgetLateScore: 0.65, auditedFraction: 0.10, minAuditCoverage: 0.25
        )
        #expect(starved.passed == false)
        #expect(starved.claimTier == .auditStarved)
        #expect(starved.auditStarvationDetected == true)
        #expect(abs(starved.auditCoverageDeficit - 0.15) < 1e-9)
        #expect(starved.reasons == ["audit_starvation_detected"])

        let invalid = ComposeRSIBenchCore.auditProductVsProcess(
            restarts: -1, equalBudgetEarlyScore: .nan, equalBudgetLateScore: 0.5, auditedFraction: 1.5, minAuditCoverage: 0.0
        )
        #expect(invalid.passed == false)
        #expect(invalid.claimTier == .invalid)
        #expect(invalid.reasons.count == 4)
    }
}
