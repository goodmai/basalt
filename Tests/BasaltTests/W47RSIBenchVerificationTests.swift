import BasaltCore
import Foundation
import Testing

@Suite("W47RSIBenchVerificationTests")
struct W47RSIBenchVerificationTests {
    @Test("RSIBench holdout seal commits canonical P_t SHA-256 digest and verifies order-independent open once")
    func holdoutSealCommitmentAndSingleOpenLedger() throws {
        let core = RSIBenchHoldoutSealCore()
        let commitment = try core.commit(
            cycleID: "cycle-47",
            holdoutIDs: ["pt-003", " pt-001 ", "pt-002"],
            salt: "salt-monograph10-ch4",
            sealedAtEpochSeconds: 1_760_000_000
        )
        #expect(commitment.cycleID == "cycle-47")
        #expect(commitment.itemCount == 3)
        #expect(commitment.commitmentSHA256.count == 64)

        let firstRequest = RSIBenchHoldoutOpenRequest(
            commitment: commitment,
            holdoutIDs: ["pt-001", "pt-002", "pt-003"],
            salt: "salt-monograph10-ch4",
            trainingAndTuningIDs: ["train-101", "tune-202"],
            auditID: "audit-run-1",
            openedAtEpochSeconds: 1_760_000_500
        )
        let firstReport = core.verifyAndOpen(firstRequest, ledger: RSIBenchHoldoutSealLedger())
        #expect(firstReport.passed)
        #expect(firstReport.commitmentVerified)
        #expect(firstReport.computedDigestSHA256 == commitment.commitmentSHA256)
        #expect(firstReport.overlappingIDs.isEmpty)
        #expect(firstReport.violations.isEmpty)
        #expect(firstReport.updatedLedger.entries.count == 1)
        #expect(firstReport.updatedLedger.isOpened(cycleID: "cycle-47"))
        #expect(firstReport.updatedLedger.isOpened(commitmentSHA256: commitment.commitmentSHA256))

        let reopenSameCycle = core.verifyAndOpen(firstRequest, ledger: firstReport.updatedLedger)
        #expect(!reopenSameCycle.passed)
        #expect(reopenSameCycle.violations.contains(.singleOpenLedgerViolation))
        #expect(reopenSameCycle.updatedLedger.entries.count == 1)

        let renamedCommitment = RSIBenchHoldoutCommitment(
            cycleID: "cycle-47-renamed",
            itemCount: commitment.itemCount,
            commitmentSHA256: commitment.commitmentSHA256,
            sealedAtEpochSeconds: commitment.sealedAtEpochSeconds
        )
        let replayReport = core.verifyAndOpen(
            RSIBenchHoldoutOpenRequest(
                commitment: renamedCommitment,
                holdoutIDs: ["pt-001", "pt-002", "pt-003"],
                salt: "salt-monograph10-ch4",
                trainingAndTuningIDs: ["train-101"],
                auditID: "audit-run-2",
                openedAtEpochSeconds: 1_760_000_900
            ),
            ledger: firstReport.updatedLedger
        )
        #expect(!replayReport.passed)
        #expect(replayReport.violations.contains(.singleOpenLedgerViolation))
        #expect(replayReport.violations.contains(.digestMismatch))
    }

    @Test("RSIBench holdout seal rejects training overlap, tampered salt, domain drift, and invalid commit inputs")
    func holdoutSealRejectsLeakageAndTampering() throws {
        let core = RSIBenchHoldoutSealCore()
        let holdout = ["pt-alpha", "pt-beta", "pt-gamma"]
        let commitment = try core.commit(cycleID: "cycle-leak", holdoutIDs: holdout, salt: "secret-salt", sealedAtEpochSeconds: 1_760_001_000)

        let leakRequest = RSIBenchHoldoutOpenRequest(
            commitment: commitment,
            holdoutIDs: holdout,
            salt: "secret-salt",
            trainingAndTuningIDs: ["train-01", "  pt-beta\n", "tune-09"],
            auditID: "audit-leak-check",
            openedAtEpochSeconds: 1_760_001_100
        )
        let leakReport = core.verifyAndOpen(leakRequest, ledger: RSIBenchHoldoutSealLedger())
        #expect(!leakReport.passed)
        #expect(leakReport.commitmentVerified)
        #expect(leakReport.overlappingIDs == ["pt-beta"])
        #expect(leakReport.violations == [.holdoutOverlapDetected])
        #expect(leakReport.updatedLedger.entries.isEmpty)

        let wrongSaltReport = core.verifyAndOpen(
            RSIBenchHoldoutOpenRequest(
                commitment: commitment,
                holdoutIDs: holdout,
                salt: "tampered-salt",
                trainingAndTuningIDs: ["train-01"],
                auditID: "audit-tamper",
                openedAtEpochSeconds: 1_760_001_200
            ),
            ledger: RSIBenchHoldoutSealLedger()
        )
        #expect(!wrongSaltReport.passed)
        #expect(!wrongSaltReport.commitmentVerified)
        #expect(wrongSaltReport.violations.contains(.digestMismatch))

        let foreignDomainCore = RSIBenchHoldoutSealCore(dataIsolationDomain: "Other-Domain")
        let domainMismatch = foreignDomainCore.verifyAndOpen(
            RSIBenchHoldoutOpenRequest(
                commitment: commitment,
                holdoutIDs: holdout,
                salt: "secret-salt",
                trainingAndTuningIDs: [],
                auditID: "audit-foreign",
                openedAtEpochSeconds: 1_760_001_200
            ),
            ledger: RSIBenchHoldoutSealLedger()
        )
        #expect(!domainMismatch.passed)
        #expect(domainMismatch.violations.contains(.digestMismatch))

        #expect(throws: RSIBenchHoldoutSealViolation.emptyHoldoutSet) {
            _ = try core.commit(cycleID: "c", holdoutIDs: [], salt: "s", sealedAtEpochSeconds: 100)
        }
        #expect(throws: RSIBenchHoldoutSealViolation.duplicateHoldoutIdentifier) {
            _ = try core.commit(cycleID: "c", holdoutIDs: ["id-1", " id-1 "], salt: "s", sealedAtEpochSeconds: 100)
        }
        #expect(throws: RSIBenchHoldoutSealViolation.emptySalt) {
            _ = try core.commit(cycleID: "c", holdoutIDs: ["id-1"], salt: "   ", sealedAtEpochSeconds: 100)
        }
    }
}

extension W47RSIBenchVerificationTests {
    @Test("Eurasian contamination guard accepts clean MERA Multi and RuBench v2 items within z-score and cutoff bounds")
    func eurasianGuardAcceptsCleanItems() {
        let guardCore = EurasianContaminationGuardCore(
            meraMultiMaxZScore: 3.0,
            ruBenchV2MaxZScore: 2.5,
            meraMultiCutoffEpochSeconds: 1_750_000_000,
            ruBenchV2CutoffEpochSeconds: 1_755_000_000
        )
        let items = [
            EurasianContaminationItem(
                itemID: "mera-001",
                suite: .meraMulti,
                watermarkZScore: 1.45,
                itemCommitEpochSeconds: 1_749_999_999,
                repositoryCommitEpochSeconds: 1_749_000_000
            ),
            EurasianContaminationItem(
                itemID: "rubench-002",
                suite: .ruBenchV2,
                watermarkZScore: 2.49,
                itemCommitEpochSeconds: 1_755_000_000,
                repositoryCommitEpochSeconds: 1_754_500_000
            ),
        ]
        let report = guardCore.evaluateBatch(items)
        #expect(report.passed)
        #expect(report.acceptedCount == 2)
        #expect(report.rejectedCount == 0)
        #expect(report.batchReasons.isEmpty)
        #expect(report.verdicts.allSatisfy { $0.accepted && $0.reasons.isEmpty })
    }

    @Test("Eurasian contamination guard blocks watermarked, post-cutoff, missing, and non-finite inputs fail-closed")
    func eurasianGuardRejectsWatermarkedPostCutoffAndMalformedInputs() {
        let guardCore = EurasianContaminationGuardCore(
            meraMultiMaxZScore: 3.0,
            ruBenchV2MaxZScore: 2.5,
            meraMultiCutoffEpochSeconds: 1_750_000_000,
            ruBenchV2CutoffEpochSeconds: 1_755_000_000
        )
        let watermarked = guardCore.evaluateItem(
            EurasianContaminationItem(itemID: "mera-wm", suite: .meraMulti, watermarkZScore: 3.0, itemCommitEpochSeconds: 1_740_000_000)
        )
        #expect(!watermarked.accepted)
        #expect(watermarked.reasons == [.watermarkDetected])

        let postCutoffItem = guardCore.evaluateItem(
            EurasianContaminationItem(itemID: "rubench-late", suite: .ruBenchV2, watermarkZScore: 0.4, itemCommitEpochSeconds: 1_755_000_001)
        )
        #expect(!postCutoffItem.accepted)
        #expect(postCutoffItem.reasons == [.postCutoffItemTimestamp])

        let postCutoffRepo = guardCore.evaluateItem(
            EurasianContaminationItem(
                itemID: "mera-late-repo",
                suite: .meraMulti,
                watermarkZScore: 0.2,
                itemCommitEpochSeconds: 1_749_000_000,
                repositoryCommitEpochSeconds: 1_750_000_120
            )
        )
        #expect(!postCutoffRepo.accepted)
        #expect(postCutoffRepo.reasons == [.postCutoffRepositoryTimestamp])

        let nanAndMissing = guardCore.evaluateItem(
            EurasianContaminationItem(itemID: "rubench-nan", suite: .ruBenchV2, watermarkZScore: .nan, itemCommitEpochSeconds: nil)
        )
        #expect(!nanAndMissing.accepted)
        #expect(nanAndMissing.reasons.contains(.missingOrNonFiniteWatermarkZScore))
        #expect(nanAndMissing.reasons.contains(.missingCommitTimestamp))

        let emptyBatch = guardCore.evaluateBatch([])
        #expect(!emptyBatch.passed)
        #expect(emptyBatch.batchReasons == [.emptyBatch])

        let badConfigGuard = EurasianContaminationGuardCore(
            meraMultiMaxZScore: .infinity,
            ruBenchV2MaxZScore: 3.0,
            meraMultiCutoffEpochSeconds: 1_750_000_000,
            ruBenchV2CutoffEpochSeconds: 1_755_000_000
        )
        let badConfigReport = badConfigGuard.evaluateBatch([
            EurasianContaminationItem(itemID: "mera-ok", suite: .meraMulti, watermarkZScore: 0.1, itemCommitEpochSeconds: 1_700_000_000),
        ])
        #expect(!badConfigReport.passed)
        #expect(badConfigReport.batchReasons == [.invalidGuardConfiguration])
    }
}

extension W47RSIBenchVerificationTests {
    private static func makeAgentDFA(maxSteps: Int = 8) -> AutomatonTrajectoryHydratorCore {
        AutomatonTrajectoryHydratorCore(
            states: ["init", "inspected", "patched", "verified", "sealed"],
            initialState: "init",
            acceptingStates: ["sealed"],
            transitions: [
                AutomatonTransitionRule(fromState: "init", toolAction: "read_spec", toState: "inspected"),
                AutomatonTransitionRule(fromState: "inspected", toolAction: "edit_patch", toState: "patched"),
                AutomatonTransitionRule(fromState: "patched", toolAction: "run_checks", toState: "verified"),
                AutomatonTransitionRule(fromState: "verified", toolAction: "commit_seal", toState: "sealed"),
            ],
            maxSteps: maxSteps,
            requireToolSuccess: true
        )
    }

    @Test("Automaton trajectory hydrator accepts valid deterministic tool transitions and records full state path")
    func automatonTrajectoryHydratorAcceptsValidPath() {
        let hydrator = Self.makeAgentDFA()
        let validResult = hydrator.hydrateAndVerify([
            AutomatonToolStep(toolAction: "read_spec"),
            AutomatonToolStep(toolAction: "edit_patch"),
            AutomatonToolStep(toolAction: "run_checks"),
            AutomatonToolStep(toolAction: "commit_seal"),
        ])
        #expect(validResult.accepted)
        #expect(validResult.status == .accepted)
        #expect(validResult.statePath == ["init", "inspected", "patched", "verified", "sealed"])
        #expect(validResult.failedStepIndex == nil)
        #expect(validResult.allowedActionsAtFailure.isEmpty)
    }

    @Test("Automaton trajectory hydrator rejects invalid transitions, non-accepting ends, tool failures, bounds, and non-determinism")
    func automatonTrajectoryHydratorRejectsInvalidAndNonDeterministicPaths() {
        let hydrator = Self.makeAgentDFA(maxSteps: 4)
        let skippedCheck = hydrator.hydrateAndVerify([
            AutomatonToolStep(toolAction: "read_spec"),
            AutomatonToolStep(toolAction: "edit_patch"),
            AutomatonToolStep(toolAction: "commit_seal"),
        ])
        #expect(!skippedCheck.accepted)
        #expect(skippedCheck.status == .invalidTransition)
        #expect(skippedCheck.failedStepIndex == 2)
        #expect(skippedCheck.statePath == ["init", "inspected", "patched"])
        #expect(skippedCheck.allowedActionsAtFailure == ["run_checks"])

        let nonAccepting = hydrator.hydrateAndVerify([
            AutomatonToolStep(toolAction: "read_spec"),
            AutomatonToolStep(toolAction: "edit_patch"),
        ])
        #expect(!nonAccepting.accepted)
        #expect(nonAccepting.status == .nonAcceptingTerminalState)
        #expect(nonAccepting.failedStepIndex == 1)

        let failedTool = hydrator.hydrateAndVerify([
            AutomatonToolStep(toolAction: "read_spec"),
            AutomatonToolStep(toolAction: "edit_patch", toolSucceeded: false),
        ])
        #expect(!failedTool.accepted)
        #expect(failedTool.status == .toolExecutionFailed)
        #expect(failedTool.failedStepIndex == 1)

        let emptyResult = hydrator.hydrateAndVerify([])
        #expect(!emptyResult.accepted)
        #expect(emptyResult.status == .emptyTrajectory)

        let overStepResult = hydrator.hydrateAndVerify(Array(repeating: AutomatonToolStep(toolAction: "read_spec"), count: 5))
        #expect(!overStepResult.accepted)
        #expect(overStepResult.status == .stepLimitExceeded)

        let nonDeterministic = AutomatonTrajectoryHydratorCore(
            states: ["s0", "s1", "s2"],
            initialState: "s0",
            acceptingStates: ["s2"],
            transitions: [
                AutomatonTransitionRule(fromState: "s0", toolAction: "step", toState: "s1"),
                AutomatonTransitionRule(fromState: "s0", toolAction: "step", toState: "s2"),
            ]
        )
        let ndResult = nonDeterministic.hydrateAndVerify([AutomatonToolStep(toolAction: "step")])
        #expect(!ndResult.accepted)
        #expect(ndResult.status == .nonDeterministicAutomaton)
    }
}

extension W47RSIBenchVerificationTests {
    @Test("Split clinical jury accepts independent blinded panel consensus with exact Cohen and Fleiss kappas")
    func splitClinicalJuryConsensusAndKappaMath() throws {
        let verdicts: [String: ClinicalJuryVerdict] = [
            "case-1": .safe,
            "case-2": .safe,
            "case-3": .unsafe,
            "case-4": .unsafe,
        ]
        let panelA = ClinicalJuryPanel(
            panelID: "panel-a",
            ballots: [
                ClinicalJurorBallot(jurorID: "a-1", blinded: true, verdictsByCaseID: verdicts),
                ClinicalJurorBallot(jurorID: "a-2", blinded: true, verdictsByCaseID: verdicts),
            ]
        )
        let panelB = ClinicalJuryPanel(
            panelID: "panel-b",
            ballots: [
                ClinicalJurorBallot(jurorID: "b-1", blinded: true, verdictsByCaseID: verdicts),
                ClinicalJurorBallot(jurorID: "b-2", blinded: true, verdictsByCaseID: verdicts),
            ]
        )

        let jury = SplitClinicalJuryCore()
        let report = jury.aggregate(panels: [panelA, panelB])
        #expect(report.consensusReached)
        #expect(report.violations.isEmpty)
        #expect(abs(report.metrics.interPanelMinCohensKappa - 1.0) < 1e-12)
        #expect(abs(report.metrics.overallFleissKappa - 1.0) < 1e-12)
        #expect(abs(report.metrics.interPanelAgreementRate - 1.0) < 1e-12)
        #expect(report.consensusVerdictsByCaseID == verdicts)

        let partialCohen = try #require(
            SplitClinicalJuryCore.cohensKappa([.safe, .safe, .unsafe, .unsafe], [.safe, .unsafe, .unsafe, .unsafe])
        )
        #expect(abs(partialCohen - 0.5) < 1e-12)
    }

    @Test("Split clinical jury rejects split disagreement, single-panel collapse, blinding breach, shared jurors, and ties")
    func splitClinicalJuryRejectsDisagreementAndStructuralCollapse() {
        let panelAVerdicts: [String: ClinicalJuryVerdict] = ["case-1": .safe, "case-2": .safe, "case-3": .unsafe, "case-4": .unsafe]
        let panelBInverted: [String: ClinicalJuryVerdict] = ["case-1": .unsafe, "case-2": .unsafe, "case-3": .safe, "case-4": .safe]
        let panelA = ClinicalJuryPanel(
            panelID: "panel-a",
            ballots: [
                ClinicalJurorBallot(jurorID: "a-1", blinded: true, verdictsByCaseID: panelAVerdicts),
                ClinicalJurorBallot(jurorID: "a-2", blinded: true, verdictsByCaseID: panelAVerdicts),
            ]
        )
        let panelBDisagree = ClinicalJuryPanel(
            panelID: "panel-b",
            ballots: [
                ClinicalJurorBallot(jurorID: "b-1", blinded: true, verdictsByCaseID: panelBInverted),
                ClinicalJurorBallot(jurorID: "b-2", blinded: true, verdictsByCaseID: panelBInverted),
            ]
        )

        let jury = SplitClinicalJuryCore()
        let splitReport = jury.aggregate(panels: [panelA, panelBDisagree])
        #expect(!splitReport.consensusReached)
        #expect(abs(splitReport.metrics.interPanelMinCohensKappa - (-1.0)) < 1e-12)
        #expect(abs(splitReport.metrics.overallFleissKappa - (-1.0 / 3.0)) < 1e-12)
        #expect(splitReport.metrics.interPanelAgreementRate == 0.0)
        #expect(splitReport.violations.contains(.cohensKappaBelowThreshold))
        #expect(splitReport.violations.contains(.fleissKappaBelowThreshold))
        #expect(splitReport.violations.contains(.interPanelConsensusBelowThreshold))

        let singlePanelReport = jury.aggregate(panels: [panelA])
        #expect(!singlePanelReport.consensusReached)
        #expect(singlePanelReport.violations.contains(.singlePanelCollapse))

        let compromisedPanelB = ClinicalJuryPanel(
            panelID: "panel-b",
            ballots: [
                ClinicalJurorBallot(jurorID: "a-1", blinded: false, verdictsByCaseID: panelAVerdicts),
                ClinicalJurorBallot(jurorID: "b-2", blinded: true, verdictsByCaseID: panelAVerdicts),
            ]
        )
        let compromisedReport = jury.aggregate(panels: [panelA, compromisedPanelB])
        #expect(!compromisedReport.consensusReached)
        #expect(compromisedReport.violations.contains(.blindingViolation))
        #expect(compromisedReport.violations.contains(.sharedJurorAcrossPanels))

        let tiedPanelB = ClinicalJuryPanel(
            panelID: "panel-tie",
            ballots: [
                ClinicalJurorBallot(jurorID: "t-1", blinded: true, verdictsByCaseID: panelAVerdicts),
                ClinicalJurorBallot(jurorID: "t-2", blinded: true, verdictsByCaseID: panelBInverted),
            ]
        )
        let tieReport = jury.aggregate(panels: [panelA, tiedPanelB])
        #expect(!tieReport.consensusReached)
        #expect(tieReport.violations.contains(.panelInternalTie))
    }
}

extension W47RSIBenchVerificationTests {
    private static func makeRestart(
        id: String,
        seed: UInt64,
        completed: Bool = true,
        lateBudget: Double = 1_000.0,
        lateScore: Double = 0.75,
        auditCompute: Double = 250.0
    ) -> ClaimRestartRecord {
        ClaimRestartRecord(
            restartID: id,
            seed: seed,
            completedFullCycle: completed,
            comparison: ClaimOptimizerComparison(earlyBudget: 1_000.0, lateBudget: lateBudget, earlyScore: 0.62, lateScore: lateScore),
            auditCompute: auditCompute,
            productCompute: 1_000.0 - auditCompute
        )
    }

    @Test("Claim-indexed meta-audit accepts valid multi-restart equal-budget runs and round-trips Codable payloads")
    func claimIndexedMetaAuditAcceptsValidMultiRestartRun() throws {
        let auditCore = ClaimIndexedMetaAuditCore()
        let r1 = Self.makeRestart(id: "restart-1", seed: 101, lateBudget: 1_010.0, lateScore: 0.74, auditCompute: 250.0)
        let r2 = Self.makeRestart(id: "restart-2", seed: 202, lateBudget: 1_000.0, lateScore: 0.76, auditCompute: 200.0)

        let validReport = auditCore.audit(ClaimMetaAuditSubmission(claimID: "claim-rsi-47", restarts: [r1, r2]))
        #expect(validReport.passed)
        #expect(validReport.violations.isEmpty)
        #expect(validReport.metrics.completedRestartCount == 2)
        #expect(abs(validReport.metrics.meanLateMinusEarlyGain - 0.13) < 1e-12)
        #expect(abs(validReport.metrics.minAuditComputeRatio - 0.20) < 1e-12)
        #expect(abs(validReport.metrics.aggregateAuditComputeRatio - 0.225) < 1e-12)

        let encoded = try JSONEncoder().encode(validReport)
        let decoded = try JSONDecoder().decode(ClaimMetaAuditReport.self, from: encoded)
        #expect(decoded == validReport)
    }

    @Test("Claim-indexed meta-audit rejects under-2 restarts, unequal budgets, audit starvation, duplicate seeds, and invalid configs")
    func claimIndexedMetaAuditRejectsViolations() {
        let auditCore = ClaimIndexedMetaAuditCore()
        let r1 = Self.makeRestart(id: "restart-1", seed: 101)

        let singleRestart = auditCore.audit(ClaimMetaAuditSubmission(claimID: "claim-single", restarts: [r1]))
        #expect(!singleRestart.passed)
        #expect(singleRestart.violations.contains(.insufficientFullCycleRestarts))

        let incompleteSecond = Self.makeRestart(id: "restart-incomplete", seed: 202, completed: false)
        let incompleteReport = auditCore.audit(ClaimMetaAuditSubmission(claimID: "claim-incomplete", restarts: [r1, incompleteSecond]))
        #expect(!incompleteReport.passed)
        #expect(incompleteReport.violations.contains(.insufficientFullCycleRestarts))
        #expect(incompleteReport.violations.contains(.incompleteCycleRestart))

        let starved = Self.makeRestart(id: "restart-starved", seed: 303, auditCompute: 40.0)
        let starvedReport = auditCore.audit(ClaimMetaAuditSubmission(claimID: "claim-starved", restarts: [r1, starved]))
        #expect(!starvedReport.passed)
        #expect(starvedReport.violations.contains(.auditStarvationDetected))

        let unequalBudget = Self.makeRestart(id: "restart-unequal", seed: 404, lateBudget: 1_400.0)
        let unequalReport = auditCore.audit(ClaimMetaAuditSubmission(claimID: "claim-unequal", restarts: [r1, unequalBudget]))
        #expect(!unequalReport.passed)
        #expect(unequalReport.violations.contains(.unequalOptimizerBudget))

        let regressed = Self.makeRestart(id: "restart-regressed", seed: 505, lateScore: 0.55)
        let regressedReport = auditCore.audit(ClaimMetaAuditSubmission(claimID: "claim-regressed", restarts: [r1, regressed]))
        #expect(!regressedReport.passed)
        #expect(regressedReport.violations.contains(.insufficientOptimizerGain))

        let dupSeed = Self.makeRestart(id: "restart-dup-seed", seed: 101)
        let dupSeedReport = auditCore.audit(ClaimMetaAuditSubmission(claimID: "claim-dup", restarts: [r1, dupSeed]))
        #expect(!dupSeedReport.passed)
        #expect(dupSeedReport.violations.contains(.duplicateRestartOrSeed))

        let nanRestart = Self.makeRestart(id: "restart-nan", seed: 606, lateScore: .nan)
        let nanReport = auditCore.audit(ClaimMetaAuditSubmission(claimID: "claim-nan", restarts: [r1, nanRestart]))
        #expect(!nanReport.passed)
        #expect(nanReport.violations.contains(.invalidBudgetOrScore))

        let invalidCore = ClaimIndexedMetaAuditCore(minFullCycleRestarts: 1)
        let invalidConfigReport = invalidCore.audit(ClaimMetaAuditSubmission(claimID: "claim-bad-cfg", restarts: [r1, Self.makeRestart(id: "r2", seed: 707)]))
        #expect(!invalidConfigReport.passed)
        #expect(invalidConfigReport.violations == [.invalidConfiguration])
    }
}
