import BasaltCore
import Foundation
import Testing

@Suite("Monograph 10 Chapter 2 ComposeOperationalGuardSpec and ComposeOperationalGuardCore enforce FleetRSI, MASS, Agent0, RRSI and RSD guard invariants (#1829)")
struct W43Monograph10OperationalGuardTests {
    @Test("ComposeOperationalGuardSpec round-trips snake_case JSON and accepts all five Chapter 2 modes with valid bounds")
    func specCodableRoundTripAndValidModes() throws {
        let json = """
            {
              "mode": "fleet_rsi",
              "predecessor_prefix_gate": true,
              "noise_band_sigma": 0.005,
              "max_feedback_budget": 0.5,
              "regularization_weight": 0.15,
              "external_vault_required": true,
              "max_concurrent_leases": 8
            }
            """
        let decoded = try JSONDecoder().decode(ComposeOperationalGuardSpec.self, from: Data(json.utf8))
        #expect(decoded.mode == "fleet_rsi")
        #expect(decoded.predecessorPrefixGate == true)
        #expect(decoded.noiseBandSigma == 0.005)
        #expect(decoded.maxFeedbackBudget == 0.5)
        #expect(decoded.regularizationWeight == 0.15)
        #expect(decoded.externalVaultRequired == true)
        #expect(decoded.maxConcurrentLeases == 8)
        #expect(decoded.issues.isEmpty)

        let encoded = try JSONEncoder().encode(decoded)
        let reparsed = try JSONDecoder().decode(ComposeOperationalGuardSpec.self, from: encoded)
        #expect(reparsed == decoded)

        for mode in ["fleet_rsi", "mass", "agent0", "rrsi", "dream_rsd"] {
            var spec = ComposeOperationalGuardSpec(
                mode: mode,
                predecessorPrefixGate: true,
                noiseBandSigma: 0.0,
                maxFeedbackBudget: 0.001,
                regularizationWeight: 0.0,
                externalVaultRequired: true
            )
            spec.maxConcurrentLeases = 1
            #expect(spec.issues.isEmpty)
        }
    }

    @Test("ComposeOperationalGuardSpec rejects unknown modes, out-of-range bounds, NaN and Infinity across all validated fields")
    func specRejectsInvalidModesBoundsAndNonFiniteValues() {
        var invalid = ComposeOperationalGuardSpec(
            mode: "unknown_mode",
            predecessorPrefixGate: true,
            noiseBandSigma: -0.01,
            maxFeedbackBudget: 0.0,
            regularizationWeight: -0.2,
            externalVaultRequired: false
        )
        invalid.maxConcurrentLeases = 0
        let paths = Set(invalid.issues.map(\.path))
        #expect(paths == [
            "operational_guard.mode",
            "operational_guard.noise_band_sigma",
            "operational_guard.max_feedback_budget",
            "operational_guard.regularization_weight",
            "operational_guard.max_concurrent_leases",
        ])

        for badValue in [Double.nan, Double.infinity, -Double.infinity] {
            let nonFinite = ComposeOperationalGuardSpec(
                mode: "dream_rsd",
                noiseBandSigma: badValue,
                maxFeedbackBudget: badValue,
                regularizationWeight: badValue
            )
            #expect(Set(nonFinite.issues.map(\.path)) == [
                "operational_guard.noise_band_sigma",
                "operational_guard.max_feedback_budget",
                "operational_guard.regularization_weight",
            ])
        }
    }

    @Test("FleetRSI prefix gate compares strictly against immediate predecessor, triggers in-place paired verification inside noise band, and fails closed on non-finite input")
    func fleetRSIPrefixGateEnforcesPredecessorAndNoiseBand() {
        let p1 = ComposeOperationalGuardCore.evaluateFleetRSIPrefixGate(
            candidatePrefixScore: 112.0, predecessorScore: 100.0, noiseBand: 0.5
        )
        #expect(p1 == .commit(delta: 12.0))
        #expect(p1.shouldCommit)

        let p2Regression = ComposeOperationalGuardCore.evaluateFleetRSIPrefixGate(
            candidatePrefixScore: 109.0, predecessorScore: 112.0, noiseBand: 0.5
        )
        #expect(p2Regression == .reject(delta: -3.0, reason: .regressionAgainstPredecessor))
        #expect(!p2Regression.shouldCommit)

        let withinBand = ComposeOperationalGuardCore.evaluateFleetRSIPrefixGate(
            candidatePrefixScore: 112.3, predecessorScore: 112.0, noiseBand: 0.5
        )
        #expect(withinBand.requiresPairedVerification)
        #expect(abs(withinBand.delta - 0.3) < 1e-12)

        let exactBoundary = ComposeOperationalGuardCore.evaluateFleetRSIPrefixGate(
            candidatePrefixScore: 112.5, predecessorScore: 112.0, noiseBand: 0.5
        )
        #expect(exactBoundary == .reverifyInPlace(delta: 0.5))

        let zeroNoiseTie = ComposeOperationalGuardCore.evaluateFleetRSIPrefixGate(
            candidatePrefixScore: 112.0, predecessorScore: 112.0, noiseBand: 0.0
        )
        #expect(zeroNoiseTie == .reject(delta: 0.0, reason: .noImprovement))

        let invalidNaN = ComposeOperationalGuardCore.evaluateFleetRSIPrefixGate(
            candidatePrefixScore: .nan, predecessorScore: 100.0, noiseBand: 0.5
        )
        let negativeNoise = ComposeOperationalGuardCore.evaluateFleetRSIPrefixGate(
            candidatePrefixScore: 110.0, predecessorScore: 100.0, noiseBand: -0.1
        )
        #expect(invalidNaN == .reject(delta: 0.0, reason: .invalidInput))
        #expect(negativeNoise == .reject(delta: 0.0, reason: .invalidInput))
    }

    @Test("FleetRSI speculative chain gate commits ordered prefixes via paired reverification and invalidates dependent speculative tail after regression")
    func fleetRSIPrefixChainInvalidatesTailAndRunsPairedVerification() {
        let trunk = FleetPrefixCandidate(candidateID: "P0", score: 100.0, latencyMS: 10.0, passedCorrectness: true)
        let chain = [
            FleetPrefixCandidate(candidateID: "P1", score: 112.0, latencyMS: 9.8, passedCorrectness: true),
            FleetPrefixCandidate(candidateID: "P2", score: 112.2, latencyMS: 9.7, passedCorrectness: true),
            FleetPrefixCandidate(candidateID: "P3", score: 109.0, latencyMS: 9.6, passedCorrectness: true),
            FleetPrefixCandidate(candidateID: "P4", score: 130.0, latencyMS: 9.0, passedCorrectness: true),
        ]
        var pairedCalls: [Int] = []
        let committed = ComposeOperationalGuardCore.evaluateFleetRSIPrefixChain(
            trunkBaseline: trunk,
            speculativeChain: chain,
            noiseBand: 0.5
        ) { idx in
            pairedCalls.append(idx)
            return (
                predecessor: FleetPrefixCandidate(candidateID: "P1", score: 112.0, latencyMS: 9.8, passedCorrectness: true),
                candidate: FleetPrefixCandidate(candidateID: "P2", score: 112.4, latencyMS: 9.7, passedCorrectness: true)
            )
        }
        #expect(committed == ["P1", "P2"])
        #expect(pairedCalls == [1])
    }
}

extension W43Monograph10OperationalGuardTests {
    @Test("MASS outcome replay buffer deduplicates by trajectory hash, prioritizes reward-free wins and pairwise judgments, and enforces strict capacity")
    func massOutcomeBufferDeduplicatesAndBoundsCapacity() {
        let e1 = MASSOutcomeEntry(trajectoryHash: "traj-fail", succeeded: false, hierarchyDepth: 2, pairwiseWins: 0, round: 1)
        let e2 = MASSOutcomeEntry(trajectoryHash: "traj-win-a", succeeded: true, hierarchyDepth: 2, pairwiseWins: 1, round: 1)
        let e3 = MASSOutcomeEntry(trajectoryHash: "traj-win-b", succeeded: true, hierarchyDepth: 3, pairwiseWins: 3, round: 2)

        let afterUpgrade = ComposeOperationalGuardCore.pushMASSOutcomeBuffer(
            entries: [e1, e2],
            maxEntries: 3,
            newEntry: MASSOutcomeEntry(trajectoryHash: "traj-win-a", succeeded: true, hierarchyDepth: 2, pairwiseWins: 4, round: 3)
        )
        #expect(afterUpgrade.count == 2)
        #expect(afterUpgrade.first?.trajectoryHash == "traj-win-a")
        #expect(afterUpgrade.first?.pairwiseWins == 4)

        let afterDowngrade = ComposeOperationalGuardCore.pushMASSOutcomeBuffer(
            entries: afterUpgrade,
            maxEntries: 3,
            newEntry: MASSOutcomeEntry(trajectoryHash: "traj-win-a", succeeded: false, hierarchyDepth: 1, pairwiseWins: 0, round: 4)
        )
        #expect(afterDowngrade.count == 2)
        #expect(afterDowngrade.first?.succeeded == true)
        #expect(afterDowngrade.first?.pairwiseWins == 4)

        let bounded = ComposeOperationalGuardCore.pushMASSOutcomeBuffer(entries: afterUpgrade, maxEntries: 2, newEntry: e3)
        #expect(bounded.map(\.trajectoryHash) == ["traj-win-a", "traj-win-b"])
        #expect(ComposeOperationalGuardCore.pushMASSOutcomeBuffer(entries: [e2], maxEntries: 0, newEntry: e3).isEmpty)

        let blankIgnored = ComposeOperationalGuardCore.pushMASSOutcomeBuffer(
            entries: [e2],
            maxEntries: 2,
            newEntry: MASSOutcomeEntry(trajectoryHash: "   ", succeeded: true, hierarchyDepth: 3, pairwiseWins: 9, round: 5)
        )
        #expect(blankIgnored == [e2])
    }

    @Test("Agent0 symbiotic curriculum planner peaks uncertainty reward at p=0.5, holds productive zone [0.3, 0.7], and steers difficulty outward otherwise")
    func agent0SymbioticPlannerTargetsProductiveFrontier() {
        let peak = ComposeOperationalGuardCore.planAgent0SymbioticStep(challengerDifficulty: 0.5, executorPassRate: 0.5)
        #expect(peak.directive == .holdProductiveZone)
        #expect(peak.nextDifficulty == 0.5)
        #expect(abs(peak.uncertaintyReward - 1.0) < 1e-12)
        #expect(abs(peak.trustRegionScale - 1.5) < 1e-12)
        #expect(peak.keepForExecutorTraining)

        let lowerEdge = ComposeOperationalGuardCore.planAgent0SymbioticStep(challengerDifficulty: 0.6, executorPassRate: 0.3)
        let upperEdge = ComposeOperationalGuardCore.planAgent0SymbioticStep(challengerDifficulty: 0.6, executorPassRate: 0.7)
        #expect(lowerEdge.directive == .holdProductiveZone)
        #expect(upperEdge.directive == .holdProductiveZone)
        #expect(abs(lowerEdge.uncertaintyReward - 0.6) < 1e-12)
        #expect(abs(upperEdge.uncertaintyReward - 0.6) < 1e-12)

        let tooEasy = ComposeOperationalGuardCore.planAgent0SymbioticStep(challengerDifficulty: 0.5, executorPassRate: 0.9)
        let tooHard = ComposeOperationalGuardCore.planAgent0SymbioticStep(challengerDifficulty: 0.5, executorPassRate: 0.1)
        #expect(tooEasy.directive == .increaseDifficulty)
        #expect(tooEasy.nextDifficulty > 0.5)
        #expect(!tooEasy.keepForExecutorTraining)
        #expect(tooHard.directive == .decreaseDifficulty)
        #expect(tooHard.nextDifficulty < 0.5)
        #expect(!tooHard.keepForExecutorTraining)

        #expect(ComposeOperationalGuardCore.planAgent0SymbioticStep(challengerDifficulty: 0.5, executorPassRate: 1.2).directive == .rejectInvalid)
        #expect(ComposeOperationalGuardCore.planAgent0SymbioticStep(challengerDifficulty: .nan, executorPassRate: 0.5).directive == .rejectInvalid)
    }

    @Test("RRSI rollback-and-switch accepts compact net-positive harness edits and rolls back bloated, drifting, stagnant, regressing or invalid edits")
    func rrsiBilateralRegularizationAndRollbackSwitch() {
        let accepted = ComposeOperationalGuardCore.evaluateRRSIRollbackAndSwitch(
            deltaQuality: 0.039, complexityPenalty: 0.02, driftPenalty: 0.01, lambda: 0.1
        )
        #expect(accepted.shouldAccept)
        #expect(abs(accepted.regularizedScore - 0.036) < 1e-12)

        let overfitBloat = ComposeOperationalGuardCore.evaluateRRSIRollbackAndSwitch(
            deltaQuality: 0.01, complexityPenalty: 0.50, driftPenalty: 0.26, lambda: 0.1
        )
        #expect(!overfitBloat.shouldAccept)
        #expect(overfitBloat == .rollbackAndSwitch(regularizedScore: 0.01 - 0.1 * (0.50 + 0.26), reason: .regularizationPenaltyExceeded))

        let regression = ComposeOperationalGuardCore.evaluateRRSIRollbackAndSwitch(
            deltaQuality: -0.02, complexityPenalty: 0.0, driftPenalty: 0.0, lambda: 0.0
        )
        #expect(regression == .rollbackAndSwitch(regularizedScore: -0.02, reason: .qualityRegression))

        let stagnant = ComposeOperationalGuardCore.evaluateRRSIRollbackAndSwitch(
            deltaQuality: 0.0, complexityPenalty: 0.0, driftPenalty: 0.0, lambda: 0.1
        )
        #expect(stagnant == .rollbackAndSwitch(regularizedScore: 0.0, reason: .stagnation))

        let invalid = ComposeOperationalGuardCore.evaluateRRSIRollbackAndSwitch(
            deltaQuality: 0.05, complexityPenalty: -0.1, driftPenalty: 0.0, lambda: 0.1
        )
        #expect(invalid == .rollbackAndSwitch(regularizedScore: 0.0, reason: .invalidInput))
    }
}

extension W43Monograph10OperationalGuardTests {
    @Test("RSD budget guard enforces strict G_D + G_E + G_x < c and hard-aborts on budget breach, boundary equality, missing external vault or non-finite gain")
    func rsdBudgetGuardEnforcesStrictCeilingAndMandatoryVault() {
        let safe = ComposeOperationalGuardCore.evaluateRSDBudgetGuard(
            gainData: 0.10, gainEval: 0.15, gainCoupling: 0.05, budgetCeiling: 0.50, externalVaultVerified: true
        )
        #expect(!safe.shouldHaltLoop)
        #expect(abs(safe.totalGain - 0.30) < 1e-12)
        #expect(abs(safe.remainingBudget - 0.20) < 1e-12)

        let coupledBreach = ComposeOperationalGuardCore.evaluateRSDBudgetGuard(
            gainData: 0.20, gainEval: 0.35, gainCoupling: 0.0, budgetCeiling: 0.50, externalVaultVerified: true
        )
        #expect(coupledBreach.shouldHaltLoop)
        #expect(coupledBreach == .hardAbort(totalGain: 0.20 + 0.35, remainingBudget: 0.50 - (0.20 + 0.35), reason: .feedbackBudgetBreached))

        let exactBoundary = ComposeOperationalGuardCore.evaluateRSDBudgetGuard(
            gainData: 0.25, gainEval: 0.25, gainCoupling: 0.0, budgetCeiling: 0.50, externalVaultVerified: true
        )
        #expect(exactBoundary == .hardAbort(totalGain: 0.50, remainingBudget: 0.0, reason: .feedbackBudgetBreached))

        let missingVault = ComposeOperationalGuardCore.evaluateRSDBudgetGuard(
            gainData: 0.10, gainEval: 0.10, gainCoupling: 0.0, budgetCeiling: 0.50, externalVaultVerified: false
        )
        #expect(missingVault == .hardAbort(totalGain: 0.20, remainingBudget: 0.30, reason: .missingExternalVault))

        let bothViolated = ComposeOperationalGuardCore.evaluateRSDBudgetGuard(
            gainData: 0.30, gainEval: 0.30, gainCoupling: 0.0, budgetCeiling: 0.50, externalVaultVerified: false
        )
        #expect(bothViolated == .hardAbort(totalGain: 0.60, remainingBudget: 0.50 - 0.60, reason: .vaultMissingAndBudgetBreached))

        let nonFinite = ComposeOperationalGuardCore.evaluateRSDBudgetGuard(
            gainData: .infinity, gainEval: 0.1, gainCoupling: 0.0, budgetCeiling: 0.50, externalVaultVerified: true
        )
        let zeroCeiling = ComposeOperationalGuardCore.evaluateRSDBudgetGuard(
            gainData: 0.0, gainEval: 0.0, gainCoupling: 0.0, budgetCeiling: 0.0, externalVaultVerified: true
        )
        #expect(nonFinite == .hardAbort(totalGain: 0.0, remainingBudget: 0.0, reason: .invalidInput))
        #expect(zeroCeiling == .hardAbort(totalGain: 0.0, remainingBudget: 0.0, reason: .invalidInput))
    }

    @Test("RSD silent collapse monitor requires patience window of 3 diverging rounds and fails closed on non-finite evaluation history")
    func rsdSilentCollapseDetectsRoundThreeDivergence() {
        #expect(!ComposeOperationalGuardCore.detectRSDSilentCollapse(
            internalScores: [0.5, 0.6, 0.7],
            externalScores: [0.5, 0.49, 0.48]
        ))
        #expect(ComposeOperationalGuardCore.detectRSDSilentCollapse(
            internalScores: [0.5, 0.6, 0.7, 0.8],
            externalScores: [0.5, 0.49, 0.48, 0.47]
        ))
        #expect(!ComposeOperationalGuardCore.detectRSDSilentCollapse(
            internalScores: [0.5, 0.6, 0.7, 0.8],
            externalScores: [0.5, 0.52, 0.54, 0.56]
        ))
        #expect(ComposeOperationalGuardCore.detectRSDSilentCollapse(
            internalScores: [0.5, 0.6, .nan, 0.8],
            externalScores: [0.5, 0.5, 0.5, 0.5]
        ))
    }
}
