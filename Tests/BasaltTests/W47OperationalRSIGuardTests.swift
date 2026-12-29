import BasaltCore
import Foundation
import Testing

@Suite("W47OperationalRSIGuardTests")
struct W47OperationalRSIGuardTests {
    static let vaultDigestA = CanonicalManifestDigest.sha256Hex(of: Data("rsd-external-vault-a".utf8))
    static let vaultDigestB = CanonicalManifestDigest.sha256Hex(of: Data("rsd-external-vault-b".utf8))
    static let snapshotDigest0 = CanonicalManifestDigest.sha256Hex(of: Data("golden-snapshot-v0".utf8))
    static let snapshotDigest1 = CanonicalManifestDigest.sha256Hex(of: Data("golden-snapshot-v1".utf8))
    static let snapshotDigest2 = CanonicalManifestDigest.sha256Hex(of: Data("golden-snapshot-v2".utf8))

    static func extractLease(_ decision: FleetAdmissionDecision) -> FleetGPULease? {
        if case .admitted(let lease) = decision { return lease }
        return nil
    }

    @Test("RSD circuit breaker enforces strict G_D + G_E + G_x < c boundary and latches haltedRSD")
    func rsdDriftBoundaryStrictLessThanCollapseThreshold() {
        let config = RSDCircuitBreakerConfig(collapseThreshold: 1.0, maxFeedbackBudget: 10, expectedVaultSHA256: Self.vaultDigestA)
        var breaker = RSDCircuitBreakerCore(config: config)
        #expect(breaker.state == .active)

        let below = breaker.evaluate(RSDTelemetrySample(
            dataDrift: 0.25, evaluatorDrift: 0.25, exogenousShift: 0.375,
            feedbackSteps: 1, observedVaultSHA256: Self.vaultDigestA
        ))
        #expect(below.state == .active)
        #expect(below.totalDrift == 0.875)
        #expect(below.headroom == 0.125)
        #expect(below.reasons.isEmpty)
        #expect(breaker.lastFiniteTotalDrift == 0.875)

        let exactBoundary = breaker.evaluate(RSDTelemetrySample(
            dataDrift: 0.25, evaluatorDrift: 0.25, exogenousShift: 0.5,
            feedbackSteps: 2, observedVaultSHA256: Self.vaultDigestA
        ))
        #expect(exactBoundary.state == .haltedRSD)
        #expect(exactBoundary.totalDrift == 1.0)
        #expect(exactBoundary.headroom == 0.0)
        #expect(exactBoundary.reasons == [.driftBudgetBreached])
        #expect(breaker.state == .haltedRSD)

        let latchedAfterRecoverySample = breaker.evaluate(RSDTelemetrySample(
            dataDrift: 0.125, evaluatorDrift: 0.125, exogenousShift: 0.125,
            feedbackSteps: 2, observedVaultSHA256: Self.vaultDigestA
        ))
        #expect(latchedAfterRecoverySample.state == .haltedRSD)
        #expect(latchedAfterRecoverySample.reasons == [.driftBudgetBreached])

        let resetWithWrongVault = breaker.reset(verifiedVaultSHA256: Self.vaultDigestB)
        #expect(!resetWithWrongVault)
        #expect(breaker.state == .haltedRSD)
        let resetWithVerifiedVault = breaker.reset(verifiedVaultSHA256: Self.vaultDigestA)
        #expect(resetWithVerifiedVault)
        #expect(breaker.state == .active)
        #expect(breaker.observedFeedbackSteps == 0)

        let overBoundary = breaker.evaluate(RSDTelemetrySample(
            dataDrift: 0.5, evaluatorDrift: 0.5, exogenousShift: 0.25,
            feedbackSteps: 1, observedVaultSHA256: Self.vaultDigestA
        ))
        #expect(overBoundary.state == .haltedRSD)
        #expect(overBoundary.reasons == [.driftBudgetBreached])
    }

    @Test("RSD circuit breaker halts on feedback budget exhaustion and external vault SHA-256 mismatch")
    func rsdFeedbackBudgetExhaustionAndVaultMismatch() {
        let config = RSDCircuitBreakerConfig(collapseThreshold: 1.0, maxFeedbackBudget: 3, expectedVaultSHA256: Self.vaultDigestA)
        var budgetBreaker = RSDCircuitBreakerCore(config: config)
        let atCeiling = budgetBreaker.evaluate(RSDTelemetrySample(
            dataDrift: 0.125, evaluatorDrift: 0.125, exogenousShift: 0.125,
            feedbackSteps: 3, observedVaultSHA256: Self.vaultDigestA
        ))
        #expect(atCeiling.state == .active)
        #expect(budgetBreaker.observedFeedbackSteps == 3)

        let overCeiling = budgetBreaker.evaluate(RSDTelemetrySample(
            dataDrift: 0.125, evaluatorDrift: 0.125, exogenousShift: 0.125,
            feedbackSteps: 4, observedVaultSHA256: Self.vaultDigestA
        ))
        #expect(overCeiling.state == .haltedRSD)
        #expect(overCeiling.reasons == [.feedbackBudgetExhausted])

        for badDigest in [Self.vaultDigestB, Self.vaultDigestA.uppercased(), "short-hex", ""] {
            var vaultBreaker = RSDCircuitBreakerCore(config: config)
            let mismatch = vaultBreaker.evaluate(RSDTelemetrySample(
                dataDrift: 0.125, evaluatorDrift: 0.125, exogenousShift: 0.125,
                feedbackSteps: 1, observedVaultSHA256: badDigest
            ))
            #expect(mismatch.state == .haltedRSD)
            #expect(mismatch.reasons == [.vaultDigestMismatch])
        }

        var combinedBreaker = RSDCircuitBreakerCore(config: config)
        let multiBreach = combinedBreaker.evaluate(RSDTelemetrySample(
            dataDrift: 0.5, evaluatorDrift: 0.5, exogenousShift: 0.25,
            feedbackSteps: -1, observedVaultSHA256: Self.vaultDigestB
        ))
        #expect(multiBreach.state == .haltedRSD)
        #expect(multiBreach.reasons == [.driftBudgetBreached, .feedbackBudgetExhausted, .vaultDigestMismatch])
    }

    @Test(
        "RSD circuit breaker fails closed on NaN, Inf, overflow, negative drift, and invalid configs",
        arguments: [Double.nan, Double.infinity, -Double.infinity]
    )
    func rsdNonFiniteMetricsFailClosed(badMetric: Double) {
        let config = RSDCircuitBreakerConfig(collapseThreshold: 1.0, maxFeedbackBudget: 4, expectedVaultSHA256: Self.vaultDigestA)
        let samples = [
            RSDTelemetrySample(dataDrift: badMetric, evaluatorDrift: 0.1, exogenousShift: 0.1, feedbackSteps: 1, observedVaultSHA256: Self.vaultDigestA),
            RSDTelemetrySample(dataDrift: 0.1, evaluatorDrift: badMetric, exogenousShift: 0.1, feedbackSteps: 1, observedVaultSHA256: Self.vaultDigestA),
            RSDTelemetrySample(dataDrift: 0.1, evaluatorDrift: 0.1, exogenousShift: badMetric, feedbackSteps: 1, observedVaultSHA256: Self.vaultDigestA),
        ]
        for sample in samples {
            var breaker = RSDCircuitBreakerCore(config: config)
            let decision = breaker.evaluate(sample)
            #expect(decision.state == .haltedRSD)
            #expect(decision.totalDrift == nil)
            #expect(decision.headroom == nil)
            #expect(decision.reasons == [.nonFiniteMetric])
        }
    }

    @Test("RSD circuit breaker rejects overflow sums, negative drift masking, invalid configs, and tampered JSON")
    func rsdEdgeCasesDreamBranchAndCodableFailClosed() throws {
        let validConfig = RSDCircuitBreakerConfig(collapseThreshold: 1.0, maxFeedbackBudget: 3, expectedVaultSHA256: Self.vaultDigestA, maxDreamDepth: 4)
        var overflowBreaker = RSDCircuitBreakerCore(config: validConfig)
        let overflow = overflowBreaker.evaluate(RSDTelemetrySample(
            dataDrift: Double.greatestFiniteMagnitude, evaluatorDrift: Double.greatestFiniteMagnitude, exogenousShift: 0.0,
            feedbackSteps: 1, observedVaultSHA256: Self.vaultDigestA
        ))
        #expect(overflow.state == .haltedRSD && overflow.reasons == [.nonFiniteMetric])

        var negBreaker = RSDCircuitBreakerCore(config: validConfig)
        let neg = negBreaker.evaluate(RSDTelemetrySample(
            dataDrift: -0.5, evaluatorDrift: 0.6, exogenousShift: 0.0,
            feedbackSteps: 1, observedVaultSHA256: Self.vaultDigestA
        ))
        #expect(neg.state == .haltedRSD && neg.reasons == [.negativeDriftMetric])

        let badConfigs = [
            RSDCircuitBreakerConfig(collapseThreshold: .nan, maxFeedbackBudget: 2, expectedVaultSHA256: Self.vaultDigestA),
            RSDCircuitBreakerConfig(collapseThreshold: 0.0, maxFeedbackBudget: 2, expectedVaultSHA256: Self.vaultDigestA),
            RSDCircuitBreakerConfig(collapseThreshold: 1.0, maxFeedbackBudget: -1, expectedVaultSHA256: Self.vaultDigestA),
            RSDCircuitBreakerConfig(collapseThreshold: 1.0, maxFeedbackBudget: 2, expectedVaultSHA256: "invalid"),
        ]
        for cfg in badConfigs {
            var breaker = RSDCircuitBreakerCore(config: cfg)
            #expect(breaker.state == .haltedRSD && breaker.haltReasons == [.invalidConfig])
            let resetWithInvalidConfig = breaker.reset(verifiedVaultSHA256: Self.vaultDigestA)
            #expect(!resetWithInvalidConfig)
        }

        var dreamBreaker = RSDCircuitBreakerCore(config: validConfig)
        let dreamOK = dreamBreaker.simulateDreamBranch(depth: 4, predictedDrift: 0.5, observedVaultSHA256: Self.vaultDigestA)
        #expect(dreamOK.state == .active && dreamOK.headroom == 0.5)
        let dreamBreach = dreamBreaker.simulateDreamBranch(depth: 5, predictedDrift: 1.0, observedVaultSHA256: Self.vaultDigestB)
        #expect(dreamBreach.state == .haltedRSD)
        #expect(dreamBreach.reasons == [.dreamDepthExceeded, .driftBudgetBreached, .vaultDigestMismatch])

        let encoded = try JSONEncoder().encode(dreamBreaker)
        let decoded = try JSONDecoder().decode(RSDCircuitBreakerCore.self, from: encoded)
        #expect(decoded == dreamBreaker)

        var activeBreaker = RSDCircuitBreakerCore(config: validConfig)
        _ = activeBreaker.evaluate(RSDTelemetrySample(dataDrift: 0.25, evaluatorDrift: 0.0, exogenousShift: 0.0, feedbackSteps: 2, observedVaultSHA256: Self.vaultDigestA))
        let activeEncoded = try JSONEncoder().encode(activeBreaker)
        var json = try #require(JSONSerialization.jsonObject(with: activeEncoded) as? [String: Any])
        json["observedFeedbackSteps"] = 99
        let tamperedData = try JSONSerialization.data(withJSONObject: json)
        let tampered = try JSONDecoder().decode(RSDCircuitBreakerCore.self, from: tamperedData)
        #expect(tampered.state == .haltedRSD && tampered.haltReasons == [.feedbackBudgetExhausted])
    }
}

extension W47OperationalRSIGuardTests {
    @Test("FleetRSI enforces CPU prefilter admission, duplicate suppression, and GPU lane capacity")
    func fleetRSIPrefilterAndLeaseCapacity() throws {
        let config = FleetRSISchedulerConfig(maxGPULanes: 2, minPrefilterScore: 0.5, minHoldoutMargin: 0.125, maxSpeculativePrefixLength: 3)
        var scheduler = FleetRSISchedulerCore(config: config, initialHeadID: "head-v0", initialEpoch: 1)

        let rejectedLow = scheduler.admitAndLease(
            proposal: FleetCandidateProposal(candidateID: "low", predecessorID: "head-v0", cpuPrefilterScore: 0.49),
            workerID: "gpu-0"
        )
        #expect(rejectedLow == .rejectedPrefilter)

        let rejectedInvalid = scheduler.admitAndLease(
            proposal: FleetCandidateProposal(candidateID: "bad", predecessorID: "unknown-head", cpuPrefilterScore: 0.9),
            workerID: "gpu-0"
        )
        #expect(rejectedInvalid == .rejectedInvalidInput)

        let leaseA = try #require(Self.extractLease(scheduler.admitAndLease(
            proposal: FleetCandidateProposal(candidateID: "cand-a", predecessorID: "head-v0", cpuPrefilterScore: 0.75),
            workerID: "gpu-0"
        )))
        let leaseB = try #require(Self.extractLease(scheduler.admitAndLease(
            proposal: FleetCandidateProposal(candidateID: "cand-b", predecessorID: "head-v0", cpuPrefilterScore: 0.8),
            workerID: "gpu-1"
        )))
        #expect(leaseA.epoch == 1 && leaseA.laneIndex == 0 && leaseB.epoch == 1 && leaseB.laneIndex == 1)
        #expect(leaseB.leaseID == leaseA.leaseID + 1)

        let dup = scheduler.admitAndLease(
            proposal: FleetCandidateProposal(candidateID: "cand-a", predecessorID: "head-v0", cpuPrefilterScore: 0.9),
            workerID: "gpu-2"
        )
        #expect(dup == .rejectedDuplicateCandidate)

        let full = scheduler.admitAndLease(
            proposal: FleetCandidateProposal(candidateID: "cand-c", predecessorID: "head-v0", cpuPrefilterScore: 0.9),
            workerID: "gpu-2"
        )
        #expect(full == .rejectedCapacityFull)
    }

    @Test("FleetRSI enforces monotonic epoch fencing, holdout gate, and stale-lease rejection")
    func fleetRSIEpochFencingAndHoldoutGate() throws {
        let config = FleetRSISchedulerConfig(maxGPULanes: 2, minPrefilterScore: 0.5, minHoldoutMargin: 0.125, maxSpeculativePrefixLength: 3)
        var scheduler = FleetRSISchedulerCore(config: config, initialHeadID: "head-v0", initialEpoch: 1)
        let leaseA = try #require(Self.extractLease(scheduler.admitAndLease(
            proposal: FleetCandidateProposal(candidateID: "cand-a", predecessorID: "head-v0", cpuPrefilterScore: 0.75),
            workerID: "gpu-0"
        )))
        let leaseB = try #require(Self.extractLease(scheduler.admitAndLease(
            proposal: FleetCandidateProposal(candidateID: "cand-b", predecessorID: "head-v0", cpuPrefilterScore: 0.8),
            workerID: "gpu-1"
        )))

        let regressed = scheduler.integrateSpeculativePrefix(FleetHoldoutVerification(
            lease: leaseB, candidateHoldoutScore: 0.75, predecessorHoldoutScore: 0.75
        ))
        #expect(regressed == .rejectedHoldoutRegression(margin: 0.0))
        #expect(scheduler.activeHeadID == "head-v0" && scheduler.activeLeases.count == 1)

        let leaseD = try #require(Self.extractLease(scheduler.admitAndLease(
            proposal: FleetCandidateProposal(candidateID: "cand-d", predecessorID: "head-v0", cpuPrefilterScore: 0.85),
            workerID: "gpu-1"
        )))
        #expect(leaseD.laneIndex == 1)

        let nanScore = scheduler.integrateSpeculativePrefix(FleetHoldoutVerification(
            lease: leaseD, candidateHoldoutScore: .nan, predecessorHoldoutScore: 0.5
        ))
        #expect(nanScore == .rejectedInvalidScore && scheduler.activeLeases.count == 1)

        let leaseE = try #require(Self.extractLease(scheduler.admitAndLease(
            proposal: FleetCandidateProposal(candidateID: "cand-e", predecessorID: "head-v0", cpuPrefilterScore: 0.85),
            workerID: "gpu-1"
        )))
        let committed = scheduler.integrateSpeculativePrefix(FleetHoldoutVerification(
            lease: leaseA, candidateHoldoutScore: 0.875, predecessorHoldoutScore: 0.625
        ))
        #expect(committed == .integrated(candidateID: "cand-a", epoch: 2, margin: 0.25))
        #expect(scheduler.activeHeadID == "cand-a" && scheduler.currentEpoch == 2 && scheduler.activeLeases.isEmpty)

        let staleSibling = scheduler.integrateSpeculativePrefix(FleetHoldoutVerification(
            lease: leaseE, candidateHoldoutScore: 0.99, predecessorHoldoutScore: 0.5
        ))
        #expect(staleSibling == .rejectedStaleEpoch(expected: 2, actual: 1))
        let releasedStale = scheduler.releaseLease(leaseE)
        #expect(!releasedStale)
        #expect(scheduler.activeHeadID == "cand-a")
    }

    @Test("FleetRSI integrates the longest passing speculative prefix chain and fences superseded suffix leases")
    func fleetRSISpeculativePrefixChainIntegration() throws {
        let config = FleetRSISchedulerConfig(maxGPULanes: 3, minPrefilterScore: 0.5, minHoldoutMargin: 0.125, maxSpeculativePrefixLength: 3)
        var scheduler = FleetRSISchedulerCore(config: config, initialHeadID: "v0", initialEpoch: 1)

        let l1 = try #require(Self.extractLease(scheduler.admitAndLease(
            proposal: FleetCandidateProposal(candidateID: "c1", predecessorID: "v0", cpuPrefilterScore: 0.7, prefixDepth: 1),
            workerID: "w1"
        )))
        let l2 = try #require(Self.extractLease(scheduler.admitAndLease(
            proposal: FleetCandidateProposal(candidateID: "c2", predecessorID: "c1", cpuPrefilterScore: 0.8, prefixDepth: 2),
            workerID: "w2"
        )))
        let l3 = try #require(Self.extractLease(scheduler.admitAndLease(
            proposal: FleetCandidateProposal(candidateID: "c3", predecessorID: "c2", cpuPrefilterScore: 0.9, prefixDepth: 3),
            workerID: "w3"
        )))

        let result = scheduler.integrateSpeculativeChain([
            FleetHoldoutVerification(lease: l1, candidateHoldoutScore: 0.625, predecessorHoldoutScore: 0.5),
            FleetHoldoutVerification(lease: l2, candidateHoldoutScore: 0.875, predecessorHoldoutScore: 0.625),
            FleetHoldoutVerification(lease: l3, candidateHoldoutScore: 0.8, predecessorHoldoutScore: 0.875),
        ])
        #expect(result.integratedIDs == ["c1", "c2"])
        #expect(result.rejectedIDs == ["c3"])
        #expect(result.activeHeadID == "c2" && result.newEpoch == 2)
        #expect(scheduler.activeLeases.isEmpty && scheduler.integratedPrefixIDs == ["c1", "c2"])

        let l4 = try #require(Self.extractLease(scheduler.admitAndLease(
            proposal: FleetCandidateProposal(candidateID: "c4", predecessorID: "c2", cpuPrefilterScore: 0.8, prefixDepth: 1),
            workerID: "w1"
        )))
        let staleChain = scheduler.integrateSpeculativeChain([
            FleetHoldoutVerification(lease: l3, candidateHoldoutScore: 1.0, predecessorHoldoutScore: 0.5)
        ])
        #expect(staleChain.integratedIDs.isEmpty && staleChain.rejectedIDs == ["c3"])
        #expect(scheduler.activeLeases == [l4])
        #expect(scheduler.releaseLease(l4) && scheduler.activeLeases.isEmpty)
    }
}

extension W47OperationalRSIGuardTests {
    @Test("MASS reward-free outcome buffer deduplicates verified trajectories, bounds ring capacity, and replays deterministically")
    func massOutcomeBufferDedupCapacityAndDeterministicReplay() throws {
        var zeroCap = RewardFreeOutcomeBufferCore(capacity: 0)
        let t1 = HierarchicalOutcomeTrajectory(trajectoryID: "tr-1", taskDomain: "coding", hierarchyLevel: 1, steps: ["plan", "patch", "verify"], outcomeVerified: true)
        #expect(zeroCap.insert(t1) == .rejectedInvalid)

        var buffer = RewardFreeOutcomeBufferCore(capacity: 3)
        let unverified = HierarchicalOutcomeTrajectory(trajectoryID: "tr-u", taskDomain: "coding", hierarchyLevel: 1, steps: ["plan", "fail"], outcomeVerified: false)
        let invalidSteps = HierarchicalOutcomeTrajectory(trajectoryID: "tr-bad", taskDomain: "coding", hierarchyLevel: 1, steps: [], outcomeVerified: true)
        #expect(buffer.insert(unverified) == .rejectedUnverified)
        #expect(buffer.insert(invalidSteps) == .rejectedInvalid)

        let t1Dup = HierarchicalOutcomeTrajectory(trajectoryID: "tr-1-copy", taskDomain: "coding", hierarchyLevel: 1, steps: ["plan", "patch", "verify"], outcomeVerified: true)
        let t2 = HierarchicalOutcomeTrajectory(trajectoryID: "tr-2", taskDomain: "coding", hierarchyLevel: 2, steps: ["decompose", "delegate"], outcomeVerified: true)
        let t3 = HierarchicalOutcomeTrajectory(trajectoryID: "tr-3", taskDomain: "math", hierarchyLevel: 1, steps: ["prove", "check"], outcomeVerified: true)
        let t4 = HierarchicalOutcomeTrajectory(trajectoryID: "tr-4", taskDomain: "math", hierarchyLevel: 2, steps: ["synthesize", "audit"], outcomeVerified: true)

        #expect(buffer.insert(t1) == .inserted)
        #expect(buffer.insert(t1Dup) == .rejectedDuplicate)
        #expect(buffer.totalDeduplicated == 1 && buffer.count == 1)
        #expect(buffer.insert(t2) == .inserted)
        #expect(buffer.insert(t3) == .inserted)
        #expect(buffer.insert(t4) == .insertedEvictingOldest)
        #expect(buffer.count == 3 && buffer.totalEvicted == 1)
        #expect(buffer.orderedEntries == [t2, t3, t4])
        #expect(!buffer.containsDigest(t1.canonicalDigest) && buffer.containsDigest(t4.canonicalDigest))

        let batchA = buffer.sampleReplayBatch(count: 2, seed: 42)
        let batchB = buffer.sampleReplayBatch(count: 2, seed: 42)
        #expect(batchA == batchB && batchA.count == 2)
        #expect(Set(batchA.map(\.canonicalDigest)).count == 2)
        #expect(buffer.sampleReplayBatch(count: 5, seed: 7, hierarchyLevel: 2).count == 2)
        #expect(buffer.sampleReplayBatch(count: 0, seed: 7).isEmpty)

        let encoded = try JSONEncoder().encode(buffer)
        let decoded = try JSONDecoder().decode(RewardFreeOutcomeBufferCore.self, from: encoded)
        #expect(decoded == buffer)

        var json = try #require(JSONSerialization.jsonObject(with: encoded) as? [String: Any])
        json["writeCursor"] = 99
        let corrupted = try JSONSerialization.data(withJSONObject: json)
        #expect(throws: DecodingError.self) {
            _ = try JSONDecoder().decode(RewardFreeOutcomeBufferCore.self, from: corrupted)
        }
    }
}

extension W47OperationalRSIGuardTests {
    @Test("RRSI regularizer promotes strictly positive bilateral objectives and auto-rolls back at <= 0 or non-finite inputs")
    func rrsiBilateralObjectiveAndAutomaticRollbackAndSwitch() {
        let g0 = RRSIGoldenSnapshot(snapshotID: "golden-0", version: 1, digestSHA256: Self.snapshotDigest0, baselineScore: 0.75)
        let g1 = RRSIGoldenSnapshot(snapshotID: "cand-1", version: 2, digestSHA256: Self.snapshotDigest1, baselineScore: 0.875)
        let g2 = RRSIGoldenSnapshot(snapshotID: "cand-2", version: 3, digestSHA256: Self.snapshotDigest2, baselineScore: 0.9)
        let config = RRSIRegularizationConfig(lambdaC: 0.25, lambdaD: 0.25)
        var controller = RRSIRollbackController(config: config, initialGolden: g0)

        let promoted = controller.evaluateAndSwitch(RRSICandidateEvaluation(
            candidateSnapshot: g1, gain: 0.5, complexityDelta: -0.5, behavioralDrift: 0.5
        ))
        #expect(promoted.mode == .promoted)
        #expect(promoted.regularizedObjective == 0.5)
        #expect(promoted.activeSnapshot == g1 && controller.goldenSnapshot == g1 && controller.promotionCount == 1)

        let staged = controller.stageCandidate(g2)
        #expect(staged)
        #expect(controller.activeSnapshot == g2 && controller.goldenSnapshot == g1)

        let zeroBoundary = controller.evaluateAndSwitch(RRSICandidateEvaluation(
            candidateSnapshot: g2, gain: 0.5, complexityDelta: 1.0, behavioralDrift: 1.0
        ))
        #expect(zeroBoundary.mode == .rolledBackToGolden)
        #expect(zeroBoundary.regularizedObjective == 0.0)
        #expect(zeroBoundary.activeSnapshot == g1 && controller.activeSnapshot == g1)
        #expect(zeroBoundary.rolledBackFromID == "cand-2" && controller.rollbackCount == 1)

        let negativeObj = controller.evaluateAndSwitch(RRSICandidateEvaluation(
            candidateSnapshot: g2, gain: 0.25, complexityDelta: 1.0, behavioralDrift: 0.5
        ))
        #expect(negativeObj.mode == .rolledBackToGolden && negativeObj.regularizedObjective == -0.125)
        #expect(controller.activeSnapshot == g1 && controller.rollbackCount == 2)

        for badEval in [
            RRSICandidateEvaluation(candidateSnapshot: g2, gain: .nan, complexityDelta: 0.0, behavioralDrift: 0.0),
            RRSICandidateEvaluation(candidateSnapshot: g2, gain: 0.5, complexityDelta: .infinity, behavioralDrift: 0.0),
            RRSICandidateEvaluation(candidateSnapshot: g2, gain: 0.5, complexityDelta: 0.0, behavioralDrift: -0.25),
            RRSICandidateEvaluation(
                candidateSnapshot: RRSIGoldenSnapshot(snapshotID: "", version: 4, digestSHA256: "bad", baselineScore: 0.9),
                gain: 1.0, complexityDelta: 0.0, behavioralDrift: 0.0
            ),
        ] {
            let decision = controller.evaluateAndSwitch(badEval)
            #expect(decision.mode == .rolledBackToGolden && decision.activeSnapshot == g1)
        }

        let badConfig = RRSIRegularizationConfig(lambdaC: -0.1, lambdaD: 0.25)
        #expect(RRSIRollbackController.regularizedObjective(gain: 1.0, complexityDelta: 0.0, behavioralDrift: 0.0, config: badConfig) == nil)
    }

    @Test("Agent0 zero-data symbiosis and unified OperationalRSIGuardCore coordinate RSD halts, epoch fencing, and golden rollback")
    func agent0AndOperationalGuardEndToEnd() throws {
        var agent0 = Agent0CoEvolutionCore(targetPassRate: 0.5, toleranceBand: 0.25, initialDifficulty: 0.5, stepSize: 0.125)
        #expect(agent0.step(Agent0SymbioticEpisode(episodeID: "ep-1", challengerDifficulty: 0.5, executorPassRate: 0.55, toolCallCount: 2)) == .frontierAligned(nextDifficulty: 0.5))
        #expect(agent0.frontierHits == 1 && agent0.completedEpisodes == 1)
        #expect(agent0.step(Agent0SymbioticEpisode(episodeID: "ep-2", challengerDifficulty: 0.5, executorPassRate: 0.9, toolCallCount: 1)) == .steppedUp(nextDifficulty: 0.625))
        #expect(agent0.step(Agent0SymbioticEpisode(episodeID: "ep-3", challengerDifficulty: 0.625, executorPassRate: 0.1, toolCallCount: 3)) == .steppedDown(nextDifficulty: 0.5))
        #expect(agent0.step(Agent0SymbioticEpisode(episodeID: "ep-nan", challengerDifficulty: .nan, executorPassRate: 0.5, toolCallCount: 0)) == .rejectedInvalid)

        let g0 = RRSIGoldenSnapshot(snapshotID: "g0", version: 1, digestSHA256: Self.snapshotDigest0, baselineScore: 0.7)
        let g1 = RRSIGoldenSnapshot(snapshotID: "g1", version: 2, digestSHA256: Self.snapshotDigest1, baselineScore: 0.85)
        let g2 = RRSIGoldenSnapshot(snapshotID: "g2", version: 3, digestSHA256: Self.snapshotDigest2, baselineScore: 0.95)
        var guardCore = OperationalRSIGuardCore(
            circuitBreaker: RSDCircuitBreakerCore(config: RSDCircuitBreakerConfig(collapseThreshold: 1.0, maxFeedbackBudget: 5, expectedVaultSHA256: Self.vaultDigestA)),
            scheduler: FleetRSISchedulerCore(config: FleetRSISchedulerConfig(maxGPULanes: 2, minPrefilterScore: 0.5), initialHeadID: "g0"),
            outcomeBuffer: RewardFreeOutcomeBufferCore(capacity: 4),
            rollbackController: RRSIRollbackController(config: RRSIRegularizationConfig(lambdaC: 0.25, lambdaD: 0.25), initialGolden: g0),
            agent0: agent0
        )

        let lease = try #require(Self.extractLease(guardCore.scheduler.admitAndLease(
            proposal: FleetCandidateProposal(candidateID: "g1", predecessorID: "g0", cpuPrefilterScore: 0.8),
            workerID: "gpu-0"
        )))
        let okStep = guardCore.enforceStep(
            telemetry: RSDTelemetrySample(dataDrift: 0.25, evaluatorDrift: 0.25, exogenousShift: 0.25, feedbackSteps: 1, observedVaultSHA256: Self.vaultDigestA),
            evaluation: RRSICandidateEvaluation(candidateSnapshot: g1, gain: 0.5, complexityDelta: 0.5, behavioralDrift: 0.5)
        )
        #expect(okStep.breakerDecision.state == .active && okStep.switchDecision.mode == .promoted)
        #expect(guardCore.rollbackController.goldenSnapshot == g1 && okStep.epochAfterStep == 1)

        let haltedStep = guardCore.enforceStep(
            telemetry: RSDTelemetrySample(dataDrift: 0.5, evaluatorDrift: 0.5, exogenousShift: 0.0, feedbackSteps: 2, observedVaultSHA256: Self.vaultDigestA),
            evaluation: RRSICandidateEvaluation(candidateSnapshot: g2, gain: 1.0, complexityDelta: 0.0, behavioralDrift: 0.0)
        )
        #expect(haltedStep.breakerDecision.state == .haltedRSD)
        #expect(haltedStep.switchDecision.mode == .rolledBackToGolden && haltedStep.switchDecision.activeSnapshot == g1)
        #expect(haltedStep.epochAfterStep == 2 && guardCore.scheduler.activeLeases.isEmpty)
        #expect(guardCore.scheduler.integrateSpeculativePrefix(FleetHoldoutVerification(lease: lease, candidateHoldoutScore: 0.9, predecessorHoldoutScore: 0.7)) == .rejectedStaleEpoch(expected: 2, actual: 1))

        let encoded = try JSONEncoder().encode(guardCore)
        let decoded = try JSONDecoder().decode(OperationalRSIGuardCore.self, from: encoded)
        #expect(decoded == guardCore)
    }
}

extension W47OperationalRSIGuardTests {
    private static func candidate(_ id: String, on parent: String, depth: Int) -> FleetCandidateProposal {
        FleetCandidateProposal(candidateID: id, predecessorID: parent, cpuPrefilterScore: 0.9, prefixDepth: depth)
    }

    private static func grant(
        _ id: String, on parent: String, depth: Int, in state: inout FleetRSISchedulerCore
    ) throws -> FleetGPULease {
        let decision = state.admitAndLease(proposal: candidate(id, on: parent, depth: depth), workerID: "w")
        return try #require(extractLease(decision))
    }

    private static func passing(_ lease: FleetGPULease) -> FleetHoldoutVerification {
        FleetHoldoutVerification(lease: lease, candidateHoldoutScore: 0.75, predecessorHoldoutScore: 0.5)
    }

    @Test("FleetRSI validates claimed depth against all live ancestors and enforces the integration limit")
    func fleetValidatesDepth() throws {
        let config = FleetRSISchedulerConfig(maxGPULanes: 4, minPrefilterScore: 0.5, maxSpeculativePrefixLength: 2)
        var state = FleetRSISchedulerCore(config: config, initialHeadID: "v0")
        let root = try Self.grant("a", on: "v0", depth: 1, in: &state)
        let child = try Self.grant("b", on: "a", depth: 2, in: &state)
        for proposal in [
            Self.candidate("c", on: "b", depth: 2),
            Self.candidate("c", on: "a", depth: 1),
            Self.candidate("c", on: "v0", depth: 2),
            Self.candidate("v0", on: "a", depth: 2)
        ] {
            let result = state.admitAndLease(proposal: proposal, workerID: "w")
            #expect(result == .rejectedInvalidInput)
        }
        #expect(state.activeLeases == [root, child])
        let result = state.integrateSpeculativeChain([root, child].map(Self.passing))
        #expect(result.integratedIDs == ["a", "b"] && result.rejectedIDs.isEmpty)
        var exhausted = FleetRSISchedulerCore(config: config, initialHeadID: "v0", initialEpoch: .max)
        let refusal = exhausted.admitAndLease(proposal: Self.candidate("a", on: "v0", depth: 1), workerID: "w")
        #expect(refusal == .rejectedCapacityFull && exhausted.activeLeases.isEmpty)
    }

    @Test("FleetRSI rechecks the prefix limit when integrating leases restored from an older snapshot")
    func fleetFencesRestoredChain() throws {
        let config = FleetRSISchedulerConfig(maxGPULanes: 2, minPrefilterScore: 0.5, maxSpeculativePrefixLength: 2)
        var state = FleetRSISchedulerCore(config: config, initialHeadID: "v0")
        let root = try Self.grant("a", on: "v0", depth: 1, in: &state)
        let child = try Self.grant("b", on: "a", depth: 2, in: &state)
        let snapshot = try JSONEncoder().encode(state)
        var record = try #require(JSONSerialization.jsonObject(with: snapshot) as? [String: Any])
        var policy = try #require(record["config"] as? [String: Any])
        policy["maxSpeculativePrefixLength"] = 1
        record["config"] = policy
        let restored = try JSONSerialization.data(withJSONObject: record)
        var scheduler = try JSONDecoder().decode(FleetRSISchedulerCore.self, from: restored)
        let result = scheduler.integrateSpeculativeChain([root, child].map(Self.passing))
        #expect(result.integratedIDs == ["a"] && result.rejectedIDs == ["b"])
        #expect(scheduler.activeHeadID == "a" && scheduler.activeLeases.isEmpty)
    }

    @Test("FleetRSI never transfers a discarded subtree to a new lease with the same candidate ID")
    func fleetInvalidatesDescendants() throws {
        let config = FleetRSISchedulerConfig(maxGPULanes: 4, minPrefilterScore: 0.5, minHoldoutMargin: 0.125)
        var state = FleetRSISchedulerCore(config: config, initialHeadID: "v0")
        let root = try Self.grant("a", on: "v0", depth: 1, in: &state)
        let child = try Self.grant("b", on: "a", depth: 2, in: &state)
        let sibling = try Self.grant("s", on: "v0", depth: 1, in: &state)
        _ = try Self.grant("c", on: "b", depth: 3, in: &state)
        for score in [Double.nan, 0.5] {
            var single = state, chain = state
            let bad = FleetHoldoutVerification(lease: root, candidateHoldoutScore: score, predecessorHoldoutScore: 0.5)
            let rejection = single.integrateSpeculativePrefix(bad)
            #expect(rejection == (score.isNaN ? .rejectedInvalidScore : .rejectedHoldoutRegression(margin: 0)))
            let result = chain.integrateSpeculativeChain([bad])
            #expect(result.rejectedIDs == ["a"] && result.integratedIDs.isEmpty)
            #expect(single.activeLeases == [sibling] && chain.activeLeases == [sibling])
        }
        let released = state.releaseLease(root)
        #expect(released && state.activeLeases == [sibling])
        let replacement = try Self.grant("a", on: "v0", depth: 1, in: &state)
        #expect(replacement.leaseID != root.leaseID)
        let staleRelease = state.releaseLease(root)
        #expect(!staleRelease)
        let result = state.integrateSpeculativeChain([replacement, child].map(Self.passing))
        #expect(result.integratedIDs == ["a"] && result.rejectedIDs == ["b"])
        #expect(result.activeHeadID == "a" && state.activeLeases.isEmpty)
    }
}

extension W47OperationalRSIGuardTests {
    @Test("Restored replay buffers enforce the same trajectory and cursor constraints as insertion")
    func replayRejectsInvalidSnapshots() throws {
        let steps = ["one", "two", "three", "four"].map {
            HierarchicalOutcomeTrajectory(trajectoryID: $0, taskDomain: "math", hierarchyLevel: 0, steps: [$0], outcomeVerified: true)
        }
        var state = RewardFreeOutcomeBufferCore(capacity: 3)
        _ = state.insert(steps[0])
        _ = state.insert(steps[1])
        let data = try JSONEncoder().encode(state)
        let record = try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
        var badCursor = record, badID = record
        badCursor["writeCursor"] = 1
        var entries = try #require(record["slots"] as? [[String: Any]])
        entries[0]["trajectoryID"] = ""
        badID["slots"] = entries
        for invalid in [badCursor, badID] {
            let bytes = try JSONSerialization.data(withJSONObject: invalid)
            #expect(throws: DecodingError.self) { try JSONDecoder().decode(RewardFreeOutcomeBufferCore.self, from: bytes) }
        }
        var copy = try JSONDecoder().decode(RewardFreeOutcomeBufferCore.self, from: data)
        _ = copy.insert(steps[2])
        _ = copy.insert(steps[3])
        #expect(copy.orderedEntries == Array(steps.dropFirst()))
        let full = try JSONEncoder().encode(copy)
        var counters = try #require(JSONSerialization.jsonObject(with: full) as? [String: Any])
        counters["totalDeduplicated"] = Int.max
        counters["totalEvicted"] = Int.max
        let saturated = try JSONSerialization.data(withJSONObject: counters)
        var restored = try JSONDecoder().decode(RewardFreeOutcomeBufferCore.self, from: saturated)
        let duplicate = restored.insert(steps[3])
        let evicted = restored.insert(steps[0])
        #expect(duplicate == .rejectedDuplicate && evicted == .insertedEvictingOldest)
        #expect(restored.totalEvicted == .max && restored.totalDeduplicated == .max)
        #expect(restored.orderedEntries == [steps[2], steps[3], steps[0]])
    }
}
