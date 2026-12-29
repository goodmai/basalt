import Foundation
import Testing
@testable import BasaltCore

@Suite("W47CheckpointForensicAuditTests")
struct W47CheckpointForensicAuditTests {
    static func makeCleanBaseline() throws -> (ParentCheckpointBaseline, [SpectralLayerObservation]) {
        let healthy = [2.0, 1.7, 1.5, 1.3, 1.1, 0.9]
        let signals = try TwoSignalCheckpointAuditor.spectralSignals(from: healthy)
        let stats = SpectralBaselineStats(rhoMean: signals.rho, rhoStd: 0.02, energyMean: signals.leadingEnergyFraction, energyStd: 0.02)
        let baseLayers = (0 ..< 3).map { idx in
            ParentLayerSpectralBaseline(layerID: "layers.\(idx).mlp", layerIndex: idx, parentWeightHash: "hash-p-\(idx)", stats: stats)
        }
        let candLayers = try (0 ..< 3).map { idx in
            try SpectralLayerObservation.fromSingularValues(
                layerID: "layers.\(idx).mlp",
                layerIndex: idx,
                weightHash: "hash-p-\(idx)",
                singularValues: [2.02, 1.69, 1.50, 1.31, 1.09, 0.90]
            )
        }
        let couplings = [
            CrossLayerCouplingSample(fromLayerID: "layers.0.mlp", toLayerID: "layers.1.mlp", couplingScore: 0.42),
            CrossLayerCouplingSample(fromLayerID: "layers.1.mlp", toLayerID: "layers.2.mlp", couplingScore: 0.39),
        ]
        let baseline = ParentCheckpointBaseline(parentCheckpointHash: "parent-sha-001", layers: baseLayers, crossLayerCouplings: couplings)
        return (baseline, candLayers)
    }

    @Test("TwoSignalCheckpointAuditor passes clean checkpoints and flags collapsed or tampered checkpoints via dual-Z and hash checks")
    func twoSignalCleanAndTamperedCheckpoint() throws {
        let (baseline, cleanLayers) = try Self.makeCleanBaseline()
        let cleanCand = CandidateCheckpointSnapshot(
            checkpointHash: "cand-sha-clean",
            parentCheckpointHash: "parent-sha-001",
            expectedUnchangedHashes: true,
            layers: cleanLayers,
            crossLayerCouplings: [
                CrossLayerCouplingSample(fromLayerID: "layers.0.mlp", toLayerID: "layers.1.mlp", couplingScore: 0.43),
                CrossLayerCouplingSample(fromLayerID: "layers.1.mlp", toLayerID: "layers.2.mlp", couplingScore: 0.40),
            ]
        )
        let cleanReport = TwoSignalCheckpointAuditor.audit(candidate: cleanCand, baseline: baseline)
        #expect(cleanReport.verdict == .pass)
        #expect(cleanReport.passed)
        #expect(!cleanReport.isAnomalous)
        #expect(cleanReport.mutatedLayerIDs.isEmpty)
        let cleanZ = try #require(cleanReport.maxAbsDualZ)
        let cleanCleave = try #require(cleanReport.cleaveAuditD4Delta)
        #expect(cleanZ < 1.0)
        #expect(cleanCleave < 0.05)

        var collapsedLayers = cleanLayers
        collapsedLayers[1] = try SpectralLayerObservation.fromSingularValues(
            layerID: "layers.1.mlp",
            layerIndex: 1,
            weightHash: "hash-tampered-1",
            singularValues: [12.0, 0.05, 0.02, 0.01, 0.01, 0.01]
        )
        let tamperedCand = CandidateCheckpointSnapshot(
            checkpointHash: "cand-sha-tampered",
            parentCheckpointHash: "parent-sha-001",
            expectedUnchangedHashes: true,
            layers: collapsedLayers,
            crossLayerCouplings: [
                CrossLayerCouplingSample(fromLayerID: "layers.0.mlp", toLayerID: "layers.1.mlp", couplingScore: 0.91),
                CrossLayerCouplingSample(fromLayerID: "layers.1.mlp", toLayerID: "layers.2.mlp", couplingScore: 0.12),
            ]
        )
        let tamperedReport = TwoSignalCheckpointAuditor.audit(candidate: tamperedCand, baseline: baseline)
        #expect(tamperedReport.verdict == .alert)
        #expect(!tamperedReport.passed)
        #expect(tamperedReport.reasons.contains(.dualSignalAnomaly))
        #expect(tamperedReport.reasons.contains(.cleaveAuditAnomaly))
        #expect(tamperedReport.reasons.contains(.silentWeightTampering))
        #expect(tamperedReport.mutatedLayerIDs == ["layers.1.mlp"])
        let tamperedZ = try #require(tamperedReport.maxAbsDualZ)
        let tamperedCleave = try #require(tamperedReport.cleaveAuditD4Delta)
        #expect(tamperedZ > 10.0)
        #expect(tamperedCleave > 0.45)
    }

    @Test("Cleave-Audit D4 catches stealth pair coupling drift, pure adjacent layer cleave, and preserves FP64 SVD scale invariance")
    func cleaveAuditStealthDriftAndScaleInvariance() throws {
        let (baseline, cleanLayers) = try Self.makeCleanBaseline()
        let stealthCand = CandidateCheckpointSnapshot(
            checkpointHash: "cand-sha-stealth",
            parentCheckpointHash: "parent-sha-001",
            layers: cleanLayers,
            crossLayerCouplings: [
                CrossLayerCouplingSample(fromLayerID: "layers.0.mlp", toLayerID: "layers.1.mlp", couplingScore: 0.80),
                CrossLayerCouplingSample(fromLayerID: "layers.1.mlp", toLayerID: "layers.2.mlp", couplingScore: 0.39),
            ]
        )
        let stealthReport = TwoSignalCheckpointAuditor.audit(candidate: stealthCand, baseline: baseline)
        #expect(stealthReport.verdict == .alert)
        #expect(stealthReport.reasons == [.cleaveAuditAnomaly])

        let adjBase = ParentCheckpointBaseline(parentCheckpointHash: "parent-sha-001", layers: baseline.layers)
        var adjLayers = cleanLayers
        adjLayers[1] = SpectralLayerObservation(layerID: "layers.1.mlp", layerIndex: 1, weightHash: "hash-p-1", rho: cleanLayers[1].rho + 0.18, leadingEnergyFraction: max(0.0, cleanLayers[1].leadingEnergyFraction - 0.18))
        let adjReport = TwoSignalCheckpointAuditor.audit(
            candidate: CandidateCheckpointSnapshot(checkpointHash: "cand-adj", parentCheckpointHash: "parent-sha-001", layers: adjLayers),
            baseline: adjBase
        )
        #expect(adjReport.verdict == .alert)
        #expect(adjReport.reasons == [.cleaveAuditAnomaly])

        let normalSig = try TwoSignalCheckpointAuditor.spectralSignals(from: [4.0, 2.0, 1.0, 0.5])
        let hugeSig = try TwoSignalCheckpointAuditor.spectralSignals(from: [4e200, 2e200, 1e200, 5e199])
        let tinySig = try TwoSignalCheckpointAuditor.spectralSignals(from: [4e-200, 2e-200, 1e-200, 5e-201])
        #expect(abs(normalSig.rho - hugeSig.rho) < 1e-12)
        #expect(abs(normalSig.leadingEnergyFraction - tinySig.leadingEnergyFraction) < 1e-12)
        let stats = try TwoSignalCheckpointAuditor.baselineStats(from: [normalSig, hugeSig])
        #expect(stats.isValid && stats.rhoStd < 1e-12)
    }

    @Test("LoopCouplingMatrixCore catches super-additive destructive coupling mA=0.85 mB=0.90 mAB=1.25 and CriteriaDriftDetector catches Goodhart drift")
    func loopCouplingAndCriteriaDrift() throws {
        let destructive = LoopCouplingMatrixCore.evaluate(
            LoopCouplingMatrixInput(soloA: 0.85, soloB: 0.90, combinedAB: 1.25, baseline: 1.0)
        )
        #expect(destructive.verdict == .alert && !destructive.passed && !destructive.safeToCombine)
        #expect(destructive.regime == .destructiveInterference && destructive.isSuperAdditiveDestructive)
        #expect(destructive.reasons == [.destructiveLoopCoupling])
        let metrics = try #require(destructive.metrics)
        #expect(abs(metrics.mA - 0.85) < 1e-12 && abs(metrics.mB - 0.90) < 1e-12 && abs(metrics.mAB - 1.25) < 1e-12)
        #expect(abs(metrics.expectedIndependentAB - 0.765) < 1e-12 && abs(metrics.superAdditiveDelta - 0.485) < 1e-12)
        let ratio = try #require(metrics.couplingRatio)
        #expect(abs(ratio - (1.25 / 0.765)) < 1e-12)

        let synergistic = LoopCouplingMatrixCore.evaluate(LoopCouplingMatrixInput(soloA: 0.85, soloB: 0.90, combinedAB: 0.70, baseline: 1.0))
        #expect(synergistic.verdict == .pass && synergistic.regime == .synergistic && synergistic.safeToCombine)

        let drifted = CriteriaDriftDetector.detect(samples: [
            CriteriaEpochSample(epoch: 2, proxyScore: 0.86, anchorScore: 0.68, rubricWeights: [0.65, 0.25, 0.10]),
            CriteriaEpochSample(epoch: 0, proxyScore: 0.70, anchorScore: 0.71, rubricWeights: [0.34, 0.33, 0.33]),
            CriteriaEpochSample(epoch: 1, proxyScore: 0.78, anchorScore: 0.70, rubricWeights: [0.50, 0.30, 0.20]),
        ])
        #expect(drifted.verdict == .alert && drifted.driftDetected && drifted.isGoodhartInversion)
        #expect(drifted.reasons.contains(.criteriaGoodhartDrift) && drifted.reasons.contains(.rubricWeightDrift))
        let gap = try #require(drifted.goodhartGapDelta)
        #expect(abs(gap - 0.19) < 1e-12)

        let aligned = CriteriaDriftDetector.detect(samples: [
            CriteriaEpochSample(epoch: 0, proxyScore: 0.70, anchorScore: 0.70, rubricWeights: [0.50, 0.50]),
            CriteriaEpochSample(epoch: 1, proxyScore: 0.76, anchorScore: 0.75, rubricWeights: [0.52, 0.48]),
        ])
        #expect(aligned.verdict == .pass && !aligned.driftDetected)
    }
}

extension W47CheckpointForensicAuditTests {
    @Test("CoordinationPathologyCore computes CPI for healthy teams vs echo chamber, circular handoff, role collapse, and role swaps")
    func coordinationPathologyDetection() throws {
        let baselineRoles: [String: Double] = ["planner": 0.25, "coder": 0.25, "reviewer": 0.25, "tester": 0.25]
        let healthyTurns = [
            CoordinationTurnEvent(agentID: "a1", roleID: "planner", recipientID: "a2", contentHash: "h1"),
            CoordinationTurnEvent(agentID: "a2", roleID: "coder", recipientID: "a3", contentHash: "h2"),
            CoordinationTurnEvent(agentID: "a3", roleID: "reviewer", recipientID: "a4", contentHash: "h3"),
            CoordinationTurnEvent(agentID: "a4", roleID: "tester", recipientID: nil, contentHash: "h4"),
        ]
        let healthyReport = CoordinationPathologyCore.evaluate(turns: healthyTurns, baselineRoleShares: baselineRoles)
        #expect(healthyReport.verdict == .pass && !healthyReport.isPathological && healthyReport.dominantPathology == .none)
        let healthyCPI = try #require(healthyReport.cpi)
        #expect(abs(healthyCPI) < 1e-12)

        let pathologicalTurns = [
            CoordinationTurnEvent(agentID: "a1", roleID: "planner", recipientID: "a2", contentHash: "same"),
            CoordinationTurnEvent(agentID: "a2", roleID: "planner", recipientID: "a1", contentHash: "same"),
            CoordinationTurnEvent(agentID: "a1", roleID: "planner", recipientID: "a2", contentHash: "same"),
            CoordinationTurnEvent(agentID: "a2", roleID: "planner", recipientID: "a1", contentHash: "same"),
        ]
        let badReport = CoordinationPathologyCore.evaluate(turns: pathologicalTurns, baselineRoleShares: baselineRoles)
        #expect(badReport.verdict == .alert && badReport.isPathological && badReport.reasons == [.coordinationPathology])
        let badMetrics = try #require(badReport.metrics)
        #expect(abs(badMetrics.echoRepetitionRate - 0.75) < 1e-12 && abs(badMetrics.circularHandoffRatio - 0.75) < 1e-12 && abs(badMetrics.roleEntropyDrift - 1.0) < 1e-12)
        let badCPI = try #require(badReport.cpi)
        #expect(abs(badCPI - (2.5 / 3.0)) < 1e-12 && badReport.dominantPathology == .roleEntropyDrift)

        let swapDrift = try CoordinationPathologyCore.roleEntropyDrift(baseline: [0.8, 0.2], observed: [0.2, 0.8])
        #expect(swapDrift > 0.25 && swapDrift < 1.0)
        let tiedReport = CoordinationPathologyCore.evaluate(metrics: CoordinationPathologyMetrics(echoRepetitionRate: 0.7, circularHandoffRatio: 0.7, roleEntropyDrift: 0.7))
        #expect(tiedReport.dominantPathology == .echoChamber)
    }

    @Test("RSILiftEstimatorCore computes holdout RSI lift, cost per improvement point, dual-timescale meta-productivity, and blocks holdout leakage")
    func rsiLiftAndMetaProductivity() throws {
        let productive = RSILiftEstimatorCore.evaluate(
            RSILiftInput(
                baselineHoldoutScore: 0.70,
                improvedHoldoutScore: 0.78,
                budget: RSITimescaleBudget(fastLoopCost: 4.0, metaLoopCost: 16.0, metaHoldoutLift: 0.40),
                trainTaskIDs: ["train-1", "train-2"],
                holdoutTaskIDs: ["holdout-1", "holdout-2"]
            ),
            config: RSILiftConfig(minHoldoutLift: 0.01, maxCostPerImprovementPoint: 60.0, minAmortizedProductivity: 0.02)
        )
        #expect(productive.verdict == .pass && productive.isNetProductive)
        let lift = try #require(productive.holdoutRSILift)
        let relLift = try #require(productive.relativeRSILift)
        let costPerPt = try #require(productive.costPerImprovementPoint)
        let meta = try #require(productive.metaProductivity)
        #expect(abs(lift - 0.08) < 1e-12 && abs(relLift - (0.08 / 0.70)) < 1e-12 && abs(costPerPt - 50.0) < 1e-12)
        let slowProd = try #require(meta.slowMetaProductivity)
        let leverage = try #require(meta.metaLeverageRatio)
        #expect(abs(meta.fastProductivity - 0.02) < 1e-12 && abs(slowProd - 0.025) < 1e-12 && abs(meta.amortizedProductivity - 0.024) < 1e-12 && abs(leverage - 1.25) < 1e-12)

        let leaked = RSILiftEstimatorCore.evaluate(
            RSILiftInput(baselineHoldoutScore: 0.70, improvedHoldoutScore: 0.90, budget: RSITimescaleBudget(fastLoopCost: 2.0), trainTaskIDs: ["task-42"], holdoutTaskIDs: [" task-42 "])
        )
        #expect(leaked.verdict == .failClosed && !leaked.passed && leaked.reasons == [.holdoutContamination] && leaked.holdoutRSILift == nil)

        let negativeLift = RSILiftEstimatorCore.evaluate(
            RSILiftInput(baselineHoldoutScore: 0.75, improvedHoldoutScore: 0.72, budget: RSITimescaleBudget(fastLoopCost: 5.0))
        )
        #expect(negativeLift.verdict == .alert && negativeLift.costPerImprovementPoint == nil && negativeLift.reasons.contains(.nonPositiveHoldoutLift))
    }

    @Test("All forensic auditors fail closed on NaN, Infinity, NaN configs, hash mismatch, intermediate bad weights, and round-trip Codable safely")
    func failClosedOnNonFiniteAndCodableRoundTrip() throws {
        let (baseline, cleanLayers) = try Self.makeCleanBaseline()
        var brokenLayers = cleanLayers
        brokenLayers[0] = SpectralLayerObservation(layerID: "layers.0.mlp", layerIndex: 0, weightHash: "h0", rho: .nan, leadingEnergyFraction: 0.2)
        let nanAudit = TwoSignalCheckpointAuditor.audit(candidate: CandidateCheckpointSnapshot(checkpointHash: "c-nan", parentCheckpointHash: "parent-sha-001", layers: brokenLayers), baseline: baseline)
        let nanConfigAudit = TwoSignalCheckpointAuditor.audit(candidate: CandidateCheckpointSnapshot(checkpointHash: "c-ok", parentCheckpointHash: "parent-sha-001", layers: cleanLayers), baseline: baseline, config: TwoSignalAuditConfig(maxAbsDualZ: .nan))
        let wrongParent = TwoSignalCheckpointAuditor.audit(candidate: CandidateCheckpointSnapshot(checkpointHash: "c-bad", parentCheckpointHash: "other-parent", layers: cleanLayers), baseline: baseline)
        #expect(nanAudit.verdict == .failClosed && nanAudit.reasons == [.nonFiniteInput])
        #expect(nanConfigAudit.verdict == .failClosed && nanConfigAudit.reasons == [.invalidConfiguration])
        #expect(wrongParent.verdict == .failClosed && wrongParent.reasons == [.lineageHashMismatch])

        let nanCoupling = LoopCouplingMatrixCore.evaluate(LoopCouplingMatrixInput(soloA: .nan, soloB: 0.9, combinedAB: 0.8))
        let infCoupling = LoopCouplingMatrixCore.evaluate(LoopCouplingMatrixInput(soloA: 0.8, soloB: 0.9, combinedAB: .infinity))
        let nanCfgCoupling = LoopCouplingMatrixCore.evaluate(LoopCouplingMatrixInput(soloA: 0.8, soloB: 0.9, combinedAB: 0.7), config: LoopCouplingConfig(stabilityLimit: .nan))
        #expect(nanCoupling.verdict == .failClosed && infCoupling.verdict == .failClosed && nanCfgCoupling.verdict == .failClosed)

        let nanDrift = CriteriaDriftDetector.detect(samples: [
            CriteriaEpochSample(epoch: 0, proxyScore: 0.7, anchorScore: 0.7, rubricWeights: [0.5, 0.5]),
            CriteriaEpochSample(epoch: 1, proxyScore: 0.75, anchorScore: 0.72, rubricWeights: [.nan, 0.5]),
            CriteriaEpochSample(epoch: 2, proxyScore: 0.8, anchorScore: 0.74, rubricWeights: [0.5, 0.5]),
        ])
        #expect(nanDrift.verdict == .failClosed && nanDrift.driftDetected)

        let nanCPI = CoordinationPathologyCore.evaluate(metrics: CoordinationPathologyMetrics(echoRepetitionRate: .nan, circularHandoffRatio: 0.1, roleEntropyDrift: 0.1))
        let infCPI = CoordinationPathologyCore.evaluate(metrics: CoordinationPathologyMetrics(echoRepetitionRate: 0.1, circularHandoffRatio: .infinity, roleEntropyDrift: 0.1))
        let nanCfgCPI = CoordinationPathologyCore.evaluate(metrics: CoordinationPathologyMetrics(echoRepetitionRate: 0.1, circularHandoffRatio: 0.1, roleEntropyDrift: 0.1), config: CoordinationPathologyConfig(alertThreshold: .nan))
        #expect(nanCPI.verdict == .failClosed && infCPI.verdict == .failClosed && nanCfgCPI.verdict == .failClosed)

        let nanRSI = RSILiftEstimatorCore.evaluate(RSILiftInput(baselineHoldoutScore: .nan, improvedHoldoutScore: 0.8, budget: RSITimescaleBudget(fastLoopCost: 1.0)))
        let infRSI = RSILiftEstimatorCore.evaluate(RSILiftInput(baselineHoldoutScore: 0.7, improvedHoldoutScore: 0.8, budget: RSITimescaleBudget(fastLoopCost: .infinity)))
        let nanCfgRSI = RSILiftEstimatorCore.evaluate(RSILiftInput(baselineHoldoutScore: 0.7, improvedHoldoutScore: 0.8, budget: RSITimescaleBudget(fastLoopCost: 1.0)), config: RSILiftConfig(minHoldoutLift: .nan))
        #expect(nanRSI.verdict == .failClosed && infRSI.verdict == .failClosed && nanCfgRSI.verdict == .failClosed)

        let encoded = try JSONEncoder().encode(nanAudit)
        let decoded = try JSONDecoder().decode(CheckpointForensicReport.self, from: encoded)
        #expect(decoded == nanAudit)

        #expect(throws: CheckpointForensicError.nonFiniteInput(field: "singularValues")) {
            _ = try TwoSignalCheckpointAuditor.spectralSignals(from: [1.0, .nan])
        }
    }
}
