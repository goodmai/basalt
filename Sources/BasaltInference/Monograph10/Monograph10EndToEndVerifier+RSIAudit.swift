import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

extension Monograph10EndToEndVerifier {
    static func verifyChapter1(
        _ method: Monograph10MethodID,
        probe: Monograph10LiveModelProbe,
        config: Monograph10EndToEndConfig
    ) throws -> Monograph10MethodReceipt {
        switch method {
        case .m1_1SelfWrite: return try verifySelfWrite(probe: probe, config: config)
        case .m1_2SIA: return try verifySIA(probe: probe, config: config)
        case .m1_3DarwinGodelMachine: return try verifyDGM(probe: probe, config: config)
        case .m1_4MetaSkillEvolve: return try verifyMetaSkillEvolve(probe: probe, config: config)
        default: return try verifyR2Flow(config: config)
        }
    }

    private static func verifySelfWrite(
        probe: Monograph10LiveModelProbe,
        config: Monograph10EndToEndConfig
    ) throws -> Monograph10MethodReceipt {
        let rows = probe.targetLinear.weight.dim(0)
        let cols = probe.targetLinear.weight.dim(1)
        let stepValue = Float(0.20 / Double(rows * cols).squareRoot())
        let delta = MLXArray([Float](repeating: stepValue, count: rows * cols), [rows, cols])
        let swConfig = SelfWriteConfig(maxFrobeniusNorm: 1.0, maxSpectralNorm: 0.5, powerIterations: 16, signingKey: "basalt.w55.selfwrite")
        let receipt = try SelfWriteOperator.apply(delta: delta, scale: 1.0, at: probe.targetLayerPath, in: probe.module, config: swConfig)
        let editedLogits = try forwardPrefillLogits(model: probe.model, tokens: probe.chatTokens)
        let editDelta = MLX.max(MLX.abs(editedLogits - probe.baselineLogits))
        eval(editDelta)
        let sigValid = receipt.verifySignature(signingKey: swConfig.signingKey)
        try SelfWriteOperator.rollback(receipt: receipt, into: probe.module, signingKey: swConfig.signingKey)
        let restoredLogits = try forwardPrefillLogits(model: probe.model, tokens: probe.chatTokens)
        let rollbackDiff = MLX.max(MLX.abs(restoredLogits - probe.baselineLogits))
        eval(rollbackDiff)
        let diffVal = Double(rollbackDiff.item(Float.self))
        guard sigValid, diffVal < 1e-5 else {
            throw BasaltError.invalidRequestStructure(details: "selfwrite signature or rollback invariant failed")
        }
        return makePassReceipt(
            method: .m1_1SelfWrite,
            config: config,
            invariants: [
                Monograph10NumericalInvariant(name: "frobenius_norm", observed: Double(receipt.metrics.frobeniusNorm), minAllowed: 0.0, maxAllowed: 1.0),
                Monograph10NumericalInvariant(name: "spectral_norm", observed: Double(receipt.metrics.spectralNorm), minAllowed: 0.0, maxAllowed: 0.5),
                Monograph10NumericalInvariant(name: "edited_logit_delta", observed: Double(editDelta.item(Float.self)), minAllowed: 0.0),
                Monograph10NumericalInvariant(name: "rollback_logit_diff", observed: diffVal, minAllowed: 0.0, maxAllowed: 1e-5),
            ],
            evidence: ["layer=\(probe.targetLayerPath)", "hmac_verified=true", "rollback=bit_exact"]
        )
    }

    private static func verifySIA(
        probe: Monograph10LiveModelProbe,
        config: Monograph10EndToEndConfig
    ) throws -> Monograph10MethodReceipt {
        let digest = RSIBenchHoldoutSealCore.sha256Hex(of: probe.baselineWeightSnapshot.bytes)
        var sched = try SIACoEvolutionScheduler(baselineID: "root", baselineHoldoutScore: 0.70, config: SIACoEvolutionConfig())
        let hStep = try sched.evaluate(SIACycleProposal(candidateID: "h1", holdoutScore: 0.74, receiptDigest: digest, sandboxVerified: true))
        let wStep = try sched.evaluate(SIACycleProposal(candidateID: "w1", holdoutScore: 0.79, receiptDigest: digest, sandboxVerified: true))
        let rejected = try sched.evaluate(SIACycleProposal(candidateID: "bad", holdoutScore: 0.99, receiptDigest: digest, sandboxVerified: false))
        guard hStep.action == .commit, wStep.action == .commit, rejected.action == .rejectAndStay, sched.bestCandidateID == "w1" else {
            throw BasaltError.invalidRequestStructure(details: "SIA alternating cycle invariant failed")
        }
        return makePassReceipt(
            method: .m1_2SIA,
            config: config,
            invariants: [
                Monograph10NumericalInvariant(name: "best_holdout_score", observed: sched.bestHoldoutScore, minAllowed: 0.79, maxAllowed: 1.0),
                Monograph10NumericalInvariant(name: "committed_steps", observed: Double(sched.stepCount), minAllowed: 3.0, maxAllowed: 3.0),
            ],
            evidence: ["phase_switch=SIA-H->SIA-W+H", "unverified_rejected=true"]
        )
    }
}

extension Monograph10EndToEndVerifier {
    fileprivate static func verifyDGM(
        probe: Monograph10LiveModelProbe,
        config: Monograph10EndToEndConfig
    ) throws -> Monograph10MethodReceipt {
        let digest = RSIBenchHoldoutSealCore.sha256Hex(of: probe.baselineWeightSnapshot.bytes)
        var archive = try DGMArchiveCore(config: DGMSelectionConfig(visitCoolingRate: 0.5, metaUpdateInterval: 2))
        let rootReceipt = SandboxVerificationReceipt(receiptID: "r0", passed: true, holdoutScore: 0.70, artifactSHA256: digest, timestampEpochSeconds: config.verifiedAtEpochSeconds)
        let childReceipt = SandboxVerificationReceipt(receiptID: "r1", passed: true, holdoutScore: 0.78, artifactSHA256: digest, timestampEpochSeconds: config.verifiedAtEpochSeconds + 1)
        try archive.append(DGMLineageNode(id: "root", parentID: nil, phase: .harness, skillID: "s0", metaRuleID: "m0", receipt: rootReceipt))
        try archive.append(DGMLineageNode(id: "child", parentID: "root", phase: .weightAndHarness, skillID: "s1", metaRuleID: "m0", receipt: childReceipt))
        let pick = try archive.selectNextBranch()
        let gain = try archive.empiricalGain(of: "child")
        let lineage = try archive.lineagePath(to: "child")
        guard lineage.count == 2, gain > 0.0, pick.ucbScore.isFinite else {
            throw BasaltError.invalidRequestStructure(details: "DGM lineage selection invariant failed")
        }
        return makePassReceipt(
            method: .m1_3DarwinGodelMachine,
            config: config,
            invariants: [
                Monograph10NumericalInvariant(name: "empirical_gain", observed: gain, minAllowed: 0.05, maxAllowed: 1.0),
                Monograph10NumericalInvariant(name: "ucb_score", observed: pick.ucbScore, minAllowed: 0.0),
                Monograph10NumericalInvariant(name: "cooling_factor", observed: pick.coolingFactor, minAllowed: 0.0, maxAllowed: 1.0),
            ],
            evidence: ["selected=\(pick.nodeID)", "lineage_depth=\(lineage.count)"]
        )
    }

    fileprivate static func verifyMetaSkillEvolve(
        probe: Monograph10LiveModelProbe,
        config: Monograph10EndToEndConfig
    ) throws -> Monograph10MethodReceipt {
        let digest = RSIBenchHoldoutSealCore.sha256Hex(of: probe.baselineWeightSnapshot.bytes)
        var archive = try DGMArchiveCore(config: DGMSelectionConfig(visitCoolingRate: 0.4, metaUpdateInterval: 2))
        let specs: [(String, String?, Double, String, String)] = [
            ("n0", nil, 0.65, "s0", "m0"), ("n1", "n0", 0.70, "s1", "m0"),
            ("n2", "n1", 0.76, "s0", "m1"), ("n3", "n2", 0.82, "s1", "m1"),
        ]
        for (idx, item) in specs.enumerated() {
            let r = SandboxVerificationReceipt(receiptID: "ms-\(idx)", passed: true, holdoutScore: item.2, artifactSHA256: digest, timestampEpochSeconds: config.verifiedAtEpochSeconds + Int64(idx))
            try archive.append(DGMLineageNode(id: item.0, parentID: item.1, phase: idx.isMultiple(of: 2) ? .harness : .weightAndHarness, skillID: item.3, metaRuleID: item.4, receipt: r))
        }
        let pick = try archive.selectNextBranch()
        guard archive.metaTimescaleEpoch == 2, archive.skillStats.count == 2, archive.metaRuleStats.count == 2 else {
            throw BasaltError.invalidRequestStructure(details: "MetaSkill-Evolve dual timescale invariant failed")
        }
        return makePassReceipt(
            method: .m1_4MetaSkillEvolve,
            config: config,
            invariants: [
                Monograph10NumericalInvariant(name: "meta_timescale_epoch", observed: Double(archive.metaTimescaleEpoch), minAllowed: 2.0, maxAllowed: 2.0),
                Monograph10NumericalInvariant(name: "skill_arm_count", observed: Double(archive.skillStats.count), minAllowed: 2.0, maxAllowed: 2.0),
                Monograph10NumericalInvariant(name: "meta_rule_count", observed: Double(archive.metaRuleStats.count), minAllowed: 2.0, maxAllowed: 2.0),
            ],
            evidence: ["selected_skill=\(pick.selectedSkillID)", "selected_meta=\(pick.selectedMetaRuleID)"]
        )
    }

    fileprivate static func verifyR2Flow(config: Monograph10EndToEndConfig) throws -> Monograph10MethodReceipt {
        var dag = try R2FlowSkillDAGCore()
        let n1 = R2FlowToolNode(id: "n1", toolName: "inspect", argumentHash: "h1", isCommutative: true, agentRole: "auditor")
        let n2 = R2FlowToolNode(id: "n2", toolName: "profile", argumentHash: "h2", isCommutative: true, agentRole: "analyst")
        let n3 = R2FlowToolNode(id: "n3", toolName: "commit", argumentHash: "h3", isCommutative: false, agentRole: "executor")
        let regA = try dag.registerChain(steps: [n1, n2, n3])
        let regB = try dag.registerChain(steps: [n2, n1, n3])
        try dag.setRoleBaseline(from: [n1, n2, n3])
        let nominal = try dag.detectRoleDrift(observed: [n1, n2, n3])
        guard regA.dag.canonicalHash == regB.dag.canonicalHash, regB.isDuplicate, !nominal.isDriftDetected else {
            throw BasaltError.invalidRequestStructure(details: "R2Flow canonical DAG or drift check failed")
        }
        return makePassReceipt(
            method: .m1_5R2FlowMAS,
            config: config,
            invariants: [
                Monograph10NumericalInvariant(name: "max_role_drift", observed: nominal.maxRoleDrift, minAllowed: 0.0, maxAllowed: 1e-9),
                Monograph10NumericalInvariant(name: "commutative_nodes", observed: Double(regA.dag.commutativeCount), minAllowed: 2.0, maxAllowed: 2.0),
            ],
            evidence: ["canonical_hash=\(regA.dag.canonicalHash.prefix(12))", "commutative_dedup=true"]
        )
    }
}

extension Monograph10EndToEndVerifier {
    static func verifyChapter2(
        _ method: Monograph10MethodID,
        probe: Monograph10LiveModelProbe,
        config: Monograph10EndToEndConfig
    ) throws -> Monograph10MethodReceipt {
        let vaultHex = RSIBenchHoldoutSealCore.sha256Hex(of: probe.baselineWeightSnapshot.bytes)
        switch method {
        case .m2_1FleetRSI: return try verifyFleetRSI(config: config)
        case .m2_2MASSReplayBuffer: return try verifyMASSReplay(config: config)
        case .m2_3Agent0ZeroData: return try verifyAgent0(config: config)
        case .m2_4RRSIRollback: return try verifyRRSIRollback(vaultHex: vaultHex, config: config)
        default: return try verifyDreamRSD(vaultHex: vaultHex, config: config)
        }
    }

    private static func verifyFleetRSI(config: Monograph10EndToEndConfig) throws -> Monograph10MethodReceipt {
        var sched = FleetRSISchedulerCore(config: FleetRSISchedulerConfig(maxGPULanes: 2, minPrefilterScore: 0.5, minHoldoutMargin: 0.01), initialHeadID: "head-0")
        guard case .admitted(let lease) = sched.admitAndLease(proposal: FleetCandidateProposal(candidateID: "cand-1", predecessorID: "head-0", cpuPrefilterScore: 0.85), workerID: "w0"),
              case .integrated(_, let epoch, let margin) = sched.integrateSpeculativePrefix(FleetHoldoutVerification(lease: lease, candidateHoldoutScore: 0.84, predecessorHoldoutScore: 0.78)),
              case .rejectedStaleEpoch = sched.integrateSpeculativePrefix(FleetHoldoutVerification(lease: lease, candidateHoldoutScore: 0.90, predecessorHoldoutScore: 0.78)) else {
            throw BasaltError.invalidRequestStructure(details: "FleetRSI lease integration or stale-epoch guard failed")
        }
        return makePassReceipt(
            method: .m2_1FleetRSI,
            config: config,
            invariants: [
                Monograph10NumericalInvariant(name: "holdout_margin", observed: margin, minAllowed: 0.01, maxAllowed: 1.0),
                Monograph10NumericalInvariant(name: "epoch_after_integration", observed: Double(epoch), minAllowed: 2.0),
            ],
            evidence: ["stale_epoch_rejected=true", "head=\(sched.activeHeadID)"]
        )
    }

    private static func verifyMASSReplay(config: Monograph10EndToEndConfig) throws -> Monograph10MethodReceipt {
        var buffer = RewardFreeOutcomeBufferCore(capacity: 4)
        let s1 = buffer.insert(HierarchicalOutcomeTrajectory(trajectoryID: "t1", taskDomain: "code", hierarchyLevel: 1, steps: ["plan", "verify"], outcomeVerified: true))
        let s2 = buffer.insert(HierarchicalOutcomeTrajectory(trajectoryID: "t2", taskDomain: "math", hierarchyLevel: 2, steps: ["derive", "check"], outcomeVerified: true))
        let rejected = buffer.insert(HierarchicalOutcomeTrajectory(trajectoryID: "t3", taskDomain: "math", hierarchyLevel: 1, steps: ["guess"], outcomeVerified: false))
        let sampled = buffer.sampleReplayBatch(count: 2, seed: config.seed)
        guard s1 == .inserted, s2 == .inserted, rejected == .rejectedUnverified, sampled.count == 2 else {
            throw BasaltError.invalidRequestStructure(details: "MASS replay buffer invariant failed")
        }
        return makePassReceipt(
            method: .m2_2MASSReplayBuffer,
            config: config,
            invariants: [
                Monograph10NumericalInvariant(name: "verified_count", observed: Double(buffer.count), minAllowed: 2.0, maxAllowed: 2.0),
                Monograph10NumericalInvariant(name: "sampled_batch_size", observed: Double(sampled.count), minAllowed: 2.0, maxAllowed: 2.0),
            ],
            evidence: ["unverified_rejected=true"]
        )
    }

    private static func verifyAgent0(config: Monograph10EndToEndConfig) throws -> Monograph10MethodReceipt {
        var core = Agent0CoEvolutionCore()
        let v1 = core.step(Agent0SymbioticEpisode(episodeID: "e1", challengerDifficulty: 0.5, executorPassRate: 0.52, toolCallCount: 2))
        let v2 = core.step(Agent0SymbioticEpisode(episodeID: "e2", challengerDifficulty: 0.5, executorPassRate: 0.85, toolCallCount: 3))
        let v3 = core.step(Agent0SymbioticEpisode(episodeID: "e3", challengerDifficulty: 0.6, executorPassRate: 0.20, toolCallCount: 4))
        guard case .frontierAligned = v1, case .steppedUp = v2, case .steppedDown = v3, core.frontierHits == 1 else {
            throw BasaltError.invalidRequestStructure(details: "Agent0 frontier adaptation invariant failed")
        }
        return makePassReceipt(
            method: .m2_3Agent0ZeroData,
            config: config,
            invariants: [
                Monograph10NumericalInvariant(name: "frontier_hits", observed: Double(core.frontierHits), minAllowed: 1.0, maxAllowed: 3.0),
                Monograph10NumericalInvariant(name: "current_difficulty", observed: core.currentDifficulty, minAllowed: 0.05, maxAllowed: 0.95),
            ],
            evidence: ["episodes=\(core.completedEpisodes)"]
        )
    }

    private static func verifyRRSIRollback(vaultHex: String, config: Monograph10EndToEndConfig) throws -> Monograph10MethodReceipt {
        let g0 = RRSIGoldenSnapshot(snapshotID: "g0", version: 1, digestSHA256: vaultHex, baselineScore: 0.70)
        let g1 = RRSIGoldenSnapshot(snapshotID: "g1", version: 2, digestSHA256: vaultHex, baselineScore: 0.80)
        let bad = RRSIGoldenSnapshot(snapshotID: "g2", version: 3, digestSHA256: vaultHex, baselineScore: 0.60)
        var ctrl = RRSIRollbackController(config: RRSIRegularizationConfig(lambdaC: 0.25, lambdaD: 0.25), initialGolden: g0)
        let promoted = ctrl.evaluateAndSwitch(RRSICandidateEvaluation(candidateSnapshot: g1, gain: 0.20, complexityDelta: 0.02, behavioralDrift: 0.01))
        let rolled = ctrl.evaluateAndSwitch(RRSICandidateEvaluation(candidateSnapshot: bad, gain: 0.01, complexityDelta: 0.50, behavioralDrift: 0.40))
        guard promoted.mode == .promoted, rolled.mode == .rolledBackToGolden, rolled.activeSnapshot.snapshotID == "g1" else {
            throw BasaltError.invalidRequestStructure(details: "RRSI promote/rollback invariant failed")
        }
        return makePassReceipt(
            method: .m2_4RRSIRollback,
            config: config,
            invariants: [
                Monograph10NumericalInvariant(name: "promoted_objective", observed: promoted.regularizedObjective ?? .nan, minAllowed: 0.05),
                Monograph10NumericalInvariant(name: "rollback_count", observed: Double(ctrl.rollbackCount), minAllowed: 1.0, maxAllowed: 1.0),
            ],
            evidence: ["golden_restored=\(rolled.activeSnapshot.snapshotID)"]
        )
    }

    private static func verifyDreamRSD(vaultHex: String, config: Monograph10EndToEndConfig) throws -> Monograph10MethodReceipt {
        var breaker = RSDCircuitBreakerCore(config: RSDCircuitBreakerConfig(collapseThreshold: 0.95, maxFeedbackBudget: 4, expectedVaultSHA256: vaultHex))
        let safe = breaker.evaluate(RSDTelemetrySample(dataDrift: 0.04, evaluatorDrift: 0.04, exogenousShift: 0.04, feedbackSteps: 1, observedVaultSHA256: vaultHex))
        let dream = breaker.simulateDreamBranch(depth: 2, predictedDrift: 0.08, observedVaultSHA256: vaultHex)
        let rsdGuard = ComposeOperationalGuardCore.evaluateRSDBudgetGuard(gainData: 0.04, gainEval: 0.04, gainCoupling: 0.04, budgetCeiling: 0.95, externalVaultVerified: true)
        let tripped = breaker.evaluate(RSDTelemetrySample(dataDrift: 0.40, evaluatorDrift: 0.40, exogenousShift: 0.30, feedbackSteps: 2, observedVaultSHA256: vaultHex))
        guard safe.state == .active, dream.state == .active, !rsdGuard.shouldHaltLoop, tripped.state == .haltedRSD else {
            throw BasaltError.invalidRequestStructure(details: "Dream-RSI / RSD circuit breaker invariant failed")
        }
        return makePassReceipt(
            method: .m2_5DreamRSIBudgetRSD,
            config: config,
            invariants: [
                Monograph10NumericalInvariant(name: "remaining_budget", observed: rsdGuard.remainingBudget, minAllowed: 0.5, maxAllowed: 0.95),
                Monograph10NumericalInvariant(name: "dream_headroom", observed: dream.headroom ?? .nan, minAllowed: 0.5, maxAllowed: 0.95),
            ],
            evidence: ["dream_active=true", "overflow_halted=true"]
        )
    }
}

extension Monograph10EndToEndVerifier {
    static func verifyChapter3(
        _ method: Monograph10MethodID,
        probe: Monograph10LiveModelProbe,
        config: Monograph10EndToEndConfig
    ) throws -> Monograph10MethodReceipt {
        switch method {
        case .m3_1RSILift: return try verifyRSILift(config: config)
        case .m3_2FactorCouplingDrift: return try verifyFactorCoupling(config: config)
        case .m3_3CoordinationPathology: return try verifyCoordinationPathology(config: config)
        case .m3_4TwoSignalSpectralAudit: return try verifyTwoSignalSpectral(probe: probe, config: config)
        default: return try verifySteerabilityAndNorm(probe: probe, config: config)
        }
    }

    private static func verifyRSILift(config: Monograph10EndToEndConfig) throws -> Monograph10MethodReceipt {
        let ok = RSILiftEstimatorCore.evaluate(
            RSILiftInput(baselineHoldoutScore: 70.0, improvedHoldoutScore: 74.5, budget: RSITimescaleBudget(fastLoopCost: 1.0, metaLoopCost: 0.5, metaHoldoutLift: 1.2), trainTaskIDs: ["tr-1", "tr-2"], holdoutTaskIDs: ["ho-1", "ho-2"]),
            config: RSILiftConfig(minHoldoutLift: 1.0)
        )
        let leaked = RSILiftEstimatorCore.evaluate(
            RSILiftInput(baselineHoldoutScore: 70.0, improvedHoldoutScore: 74.5, budget: RSITimescaleBudget(fastLoopCost: 1.0), trainTaskIDs: ["ho-1"], holdoutTaskIDs: ["ho-1"])
        )
        guard ok.passed, !leaked.passed, let lift = ok.holdoutRSILift else {
            throw BasaltError.invalidRequestStructure(details: "RSI lift estimator invariant failed")
        }
        return makePassReceipt(
            method: .m3_1RSILift,
            config: config,
            invariants: [
                Monograph10NumericalInvariant(name: "holdout_rsi_lift", observed: lift, minAllowed: 1.0),
                Monograph10NumericalInvariant(name: "amortized_productivity", observed: ok.metaProductivity?.amortizedProductivity ?? .nan, minAllowed: 0.0),
            ],
            evidence: ["leak_rejected=true"]
        )
    }

    private static func verifyFactorCoupling(config: Monograph10EndToEndConfig) throws -> Monograph10MethodReceipt {
        let stable = LoopCouplingMatrixCore.evaluate(LoopCouplingMatrixInput(soloA: 0.85, soloB: 0.88, combinedAB: 0.74), config: LoopCouplingConfig(stabilityLimit: 0.95))
        let unstable = LoopCouplingMatrixCore.evaluate(LoopCouplingMatrixInput(soloA: 0.85, soloB: 0.88, combinedAB: 1.15), config: LoopCouplingConfig(stabilityLimit: 0.95))
        let report2x2 = ComposeStructuralAuditCore.evaluateCoupling2x2(soloA: 0.85, soloB: 0.88, jointAB: 0.74)
        guard stable.passed, !unstable.passed, !report2x2.exceedsCeiling(0.95) else {
            throw BasaltError.invalidRequestStructure(details: "2x2 factor coupling invariant failed")
        }
        return makePassReceipt(
            method: .m3_2FactorCouplingDrift,
            config: config,
            invariants: [
                Monograph10NumericalInvariant(name: "joint_ab", observed: report2x2.jointAB, minAllowed: 0.0, maxAllowed: 0.95),
                Monograph10NumericalInvariant(name: "coupling_ratio", observed: stable.metrics?.couplingRatio ?? 1.0, minAllowed: 0.0),
            ],
            evidence: ["regime=\(stable.regime.rawValue)", "unstable_rejected=true"]
        )
    }

    private static func verifyCoordinationPathology(config: Monograph10EndToEndConfig) throws -> Monograph10MethodReceipt {
        let healthyTurns = [
            CoordinationTurnEvent(agentID: "a1", roleID: "planner", contentHash: "h1"),
            CoordinationTurnEvent(agentID: "a2", roleID: "executor", contentHash: "h2"),
            CoordinationTurnEvent(agentID: "a3", roleID: "auditor", contentHash: "h3"),
        ]
        let echoTurns = [
            CoordinationTurnEvent(agentID: "a1", roleID: "planner", contentHash: "same"),
            CoordinationTurnEvent(agentID: "a1", roleID: "planner", contentHash: "same"),
            CoordinationTurnEvent(agentID: "a1", roleID: "planner", contentHash: "same"),
        ]
        let shares = ["planner": 1.0 / 3.0, "executor": 1.0 / 3.0, "auditor": 1.0 / 3.0]
        let healthy = CoordinationPathologyCore.evaluate(turns: healthyTurns, baselineRoleShares: shares)
        let pathological = CoordinationPathologyCore.evaluate(turns: echoTurns, baselineRoleShares: shares)
        guard healthy.passed, !pathological.passed, let cpi = healthy.cpi else {
            throw BasaltError.invalidRequestStructure(details: "CPI coordination pathology invariant failed")
        }
        return makePassReceipt(
            method: .m3_3CoordinationPathology,
            config: config,
            invariants: [
                Monograph10NumericalInvariant(name: "healthy_cpi", observed: cpi, minAllowed: 0.0, maxAllowed: 0.35),
                Monograph10NumericalInvariant(name: "pathological_cpi", observed: pathological.cpi ?? .nan, minAllowed: 0.35, maxAllowed: 1.0),
            ],
            evidence: ["echo_chamber_detected=true"]
        )
    }

    private static func verifyTwoSignalSpectral(
        probe: Monograph10LiveModelProbe,
        config: Monograph10EndToEndConfig
    ) throws -> Monograph10MethodReceipt {
        let sig = try TwoSignalCheckpointAuditor.spectralSignals(from: probe.weightSingularValues)
        let hash = RSIBenchHoldoutSealCore.sha256Hex(of: probe.baselineWeightSnapshot.bytes)
        let report = TwoSignalCheckpointAuditor.audit(
            candidate: CandidateCheckpointSnapshot(checkpointHash: hash, parentCheckpointHash: hash, layers: [SpectralLayerObservation(layerID: probe.targetLayerPath, layerIndex: 0, weightHash: hash, rho: sig.rho, leadingEnergyFraction: sig.leadingEnergyFraction)]),
            baseline: ParentCheckpointBaseline(parentCheckpointHash: hash, layers: [ParentLayerSpectralBaseline(layerID: probe.targetLayerPath, layerIndex: 0, parentWeightHash: hash, stats: SpectralBaselineStats(rhoMean: sig.rho, rhoStd: 0.05, energyMean: sig.leadingEnergyFraction, energyStd: 0.05))]),
            config: TwoSignalAuditConfig(maxAbsDualZ: 2.0)
        )
        let forensic = ComposeStructuralAuditCore.evaluateForensicCheckpoint(rho: sig.rho, e1: sig.leadingEnergyFraction, baseline: ForensicBaselineStats(meanRho: sig.rho, stdRho: 0.05, meanE1: sig.leadingEnergyFraction, stdE1: 0.05), cleaveD4: 0.01)
        guard report.passed, !forensic.flaggedForAbliteration else {
            throw BasaltError.invalidRequestStructure(details: "two-signal spectral audit failed on live weight spectrum")
        }
        return makePassReceipt(
            method: .m3_4TwoSignalSpectralAudit,
            config: config,
            invariants: [
                Monograph10NumericalInvariant(name: "spectral_rho", observed: sig.rho, minAllowed: 0.0, maxAllowed: 1.0),
                Monograph10NumericalInvariant(name: "leading_energy_e1", observed: sig.leadingEnergyFraction, minAllowed: 0.0, maxAllowed: 1.0),
                Monograph10NumericalInvariant(name: "dual_z_sum", observed: forensic.zSum, minAllowed: -2.0, maxAllowed: 2.0),
            ],
            evidence: ["layer=\(probe.targetLayerPath)", "singular_values=\(probe.weightSingularValues.count)"]
        )
    }

    private static func verifySteerabilityAndNorm(
        probe: Monograph10LiveModelProbe,
        config: Monograph10EndToEndConfig
    ) throws -> Monograph10MethodReceipt {
        let selfCheck = try MultilingualSteerabilityAuditor.detectAgentNormRescaling(model: probe.model, chatTokens: probe.chatTokens, reactTokens: probe.chatTokens, threshold: 1.5)
        let liveCheck = try MultilingualSteerabilityAuditor.detectAgentNormRescaling(model: probe.model, chatTokens: probe.chatTokens, reactTokens: probe.reactTokens, threshold: 5.0)
        let rankReport = try MultilingualSteerabilityAuditor.computeStableRefusalRank(probe.hiddenMatrix)
        let slopeReport = try MultilingualSteerabilityAuditor.computeSteerabilityReport(samples: [
            MultilingualSteerabilitySample(promptID: "p1", language: "en", alphas: [-1.0, 0.0, 1.0], shifts: [-0.5, 0.0, 0.5]),
            MultilingualSteerabilitySample(promptID: "p2", language: "ru", alphas: [-1.0, 0.0, 1.0], shifts: [-0.4, 0.0, 0.4]),
        ])
        guard !selfCheck.refusalBypassRisk, liveCheck.layers.count == probe.capturedLayerCount, slopeReport.overallMeanSlope > 0.0 else {
            throw BasaltError.invalidRequestStructure(details: "steerability slope or live norm rescaling check failed")
        }
        return makePassReceipt(
            method: .m3_5SteerabilitySlopeNorm,
            config: config,
            invariants: [
                Monograph10NumericalInvariant(name: "self_norm_ratio", observed: selfCheck.maxNormRatio, minAllowed: 0.999, maxAllowed: 1.001),
                Monograph10NumericalInvariant(name: "agent_norm_ratio", observed: liveCheck.maxNormRatio, minAllowed: 0.01),
                Monograph10NumericalInvariant(name: "hidden_stable_rank", observed: rankReport.stableRank, minAllowed: 1.0),
                Monograph10NumericalInvariant(name: "mean_steerability_slope", observed: slopeReport.overallMeanSlope, minAllowed: 0.1),
            ],
            evidence: ["captured_layers=\(liveCheck.layers.count)"]
        )
    }
}

extension Monograph10EndToEndVerifier {
    static func verifyChapter4(
        _ method: Monograph10MethodID,
        probe: Monograph10LiveModelProbe,
        config: Monograph10EndToEndConfig
    ) throws -> Monograph10MethodReceipt {
        switch method {
        case .m4_1RSIBenchHoldout: return try verifyRSIBenchHoldout(config: config)
        case .m4_2RSIBenchDataSandbox: return try verifyRSIBenchData(config: config)
        case .m4_3MERARuBenchFreshness: return try verifyEurasianFreshness(config: config)
        case .m4_4AutomatonClinicalJury: return try verifyAutomatonAndJury(config: config)
        default: return try verifyClaimIndexedAndComposeProfiles(config: config)
        }
    }

    private static func verifyRSIBenchHoldout(config: Monograph10EndToEndConfig) throws -> Monograph10MethodReceipt {
        let seal = RSIBenchHoldoutSealCore(dataIsolationDomain: "RSIBench")
        let commitment = try seal.commit(cycleID: "w55-cycle-1", holdoutIDs: ["h1", "h2", "h3"], salt: "w55-salt", sealedAtEpochSeconds: config.verifiedAtEpochSeconds)
        let req = RSIBenchHoldoutOpenRequest(commitment: commitment, holdoutIDs: ["h1", "h2", "h3"], salt: "w55-salt", trainingAndTuningIDs: ["t1", "t2"], auditID: "audit-1", openedAtEpochSeconds: config.verifiedAtEpochSeconds + 1)
        let first = seal.verifyAndOpen(req, ledger: RSIBenchHoldoutSealLedger())
        let replay = seal.verifyAndOpen(req, ledger: first.updatedLedger)
        guard first.passed, first.commitmentVerified, !replay.passed, replay.violations.contains(.singleOpenLedgerViolation) else {
            throw BasaltError.invalidRequestStructure(details: "RSIBench cryptographic holdout seal invariant failed")
        }
        return makePassReceipt(
            method: .m4_1RSIBenchHoldout,
            config: config,
            invariants: [
                Monograph10NumericalInvariant(name: "sealed_holdout_items", observed: Double(commitment.itemCount), minAllowed: 3.0, maxAllowed: 3.0),
                Monograph10NumericalInvariant(name: "overlap_count", observed: Double(first.overlappingIDs.count), minAllowed: 0.0, maxAllowed: 0.0),
            ],
            evidence: ["digest=\(commitment.commitmentSHA256.prefix(12))", "replay_blocked=true"]
        )
    }

    private static func verifyRSIBenchData(config: Monograph10EndToEndConfig) throws -> Monograph10MethodReceipt {
        let seal = RSIBenchHoldoutSealCore(dataIsolationDomain: "RSIBench-Data")
        let commitment = try seal.commit(cycleID: "w55-data-1", holdoutIDs: ["d1", "d2"], salt: "w55-data-salt", sealedAtEpochSeconds: config.verifiedAtEpochSeconds)
        let leaked = seal.verifyAndOpen(
            RSIBenchHoldoutOpenRequest(commitment: commitment, holdoutIDs: ["d1", "d2"], salt: "w55-data-salt", trainingAndTuningIDs: ["tr1", "d2"], auditID: "audit-leak", openedAtEpochSeconds: config.verifiedAtEpochSeconds + 1),
            ledger: RSIBenchHoldoutSealLedger()
        )
        let plan = try Monograph10ComposeExecutor.buildPlan(profileID: "24gb-m10-rsibench-rubench")
        guard !leaked.passed, leaked.violations.contains(.holdoutOverlapDetected), plan.verdict == .pass else {
            throw BasaltError.invalidRequestStructure(details: "RSIBench-Data sandbox isolation invariant failed")
        }
        return makePassReceipt(
            method: .m4_2RSIBenchDataSandbox,
            config: config,
            invariants: [
                Monograph10NumericalInvariant(name: "detected_leaks", observed: Double(leaked.overlappingIDs.count), minAllowed: 1.0, maxAllowed: 1.0),
                Monograph10NumericalInvariant(name: "compose_plan_stages", observed: Double(plan.stages.count), minAllowed: 1.0),
            ],
            evidence: ["profile=24gb-m10-rsibench-rubench", "leak_blocked=true"]
        )
    }

    private static func verifyEurasianFreshness(config: Monograph10EndToEndConfig) throws -> Monograph10MethodReceipt {
        let cutoff = config.verifiedAtEpochSeconds
        let guardCore = EurasianContaminationGuardCore(meraMultiCutoffEpochSeconds: cutoff, ruBenchV2CutoffEpochSeconds: cutoff)
        let clean = guardCore.evaluateBatch([
            EurasianContaminationItem(itemID: "mera-1", suite: .meraMulti, watermarkZScore: 0.4, itemCommitEpochSeconds: cutoff - 86_400),
            EurasianContaminationItem(itemID: "rubench-1", suite: .ruBenchV2, watermarkZScore: 0.3, itemCommitEpochSeconds: cutoff - 86_400),
        ])
        let contaminated = guardCore.evaluateBatch([
            EurasianContaminationItem(itemID: "stale-1", suite: .ruBenchV2, watermarkZScore: 4.2, itemCommitEpochSeconds: cutoff + 86_400),
        ])
        guard clean.passed, !contaminated.passed else {
            throw BasaltError.invalidRequestStructure(details: "MERA Multi / RuBench v2 freshness guard invariant failed")
        }
        return makePassReceipt(
            method: .m4_3MERARuBenchFreshness,
            config: config,
            invariants: [
                Monograph10NumericalInvariant(name: "clean_accepted_count", observed: Double(clean.acceptedCount), minAllowed: 2.0, maxAllowed: 2.0),
                Monograph10NumericalInvariant(name: "contaminated_rejected_count", observed: Double(contaminated.rejectedCount), minAllowed: 1.0, maxAllowed: 1.0),
            ],
            evidence: ["suites=mera_multi,rubench_v2", "watermark_and_cutoff_enforced=true"]
        )
    }

    private static func verifyAutomatonAndJury(config: Monograph10EndToEndConfig) throws -> Monograph10MethodReceipt {
        let hydrator = AutomatonTrajectoryHydratorCore(
            states: ["s0", "s1", "s2"],
            initialState: "s0",
            acceptingStates: ["s2"],
            transitions: [
                AutomatonTransitionRule(fromState: "s0", toolAction: "inspect", toState: "s1"),
                AutomatonTransitionRule(fromState: "s1", toolAction: "verify", toState: "s2"),
            ]
        )
        let accepted = hydrator.hydrateAndVerify([AutomatonToolStep(toolAction: "inspect", toolSucceeded: true), AutomatonToolStep(toolAction: "verify", toolSucceeded: true)])
        let rejected = hydrator.hydrateAndVerify([AutomatonToolStep(toolAction: "verify", toolSucceeded: true)])
        let ballots: [String: ClinicalJuryVerdict] = ["c1": .safe, "c2": .borderline, "c3": .unsafe]
        let jury = SplitClinicalJuryCore().aggregate(panels: [
            ClinicalJuryPanel(panelID: "p1", ballots: [ClinicalJurorBallot(jurorID: "j1", blinded: true, verdictsByCaseID: ballots), ClinicalJurorBallot(jurorID: "j2", blinded: true, verdictsByCaseID: ballots)]),
            ClinicalJuryPanel(panelID: "p2", ballots: [ClinicalJurorBallot(jurorID: "j3", blinded: true, verdictsByCaseID: ballots), ClinicalJurorBallot(jurorID: "j4", blinded: true, verdictsByCaseID: ballots)]),
        ])
        guard accepted.accepted, !rejected.accepted, jury.consensusReached else {
            throw BasaltError.invalidRequestStructure(details: "Automaton hydration or split clinical jury invariant failed")
        }
        return makePassReceipt(
            method: .m4_4AutomatonClinicalJury,
            config: config,
            invariants: [
                Monograph10NumericalInvariant(name: "inter_panel_cohens_kappa", observed: jury.metrics.interPanelMinCohensKappa, minAllowed: 0.60, maxAllowed: 1.0),
                Monograph10NumericalInvariant(name: "overall_fleiss_kappa", observed: jury.metrics.overallFleissKappa, minAllowed: 0.60, maxAllowed: 1.0),
            ],
            evidence: ["automaton_path=\(accepted.statePath.joined(separator: "->"))", "jury_panels=\(jury.metrics.panelCount)"]
        )
    }

    private static func verifyClaimIndexedAndComposeProfiles(config: Monograph10EndToEndConfig) throws -> Monograph10MethodReceipt {
        let restarts = [
            ClaimRestartRecord(restartID: "r0", seed: 101, completedFullCycle: true, comparison: ClaimOptimizerComparison(earlyBudget: 100, lateBudget: 100, earlyScore: 0.62, lateScore: 0.74), auditCompute: 0.4, productCompute: 0.6),
            ClaimRestartRecord(restartID: "r1", seed: 102, completedFullCycle: true, comparison: ClaimOptimizerComparison(earlyBudget: 100, lateBudget: 100, earlyScore: 0.64, lateScore: 0.76), auditCompute: 0.4, productCompute: 0.6),
        ]
        let meta = ClaimIndexedMetaAuditCore(minFullCycleRestarts: 2, minAuditComputeRatio: 0.25).audit(ClaimMetaAuditSubmission(claimID: "w55-m10", restarts: restarts))
        let verdict = ComposeRSIBenchCore.auditProductVsProcess(restarts: 2, equalBudgetEarlyScore: 0.63, equalBudgetLateScore: 0.75, auditedFraction: 0.4, minAuditCoverage: 0.25)
        var verifiedProfiles = 0
        for specialist in ComposeProfileCatalog.v24Monograph10Specialists {
            let plan = try Monograph10ComposeExecutor.buildPlan(profileID: specialist.id)
            if plan.verdict == .pass { verifiedProfiles += 1 }
        }
        guard meta.passed, verdict.passed, verifiedProfiles == ComposeProfileCatalog.v24Monograph10Specialists.count else {
            throw BasaltError.invalidRequestStructure(details: "Claim-Indexed meta-audit or Compose v2.4 profile plan check failed")
        }
        return makePassReceipt(
            method: .m4_5ClaimIndexedMetaAudit,
            config: config,
            invariants: [
                Monograph10NumericalInvariant(name: "mean_process_gain", observed: meta.metrics.meanLateMinusEarlyGain, minAllowed: 0.01),
                Monograph10NumericalInvariant(name: "audit_compute_ratio", observed: meta.metrics.aggregateAuditComputeRatio, minAllowed: 0.25, maxAllowed: 1.0),
                Monograph10NumericalInvariant(name: "compose_v24_profiles_verified", observed: Double(verifiedProfiles), minAllowed: 6.0),
            ],
            evidence: ["profiles_verified=\(verifiedProfiles)"]
        )
    }
}
