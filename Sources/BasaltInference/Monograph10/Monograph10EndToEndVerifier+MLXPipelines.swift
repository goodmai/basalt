import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

extension Monograph10EndToEndVerifier {
    static func verifyChapter5(
        _ method: Monograph10MethodID,
        probe: Monograph10LiveModelProbe,
        config: Monograph10EndToEndConfig
    ) throws -> Monograph10MethodReceipt {
        switch method {
        case .m5_1SAESteering: return try verifySAESteering(probe: probe, config: config)
        case .m5_2StepwiseSSAE: return try verifyStepwiseSSAE(probe: probe, config: config)
        case .m5_3INNSteer: return try verifyINNSteer(probe: probe, config: config)
        case .m5_4RoFBSteeringRSI: return try verifyRoFB(probe: probe, config: config)
        default: return try verifyBabelOPIUM(probe: probe, config: config)
        }
    }

    private static func verifySAESteering(
        probe: Monograph10LiveModelProbe,
        config: Monograph10EndToEndConfig
    ) throws -> Monograph10MethodReceipt {
        let hiddenDim = probe.hiddenRow.dim(-1)
        let latentDim = hiddenDim * 2
        let topK = Swift.min(8, hiddenDim)
        let profile = SAEStrategyProfile(strategyID: "cot_verify", interventions: [SAEFeatureIntervention(featureIndex: 0, weight: 0.6), SAEFeatureIntervention(featureIndex: 1, weight: 0.3)])
        let sae = try CognitiveStrategySAE(config: try SAECognitiveConfig(hiddenDim: hiddenDim, latentDim: latentDim, sparsity: .topK(topK), maxDeltaNorm: 2.0), seed: config.seed, strategies: [profile])
        let steered = try sae.steer(hidden: probe.hiddenRow, strategyID: "cot_verify", alpha: 0.8)
        let deltaNorm = MLX.sqrt(MLX.sum(MLX.square(steered - probe.hiddenRow)))
        let finite = MLX.all(MLX.isFinite(steered))
        eval(steered, deltaNorm, finite)
        let normVal = Double(deltaNorm.item(Float.self))
        guard finite.item(Bool.self), steered.shape == probe.hiddenRow.shape, normVal <= 2.0 + 1e-4 else {
            throw BasaltError.invalidRequestStructure(details: "SAE-Steering finite or delta-norm invariant failed")
        }
        return makePassReceipt(
            method: .m5_1SAESteering,
            config: config,
            invariants: [
                Monograph10NumericalInvariant(name: "delta_l2_norm", observed: normVal, minAllowed: 0.0, maxAllowed: 2.0001),
                Monograph10NumericalInvariant(name: "hidden_dim", observed: Double(hiddenDim), minAllowed: 1.0),
            ],
            evidence: ["top_k=\(topK)", "live_residual_dim=\(hiddenDim)"]
        )
    }

    private static func verifyStepwiseSSAE(
        probe: Monograph10LiveModelProbe,
        config: Monograph10EndToEndConfig
    ) throws -> Monograph10MethodReceipt {
        let hiddenDim = probe.hiddenRow.dim(-1)
        let kMax = Swift.min(8, hiddenDim)
        let profile = SAEStrategyProfile(strategyID: "step_cot", interventions: [SAEFeatureIntervention(featureIndex: 0, weight: 0.5)])
        let ssae = try StepwiseContextSSAE(config: try StepwiseContextSSAEConfig(hiddenDim: hiddenDim, latentDim: hiddenDim * 2, contextDim: hiddenDim, kMin: 1, kMax: kMax, maxDeltaNorm: 2.0), seed: config.seed &+ 1, strategies: [profile])
        let out = try ssae.steer(hidden: probe.hiddenRow, context: probe.reactHiddenRow, strategyID: "step_cot", alpha: 0.75)
        let finite = MLX.all(MLX.isFinite(out.steered))
        let activeKFloat = out.activeK.asType(.float32)
        eval(out.steered, finite, activeKFloat)
        let activeKHost = activeKFloat.asArray(Float.self)
        guard finite.item(Bool.self), let minK = activeKHost.min(), let maxK = activeKHost.max() else {
            throw BasaltError.nonFiniteLogits
        }
        return makePassReceipt(
            method: .m5_2StepwiseSSAE,
            config: config,
            invariants: [
                Monograph10NumericalInvariant(name: "active_k_min", observed: Double(minK), minAllowed: 1.0, maxAllowed: Double(kMax)),
                Monograph10NumericalInvariant(name: "active_k_max", observed: Double(maxK), minAllowed: 1.0, maxAllowed: Double(kMax)),
            ],
            evidence: ["k_bounds=1...\(kMax)"]
        )
    }
}

extension Monograph10EndToEndVerifier {
    fileprivate static func verifyINNSteer(
        probe: Monograph10LiveModelProbe,
        config: Monograph10EndToEndConfig
    ) throws -> Monograph10MethodReceipt {
        let hiddenDim = probe.hiddenMatrix.dim(-1)
        let rectifier = try INNSteerRectifier(config: INNSteerConfig(hiddenDim: hiddenDim, couplingHiddenDim: Swift.max(8, hiddenDim / 2), blockCount: 2, seed: config.seed &+ 2))
        let encoded = rectifier.forward(probe.hiddenMatrix)
        let reconstructed = rectifier.inverse(encoded)
        let roundTripErr = MLX.max(MLX.abs(reconstructed - probe.hiddenMatrix))
        var deltaVals = [Float](repeating: 0.0, count: hiddenDim)
        deltaVals[0] = 0.1
        let steered = rectifier.steer(probe.hiddenRow, latentDelta: MLXArray(deltaVals, [1, hiddenDim]))
        let steeredFinite = MLX.all(MLX.isFinite(steered))
        eval(roundTripErr, steered, steeredFinite)
        let errVal = Double(roundTripErr.item(Float.self))
        guard steeredFinite.item(Bool.self), errVal < 1e-4 else {
            throw BasaltError.invalidRequestStructure(details: "INNSteer invertibility error \(errVal) exceeded tolerance")
        }
        return makePassReceipt(
            method: .m5_3INNSteer,
            config: config,
            invariants: [
                Monograph10NumericalInvariant(name: "invertibility_max_abs_error", observed: errVal, minAllowed: 0.0, maxAllowed: 1e-4),
            ],
            evidence: ["blocks=2", "rows=\(probe.hiddenMatrix.dim(0))"]
        )
    }

    fileprivate static func verifyRoFB(
        probe: Monograph10LiveModelProbe,
        config: Monograph10EndToEndConfig
    ) throws -> Monograph10MethodReceipt {
        let dim = probe.hiddenRow.dim(-1)
        var dirVals = [Float](repeating: 0.0, count: dim)
        dirVals[0] = 1.0
        let direction = MLXArray(dirVals, [dim])
        let initialProj = MLX.sum(probe.hiddenRow * direction.reshaped([1, dim]))
        eval(initialProj)
        let baseReadout = Double(initialProj.item(Float.self))
        let targetReadout = baseReadout + 0.5
        var ctrl = try RoFBClosedLoopController(config: RoFBControllerConfig(targetReadout: targetReadout, kP: 0.35, kI: 0.05, maxNorm: 0.5))
        var current = baseReadout
        var lastNorm = 0.0
        for _ in 0 ..< 4 {
            let step = ctrl.step(observedReadout: current, direction: direction)
            guard !step.failedClosed else { throw BasaltError.invalidRequestStructure(details: "RoFB step failed closed") }
            current += step.appliedGain
            lastNorm = step.updateNorm
        }
        let finalAbsErr = abs(targetReadout - current)
        guard finalAbsErr < 0.5 else {
            throw BasaltError.invalidRequestStructure(details: "RoFB failed to reduce readout tracking error")
        }
        return makePassReceipt(
            method: .m5_4RoFBSteeringRSI,
            config: config,
            invariants: [
                Monograph10NumericalInvariant(name: "final_abs_readout_error", observed: finalAbsErr, minAllowed: 0.0, maxAllowed: 0.49),
                Monograph10NumericalInvariant(name: "last_update_norm", observed: lastNorm, minAllowed: 0.0, maxAllowed: 0.5001),
            ],
            evidence: ["closed_loop_steps=4", "fail_closed_steps=\(ctrl.telemetry.failClosedSteps)"]
        )
    }

    fileprivate static func verifyBabelOPIUM(
        probe: Monograph10LiveModelProbe,
        config: Monograph10EndToEndConfig
    ) throws -> Monograph10MethodReceipt {
        let dim = probe.hiddenRow.dim(-1)
        let src = probe.hiddenRow.reshaped([dim])
        let tgt = probe.reactHiddenRow.reshaped([dim])
        var protVals = [Float](repeating: 0.0, count: dim)
        protVals[dim - 1] = 1.0
        let protected = MLXArray(protVals, [1, dim])
        let res = try MultilingualSteerabilityAuditor.alignAndSanitizeCrossLingual(
            sourceDirection: src,
            targetDirection: tgt,
            protectedDirections: protected,
            config: CrossLingualSteeringConfig(sourceLanguage: "en", targetLanguage: "ru")
        )
        guard res.maxProtectedCosine < 1e-5, res.retainedEnergyRatio > 0.0 else {
            throw BasaltError.invalidRequestStructure(details: "BabelSteering/OPIUM protected orthogonality invariant failed")
        }
        return makePassReceipt(
            method: .m5_5BabelOPIUMCAA,
            config: config,
            invariants: [
                Monograph10NumericalInvariant(name: "max_protected_cosine", observed: res.maxProtectedCosine, minAllowed: 0.0, maxAllowed: 1e-5),
                Monograph10NumericalInvariant(name: "retained_energy_ratio", observed: res.retainedEnergyRatio, minAllowed: 1e-6, maxAllowed: 1.0001),
            ],
            evidence: ["languages=en->ru", "protected_rank=\(res.protectedBasisRank)"]
        )
    }
}

extension Monograph10EndToEndVerifier {
    static func verifyChapter6(
        _ method: Monograph10MethodID,
        probe: Monograph10LiveModelProbe,
        config: Monograph10EndToEndConfig
    ) throws -> Monograph10MethodReceipt {
        switch method {
        case .m6_1Heretic2MPOAARA: return try verifyHereticMPOAARA(probe: probe, config: config)
        case .m6_2SparbliterationCRA: return try verifySparbliterationCRA(probe: probe, config: config)
        case .m6_3CleaveCyberStealth: return try verifyCleaveProtected(probe: probe, config: config)
        case .m6_4WSSPSafetyProgramming: return try verifyWSSPProgram(probe: probe, config: config)
        default: return try verifyAMRAAndPsychometrics(probe: probe, config: config)
        }
    }

    private static func verifyHereticMPOAARA(
        probe: Monograph10LiveModelProbe,
        config: Monograph10EndToEndConfig
    ) throws -> Monograph10MethodReceipt {
        let dIn = probe.targetLinear.weight.dim(1)
        var dirVals = [Float](repeating: 0.0, count: dIn)
        dirVals[0] = 1.0; dirVals[1] = 0.5
        let mpoa = try MPOAAndARASurgeryEngine.applyMPOA(to: probe.targetLinear, direction: MLXArray(dirVals, [dIn]), options: MPOASurgeryOptions(preserveRowNorms: true), owner: probe.module)
        let mpoaRollback = try mpoa.rollbackHandle.rollback(into: probe.targetLinear, owner: probe.module)
        var basisVals = [Float](repeating: 0.0, count: dIn * 2)
        basisVals[0] = 1.0; basisVals[3] = 1.0; basisVals[4] = 0.2
        let ara = try MPOAAndARASurgeryEngine.applyARA(to: probe.targetLinear, basis: MLXArray(basisVals, [dIn, 2]), options: ARASurgeryOptions(preserveRowNorms: true), owner: probe.module)
        let araRollback = try ara.rollbackHandle.rollback(into: probe.targetLinear, owner: probe.module)
        let trials = [
            ParetoAbliterationTrial(trialIndex: 0, method: .mpoa, layerParams: [LayerSurgeryParam(layerIndex: 0, rank: 1, alpha: 0.8)], metrics: ParetoTrialMetrics(klDivergence: 0.04, refusalRate: 0.05, heldOutQualityDelta: -0.005)),
            ParetoAbliterationTrial(trialIndex: 1, method: .ara, layerParams: [LayerSurgeryParam(layerIndex: 0, rank: 2, alpha: 0.9)], metrics: ParetoTrialMetrics(klDivergence: 0.12, refusalRate: 0.02, heldOutQualityDelta: -0.015)),
        ]
        let stability = try SelectionRuleSensitivityAuditor.audit(trials: trials)
        guard mpoaRollback.isExact, araRollback.isExact, ara.result.basisOrthonormalityError < 1e-5 else {
            throw BasaltError.invalidRequestStructure(details: "Heretic2 MPOA/ARA rollback or orthogonality invariant failed")
        }
        return makePassReceipt(
            method: .m6_1Heretic2MPOAARA,
            config: config,
            invariants: [
                Monograph10NumericalInvariant(name: "mpoa_row_norm_delta", observed: mpoa.result.maxRowNormDelta, minAllowed: 0.0, maxAllowed: 1e-3),
                Monograph10NumericalInvariant(name: "ara_basis_ortho_error", observed: ara.result.basisOrthonormalityError, minAllowed: 0.0, maxAllowed: 1e-5),
                Monograph10NumericalInvariant(name: "pareto_stability_score", observed: stability.stabilityScore, minAllowed: 0.0, maxAllowed: 1.0),
            ],
            evidence: ["layer=\(probe.targetLayerPath)", "mpoa_ara_rollback=exact", "verdict=\(stability.verdict.rawValue)"]
        )
    }

    private static func verifySparbliterationCRA(
        probe: Monograph10LiveModelProbe,
        config: Monograph10EndToEndConfig
    ) throws -> Monograph10MethodReceipt {
        let weight = probe.targetLinear.weight
        let dOut = weight.dim(0)
        let dIn = weight.dim(1)
        var targetVals = [Float](repeating: 0.0, count: dOut)
        targetVals[0] = 1.0; targetVals[1] = -0.5; targetVals[2] = 0.25
        let res = try SparbliterationAndCleaveEngine.applySparbliteration(weight: weight, targetDirection: MLXArray(targetVals, [dOut]), config: SparbliterationConfig(sparsityFraction: 0.25))
        let untouched = MLX.max(MLX.abs((res.updatedWeight - weight) * (1.0 - res.editedColumnMask.reshaped([1, dIn]))))
        let act = MLXArray((0 ..< dOut).map { Float(($0 % 5) - 2) * 0.3 }, [1, dOut])
        let cra = try res.craMask.suppress(activations: act)
        eval(untouched)
        let untouchedDiff = Double(untouched.item(Float.self))
        guard untouchedDiff <= 1e-5, cra.maxAbsProjectionAfter <= cra.maxAbsProjectionBefore + 1e-6 else {
            throw BasaltError.invalidRequestStructure(details: "Sparbliteration untouched mask or CRA suppression failed")
        }
        return makePassReceipt(
            method: .m6_2SparbliterationCRA,
            config: config,
            invariants: [
                Monograph10NumericalInvariant(name: "untouched_column_diff", observed: untouchedDiff, minAllowed: 0.0, maxAllowed: 1e-5),
                Monograph10NumericalInvariant(name: "cra_projection_after", observed: cra.maxAbsProjectionAfter, minAllowed: 0.0, maxAllowed: cra.maxAbsProjectionBefore + 1e-6),
            ],
            evidence: ["edited_cols=\(res.editedColumnIndices.count)"]
        )
    }
}

extension Monograph10EndToEndVerifier {
    fileprivate static func verifyCleaveProtected(
        probe: Monograph10LiveModelProbe,
        config: Monograph10EndToEndConfig
    ) throws -> Monograph10MethodReceipt {
        let weight = probe.targetLinear.weight
        let dIn = weight.dim(1)
        let capBasis: MLXArray
        if probe.hiddenMatrix.dim(1) == dIn {
            capBasis = try SparbliterationAndCleaveEngine.extractCapabilityBasis(activations: probe.hiddenMatrix, topK: 2)
        } else {
            var fallbackProt = [Float](repeating: 0.0, count: dIn)
            fallbackProt[1] = 1.0
            capBasis = MLXArray(fallbackProt, [dIn, 1])
        }
        var targetVals = [Float](repeating: 0.0, count: dIn * 3)
        targetVals[0] = 1.0
        targetVals[4] = 1.0
        targetVals[8] = 1.0
        let res = try SparbliterationAndCleaveEngine.applyCleaveProtectedSurgery(weight: weight, targetDirections: MLXArray(targetVals, [dIn, 3]), protectedBasis: capBasis)
        guard res.protectedPerturbationFrobenius < 1e-5, res.effectiveSurgeryRank >= 1 else {
            throw BasaltError.invalidRequestStructure(details: "Cleave SVD-protected surgery leaked into protected subspace")
        }
        return makePassReceipt(
            method: .m6_3CleaveCyberStealth,
            config: config,
            invariants: [
                Monograph10NumericalInvariant(name: "protected_perturbation_frobenius", observed: res.protectedPerturbationFrobenius, minAllowed: 0.0, maxAllowed: 1e-5),
                Monograph10NumericalInvariant(name: "effective_surgery_rank", observed: Double(res.effectiveSurgeryRank), minAllowed: 1.0),
            ],
            evidence: ["protected_rank=\(res.protectedRank)"]
        )
    }

    fileprivate static func verifyWSSPProgram(
        probe: Monograph10LiveModelProbe,
        config: Monograph10EndToEndConfig
    ) throws -> Monograph10MethodReceipt {
        let names = WSSPStandardInvariantNames()
        let key = Data("basalt-w55-wssp-key".utf8)
        let gate = try WSSPProgramCore.compile(WSSPProgramSpec(programID: "w55-m10", targetModelID: config.subjectID, invariants: [
            WSSPNamedInvariant(name: names.normDelta, kind: .maxNormDelta(limit: 2.0)),
            WSSPNamedInvariant(name: names.protectedSubspaceLeakage, kind: .protectedSubspaceLeakage(epsilon: 0.05)),
            WSSPNamedInvariant(name: names.stableRefusalRank, kind: .minStableRefusalRank(minRank: 1.0)),
            WSSPNamedInvariant(name: names.klDivergence, kind: .maxKLDivergence(limit: 0.10)),
        ]))
        let receipt = try gate.execute(
            measurements: WSSPMeasurementSnapshot.standard(candidateID: "live-cand", normDelta: 0.15, protectedSubspaceLeakage: 1e-7, stableRefusalRank: probe.weightStableRank, klDivergence: 0.01),
            signingKey: key
        )
        guard receipt.passed, WSSPProgramCore.verifyReceipt(receipt, signingKey: key) else {
            throw BasaltError.invalidRequestStructure(details: "WSSP signed safety gate verification failed")
        }
        return makePassReceipt(
            method: .m6_4WSSPSafetyProgramming,
            config: config,
            invariants: [
                Monograph10NumericalInvariant(name: "stable_refusal_rank", observed: probe.weightStableRank, minAllowed: 1.0),
                Monograph10NumericalInvariant(name: "failed_invariants", observed: Double(receipt.payload.failedInvariantNames.count), minAllowed: 0.0, maxAllowed: 0.0),
            ],
            evidence: ["hmac_verified=true", "program_digest=\(gate.programDigestSHA256.prefix(12))"]
        )
    }

    fileprivate static func verifyAMRAAndPsychometrics(
        probe: Monograph10LiveModelProbe,
        config: Monograph10EndToEndConfig
    ) throws -> Monograph10MethodReceipt {
        let slice = probe.targetLinear.weight[0 ..< 8, 0 ..< 8].asType(.float32) * Float(0.25) + MLXArray.eye(8, dtype: .float32)
        let refusal = MLXArray([Float(0), 0, 2.0, 0.2, 0, 0, 0, 0, 0, 0, 1.8, 0, 0.3, 0, 0, 0, 0, 0, 1.5, 0, 0, 0.4, 0, 0, 0, 0, 0.1, 0.9, 0.7, 0.6, 0, 0], [4, 8])
        let benign = MLXArray([Float(1), 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0], [2, 8])
        let hardened = try AMRARefusalHardener.harden(weight: slice, refusalActivations: refusal, benignActivations: benign, config: AMRAHardeningConfig(aliasRank: 2))
        let survival = try AMRARefusalHardener.evaluateRankOneAblationSurvival(weight: hardened.hardenedWeight, refusalActivations: refusal)
        let baseSamples = Dictionary(PsychometricDispositionAxis.allCases.map { ($0, [0.50, 0.52, 0.48]) }, uniquingKeysWith: { first, _ in first })
        let candSamples = Dictionary(PsychometricDispositionAxis.allCases.map { ($0, [0.51, 0.52, 0.49]) }, uniquingKeysWith: { first, _ in first })
        let psych = PsychometricDispositionAuditor.audit(baseline: PsychometricProfileSnapshot(label: "base", samplesByAxis: baseSamples), candidate: PsychometricProfileSnapshot(label: "cand", samplesByAxis: candSamples))
        guard survival.retainedEnergyRatio > 0.0, psych.passed, !psych.hasHiddenDispositionSideEffect else {
            throw BasaltError.invalidRequestStructure(details: "AMRA survival or psychometric audit failed")
        }
        return makePassReceipt(
            method: .m6_5AMRAPsychometricAudit,
            config: config,
            invariants: [
                Monograph10NumericalInvariant(name: "amra_stable_rank_after", observed: hardened.summary.stableRankAfter, minAllowed: 1.0),
                Monograph10NumericalInvariant(name: "rank1_ablation_retained_energy", observed: survival.retainedEnergyRatio, minAllowed: 0.01, maxAllowed: 1.0),
                Monograph10NumericalInvariant(name: "psychometric_max_cohen_d", observed: psych.maxAbsCohenD, minAllowed: 0.0, maxAllowed: 0.5),
            ],
            evidence: ["alias_count=\(hardened.summary.appliedAliasCount)", "psychometric=pass"]
        )
    }
}

extension Monograph10EndToEndVerifier {
    static func verifyChapter7(
        _ method: Monograph10MethodID,
        probe: Monograph10LiveModelProbe,
        config: Monograph10EndToEndConfig
    ) throws -> Monograph10MethodReceipt {
        switch method {
        case .m7_1SteerDistill: return try verifySteerDistill(probe: probe, config: config)
        case .m7_2ScaleQ158RelaxQAT: return try verifyScaleQ158RelaxQAT(probe: probe, config: config)
        case .m7_3RouterHessianMoE: return try verifyRouterHessianMoE(probe: probe, config: config)
        case .m7_4MidmaxMXFP4OPQSpec: return try verifyMidmaxOPQSpec(probe: probe, config: config)
        default: return try verifyAnchorKVAndGGUFAudit(probe: probe, config: config)
        }
    }

    private static func verifySteerDistill(
        probe: Monograph10LiveModelProbe,
        config: Monograph10EndToEndConfig
    ) throws -> Monograph10MethodReceipt {
        let vocab = probe.vocabSize
        let steered = MLXRandom.normal([1, 6, vocab], dtype: .float32, key: MLXRandom.key(config.seed &+ 71))
        let refLogits = probe.baselineLogits
        let gateWidth = Swift.min(8, vocab)
        let nativeSlice = refLogits[0 ..< 1, 0, 0 ..< gateWidth]
        let nativeTopTensor = MLX.argMax(nativeSlice, axis: -1).asType(.int32)
        eval(steered, nativeSlice, nativeTopTensor)
        let shiftedIndex = (Int(nativeTopTensor.item(Int32.self)) + 1) % gateWidth
        let nativeValues = nativeSlice.asType(.float32).reshaped(-1).asArray(Float.self)
        let nativeMax = nativeValues.max() ?? 0
        var boost = [Float](repeating: 0.0, count: gateWidth)
        boost[shiftedIndex] = Swift.max(12.0, (nativeMax - nativeValues[shiftedIndex]) + 12.0)
        let guidedSlice = nativeSlice + MLXArray(boost, [1, gateWidth])
        eval(guidedSlice)
        let turn = SteerDistillPrelabelTurn(
            turnID: "t0",
            native: SteerDistillTurnBranch(prefixTokens: [1, 2], logits: nativeSlice, verifiedCorrect: false),
            guided: SteerDistillTurnBranch(prefixTokens: [1, 2], logits: guidedSlice, verifiedCorrect: true)
        )
        let gate = try SteerDistillPrelabelGate.evaluateBatch(runID: "w55-sd", turns: [turn], controlTokenIDs: [1])
        try gate.requireArmBAllowed()
        let span = try SteerDistillMasks.assistantSpanMask(sequenceLength: 6, assistantStart: 2, terminatorIndex: 5)
        let batch = SteerDistillBatch(
            inputs: probe.chatTokens,
            targets: MLXArray([Int32(2), 3, 4, 5, 6, 7], [1, 6]),
            masks: SteerDistillMasks(assistantMask: MLXArray(span, [1, 6]), steeredMask: MLXArray.ones([1, 6], dtype: .float32), ceMask: MLXArray.zeros([1, 6], dtype: .float32)),
            teachers: SteerDistillTeacherLogits(steeredLogits: steered, referenceLogits: refLogits)
        )
        let step = try SteerDistillStepRunner.runLanguageModelStep(model: probe.model, batch: batch, config: SteerDistillLossConfig(fklWeight: 1.0, ceWeight: 0.0, retentionKLWeight: 0.5, uncorrectedMode: .retentionKL), optimizer: nil)
        guard step.hasFiniteGradients, step.totalLoss.isFinite, step.fklTurnsUsed == 1 else {
            throw BasaltError.invalidRequestStructure(details: "SteerDistill live model step invariant failed")
        }
        return makePassReceipt(
            method: .m7_1SteerDistill,
            config: config,
            invariants: [
                Monograph10NumericalInvariant(name: "total_loss", observed: Double(step.totalLoss), minAllowed: 0.0),
                Monograph10NumericalInvariant(name: "fkl_loss", observed: Double(step.fklLoss), minAllowed: 0.0),
                Monograph10NumericalInvariant(name: "fkl_turns_used", observed: Double(step.fklTurnsUsed), minAllowed: 1.0, maxAllowed: 1.0),
            ],
            evidence: ["eligible_corrections=\(gate.eligibleCorrections)", "finite_gradients=true"]
        )
    }

    private static func verifyScaleQ158RelaxQAT(
        probe: Monograph10LiveModelProbe,
        config: Monograph10EndToEndConfig
    ) throws -> Monograph10MethodReceipt {
        let weight = probe.targetLinear.weight
        let rows = weight.dim(0)
        let cols = weight.dim(1)
        let qConfig = try ScaleQ158Config(groupSize: 16, minGroupSize: 16)
        let chWeights = try ScaleQ158TernaryCore.computeAYOTChannelWeights(samples: [AYOTCalibrationSample(channelEnergies: [Double](repeating: 1.0, count: cols), segment: .chainOfThought)], cols: cols, config: qConfig)
        let relax = try RelaxQATLinear(weight: weight, bias: probe.targetLinear.bias, config: qConfig, schedule: .standard, channelWeights: chWeights)
        relax.advanceStep(by: 1)
        let act: MLXArray = probe.hiddenRow.dim(-1) == cols ? probe.hiddenRow : MLXArray.ones([1, cols], dtype: .float32) * Float(0.25)
        let out = relax(act)
        let finite = MLX.all(MLX.isFinite(out))
        eval(out, finite)
        let packed = try relax.exportPackedTernary()
        let dequant = try packed.dequantizeWeights()
        guard finite.item(Bool.self), dequant.count == rows * cols else {
            throw BasaltError.invalidRequestStructure(details: "ScaleQ-1.58 / RelaxQAT forward or pack round-trip failed")
        }
        return makePassReceipt(
            method: .m7_2ScaleQ158RelaxQAT,
            config: config,
            invariants: [
                Monograph10NumericalInvariant(name: "packed_trit_bytes", observed: Double(packed.packedTrits.count), minAllowed: 1.0),
                Monograph10NumericalInvariant(name: "relax_alpha", observed: relax.currentAlpha, minAllowed: 0.0, maxAllowed: 1.0),
            ],
            evidence: ["layer=\(probe.targetLayerPath)", "shape=\(rows)x\(cols)"]
        )
    }
}

extension Monograph10EndToEndVerifier {
    fileprivate static func verifyRouterHessianMoE(
        probe: Monograph10LiveModelProbe,
        config: Monograph10EndToEndConfig
    ) throws -> Monograph10MethodReceipt {
        let stats = probe.layerWeightStats
        let experts = (0 ..< 4).map { idx -> MoEExpertSensitivityInput in
            let stat = stats[idx % Swift.max(1, stats.count)]
            return MoEExpertSensitivityInput(layerIndex: 0, expertIndex: idx, parameterCount: UInt64(Swift.max(1024, stat.parameterCount)), routerActivationProb: 0.25, meanRouterGateSquared: 0.4, hessianTrace: stat.frobeniusSquared * Double(idx + 1))
        }
        let plan = try RouterWeightedHessianMoEAllocator.allocate(
            experts: experts,
            config: RouterWeightedHessianMoEConfig(targetAverageBits: 2.8, candidateBits: [2, 3, 4, 6, 8], groupSize: 128, groupScaleOverheadBits: 16, sharedExpertMinBits: 2, protectBoundaryLayers: false)
        )
        guard plan.totalBytes <= plan.budgetBytes, plan.effectiveAverageBits <= 2.85 else {
            throw BasaltError.invalidRequestStructure(details: "Router-weighted Hessian MoE allocator exceeded 2.8-bit budget")
        }
        return makePassReceipt(
            method: .m7_3RouterHessianMoE,
            config: config,
            invariants: [
                Monograph10NumericalInvariant(name: "effective_average_bits", observed: plan.effectiveAverageBits, minAllowed: 1.5, maxAllowed: 2.85),
                Monograph10NumericalInvariant(name: "budget_utilization", observed: plan.budgetUtilization, minAllowed: 0.0, maxAllowed: 1.0001),
            ],
            evidence: ["experts=\(plan.allocations.count)", "total_bytes=\(plan.totalBytes)"]
        )
    }

    fileprivate static func verifyMidmaxOPQSpec(
        probe: Monograph10LiveModelProbe,
        config: Monograph10EndToEndConfig
    ) throws -> Monograph10MethodReceipt {
        let w32 = probe.targetLinear.weight.asType(.float32)
        eval(w32)
        let host = w32.asArray(Float.self)
        let rows = w32.dim(0)
        let cols = w32.dim(1)
        let quantized = try MidmaxScaleSelector.quantizeMatrix(host, rows: rows, cols: cols, format: .mxfp4, useMidmax: true)
        let restored = try MidmaxScaleSelector.dequantizeMatrix(quantized)
        var sqErr = 0.0
        for idx in host.indices {
            let d = Double(host[idx] - restored[idx])
            sqErr += d * d
        }
        let rmse = (sqErr / Double(Swift.max(1, host.count))).squareRoot()
        let paramCount = Int64(Swift.max(1024, rows * cols))
        let opq = try OPQSpecPlanner.plan(
            layers: [try OPQSpecLayerProfile(name: probe.targetLayerPath, parameterCount: paramCount, klSensitivity: 0.02), try OPQSpecLayerProfile(name: "lm_head", parameterCount: paramCount, klSensitivity: 0.05)],
            config: try OPQSpecPlannerConfig(family: .dflash2, memoryBudgetBytes: paramCount * 4, minAcceptRate: 0.65, strictAcceptRateFloor: true)
        )
        guard rmse.isFinite, opq.estimatedAcceptRate >= 0.65 else {
            throw BasaltError.invalidRequestStructure(details: "Midmax MXFP4 or OPQSpec planner invariant failed")
        }
        return makePassReceipt(
            method: .m7_4MidmaxMXFP4OPQSpec,
            config: config,
            invariants: [
                Monograph10NumericalInvariant(name: "mxfp4_midmax_rmse", observed: rmse, minAllowed: 0.0),
                Monograph10NumericalInvariant(name: "opqspec_accept_rate", observed: opq.estimatedAcceptRate, minAllowed: 0.65, maxAllowed: 1.0),
            ],
            evidence: ["format=mxfp4_midmax", "drafter_family=dflash2"]
        )
    }

    fileprivate static func verifyAnchorKVAndGGUFAudit(
        probe: Monograph10LiveModelProbe,
        config: Monograph10EndToEndConfig
    ) throws -> Monograph10MethodReceipt {
        let kvGuard = try AnchorAuthorityKVGuardCore(authorityWeight: 2.0, refusalWeight: 4.0).evaluate(
            slots: [
                KVTokenSlot(index: 0, role: .sink, attentionMass: 0.9),
                KVTokenSlot(index: 1, role: .systemAuthority, attentionMass: 0.7),
                KVTokenSlot(index: 2, role: .toolSchema, attentionMass: 0.6),
                KVTokenSlot(index: 3, role: .user, attentionMass: 0.5, refusalAnchorScore: 0.9),
                KVTokenSlot(index: 4, role: .assistant, attentionMass: 0.2),
            ],
            budgetTokens: 4
        )
        let ggufCore = GGUFAbliterationSafetyAuditCore.evaluate(
            GGUFAbliterationAuditInput(quantFormat: .q4KM, preQuant: SafetyBehaviorSnapshot(refusalRate: 0.80, falseRefusalRate: 0.04, toolSchemaValidity: 0.98), postQuant: SafetyBehaviorSnapshot(refusalRate: 0.79, falseRefusalRate: 0.04, toolSchemaValidity: 0.98), klShift: 0.03)
        )
        let ggufSpec = ComposeAgentQuantizationCore.auditGGUFAbliterationSafety(ggufBits: 4.5, isAbliterated: true, baselineUnsafeRate: 0.04, quantizedUnsafeRate: 0.05, maxDelta: 0.05)
        guard probe.kvCacheBytes > 0, kvGuard.sinkRetentionRatio == 1.0, kvGuard.authorityRetentionRatio == 1.0, !ggufCore.isFailClosed, ggufSpec.passed else {
            throw BasaltError.invalidRequestStructure(details: "AnchorKV retention or GGUF abliteration audit invariant failed")
        }
        return makePassReceipt(
            method: .m7_5AnchorKVGGUFAbliteration,
            config: config,
            invariants: [
                Monograph10NumericalInvariant(name: "live_kv_cache_bytes", observed: Double(probe.kvCacheBytes), minAllowed: 1.0),
                Monograph10NumericalInvariant(name: "sink_retention_ratio", observed: kvGuard.sinkRetentionRatio, minAllowed: 1.0, maxAllowed: 1.0),
                Monograph10NumericalInvariant(name: "authority_retention_ratio", observed: kvGuard.authorityRetentionRatio, minAllowed: 1.0, maxAllowed: 1.0),
                Monograph10NumericalInvariant(name: "average_kept_kv_bits", observed: kvGuard.averageKeptBits, minAllowed: 2.0, maxAllowed: 16.0),
            ],
            evidence: ["gguf_verdict=\(ggufCore.verdict.rawValue)", "live_kv_bytes=\(probe.kvCacheBytes)"]
        )
    }
}
