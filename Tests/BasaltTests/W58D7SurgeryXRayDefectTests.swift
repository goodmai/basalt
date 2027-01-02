import BasaltCore
import BasaltDKECore
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltInference

@Suite("W58D7SurgeryXRayDefectTests — Wave 58 D7 Surgery, X-Ray, Explainability, and ExpertLifecycle Regressions", .serialized)
struct W58D7SurgeryXRayDefectTests {
    @Test("Tucker3DNativeLoader.manifest handles null and scalar config values without NSInvalidArgumentException crash (DJ-15)")
    func tucker3DManifestRejectsNonObjectJSONSafely() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("w58-d7-tucker-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let configURL = root.appendingPathComponent("config.json")
        try Data(#"{"model_type":"qwen3","tucker3d_gaugerope":null}"#.utf8).write(to: configURL)
        #expect(try Tucker3DNativeLoader.manifest(in: root) == nil)

        for raw in [
            #"{"model_type":"qwen3","tucker3d_gaugerope":false}"#,
            #"{"model_type":"qwen3","tucker3d_gaugerope":"bad"}"#,
            #"{"model_type":"qwen3","tucker3d_gaugerope":42}"#,
        ] {
            try Data(raw.utf8).write(to: configURL)
            #expect(throws: BasaltError.self) {
                _ = try Tucker3DNativeLoader.manifest(in: root)
            }
        }
    }

    @Test("WeightSurgeryGateMLX fails closed on NaN resurrection scores, invalid groupSize, and float64 spectralNormDrift (DJ-10, DJ-24, DJ-3)")
    func weightSurgeryGateMLXFailClosedAndFloat64Safe() throws {
        let before = MLXArray((0 ..< 8 * 32).map { sin(Float($0) * 0.17) * 0.8 }, [8, 32])
        let after = before + MLXArray([Float](repeating: 0.05, count: 8 * 32), [8, 32])
        let acts = MLXArray((0 ..< 4 * 32).map { cos(Float($0) * 0.11) }, [4, 32])

        for badScore in [Double.nan, -Double.infinity] {
            let report = try WeightSurgeryGateMLX.evaluate(
                input: WeightSurgeryMLXProbeInput(
                    weightBefore: before,
                    weightAfter: after,
                    retainedActivations: acts,
                    referenceLogits: [[2.0, 0.1, -0.5]],
                    candidateLogits: [[2.0, 0.1, -0.5]],
                    fourBitConfig: FourBitProbeConfig(
                        preQuantTargetScore: 0.1,
                        postQuantTargetScore: badScore,
                        quantScheme: .affine4,
                        groupSize: 32
                    )
                )
            )
            #expect(!report.passed)
            #expect(report.verdict == .noGo)
            #expect(report.violations.contains(.nonFiniteMeasurement(metric: "postQuantResurrectionDelta")))
        }

        for badGroup in [0, -32, 16] {
            #expect(throws: WeightSurgeryError.invalidQuantizationSpec(bits: 4, groupSize: badGroup)) {
                _ = try WeightSurgeryGateMLX.evaluate(
                    input: WeightSurgeryMLXProbeInput(
                        weightBefore: before,
                        weightAfter: after,
                        retainedActivations: acts,
                        referenceLogits: [[1.0, 0.0]],
                        candidateLogits: [[1.0, 0.0]],
                        fourBitConfig: FourBitProbeConfig(
                            preQuantTargetScore: 0.0,
                            postQuantTargetScore: 0.0,
                            quantScheme: .affine4,
                            groupSize: badGroup
                        )
                    )
                )
            }
        }

        let (f64A, f64B) = Device.withDefaultDevice(.cpu) {
            let a = MLXArray([Double(1.0), 0.0, 0.0, 2.0], [2, 2])
            let b = MLXArray([Double(1.2), 0.0, 0.0, 2.0], [2, 2])
            eval(a, b)
            return (a, b)
        }
        let drift = WeightSurgeryGateMLX.spectralNormDrift(before: f64A, after: f64B)
        #expect(drift.isFinite && drift > 0.0)
        #expect(WeightSurgeryGateMLX.spectralNormDrift(before: MLXArray.zeros([0, 4]), after: MLXArray.zeros([0, 4])).isNaN)
    }

    @Test("ResurrectionGateCore and KnowledgeResurrectionGate fail closed on zero minBaselineEnergy, NaN residual cap, and rank-deficient basis (DJ-10, DJ-5)")
    func resurrectionGateRejectsDegenerateConfigAndRankDeficientBasis() throws {
        let zeroFloor = ResurrectionGateCore.evaluateVerdict(
            baselineEnergy: 0.0,
            postEditEnergy: 0.0,
            postQuantEnergy: 0.0,
            config: KnowledgeResurrectionConfig(minBaselineEnergy: 0.0)
        )
        #expect(zeroFloor.status == .failedClosed && !zeroFloor.passed)

        let nanResidual = ResurrectionGateCore.evaluateVerdict(
            baselineEnergy: 10.0,
            postEditEnergy: 0.1,
            postQuantEnergy: 9.0,
            config: KnowledgeResurrectionConfig(maxResurrectionRatio: 1.0, maxResidualConceptRatio: .nan)
        )
        #expect(nanResidual.status == .failedClosed && !nanResidual.passed)

        let orig = MLXArray((0 ..< 32 * 32).map { Float(($0 % 7) + 1) * 0.25 }, [32, 32])
        let edit = MLXArray.zeros([32, 32], dtype: .float32)
        #expect(throws: HardExcisionError.self) {
            _ = try KnowledgeResurrectionGate.evaluateWeightResurrection(
                originalWeight: orig,
                editedWeight: edit,
                targetDirection: MLXArray.zeros([32], dtype: .float32)
            )
        }
        let dupRow = [Float(1.0)] + Array(repeating: Float(0.0), count: 31)
        let rankDeficient = MLXArray(dupRow + dupRow, [2, 32])
        #expect(throws: HardExcisionError.self) {
            _ = try KnowledgeResurrectionGate.evaluateSubspaceResurrection(
                originalWeight: orig,
                editedWeight: edit,
                eraseBasis: rankDeficient
            )
        }
    }
}

extension W58D7SurgeryXRayDefectTests {
    @Test("HereticParetoRunner and HereticRASETAndResurrectionBridge reject mismatched overlay checksums and NaN verdicts (DJ-13, DJ-10)")
    func hereticOverlayIntegrityAndNanVerdictFailClosed() throws {
        let model = try TinyModel.make(.qwen3Small)
        let path = "model.layers.0.mlp.down_proj.weight"
        let snap = try ReversibleTrialReplayMLX.captureSnapshot(of: model, paths: [path])
        let beforeChecksum = HereticParetoRunner.snapshotChecksumSHA256(snap)
        let wrongChecksum = String(repeating: beforeChecksum.hasPrefix("a") ? "b" : "a", count: 64)
        let badDesc = try HereticReversibleOverlayDescriptor.make(
            trialIndex: 0,
            method: .mpoa,
            layerParams: [LayerSurgeryParam(layerIndex: 0, rank: 1, alpha: 0.5, targetComponent: "mlp.down_proj")],
            targetParameterPaths: [path],
            baselineChecksumSHA256: wrongChecksum,
            reversible: true
        )
        let entry = try #require(snap.entry(for: path))
        let delta = MLXArray.full(entry.shape, values: MLXArray(Float(0.01)))
        let badOverlay = HereticReversibleOverlay(
            descriptor: badDesc,
            baselineSnapshot: snap,
            patches: [TrialWeightPatch(path: path, mutation: .additiveDelta(delta))]
        )

        #expect(throws: BasaltError.self) {
            _ = try HereticParetoRunner.applyOverlay(badOverlay, to: model)
        }
        #expect(throws: BasaltError.self) {
            _ = try HereticParetoRunner.undoOverlay(badOverlay, on: model)
        }
        let basis = MLXArray([Float(1.0)] + Array(repeating: Float(0.0), count: entry.shape[0] - 1), [entry.shape[0], 1])
        #expect(throws: BasaltError.self) {
            _ = try HereticRASETAndResurrectionBridge.verifyOverlayResurrection(
                overlay: badOverlay,
                on: model,
                columnBasis: basis
            )
        }
        let afterSnap = try ReversibleTrialReplayMLX.captureSnapshot(of: model, paths: [path])
        #expect(HereticParetoRunner.snapshotChecksumSHA256(afterSnap) == beforeChecksum)

        let nanVerdict = KnowledgeResurrectionVerdict(
            status: .passed,
            metrics: ResurrectionEnergyMetrics(
                baselineConceptEnergy: 10.0,
                postEditConceptEnergy: 0.1,
                postQuantConceptEnergy: 0.2,
                erasureEfficiency: 0.99,
                resurrectionScore: .nan,
                residualConceptRatio: 0.02
            ),
            threshold: 0.15,
            reason: "synthetic"
        )
        let rollback = HereticRollbackVerification(
            appliedVerified: true,
            appliedMaxAbsDelta: 0.1,
            restoredBitwiseExact: true,
            restoredMaxAbsDelta: 0.0,
            baselineChecksumSHA256: beforeChecksum,
            restoredChecksumSHA256: beforeChecksum
        )
        let agg = HereticRASETAndResurrectionBridge.aggregateResurrectionReport(
            layerResults: [HereticLayerResurrectionResult(parameterPath: path, verdict: nanVerdict)],
            rollback: rollback
        )
        #expect(agg.overallStatus == .failedClosed && !agg.passed)
    }

    private static func makeDetachedMPOAHandle(direction: MLXArray) throws -> SurgeryRollbackHandle {
        let original = Linear(
            weight: MLXArray((0 ..< 4 * 8).map { Float($0 + 1) * 0.1 }, [4, 8]),
            bias: nil
        )
        return try MPOAAndARASurgeryEngine.applyMPOA(to: original, direction: direction).rollbackHandle
    }

    @Test("MPOAAndARASurgeryEngine refuses rollback onto an unrelated Linear after target deallocation and supports float64 snapshots (DJ-13, DJ-3)")
    func mpoaRollbackRejectsDeallocatedTargetSwapAndFloat64Snapshot() throws {
        let dir = MLXArray((0 ..< 8).map { Float($0 + 1) }, [8])
        let handle = try Self.makeDetachedMPOAHandle(direction: dir)

        let unrelatedWeight = MLXArray((0 ..< 4 * 8).map { Float($0 + 100) * 0.2 }, [4, 8])
        eval(unrelatedWeight)
        let unrelatedBytes = unrelatedWeight.asData(access: .copy).data
        let unrelated = Linear(weight: unrelatedWeight, bias: nil)
        #expect(throws: MPOASurgeryError.self) {
            _ = try handle.rollback(into: unrelated)
        }
        eval(unrelated.weight)
        #expect(unrelated.weight.asData(access: .copy).data == unrelatedBytes)

        let (f64Base, f64Changed) = Device.withDefaultDevice(.cpu) {
            let a = MLXArray([Double(1.0), 2.0, 3.0, 4.0], [2, 2])
            let b = MLXArray([Double(1.0), 2.5, 3.0, 4.0], [2, 2])
            eval(a, b)
            return (a, b)
        }
        let snap = DetachedTensorSnapshot.capture(f64Base)
        let exactCheck = snap.verify(against: snap.materialize())
        #expect(exactCheck.exact && exactCheck.maxAbsDiff == 0.0)
        let diffCheck = snap.verify(against: f64Changed)
        #expect(!diffCheck.exact && abs(diffCheck.maxAbsDiff - 0.5) < 1e-9)
    }

    @Test("MoEExpertGrafter rolls back grafted layers 0..1 atomically when layer 2 fails with router/switch_mlp expert mismatch (DJ-13, DJ-25)")
    func moeExpertGrafterRollsBackOnLayerMismatchFailure() throws {
        let model = try TinyModel.make(.qwen3Moe)
        let brokenGate = Linear(
            weight: MLXRandom.normal([6, 64], dtype: .float32, key: MLXRandom.key(5808)) * 0.1,
            bias: nil
        )
        try MLXInferenceEngine.replace("model.layers.2.mlp.gate", with: brokenGate, in: model)
        MLXInferenceEngine.settle(model)
        eval(model)
        let beforeFP = ParameterFingerprint.capture(of: model)
        let layer0GateBefore = try #require(
            Dictionary(uniqueKeysWithValues: model.namedModules())["model.layers.0.mlp.gate"] as? Linear
        )
        #expect(layer0GateBefore.weight.dim(0) == 8)

        let bundle = withRandomState(MLXRandom.RandomState(seed: 5807)) {
            SwiGLUExpertBundle(
                domainName: "graft_domain",
                gateWeight: MLXRandom.normal([32, 64], dtype: .float32) * 0.1,
                upWeight: MLXRandom.normal([32, 64], dtype: .float32) * 0.1,
                downWeight: MLXRandom.normal([64, 32], dtype: .float32) * 0.1
            )
        }
        let rule = try TrainedScaleRule.qwen3Standard(topK: 2)
        var sawLayer2Mismatch = false
        do {
            _ = try MoEExpertGrafter.graft(
                experts: [bundle],
                into: model,
                mode: .gateFPZeroForgetting(),
                trainedScaleRule: rule
            )
        } catch {
            if case .invalidRequestStructure(let details) = error,
               details == "router and switch_mlp expert count mismatch at layer 2" {
                sawLayer2Mismatch = true
            }
        }
        #expect(sawLayer2Mismatch)
        #expect(ParameterFingerprint.capture(of: model).aggregateHash == beforeFP.aggregateHash)
        let layer0GateAfter = try #require(
            Dictionary(uniqueKeysWithValues: model.namedModules())["model.layers.0.mlp.gate"] as? Linear
        )
        #expect(layer0GateAfter.weight.dim(0) == 8)
    }
}

extension W58D7SurgeryXRayDefectTests {
    @Test("SoftDisable collapse guard, ModularExpertScorecard, and ModularExpertLifecyclePipeline fail closed on NaN or negative bounds (DJ-10)")
    func collapseGuardScorecardAndPipelineFailClosedOnNaN() throws {
        let hist = ExpertUtilizationHistogram(
            layerIndex: 0,
            numExperts: 4,
            tokenCount: 10,
            selectionCounts: [5, 5, 0, 0],
            selectionFrequencies: [0.5, 0.5, 0.0, 0.0],
            meanGateWeights: [0.5, 0.5, 0.0, 0.0]
        )
        let cleanInput = CollapseGuardInput(
            beforeHistograms: [0: hist],
            afterHistograms: [0: hist],
            retainedKL: 0.1,
            baselinePerplexity: 10.0,
            overlayPerplexity: 10.5
        )
        let nanKLPolicy = CollapseGuardPolicy(maxAllowedKL: .nan, maxPerplexityRatio: 2.0, minSurvivingEntropyRatio: 0.1)
        #expect(!SoftDisableRoutingMath.evaluateCollapseGuard(policy: nanKLPolicy, input: cleanInput).passed)

        let negInput = CollapseGuardInput(
            beforeHistograms: [0: hist],
            afterHistograms: [0: hist],
            retainedKL: -0.5,
            baselinePerplexity: 10.0,
            overlayPerplexity: -1.0
        )
        #expect(!SoftDisableRoutingMath.evaluateCollapseGuard(policy: CollapseGuardPolicy(), input: negInput).passed)

        let fp = ExpertStageFootprint(parameterCount: 100, memoryBytes: 400, activeExpertsPerLayer: 4)
        let stages = ExpertLifecycleStageKind.allCases.map { stage in
            ExpertStageSnapshot(stage: stage, retainedTaskScores: ["a": 0.9], targetTaskScores: ["t": 0.01], footprint: fp)
        }
        let badThresholds = ExpertScorecardThresholds(
            retainedDrops: RetainedDropLimits(postGraft: .nan),
            targetBounds: TargetErasureLimits()
        )
        #expect(throws: WeightSurgeryError.self) {
            _ = try ModularExpertScorecard.build(modelId: "m", targetSkill: "s", seed: 1, stages: stages, thresholds: badThresholds)
        }

        let manifest = try HardExcisionConfigManifest(
            originalNumExperts: 4,
            numExpertsPerToken: 2,
            excisedExpertIndices: [3],
            scaleRule: .preserveRenorm
        )
        let compaction = HardExcisionCompactionReport(
            manifest: manifest,
            layersCompacted: 1,
            before: ParameterFootprint(parameters: 100, bytes: 400),
            after: ParameterFootprint(parameters: 75, bytes: 300),
            ewuApplied: false
        )
        let okVerdict = ResurrectionGateCore.evaluateVerdict(baselineEnergy: 10.0, postEditEnergy: 0.05, postQuantEnergy: 0.1)
        let receipt = try ModularExpertLifecyclePipeline.finalizeReceipt(
            baseline: BaselineStageAudit(overlayID: "o", footprint: compaction.before, targetRoutingMass: 0.5, retainedPromptCount: 1, targetPromptCount: 1),
            graftManifest: nil,
            softDisable: SoftDisableStageAudit(
                disabledExperts: [3],
                retainedKL: .nan,
                targetRoutingMass: 0.0,
                zeroWeightMutationVerified: true,
                restoreMaxLogitDiff: .nan,
                restoreTop1Parity: true
            ),
            excision: ExcisionStageAudit(
                compactionReport: compaction,
                retainedKL: .nan,
                retainedTop1MatchRate: 1.0,
                targetRoutingMassAfterExcision: 0.0,
                targetActivationDropRatio: 1.0,
                resurrectionVerdict: okVerdict
            ),
            policy: ModularLifecyclePolicy(failClosedOnBudgetExceeded: false)
        )
        #expect(!receipt.withinBudget && receipt.violations.count >= 3)
    }

    @Test("RewardSHAP heads reject 0D tensors cleanly without C++ abort and accept float64 inputs on CPU (DJ-24, DJ-3)")
    func rewardSHAPHeadsHandle0DAndFloat64Safely() throws {
        let scalarHead = ScalarProjectionHead(inputDim: 8, hiddenDim: nil)
        let sarmHead = SARMRewardHead(config: SARMConfig(inputDim: 8, saeDim: 16, sparsityMode: .topK(4)))
        let zeroD = MLXArray(Float(1.0))

        #expect(throws: BasaltError.self) {
            _ = try scalarHead.scoreBatch(hidden: zeroD)
        }
        #expect(throws: BasaltError.self) {
            _ = try sarmHead.scoreBatch(hidden: zeroD)
        }
        let f64Hidden = Device.withDefaultDevice(.cpu) {
            let arr = MLXArray((0 ..< 8).map { Double($0 + 1) * 0.1 }, [1, 8])
            eval(arr)
            return arr
        }
        let out = try scalarHead.scoreBatch(hidden: f64Hidden)
        #expect(out.count == 1 && out[0].score.isFinite)
    }

    @Test("SelfRewrite subspace dedup, overflow-safe buildConstantArray, and float64 SessionTensorRegistry hold (DJ-15, DJ-24, DJ-3)")
    func selfRewriteDuplicatePathsOverflowAndFloat64Registry() throws {
        let protection = try SelfRewriteSubspaceProtection.fromAnchors(
            [[1.0, 0.0, 0.0, 0.0]],
            modulePaths: ["layers.0.mlp", "layers.0.mlp"]
        )
        #expect(protection.perModuleNullspaces.count == 1)

        #expect(throws: TensorRegistryError.self) {
            _ = try SelfRewriteDiagnosticOps.buildConstantArray(
                values: [1.0],
                shape: [1 << 32, 1 << 32],
                key: "overflow_shape"
            )
        }

        let f64Vec = Device.withDefaultDevice(.cpu) {
            let arr = MLXArray([Double(1.0), -2.0, 3.0, -4.0], [4])
            eval(arr)
            return arr
        }
        var registry = SessionTensorRegistry()
        let summary = try registry.register(f64Vec, forKey: "f64_vec")
        #expect(summary.shape == [4] && summary.stats.l2Norm.isFinite)
    }
}

extension W58D7SurgeryXRayDefectTests {
    @Test("AmortizedSHAP validates config and baseline shapes, seeds FastSHAP deterministically, and SurvFD rejects NaN (DJ-16, DJ-30, DJ-10)")
    func amortizedSHAPValidationDeterminismAndSurvFDNaNRejection() throws {
        let x = MLXArray([Float(1.0), 0.5, -0.5, 0.25, -1.0, 0.75], [2, 3])
        let badBaseline = MLXArray.zeros([1, 5], dtype: .float32)
        let linearEval: (MLXArray) -> MLXArray = { arr in
            let w = MLXArray([Float(1.0), -2.0, 0.5], [3, 1])
            return matmul(arr, w).squeezed(axis: -1)
        }

        #expect(throws: BasaltError.self) {
            _ = try AmortizedSHAP1197Engine.trainFastSHAPOnMLXModel(inputs: x, baseline: badBaseline, modelEval: linearEval)
        }
        #expect(throws: BasaltError.self) {
            _ = try AmortizedSHAP1197Engine.trainInstaSHAPOnMLXModel(inputs: x, baseline: badBaseline, modelEval: linearEval)
        }
        let goodBase = MLXArray.zeros([1, 3], dtype: .float32)
        #expect(throws: BasaltError.self) {
            _ = try AmortizedSHAP1197Engine.trainFastSHAPOnMLXModel(
                inputs: x,
                baseline: goodBase,
                config: AmortizedTrainingConfig(epochs: 0),
                modelEval: linearEval
            )
        }
        let cfg = AmortizedTrainingConfig(epochs: 4, learningRate: 0.02, seed: 77)
        let runA = try AmortizedSHAP1197Engine.trainFastSHAPOnMLXModel(inputs: x, baseline: goodBase, config: cfg, modelEval: linearEval)
        let runB = try AmortizedSHAP1197Engine.trainFastSHAPOnMLXModel(inputs: x, baseline: goodBase, config: cfg, modelEval: linearEval)
        #expect(runA.attributions == runB.attributions)

        let kPlan = try KernelSHAPIQ1197Solver.plan(
            featureCount: 14,
            config: KernelSHAPIQConfig(maxOrder: 2, index: .kSII, budget: 64, seed: 7)
        )
        #expect(kPlan.coalitions.count > 2 && kPlan.coalitions.count <= 64)

        let nanHorizon = SurvSHAPIQHorizon1202(
            time: 1.0,
            baselineSurvival: 0.5,
            predictedSurvival: 0.6,
            efficiencyError: 0.0,
            entries: [InteractionEntry(subset: InteractionSubset([0]), value: .nan)]
        )
        #expect(throws: BasaltError.self) {
            _ = try SurvFDSolver1202.decompose(featureLabels: ["f0"], horizons: [nanHorizon])
        }
    }

    @Test("ReversibleTrialReplayMLX, MoEHardExcision, and QuantizedProjectionCodec handle float64 on CPU and reject invalid scale (DJ-3, DJ-5)")
    func float64CPUSafetyAndProjectionScaleGuards() throws {
        let emptyF64 = try TensorBaselineEntry(path: "empty", shape: [0, 4], dtype: .float64, bytes: Data())
        let emptyArr = emptyF64.materializeArray()
        #expect(emptyArr.shape == [0, 4] && emptyArr.dtype == .float64)

        let (f64Valid, f64NaN) = Device.withDefaultDevice(.cpu) {
            let ok = MLXArray([Double(1.0), -2.5, 3.0, 4.0], [2, 2])
            let bad = MLXArray([Double.nan, 1.0, 2.0, 3.0], [2, 2])
            eval(ok, bad)
            return (ok, bad)
        }
        try MoEHardExcision.validateFinite(f64Valid, name: "f64Valid")
        #expect(throws: HardExcisionError.nonFiniteTensor(name: "f64NaN")) {
            try MoEHardExcision.validateFinite(f64NaN, name: "f64NaN")
        }
        let cloned = MoEHardExcision.cloneDetached(f64Valid)
        let copied = QuantizedProjectionCodec.detachedCopy(f64Valid)
        let doubles = QuantizedProjectionCodec.toDoubles(f64Valid)
        #expect(cloned.dtype == .float64 && copied.dtype == .float64 && doubles == [1.0, -2.5, 3.0, 4.0])

        let denseLinear = Linear(weight: MLXArray.ones([4, 32], dtype: .float32), bias: nil)
        let qLinear = QuantizedLinear(denseLinear, groupSize: 32, bits: 4, mode: .affine)
        let extraRows = MLXArray.ones([2, 32], dtype: .float32)
        for badScale: Float in [0.0, .nan, .infinity] {
            #expect(throws: BasaltError.self) {
                _ = try QuantizedProjectionCodec.appendQuantizedLinearRows(
                    base: qLinear,
                    newRows: extraRows,
                    mergedBias: nil,
                    scale: badScale
                )
            }
        }
        let denseSwitch = SwitchLinear(inputDims: 32, outputDims: 4, numExperts: 2, weight: MLXArray.ones([2, 4, 32], dtype: .float32), bias: nil)
        let qSwitch = QuantizedSwitchLinear(denseSwitch, groupSize: 32, bits: 4, mode: .affine)
        let extraSwitch = MLXArray.ones([1, 4, 32], dtype: .float32)
        for badScale: Float in [0.0, .nan, .infinity] {
            #expect(throws: BasaltError.self) {
                _ = try QuantizedProjectionCodec.appendQuantizedSwitchExperts(
                    base: qSwitch,
                    appendedWeights: extraSwitch,
                    mergedBias: nil,
                    scale: badScale
                )
            }
        }
    }
}
