import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltInference

@Suite("Frontier 2027 M8 RLVR and FLSS Core Tests")
struct Frontier2027M8RLVRAndFLSSCoreTests {
    @Test("APEX normalizes constant, offset-constant, and single-element groups to exact zeros")
    func apexZeroVarianceGroups() throws {
        let constant = try APEXAdvantageCore.computeAdvantages(rewards: [3.0, 3.0, 3.0])
        #expect(constant.advantages == [0.0, 0.0, 0.0])
        #expect(constant.skippedZeroVariance)

        let offsetConstant = try APEXAdvantageCore.computeAdvantages(rewards: [1e7, 1e7, 1e7])
        #expect(offsetConstant.advantages == [0.0, 0.0, 0.0])
        #expect(offsetConstant.groupMean == 1e7)
        #expect(offsetConstant.skippedZeroVariance)

        let single = try APEXAdvantageCore.computeAdvantages(rewards: [42.0])
        #expect(single.advantages == [0.0])
        #expect(single.skippedZeroVariance)
    }

    @Test("APEX guards step 0 EMA initialization and blends starting at step 1")
    func apexStepZeroEMAGuard() throws {
        let config = APEXConfig(emaDecay: 0.9, advantageClip: 5.0, entropyBonusWeight: 0.1)
        let staleInitial = APEXCurriculumState(stepCount: 0, emaMeanReward: 999.0, emaVariance: 888.0)
        let step0 = try APEXAdvantageCore.computeAdvantages(
            rewards: [0.0, 2.0],
            entropies: [1.0, 1.0],
            state: staleInitial,
            config: config
        )
        #expect(abs(step0.nextState.emaMeanReward - 1.1) < 1e-12)
        #expect(abs(step0.nextState.emaVariance - 1.0) < 1e-12)
        #expect(step0.nextState.stepCount == 1)

        let step1 = try APEXAdvantageCore.computeAdvantages(
            rewards: [10.0, 12.0],
            state: step0.nextState,
            config: config
        )
        #expect(abs(step1.nextState.emaMeanReward - (0.9 * 1.1 + 0.1 * 11.0)) < 1e-12)
        #expect(step1.nextState.stepCount == 2)
    }

    @Test("APEX and FORGE reuse RLVRRewardChannel and GDPO for multi-criterion signals")
    func multiCriterionGDPOAndFORGE() throws {
        let rows: [[RLVRRewardChannel]] = [
            [
                RLVRRewardChannel(name: "accuracy", value: 1.0, weight: 1.0),
                RLVRRewardChannel(name: "format", value: 0.0, weight: 0.5),
            ],
            [
                RLVRRewardChannel(name: "accuracy", value: 0.0, weight: 1.0),
                RLVRRewardChannel(name: "format", value: 1.0, weight: 0.5),
            ],
        ]
        let apexAdv = try APEXAdvantageCore.computeMultiCriterionAdvantages(channelRows: rows)
        #expect(apexAdv.count == 2)
        #expect(apexAdv[0] > 0 && apexAdv[1] < 0)

        let forge = try FORGERewardCore.combineAndNormalize(
            channelRows: rows,
            lengths: [100, 1024],
            config: FORGEConfig(lengthPenaltyWeight: 0.25, targetLength: 512, minCriterionWeight: 0.6)
        )
        #expect(forge.effectiveChannelWeights["format"] == 0.0)
        #expect(forge.effectiveChannelWeights["accuracy"] == 1.0)
        #expect(forge.doubleAdvantages[0] > 0 && forge.doubleAdvantages[1] < 0)
        #expect(forge.scalarRewards[1] < 0.0)

        let offsetRows: [[RLVRRewardChannel]] = [
            [RLVRRewardChannel(name: "r", value: 1e7, weight: 1.0)],
            [RLVRRewardChannel(name: "r", value: 1e7, weight: 1.0)],
        ]
        let offsetForge = try FORGERewardCore.combineAndNormalize(channelRows: offsetRows)
        #expect(offsetForge.doubleAdvantages == [0.0, 0.0])
        #expect(offsetForge.advantages == [0.0, 0.0])
    }

    @Test("CGS filters constant and offset-constant groups and guards difficulty EMA at step 0")
    func cgsSelectionAndEMA() throws {
        let selected = try CGSSelectionCore.selectActiveGroups(
            groups: [
                (id: "const", rewards: [1e7, 1e7], passFlags: [true, true]),
                (id: "mixed_mid", rewards: [0.0, 1.0, 0.0, 1.0], passFlags: [false, true, false, true]),
                (id: "mixed_skew", rewards: [0.0, 1.0, 1.0, 1.0], passFlags: [false, true, true, true]),
            ],
            maxSelected: 2
        )
        #expect(selected.count == 2)
        #expect(selected[0].groupId == "mixed_mid")
        #expect(selected[1].groupId == "mixed_skew")

        let ema0 = try CGSSelectionCore.updateDifficultyEMA(currentEMA: 0.99, stepCount: 0, observedPassRate: 0.4, decay: 0.9)
        #expect(ema0.ema == 0.4 && ema0.nextStepCount == 1)
        let ema1 = try CGSSelectionCore.updateDifficultyEMA(currentEMA: ema0.ema, stepCount: ema0.nextStepCount, observedPassRate: 0.8, decay: 0.9)
        #expect(abs(ema1.ema - 0.44) < 1e-12 && ema1.nextStepCount == 2)
    }

    @Test("Validation errors emit localized descriptions for bad core inputs")
    func coreValidationErrors() {
        #expect(throws: RLTrajectoryMathError.emptyInput("rewards")) {
            _ = try APEXAdvantageCore.computeAdvantages(rewards: [])
        }
        #expect(throws: RLTrajectoryMathError.nonFiniteInput("rewards")) {
            _ = try APEXAdvantageCore.computeAdvantages(rewards: [1.0, .nan])
        }
        #expect(throws: RLTrajectoryMathError.self) {
            _ = try APEXAdvantageCore.computeAdvantages(rewards: [1.0, 2.0], config: APEXConfig(stdFloor: 1e-15))
        }
        #expect(throws: RLTrajectoryMathError.dimensionMismatch(expected: "2", actual: "1")) {
            _ = try CGSSelectionCore.scoreGroup(groupId: "bad", rewards: [0.0, 1.0], passFlags: [true])
        }
        #expect(throws: RLTrajectoryMathError.insufficientTrajectorySteps(required: 2, actual: 1)) {
            _ = try FLSSTrajectoryCore.analyzeTrajectory(steps: [[1.0, 2.0]])
        }
        #expect(RLTrajectoryMathError.zeroMatrix("delta").errorDescription?.contains("delta") == true)
        #expect(RLTrajectoryMathError.svdComputationFailed("bad").errorDescription?.contains("bad") == true)
    }
}

extension Frontier2027M8RLVRAndFLSSCoreTests {
    @Test("PROF Pass@k validates bounds and stays finite at n=5000 c=2500 k=500")
    func profPassAtKPrecisionAndValidation() throws {
        #expect(throws: RLTrajectoryMathError.invalidPassAtKParameters(n: 0, c: 0, k: 1)) {
            _ = try PROFEvaluatorCore.passAtK(n: 0, c: 0, k: 1)
        }
        #expect(throws: RLTrajectoryMathError.invalidPassAtKParameters(n: 3, c: 1, k: 5)) {
            _ = try PROFEvaluatorCore.passAtK(n: 3, c: 1, k: 5)
        }
        #expect(throws: RLTrajectoryMathError.invalidPassAtKParameters(n: 4, c: 5, k: 2)) {
            _ = try PROFEvaluatorCore.passAtK(n: 4, c: 5, k: 2)
        }
        #expect(throws: RLTrajectoryMathError.invalidPassAtKParameters(n: 4, c: -1, k: 2)) {
            _ = try PROFEvaluatorCore.passAtK(n: 4, c: -1, k: 2)
        }
        #expect(try PROFEvaluatorCore.passAtK(n: 10, c: 0, k: 3) == 0.0)
        #expect(try PROFEvaluatorCore.passAtK(n: 10, c: 8, k: 3) == 1.0)

        let huge = try PROFEvaluatorCore.evaluate(n: 5000, c: 2500, k: 500)
        #expect(huge.passAtK.isFinite && huge.passAtK == 1.0)
        #expect(huge.passPowerK.isFinite && huge.passPowerK >= 0.0 && huge.passPowerK <= 1.0)

        let mid = try PROFEvaluatorCore.evaluate(n: 100, c: 50, k: 2)
        let expectedAt2 = 1.0 - (50.0 / 100.0) * (49.0 / 99.0)
        #expect(abs(mid.passAtK - expectedAt2) < 1e-12)
        #expect(abs(mid.passPowerK - 0.25) < 1e-12)
    }

    @Test("PROF paired significance and JSON codec round-trip inf, -inf, and nan")
    func profSignificanceAndNonConformingJSON() throws {
        let identical = try PROFEvaluatorCore.pairedSignificance(baseline: [0.2, 0.4, 0.6], candidate: [0.2, 0.4, 0.6])
        #expect(!identical.isSignificant && identical.zScore == 0.0 && identical.twoSidedPValue == 1.0)

        let improved = try PROFEvaluatorCore.pairedSignificance(
            baseline: [0.1, 0.2, 0.1, 0.2, 0.1, 0.2],
            candidate: [0.8, 0.7, 0.9, 0.8, 0.8, 0.9]
        )
        #expect(improved.isSignificant && improved.twoSidedPValue < 0.01)

        let constGain = try PROFEvaluatorCore.pairedSignificance(baseline: [0.0, 0.0, 0.0], candidate: [0.5, 0.5, 0.5])
        #expect(constGain.isSignificant && constGain.zScore == .infinity)
        let encodedSig = try RLTrajectoryJSONCodec.encode(constGain)
        let decodedSig = try RLTrajectoryJSONCodec.decode(PROFPairedSignificance.self, from: encodedSig)
        #expect(decodedSig.zScore == .infinity && decodedSig.isSignificant)

        struct FloatProbe: Codable {
            let pos: Double
            let neg: Double
            let nanVal: Double
        }
        let encoded = try RLTrajectoryJSONCodec.encode(FloatProbe(pos: .infinity, neg: -.infinity, nanVal: .nan))
        let text = try #require(String(data: encoded, encoding: .utf8))
        #expect(text.contains("\"inf\"") && text.contains("\"-inf\"") && text.contains("\"nan\""))
        let decoded = try RLTrajectoryJSONCodec.decode(FloatProbe.self, from: encoded)
        #expect(decoded.pos == .infinity && decoded.neg == -.infinity && decoded.nanVal.isNaN)
    }

    @Test("DeltaSteeringCore plans zero short-circuit, extreme pre-scaling, and rank filtering")
    func deltaSteeringCorePlanning() throws {
        let zeroPlan = try DeltaSteeringCore.prepareSVD(matrix: Array(repeating: 0.0, count: 6), rows: 2, cols: 3)
        #expect(zeroPlan.shouldShortCircuitZero && zeroPlan.preScaleFactor == 1.0)

        let tinyPlan = try DeltaSteeringCore.prepareSVD(matrix: [1e-14, 0.0, 0.0, 0.0], rows: 2, cols: 2)
        #expect(tinyPlan.shouldShortCircuitZero)

        let largePlan = try DeltaSteeringCore.prepareSVD(matrix: [1e22, 0.0, 0.0, 2e22], rows: 2, cols: 2)
        #expect(!largePlan.shouldShortCircuitZero && largePlan.scaleDivisor == 2e22)

        let noFloor = DeltaSteeringConfig(absTol: 0.0, relTol: 1e-6, minFrobeniusNorm: 0.0)
        let smallPlan = try DeltaSteeringCore.prepareSVD(matrix: [1e-22, 0.0, 0.0, 0.0], rows: 2, cols: 2, config: noFloor)
        #expect(!smallPlan.shouldShortCircuitZero && smallPlan.scaleDivisor == 1e-22)

        let filtered = try DeltaSteeringCore.filterSingularValues([10.0, 1e-8, 0.0])
        #expect(filtered.effectiveRank == 1 && abs(filtered.explainedVarianceRatio - 1.0) < 1e-12)

        let zeroDecomp = try DeltaSteeringCore.buildDecomposition(
            u: [1.0, 0.0], v: [0.0, 1.0], rawSingularValues: [0.0], scaleDivisor: 1.0
        )
        #expect(zeroDecomp.isZeroDelta)
        #expect(try zeroDecomp.apply(to: [3.0, 4.0]) == [0.0, 0.0])
    }

    @Test("FLSS skips zero segments, clamps acos near 1, and projects gradients with savings")
    func flssCoreSafetyAndProjection() throws {
        let zeroCos = try FLSSTrajectoryCore.safeCosineSimilarity([0.0, 0.0, 0.0], [1.0, 2.0, 3.0])
        #expect(zeroCos.skippedZero && zeroCos.cosine == 0.0)

        let clampedPos = try FLSSTrajectoryCore.safeTurningAngleRadians(cosine: 1.0 + 1e-16)
        let clampedNeg = try FLSSTrajectoryCore.safeTurningAngleRadians(cosine: -1.0 - 1e-16)
        #expect(clampedPos == 0.0 && clampedPos.isFinite)
        #expect(abs(clampedNeg - .pi) < 1e-15 && clampedNeg.isFinite)

        let metrics = try FLSSTrajectoryCore.analyzeTrajectory(steps: [
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0, 0.0],
            [4.0, 0.0, 0.0, 0.0],
        ])
        #expect(metrics.skippedZeroSegments == 1)
        #expect(metrics.stepTurningAnglesRadians.allSatisfy { $0.isFinite })
        #expect(metrics.tortuosity == 1.0)

        let steps: [[Double]] = [
            Array(repeating: 0.0, count: 16),
            [1.0] + Array(repeating: 0.0, count: 15),
            [1.0, 1.0] + Array(repeating: 0.0, count: 14),
        ]
        var grad = Array(repeating: 0.0, count: 16)
        grad[0] = 3.0
        grad[1] = -4.0
        let segments = try FLSSTrajectoryCore.displacementSegments(steps: steps)
        let proj = try FLSSTrajectoryCore.projectGradient(grad, basis: segments, config: FLSSConfig(targetRank: 2))
        #expect(proj.retainedBasisCount == 2)
        #expect(proj.relativeResidual < 1e-12)
        #expect(proj.communicationSavingsFraction >= 0.8)
    }
}

@Suite("Frontier 2027 M8 RLVR and FLSS MLX Tests", .serialized)
struct Frontier2027M8RLVRAndFLSSMLXTests {
    @Test("DeltaSteeringMLX short-circuits zero matrices and matches PHOTON rank-1 transfer")
    func deltaSteeringMLXPhotonParity() throws {
        let photon = try #require(try TinyModel.make(.photon) as? PHOTONModel)
        photon.train(false)
        let linear = try #require(photon.namedModules().compactMap { $0.1 as? Linear }.first)
        let outDim = linear.weight.dim(0)
        let inDim = linear.weight.dim(1)

        let zeroDecomp = try DeltaSteeringMLX.decomposeRank1(MLXArray.zeros([outDim, inDim], dtype: .float32))
        #expect(zeroDecomp.isZeroDelta && zeroDecomp.sigma == 0.0 && zeroDecomp.effectiveRank == 0)
        #expect(zeroDecomp.u.allSatisfy { $0 == 0.0 } && zeroDecomp.v.allSatisfy { $0 == 0.0 })

        let uRaw = MLXRandom.normal([outDim, 1], dtype: .float32, key: MLXRandom.key(17191))
        let vRaw = MLXRandom.normal([1, inDim], dtype: .float32, key: MLXRandom.key(17192))
        let delta = MLX.matmul(uRaw, vRaw) * Float(2.5)
        let x = MLXRandom.normal([2, 3, inDim], dtype: .float32, key: MLXRandom.key(17193))
        eval(delta, x)

        let decomp = try DeltaSteeringMLX.decomposeRank1(delta)
        #expect(!decomp.isZeroDelta && decomp.effectiveRank == 1)
        #expect(abs(decomp.explainedVarianceRatio - 1.0) < 1e-5)

        let ref = MLX.matmul(x, delta.T) * Float(0.75)
        let got = try DeltaSteeringMLX.applyRank1Steering(x, decomposition: decomp, strength: 0.75)
        eval(ref, got)
        #expect(abs(ref - got).max().item(Float.self) < 1e-4)

        let zeroApplied = try DeltaSteeringMLX.applyRank1Steering(x, decomposition: decomp, strength: 0.0)
        eval(zeroApplied)
        #expect(abs(zeroApplied).max().item(Float.self) == 0.0)
    }

    @Test("DeltaSteeringMLX handles extreme pre-scaling without overflow or underflow")
    func deltaSteeringMLXExtremeScales() throws {
        let huge = MLXArray([Float(1e22), 0.0, 0.0, Float(2e22)], [2, 2])
        let hugeDecomp = try DeltaSteeringMLX.decomposeRank1(huge)
        #expect(!hugeDecomp.isZeroDelta && hugeDecomp.sigma.isFinite)
        #expect(abs(hugeDecomp.sigma - 2e22) / 2e22 < 1e-5)

        let noFloor = DeltaSteeringConfig(absTol: 0.0, relTol: 1e-6, minFrobeniusNorm: 0.0)
        let tiny = MLXArray([Float(1e-22), 0.0, 0.0, 0.0], [2, 2])
        let tinyDecomp = try DeltaSteeringMLX.decomposeRank1(tiny, config: noFloor)
        #expect(!tinyDecomp.isZeroDelta && tinyDecomp.sigma.isFinite)
        #expect(abs(tinyDecomp.sigma - 1e-22) / 1e-22 < 1e-5)

        #expect(throws: RLTrajectoryMathError.dimensionMismatch(expected: "2D matrix [rows, cols]", actual: "[4]")) {
            _ = try DeltaSteeringMLX.decomposeRank1(MLXArray([Float(1), 2, 3, 4]))
        }
        #expect(throws: RLTrajectoryMathError.nonFiniteInput("matrix")) {
            _ = try DeltaSteeringMLX.decomposeRank1(MLXArray([Float.nan, 0, 0, 1], [2, 2]))
        }
    }

    @Test("FLSSProjectionMLX recovers low-rank gradients on PHOTON weights and APEX MLX matches core")
    func flssAndAPEXMLXParity() throws {
        let photon = try #require(try TinyModel.make(.photon) as? PHOTONModel)
        photon.train(false)
        let linear = try #require(photon.namedModules().compactMap { $0.1 as? Linear }.first)
        let w0 = linear.weight.asType(.float32)
        let dir1 = MLXRandom.normal(w0.shape, dtype: .float32, key: MLXRandom.key(17194))
        let dir2 = MLXRandom.normal(w0.shape, dtype: .float32, key: MLXRandom.key(17195))
        let w1 = w0 + dir1
        let w2 = w1 + dir2
        let grad = dir1 * Float(1.5) - dir2 * Float(0.7)
        eval(w0, w1, w2, grad)

        let metrics = try FLSSProjectionMLX.analyzeTrajectory([w0, w1, w2])
        #expect(metrics.stepCount == 3 && metrics.pathLength > 0.0)
        #expect(metrics.stepTurningAnglesRadians.allSatisfy { $0.isFinite })

        let projected = try FLSSProjectionMLX.projectGradient(
            grad,
            trajectorySteps: [w0, w1, w2],
            config: FLSSConfig(targetRank: 2)
        )
        eval(projected.reconstructed)
        #expect(projected.summary.retainedBasisCount == 2)
        #expect(projected.summary.communicationSavingsFraction > 0.8)
        #expect(abs(projected.reconstructed - grad).max().item(Float.self) < 1e-4)

        let constRewards = MLXArray([Float(1e7), Float(1e7), Float(1e7)])
        let apexOut = try APEXGroupAdvantageMLX.normalize(rewards: constRewards)
        eval(apexOut.advantages)
        #expect(apexOut.result.skippedZeroVariance)
        #expect(apexOut.advantages.asArray(Float.self) == [0.0, 0.0, 0.0])

        #expect(throws: RLTrajectoryMathError.insufficientTrajectorySteps(required: 2, actual: 1)) {
            _ = try FLSSProjectionMLX.projectGradient(grad, trajectorySteps: [w0])
        }
        #expect(throws: RLTrajectoryMathError.nonFiniteInput("vectorNorm")) {
            _ = try FLSSTrajectoryCore.safeNorm([1.5e308, 1.5e308])
        }
        let extreme = try RLVRGroupMath.centeredMeanAndVariance([1e308, -1e308])
        #expect(extreme.mean == 0.0 && extreme.std.isFinite)
        let nonConst = try APEXGroupAdvantageMLX.normalize(rewards: MLXArray([Float(1.0), 2.0, 3.0, 4.0]))
        eval(nonConst.advantages)
        #expect(!nonConst.result.skippedZeroVariance)
        let cpuAdv = try APEXAdvantageCore.computeAdvantages(rewards: [1.0, 2.0, 3.0, 4.0]).advantages
        for (a, b) in zip(nonConst.advantages.asArray(Float.self), cpuAdv) {
            #expect(abs(Double(a) - b) < 1e-4)
        }
        let hugeDecomp = try DeltaSteeringCore.buildDecomposition(
            u: [1.0, 0.0], v: [1.0, 0.0], rawSingularValues: [1e50], scaleDivisor: 1.0
        )
        #expect(throws: RLTrajectoryMathError.nonFiniteInput("steeringCoefficient")) {
            _ = try DeltaSteeringMLX.applyRank1Steering(MLXArray([Float(0.0), 1.0]), decomposition: hugeDecomp, strength: 1.0)
        }
    }
}
