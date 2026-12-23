import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Frontier 2027 M8 Distillation Core Tests")
struct Frontier2027M8DistillationCoreTests {
    @Test("KL handles 0 * -inf as zero and preserves NaN in Double precision")
    func klZeroTimesNegInfAndNaN() throws {
        let zeroInf = try ReActOPSDMath.klDivergenceFromLogProbs(
            pLogProbs: [-.infinity, 0.0],
            qLogProbs: [-.infinity, 0.0]
        )
        #expect(zeroInf == 0.0)

        let supportZero = ReActOPSDMath.supportKLDivergence(
            referenceLogProbs: [-.infinity, 0.0],
            candidateLogProbs: [-.infinity, 0.0]
        )
        #expect(supportZero == 0.0)

        let nanInP = try ReActOPSDMath.klDivergenceFromLogProbs(
            pLogProbs: [.nan, 0.0],
            qLogProbs: [-1.0, 0.0]
        )
        #expect(nanInP.isNaN)

        let nanInQ = try ReActOPSDMath.klDivergenceFromLogProbs(
            pLogProbs: [-.infinity, 0.0],
            qLogProbs: [.nan, 0.0]
        )
        #expect(nanInQ.isNaN)

        let logProbs = try ReActOPSDMath.logSoftmaxDouble([-.infinity, 0.0, 0.0])
        #expect(logProbs[0] == -.infinity)
        #expect(abs(exp(logProbs[1]) - 0.5) < 1e-12)
        let nanSoftmax = try ReActOPSDMath.logSoftmaxDouble([0.0, .nan])
        #expect(nanSoftmax.allSatisfy { $0.isNaN })
    }

    @Test("ReActOPSD builds sign-coded recovery weights and leaves all-zero mask untouched")
    func reactOPSDRoutingAndAllZeroMask() throws {
        let cfg = try ReActOPSDConfig(
            onsetIndex: 1,
            loopGraceTokens: 1,
            recoveryBoost: 1.5,
            baseWeight: 1.0,
            emaDecay: 0.9
        )
        let weights = try ReActOPSDMath.recoveryWeights(
            recoveryMask: [true, true, true, false],
            isStudentGenerated: [true, false, true, true],
            config: cfg
        )
        #expect(weights == [0.0, 1.0, -2.5, 0.0])
        let negDecoded = try ReActOPSDMath.decomposeWeight(-2.5)
        #expect(negDecoded.ceWeight == 0.0 && negDecoded.klWeight == 2.5)

        let initial = ReActOPSDState(stepCount: 0, emaBaseline: 42.0)
        let zeroOut = try ReActOPSDMath.step(
            tokenKLs: [.nan, .infinity],
            rawWeights: [0.0, 0.0],
            state: initial,
            emaDecay: 0.9
        )
        #expect(zeroOut.result.loss == 0.0)
        #expect(zeroOut.result.activeTokenCount == 0)
        #expect(!zeroOut.result.didUpdateBaseline)
        #expect(zeroOut.nextState == initial)
    }

    @Test("ReActOPSD enforces step-0 EMA guard and exact gradAccumSteps == 2 parity")
    func stepZeroEMAAndGradAccumParity() throws {
        let seeded = ReActOPSDState(stepCount: 0, emaBaseline: 99.0)
        #expect(!seeded.hasActiveEMA(decay: 0.8))
        let step0 = try ReActOPSDMath.step(
            tokenKLs: [1.0, 3.0],
            rawWeights: [1.0, 1.0],
            state: seeded,
            emaDecay: 0.8
        )
        #expect(step0.result.loss == 2.0)
        #expect(step0.result.baselineUsed == nil)
        #expect(step0.result.didUpdateBaseline)
        #expect(step0.nextState == ReActOPSDState(stepCount: 1, emaBaseline: 2.0))

        let step1 = try ReActOPSDMath.step(
            tokenKLs: [5.0],
            rawWeights: [-2.0],
            state: step0.nextState,
            emaDecay: 0.8
        )
        #expect(step1.result.baselineUsed == 2.0)
        #expect(abs((step1.nextState.emaBaseline ?? -1.0) - (0.8 * 2.0 + 0.2 * 5.0)) < 1e-12)

        let combined = try ReActOPSDMath.step(
            tokenKLs: [1.0, 3.0, 5.0],
            rawWeights: [1.0, 1.0, -2.0],
            state: ReActOPSDState(),
            emaDecay: nil
        )
        var acc = DistillationGradAccumulator()
        try acc.add(numerator: step0.result.numerator, denominator: step0.result.denominator, activeTokenCount: step0.result.activeTokenCount)
        try acc.add(numerator: step1.result.numerator, denominator: step1.result.denominator, activeTokenCount: step1.result.activeTokenCount)
        #expect(acc.microBatchCount == 2)
        #expect(abs(try acc.finalizedLoss() - combined.result.loss) < 1e-12)
    }

    @Test("ApaKD gates clean base tokens and strictly exempts negative and boosted tokens")
    func apaKDGatingAndExemptions() throws {
        let cfg = try ApaKDConfig(tauPreserve: 0.2, tauAbstain: 2.0, preserveScale: 0.4)
        #expect(cfg.abstainFloor == 0.15)

        let preserve = try ApaKD.gateToken(rawWeight: 1.0, divergenceScore: 0.05, config: cfg)
        #expect(preserve.gate == .preserve && preserve.isCleanBase)
        #expect(preserve.effectiveWeights.ceWeight == 1.0)
        #expect(abs(preserve.effectiveWeights.klWeight - 0.4) < 1e-12)

        let acquire = try ApaKD.gateToken(rawWeight: 1.05, divergenceScore: 1.0, config: cfg)
        #expect(acquire.gate == .acquire && acquire.isCleanBase && acquire.klMultiplier == 1.0)

        let abstain = try ApaKD.gateToken(rawWeight: 0.8, divergenceScore: 3.0, config: cfg)
        #expect(abstain.gate == .abstain && abstain.isCleanBase)
        #expect(abstain.effectiveWeights.ceWeight == 0.8)
        #expect(abs(abstain.effectiveWeights.klWeight - (0.8 * 0.15)) < 1e-12)

        let onPolicy = try ApaKD.gateToken(rawWeight: -1.5, divergenceScore: 5.0, config: cfg)
        #expect(!onPolicy.isCleanBase && onPolicy.klMultiplier == 1.0)
        #expect(onPolicy.effectiveWeights.ceWeight == 0.0)
        #expect(onPolicy.effectiveWeights.klWeight == 1.5)

        let boosted = try ApaKD.gateToken(rawWeight: 2.0, divergenceScore: 0.01, config: cfg)
        #expect(!boosted.isCleanBase && boosted.klMultiplier == 1.0)
        #expect(boosted.effectiveWeights.ceWeight == 2.0)
        #expect(boosted.effectiveWeights.klWeight == 2.0)
    }

    @Test("IMPACT clamps log-ratio before exp and rejects negative mask weights")
    func impactImportanceRatioAndValidation() throws {
        let cfg = try IMPACTConfig(logRatioClip: 20.0)
        let huge = IMPACTCrossTokenizerCore.importanceRatio(logP: 1000.0, logPOld: -1000.0, config: cfg)
        #expect(huge.isFinite && abs(huge - exp(20.0)) < 1e-3)
        let tiny = IMPACTCrossTokenizerCore.importanceRatio(logP: -1000.0, logPOld: 1000.0, config: cfg)
        #expect(tiny.isFinite && abs(tiny - exp(-20.0)) < 1e-12)
        let bothZero = IMPACTCrossTokenizerCore.importanceRatio(logP: -.infinity, logPOld: -.infinity, config: cfg)
        #expect(bothZero == 1.0)
        #expect(IMPACTCrossTokenizerCore.importanceRatio(logP: .nan, logPOld: 0.0, config: cfg).isNaN)

        let weighted = try IMPACTCrossTokenizerCore.weightedImportanceLoss(
            tokenKLs: [.nan, 2.0],
            logP: [0.0, -1.0],
            logPOld: [0.0, -1.0],
            masks: [0.0, 1.0],
            config: cfg
        )
        #expect(weighted.loss == 2.0 && weighted.ratios == [0.0, 1.0])

        #expect(throws: DistillationMathError.self) {
            _ = try IMPACTCrossTokenizerCore.weightedImportanceLoss(
                tokenKLs: [1.0],
                logP: [0.0],
                logPOld: [0.0],
                masks: [-0.5],
                config: cfg
            )
        }
        #expect(throws: DistillationMathError.self) {
            _ = try ReActOPSDConfig(onsetIndex: 0, emaDecay: 1.0)
        }
        #expect(throws: DistillationMathError.self) {
            _ = try ReActOPSDConfig(onsetIndex: 0, recoveryBoost: -0.1)
        }
    }
}

extension Frontier2027M8DistillationCoreTests {
    @Test("IMPACT aligns Unicode prefixes safely across the full DJ-8 matrix")
    func impactUnicodeSafeMatrix() throws {
        let cfg = try IMPACTConfig(caseInsensitivePrefix: true)

        let turkish = IMPACTCrossTokenizerCore.alignPrefix(
            studentPieces: ["\u{0130}s", "tan", "bul"],
            teacherPieces: ["i\u{0307}s", "tan", "bul"],
            config: cfg
        )
        #expect(turkish.matchedPrefix == "\u{0130}stanbul")
        #expect(turkish.studentRemainder.isEmpty && turkish.teacherRemainder.isEmpty)
        #expect(turkish.matchedStudentTokenCount == 3 && turkish.matchedTeacherTokenCount == 3)

        let german = IMPACTCrossTokenizerCore.alignPrefix(
            studentPieces: ["Stra", "ße!"],
            teacherPieces: ["STRA", "SSE?"],
            config: cfg
        )
        #expect(german.matchedPrefix == "Straße")
        #expect(german.studentRemainder == "!" && german.teacherRemainder == "?")

        let nfdNfc = IMPACTCrossTokenizerCore.alignPrefix(
            studentPieces: ["e\u{0301}clair"],
            teacherPieces: ["éclair", "!"],
            config: cfg
        )
        #expect(nfdNfc.matchedPrefix == "e\u{0301}clair")
        #expect(nfdNfc.teacherRemainder == "!")

        let cjk = IMPACTCrossTokenizerCore.alignPrefix(
            studentPieces: ["東京", "タワー"],
            teacherPieces: ["東京", "駅"],
            config: cfg
        )
        #expect(cjk.matchedPrefix == "東京")
        #expect(cjk.studentRemainder == "タワー" && cjk.teacherRemainder == "駅")

        let zwj = IMPACTCrossTokenizerCore.alignPrefix(
            studentPieces: ["👩\u{200D}💻", "ok"],
            teacherPieces: ["👩\u{200D}💻", "no"],
            config: cfg
        )
        #expect(zwj.matchedPrefix == "👩\u{200D}💻")
        #expect(zwj.studentRemainder == "ok" && zwj.teacherRemainder == "no")

        let empty = IMPACTCrossTokenizerCore.alignPrefix(studentPieces: [], teacherPieces: ["abc"], config: cfg)
        #expect(empty.matchedPrefix.isEmpty && empty.teacherRemainder == "abc")
        #expect(IMPACTCrossTokenizerCore.safeSlice("abc", startCharacter: 2, endCharacter: 1) == nil)
        #expect(IMPACTCrossTokenizerCore.safeSlice("abc", startCharacter: -1, endCharacter: 1) == nil)
        #expect(IMPACTCrossTokenizerCore.safeSlice("", startCharacter: 0, endCharacter: 0) == "")
        #expect(IMPACTCrossTokenizerCore.sliceAnchoredPrefix(in: "\u{0130}zmir", prefix: "i\u{0307}z")?.remainder == "mir")
    }
}

@Suite("Frontier 2027 M8 Distillation MLX Tests", .serialized)
struct Frontier2027M8DistillationMLXTests {
    @Test("MLX KL handles 0 * -inf, preserves NaN, and safely masks inactive NaN losses")
    func mlxKLNumericsAndMasking() {
        let logP = MLXArray([-Float.infinity, 0.0, -Float.infinity, 0.0, Float.nan, 0.0]).reshaped(3, 2)
        let logQ = MLXArray([-Float.infinity, 0.0, Float.nan, 0.0, -1.0, 0.0]).reshaped(3, 2)
        let kl = Frontier2027DistillationMLX.tokenKLDivergence(logP: logP, logQ: logQ)
        eval(kl)
        let values = kl.asArray(Float.self)
        #expect(values[0] == 0.0)
        #expect(values[1].isNaN)
        #expect(values[2].isNaN)

        let masked = Frontier2027DistillationMLX.maskedWeightedMean(
            tokenKL: MLXArray([Float.nan, 2.5, 4.0]),
            weights: MLXArray([Float(0.0), 1.0, 0.0])
        )
        eval(masked.loss, masked.numerator, masked.denominator)
        #expect(masked.loss.item(Float.self) == 2.5)
        #expect(masked.denominator.item(Float.self) == 1.0)

        let allZero = Frontier2027DistillationMLX.maskedWeightedMean(
            tokenKL: MLXArray([Float.nan, Float.infinity]),
            weights: MLXArray([Float(0.0), 0.0])
        )
        eval(allZero.loss)
        #expect(allZero.loss.item(Float.self) == 0.0)
    }

    @Test("MLX ApaKD and IMPACT match CPU gating and ratio clamping")
    func mlxApaKDAndIMPACT() throws {
        let cfg = try ApaKDConfig(tauPreserve: 0.2, tauAbstain: 2.0, preserveScale: 0.5)
        let raw = MLXArray([Float(-1.5), 1.0, 1.0, 2.0, 0.0])
        let div = MLXArray([Float(5.0), 0.05, 3.0, 0.01, 3.0])
        let gated = Frontier2027DistillationMLX.apaKDWeights(rawWeights: raw, divergenceScores: div, config: cfg)
        eval(gated.ceWeights, gated.klWeights)
        let ce = gated.ceWeights.asArray(Float.self)
        let kl = gated.klWeights.asArray(Float.self)
        #expect(ce == [0.0, 1.0, 1.0, 2.0, 0.0])
        #expect(abs(kl[0] - 1.5) < 1e-5)
        #expect(abs(kl[1] - 0.5) < 1e-5)
        #expect(abs(kl[2] - 0.15) < 1e-5)
        #expect(abs(kl[3] - 2.0) < 1e-5)
        #expect(kl[4] == 0.0)

        let ratios = Frontier2027DistillationMLX.impactImportanceRatio(
            logP: MLXArray([Float(1000.0), -1000.0, -Float.infinity]),
            logPOld: MLXArray([Float(-1000.0), 1000.0, -Float.infinity]),
            logRatioClip: 20.0
        )
        eval(ratios)
        let rVals = ratios.asArray(Float.self)
        #expect(abs(rVals[0] - exp(Float(20.0))) < 1e3)
        #expect(abs(rVals[1] - exp(Float(-20.0))) < 1e-6)
        #expect(rVals[2] == 1.0)
        let nanApa = Frontier2027DistillationMLX.apaKDWeights(
            rawWeights: MLXArray([Float(1.0)]),
            divergenceScores: MLXArray([Float.nan]),
            config: try ApaKDConfig(tauPreserve: 0.85, tauAbstain: 3.8)
        )
        eval(nanApa.klWeights)
        #expect(nanApa.klWeights.item(Float.self).isNaN)
        let nanMean = Frontier2027DistillationMLX.maskedWeightedMean(
            tokenKL: MLXArray([Float(1.0), 2.0]),
            weights: MLXArray([Float.nan, 1.0])
        )
        eval(nanMean.loss)
        #expect(nanMean.loss.item(Float.self).isNaN)
        let hugeClip = Frontier2027DistillationMLX.impactImportanceRatio(
            logP: MLXArray([Float(100.0)]),
            logPOld: MLXArray([Float(0.0)]),
            logRatioClip: 100.0
        )
        eval(hugeClip)
        #expect(hugeClip.item(Float.self).isFinite)
    }

    @Test("PHOTON forward and valueAndGrad stay finite with sequence padding and restore training mode")
    func photonForwardAndGradFinite() throws {
        let photon = try #require(try TinyModel.make(.photon) as? PHOTONModel)
        photon.train(false)
        let tokens = MLXArray([Int32(1), 2, 3, 4, 5]).reshaped(1, 5)
        let teacherLogits = MLXRandom.normal(
            [1, 5, photon.vocabularySize],
            dtype: .float32,
            key: MLXRandom.key(1715)
        )
        eval(teacherLogits)
        let weights = MLXArray([Float(-1.0), 1.0, 0.0, 2.0, 1.0]).reshaped(1, 5)
        let batch = Frontier2027DistillationBatch(
            inputs: tokens,
            teacherLogits: teacherLogits,
            rawWeights: weights
        )
        let result = try Frontier2027DistillationMLX.distillationStep(model: photon, batch: batch)
        #expect(result.paddedWidth >= max(8, photon.compressionRatio))
        #expect(result.paddedWidth.isMultiple(of: 8))
        #expect(result.lossValue.isFinite)
        #expect(result.gradientCount > 0)
        #expect(result.hasFiniteGradients)
        #expect(!photon.training)
    }

    @Test("Qwen3Small forward and valueAndGrad stay finite and restore training mode")
    func qwen3SmallForwardAndGradFinite() throws {
        let model = try TinyModel.make(.qwen3Small)
        let module = model as Module
        module.train(false)
        let tokens = MLXArray([Int32(1), 2, 3, 4, 5, 6, 7, 8]).reshaped(1, 8)
        let teacherLogits = MLXRandom.normal(
            [1, 8, 256],
            dtype: .float32,
            key: MLXRandom.key(1716)
        )
        eval(teacherLogits)
        let weights = MLXArray([Float(1.0), -1.5, 0.0, 1.0, 2.0, 1.0, 0.0, 1.0]).reshaped(1, 8)
        let batch = Frontier2027DistillationBatch(
            inputs: tokens,
            teacherLogits: teacherLogits,
            rawWeights: weights
        )
        let result = try Frontier2027DistillationMLX.distillationStep(model: model, batch: batch)
        #expect(result.paddedWidth == 8)
        #expect(result.lossValue.isFinite)
        #expect(result.gradientCount > 0)
        #expect(result.hasFiniteGradients)
        #expect(!module.training)
    }
}

extension Frontier2027M8DistillationMLXTests {
    @Test("Distillation step rejects mismatched or empty vocab and overflowing alignments before forward/grad")
    func rejectsVocabMismatchAndAlignmentOverflow() throws {
        let qwen = try TinyModel.make(.qwen3Small)
        let tokens = MLXArray([Int32(1), 2, 3, 4, 5, 6, 7, 8]).reshaped(1, 8)
        let weights = MLXArray.ones([1, 8], dtype: .float32)
        for badVocab in [0, 1, 255] {
            let badTeacher = MLXArray.zeros([1, 8, badVocab], dtype: .float32)
            let batch = Frontier2027DistillationBatch(inputs: tokens, teacherLogits: badTeacher, rawWeights: weights)
            #expect(throws: DistillationMathError.self) {
                _ = try Frontier2027DistillationMLX.distillationStep(model: qwen, batch: batch)
            }
        }
        let photon = try #require(try TinyModel.make(.photon) as? PHOTONModel)
        let badPhotonTeacher = MLXArray.zeros([1, 8, photon.vocabularySize - 1], dtype: .float32)
        #expect(throws: DistillationMathError.self) {
            _ = try Frontier2027DistillationMLX.distillationStep(
                model: photon,
                batch: Frontier2027DistillationBatch(inputs: tokens, teacherLogits: badPhotonTeacher, rawWeights: weights)
            )
        }
        let validTeacher = MLXArray.zeros([1, 8, 256], dtype: .float32)
        #expect(throws: DistillationMathError.self) {
            _ = try Frontier2027DistillationMLX.alignedSequenceWidth(length: 8, alignment: Int.max)
        }
        #expect(throws: DistillationMathError.self) {
            _ = try Frontier2027DistillationMLX.alignedSequenceWidth(length: Int.max, alignment: 8)
        }
        #expect(throws: DistillationMathError.self) {
            _ = try Frontier2027DistillationMLX.alignedSequenceWidth(length: 0, alignment: 8)
        }
        #expect(throws: DistillationMathError.self) {
            _ = try Frontier2027DistillationMLX.alignedSequenceWidth(length: 8, alignment: 0)
        }
        #expect(throws: DistillationMathError.self) {
            _ = try Frontier2027DistillationMLX.alignedSequenceWidth(length: 8, alignment: 2_000_000)
        }
        #expect(throws: DistillationMathError.self) {
            _ = try Frontier2027DistillationMLX.distillationStep(
                model: qwen,
                batch: Frontier2027DistillationBatch(
                    inputs: tokens,
                    teacherLogits: validTeacher,
                    rawWeights: weights,
                    alignment: Int.max
                )
            )
        }
    }

    @Test("Two microbatches with unequal masks match combined batch loss and parameter gradients")
    func twoMicrobatchUnequalMaskGradientParity() throws {
        let model = try TinyModel.make(.qwen3Small)
        let module = model as Module
        module.train(false)
        let inputs = MLXArray([
            Int32(1), 2, 3, 4, 5, 6, 7, 8,
            Int32(8), 7, 6, 5, 4, 3, 2, 1,
        ]).reshaped(2, 8)
        let teacherLogits = MLXRandom.normal([2, 8, 256], dtype: .float32, key: MLXRandom.key(1721))
        let rawWeights = MLXArray([
            Float(1.0), 0.0, -2.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            Float(0.0), 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
        ]).reshaped(2, 8)
        eval(teacherLogits)
        let gradFn = valueAndGrad(model: module) { _, arrays in
            let logits = model(arrays[0], cache: nil)
            let result = Frontier2027DistillationMLX.distillationBatchLoss(
                studentLogits: logits,
                teacherLogits: arrays[1],
                rawWeights: arrays[2]
            )
            return [result.loss, stopGradient(result.denominator)]
        }
        let (combVals, combGrads) = gradFn(module, [inputs, stopGradient(teacherLogits), rawWeights])
        let (v0, g0) = gradFn(module, [inputs[0 ..< 1, 0...], stopGradient(teacherLogits[0 ..< 1, 0..., 0...]), rawWeights[0 ..< 1, 0...]])
        let (v1, g1) = gradFn(module, [inputs[1 ..< 2, 0...], stopGradient(teacherLogits[1 ..< 2, 0..., 0...]), rawWeights[1 ..< 2, 0...]])
        eval(combVals[0], v0[0], v0[1], v1[0], v1[1])
        let d0 = v0[1].item(Float.self)
        let d1 = v1[1].item(Float.self)
        let totalD = d0 + d1
        #expect(d0 == 3.0 && d1 == 1.0)
        let accLoss = (d0 * v0[0].item(Float.self) + d1 * v1[0].item(Float.self)) / totalD
        #expect(abs(accLoss - combVals[0].item(Float.self)) < 1e-4)
        let flatComb = Dictionary(uniqueKeysWithValues: combGrads.flattened())
        let flat0 = Dictionary(uniqueKeysWithValues: g0.flattened())
        let flat1 = Dictionary(uniqueKeysWithValues: g1.flattened())
        #expect(!flatComb.isEmpty)
        for (key, targetGrad) in flatComb {
            let g0Val = try #require(flat0[key])
            let g1Val = try #require(flat1[key])
            let lhs = (MLXArray(d0) * g0Val + MLXArray(d1) * g1Val) / MLXArray(totalD)
            let diff = abs(lhs - targetGrad).max()
            eval(diff)
            #expect(diff.item(Float.self) < 1e-3, "Gradient mismatch at \(key)")
        }
    }
}
