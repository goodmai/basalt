import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXOptimizers
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("PHOTON Turbo curriculum, Rho-1 selector, and memory estimator (#1351)")
struct PHOTONTurboScheduleTests {
    @Test("Maps progress across Stage 1, Stage 2, Stage 3 and WSD warmup-stable-decay LR curve")
    func stageProgressionAndWSDSchedule() throws {
        let cfg = try PHOTONConfiguration(
            vocabSize: 256,
            levels: 2,
            chunkFactors: [4, 4],
            conditioningLengths: [2, 2],
            recursiveLossAlpha: 0.3
        ).validated()

        #expect(PHOTONTurboScheduleCore.stageForProgress(0.0) == .stage1CodecWarmup)
        #expect(PHOTONTurboScheduleCore.stageForProgress(0.09) == .stage1CodecWarmup)
        #expect(PHOTONTurboScheduleCore.stageForProgress(0.10) == .stage2LatentJEPA)
        #expect(PHOTONTurboScheduleCore.stageForProgress(0.49) == .stage2LatentJEPA)
        #expect(PHOTONTurboScheduleCore.stageForProgress(0.50) == .stage3Rho1Decode)
        #expect(PHOTONTurboScheduleCore.stageForProgress(1.0) == .stage3Rho1Decode)

        let p0 = PHOTONTurboScheduleCore.stepPlan(for: .stage0TeacherCache, configuration: cfg)
        #expect(p0.trunkFrozen && p0.codecFrozen && p0.lmHeadFrozen)
        #expect(p0.usesLMHead == false && p0.usesLocalDecoder == false)

        let p1 = PHOTONTurboScheduleCore.stepPlan(for: .stage1CodecWarmup, configuration: cfg, progress: 0.25)
        #expect(p1.trunkFrozen == true && p1.codecFrozen == false && p1.lmHeadFrozen == true)
        #expect(p1.usesLMHead == true && p1.klWeight == 1 && p1.jepaWeight == 0)
        #expect(abs(p1.recursiveConsistencyWeight - 0.3) < 1e-6)

        let p2 = PHOTONTurboScheduleCore.stepPlan(for: .stage2LatentJEPA, configuration: cfg, progress: 0.25)
        #expect(p2.trunkFrozen == false && p2.codecFrozen == true && p2.lmHeadFrozen == true)
        #expect(p2.usesLMHead == false && p2.usesLocalDecoder == false)
        #expect(p2.klWeight == 0 && p2.jepaWeight == 1 && p2.recursiveConsistencyWeight == 0)

        let p3 = PHOTONTurboScheduleCore.stepPlan(for: .stage3Rho1Decode, configuration: cfg, progress: 0.5)
        #expect(p3.trunkFrozen == false && p3.codecFrozen == false && p3.lmHeadFrozen == false)
        #expect(p3.usesLMHead == true && p3.rho1KeepFraction == 0.5 && p3.boundaryProtected == true)

        #expect(PHOTONTurboScheduleCore.wsdLearningRateScale(progress: 0.0) == 0.0)
        #expect(abs(PHOTONTurboScheduleCore.wsdLearningRateScale(progress: 0.025) - 0.5) < 1e-5)
        #expect(PHOTONTurboScheduleCore.wsdLearningRateScale(progress: 0.5) == 1.0)
        #expect(PHOTONTurboScheduleCore.wsdLearningRateScale(progress: 0.8) == 1.0)
        #expect(abs(PHOTONTurboScheduleCore.wsdLearningRateScale(progress: 0.9) - 0.5) < 1e-4)
        #expect(abs(PHOTONTurboScheduleCore.wsdLearningRateScale(progress: 1.0)) < 1e-6)
    }

    @Test("Computes Rho-1 top-k excess entropy mask with boundary protection and padding exclusion")
    func rho1SelectorMaskingAndPadding() {
        let excess = PHOTONRho1SelectorCore.excessScores(
            student: [2.5, 1.0, 3.5, 0.5],
            teacher: [0.5, 0.8, 0.5, 0.4]
        )
        let expectedExcess: [Float] = [2.0, 0.2, 3.0, 0.1]
        #expect(excess.count == expectedExcess.count)
        for (actual, expected) in zip(excess, expectedExcess) {
            #expect(abs(actual - expected) < 1e-6)
        }

        let maskTop50 = PHOTONRho1SelectorCore.selectTopKMask(
            scores: excess,
            keepFraction: 0.5,
            boundaryStride: 0
        )
        #expect(maskTop50 == [true, false, true, false])
        #expect(PHOTONRho1SelectorCore.activeCount(in: maskTop50) == 2)
        #expect(abs(PHOTONRho1SelectorCore.activeFraction(in: maskTop50) - 0.5) < 1e-6)

        let boundaryAndPad = PHOTONRho1SelectorCore.selectTopKMask(
            scores: [0.1, 0.2, 5.0, 0.3, 0.4, 9.0],
            keepFraction: 0.25,
            boundaryStride: 4,
            validMask: [true, true, true, true, true, false]
        )
        #expect(boundaryAndPad == [true, false, true, false, true, false])
    }

    @Test("Estimates Turbo VRAM and throughput across A100, H100, and dual A100 budgets")
    func memoryAndThroughputEstimatorSanity() throws {
        var cfg = PHOTONConfiguration(
            vocabSize: 65_536,
            levels: 2,
            chunkFactors: [4, 4],
            conditioningLengths: [2, 2],
            recursiveLossAlpha: 0.3
        )
        cfg.hiddenDim = 2_048
        cfg.intermediateDim = 5_632
        cfg.numLayers = 8
        cfg.numHeads = 16
        cfg.numKVHeads = 4
        cfg.headDim = 128
        let validated = try cfg.validated()

        let est0 = PHOTONTurboScheduleCore.estimate(
            configuration: validated, stage: .stage0TeacherCache, budget: .a100_80GB
        )
        let est1 = PHOTONTurboScheduleCore.estimate(
            configuration: validated, stage: .stage1CodecWarmup, budget: .a100_80GB
        )
        let est2 = PHOTONTurboScheduleCore.estimate(
            configuration: validated, stage: .stage2LatentJEPA, budget: .a100_80GB
        )
        let est3 = PHOTONTurboScheduleCore.estimate(
            configuration: validated, stage: .stage3Rho1Decode, budget: .a100_80GB
        )
        let est2H100 = PHOTONTurboScheduleCore.estimate(
            configuration: validated, stage: .stage2LatentJEPA, budget: .h100_80GB
        )
        let est2Dual = PHOTONTurboScheduleCore.estimate(
            configuration: validated, stage: .stage2LatentJEPA, budget: .dualA100_80GB
        )

        #expect(est0.optimizerStateBytes == 0 && est0.activationBytes == 0 && est0.logitBufferBytes == 0)
        #expect(est2.metaContextFactor == 16)
        #expect(est2.trunkSequenceLength == 128)
        #expect(est2.logitBufferBytes == 0)
        #expect(est2.totalEstimatedVRAMBytes < est3.totalEstimatedVRAMBytes)
        #expect(est2.estimatedTokensPerSecond > est1.estimatedTokensPerSecond)
        #expect(est1.estimatedTokensPerSecond > est3.estimatedTokensPerSecond)
        #expect(est2H100.estimatedTokensPerSecond > est2.estimatedTokensPerSecond)
        #expect(est2Dual.estimatedTokensPerSecond > est2.estimatedTokensPerSecond)
        #expect(est2H100.estimatedHoursPerBillionTokens < est2.estimatedHoursPerBillionTokens)
        #expect(PHOTONTurboBudgetSpec.h100_80GB.supportsNativeFP8 == true)
        #expect(PHOTONTurboBudgetSpec.a100_80GB.supportsNativeFP8 == false)
    }
}

@Suite("PHOTON Turbo freeze masks, Rho-1 loss parity, and validation (#1351)", .serialized)
struct PHOTONTurboLossAndMaskTests {
    private func makePhoton() throws -> PHOTONModel {
        try #require(try TinyModel.make(.photon) as? PHOTONModel)
    }

    private func maxDiff(_ a: MLXArray, _ b: MLXArray) -> Float {
        eval(a, b)
        return abs(a - b).max().item(Float.self)
    }

    @Test("Applies stage-specific freeze masks isolating codec, trunk, and full parameters")
    func appliesStageFreezeMasks() throws {
        let model = try makePhoton()
        let cfg = model.configuration

        let plan1 = PHOTONTurboScheduleCore.stepPlan(for: .stage1CodecWarmup, configuration: cfg)
        PHOTONUpcycler.applyTurboFreezeMask(to: model, plan: plan1)
        let keys1 = Set(model.trainableParameters().flattened().map(\.0))
        #expect(keys1.contains("levels.0.decoder.layers.0.self_attn.q_proj.weight"))
        #expect(keys1.contains("levels.0.encoder.layers.0.self_attn.q_proj.weight"))
        #expect(!keys1.contains("levels.1.encoder.layers.0.self_attn.q_proj.weight"))
        #expect(!keys1.contains("lm_head.weight"))

        let plan2 = PHOTONTurboScheduleCore.stepPlan(for: .stage2LatentJEPA, configuration: cfg)
        PHOTONUpcycler.applyTurboFreezeMask(to: model, plan: plan2)
        let keys2 = Set(model.trainableParameters().flattened().map(\.0))
        #expect(!keys2.isEmpty)
        #expect(keys2.allSatisfy { $0.hasPrefix("levels.1.encoder.") })
        #expect(!keys2.contains("lm_head.weight"))
        #expect(!keys2.contains("levels.0.decoder.layers.0.self_attn.q_proj.weight"))

        let plan3 = PHOTONTurboScheduleCore.stepPlan(for: .stage3Rho1Decode, configuration: cfg)
        PHOTONUpcycler.applyTurboFreezeMask(to: model, plan: plan3)
        let keys3 = Set(model.trainableParameters().flattened().map(\.0))
        #expect(keys3.contains("levels.1.encoder.layers.0.self_attn.q_proj.weight"))
        #expect(keys3.contains("levels.0.decoder.layers.0.self_attn.q_proj.weight"))
        #expect(keys3.contains("lm_head.weight"))
    }

    @Test("Computes Rho-1 selective cross-entropy matching pure Swift selector over entropy and teacher logits")
    func rho1SelectiveCrossEntropyMatchesSwiftSelector() throws {
        let scoreValues: [Float] = [0.2, 3.1, 0.4, 2.7, 0.1, 1.8]
        let scores = MLXArray(scoreValues).reshaped(1, 6)
        let validBools = [true, true, true, true, true, false]
        let validMLX = MLXArray(validBools.map { $0 ? Float(1) : Float(0) }).reshaped(1, 6)

        let expectedMask = PHOTONRho1SelectorCore.selectTopKMask(
            scores: scoreValues,
            keepFraction: 0.5,
            boundaryStride: 4,
            validMask: validBools
        )
        let mlxMask = try PHOTONUpcycler.rho1TokenMask(
            scores: scores,
            keepFraction: 0.5,
            boundaryStride: 4,
            validMask: validMLX
        )
        eval(mlxMask)
        #expect(mlxMask.reshaped(-1).asArray(Float.self).map { $0 > 0.5 } == expectedMask)

        let logits = withRandomState(MLXRandom.RandomState(seed: 71)) {
            MLXRandom.normal([1, 6, 8], dtype: .float32)
        }
        let targets = MLXArray([Int32(0), 1, 2, 3, 4, 5]).reshaped(1, 6)
        let fullSelective = try PHOTONUpcycler.rho1SelectiveCrossEntropyLoss(
            logits: logits, targets: targets, keepFraction: 1.0
        )
        let stockMean = crossEntropy(logits: logits, targets: targets, reduction: .mean)
        #expect(maxDiff(fullSelective, stockMean) < 1e-5)

        let teacherEntropy = MLXArray([Float(0.1), 5.0, 0.2, 4.0, 0.3, 6.0]).reshaped(1, 6)
        let selective50 = try PHOTONUpcycler.rho1SelectiveCrossEntropyLoss(
            logits: logits, targets: targets, teacherEntropy: teacherEntropy, keepFraction: 0.5
        )
        let perTok = crossEntropy(logits: logits, targets: targets, reduction: .none)
        let manualMask = MLXArray([Float(0), 1, 0, 1, 0, 1]).reshaped(1, 6)
        #expect(maxDiff(selective50, (perTok * manualMask).sum() / Float(3)) < 1e-5)

        let teacherLogits = logits * Float(-1)
        let excessLoss = try PHOTONUpcycler.rho1SelectiveCrossEntropyLoss(
            logits: logits, targets: targets, teacherLogits: teacherLogits, keepFraction: 0.5
        )
        eval(excessLoss)
        #expect(excessLoss.item(Float.self).isFinite)
    }

    @Test("Rejects invalid Stage 0 train steps, missing Stage 2 latents, and mismatched shapes")
    func rejectsInvalidTurboInputs() throws {
        let model = try makePhoton()
        let cfg = model.configuration
        let tokens = MLXArray((0 ..< 8).map { Int32($0 % cfg.vocabSize) }).reshaped(1, 8)
        let optimizer = AdamW(learningRate: 1e-3)

        let plan0 = PHOTONTurboScheduleCore.stepPlan(for: .stage0TeacherCache, configuration: cfg)
        let eval0 = try PHOTONUpcycler.evaluateTurboStep(model: model, tokens: tokens, plan: plan0)
        #expect(eval0.totalLoss == 0)
        #expect(throws: BasaltError.self) {
            _ = try PHOTONUpcycler.trainTurboStageStep(
                model: model, optimizer: optimizer, tokens: tokens, plan: plan0
            )
        }

        let plan2 = PHOTONTurboScheduleCore.stepPlan(for: .stage2LatentJEPA, configuration: cfg)
        #expect(throws: BasaltError.self) {
            _ = try PHOTONUpcycler.evaluateTurboStep(model: model, tokens: tokens, plan: plan2)
        }
        #expect(throws: BasaltError.self) {
            _ = try PHOTONUpcycler.evaluateTurboStep(
                model: model,
                tokens: MLXArray([Int32(1), 2]).reshaped(1, 2),
                plan: plan2,
                targets: PHOTONTurboStepTargets(
                    teacherTrunkLatents: MLXArray.zeros([1, 1, cfg.hiddenDim])
                )
            )
        }
        #expect(throws: BasaltError.self) {
            _ = try PHOTONUpcycler.jepaLatentAlignmentLoss(
                predictedLatents: MLXArray.zeros([1, 2, 8]),
                targetLatents: MLXArray.zeros([1, 3, 8])
            )
        }
        #expect(throws: BasaltError.self) {
            _ = try PHOTONUpcycler.rho1TokenMask(scores: MLXArray.zeros([1, 4]), keepFraction: 1.5)
        }
        #expect(throws: BasaltError.self) {
            _ = try PHOTONUpcycler.rho1SelectiveCrossEntropyLoss(
                logits: MLXArray.zeros([1, 4, 8]),
                targets: MLXArray.zeros([1, 5], dtype: .int32)
            )
        }
    }
}

@Suite("PHOTON Turbo Stage 1/2/3 optimization steps (#1351)", .serialized)
struct PHOTONTurboStageStepTests {
    private func makePhoton() throws -> PHOTONModel {
        try #require(try TinyModel.make(.photon) as? PHOTONModel)
    }

    private func clonedParam(_ model: PHOTONModel, key: String) throws -> MLXArray {
        let params = Dictionary(model.parameters().flattened(), uniquingKeysWith: { _, latest in latest })
        let tensor = try #require(params[key])
        eval(tensor)
        return tensor + MLXArray(Float(0), dtype: tensor.dtype)
    }

    private func maxDiff(_ a: MLXArray, _ b: MLXArray) -> Float {
        eval(a, b)
        return abs(a - b).max().item(Float.self)
    }

    @Test("Decreases JEPA latent alignment across Stage 2 steps without modifying lm_head or decoder")
    func stage2JEPADecreasesWithoutLMHead() throws {
        let model = try makePhoton()
        let cfg = model.configuration
        let plan2 = PHOTONTurboScheduleCore.stepPlan(for: .stage2LatentJEPA, configuration: cfg)
        let tokens = MLXArray((0 ..< 16).map { Int32(($0 * 13 + 5) % cfg.vocabSize) }).reshaped(2, 8)
        let targetLatents = withRandomState(MLXRandom.RandomState(seed: 901)) {
            MLXRandom.normal([2, 2, cfg.hiddenDim], dtype: .float32)
        }
        eval(targetLatents)

        let zeroLoss = try PHOTONUpcycler.jepaLatentAlignmentLoss(
            predictedLatents: targetLatents,
            targetLatents: targetLatents
        )
        eval(zeroLoss)
        #expect(zeroLoss.item(Float.self) < 1e-6)

        let lmHeadBefore = try clonedParam(model, key: "lm_head.weight")
        let decBefore = try clonedParam(model, key: "levels.0.decoder.layers.0.self_attn.q_proj.weight")
        let trunkBefore = try clonedParam(model, key: "levels.1.encoder.layers.0.self_attn.q_proj.weight")

        let targets = PHOTONTurboStepTargets(teacherTrunkLatents: targetLatents)
        let baseline = try PHOTONUpcycler.evaluateTurboStep(
            model: model, tokens: tokens, plan: plan2, targets: targets
        )
        #expect(baseline.stage == .stage2LatentJEPA)
        #expect(baseline.crossEntropyLoss == 0)
        #expect(baseline.recursiveLoss == 0)
        #expect(baseline.jepaLoss > 0)
        #expect(baseline.matchedTrunkChunks == 2)

        let optimizer = AdamW(learningRate: 1e-2)
        var latest = baseline
        for _ in 0 ..< 5 {
            latest = try PHOTONUpcycler.trainTurboStageStep(
                model: model, optimizer: optimizer, tokens: tokens, plan: plan2, targets: targets
            )
        }
        #expect(latest.jepaLoss.isFinite)
        #expect(latest.jepaLoss < baseline.jepaLoss)
        #expect(latest.totalLoss < baseline.totalLoss)

        let lmHeadAfter = try clonedParam(model, key: "lm_head.weight")
        let decAfter = try clonedParam(model, key: "levels.0.decoder.layers.0.self_attn.q_proj.weight")
        let trunkAfter = try clonedParam(model, key: "levels.1.encoder.layers.0.self_attn.q_proj.weight")
        #expect(maxDiff(lmHeadBefore, lmHeadAfter) == 0)
        #expect(maxDiff(decBefore, decAfter) == 0)
        #expect(maxDiff(trunkBefore, trunkAfter) > 1e-4)
    }

    @Test("Optimizes Stage 1 codec warmup and Stage 3 Rho-1 selective decoding steps")
    func trainsStage1AndStage3Steps() throws {
        let model = try makePhoton()
        let cfg = model.configuration
        let batch = MLXArray([
            Int32(1), 2, 3, 4, 5, 6, 7, 8,
            8, 7, 6, 5, 4, 3, 2, 1,
        ]).reshaped(2, 8)
        let optimizer = AdamW(learningRate: 1e-2)

        let plan1 = PHOTONTurboScheduleCore.stepPlan(for: .stage1CodecWarmup, configuration: cfg)
        let base1 = try PHOTONUpcycler.evaluateTurboStep(model: model, tokens: batch, plan: plan1)
        let step1 = try PHOTONUpcycler.trainTurboStageStep(
            model: model, optimizer: optimizer, tokens: batch, plan: plan1
        )
        #expect(step1.totalLoss < base1.totalLoss)

        let tEnt = MLXArray((0 ..< 16).map { Float(($0 * 7) % 11) + 0.1 }).reshaped(2, 8)
        let plan3 = PHOTONTurboScheduleCore.stepPlan(for: .stage3Rho1Decode, configuration: cfg)
        let stage3Targets = PHOTONTurboStepTargets(teacherEntropy: tEnt)
        let base3 = try PHOTONUpcycler.evaluateTurboStep(
            model: model, tokens: batch, plan: plan3, targets: stage3Targets
        )
        let step3 = try PHOTONUpcycler.trainTurboStageStep(
            model: model, optimizer: optimizer, tokens: batch, plan: plan3, targets: stage3Targets
        )
        #expect(step3.totalLoss < base3.totalLoss)
        #expect(step3.activeTokenFraction >= 0.5 && step3.activeTokenFraction <= 0.75)
    }
}
