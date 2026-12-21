import Foundation
import Testing
import MLX
import MLXNN
import MLXOptimizers
@testable import BasaltCore
@testable import BasaltInference

@Suite("I-JEPA and V-JEPA multi-block patch masking, EMA target encoder, and latent prediction parity (#816)", .serialized)
struct VisionJEPAModelTests {
    @Test("VisionJEPAConfiguration validates grid geometry, head divisibility, and hyperparameters and rejects invalid inputs")
    func configurationValidationAndCodable() throws {
        let imageConfig = try Self.makeImageConfig().validated()
        #expect(imageConfig.gridT == 1)
        #expect(imageConfig.gridH == 4)
        #expect(imageConfig.gridW == 4)
        #expect(imageConfig.totalPatches == 16)
        #expect(!imageConfig.isVideo)

        let videoConfig = try Self.makeVideoConfig().validated()
        #expect(videoConfig.gridT == 2)
        #expect(videoConfig.gridH == 4)
        #expect(videoConfig.gridW == 4)
        #expect(videoConfig.totalPatches == 32)
        #expect(videoConfig.isVideo)

        let encoded = try JSONEncoder().encode(videoConfig)
        let decoded = try JSONDecoder().decode(VisionJEPAConfiguration.self, from: encoded)
        #expect(decoded == videoConfig)

        let invalidConfigs: [VisionJEPAConfiguration] = [
            VisionJEPAConfiguration { $0.inChannels = 0 },
            VisionJEPAConfiguration { $0.frameCount = 0 },
            VisionJEPAConfiguration { $0.patchSize = 0 },
            VisionJEPAConfiguration { $0.tubeletSize = 0 },
            VisionJEPAConfiguration { $0.imageHeight = 15; $0.patchSize = 4 },
            VisionJEPAConfiguration { $0.frameCount = 5; $0.tubeletSize = 2 },
            VisionJEPAConfiguration { $0.imageHeight = 4; $0.imageWidth = 4; $0.patchSize = 4; $0.frameCount = 1; $0.tubeletSize = 1 },
            VisionJEPAConfiguration { $0.embedDim = 18; $0.numHeads = 4 },
            VisionJEPAConfiguration { $0.predictorDim = 10; $0.numHeads = 4 },
            VisionJEPAConfiguration { $0.encoderLayers = 0 },
            VisionJEPAConfiguration { $0.predictorLayers = 0 },
            VisionJEPAConfiguration { $0.emaMomentum = 1.01 },
            VisionJEPAConfiguration { $0.emaMomentum = .nan },
            VisionJEPAConfiguration { $0.smoothL1Beta = 0.0 },
            VisionJEPAConfiguration { $0.sigregWeight = -0.1 },
        ]
        for bad in invalidConfigs {
            #expect(throws: BasaltError.self) {
                _ = try bad.validated()
            }
        }
    }

    @Test("Multi-block 2D I-JEPA and 3D V-JEPA masks are deterministic, sorted, non-empty, and strictly disjoint")
    func multiBlockMaskingDeterminismAndDisjointness() throws {
        let imageConfig = Self.makeImageConfig()
        let videoConfig = Self.makeVideoConfig()

        let mask2DA = try VisionJEPAMasker.sampleMask(config: imageConfig, numTargetBlocks: 3, minBlockFraction: 0.15, maxBlockFraction: 0.25, seed: 77)
        let mask2DB = try VisionJEPAMasker.sampleMask(config: imageConfig, numTargetBlocks: 3, minBlockFraction: 0.15, maxBlockFraction: 0.25, seed: 77)
        let mask2DC = try VisionJEPAMasker.sampleMask(config: imageConfig, numTargetBlocks: 3, minBlockFraction: 0.15, maxBlockFraction: 0.25, seed: 78)
        #expect(mask2DA == mask2DB)
        #expect(mask2DA != mask2DC)
        try Self.assertValidPartition(mask2DA, totalPatches: imageConfig.totalPatches)

        let mask3DA = try VisionJEPAMasker.sampleMask(config: videoConfig, numTargetBlocks: 4, minBlockFraction: 0.15, maxBlockFraction: 0.25, seed: 91)
        let mask3DB = try VisionJEPAMasker.sampleMask(config: videoConfig, numTargetBlocks: 4, minBlockFraction: 0.15, maxBlockFraction: 0.25, seed: 91)
        #expect(mask3DA == mask3DB)
        try Self.assertValidPartition(mask3DA, totalPatches: videoConfig.totalPatches)

        let extremeMask = try VisionJEPAMasker.sampleMask(config: imageConfig, numTargetBlocks: 20, minBlockFraction: 0.6, maxBlockFraction: 0.9, seed: 13)
        try Self.assertValidPartition(extremeMask, totalPatches: imageConfig.totalPatches)

        #expect(throws: BasaltError.self) {
            _ = try VisionJEPAMasker.sampleMask(config: imageConfig, numTargetBlocks: 0, seed: 1)
        }
        #expect(throws: BasaltError.self) {
            _ = try VisionJEPAMasker.sampleMask(config: imageConfig, minBlockFraction: 0.4, maxBlockFraction: 0.2, seed: 1)
        }
        #expect(throws: BasaltError.self) {
            _ = try VisionJEPAMaskPlan(contextIndices: [0, 2], targetIndices: [2, 3]).validated(totalPatches: 16)
        }
    }

    @Test("Target encoder stays isolated via freeze and stopGradient and matches CPU Double EMA momentum math")
    func targetEncoderStopGradientAndEMAParity() throws {
        let config = Self.makeImageConfig()
        let model = try withRandomState(MLXRandom.RandomState(seed: 101)) {
            try VisionJEPAModel(config: config)
        }
        let maskPlan = try VisionJEPAMasker.sampleMask(config: config, numTargetBlocks: 2, seed: 19)
        let image = MLXRandom.normal([2, 16, 16, 3], dtype: .float32, key: MLXRandom.key(202))

        let initialTarget = Self.snapshotDoubleParameters(model.targetEncoder)
        let initialContext = Self.snapshotDoubleParameters(model.contextEncoder)
        try Self.assertParameterMapsClose(initialContext, initialTarget, tolerance: 1e-6)

        let step = Self.makeLossGradStep(model: model, maskPlan: maskPlan)
        let (_, grads) = step(model, [image])
        let flatGrads = grads.flattened()
        #expect(!flatGrads.contains { $0.0.hasPrefix("target_encoder.") })
        #expect(flatGrads.contains { $0.0.hasPrefix("context_encoder.") && MLX.abs($0.1).max().item(Float.self) > 0 })
        #expect(flatGrads.contains { $0.0.hasPrefix("predictor.") && MLX.abs($0.1).max().item(Float.self) > 0 })

        let optimizer = Adam(learningRate: 2e-2)
        optimizer.update(model: model, gradients: grads)
        MLX.eval(model, optimizer)

        let postStepTarget = Self.snapshotDoubleParameters(model.targetEncoder)
        try Self.assertParameterMapsClose(initialTarget, postStepTarget, tolerance: 0.0)

        model.targetEncoder.unfreeze()
        let (_, unfrozenGrads) = step(model, [image])
        for (key, grad) in unfrozenGrads.flattened() where key.hasPrefix("target_encoder.") {
            #expect(MLX.abs(grad).max().item(Float.self) == 0.0)
        }
        model.targetEncoder.freeze()

        let updatedContext = Self.snapshotDoubleParameters(model.contextEncoder)
        let momentum: Float = 0.9
        try model.updateTargetEncoderEMA(momentum: momentum)
        let emaTarget = Self.snapshotDoubleParameters(model.targetEncoder)
        try Self.assertEMAParity(beforeTarget: postStepTarget, updatedContext: updatedContext, afterTarget: emaTarget, momentum: Double(momentum))
    }

    @Test("MLX smooth-L1 latent prediction loss and variance weighting match CPU Double reference on 4D image and 5D video")
    func smoothL1LatentLossParity() throws {
        let imageConfig = Self.makeImageConfig(smoothL1Beta: 0.5, sigregWeight: 0.25)
        let imageModel = try withRandomState(MLXRandom.RandomState(seed: 303)) {
            try VisionJEPAModel(config: imageConfig)
        }
        let imageMask = try VisionJEPAMasker.sampleMask(config: imageConfig, numTargetBlocks: 3, seed: 31)
        let image = MLXRandom.normal([2, 16, 16, 3], dtype: .float32, key: MLXRandom.key(304))
        try Self.assertSmoothL1Parity(model: imageModel, input: image, maskPlan: imageMask)

        let videoConfig = Self.makeVideoConfig(smoothL1Beta: 1.0, sigregWeight: 0.1)
        let videoModel = try withRandomState(MLXRandom.RandomState(seed: 404)) {
            try VisionJEPAModel(config: videoConfig)
        }
        let videoMask = try VisionJEPAMasker.sampleMask(config: videoConfig, numTargetBlocks: 3, seed: 41)
        let video = MLXRandom.normal([2, 4, 16, 16, 3], dtype: .float32, key: MLXRandom.key(405))
        try Self.assertSmoothL1Parity(model: videoModel, input: video, maskPlan: videoMask)

        let badRankInput = MLXRandom.normal([2, 16, 3], dtype: .float32, key: MLXRandom.key(406))
        #expect(throws: BasaltError.self) {
            _ = try imageModel.forwardLoss(input: badRankInput, maskPlan: imageMask)
        }
        let bad4DForVideo = MLXRandom.normal([2, 16, 16, 3], dtype: .float32, key: MLXRandom.key(407))
        #expect(throws: BasaltError.self) {
            _ = try videoModel.forwardLoss(input: bad4DForVideo, maskPlan: videoMask)
        }
    }

    @Test("Real valueAndGrad training steps strictly reduce latent prediction loss on both image I-JEPA and video V-JEPA")
    func trainingReducesLatentPredictionLoss() throws {
        let imageConfig = Self.makeImageConfig(smoothL1Beta: 1.0, sigregWeight: 0.01)
        let imageModel = try withRandomState(MLXRandom.RandomState(seed: 501)) {
            try VisionJEPAModel(config: imageConfig)
        }
        let imageMask = try VisionJEPAMasker.sampleMask(config: imageConfig, numTargetBlocks: 3, seed: 51)
        let imageBatch = MLXRandom.normal([2, 16, 16, 3], dtype: .float32, key: MLXRandom.key(502))
        let imageLosses = try Self.runTrainingSteps(model: imageModel, input: imageBatch, maskPlan: imageMask, steps: 20, lr: 2e-2)
        let imageAllFinite = imageLosses.allSatisfy { $0.isFinite }
        #expect(imageAllFinite)
        let firstImageLoss = try #require(imageLosses.first)
        let lastImageLoss = try #require(imageLosses.last)
        #expect(lastImageLoss < firstImageLoss)

        let videoConfig = Self.makeVideoConfig(smoothL1Beta: 1.0, sigregWeight: 0.01)
        let videoModel = try withRandomState(MLXRandom.RandomState(seed: 601)) {
            try VisionJEPAModel(config: videoConfig)
        }
        let videoMask = try VisionJEPAMasker.sampleMask(config: videoConfig, numTargetBlocks: 3, seed: 61)
        let videoBatch = MLXRandom.normal([2, 4, 16, 16, 3], dtype: .float32, key: MLXRandom.key(602))
        let videoLosses = try Self.runTrainingSteps(model: videoModel, input: videoBatch, maskPlan: videoMask, steps: 20, lr: 2e-2)
        let videoAllFinite = videoLosses.allSatisfy { $0.isFinite }
        #expect(videoAllFinite)
        let firstVideoLoss = try #require(videoLosses.first)
        let lastVideoLoss = try #require(videoLosses.last)
        #expect(lastVideoLoss < firstVideoLoss)
    }
}

extension VisionJEPAModelTests {
    private static func makeConfig(
        frameCount: Int,
        tubeletSize: Int,
        smoothL1Beta: Float,
        sigregWeight: Float
    ) -> VisionJEPAConfiguration {
        VisionJEPAConfiguration {
            $0.inChannels = 3
            $0.frameCount = frameCount
            $0.imageHeight = 16
            $0.imageWidth = 16
            $0.patchSize = 4
            $0.tubeletSize = tubeletSize
            $0.embedDim = 16
            $0.predictorDim = 8
            $0.numHeads = 2
            $0.encoderLayers = 1
            $0.predictorLayers = 1
            $0.emaMomentum = 0.996
            $0.smoothL1Beta = smoothL1Beta
            $0.sigregWeight = sigregWeight
        }
    }

    private static func makeImageConfig(
        smoothL1Beta: Float = 1.0,
        sigregWeight: Float = 0.0
    ) -> VisionJEPAConfiguration {
        makeConfig(frameCount: 1, tubeletSize: 1, smoothL1Beta: smoothL1Beta, sigregWeight: sigregWeight)
    }

    private static func makeVideoConfig(
        smoothL1Beta: Float = 1.0,
        sigregWeight: Float = 0.0
    ) -> VisionJEPAConfiguration {
        makeConfig(frameCount: 4, tubeletSize: 2, smoothL1Beta: smoothL1Beta, sigregWeight: sigregWeight)
    }

    private static func assertValidPartition(
        _ plan: VisionJEPAMaskPlan,
        totalPatches: Int
    ) throws {
        _ = try plan.validated(totalPatches: totalPatches)
        #expect(!plan.contextIndices.isEmpty)
        #expect(!plan.targetIndices.isEmpty)
        let contextSorted = zip(plan.contextIndices, plan.contextIndices.dropFirst()).allSatisfy(<)
        let targetSorted = zip(plan.targetIndices, plan.targetIndices.dropFirst()).allSatisfy(<)
        #expect(contextSorted)
        #expect(targetSorted)
        let ctxSet = Set(plan.contextIndices)
        let tgtSet = Set(plan.targetIndices)
        #expect(ctxSet.isDisjoint(with: tgtSet))
        #expect(ctxSet.union(tgtSet).count == totalPatches)
    }
}

extension VisionJEPAModelTests {

    private static func snapshotDoubleParameters(_ module: Module) -> [String: [Double]] {
        var result: [String: [Double]] = [:]
        for (key, tensor) in module.parameters().flattened() {
            let f32 = tensor.asType(.float32)
            MLX.eval(f32)
            result[key] = f32.asArray(Float.self).map(Double.init)
        }
        return result
    }

    private static func maxAbsDiff(_ a: [Double], _ b: [Double]) -> Double {
        var worst = 0.0
        for (lhs, rhs) in zip(a, b) {
            worst = Swift.max(worst, Swift.abs(lhs - rhs))
        }
        return worst
    }

    private static func assertSmoothL1Parity(
        model: VisionJEPAModel,
        input: MLXArray,
        maskPlan: VisionJEPAMaskPlan
    ) throws {
        let latents = try model.forwardLatents(input: input, maskPlan: maskPlan)
        let losses = try model.forwardLoss(input: input, maskPlan: maskPlan)
        MLX.eval(latents.predicted, latents.target, losses.totalLoss, losses.predictionLoss, losses.varianceTerm)

        let predDoubles = latents.predicted.asType(.float32).asArray(Float.self).map(Double.init)
        let tgtDoubles = latents.target.asType(.float32).asArray(Float.self).map(Double.init)
        let expectedPredLoss = try VisionJEPAReference.smoothL1Reference(
            predicted: predDoubles,
            target: tgtDoubles,
            beta: Double(model.config.smoothL1Beta)
        )
        let actualPredLoss = Double(losses.predictionLoss.item(Float.self))
        #expect(Swift.abs(actualPredLoss - expectedPredLoss) < 1e-5)

        let expectedTotal = actualPredLoss + Double(model.config.sigregWeight) * Double(losses.varianceTerm.item(Float.self))
        let actualTotal = Double(losses.totalLoss.item(Float.self))
        #expect(Swift.abs(actualTotal - expectedTotal) < 1e-5)
    }

    private static func assertParameterMapsClose(
        _ lhs: [String: [Double]],
        _ rhs: [String: [Double]],
        tolerance: Double
    ) throws {
        for (key, lhsVals) in lhs {
            let rhsVals = try #require(rhs[key])
            let diff = maxAbsDiff(lhsVals, rhsVals)
            if tolerance == 0.0 {
                #expect(diff == 0.0)
            } else {
                #expect(diff < tolerance)
            }
        }
    }

    private static func assertEMAParity(
        beforeTarget: [String: [Double]],
        updatedContext: [String: [Double]],
        afterTarget: [String: [Double]],
        momentum: Double
    ) throws {
        for (key, targetBefore) in beforeTarget {
            let contextNow = try #require(updatedContext[key])
            let targetNow = try #require(afterTarget[key])
            let expected = try VisionJEPAReference.emaUpdateReference(
                target: targetBefore,
                context: contextNow,
                momentum: momentum
            )
            #expect(maxAbsDiff(targetNow, expected) < 1e-5)
        }
    }

    private static func makeLossGradStep(
        model: VisionJEPAModel,
        maskPlan: VisionJEPAMaskPlan
    ) -> (VisionJEPAModel, [MLXArray]) -> ([MLXArray], ModuleParameters) {
        valueAndGrad(model: model) { mod, arrays in
            do {
                let out = try mod.forwardLoss(input: arrays[0], maskPlan: maskPlan)
                return [out.totalLoss, out.predictionLoss, out.varianceTerm]
            } catch {
                preconditionFailure("vision_jepa test forwardLoss failed unexpectedly")
            }
        }
    }

    private static func runTrainingSteps(
        model: VisionJEPAModel,
        input: MLXArray,
        maskPlan: VisionJEPAMaskPlan,
        steps: Int,
        lr: Float
    ) throws -> [Float] {
        let optimizer = Adam(learningRate: lr)
        var predictionLosses: [Float] = []
        predictionLosses.reserveCapacity(steps)
        for _ in 0 ..< steps {
            let report = try model.trainingStep(input: input, maskPlan: maskPlan, optimizer: optimizer)
            try model.updateTargetEncoderEMA(momentum: model.config.emaMomentum)
            predictionLosses.append(report.predictionLoss)
        }
        return predictionLosses
    }
}

extension VisionJEPAModelTests {
    @Test("Public VisionJEPA components validate heads, patch indices, and EMA momentum")
    func publicComponentValidationAndEMABounds() throws {
        #expect(throws: BasaltError.self) {
            _ = try VisionJEPABlock(dim: 16, numHeads: 0)
        }
        #expect(throws: BasaltError.self) {
            _ = try VisionJEPABlock(dim: 15, numHeads: 4)
        }
        let config = Self.makeImageConfig()
        let model = try VisionJEPAModel(config: config)
        let image = MLXRandom.normal([1, 16, 16, 3], dtype: .float32, key: MLXRandom.key(701))
        #expect(throws: BasaltError.self) {
            _ = try model.contextEncoder.encode(image, patchIndices: [])
        }
        #expect(throws: BasaltError.self) {
            _ = try model.contextEncoder.encode(image, patchIndices: [-1])
        }
        #expect(throws: BasaltError.self) {
            _ = try model.contextEncoder.encode(image, patchIndices: [config.totalPatches])
        }
        #expect(throws: BasaltError.self) {
            try model.updateTargetEncoderEMA(momentum: .nan)
        }
        #expect(throws: BasaltError.self) {
            try model.updateTargetEncoderEMA(momentum: 1.5)
        }
    }
}
