import BasaltCore
import Foundation
import MLX
import MLXNN
import MLXOptimizers
import Testing
@testable import BasaltInference

@Suite("W48SimReadyScultaAdapterTests", .serialized)
struct W48SimReadyScultaAdapterTests {
    static let steelMaterial = SimReadyPhysicsMaterial(staticFriction: 0.62, dynamicFriction: 0.45, restitution: 0.12)
    static let woodMaterial = SimReadyPhysicsMaterial(staticFriction: 0.50, dynamicFriction: 0.35, restitution: 0.10)
    static let rubberMaterial = SimReadyPhysicsMaterial(staticFriction: 0.90, dynamicFriction: 0.78, restitution: 0.45)

    static let sampleBaseUSDA = """
    #usda 1.0
    (
        upAxis = "Y"
        metersPerUnit = 1.0
    )
    def Xform "World" {
        def Cube "Crate" (
            customData = {
                string "semantic:class" = "industrial_crate"
            }
        ) {
            double size = 0.6
            double3 xformOp:translate = (0.0, 0.3, 0.0)
        }
    }
    """

    static let samplePhysicsUSDA = """
    #usda 1.0
    over "World" {
        over "Crate" {
            float physics:mass = 14.5
            float physics:staticFriction = 0.58
            float physics:dynamicFriction = 0.42
            float physics:restitution = 0.08
        }
    }
    """

    static func makeDishwasherManifest() -> SimReadySceneManifest {
        let body = SimReadyPrimNode(
            primPath: "/World/Dishwasher/Body", partIndex: 0, primitiveHint: .box,
            sizeMeters: SIMD3(0.60, 0.85, 0.60), centerMeters: SIMD3(0.0, 0.425, 0.0)
        ).withPhysics(massKg: 42.0, material: steelMaterial).withSemantics(semanticClass: "dishwasher", wikidataID: "Q186263")
        let door = SimReadyPrimNode(
            primPath: "/World/Dishwasher/Door", partIndex: 1, primitiveHint: .box,
            sizeMeters: SIMD3(0.58, 0.72, 0.05), centerMeters: SIMD3(0.0, 0.41, 0.325)
        ).withPhysics(massKg: 6.5, material: woodMaterial)
        let hinge = SimReadyJointSpec(
            id: "door_hinge", kind: .revolute,
            parentPrimPath: "/World/Dishwasher/Body", childPrimPath: "/World/Dishwasher/Door",
            axis: SIMD3(1.0, 0.0, 0.0), localAnchor: SIMD3(0.0, 0.05, 0.325)
        ).withLimits(lower: 0.0, upper: Double.pi / 2.0)
        return SimReadySceneManifest(
            assetID: "simready_dishwasher_01", upAxis: .y, metersPerUnit: 1.0,
            parts: [body, door], joints: [hinge], sourceFileBytes: ["base.usda": 1024]
        )
    }

    static func makeCabinetManifest() -> SimReadySceneManifest {
        let carcass = SimReadyPrimNode(
            primPath: "/World/Cabinet/Carcass", partIndex: 0, primitiveHint: .box,
            sizeMeters: SIMD3(0.60, 0.55, 0.80), centerMeters: SIMD3(0.0, 0.0, 0.40)
        ).withPhysics(massKg: 28.0, material: woodMaterial).withSemantics(semanticClass: "cabinet", wikidataID: nil)
        let drawer = SimReadyPrimNode(
            primPath: "/World/Cabinet/Drawer", partIndex: 1, primitiveHint: .box,
            sizeMeters: SIMD3(0.54, 0.50, 0.18), centerMeters: SIMD3(0.0, -0.02, 0.65)
        ).withPhysics(massKg: 4.2, material: rubberMaterial)
        let slide = SimReadyJointSpec(
            id: "drawer_slide", kind: .prismatic,
            parentPrimPath: "/World/Cabinet/Carcass", childPrimPath: "/World/Cabinet/Drawer",
            axis: SIMD3(0.0, -1.0, 0.0), localAnchor: .zero
        ).withLimits(lower: 0.0, upper: 0.40)
        return SimReadySceneManifest(
            assetID: "simready_cabinet_02", upAxis: .z, metersPerUnit: 1.0,
            parts: [carcass, drawer], joints: [slide], sourceFileBytes: ["cabinet.usda": 768]
        )
    }

    @Test("SimReadyPhysicsEncoder produces normalized finite FP32 embeddings across dtypes with zero ParameterInfo aliasing")
    func physicsEncoderShapesFinitenessAndNoAliasing() throws {
        let cfg = SimReadyPhysicsEncoderConfig(condDim: 24, hiddenDim: 32, semanticVocabSize: 64, semanticEmbedDim: 8)
        let encoderA = try SimReadyPhysicsEncoder(config: cfg, seed: 4801)
        let encoderB = try SimReadyPhysicsEncoder(config: cfg, seed: 4801)
        let dishDesc = try SimReadyPhysicsDescriptor.from(manifest: Self.makeDishwasherManifest(), semanticVocabSize: cfg.semanticVocabSize)
        let cabDesc = try SimReadyPhysicsDescriptor.from(manifest: Self.makeCabinetManifest(), semanticVocabSize: cfg.semanticVocabSize)
        #expect(Swift.abs(dishDesc.mass - 48.5) < 1e-12)
        #expect(dishDesc.jointCount == 1)
        #expect((1 ..< cfg.semanticVocabSize).contains(dishDesc.semanticCategoryID))

        let embA = try encoderA.encode([dishDesc, cabDesc])
        let embB = try encoderB.encode([dishDesc, cabDesc])
        MLX.eval(embA, embB)
        #expect(embA.shape == [2, 24] && embA.dtype == .float32)
        let valsA = embA.asArray(Float.self)
        let valsB = embB.asArray(Float.self)
        #expect(valsA.allSatisfy { $0.isFinite })
        for idx in valsA.indices { #expect(Swift.abs(valsA[idx] - valsB[idx]) <= 1e-6) }
        for row in 0 ..< 2 {
            let slice = Array(valsA[row * 24 ..< (row + 1) * 24])
            let meanVal = slice.reduce(0.0) { $0 + Double($1) } / 24.0
            let varVal = slice.reduce(0.0) { acc, value in let d = Double(value) - meanVal; return acc + d * d } / 24.0
            #expect(Swift.abs(meanVal) < 1e-4 && Swift.abs(varVal - 1.0) < 1e-2)
        }

        let rawFeat = try MLXArray(dishDesc.continuousFeaturesFP32() + cabDesc.continuousFeaturesFP32(), [2, 8])
        let rawCats = MLXArray([Int32(dishDesc.semanticCategoryID), Int32(cabDesc.semanticCategoryID)], [2])
        for dtype: DType in [.float32, .float16, .bfloat16] {
            let out = try encoderA.encode(continuousPhysics: rawFeat.asType(dtype), semanticCategoryIDs: rawCats)
            MLX.eval(out)
            #expect(out.shape == [2, 24] && out.dtype == .float32 && out.asArray(Float.self).allSatisfy { $0.isFinite })
        }

        encoderA.update(parameters: ModuleParameters.unflattened(["feature_scale": MLXArray(Array(repeating: Float(2.5), count: 8), [8])]))
        MLX.eval(encoderA.featureScale, encoderA.featureBias)
        #expect(encoderA.featureScale.asArray(Float.self).allSatisfy { Swift.abs($0 - 2.5) < 1e-6 })
        #expect(encoderA.featureBias.asArray(Float.self).allSatisfy { Swift.abs($0) < 1e-6 })
    }
}

extension W48SimReadyScultaAdapterTests {
    @Test("SimReadyPhysicsEncoder fails closed on negative mass, NaN, Inf, invalid friction, restitution, extents, and category bounds")
    func physicsEncoderRejectsInvalidInputsFailClosed() throws {
        let cfg = SimReadyPhysicsEncoderConfig(condDim: 16, hiddenDim: 24, semanticVocabSize: 32, semanticEmbedDim: 8)
        let encoder = try SimReadyPhysicsEncoder(config: cfg, seed: 4802)
        let validExtent = SIMD3(0.5, 0.5, 0.5)
        let invalidDescriptors: [SimReadyPhysicsDescriptor] = [
            SimReadyPhysicsDescriptor(mass: -0.01, material: Self.steelMaterial, boundingBoxExtents: validExtent, jointCount: 0),
            SimReadyPhysicsDescriptor(mass: .nan, material: Self.steelMaterial, boundingBoxExtents: validExtent, jointCount: 0),
            SimReadyPhysicsDescriptor(mass: .infinity, material: Self.steelMaterial, boundingBoxExtents: validExtent, jointCount: 0),
            SimReadyPhysicsDescriptor(mass: 1e300, material: Self.steelMaterial, boundingBoxExtents: validExtent, jointCount: 0),
            SimReadyPhysicsDescriptor(mass: 1.0, material: SimReadyPhysicsMaterial(staticFriction: -0.1, dynamicFriction: 0.2, restitution: 0.1), boundingBoxExtents: validExtent, jointCount: 0),
            SimReadyPhysicsDescriptor(mass: 1.0, material: SimReadyPhysicsMaterial(staticFriction: 0.2, dynamicFriction: .nan, restitution: 0.1), boundingBoxExtents: validExtent, jointCount: 0),
            SimReadyPhysicsDescriptor(mass: 1.0, material: SimReadyPhysicsMaterial(staticFriction: 0.2, dynamicFriction: 0.2, restitution: 1.05), boundingBoxExtents: validExtent, jointCount: 0),
            SimReadyPhysicsDescriptor(mass: 1.0, material: SimReadyPhysicsMaterial(staticFriction: 0.2, dynamicFriction: 0.2, restitution: -0.05), boundingBoxExtents: validExtent, jointCount: 0),
            SimReadyPhysicsDescriptor(mass: 1.0, material: Self.steelMaterial, boundingBoxExtents: SIMD3(0.0, 0.5, 0.5), jointCount: 0),
            SimReadyPhysicsDescriptor(mass: 1.0, material: Self.steelMaterial, boundingBoxExtents: SIMD3(-0.2, 0.5, 0.5), jointCount: 0),
            SimReadyPhysicsDescriptor(mass: 1.0, material: Self.steelMaterial, boundingBoxExtents: SIMD3(.nan, 0.5, 0.5), jointCount: 0),
            SimReadyPhysicsDescriptor(mass: 1.0, material: Self.steelMaterial, boundingBoxExtents: validExtent, jointCount: -1),
            SimReadyPhysicsDescriptor(mass: 1.0, material: Self.steelMaterial, boundingBoxExtents: validExtent, jointCount: 0, semanticCategoryID: -1),
            SimReadyPhysicsDescriptor(mass: 1.0, material: Self.steelMaterial, boundingBoxExtents: validExtent, jointCount: 0, semanticCategoryID: 32),
        ]
        for bad in invalidDescriptors {
            #expect(throws: BasaltError.self) { _ = try encoder.encode([bad]) }
        }
        #expect(throws: BasaltError.self) { _ = try encoder.encode([]) }

        let negMassTensor = MLXArray([Float(-1.0), 0.5, 0.4, 0.1, 0.5, 0.5, 0.5, 1.0], [1, 8])
        let nanTensor = MLXArray([Float.nan, 0.5, 0.4, 0.1, 0.5, 0.5, 0.5, 1.0], [1, 8])
        let hugeJointTensor = MLXArray([Float(1.0), 0.5, 0.4, 0.1, 0.5, 0.5, 0.5, 1e30], [1, 8])
        let validTensor = MLXArray([Float(2.0), 0.5, 0.4, 0.1, 0.5, 0.5, 0.5, 1.0], [1, 8])
        let validCat = MLXArray([Int32(1)], [1])
        #expect(throws: BasaltError.self) { _ = try encoder.encode(continuousPhysics: negMassTensor, semanticCategoryIDs: validCat) }
        #expect(throws: BasaltError.self) { _ = try encoder.encode(continuousPhysics: nanTensor, semanticCategoryIDs: validCat) }
        #expect(throws: BasaltError.self) { _ = try encoder.encode(continuousPhysics: hugeJointTensor, semanticCategoryIDs: validCat) }
        #expect(throws: BasaltError.self) { _ = try encoder.encode(continuousPhysics: validTensor, semanticCategoryIDs: MLXArray([Float(1.0)], [1])) }
        #expect(throws: BasaltError.self) { _ = try encoder.encode(continuousPhysics: validTensor, semanticCategoryIDs: MLXArray([Int32(99)], [1])) }
        #expect(throws: BasaltError.self) { _ = try encoder.encode(continuousPhysics: MLXArray([Float(1.0), 2.0], [1, 2]), semanticCategoryIDs: validCat) }
        #expect(throws: BasaltError.self) { _ = try SimReadyPhysicsEncoder(config: SimReadyPhysicsEncoderConfig(condDim: 1)) }
    }

    static func makeThreeMixedSamples() throws -> [SimReadyScultaSample] {
        let usdaSample = try SimReadyScultaSample.fromUSDA(
            assetID: "simready_crate_03", baseUSDA: Self.sampleBaseUSDA, physicsUSDA: Self.samplePhysicsUSDA
        )
        let dishSample = try SimReadyScultaSample.from(
            manifest: Self.makeDishwasherManifest(),
            pose: SimReadyArticulationPose(jointValues: ["door_hinge": 0.4]),
            semanticCategoryID: 7, semanticVocabSize: 64
        )
        let cabBase = try SimReadyScultaSample.from(
            manifest: Self.makeCabinetManifest(), semanticCategoryID: 11, semanticVocabSize: 64
        )
        let invalidHull = try SimReadyScultaSample(
            assetID: cabBase.assetID, tokenIDs: cabBase.tokenIDs, physics: cabBase.physics, partHullValid: [true, false]
        )
        return [usdaSample, dishSample, invalidHull]
    }

    @Test("SimReadyScultaBatcher orders deterministically and aligns tokens, physics features, and collision hull masks")
    func batcherDeterminismAlignmentAndCollisionMasks() throws {
        let samples = try Self.makeThreeMixedSamples()
        let batcher = try SimReadyScultaBatcher(batchSize: 3, maxSequenceLength: 128, maxParts: 8)
        let batchA = try #require(try batcher.makeBatches(from: samples, order: .sortedByAssetID, padToMultipleOf: 8).first)
        let batchB = try #require(try batcher.makeBatches(from: samples.reversed(), order: .sortedByAssetID, padToMultipleOf: 8).first)

        #expect(batchA.assetIDs == ["simready_cabinet_02", "simready_crate_03", "simready_dishwasher_01"])
        #expect(batchA.assetIDs == batchB.assetIDs)
        #expect(batchA.inputTokens.dim(1).isMultiple(of: 8))
        MLX.eval(
            batchA.inputTokens, batchA.targetTokens, batchA.tokenMask,
            batchA.physicsFeatures, batchA.semanticCategoryIDs,
            batchA.collisionHullMask, batchA.assetHullValidMask,
            batchB.inputTokens, batchB.physicsFeatures
        )
        #expect(batchA.inputTokens.asArray(Int32.self) == batchB.inputTokens.asArray(Int32.self))
        #expect(batchA.physicsFeatures.asArray(Float.self) == batchB.physicsFeatures.asArray(Float.self))
        #expect(batchA.collisionHullMask.shape == [3, 8])
        #expect(batchA.assetHullValidMask.asArray(Float.self) == [0.0, 1.0, 1.0])

        let hullFlat = batchA.collisionHullMask.asArray(Float.self)
        #expect(hullFlat[0] == 1.0 && hullFlat[1] == 0.0)
        #expect(hullFlat[8] == 1.0 && hullFlat[9] == 0.0)
        #expect(hullFlat[16] == 1.0 && hullFlat[17] == 1.0 && hullFlat[18] == 0.0)
        let physFlat = batchA.physicsFeatures.asArray(Float.self)
        #expect(Swift.abs(physFlat[0] - 32.2) < 1e-4 && Swift.abs(physFlat[8] - 14.5) < 1e-4 && Swift.abs(physFlat[16] - 48.5) < 1e-4)
    }

    @Test("SimReadyScultaBatcher seeded shuffle is order-invariant and rejects duplicate IDs or empty inputs")
    func batcherSeededShuffleAndValidationGuards() throws {
        let samples = try Self.makeThreeMixedSamples()
        let batcher = try SimReadyScultaBatcher(batchSize: 3, maxSequenceLength: 128, maxParts: 8)
        let shuffled1 = try batcher.makeBatches(from: samples, order: .seededShuffle(77))
        let shuffled2 = try batcher.makeBatches(from: samples.reversed(), order: .seededShuffle(77))
        #expect(shuffled1.count == 1 && shuffled1[0].assetIDs == shuffled2[0].assetIDs)
        #expect(throws: BasaltError.self) { _ = try batcher.makeBatches(from: [samples[1], samples[1]]) }
        #expect(throws: BasaltError.self) { _ = try batcher.makeBatches(from: []) }
        #expect(throws: BasaltError.self) { _ = try SimReadyScultaBatcher(batchSize: 0) }
    }
}

extension W48SimReadyScultaAdapterTests {
    @Test("SimReadyPhysicsConsistencyLoss matches FP64 reference in FP32 and handles invalid hull masks without NaN")
    func consistencyLossReferenceParityAndMasking() throws {
        let sampleA = try SimReadyScultaSample.from(manifest: Self.makeDishwasherManifest(), semanticCategoryID: 3, semanticVocabSize: 32, maxTokens: 16)
        let sampleBBase = try SimReadyScultaSample.from(manifest: Self.makeCabinetManifest(), semanticCategoryID: 5, semanticVocabSize: 32, maxTokens: 16)
        let sampleBInvalid = try SimReadyScultaSample(
            assetID: sampleBBase.assetID, tokenIDs: sampleBBase.tokenIDs, physics: sampleBBase.physics, partHullValid: [true, false]
        )
        let batcher = try SimReadyScultaBatcher(batchSize: 2, maxSequenceLength: 16, semanticVocabSize: 32, maxParts: 4)
        let batch = try batcher.makeBatches(from: [sampleA, sampleBInvalid], order: .preserveOrder)[0]
        let seqLen = batch.inputTokens.dim(1)
        let logits = MLXRandom.normal([2, seqLen, SimReadyScultaTokenizer.vocabSize], dtype: .float32, key: MLXRandom.key(4810)) * Float(0.25)
        let predPhys = MLXArray([Float(3.5), 0.4, 0.3, 0.5, 0.5, 0.6, 99.0, 99.0, 99.0, 99.0, 99.0, 99.0], [2, 6])
        let lossCfg = SimReadyPhysicsConsistencyConfig(tokenWeight: 1.0, massWeight: 0.5, frictionWeight: 0.25, extentsWeight: 0.5, huberDelta: 1.0)
        let outFP32 = try SimReadyPhysicsConsistencyLoss.compute(tokenLogits: logits, predictedLogPhysics: predPhys, batch: batch, config: lossCfg)
        let outBF16 = try SimReadyPhysicsConsistencyLoss.compute(
            tokenLogits: logits.asType(.bfloat16), predictedLogPhysics: predPhys.asType(.bfloat16), batch: batch, config: lossCfg
        )
        MLX.eval(outFP32.totalLoss, outFP32.tokenCrossEntropyLoss, outFP32.massLoss, outFP32.physicsLoss, outBF16.totalLoss)
        #expect(outFP32.totalLoss.dtype == .float32 && outFP32.totalLoss.item(Float.self).isFinite && outFP32.totalLoss.item(Float.self) > 0)
        #expect(outBF16.totalLoss.dtype == .float32 && outBF16.totalLoss.item(Float.self).isFinite)

        let expectedMassHuber = Self.huberScalar(Double(Float(3.5)) - Foundation.log1p(sampleA.physics.mass), delta: 1.0)
        #expect(Swift.abs(Double(outFP32.massLoss.item(Float.self)) - expectedMassHuber) < 1e-4)

        let allInvalidBatch = try batcher.makeBatches(from: [sampleBInvalid], order: .preserveOrder)[0]
        let singleLogits = logits[0 ..< 1, 0 ..< allInvalidBatch.inputTokens.dim(1), 0...]
        let zeroHullOut = try SimReadyPhysicsConsistencyLoss.compute(
            tokenLogits: singleLogits, predictedLogPhysics: predPhys[1 ..< 2, 0...], batch: allInvalidBatch, config: lossCfg
        )
        MLX.eval(zeroHullOut.physicsLoss, zeroHullOut.totalLoss, zeroHullOut.tokenCrossEntropyLoss)
        #expect(zeroHullOut.physicsLoss.item(Float.self) == 0.0 && zeroHullOut.totalLoss.item(Float.self).isFinite)
        #expect(Swift.abs(zeroHullOut.totalLoss.item(Float.self) - zeroHullOut.tokenCrossEntropyLoss.item(Float.self)) < 1e-5)

        let unmasked = try SimReadyPhysicsConsistencyLoss.compute(
            tokenLogits: logits, targetTokens: batch.targetTokens,
            predictedLogPhysics: predPhys, targetPhysicsFeatures: batch.physicsFeatures, config: lossCfg
        )
        MLX.eval(unmasked.totalLoss)
        #expect(unmasked.totalLoss.item(Float.self).isFinite && unmasked.totalLoss.item(Float.self) > 0)
        #expect(throws: BasaltError.self) {
            _ = try SimReadyPhysicsConsistencyLoss.compute(
                tokenLogits: logits, predictedLogPhysics: predPhys[0..., 0 ..< 4], batch: batch, config: lossCfg
            )
        }
        #expect(throws: BasaltError.self) {
            _ = try SimReadyPhysicsConsistencyLoss.compute(
                tokenLogits: logits, predictedLogPhysics: predPhys, batch: batch,
                config: SimReadyPhysicsConsistencyConfig(huberDelta: 0.0)
            )
        }
    }

    @Test("SimReadyPhysicsEncoder yields finite non-zero valueAndGrad gradients in train(true) mode")
    func physicsEncoderValueAndGradInTrainMode() throws {
        let encCfg = SimReadyPhysicsEncoderConfig(condDim: 16, hiddenDim: 24, semanticVocabSize: 32, semanticEmbedDim: 8)
        let encoder = try SimReadyPhysicsEncoder(config: encCfg, seed: 4820)
        let dish = try SimReadyPhysicsDescriptor.from(manifest: Self.makeDishwasherManifest(), semanticCategoryID: 2, semanticVocabSize: 32)
        let cab = try SimReadyPhysicsDescriptor.from(manifest: Self.makeCabinetManifest(), semanticCategoryID: 5, semanticVocabSize: 32)
        let rawPhys = try MLXArray(dish.continuousFeaturesFP32() + cab.continuousFeaturesFP32(), [2, 8])
        let rawCats = MLXArray([Int32(2), Int32(5)], [2])
        let targetCond = MLXRandom.normal([2, 16], dtype: .float32, key: MLXRandom.key(4821))
        MLX.eval(rawPhys, rawCats, targetCond)

        let prevTrain = encoder.training
        encoder.train(true)
        let encVG = MLXNN.valueAndGrad(model: encoder) { module, arrays in
            [MLX.mean(MLX.square(module(continuousPhysics: arrays[0], semanticCategoryIDs: arrays[1]) - arrays[2]))]
        }
        let (lossVals, grads) = encVG(encoder, [rawPhys, rawCats, targetCond])
        encoder.train(prevTrain)
        MLX.eval(lossVals, grads)
        #expect(lossVals[0].item(Float.self).isFinite)
        for (key, grad) in grads.flattened() {
            let arr = grad.asArray(Float.self)
            #expect(arr.allSatisfy { $0.isFinite }, "non-finite encoder grad for \(key)")
            #expect(arr.contains { Swift.abs($0) > 1e-12 }, "zero encoder grad for \(key)")
        }
    }

    @Test("SimReadyScultaAdapter end-to-end valueAndGradStep produces finite non-zero gradients and lowers loss across optimizer steps")
    func adapterEndToEndValueAndGradInTrainMode() throws {
        let encCfg = SimReadyPhysicsEncoderConfig(condDim: 16, hiddenDim: 24, semanticVocabSize: 32, semanticEmbedDim: 8)
        let sampleA = try SimReadyScultaSample.from(manifest: Self.makeDishwasherManifest(), semanticCategoryID: 2, semanticVocabSize: 32, maxTokens: 32)
        let sampleB = try SimReadyScultaSample.from(manifest: Self.makeCabinetManifest(), semanticCategoryID: 5, semanticVocabSize: 32, maxTokens: 32)
        let batcher = try SimReadyScultaBatcher(batchSize: 2, maxSequenceLength: 32, semanticVocabSize: 32, maxParts: 8)
        let batch = try batcher.makeBatches(from: [sampleA, sampleB], order: .sortedByAssetID, padToMultipleOf: 8)[0]

        let adapterCfg = SimReadyScultaAdapterConfig(vocabSize: SimReadyScultaTokenizer.vocabSize, modelDim: 24, physicsEncoder: encCfg)
        let adapter = try SimReadyScultaAdapter(config: adapterCfg, seed: 4830)
        adapter.train(false)
        let optimizer = AdamW(learningRate: 1e-2, weightDecay: 0.0)
        var stepLosses: [Float] = []
        for step in 0 ..< 4 {
            let (lossArr, grads) = try adapter.valueAndGradStep(batch: batch)
            MLX.eval(lossArr, grads)
            #expect(!adapter.training)
            let lossVal = lossArr.item(Float.self)
            #expect(lossVal.isFinite && lossVal > 0)
            stepLosses.append(lossVal)
            if step == 0 {
                let flatGrads = Dictionary(grads.flattened(), uniquingKeysWith: { _, latest in latest })
                #expect(flatGrads.count == 18)
                for (key, grad) in flatGrads {
                    let arr = grad.asArray(Float.self)
                    #expect(arr.allSatisfy { $0.isFinite }, "non-finite adapter grad for \(key)")
                    #expect(arr.contains { Swift.abs($0) > 1e-12 }, "zero adapter grad for \(key)")
                }
            }
            optimizer.update(model: adapter, gradients: grads)
            MLX.eval(adapter, optimizer)
        }
        let firstLoss = try #require(stepLosses.first)
        let lastLoss = try #require(stepLosses.last)
        #expect(lastLoss < firstLoss)
    }

    static func huberScalar(_ diff: Double, delta: Double) -> Double {
        let a = Swift.abs(diff)
        return a <= delta ? 0.5 * diff * diff : delta * (a - 0.5 * delta)
    }
}

extension W48SimReadyScultaAdapterTests {
    @Test("SimReady category and joint counts survive Int32 and Float32 storage exactly")
    func exactPhysicsCounts() throws {
        func descriptor(_ joints: Int, _ category: Int) -> SimReadyPhysicsDescriptor {
            SimReadyPhysicsDescriptor(
                mass: 1, material: Self.steelMaterial, boundingBoxExtents: SIMD3(1, 1, 1),
                jointCount: joints, semanticCategoryID: category)
        }
        let limit = Int(Int32.max)
        try descriptor(1 << 24, limit).validate()
        #expect(throws: BasaltError.self) { try descriptor(0, limit + 1).validate(semanticVocabSize: limit + 2) }
        #expect(throws: BasaltError.self) { try descriptor((1 << 24) + 1, 0).continuousFeaturesFP32() }
        let encoder = try SimReadyPhysicsEncoder(seed: 47)
        let fractional = MLXArray([Float(1), 0, 0, 0, 1, 1, 1, 1.5], [1, 8])
        let rounded = MLXArray([Int32(1), 0, 0, 0, 1, 1, 1, (1 << 24) + 1], [1, 8])
        for tensor in [fractional, rounded] {
            #expect(throws: BasaltError.self) {
                try encoder.encode(continuousPhysics: tensor, semanticCategoryIDs: MLXArray([Int32(0)]))
            }
        }
    }

    @Test("SimReady accepts real Float64 features only on the CPU stream")
    func doubleFeaturesStayOnCPU() throws {
        let physics = Device.withDefaultDevice(.cpu) { MLXArray([Double(1), 0, 0, 0, 1, 1, 1, 2], [1, 8]) }
        try Device.withDefaultDevice(.cpu) {
            let encoder = try SimReadyPhysicsEncoder(seed: 47)
            try #require(physics.dtype == .float64)
            #expect(throws: BasaltError.self) {
                try encoder.encode(continuousPhysics: physics.asType(.complex64), semanticCategoryIDs: MLXArray([Int32(1)]))
            }
            let cond = try encoder.encode(continuousPhysics: physics, semanticCategoryIDs: MLXArray([Int32(1)]))
            #expect(cond.asArray(Float.self).allSatisfy { $0.isFinite })
        }
        if Device.defaultDevice() == .gpu {
            let encoder = try SimReadyPhysicsEncoder(seed: 47)
            #expect(throws: BasaltError.self) {
                try encoder.encode(continuousPhysics: physics, semanticCategoryIDs: MLXArray([Int32(1)]))
            }
        }
    }

    @Test("SimReady rejects invalid token indices before embedding and cross entropy, including padding")
    func checkAdapterVocabulary() throws {
        let physics = SimReadyPhysicsDescriptor(
            mass: 1, material: Self.steelMaterial, boundingBoxExtents: SIMD3(1, 1, 1), jointCount: 0)
        let adapter = try SimReadyScultaAdapter(config: .init(vocabSize: 4, modelDim: 8), seed: 48)
        let batcher = try SimReadyScultaBatcher(batchSize: 1, vocabSize: 12, padTokenID: 8)
        for tokens: [Int32] in [[4, 0], [0, 4], [0, 1]] {
            let row = try SimReadyScultaSample(assetID: "one", tokenIDs: tokens, physics: physics, partHullValid: [true])
            let batch = try #require(try batcher.makeBatches(from: [row], padToMultipleOf: tokens == [0, 1] ? 2 : 1).first)
            #expect(throws: BasaltError.self) { try adapter.valueAndGradStep(batch: batch) }
        }
        let features = MLXArray(try physics.continuousFeaturesFP32(), [1, 8])
        for bad in [MLXArray(-1), MLXArray(4), MLXArray(Float(1.5)), MLXArray(Int64(1) << 32), MLXArray(UInt64.max)] {
            #expect(throws: BasaltError.self) {
                try SimReadyPhysicsConsistencyLoss.compute(
                    tokenLogits: MLXArray.ones([1, 1, 4]), targetTokens: bad.reshaped(1, 1),
                    predictedLogPhysics: MLXArray.zeros([1, 6]), targetPhysicsFeatures: features)
            }
        }
    }
}
