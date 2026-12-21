import Foundation
import MLX
import MLXNN
import MLXOptimizers
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("GAN adversarial training objectives, stopGradient isolation, and alternating step parity (#816)", .serialized)
struct GANAdversarialTrainerTests {
    private static func snapshotBitPatterns(_ module: Module) -> [String: [UInt32]] {
        eval(module)
        var snapshot: [String: [UInt32]] = [:]
        for (key, value) in module.parameters().flattened() {
            let materialized = value.asType(.float32)
            eval(materialized)
            snapshot[key] = materialized.asArray(Float.self).map(\.bitPattern)
        }
        return snapshot
    }

    @Test("Invalid GANTrainingConfiguration values and malformed batches are rejected with BasaltError")
    func invalidConfigurationAndShapesRejected() throws {
        let badConfigs: [GANTrainingConfiguration] = [
            GANTrainingConfiguration(latentDim: 0, dataDim: 4, hiddenDim: 8),
            GANTrainingConfiguration(latentDim: 4, dataDim: -1, hiddenDim: 8),
            GANTrainingConfiguration(latentDim: 4, dataDim: 4, hiddenDim: 0),
            GANTrainingConfiguration(latentDim: 4, dataDim: 4, hiddenDim: 8, discriminatorSteps: 0),
            GANTrainingConfiguration(latentDim: 4, dataDim: 4, hiddenDim: 8, r1PenaltyWeight: -0.1),
            GANTrainingConfiguration(latentDim: 4, dataDim: 4, hiddenDim: 8, r1PenaltyWeight: .nan),
            GANTrainingConfiguration(latentDim: 4, dataDim: 4, hiddenDim: 8).withLearningRates(generator: 0, discriminator: 1e-4),
            GANTrainingConfiguration(latentDim: 4, dataDim: 4, hiddenDim: 8).withLearningRates(generator: 1e-4, discriminator: .infinity),
        ]

        for bad in badConfigs {
            #expect(throws: BasaltError.self) {
                _ = try bad.validated()
            }
            #expect(throws: BasaltError.self) {
                _ = try GANAdversarialTrainer(config: bad)
            }
        }

        #expect(throws: BasaltError.self) {
            _ = try MLPGenerator(latentDim: 0, hiddenDim: 8, dataDim: 4)
        }
        #expect(throws: BasaltError.self) {
            _ = try MLPDiscriminator(dataDim: 4, hiddenDim: 0)
        }
        #expect(throws: BasaltError.self) {
            _ = try GANLossReference.discriminatorLossReference(
                realLogits: [],
                fakeLogits: [0.5],
                objective: .nonSaturatingBCE
            )
        }
        #expect(throws: BasaltError.self) {
            _ = try GANLossReference.generatorLossReference(
                fakeLogits: [Double.nan],
                objective: .hinge
            )
        }

        let valid = GANTrainingConfiguration(
            latentDim: 4,
            dataDim: 6,
            hiddenDim: 12,
            objective: .wasserstein,
            discriminatorSteps: 2,
            r1PenaltyWeight: 0.5
        ).withLearningRates(generator: 1e-4, discriminator: 3e-4)
        let encoded = try JSONEncoder().encode(valid)
        let decoded = try JSONDecoder().decode(GANTrainingConfiguration.self, from: encoded)
        #expect(decoded == valid)

        let trainer = try GANAdversarialTrainer(config: valid)
        let generator = try MLPGenerator(config: valid)
        let discriminator = try MLPDiscriminator(config: valid)
        let (genOpt, discOpt) = trainer.makeOptimizers()
        let wrongReal = MLXArray.zeros([4, 5], dtype: .float32)
        let goodNoise = MLXArray.zeros([4, 4], dtype: .float32)
        #expect(throws: BasaltError.self) {
            _ = try trainer.step(
                generator: generator,
                discriminator: discriminator,
                realBatch: wrongReal,
                noise: goodNoise,
                genOptimizer: genOpt,
                discOptimizer: discOpt
            )
        }
    }

    @Test("MLX discriminator and generator losses match CPU Double reference across all objectives within 1e-5",
          arguments: GANObjectiveKind.allCases)
    func objectiveLossParityAgainstCPUReference(objective: GANObjectiveKind) throws {
        let realDoubles: [Double] = [-3.25, -0.5, 0.0, 0.75, 2.4, 5.1]
        let fakeDoubles: [Double] = [-4.0, -1.2, 0.0, 0.35, 1.8, 3.6]

        let refDLoss = try GANLossReference.discriminatorLossReference(
            realLogits: realDoubles,
            fakeLogits: fakeDoubles,
            objective: objective
        )
        let refGLoss = try GANLossReference.generatorLossReference(
            fakeLogits: fakeDoubles,
            objective: objective
        )

        let realMLX = MLXArray(realDoubles.map(Float.init), [realDoubles.count, 1])
        let fakeMLX = MLXArray(fakeDoubles.map(Float.init), [fakeDoubles.count, 1])
        let mlxDLoss = GANLossFunctions.discriminatorLoss(
            realLogits: realMLX,
            fakeLogits: fakeMLX,
            objective: objective
        )
        let mlxGLoss = GANLossFunctions.generatorLoss(
            fakeLogits: fakeMLX,
            objective: objective
        )
        eval(mlxDLoss, mlxGLoss)

        let dVal = Double(mlxDLoss.item(Float.self))
        let gVal = Double(mlxGLoss.item(Float.self))
        #expect(dVal.isFinite)
        #expect(gVal.isFinite)
        #expect(abs(dVal - refDLoss) < 1e-5)
        #expect(abs(gVal - refGLoss) < 1e-5)

        let zeros = MLXArray.zeros([4, 1], dtype: .float32)
        let eqD = GANLossFunctions.discriminatorLoss(realLogits: zeros, fakeLogits: zeros, objective: objective)
        let eqG = GANLossFunctions.generatorLoss(fakeLogits: zeros, objective: objective)
        eval(eqD, eqG)
        switch objective {
        case .nonSaturatingBCE:
            #expect(abs(Double(eqD.item(Float.self)) - 2.0 * Foundation.log(2.0)) < 1e-5)
            #expect(abs(Double(eqG.item(Float.self)) - Foundation.log(2.0)) < 1e-5)
        case .hinge:
            #expect(abs(Double(eqD.item(Float.self)) - 2.0) < 1e-5)
            #expect(abs(Double(eqG.item(Float.self))) < 1e-5)
        case .wasserstein:
            #expect(abs(Double(eqD.item(Float.self))) < 1e-5)
            #expect(abs(Double(eqG.item(Float.self))) < 1e-5)
        }
    }

    @Test("Extreme logits (±50) stay finite with exact CPU reference parity and finite gradients across all objectives",
          arguments: GANObjectiveKind.allCases)
    func extremeLogitsStabilityAndFiniteGradients(objective: GANObjectiveKind) throws {
        let extremeReal: [Double] = [-50.0, 50.0, -50.0, 50.0]
        let extremeFake: [Double] = [50.0, -50.0, 50.0, -50.0]

        let refDLoss = try GANLossReference.discriminatorLossReference(
            realLogits: extremeReal,
            fakeLogits: extremeFake,
            objective: objective
        )
        let refGLoss = try GANLossReference.generatorLossReference(
            fakeLogits: extremeFake,
            objective: objective
        )

        let realMLX = MLXArray(extremeReal.map(Float.init), [extremeReal.count, 1])
        let fakeMLX = MLXArray(extremeFake.map(Float.init), [extremeFake.count, 1])

        let dLoss = GANLossFunctions.discriminatorLoss(
            realLogits: realMLX,
            fakeLogits: fakeMLX,
            objective: objective
        )
        let gLoss = GANLossFunctions.generatorLoss(
            fakeLogits: fakeMLX,
            objective: objective
        )
        let dGradReal = grad { r in
            GANLossFunctions.discriminatorLoss(realLogits: r, fakeLogits: fakeMLX, objective: objective)
        }(realMLX)
        let dGradFake = grad { f in
            GANLossFunctions.discriminatorLoss(realLogits: realMLX, fakeLogits: f, objective: objective)
        }(fakeMLX)
        let gGradFake = grad { f in
            GANLossFunctions.generatorLoss(fakeLogits: f, objective: objective)
        }(fakeMLX)
        eval(dLoss, gLoss, dGradReal, dGradFake, gGradFake)

        let dVal = Double(dLoss.item(Float.self))
        let gVal = Double(gLoss.item(Float.self))
        #expect(dVal.isFinite)
        #expect(gVal.isFinite)
        #expect(abs(dVal - refDLoss) < 1e-5)
        #expect(abs(gVal - refGLoss) < 1e-5)

        for gradArray in [dGradReal, dGradFake, gGradFake] {
            let values = gradArray.asArray(Float.self)
            let nonFiniteCount = values.count { !$0.isFinite }
            #expect(nonFiniteCount == 0)
        }
    }
}

extension GANAdversarialTrainerTests {
    @Test("R1 gradient penalty matches central finite differences of discriminator logits with respect to real inputs")
    func r1GradientPenaltyMatchesFiniteDifference() throws {
        let discriminator = try withRandomState(MLXRandom.RandomState(seed: 101)) {
            try MLPDiscriminator(dataDim: 4, hiddenDim: 8)
        }
        let xValues: [Float] = [
            0.4, -0.7, 0.9, -0.3,
            -0.5, 0.6, -0.8, 0.2,
            0.7, 0.3, -0.4, -0.6,
        ]
        let realSamples = MLXArray(xValues, [3, 4])
        let mlxR1 = GANLossFunctions.r1GradientPenalty(
            discriminator: discriminator,
            realSamples: realSamples
        )
        eval(mlxR1)

        let eps: Float = 1e-3
        var normSqSum = 0.0
        for row in 0 ..< 3 {
            var rowNormSq = 0.0
            for col in 0 ..< 4 {
                var plus = xValues
                var minus = xValues
                plus[row * 4 + col] += eps
                minus[row * 4 + col] -= eps
                let outPlus = discriminator(MLXArray(plus, [3, 4]))
                let outMinus = discriminator(MLXArray(minus, [3, 4]))
                eval(outPlus, outMinus)
                let pVals = outPlus.asArray(Float.self)
                let mVals = outMinus.asArray(Float.self)
                let partial = Double(pVals[row] - mVals[row]) / Double(2.0 * eps)
                rowNormSq += partial * partial
            }
            normSqSum += rowNormSq
        }
        let expectedR1 = 0.5 * (normSqSum / 3.0)
        let observedR1 = Double(mlxR1.item(Float.self))
        #expect(observedR1.isFinite)
        #expect(observedR1 > 0)
        #expect(abs(observedR1 - expectedR1) < 1e-3)
    }

    @Test("stopGradient isolates parameters bit-for-bit: D step leaves G unchanged and G step leaves D unchanged",
          arguments: [Float(0.0), Float(1.0)])
    func parameterIsolationAcrossAlternatingSteps(r1PenaltyWeight: Float) throws {
        let config = GANTrainingConfiguration(
            latentDim: 4,
            dataDim: 6,
            hiddenDim: 12,
            objective: .nonSaturatingBCE,
            discriminatorSteps: 1,
            r1PenaltyWeight: r1PenaltyWeight
        ).withLearningRates(generator: 1e-2, discriminator: 1e-2)
        let (generator, discriminator) = try withRandomState(MLXRandom.RandomState(seed: 202)) {
            (try MLPGenerator(config: config), try MLPDiscriminator(config: config))
        }
        let trainer = try GANAdversarialTrainer(config: config)
        let (genOpt, discOpt) = trainer.makeOptimizers()
        let realBatch = MLXRandom.normal([8, config.dataDim], dtype: .float32, key: MLXRandom.key(7))
        let noise = MLXRandom.normal([8, config.latentDim], dtype: .float32, key: MLXRandom.key(11))
        eval(realBatch, noise)

        let genBeforeD = Self.snapshotBitPatterns(generator)
        let discBeforeD = Self.snapshotBitPatterns(discriminator)
        let discStep = try trainer.discriminatorStep(
            generator: generator, discriminator: discriminator,
            realBatch: realBatch, noise: noise, optimizer: discOpt
        )
        #expect(discStep.loss.isFinite)
        #expect(Self.snapshotBitPatterns(generator) == genBeforeD)
        #expect(Self.snapshotBitPatterns(discriminator) != discBeforeD)
        #expect(r1PenaltyWeight > 0 ? discStep.r1Penalty > 0 : discStep.r1Penalty == 0)

        let discBeforeG = Self.snapshotBitPatterns(discriminator)
        let genBeforeG = Self.snapshotBitPatterns(generator)
        let genLoss = try trainer.generatorStep(
            generator: generator, discriminator: discriminator,
            noise: noise, optimizer: genOpt
        )
        #expect(genLoss.isFinite)
        #expect(Self.snapshotBitPatterns(discriminator) == discBeforeG)
        #expect(Self.snapshotBitPatterns(generator) != genBeforeG)
    }

    @Test("Multi-step alternating adversarial training stays finite and updates both networks across all objectives",
          arguments: GANObjectiveKind.allCases)
    func multiStepAlternatingTrainingConvergence(objective: GANObjectiveKind) throws {
        let r1Weight: Float = objective == .nonSaturatingBCE ? 0.5 : 0.0
        let dSteps = objective == .wasserstein ? 2 : 1
        let config = GANTrainingConfiguration(
            latentDim: 4, dataDim: 4, hiddenDim: 16,
            objective: objective, discriminatorSteps: dSteps, r1PenaltyWeight: r1Weight
        ).withLearningRates(generator: 1e-3, discriminator: 1e-3)
        let (generator, discriminator) = try withRandomState(MLXRandom.RandomState(seed: 303)) {
            (try MLPGenerator(config: config), try MLPDiscriminator(config: config))
        }
        let trainer = try GANAdversarialTrainer(config: config)
        let (genOpt, discOpt) = trainer.makeOptimizers()
        let initialGen = Self.snapshotBitPatterns(generator)
        let initialDisc = Self.snapshotBitPatterns(discriminator)

        var r1PositiveSeen = false
        for stepIndex in 0 ..< 10 {
            let realBatch = MLXRandom.normal([12, config.dataDim], dtype: .float32, key: MLXRandom.key(UInt64(1000 + stepIndex)))
                + MLXArray(Float(2.0), dtype: .float32)
            let noise = MLXRandom.normal([12, config.latentDim], dtype: .float32, key: MLXRandom.key(UInt64(2000 + stepIndex)))
            let metrics = try trainer.step(
                generator: generator, discriminator: discriminator,
                realBatch: realBatch, noise: noise,
                genOptimizer: genOpt, discOptimizer: discOpt
            )
            #expect(metrics.discriminatorLoss.isFinite && metrics.generatorLoss.isFinite)
            #expect(metrics.realScoreMean.isFinite && metrics.fakeScoreMean.isFinite)
            #expect(metrics.r1Penalty.isFinite && metrics.r1Penalty >= 0)
            if metrics.r1Penalty > 0 { r1PositiveSeen = true }
        }
        if r1Weight > 0 { #expect(r1PositiveSeen) }
        #expect(Self.snapshotBitPatterns(generator) != initialGen)
        #expect(Self.snapshotBitPatterns(discriminator) != initialDisc)

        let generated = generator(MLXRandom.normal([6, config.latentDim], dtype: .float32, key: MLXRandom.key(9999)))
        let scores = discriminator(generated)
        eval(generated, scores)
        #expect(generated.shape == [6, config.dataDim])
        #expect(scores.shape == [6, 1])
        #expect(generated.asArray(Float.self).count { !$0.isFinite } == 0)
        #expect(scores.asArray(Float.self).count { !$0.isFinite } == 0)
    }
}

extension GANAdversarialTrainerTests {
    @Test("GANAdversarialTrainer throws on NaN input without mutating discriminator or generator parameters")
    func nanBatchLeavesGANWeightsUntouched() throws {
        let config = try GANTrainingConfiguration(latentDim: 4, dataDim: 6, hiddenDim: 12, objective: .nonSaturatingBCE).validated()
        let generator = try MLPGenerator(latentDim: config.latentDim, hiddenDim: config.hiddenDim, dataDim: config.dataDim)
        let discriminator = try MLPDiscriminator(dataDim: config.dataDim, hiddenDim: config.hiddenDim)
        let trainer = try GANAdversarialTrainer(config: config)
        let (genOpt, discOpt) = trainer.makeOptimizers()
        eval(generator, discriminator)
        let beforeDisc = Self.snapshotBitPatterns(discriminator)
        let beforeGen = Self.snapshotBitPatterns(generator)
        let nanReal = MLXArray.full([4, config.dataDim], values: MLXArray(Float.nan, dtype: .float32))
        let cleanNoise = MLXRandom.normal([4, config.latentDim], dtype: .float32, key: MLXRandom.key(777))
        #expect(throws: BasaltError.self) {
            _ = try trainer.discriminatorStep(generator: generator, discriminator: discriminator, realBatch: nanReal, noise: cleanNoise, optimizer: discOpt)
        }
        #expect(Self.snapshotBitPatterns(discriminator) == beforeDisc)

        let nanNoise = MLXArray.full([4, config.latentDim], values: MLXArray(Float.nan, dtype: .float32))
        #expect(throws: BasaltError.self) {
            _ = try trainer.generatorStep(generator: generator, discriminator: discriminator, noise: nanNoise, optimizer: genOpt)
        }
        #expect(Self.snapshotBitPatterns(generator) == beforeGen)
    }

    @Test("GANAdversarialTrainer rejects mismatched generator and discriminator dimensions before updating weights")
    func mismatchedModuleDimensionsRejected() throws {
        let config = try GANTrainingConfiguration(latentDim: 4, dataDim: 8, hiddenDim: 12, objective: .nonSaturatingBCE).validated()
        let trainer = try GANAdversarialTrainer(config: config)
        let (genOpt, discOpt) = trainer.makeOptimizers()
        let goodGen = try MLPGenerator(latentDim: 4, hiddenDim: 12, dataDim: 8)
        let badLatentGen = try MLPGenerator(latentDim: 5, hiddenDim: 12, dataDim: 8)
        let badDataGen = try MLPGenerator(latentDim: 4, hiddenDim: 12, dataDim: 6)
        let goodDisc = try MLPDiscriminator(dataDim: 8, hiddenDim: 12)
        let badDisc = try MLPDiscriminator(dataDim: 6, hiddenDim: 12)
        let real = MLXRandom.normal([4, 8], dtype: .float32, key: MLXRandom.key(778))
        let noise = MLXRandom.normal([4, 4], dtype: .float32, key: MLXRandom.key(779))
        let beforeGoodDisc = Self.snapshotBitPatterns(goodDisc)
        let beforeGoodGen = Self.snapshotBitPatterns(goodGen)

        #expect(throws: BasaltError.self) {
            _ = try trainer.discriminatorStep(generator: badLatentGen, discriminator: goodDisc, realBatch: real, noise: noise, optimizer: discOpt)
        }
        #expect(throws: BasaltError.self) {
            _ = try trainer.discriminatorStep(generator: badDataGen, discriminator: goodDisc, realBatch: real, noise: noise, optimizer: discOpt)
        }
        #expect(throws: BasaltError.self) {
            _ = try trainer.discriminatorStep(generator: goodGen, discriminator: badDisc, realBatch: real, noise: noise, optimizer: discOpt)
        }
        #expect(throws: BasaltError.self) {
            _ = try trainer.generatorStep(generator: badLatentGen, discriminator: goodDisc, noise: noise, optimizer: genOpt)
        }
        #expect(throws: BasaltError.self) {
            _ = try trainer.generatorStep(generator: goodGen, discriminator: badDisc, noise: noise, optimizer: genOpt)
        }
        #expect(Self.snapshotBitPatterns(goodDisc) == beforeGoodDisc)
        #expect(Self.snapshotBitPatterns(goodGen) == beforeGoodGen)
    }
}
