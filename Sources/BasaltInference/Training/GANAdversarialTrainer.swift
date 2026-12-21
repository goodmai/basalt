import BasaltCore
import Foundation
import MLX
import MLXNN
import MLXOptimizers

private func ganLeakyActivation(_ x: MLXArray, negativeSlope: Float) -> MLXArray {
    let x32 = x.asType(.float32)
    let slope = MLXArray(negativeSlope, dtype: .float32)
    return MLX.which(x32 .>= Float(0), x32, slope * x32)
}

public final class MLPGenerator: Module {
    @ModuleInfo(key: "fc1") public var fc1: Linear
    @ModuleInfo(key: "fc2") public var fc2: Linear

    public let latentDim: Int
    public let hiddenDim: Int
    public let dataDim: Int
    public let negativeSlope: Float

    public init(
        latentDim: Int,
        hiddenDim: Int,
        dataDim: Int,
        negativeSlope: Float = 0.2
    ) throws(BasaltError) {
        guard latentDim > 0, hiddenDim > 0, dataDim > 0 else {
            throw .modelConfigurationInvalid(
                path: "gan.generator",
                reason: "dimensions must be positive, got latent=\(latentDim) hidden=\(hiddenDim) data=\(dataDim)"
            )
        }
        guard negativeSlope.isFinite else {
            throw .modelConfigurationInvalid(
                path: "gan.generator",
                reason: "negativeSlope must be finite, got \(negativeSlope)"
            )
        }
        self.latentDim = latentDim
        self.hiddenDim = hiddenDim
        self.dataDim = dataDim
        self.negativeSlope = negativeSlope
        self._fc1.wrappedValue = Linear(latentDim, hiddenDim, bias: true)
        self._fc2.wrappedValue = Linear(hiddenDim, dataDim, bias: true)
        super.init()
        eval(self)
    }

    public convenience init(
        config: GANTrainingConfiguration,
        negativeSlope: Float = 0.2
    ) throws(BasaltError) {
        let valid = try config.validated()
        try self.init(
            latentDim: valid.latentDim,
            hiddenDim: valid.hiddenDim,
            dataDim: valid.dataDim,
            negativeSlope: negativeSlope
        )
    }

    public func callAsFunction(_ noise: MLXArray) -> MLXArray {
        let hidden = ganLeakyActivation(fc1(noise.asType(.float32)), negativeSlope: negativeSlope)
        return fc2(hidden).asType(.float32)
    }
}

public final class MLPDiscriminator: Module {
    @ModuleInfo(key: "fc1") public var fc1: Linear
    @ModuleInfo(key: "fc2") public var fc2: Linear

    public let dataDim: Int
    public let hiddenDim: Int
    public let negativeSlope: Float

    public init(
        dataDim: Int,
        hiddenDim: Int,
        negativeSlope: Float = 0.2
    ) throws(BasaltError) {
        guard dataDim > 0, hiddenDim > 0 else {
            throw .modelConfigurationInvalid(
                path: "gan.discriminator",
                reason: "dimensions must be positive, got data=\(dataDim) hidden=\(hiddenDim)"
            )
        }
        guard negativeSlope.isFinite else {
            throw .modelConfigurationInvalid(
                path: "gan.discriminator",
                reason: "negativeSlope must be finite, got \(negativeSlope)"
            )
        }
        self.dataDim = dataDim
        self.hiddenDim = hiddenDim
        self.negativeSlope = negativeSlope
        self._fc1.wrappedValue = Linear(dataDim, hiddenDim, bias: true)
        self._fc2.wrappedValue = Linear(hiddenDim, 1, bias: true)
        super.init()
        eval(self)
    }

    public convenience init(
        config: GANTrainingConfiguration,
        negativeSlope: Float = 0.2
    ) throws(BasaltError) {
        let valid = try config.validated()
        try self.init(
            dataDim: valid.dataDim,
            hiddenDim: valid.hiddenDim,
            negativeSlope: negativeSlope
        )
    }

    public func callAsFunction(_ samples: MLXArray) -> MLXArray {
        let hidden = ganLeakyActivation(fc1(samples.asType(.float32)), negativeSlope: negativeSlope)
        return fc2(hidden).asType(.float32)
    }
}

public enum GANLossFunctions {
    public static func stableSoftplus(_ x: MLXArray) -> MLXArray {
        MLX.logAddExp(x.asType(.float32), MLXArray(Float(0), dtype: .float32))
    }

    public static func discriminatorLoss(
        realLogits: MLXArray,
        fakeLogits: MLXArray,
        objective: GANObjectiveKind
    ) -> MLXArray {
        let real32 = realLogits.asType(.float32)
        let fake32 = fakeLogits.asType(.float32)
        switch objective {
        case .nonSaturatingBCE:
            return mean(stableSoftplus(-real32)) + mean(stableSoftplus(fake32))
        case .hinge:
            let zero = MLXArray(Float(0), dtype: .float32)
            let one = MLXArray(Float(1), dtype: .float32)
            return mean(maximum(zero, one - real32)) + mean(maximum(zero, one + fake32))
        case .wasserstein:
            return mean(fake32) - mean(real32)
        }
    }

    public static func generatorLoss(
        fakeLogits: MLXArray,
        objective: GANObjectiveKind
    ) -> MLXArray {
        let fake32 = fakeLogits.asType(.float32)
        switch objective {
        case .nonSaturatingBCE:
            return mean(stableSoftplus(-fake32))
        case .hinge, .wasserstein:
            return -mean(fake32)
        }
    }

    public static func r1GradientPenalty(
        discriminator: MLPDiscriminator,
        realSamples: MLXArray
    ) -> MLXArray {
        let x32 = realSamples.asType(.float32)
        let gradFn = grad { (x: MLXArray) -> MLXArray in
            sum(discriminator(x))
        }
        let dLogitsDx = gradFn(x32)
        let squaredNormPerSample = sum(square(dLogitsDx), axis: -1)
        return MLXArray(Float(0.5), dtype: .float32) * mean(squaredNormPerSample)
    }
}

public struct GANDiscriminatorStepResult: Sendable, Equatable {
    public let loss: Float
    public let realScoreMean: Float
    public let fakeScoreMean: Float
    public let r1Penalty: Float

    public init(
        loss: Float,
        realScoreMean: Float,
        fakeScoreMean: Float,
        r1Penalty: Float
    ) {
        self.loss = loss
        self.realScoreMean = realScoreMean
        self.fakeScoreMean = fakeScoreMean
        self.r1Penalty = r1Penalty
    }
}

public struct GANAdversarialTrainer: Sendable {
    public let config: GANTrainingConfiguration

    public init(config: GANTrainingConfiguration) throws(BasaltError) {
        self.config = try config.validated()
    }

    public func makeOptimizers(
        betas: (Float, Float) = (0.5, 0.999)
    ) -> (generator: Adam, discriminator: Adam) {
        (
            generator: Adam(learningRate: config.generatorLR, betas: betas),
            discriminator: Adam(learningRate: config.discriminatorLR, betas: betas)
        )
    }

    public func discriminatorStep(
        generator: MLPGenerator,
        discriminator: MLPDiscriminator,
        realBatch: MLXArray,
        noise: MLXArray,
        optimizer: some Optimizer
    ) throws(BasaltError) -> GANDiscriminatorStepResult {
        try validateModules(generator: generator, discriminator: discriminator)
        try validateRealBatch(realBatch)
        try validateNoiseBatch(noise)
        let real32 = realBatch.asType(.float32)
        let fakeDetached = stopGradient(generator(noise.asType(.float32)))
        let objective = config.objective
        let r1Weight = config.r1PenaltyWeight
        let stepFn = valueAndGrad(model: discriminator) { disc, arrays in
            Self.discriminatorLossAndAux(
                discriminator: disc,
                realSamples: arrays[0],
                fakeSamples: arrays[1],
                objective: objective,
                r1PenaltyWeight: r1Weight
            )
        }
        let (values, grads) = stepFn(discriminator, [real32, fakeDetached])
        eval(values, grads)
        let loss = values[0].item(Float.self)
        let realScore = values[1].item(Float.self)
        let fakeScore = values[2].item(Float.self)
        let r1Value = values[3].item(Float.self)
        guard loss.isFinite, realScore.isFinite, fakeScore.isFinite, r1Value.isFinite else {
            throw .inferenceError("gan: discriminator step produced non-finite metrics")
        }
        optimizer.update(model: discriminator, gradients: grads)
        eval(discriminator, optimizer)
        return GANDiscriminatorStepResult(
            loss: loss,
            realScoreMean: realScore,
            fakeScoreMean: fakeScore,
            r1Penalty: r1Value
        )
    }

    public func generatorStep(
        generator: MLPGenerator,
        discriminator: MLPDiscriminator,
        noise: MLXArray,
        optimizer: some Optimizer
    ) throws(BasaltError) -> Float {
        try validateModules(generator: generator, discriminator: discriminator)
        try validateNoiseBatch(noise)
        let objective = config.objective
        let stepFn = valueAndGrad(model: generator) { gen, arrays in
            let fakeSamples = gen(arrays[0])
            let fakeLogits = discriminator(fakeSamples)
            return [GANLossFunctions.generatorLoss(fakeLogits: fakeLogits, objective: objective)]
        }
        let (values, grads) = stepFn(generator, [noise.asType(.float32)])
        eval(values, grads)
        let loss = values[0].item(Float.self)
        guard loss.isFinite else {
            throw .inferenceError("gan: generator loss became non-finite")
        }
        optimizer.update(model: generator, gradients: grads)
        eval(generator, optimizer)
        return loss
    }

    public func step(
        generator: MLPGenerator,
        discriminator: MLPDiscriminator,
        realBatch: MLXArray,
        noise: MLXArray,
        genOptimizer: some Optimizer,
        discOptimizer: some Optimizer
    ) throws(BasaltError) -> GANStepMetrics {
        var discLossSum = 0.0
        var realScoreSum = 0.0
        var fakeScoreSum = 0.0
        var r1Sum = 0.0
        for _ in 0 ..< config.discriminatorSteps {
            let discResult = try discriminatorStep(
                generator: generator,
                discriminator: discriminator,
                realBatch: realBatch,
                noise: noise,
                optimizer: discOptimizer
            )
            discLossSum += Double(discResult.loss)
            realScoreSum += Double(discResult.realScoreMean)
            fakeScoreSum += Double(discResult.fakeScoreMean)
            r1Sum += Double(discResult.r1Penalty)
        }
        let genLoss = try generatorStep(
            generator: generator,
            discriminator: discriminator,
            noise: noise,
            optimizer: genOptimizer
        )
        let count = Double(config.discriminatorSteps)
        return GANStepMetrics(
            discriminatorLoss: Float(discLossSum / count),
            generatorLoss: genLoss,
            realScoreMean: Float(realScoreSum / count),
            fakeScoreMean: Float(fakeScoreSum / count),
            r1Penalty: Float(r1Sum / count)
        )
    }

    private static func discriminatorLossAndAux(
        discriminator: MLPDiscriminator,
        realSamples: MLXArray,
        fakeSamples: MLXArray,
        objective: GANObjectiveKind,
        r1PenaltyWeight: Float
    ) -> [MLXArray] {
        let realLogits = discriminator(realSamples)
        let fakeLogits = discriminator(fakeSamples)
        let baseLoss = GANLossFunctions.discriminatorLoss(
            realLogits: realLogits,
            fakeLogits: fakeLogits,
            objective: objective
        )
        let r1: MLXArray
        let totalLoss: MLXArray
        if r1PenaltyWeight > 0 {
            r1 = GANLossFunctions.r1GradientPenalty(
                discriminator: discriminator,
                realSamples: realSamples
            )
            totalLoss = baseLoss + MLXArray(r1PenaltyWeight, dtype: .float32) * r1
        } else {
            r1 = MLXArray(Float(0), dtype: .float32)
            totalLoss = baseLoss
        }
        return [
            totalLoss,
            stopGradient(mean(realLogits)),
            stopGradient(mean(fakeLogits)),
            stopGradient(r1),
        ]
    }

    private func validateModules(
        generator: MLPGenerator,
        discriminator: MLPDiscriminator
    ) throws(BasaltError) {
        guard generator.latentDim == config.latentDim else {
            throw .invalidRequestStructure(
                details: "gan: generator latentDim \(generator.latentDim) does not match trainer config \(config.latentDim)"
            )
        }
        guard generator.dataDim == config.dataDim else {
            throw .invalidRequestStructure(
                details: "gan: generator dataDim \(generator.dataDim) does not match trainer config \(config.dataDim)"
            )
        }
        guard discriminator.dataDim == config.dataDim else {
            throw .invalidRequestStructure(
                details: "gan: discriminator dataDim \(discriminator.dataDim) does not match trainer config \(config.dataDim)"
            )
        }
    }

    private func validateRealBatch(_ realBatch: MLXArray) throws(BasaltError) {
        guard realBatch.ndim == 2, realBatch.dim(0) > 0, realBatch.dim(1) == config.dataDim else {
            throw .invalidRequestStructure(
                details: "gan: expected realBatch shape [B, \(config.dataDim)] with B > 0, got \(realBatch.shape)"
            )
        }
    }

    private func validateNoiseBatch(_ noise: MLXArray) throws(BasaltError) {
        guard noise.ndim == 2, noise.dim(0) > 0, noise.dim(1) == config.latentDim else {
            throw .invalidRequestStructure(
                details: "gan: expected noise shape [B, \(config.latentDim)] with B > 0, got \(noise.shape)"
            )
        }
    }
}
