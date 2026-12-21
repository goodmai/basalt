import BasaltCore
import Foundation
import MLX

public struct DDPMSampler: Sendable {
    public let schedule: DDPMSchedule
    private let betas: [Float]
    private let alphas: [Float]
    private let alphasCumprod: [Float]

    public init(schedule: DDPMSchedule = DDPMSchedule()) throws(BasaltError) {
        let valid = try schedule.validated()
        self.schedule = valid
        self.betas = valid.betas
        self.alphas = valid.alphas
        self.alphasCumprod = valid.alphasCumprod
    }

    public func addNoise(
        clean: MLXArray,
        noise: MLXArray,
        timestep: Int
    ) throws(BasaltError) -> MLXArray {
        let idx = try validatedTimestep(timestep)
        let outDType = clean.dtype
        let alphaBar = Double(alphasCumprod[idx])
        let sqrtAlphaBar = Float(alphaBar.squareRoot())
        let sqrtOneMinusAlphaBar = Float(max(1.0 - alphaBar, 0.0).squareRoot())
        let noisy = sqrtAlphaBar * clean.asType(.float32) + sqrtOneMinusAlphaBar * noise.asType(.float32)
        return noisy.asType(outDType)
    }

    public func step(
        modelNoise: MLXArray,
        timestep: Int,
        sample: MLXArray,
        noise: MLXArray? = nil
    ) throws(BasaltError) -> MLXArray {
        let idx = try validatedTimestep(timestep)
        let outDType = sample.dtype
        let x = sample.asType(.float32)
        let eps = modelNoise.asType(.float32)
        let alphaBar = Double(alphasCumprod[idx])
        let alphaBarPrev = idx > 0 ? Double(alphasCumprod[idx - 1]) : 1.0
        let beta = Double(betas[idx])
        let alpha = Double(alphas[idx])
        let oneMinusAlphaBar = max(1.0 - alphaBar, Double(Float.leastNormalMagnitude))
        let predX0 = (x - Float(oneMinusAlphaBar.squareRoot()) * eps) / Float(alphaBar.squareRoot())
        if idx == 0 {
            return predX0.asType(outDType)
        }
        let coeffX0 = Float((alphaBarPrev.squareRoot() * beta) / oneMinusAlphaBar)
        let coeffXt = Float((alpha.squareRoot() * (1.0 - alphaBarPrev)) / oneMinusAlphaBar)
        let posteriorMean = coeffX0 * predX0 + coeffXt * x
        let posteriorVariance = max(((1.0 - alphaBarPrev) / oneMinusAlphaBar) * beta, 0.0)
        let z = (noise ?? MLXRandom.normal(sample.shape, dtype: .float32)).asType(.float32)
        return (posteriorMean + Float(posteriorVariance.squareRoot()) * z).asType(outDType)
    }

    private func validatedTimestep(_ timestep: Int) throws(BasaltError) -> Int {
        guard timestep >= 0, timestep < alphasCumprod.count else {
            throw .invalidRequestStructure(
                details: "DDPMSampler timestep \(timestep) out of bounds 0..<\(alphasCumprod.count)"
            )
        }
        return timestep
    }
}

public struct DDIMSampler: Sendable {
    public let schedule: DDPMSchedule
    private let alphasCumprod: [Float]

    public init(schedule: DDPMSchedule = DDPMSchedule()) throws(BasaltError) {
        let valid = try schedule.validated()
        self.schedule = valid
        self.alphasCumprod = valid.alphasCumprod
    }

    public func step(
        modelNoise: MLXArray,
        timestep: Int,
        prevTimestep: Int,
        sample: MLXArray,
        eta: Float = 0.0,
        noise: MLXArray? = nil
    ) throws(BasaltError) -> MLXArray {
        let idx = try validatedTimestep(timestep)
        guard prevTimestep < idx else {
            throw .invalidRequestStructure(
                details: "DDIMSampler prevTimestep (\(prevTimestep)) must be < timestep (\(idx))"
            )
        }
        guard eta.isFinite, eta >= 0 else {
            throw .invalidRequestStructure(
                details: "DDIMSampler eta must be finite and >= 0, got \(eta)"
            )
        }
        let outDType = sample.dtype
        let x = sample.asType(.float32)
        let eps = modelNoise.asType(.float32)
        let alphaBar = Double(alphasCumprod[idx])
        let alphaBarPrev = prevTimestep >= 0 ? Double(alphasCumprod[prevTimestep]) : 1.0
        let oneMinusAlphaBar = max(1.0 - alphaBar, Double(Float.leastNormalMagnitude))
        let predX0 = (x - Float(oneMinusAlphaBar.squareRoot()) * eps) / Float(alphaBar.squareRoot())
        let variance = max(
            ((1.0 - alphaBarPrev) / oneMinusAlphaBar) * (1.0 - alphaBar / alphaBarPrev),
            0.0
        )
        let sigma = Double(eta) * variance.squareRoot()
        let dirCoeff = max(1.0 - alphaBarPrev - sigma * sigma, 0.0).squareRoot()
        var prevSample = Float(alphaBarPrev.squareRoot()) * predX0 + Float(dirCoeff) * eps
        if sigma > 0 {
            let z = (noise ?? MLXRandom.normal(sample.shape, dtype: .float32)).asType(.float32)
            prevSample = prevSample + Float(sigma) * z
        }
        return prevSample.asType(outDType)
    }

    private func validatedTimestep(_ timestep: Int) throws(BasaltError) -> Int {
        guard timestep >= 0, timestep < alphasCumprod.count else {
            throw .invalidRequestStructure(
                details: "DDIMSampler timestep \(timestep) out of bounds 0..<\(alphasCumprod.count)"
            )
        }
        return timestep
    }
}

public struct ScoreSDEPredictorCorrector: Sendable {
    public let kind: ScoreSDEKind
    public let betaMin: Float
    public let betaMax: Float
    public let sigmaMin: Float
    public let sigmaMax: Float

    public init(
        kind: ScoreSDEKind,
        betaMin: Float = 0.1,
        betaMax: Float = 20.0,
        sigmaMin: Float = 0.01,
        sigmaMax: Float = 50.0
    ) throws(BasaltError) {
        guard betaMin.isFinite, betaMax.isFinite, betaMin > 0, betaMax >= betaMin else {
            throw .invalidRequestStructure(
                details: "ScoreSDEPredictorCorrector requires finite 0 < betaMin <= betaMax"
            )
        }
        guard sigmaMin.isFinite, sigmaMax.isFinite, sigmaMin > 0, sigmaMax > sigmaMin else {
            throw .invalidRequestStructure(
                details: "ScoreSDEPredictorCorrector requires finite 0 < sigmaMin < sigmaMax"
            )
        }
        self.kind = kind
        self.betaMin = betaMin
        self.betaMax = betaMax
        self.sigmaMin = sigmaMin
        self.sigmaMax = sigmaMax
    }

    public func predictorStep(
        sample: MLXArray,
        score: MLXArray,
        t: Float,
        dt: Float,
        noise: MLXArray? = nil
    ) throws(BasaltError) -> MLXArray {
        guard t.isFinite, t >= 0, t <= 1 else {
            throw .invalidRequestStructure(
                details: "ScoreSDEPredictorCorrector predictorStep requires t in [0, 1], got \(t)"
            )
        }
        guard dt.isFinite, dt > 0 else {
            throw .invalidRequestStructure(
                details: "ScoreSDEPredictorCorrector predictorStep requires finite dt > 0, got \(dt)"
            )
        }
        let outDType = sample.dtype
        let x = sample.asType(.float32)
        let s = score.asType(.float32)
        let driftCoeff = kind.drift(xScale: 1.0, t: t, betaMin: betaMin, betaMax: betaMax)
        let diffusion = kind.diffusion(
            t: t,
            betaMin: betaMin,
            betaMax: betaMax,
            sigmaMin: sigmaMin,
            sigmaMax: sigmaMax
        )
        let xMean = x + ((diffusion * diffusion) * s - driftCoeff * x) * dt
        let z = (noise ?? MLXRandom.normal(sample.shape, dtype: .float32)).asType(.float32)
        let diffusionScale = diffusion * Float(Double(dt).squareRoot())
        return (xMean + diffusionScale * z).asType(outDType)
    }

    public func correctorStep(
        sample: MLXArray,
        score: MLXArray,
        snr: Float = 0.16,
        alpha: Float = 1.0,
        noise: MLXArray? = nil
    ) throws(BasaltError) -> MLXArray {
        guard snr.isFinite, snr > 0 else {
            throw .invalidRequestStructure(
                details: "ScoreSDEPredictorCorrector correctorStep requires finite snr > 0, got \(snr)"
            )
        }
        guard alpha.isFinite, alpha > 0, alpha <= 1 else {
            throw .invalidRequestStructure(
                details: "ScoreSDEPredictorCorrector correctorStep requires alpha in (0, 1], got \(alpha)"
            )
        }
        guard sample.size > 0 else {
            throw .invalidRequestStructure(
                details: "ScoreSDEPredictorCorrector correctorStep requires non-empty sample"
            )
        }
        let outDType = sample.dtype
        let x = sample.asType(.float32)
        let s = score.asType(.float32)
        let scoreNormSq = (s * s).sum()
        MLX.eval(scoreNormSq)
        let scoreNorm = Double(scoreNormSq.item(Float.self)).squareRoot()
        guard scoreNorm.isFinite, scoreNorm > 1e-12 else {
            return sample
        }
        let noiseNorm = Double(sample.size).squareRoot()
        let ratio = (Double(snr) * noiseNorm) / scoreNorm
        let stepSize = 2.0 * Double(alpha) * ratio * ratio
        let stepF32 = Float(stepSize)
        let noiseScaleF32 = Float((2.0 * stepSize).squareRoot())
        guard stepF32.isFinite, noiseScaleF32.isFinite else {
            return sample
        }
        let z = (noise ?? MLXRandom.normal(sample.shape, dtype: .float32)).asType(.float32)
        let updated = x + stepF32 * s + noiseScaleF32 * z
        return updated.asType(outDType)
    }
}

public struct EDMSampler: Sendable {
    public let schedule: EDMSchedule

    public init(schedule: EDMSchedule = EDMSchedule()) throws(BasaltError) {
        self.schedule = try schedule.validated()
    }

    public func preconditionedDenoise(
        sample: MLXArray,
        sigma: Float,
        network: (MLXArray, Float) -> MLXArray
    ) throws(BasaltError) -> MLXArray {
        guard sigma.isFinite, sigma >= 0 else {
            throw .invalidRequestStructure(
                details: "EDMSampler preconditionedDenoise requires finite sigma >= 0, got \(sigma)"
            )
        }
        let outDType = sample.dtype
        let x = sample.asType(.float32)
        let coeff = schedule.preconditioning(sigma: sigma)
        let scaledInput = (coeff.cIn * x).asType(outDType)
        let netOutput = network(scaledInput, coeff.cNoise).asType(.float32)
        return (coeff.cSkip * x + coeff.cOut * netOutput).asType(outDType)
    }

    public func heunStep(
        sample: MLXArray,
        sigma: Float,
        sigmaNext: Float,
        denoiser: (MLXArray, Float) -> MLXArray
    ) throws(BasaltError) -> MLXArray {
        guard sigma.isFinite, sigma > 0 else {
            throw .invalidRequestStructure(
                details: "EDMSampler heunStep requires finite sigma > 0, got \(sigma)"
            )
        }
        guard sigmaNext.isFinite, sigmaNext >= 0, sigmaNext <= sigma else {
            throw .invalidRequestStructure(
                details: "EDMSampler heunStep requires sigmaNext in [0, sigma]"
            )
        }
        let outDType = sample.dtype
        let x = sample.asType(.float32)
        let denoised = denoiser(sample, sigma).asType(.float32)
        let d1 = (x - denoised) / sigma
        let dt = sigmaNext - sigma
        let xEuler = x + dt * d1
        if sigmaNext == 0 {
            return xEuler.asType(outDType)
        }
        let denoisedNext = denoiser(xEuler.asType(outDType), sigmaNext).asType(.float32)
        let d2 = (xEuler - denoisedNext) / sigmaNext
        let xHeun = x + dt * Float(0.5) * (d1 + d2)
        return xHeun.asType(outDType)
    }
}
