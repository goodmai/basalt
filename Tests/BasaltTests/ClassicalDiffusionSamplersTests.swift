import BasaltCore
import BasaltInference
import Foundation
import MLX
import Testing

@Suite("DDPM, DDIM, Score SDE and EDM schedules and sampler exactness (#816)", .serialized)
struct ClassicalDiffusionSamplersTests {
    @Test(
        "Linear and cosine DDPM schedules produce strictly decreasing alphasCumprod in (0, 1]",
        arguments: BetaScheduleKind.allCases
    )
    func ddpmScheduleMonotonicityAndCodable(kind: BetaScheduleKind) throws {
        let schedule = try DDPMSchedule(numTrainTimesteps: 1_000, kind: kind).validated()
        let betas = schedule.betas
        let alphas = schedule.alphas
        let cumprod = schedule.alphasCumprod
        #expect(betas.count == 1_000)
        #expect(alphas.count == 1_000)
        #expect(cumprod.count == 1_000)
        for index in 0 ..< 1_000 {
            #expect(betas[index] > 0 && betas[index] < 1)
            #expect(alphas[index] > 0 && alphas[index] < 1)
            #expect(abs((alphas[index] + betas[index]) - 1.0) < 1e-5)
            #expect(cumprod[index] > 0 && cumprod[index] <= 1.0)
            if index > 0 {
                #expect(cumprod[index] < cumprod[index - 1])
            }
        }
        let steps = schedule.ddimTimesteps(inferenceSteps: 20)
        #expect(steps.count == 20)
        #expect(steps.first == 999)
        #expect(steps.last == 0)
        for index in 1 ..< steps.count {
            #expect(steps[index] < steps[index - 1])
        }
        #expect(schedule.ddimTimesteps(inferenceSteps: 1) == [999])
        #expect(schedule.ddimTimesteps(inferenceSteps: 0).isEmpty)
        let encoded = try JSONEncoder().encode(schedule)
        let decoded = try JSONDecoder().decode(DDPMSchedule.self, from: encoded)
        #expect(decoded == schedule)
    }

    @Test("Invalid DDPM, EDM, and Score SDE schedules are refused with BasaltError")
    func invalidScheduleRefusals() throws {
        #expect(throws: BasaltError.self) {
            _ = try DDPMSchedule(numTrainTimesteps: 0).validated()
        }
        #expect(throws: BasaltError.self) {
            _ = try DDPMSchedule(betaStart: 0.0, betaEnd: 0.02).validated()
        }
        #expect(throws: BasaltError.self) {
            _ = try DDPMSchedule(betaStart: 0.001, betaEnd: 1.0).validated()
        }
        #expect(throws: BasaltError.self) {
            _ = try DDPMSchedule(betaStart: 0.05, betaEnd: 0.01).validated()
        }
        #expect(throws: BasaltError.self) {
            _ = try DDPMSchedule(betaStart: .nan, betaEnd: 0.02).validated()
        }
        #expect(throws: BasaltError.self) {
            _ = try DDPMSchedule(numTrainTimesteps: 1_000, betaStart: 0.9, betaEnd: 0.99).validated()
        }
        #expect(throws: BasaltError.self) {
            _ = try EDMSchedule(sigmaMin: 0.0, sigmaMax: 80.0).validated()
        }
        #expect(throws: BasaltError.self) {
            _ = try EDMSchedule(sigmaMin: 10.0, sigmaMax: 5.0).validated()
        }
        #expect(throws: BasaltError.self) {
            _ = try EDMSchedule(sigmaData: 0.0).validated()
        }
        #expect(throws: BasaltError.self) {
            _ = try EDMSchedule(rho: -1.0).validated()
        }
        #expect(throws: BasaltError.self) {
            _ = try ScoreSDEPredictorCorrector(kind: .variancePreserving, betaMin: 5.0, betaMax: 1.0)
        }
        #expect(throws: BasaltError.self) {
            _ = try ScoreSDEPredictorCorrector(kind: .varianceExploding, sigmaMin: 5.0, sigmaMax: 5.0)
        }
    }

    @Test(
        "DDPM oracle noise predictor recovers exact x_0 as t steps down to 0 and matches DDIM eta=1",
        arguments: BetaScheduleKind.allCases
    )
    func ddpmOracleRecoveryAndDdimEtaOneParity(kind: BetaScheduleKind) throws {
        let schedule = try DDPMSchedule(
            numTrainTimesteps: 40,
            betaStart: 0.001,
            betaEnd: 0.05,
            kind: kind
        ).validated()
        let ddpm = try DDPMSampler(schedule: schedule)
        let ddim = try DDIMSampler(schedule: schedule)
        let cumprod = schedule.alphasCumprod
        let x0 = MLXRandom.normal([2, 8], dtype: .float32, key: MLXRandom.key(11))
        let eps0 = MLXRandom.normal([2, 8], dtype: .float32, key: MLXRandom.key(12))
        var sample = try ddpm.addNoise(clean: x0, noise: eps0, timestep: 39)
        for timestep in stride(from: 39, through: 0, by: -1) {
            let alphaBar = Double(cumprod[timestep])
            let oracleEps = (sample - Float(alphaBar.squareRoot()) * x0)
                / Float((1.0 - alphaBar).squareRoot())
            let stepNoise = MLXRandom.normal(
                [2, 8],
                dtype: .float32,
                key: MLXRandom.key(UInt64(100 + timestep))
            )
            sample = try ddpm.step(
                modelNoise: oracleEps,
                timestep: timestep,
                sample: sample,
                noise: stepNoise
            )
        }
        let recoveryErr = MLX.abs(sample - x0).max().item(Float.self)
        #expect(recoveryErr < 1e-4)

        let probeSample = try ddpm.addNoise(clean: x0, noise: eps0, timestep: 15)
        let sharedNoise = MLXRandom.normal([2, 8], dtype: .float32, key: MLXRandom.key(77))
        let ddpmStep = try ddpm.step(modelNoise: eps0, timestep: 15, sample: probeSample, noise: sharedNoise)
        let ddimStep = try ddim.step(
            modelNoise: eps0,
            timestep: 15,
            prevTimestep: 14,
            sample: probeSample,
            eta: 1.0,
            noise: sharedNoise
        )
        let parityErr = MLX.abs(ddpmStep - ddimStep).max().item(Float.self)
        #expect(parityErr < 1e-5)
    }

    @Test("Deterministic DDIM recovers exact x_0 along multi-step ODE trajectory and eta > 0 adds variance")
    func ddimMultiStepOdeExactnessAndStochasticity() throws {
        let schedule = try DDPMSchedule(
            numTrainTimesteps: 100,
            betaStart: 0.0005,
            betaEnd: 0.02,
            kind: .cosine
        ).validated()
        let ddpm = try DDPMSampler(schedule: schedule)
        let ddim = try DDIMSampler(schedule: schedule)
        let cumprod = schedule.alphasCumprod
        let timesteps = schedule.ddimTimesteps(inferenceSteps: 10)
        let x0 = MLXRandom.normal([2, 8], dtype: .float32, key: MLXRandom.key(21))
        let eps0 = MLXRandom.normal([2, 8], dtype: .float32, key: MLXRandom.key(22))
        var sample = try ddpm.addNoise(clean: x0, noise: eps0, timestep: timesteps[0])
        for index in 0 ..< timesteps.count {
            let t = timesteps[index]
            let prev = index + 1 < timesteps.count ? timesteps[index + 1] : -1
            sample = try ddim.step(modelNoise: eps0, timestep: t, prevTimestep: prev, sample: sample, eta: 0.0)
            let alphaPrev = prev >= 0 ? Double(cumprod[prev]) : 1.0
            let expected = Float(alphaPrev.squareRoot()) * x0 + Float((1.0 - alphaPrev).squareRoot()) * eps0
            let stepErr = MLX.abs(sample - expected).max().item(Float.self)
            #expect(stepErr < 1e-4)
        }
        #expect(MLX.abs(sample - x0).max().item(Float.self) < 1e-4)

        let midSample = try ddpm.addNoise(clean: x0, noise: eps0, timestep: 50)
        let zA = MLXRandom.normal([2, 8], dtype: .float32, key: MLXRandom.key(23))
        let zB = MLXRandom.normal([2, 8], dtype: .float32, key: MLXRandom.key(24))
        let detA = try ddim.step(modelNoise: eps0, timestep: 50, prevTimestep: 30, sample: midSample, eta: 0.0, noise: zA)
        let detB = try ddim.step(modelNoise: eps0, timestep: 50, prevTimestep: 30, sample: midSample, eta: 0.0, noise: zB)
        #expect(MLX.abs(detA - detB).max().item(Float.self) == 0)
        let stoch = try ddim.step(modelNoise: eps0, timestep: 50, prevTimestep: 30, sample: midSample, eta: 0.5, noise: zA)
        let stochDiff = MLX.abs(stoch - detA).max().item(Float.self)
        #expect(stochDiff.isFinite && stochDiff > 1e-3)
    }
}

extension ClassicalDiffusionSamplersTests {
    @Test("EDM Karras schedule and preconditioning identities preserve variance scaling")
    func edmScheduleAndPreconditioningIdentities() throws {
        let schedule = try EDMSchedule().validated()
        let sigmas = schedule.sigmas(steps: 12)
        #expect(sigmas.count == 13)
        #expect(abs((sigmas.first ?? 0) - schedule.sigmaMax) < 1e-4)
        #expect(abs(sigmas[11] - schedule.sigmaMin) < 1e-5)
        #expect(sigmas.last == 0.0)
        for index in 1 ..< sigmas.count {
            #expect(sigmas[index] < sigmas[index - 1])
        }
        #expect(schedule.sigmas(steps: 1) == [schedule.sigmaMax, 0.0])
        #expect(schedule.sigmas(steps: 0).isEmpty)

        let sd = schedule.sigmaData
        for sigma in [Float(0.002), 0.1, 0.5, 2.0, 10.0, 80.0] {
            let p = schedule.preconditioning(sigma: sigma)
            let denom = (sigma * sigma + sd * sd).squareRoot()
            #expect(abs(p.cIn * denom - 1.0) < 1e-5)
            #expect(abs(p.cSkip + (p.cOut / sd) * (p.cOut / sd) - 1.0) < 1e-5)
            let outputVar = p.cSkip * p.cSkip * (sigma * sigma + sd * sd) + p.cOut * p.cOut
            #expect(abs(outputVar - sd * sd) < 1e-5)
            #expect(abs(p.cNoise - Float(0.25 * Foundation.log(Double(sigma)))) < 1e-5)
        }
        let lowP = schedule.preconditioning(sigma: schedule.sigmaMin)
        let highP = schedule.preconditioning(sigma: schedule.sigmaMax)
        #expect(lowP.cSkip * lowP.cSkip + lowP.cOut * lowP.cOut > 0.99)
        #expect(abs((highP.cSkip * highP.cSkip + highP.cOut * highP.cOut) - sd * sd) < 1e-3)
    }

    @Test("EDM preconditioned denoise and 2nd-order Heun ODE recover exact analytic targets")
    func edmPreconditionedDenoiseAndHeunExactness() throws {
        let schedule = try EDMSchedule().validated()
        let sampler = try EDMSampler(schedule: schedule)
        let x0 = MLXRandom.normal([2, 8], dtype: .float32, key: MLXRandom.key(31))
        let eps = MLXRandom.normal([2, 8], dtype: .float32, key: MLXRandom.key(32))
        let sigmaProbe: Float = 1.5
        let noisyProbe = x0 + sigmaProbe * eps
        let pProbe = schedule.preconditioning(sigma: sigmaProbe)
        let precondOut = try sampler.preconditionedDenoise(sample: noisyProbe, sigma: sigmaProbe) { scaledX, _ in
            (x0 - pProbe.cSkip * (scaledX / pProbe.cIn)) / pProbe.cOut
        }
        #expect(MLX.abs(precondOut - x0).max().item(Float.self) < 1e-4)

        let odeSigmas = try EDMSchedule(sigmaMin: 0.01, sigmaMax: 5.0).validated().sigmas(steps: 8)
        var current = x0 + odeSigmas[0] * eps
        var evalCount = 0
        for index in 0 ..< (odeSigmas.count - 1) {
            current = try sampler.heunStep(sample: current, sigma: odeSigmas[index], sigmaNext: odeSigmas[index + 1]) { _, _ in
                evalCount += 1
                return x0
            }
        }
        #expect(evalCount == 15)
        #expect(MLX.abs(current - x0).max().item(Float.self) < 1e-4)

        let a = MLXRandom.normal([2, 8], dtype: .float32, key: MLXRandom.key(33))
        let b = MLXRandom.normal([2, 8], dtype: .float32, key: MLXRandom.key(34))
        let sStart: Float = 2.0
        let sEnd: Float = 0.5
        let xStart = x0 + sStart * a + (sStart * sStart) * b
        let xExpected = x0 + sEnd * a + (sEnd * sEnd) * b
        let xQuadratic = try sampler.heunStep(sample: xStart, sigma: sStart, sigmaNext: sEnd) { x, s in
            x - s * (a + (Float(2.0) * s) * b)
        }
        #expect(MLX.abs(xQuadratic - xExpected).max().item(Float.self) < 1e-4)
    }

    @Test(
        "Score SDE VP and VE drift-diffusion positivity and finite Langevin predictor-corrector updates",
        arguments: ScoreSDEKind.allCases
    )
    func scoreSdeDriftDiffusionAndPredictorCorrector(kind: ScoreSDEKind) throws {
        for t in [Float(0.0), 0.25, 0.5, 0.75, 1.0] {
            let diff = kind.diffusion(t: t)
            #expect(diff.isFinite && diff > 0)
            let d1 = kind.drift(xScale: 1.0, t: t)
            let d2 = kind.drift(xScale: 2.0, t: t)
            #expect(d1.isFinite && d2.isFinite)
            switch kind {
            case .variancePreserving:
                #expect(d1 < 0)
                #expect(abs(d2 - 2.0 * d1) < 1e-5)
            case .varianceExploding:
                #expect(d1 == 0 && d2 == 0)
            }
        }
        let sampler = try ScoreSDEPredictorCorrector(kind: kind)
        let x = MLXRandom.normal([2, 8], dtype: .float32, key: MLXRandom.key(41))
        let zeroNoise = MLXArray.zeros([2, 8], dtype: .float32)
        let pred = try sampler.predictorStep(sample: x, score: -x, t: 0.5, dt: 1e-3, noise: zeroNoise)
        let normBefore = (x * x).sum().item(Float.self)
        let normAfter = (pred * pred).sum().item(Float.self)
        #expect(normAfter.isFinite && normAfter < normBefore)

        let randNoise = MLXRandom.normal([2, 8], dtype: .float32, key: MLXRandom.key(42))
        let corrected = try sampler.correctorStep(sample: x, score: -x, snr: 0.16, noise: randNoise)
        MLX.eval(corrected)
        let values = corrected.asArray(Float.self)
        #expect(values.count == 16)
        let allFinite = values.allSatisfy { $0.isFinite }
        #expect(allFinite)
        #expect(MLX.abs(corrected - x).max().item(Float.self) > 0)

        let zeroScore = MLXArray.zeros([2, 8], dtype: .float32)
        let unchanged = try sampler.correctorStep(sample: x, score: zeroScore, snr: 0.16, noise: randNoise)
        #expect(MLX.abs(unchanged - x).max().item(Float.self) == 0)
    }
}
