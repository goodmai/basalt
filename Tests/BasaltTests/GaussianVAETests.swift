import Foundation
import MLX
import MLXNN
import MLXOptimizers
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Gaussian VAE encoder-decoder, reparameterization trick, and beta-ELBO parity (#816)", .serialized)
struct GaussianVAETests {
    @Test("GaussianVAEConfiguration rejects invalid dimensions, negative or non-finite beta, and invalid logVar clamp bounds")
    func invalidConfigurationsAreRejected() throws {
        let badConfigs: [GaussianVAEConfiguration] = [
            GaussianVAEConfiguration(inputDim: 0, hiddenDim: 16, latentDim: 4),
            GaussianVAEConfiguration(inputDim: 8, hiddenDim: 0, latentDim: 4),
            GaussianVAEConfiguration(inputDim: 8, hiddenDim: 16, latentDim: 0),
            GaussianVAEConfiguration(inputDim: 8, hiddenDim: 16, latentDim: 4, beta: -0.1),
            GaussianVAEConfiguration(inputDim: 8, hiddenDim: 16, latentDim: 4, beta: .nan),
            GaussianVAEConfiguration(inputDim: 8, hiddenDim: 16, latentDim: 4, beta: .infinity),
            GaussianVAEConfiguration(inputDim: 8, hiddenDim: 16, latentDim: 4) {
                $0.logVarClampMin = 5.0
                $0.logVarClampMax = 5.0
            },
            GaussianVAEConfiguration(inputDim: 8, hiddenDim: 16, latentDim: 4) {
                $0.logVarClampMin = 10.0
                $0.logVarClampMax = -10.0
            },
            GaussianVAEConfiguration(inputDim: 8, hiddenDim: 16, latentDim: 4) {
                $0.logVarClampMin = .nan
            },
            GaussianVAEConfiguration(inputDim: 8, hiddenDim: 16, latentDim: 4) {
                $0.logVarClampMax = .infinity
            },
        ]
        for cfg in badConfigs {
            #expect(throws: BasaltError.self) {
                try cfg.validated()
            }
            #expect(throws: BasaltError.self) {
                _ = try GaussianVAE(config: cfg)
            }
        }

        let valid = GaussianVAEConfiguration(
            inputDim: 8,
            hiddenDim: 16,
            latentDim: 4,
            beta: 1.5,
            reconstructionLoss: .bceWithLogits
        ) {
            $0.logVarClampMin = -12.0
            $0.logVarClampMax = 12.0
        }
        let encoded = try JSONEncoder().encode(valid)
        let decoded = try JSONDecoder().decode(GaussianVAEConfiguration.self, from: encoded)
        #expect(decoded == valid)
    }

    @Test("GaussianVAE rejects invalid tensor ranks, feature widths, latent widths, and non-positive sample counts")
    func invalidTensorShapesAndSampleCountsAreRejected() throws {
        let vae = try GaussianVAE(config: GaussianVAEConfiguration(inputDim: 6, hiddenDim: 12, latentDim: 3))
        let optimizer = Adam(learningRate: 1e-3)
        let okX = MLXArray.zeros([2, 6], dtype: .float32)
        let okZ = MLXArray.zeros([2, 3], dtype: .float32)

        #expect(throws: BasaltError.self) { _ = try vae.encode(MLXArray.zeros([6], dtype: .float32)) }
        #expect(throws: BasaltError.self) { _ = try vae.encode(MLXArray.zeros([2, 5], dtype: .float32)) }
        #expect(throws: BasaltError.self) { _ = try vae.encode(MLXArray.zeros([0, 6], dtype: .float32)) }
        #expect(throws: BasaltError.self) { _ = try vae.decode(MLXArray.zeros([3], dtype: .float32)) }
        #expect(throws: BasaltError.self) { _ = try vae.decode(MLXArray.zeros([2, 4], dtype: .float32)) }
        #expect(throws: BasaltError.self) { _ = try vae.forward(okX, epsilon: MLXArray.zeros([2, 4], dtype: .float32)) }
        #expect(throws: BasaltError.self) {
            _ = try vae.elboLoss(input: okX, reconstruction: MLXArray.zeros([2, 5], dtype: .float32), mean: okZ, logVar: okZ)
        }
        #expect(throws: BasaltError.self) {
            _ = try vae.elboLoss(input: okX, reconstruction: okX, mean: MLXArray.zeros([2, 4], dtype: .float32), logVar: okZ)
        }
        #expect(throws: BasaltError.self) {
            _ = try vae.elboLoss(input: okX, reconstruction: okX, mean: okZ, logVar: MLXArray.zeros([2, 2], dtype: .float32))
        }
        #expect(throws: BasaltError.self) { _ = try vae.sample(count: 0) }
        #expect(throws: BasaltError.self) {
            _ = try GaussianVAE.trainingStep(model: vae, batch: MLXArray.zeros([2, 5], dtype: .float32), optimizer: optimizer)
        }
        #expect(throws: BasaltError.self) {
            _ = try GaussianVAE.trainingStep(model: vae, batch: okX, epsilon: MLXArray.zeros([2, 2], dtype: .float32), optimizer: optimizer)
        }
    }

    @Test("Analytical KL divergence is exactly zero when posterior mean and log-variance are zero")
    func klIsZeroForStandardNormalPosterior() throws {
        let cfg = GaussianVAEConfiguration(inputDim: 6, hiddenDim: 12, latentDim: 4, beta: 1.0)
        let vae = try GaussianVAE(config: cfg)
        let zerosInput = MLXArray.zeros([3, 6], dtype: .float32)
        let zerosLatent = MLXArray.zeros([3, 4], dtype: .float32)

        let refKL = VAECore.gaussianKLReference(
            mean: Array(repeating: [0.0, 0.0, 0.0, 0.0], count: 3),
            logVar: Array(repeating: [0.0, 0.0, 0.0, 0.0], count: 3)
        )
        #expect(refKL == 0.0)

        let losses = try vae.elboLoss(
            input: zerosInput,
            reconstruction: zerosInput,
            mean: zerosLatent,
            logVar: zerosLatent
        )
        eval(losses.total, losses.recon, losses.kl)
        #expect(losses.kl.item(Float.self) == 0.0)
        #expect(losses.recon.item(Float.self) == 0.0)
        #expect(losses.total.item(Float.self) == 0.0)
    }
}

extension GaussianVAETests {
    @Test("Reparameterization trick and KL divergence match CPU Double references within 1e-5")
    func reparameterizationAndKLMatchCPUReference() throws {
        let batch = 4
        let latentDim = 5
        let inputDim = 6
        let beta: Float = 2.5
        let cfg = GaussianVAEConfiguration(inputDim: inputDim, hiddenDim: 12, latentDim: latentDim, beta: beta)
        let vae = try GaussianVAE(config: cfg)

        let meanRows: [[Double]] = (0 ..< batch).map { row in
            (0 ..< latentDim).map { col in Double(row - 1) * 0.35 + Double(col - 2) * 0.2 }
        }
        let logVarRows: [[Double]] = (0 ..< batch).map { row in
            (0 ..< latentDim).map { col in -1.2 + Double(row) * 0.45 + Double(col) * 0.15 }
        }
        let epsRows: [[Double]] = (0 ..< batch).map { row in
            (0 ..< latentDim).map { col in Foundation.sin(Double(row * latentDim + col) * 0.7 + 0.3) }
        }

        let meanFlat = meanRows.flatMap { $0 }
        let logVarFlat = logVarRows.flatMap { $0 }
        let epsFlat = epsRows.flatMap { $0 }

        let refLatent = VAECore.reparameterizeReference(mean: meanFlat, logVar: logVarFlat, epsilon: epsFlat)
        let refKL = VAECore.gaussianKLReference(mean: meanRows, logVar: logVarRows)

        let muArr = MLXArray(meanFlat.map(Float.init), [batch, latentDim])
        let lvArr = MLXArray(logVarFlat.map(Float.init), [batch, latentDim])
        let epsArr = MLXArray(epsFlat.map(Float.init), [batch, latentDim])

        let mlxLatent = vae.reparameterize(mean: muArr, logVar: lvArr, epsilon: epsArr)
        let dummyX = MLXArray.zeros([batch, inputDim], dtype: .float32)
        let losses = try vae.elboLoss(input: dummyX, reconstruction: dummyX, mean: muArr, logVar: lvArr)
        eval(mlxLatent, losses.total, losses.recon, losses.kl)

        let gotLatent = mlxLatent.asArray(Float.self)
        #expect(gotLatent.count == refLatent.count)
        var maxLatentDiff: Double = 0.0
        for idx in 0 ..< gotLatent.count {
            maxLatentDiff = max(maxLatentDiff, abs(Double(gotLatent[idx]) - refLatent[idx]))
        }
        #expect(maxLatentDiff < 1e-5)

        let mlxKL = Double(losses.kl.item(Float.self))
        #expect(mlxKL > 0.0)
        #expect(abs(mlxKL - refKL) < 1e-5)

        let mlxTotal = losses.total.item(Float.self)
        let mlxRecon = losses.recon.item(Float.self)
        #expect(abs(mlxTotal - (mlxRecon + beta * Float(mlxKL))) < 1e-5)
    }

    @Test(
        "Forward pass and beta-ELBO loss produce finite values and exact shapes for MSE and BCE-with-logits",
        arguments: VAEReconstructionLossKind.allCases
    )
    func forwardAndELBOLossAreFiniteForBothReconstructionLosses(lossKind: VAEReconstructionLossKind) throws {
        let cfg = GaussianVAEConfiguration(
            inputDim: 8,
            hiddenDim: 16,
            latentDim: 4,
            beta: 1.25,
            reconstructionLoss: lossKind
        ) {
            $0.logVarClampMin = -10.0
            $0.logVarClampMax = 10.0
        }
        let vae = try withRandomState(MLXRandom.RandomState(seed: 77)) {
            try GaussianVAE(config: cfg)
        }
        let xValues: [Float] = (0 ..< 32).map { idx in Float(idx % 5) * 0.2 + 0.1 }
        let x = MLXArray(xValues, [4, 8])
        let eps = MLXRandom.normal([4, 4], dtype: .float32, key: MLXRandom.key(78))

        let out = try vae.forward(x, epsilon: eps)
        let losses = try vae.elboLoss(
            input: x,
            reconstruction: out.reconstruction,
            mean: out.mean,
            logVar: out.logVar
        )
        eval(out.reconstruction, out.mean, out.logVar, out.latent, losses.total, losses.recon, losses.kl)

        #expect(out.reconstruction.shape == [4, 8])
        #expect(out.mean.shape == [4, 4])
        #expect(out.logVar.shape == [4, 4])
        #expect(out.latent.shape == [4, 4])

        let reconVals = out.reconstruction.asArray(Float.self)
        let reconFinite = reconVals.allSatisfy { $0.isFinite }
        #expect(reconFinite)

        let lvVals = out.logVar.asArray(Float.self)
        let lvWithinBounds = lvVals.allSatisfy { $0 >= cfg.logVarClampMin && $0 <= cfg.logVarClampMax }
        #expect(lvWithinBounds)

        let totalVal = losses.total.item(Float.self)
        let reconVal = losses.recon.item(Float.self)
        let klVal = losses.kl.item(Float.self)
        #expect(totalVal.isFinite && reconVal.isFinite && klVal.isFinite)
        #expect(reconVal >= 0)
        #expect(klVal >= -1e-6)
        #expect(abs(totalVal - (reconVal + cfg.beta * klVal)) < 1e-4)
    }

    @Test("BCE-with-logits ELBO remains finite and exact for extreme positive and negative logits")
    func bceWithLogitsRemainsNumericallyStableForExtremeLogits() throws {
        let cfg = GaussianVAEConfiguration(
            inputDim: 8,
            hiddenDim: 16,
            latentDim: 4,
            beta: 1.0,
            reconstructionLoss: .bceWithLogits
        )
        let vae = try GaussianVAE(config: cfg)
        let extremeLogits = MLXArray([50.0, -50.0, 0.0, 25.0, -25.0, 10.0, -10.0, 1.0] as [Float], [1, 8])
        let binaryTarget = MLXArray([1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0] as [Float], [1, 8])
        let zeroLat = MLXArray.zeros([1, 4], dtype: .float32)
        let extreme = try vae.elboLoss(
            input: binaryTarget,
            reconstruction: extremeLogits,
            mean: zeroLat,
            logVar: zeroLat
        )
        eval(extreme.total, extreme.recon, extreme.kl)
        #expect(extreme.total.item(Float.self).isFinite)
        #expect(extreme.recon.item(Float.self) > 0)
        #expect(extreme.kl.item(Float.self) == 0.0)
    }
}

extension GaussianVAETests {
    @Test("Prior N(0, I) sampling returns finite outputs with requested batch shape and key determinism")
    func priorSamplingShapesFinitenessAndDeterminism() throws {
        let cfg = GaussianVAEConfiguration(inputDim: 10, hiddenDim: 16, latentDim: 4)
        let vae = try withRandomState(MLXRandom.RandomState(seed: 314)) {
            try GaussianVAE(config: cfg)
        }

        let s1 = try vae.sample(count: 6, key: MLXRandom.key(9001))
        let s2 = try vae.sample(count: 6, key: MLXRandom.key(9001))
        let s3 = try vae.sample(count: 6, key: MLXRandom.key(9002))
        eval(s1, s2, s3)

        #expect(s1.shape == [6, 10])
        let s1Flat = s1.asArray(Float.self)
        let s1Finite = s1Flat.allSatisfy { $0.isFinite }
        #expect(s1Finite)

        let sameKeyDiff = abs(s1 - s2).max().item(Float.self)
        #expect(sameKeyDiff == 0.0)

        let diffKeyDiff = abs(s1 - s3).max().item(Float.self)
        #expect(diffKeyDiff > 1e-5)
    }

    @Test(
        "valueAndGrad training steps strictly decrease ELBO loss for both MSE and BCE-with-logits",
        arguments: VAEReconstructionLossKind.allCases
    )
    func trainingStepsStrictlyDecreaseELBOLoss(lossKind: VAEReconstructionLossKind) throws {
        let cfg = GaussianVAEConfiguration(
            inputDim: 8,
            hiddenDim: 24,
            latentDim: 4,
            beta: 0.5,
            reconstructionLoss: lossKind
        )
        let vae = try withRandomState(MLXRandom.RandomState(seed: 2026)) {
            try GaussianVAE(config: cfg)
        }
        let batchValues: [Float] = (0 ..< 64).map { idx in
            let row = idx / 8
            let col = idx % 8
            return ((row + col) % 2 == 0) ? 1.0 : 0.0
        }
        let batch = MLXArray(batchValues, [8, 8])
        let fixedEps = MLXRandom.normal([8, 4], dtype: .float32, key: MLXRandom.key(555))
        let optimizer = Adam(learningRate: 2e-2)

        let first = try GaussianVAE.trainingStep(
            model: vae,
            batch: batch,
            epsilon: fixedEps,
            optimizer: optimizer
        )
        var latest = first
        for _ in 0 ..< 24 {
            latest = try GaussianVAE.trainingStep(
                model: vae,
                batch: batch,
                epsilon: fixedEps,
                optimizer: optimizer
            )
            #expect(latest.totalLoss.isFinite)
            #expect(latest.reconstructionLoss.isFinite)
            #expect(latest.klDivergence.isFinite)
            #expect(latest.beta == cfg.beta)
        }
        #expect(latest.totalLoss < first.totalLoss * 0.8)

        let stochastic = try GaussianVAE.trainingStep(
            model: vae,
            batch: batch,
            optimizer: optimizer
        )
        #expect(stochastic.totalLoss.isFinite)
    }
}

extension GaussianVAETests {
    @Test("GaussianVAE.trainingStep throws on NaN batch without mutating model parameters")
    func nanBatchLeavesParametersUntouched() throws {
        let cfg = try GaussianVAEConfiguration(inputDim: 6, hiddenDim: 12, latentDim: 4).validated()
        let vae = try GaussianVAE(config: cfg)
        eval(vae)
        let before = vae.encHidden.weight.asType(.float32).asArray(Float.self).map { $0.bitPattern }
        let nanBatch = MLXArray.full([4, 6], values: MLXArray(Float.nan, dtype: .float32))
        let optimizer = Adam(learningRate: 1e-2)
        #expect(throws: BasaltError.self) {
            _ = try GaussianVAE.trainingStep(model: vae, batch: nanBatch, optimizer: optimizer)
        }
        eval(vae.encHidden.weight)
        let after = vae.encHidden.weight.asType(.float32).asArray(Float.self).map { $0.bitPattern }
        #expect(after == before)

        #expect(VAECore.gaussianKLReference(mean: [], logVar: []) == 0.0)
        #expect(VAECore.gaussianKLReference(mean: [[1.0]], logVar: []).isNaN)
        #expect(VAECore.gaussianKLReference(mean: [], logVar: [[1.0]]).isNaN)
        #expect(VAECore.gaussianKLReference(mean: [[1.0, 2.0]], logVar: [[0.0]]).isNaN)
    }

    @Test("GaussianVAE.trainingStep with stochastic epsilon survives a deep lazy RandomState split chain without VJP stack overflow (#1613)")
    func stochasticStepSurvivesDeepLazyRandomStateChain() throws {
        let cfg = try GaussianVAEConfiguration(inputDim: 8, hiddenDim: 16, latentDim: 4, beta: 0.5).validated()
        let vae = try withRandomState(MLXRandom.RandomState(seed: 1613)) {
            try GaussianVAE(config: cfg)
        }
        eval(vae)
        let batch = MLXArray([Float](repeating: 0.25, count: 32), [4, 8])
        let optimizer = Adam(learningRate: 1e-2)
        let deepState = MLXRandom.RandomState(seed: 91613)
        for _ in 0 ..< 600 {
            _ = deepState.next()
        }
        let report = try withRandomState(deepState) {
            try GaussianVAE.trainingStep(model: vae, batch: batch, optimizer: optimizer)
        }
        #expect(report.totalLoss.isFinite)
        #expect(report.reconstructionLoss.isFinite)
        #expect(report.klDivergence.isFinite)
    }
}
