import BasaltCore
import Foundation
import MLX
import MLXNN
import MLXOptimizers

public final class GaussianVAE: Module {
    public let config: GaussianVAEConfiguration

    @ModuleInfo(key: "enc_hidden") public var encHidden: Linear
    @ModuleInfo(key: "enc_mean") public var encMean: Linear
    @ModuleInfo(key: "enc_log_var") public var encLogVar: Linear
    @ModuleInfo(key: "dec_hidden") public var decHidden: Linear
    @ModuleInfo(key: "dec_out") public var decOut: Linear

    public init(config: GaussianVAEConfiguration) throws(BasaltError) {
        let valid = try config.validated()
        self.config = valid
        _encHidden.wrappedValue = Linear(valid.inputDim, valid.hiddenDim)
        _encMean.wrappedValue = Linear(valid.hiddenDim, valid.latentDim)
        _encLogVar.wrappedValue = Linear(valid.hiddenDim, valid.latentDim)
        _decHidden.wrappedValue = Linear(valid.latentDim, valid.hiddenDim)
        _decOut.wrappedValue = Linear(valid.hiddenDim, valid.inputDim)
        super.init()
    }
}

extension GaussianVAE {
    public func encode(_ x: MLXArray) throws(BasaltError) -> (mean: MLXArray, logVar: MLXArray) {
        try validateInputBatch(x, context: "encode")
        return encodeUnchecked(x)
    }

    public func reparameterize(
        mean: MLXArray,
        logVar: MLXArray,
        epsilon: MLXArray? = nil
    ) -> MLXArray {
        let mu32 = mean.dtype == .float32 ? mean : mean.asType(.float32)
        let lv32 = clip(
            logVar.dtype == .float32 ? logVar : logVar.asType(.float32),
            min: config.logVarClampMin,
            max: config.logVarClampMax
        )
        let eps32 = epsilon.map { $0.dtype == .float32 ? $0 : $0.asType(.float32) }
            ?? MLXRandom.normal(mu32.shape, dtype: .float32)
        let std = exp(Float(0.5) * lv32)
        return mu32 + std * eps32
    }

    public func decode(_ z: MLXArray) throws(BasaltError) -> MLXArray {
        try validateLatentBatch(z, context: "decode")
        return decodeUnchecked(z)
    }

    public func forward(
        _ x: MLXArray,
        epsilon: MLXArray? = nil
    ) throws(BasaltError) -> (reconstruction: MLXArray, mean: MLXArray, logVar: MLXArray, latent: MLXArray) {
        let (mean, logVar) = try encode(x)
        if let epsilon {
            guard epsilon.shape == mean.shape else {
                throw .invalidRequestStructure(
                    details: "GaussianVAE.forward epsilon shape \(epsilon.shape) must match latent shape \(mean.shape)"
                )
            }
        }
        let latent = reparameterize(mean: mean, logVar: logVar, epsilon: epsilon)
        let reconstruction = try decode(latent)
        return (reconstruction: reconstruction, mean: mean, logVar: logVar, latent: latent)
    }

    public func sample(count: Int, key: MLXArray? = nil) throws(BasaltError) -> MLXArray {
        guard count > 0 else {
            throw .invalidRequestStructure(
                details: "GaussianVAE.sample count must be positive, got \(count)"
            )
        }
        let z = MLXRandom.normal([count, config.latentDim], dtype: .float32, key: key)
        return try decode(z)
    }
}

extension GaussianVAE {
    public func elboLoss(
        input: MLXArray,
        reconstruction: MLXArray,
        mean: MLXArray,
        logVar: MLXArray
    ) throws(BasaltError) -> (total: MLXArray, recon: MLXArray, kl: MLXArray) {
        try validateELBOInputs(
            input: input,
            reconstruction: reconstruction,
            mean: mean,
            logVar: logVar
        )
        return computeELBOLossUnchecked(
            input: input,
            reconstruction: reconstruction,
            mean: mean,
            logVar: logVar
        )
    }

    public static func trainingStep(
        model: GaussianVAE,
        batch: MLXArray,
        epsilon: MLXArray? = nil,
        optimizer: some Optimizer
    ) throws(BasaltError) -> VAEELBOReport {
        try model.validateInputBatch(batch, context: "trainingStep")
        let batchSize = batch.dim(0)
        let expectedLatentShape = [batchSize, model.config.latentDim]
        let eps32: MLXArray
        if let epsilon {
            guard epsilon.shape == expectedLatentShape else {
                throw .invalidRequestStructure(
                    details: "GaussianVAE.trainingStep epsilon shape \(epsilon.shape) must match \(expectedLatentShape)"
                )
            }
            eps32 = epsilon.dtype == .float32 ? epsilon : epsilon.asType(.float32)
        } else {
            eps32 = MLXRandom.normal(expectedLatentShape, dtype: .float32)
        }
        let batch32 = batch.dtype == .float32 ? batch : batch.asType(.float32)
        eval(batch32, eps32)
        let gradFn = valueAndGrad(model: model) { (vae: GaussianVAE, arrays: [MLXArray]) -> [MLXArray] in
            let x = arrays[0]
            let eps = arrays[1]
            let (mu, logVar) = vae.encodeUnchecked(x)
            let latent = vae.reparameterize(mean: mu, logVar: logVar, epsilon: eps)
            let recon = vae.decodeUnchecked(latent)
            let losses = vae.computeELBOLossUnchecked(
                input: x,
                reconstruction: recon,
                mean: mu,
                logVar: logVar
            )
            return [losses.total, stopGradient(losses.recon), stopGradient(losses.kl)]
        }
        let (values, grads) = gradFn(model, [batch32, eps32])
        eval(values, grads)
        let total = values[0].item(Float.self)
        let recon = values[1].item(Float.self)
        let kl = values[2].item(Float.self)
        guard total.isFinite, recon.isFinite, kl.isFinite else {
            throw .inferenceError("GaussianVAE.trainingStep produced non-finite ELBO loss")
        }
        optimizer.update(model: model, gradients: grads)
        eval(model, optimizer)
        return VAEELBOReport(
            totalLoss: total,
            reconstructionLoss: recon,
            klDivergence: kl,
            beta: model.config.beta
        )
    }
}

extension GaussianVAE {
    private func encodeUnchecked(_ x: MLXArray) -> (mean: MLXArray, logVar: MLXArray) {
        let x32 = x.dtype == .float32 ? x : x.asType(.float32)
        let hidden = silu(encHidden(x32).asType(.float32))
        let mean = encMean(hidden).asType(.float32)
        let rawLogVar = encLogVar(hidden).asType(.float32)
        let logVar = clip(rawLogVar, min: config.logVarClampMin, max: config.logVarClampMax)
        return (mean: mean, logVar: logVar)
    }

    private func decodeUnchecked(_ z: MLXArray) -> MLXArray {
        let z32 = z.dtype == .float32 ? z : z.asType(.float32)
        let hidden = silu(decHidden(z32).asType(.float32))
        return decOut(hidden).asType(.float32)
    }

    private func computeELBOLossUnchecked(
        input: MLXArray,
        reconstruction: MLXArray,
        mean: MLXArray,
        logVar: MLXArray
    ) -> (total: MLXArray, recon: MLXArray, kl: MLXArray) {
        let x32 = input.dtype == .float32 ? input : input.asType(.float32)
        let recon32 = reconstruction.dtype == .float32 ? reconstruction : reconstruction.asType(.float32)
        let mu32 = mean.dtype == .float32 ? mean : mean.asType(.float32)
        let lv32 = clip(
            logVar.dtype == .float32 ? logVar : logVar.asType(.float32),
            min: config.logVarClampMin,
            max: config.logVarClampMax
        )
        let recon: MLXArray
        switch config.reconstructionLoss {
        case .mse:
            let diff = recon32 - x32
            recon = MLX.mean(sum(diff * diff, axis: -1))
        case .bceWithLogits:
            let elem = binaryCrossEntropy(logits: recon32, targets: x32, withLogits: true, reduction: .none)
            recon = MLX.mean(sum(elem, axis: -1))
        }
        let klPerSample = Float(-0.5) * sum(Float(1.0) + lv32 - mu32 * mu32 - exp(lv32), axis: -1)
        let kl = MLX.mean(klPerSample)
        let total = recon + config.beta * kl
        return (total: total, recon: recon, kl: kl)
    }

    private func validateInputBatch(_ x: MLXArray, context: String) throws(BasaltError) {
        guard x.ndim == 2, x.dim(0) > 0, x.dim(1) == config.inputDim else {
            throw .invalidRequestStructure(
                details: "GaussianVAE.\(context) expects 2D input [batch, \(config.inputDim)] with batch > 0, got \(x.shape)"
            )
        }
    }

    private func validateLatentBatch(_ z: MLXArray, context: String) throws(BasaltError) {
        guard z.ndim == 2, z.dim(0) > 0, z.dim(1) == config.latentDim else {
            throw .invalidRequestStructure(
                details: "GaussianVAE.\(context) expects 2D latent [batch, \(config.latentDim)] with batch > 0, got \(z.shape)"
            )
        }
    }

    private func validateELBOInputs(
        input: MLXArray,
        reconstruction: MLXArray,
        mean: MLXArray,
        logVar: MLXArray
    ) throws(BasaltError) {
        try validateInputBatch(input, context: "elboLoss")
        guard reconstruction.shape == input.shape else {
            throw .invalidRequestStructure(
                details: "GaussianVAE.elboLoss reconstruction shape \(reconstruction.shape) must match input shape \(input.shape)"
            )
        }
        let expectedLatent = [input.dim(0), config.latentDim]
        guard mean.shape == expectedLatent else {
            throw .invalidRequestStructure(
                details: "GaussianVAE.elboLoss mean shape \(mean.shape) must match \(expectedLatent)"
            )
        }
        guard logVar.shape == expectedLatent else {
            throw .invalidRequestStructure(
                details: "GaussianVAE.elboLoss logVar shape \(logVar.shape) must match \(expectedLatent)"
            )
        }
    }
}
