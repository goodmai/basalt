import Foundation

public enum VAEReconstructionLossKind: String, Sendable, Codable, Equatable, CaseIterable {
    case mse = "mse"
    case bceWithLogits = "bce_with_logits"
}

public struct GaussianVAEConfiguration: Sendable, Codable, Equatable {
    public var inputDim: Int
    public var hiddenDim: Int
    public var latentDim: Int
    public var beta: Float = 1.0
    public var logVarClampMin: Float = -20.0
    public var logVarClampMax: Float = 20.0
    public var reconstructionLoss: VAEReconstructionLossKind = .mse

    public init(
        inputDim: Int,
        hiddenDim: Int,
        latentDim: Int,
        beta: Float = 1.0,
        reconstructionLoss: VAEReconstructionLossKind = .mse,
        _ configure: (inout Self) -> Void = { _ in }
    ) {
        self.inputDim = inputDim
        self.hiddenDim = hiddenDim
        self.latentDim = latentDim
        self.beta = beta
        self.reconstructionLoss = reconstructionLoss
        configure(&self)
    }

    @discardableResult
    public func validated() throws(BasaltError) -> Self {
        guard inputDim > 0 else {
            throw .modelConfigurationInvalid(
                path: "gaussian_vae",
                reason: "inputDim must be positive, got \(inputDim)"
            )
        }
        guard hiddenDim > 0 else {
            throw .modelConfigurationInvalid(
                path: "gaussian_vae",
                reason: "hiddenDim must be positive, got \(hiddenDim)"
            )
        }
        guard latentDim > 0 else {
            throw .modelConfigurationInvalid(
                path: "gaussian_vae",
                reason: "latentDim must be positive, got \(latentDim)"
            )
        }
        guard beta.isFinite, beta >= 0 else {
            throw .modelConfigurationInvalid(
                path: "gaussian_vae",
                reason: "beta must be finite and non-negative, got \(beta)"
            )
        }
        guard logVarClampMin.isFinite, logVarClampMax.isFinite, logVarClampMin < logVarClampMax else {
            throw .modelConfigurationInvalid(
                path: "gaussian_vae",
                reason: "logVarClampMin (\(logVarClampMin)) must be finite and less than logVarClampMax (\(logVarClampMax))"
            )
        }
        return self
    }
}

public struct VAEELBOReport: Sendable, Codable, Equatable {
    public let totalLoss: Float
    public let reconstructionLoss: Float
    public let klDivergence: Float
    public let beta: Float

    public init(
        totalLoss: Float,
        reconstructionLoss: Float,
        klDivergence: Float,
        beta: Float
    ) {
        self.totalLoss = totalLoss
        self.reconstructionLoss = reconstructionLoss
        self.klDivergence = klDivergence
        self.beta = beta
    }
}

public enum VAECore: Sendable {
    public static func gaussianKLReference(
        mean: [[Double]],
        logVar: [[Double]]
    ) -> Double {
        guard mean.count == logVar.count else {
            return .nan
        }
        guard !mean.isEmpty else {
            return 0.0
        }
        var batchTotal = 0.0
        for rowIndex in 0 ..< mean.count {
            let muRow = mean[rowIndex]
            let lvRow = logVar[rowIndex]
            guard muRow.count == lvRow.count else {
                return .nan
            }
            var sampleKL = 0.0
            for dimIndex in 0 ..< muRow.count {
                let mu = muRow[dimIndex]
                let lv = lvRow[dimIndex]
                sampleKL += -0.5 * (1.0 + lv - mu * mu - Foundation.exp(lv))
            }
            batchTotal += sampleKL
        }
        return batchTotal / Double(mean.count)
    }

    public static func reparameterizeReference(
        mean: [Double],
        logVar: [Double],
        epsilon: [Double]
    ) -> [Double] {
        guard mean.count == logVar.count, mean.count == epsilon.count else {
            return []
        }
        var output: [Double] = []
        output.reserveCapacity(mean.count)
        for index in 0 ..< mean.count {
            let std = Foundation.exp(0.5 * logVar[index])
            output.append(mean[index] + std * epsilon[index])
        }
        return output
    }
}
