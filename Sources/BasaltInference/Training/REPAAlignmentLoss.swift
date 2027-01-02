import BasaltCore
import Foundation
import MLX
import MLXNN

public enum REPALossFormulation: String, Sendable, Equatable, Codable, CaseIterable {
    case negativeCosine
    case oneMinusCosine
}

public struct REPAAlignmentConfig: Sendable, Equatable, Codable {
    public var lambdaREPA: Float
    public var hiddenDim: Int
    public var projectionDim: Int
    public var teacherDim: Int
    public var mlpDepth: Int
    public var decoupleDecoderGradient: Bool
    public var formulation: REPALossFormulation
    public var epsilon: Float

    public init(
        lambdaREPA: Float = 0.5,
        hiddenDim: Int,
        projectionDim: Int,
        teacherDim: Int,
        mlpDepth: Int = 3
    ) {
        self.lambdaREPA = max(0, lambdaREPA)
        self.hiddenDim = max(1, hiddenDim)
        self.projectionDim = max(1, projectionDim)
        self.teacherDim = max(1, teacherDim)
        self.mlpDepth = max(2, min(mlpDepth, 4))
        self.decoupleDecoderGradient = false
        self.formulation = .negativeCosine
        self.epsilon = 1e-12
    }

    public func validate() throws(BasaltError) {
        guard lambdaREPA.isFinite, lambdaREPA >= 0 else {
            throw .invalidRequestStructure(details: "repa: lambdaREPA must be finite and non-negative")
        }
        guard hiddenDim > 0, projectionDim > 0, teacherDim > 0 else {
            throw .invalidRequestStructure(details: "repa: hiddenDim, projectionDim, and teacherDim must be positive")
        }
        guard (2 ... 4).contains(mlpDepth) else {
            throw .invalidRequestStructure(details: "repa: mlpDepth must be in 2...4")
        }
    }
}

public struct REPAJointLossOutput {
    public let totalLoss: MLXArray
    public let diffusionLoss: MLXArray
    public let repaLoss: MLXArray
    public let meanCosineSimilarity: MLXArray

    public init(
        totalLoss: MLXArray,
        diffusionLoss: MLXArray,
        repaLoss: MLXArray,
        meanCosineSimilarity: MLXArray
    ) {
        self.totalLoss = totalLoss
        self.diffusionLoss = diffusionLoss
        self.repaLoss = repaLoss
        self.meanCosineSimilarity = meanCosineSimilarity
    }
}

public final class REPAProjectionHead: Module {
    @ModuleInfo public var layers: [Linear]

    public init(config: REPAAlignmentConfig) {
        var built: [Linear] = []
        built.reserveCapacity(config.mlpDepth)
        for index in 0 ..< config.mlpDepth {
            let inDim = index == 0 ? config.hiddenDim : config.projectionDim
            let outDim = index == config.mlpDepth - 1 ? config.teacherDim : config.projectionDim
            built.append(Linear(inDim, outDim))
        }
        self._layers.wrappedValue = built
        super.init()
    }

    public func callAsFunction(_ hidden: MLXArray) -> MLXArray {
        var current = hidden.asType(.float32)
        for (idx, layer) in layers.enumerated() {
            current = layer(current)
            if idx < layers.count - 1 {
                current = silu(current)
            }
        }
        return current
    }
}

public final class DDTDecoupledBlock: Module {
    @ModuleInfo(key: "encoder_in") public var encoderIn: Linear
    @ModuleInfo(key: "encoder_out") public var encoderOut: Linear
    @ModuleInfo(key: "encoder_norm") public var encoderNorm: RMSNorm
    @ModuleInfo(key: "time_proj") public var timeProj: Linear
    @ModuleInfo(key: "decoder_cond") public var decoderCond: Linear
    @ModuleInfo(key: "decoder_in") public var decoderIn: Linear
    @ModuleInfo(key: "decoder_out") public var decoderOut: Linear
    @ModuleInfo(key: "repa_head") public var repaHead: REPAProjectionHead
    public let config: REPAAlignmentConfig

    public init(latentDim: Int, config: REPAAlignmentConfig) {
        self.config = config
        self._encoderIn.wrappedValue = Linear(latentDim, config.hiddenDim)
        self._encoderOut.wrappedValue = Linear(config.hiddenDim, config.hiddenDim)
        self._encoderNorm.wrappedValue = RMSNorm(dimensions: config.hiddenDim)
        self._timeProj.wrappedValue = Linear(1, config.hiddenDim)
        self._decoderCond.wrappedValue = Linear(config.hiddenDim, config.hiddenDim)
        self._decoderIn.wrappedValue = Linear(latentDim, config.hiddenDim)
        self._decoderOut.wrappedValue = Linear(config.hiddenDim, latentDim)
        self._repaHead.wrappedValue = REPAProjectionHead(config: config)
        super.init()
    }

    public func forward(
        noisyLatents: MLXArray,
        timesteps: MLXArray
    ) -> (velocity: MLXArray, encoderHidden: MLXArray, projectedFeatures: MLXArray) {
        let xF = noisyLatents.asType(.float32)
        let tShape = [xF.dim(0)] + Array(repeating: 1, count: max(1, xF.ndim - 2)) + [1]
        let tEmbed = silu(timeProj(timesteps.asType(.float32).reshaped(tShape)))
        let encHidden = encoderOut(silu(encoderIn(xF) + tEmbed))
        let encNormed = encoderNorm(encHidden)
        let projected = repaHead(encNormed)
        let condState = config.decoupleDecoderGradient ? stopGradient(encNormed) : encNormed
        let decHidden = silu(decoderIn(xF) + decoderCond(condState) + tEmbed)
        let velocity = decoderOut(decHidden)
        return (velocity, encNormed, projected)
    }
}

public enum REPAAlignmentLoss {
    public static func l2Normalize(_ tensor: MLXArray, epsilon: Float = 1e-12) -> MLXArray {
        let fp32 = tensor.asType(.float32)
        let sumSq = sum(fp32 * fp32, axis: -1, keepDims: true)
        let safeEps = max(epsilon, Float(1e-12))
        let norm = sqrt(maximum(sumSq, MLXArray(safeEps * safeEps)))
        return fp32 / norm
    }

    public static func cosineAlignmentLoss(
        projected: MLXArray,
        teacherFeatures: MLXArray,
        mask: MLXArray? = nil,
        formulation: REPALossFormulation = .negativeCosine,
        epsilon: Float = 1e-12
    ) -> (loss: MLXArray, meanCosine: MLXArray) {
        let aligned = l2Normalize(projected, epsilon: epsilon)
        let target = l2Normalize(stopGradient(teacherFeatures), epsilon: epsilon)
        let cosinePerToken = sum(aligned * target, axis: -1)
        let meanCosine: MLXArray
        if let mask {
            let weights = broadcast(mask.asType(.float32), to: cosinePerToken.shape)
            let denom = maximum(sum(weights), MLXArray(Float(1e-12)))
            meanCosine = sum(cosinePerToken * weights) / denom
        } else {
            meanCosine = mean(cosinePerToken)
        }
        let loss: MLXArray = switch formulation {
        case .negativeCosine: -meanCosine
        case .oneMinusCosine: MLXArray(Float(1.0)) - meanCosine
        }
        return (loss, stopGradient(meanCosine))
    }

    public static func interpolateRectifiedFlow(
        cleanLatents: MLXArray,
        noise: MLXArray,
        timesteps: MLXArray
    ) -> MLXArray {
        let x0 = cleanLatents.asType(.float32)
        let eps = noise.asType(.float32)
        let tShape = [x0.dim(0)] + Array(repeating: 1, count: max(0, x0.ndim - 1))
        let t = timesteps.asType(.float32).reshaped(tShape)
        return (MLXArray(Float(1.0)) - t) * x0 + t * eps
    }

    public static func rectifiedFlowVelocityLoss(
        predictedVelocity: MLXArray,
        cleanLatents: MLXArray,
        noise: MLXArray
    ) -> MLXArray {
        let targetVelocity = noise.asType(.float32) - cleanLatents.asType(.float32)
        return mean(square(predictedVelocity.asType(.float32) - targetVelocity))
    }

    public static func jointLoss(
        diffusionLoss: MLXArray,
        projected: MLXArray,
        teacherFeatures: MLXArray,
        config: REPAAlignmentConfig,
        mask: MLXArray? = nil
    ) -> REPAJointLossOutput {
        let (repa, meanCos) = cosineAlignmentLoss(
            projected: projected,
            teacherFeatures: teacherFeatures,
            mask: mask,
            formulation: config.formulation,
            epsilon: config.epsilon
        )
        let diffF = diffusionLoss.asType(.float32)
        let total = diffF + MLXArray(config.lambdaREPA) * repa
        return REPAJointLossOutput(
            totalLoss: total,
            diffusionLoss: diffF,
            repaLoss: repa,
            meanCosineSimilarity: meanCos
        )
    }

    public static func decoupledDDTLoss(
        block: DDTDecoupledBlock,
        cleanLatents: MLXArray,
        noise: MLXArray,
        timesteps: MLXArray,
        teacherFeatures: MLXArray,
        mask: MLXArray? = nil
    ) -> REPAJointLossOutput {
        let noisy = interpolateRectifiedFlow(cleanLatents: cleanLatents, noise: noise, timesteps: timesteps)
        let (velocity, _, projected) = block.forward(noisyLatents: noisy, timesteps: timesteps)
        let diffLoss = rectifiedFlowVelocityLoss(predictedVelocity: velocity, cleanLatents: cleanLatents, noise: noise)
        return jointLoss(
            diffusionLoss: diffLoss,
            projected: projected,
            teacherFeatures: teacherFeatures,
            config: block.config,
            mask: mask
        )
    }
}
