import Foundation
import MLX

package enum NemotronFastRouter {
    package struct Config: Sendable, Equatable {
        package let topK: Int
        package let nGroup: Int
        package let topkGroup: Int
        package let normTopkProb: Bool
        package let routedScalingFactor: Float
        package let weightDType: DType

        package init(
            topK: Int,
            nGroup: Int = 1,
            topkGroup: Int = 1,
            normTopkProb: Bool = true,
            routedScalingFactor: Float = 1.0,
            weightDType: DType = .float32
        ) {
            self.topK = topK
            self.nGroup = nGroup
            self.topkGroup = topkGroup
            self.normTopkProb = normTopkProb
            self.routedScalingFactor = routedScalingFactor
            self.weightDType = weightDType
        }
    }

    package static func route(
        _ logits: MLXArray,
        expertBias: MLXArray,
        config: Config,
        training: Bool = false
    ) -> FusedMoERouterOutput {
        if config.nGroup <= 1 {
            let shouldNormalize = config.topK > 1 && config.normTopkProb
            let routed = (!training && FlintRouterKernel.supports(logits, expertBias: expertBias, k: config.topK))
                ? FlintRouterKernel.route(
                    logits,
                    expertBias: expertBias,
                    k: config.topK,
                    normTopkProb: shouldNormalize,
                    scoreFunction: "sigmoid",
                    weightDType: config.weightDType
                )
                : FlintRouterKernel.referenceSigmoid(
                    logits,
                    expertBias: expertBias,
                    k: config.topK,
                    normTopkProb: shouldNormalize,
                    weightDType: config.weightDType
                )
            return applyScale(routed, scale: config.routedScalingFactor, weightDType: config.weightDType)
        }
        return groupedSigmoidReference(logits, expertBias: expertBias, config: config)
    }

    package static func groupedSigmoidReference(
        _ logits: MLXArray,
        expertBias: MLXArray,
        config: Config
    ) -> FusedMoERouterOutput {
        if Device.defaultDevice() == .gpu,
           (logits.dtype == .float64 || expertBias.dtype == .float64 || config.weightDType == .float64) {
            return Device.withDefaultDevice(.cpu) {
                groupedSigmoidReference(logits, expertBias: expertBias, config: config)
            }
        }
        let experts = logits.ndim > 0 ? logits.dim(-1) : 0
        let clampedK = min(max(0, config.topK), experts)
        let outShape = Array(logits.shape.dropLast()) + [clampedK]
        guard experts > 0, clampedK > 0, logits.size > 0 else {
            return FusedMoERouterOutput(
                indices: MLXArray.zeros(outShape, type: Int32.self),
                weights: MLXArray.zeros(outShape, dtype: config.weightDType)
            )
        }
        let z = logits.asType(.float32)
        let safeZ = MLX.where(isNaN(z), MLXArray(-Float.infinity), z)
        let origScores = sigmoid(safeZ)
        var scores = origScores + sanitizedBias(expertBias)
        scores = maskDroppedGroups(scores, experts: experts, config: config)
        let indices = stopGradient(argSort(-scores, axis: -1)[.ellipsis, ..<clampedK]).asType(.int32)
        var selected = takeAlong(origScores, indices, axis: -1)
        if clampedK > 1 && config.normTopkProb {
            selected = selected / (sum(selected, axis: -1, keepDims: true) + MLXArray(Float(1e-20)))
        }
        let scaled = config.routedScalingFactor == 1.0 ? selected : (selected * config.routedScalingFactor)
        return FusedMoERouterOutput(indices: indices, weights: scaled.asType(config.weightDType))
    }

    private static func maskDroppedGroups(
        _ scores: MLXArray,
        experts: Int,
        config: Config
    ) -> MLXArray {
        guard config.nGroup > 1, experts % config.nGroup == 0, config.topkGroup > 0 else {
            return scores
        }
        let dropCount = config.nGroup - config.topkGroup
        guard dropCount > 0 else { return scores }
        let expertsPerGroup = experts / config.nGroup
        let unflat = scores.reshaped(Array(scores.shape.dropLast()) + [config.nGroup, expertsPerGroup])
        let groupScores = sum(MLX.top(unflat, k: min(2, expertsPerGroup), axis: -1), axis: -1, keepDims: true)
        let dropIdx = stopGradient(
            argPartition(groupScores, kth: dropCount - 1, axis: -2)[.ellipsis, ..<dropCount, 0...]
        )
        return putAlong(unflat, dropIdx, values: MLXArray(-Float.infinity), axis: -2).reshaped(scores.shape)
    }

    private static func applyScale(
        _ routed: FusedMoERouterOutput,
        scale: Float,
        weightDType: DType
    ) -> FusedMoERouterOutput {
        guard scale != 1.0 else { return routed }
        return FusedMoERouterOutput(
            indices: routed.indices,
            weights: (routed.weights * scale).asType(weightDType)
        )
    }

    private static func sanitizedBias(_ expertBias: MLXArray) -> MLXArray {
        let bias = expertBias.asType(.float32)
        return MLX.where(isFinite(bias), bias, MLXArray(Float(0)))
    }
}
