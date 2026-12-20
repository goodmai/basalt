import BasaltCore
import Foundation
import MLX
import MLXNN
import MLXOptimizers

public struct MatryoshkaNestedTrainerConfig: Codable, Equatable, Sendable {
    public var granularities: [MatFormerGranularity] = [.large, .medium, .small]
    public var lossWeights: [Float] = []
    public var selfDistillWeight: Float = 0.25
    public var distillTemperature: Float = 1.0
    public var learningRate: Float = 1e-3
    public var weightDecay: Float = 0.0
    public var maxGradNorm: Float = 1.0

    public init(_ configure: (inout Self) -> Void = { _ in }) {
        configure(&self)
    }

    public func resolvedLossWeights() throws(BasaltError) -> [Float] {
        guard !granularities.isEmpty else {
            throw .invalidRequestStructure(details: "MatryoshkaNestedTrainerConfig.granularities cannot be empty.")
        }
        if lossWeights.isEmpty {
            let uniform = Float(1.0) / Float(granularities.count)
            return Array(repeating: uniform, count: granularities.count)
        }
        guard lossWeights.count == granularities.count else {
            throw .invalidRequestStructure(
                details: "lossWeights count (\(lossWeights.count)) must match granularities count (\(granularities.count))."
            )
        }
        guard lossWeights.allSatisfy({ $0.isFinite && $0 >= 0 }) else {
            throw .invalidRequestStructure(details: "lossWeights must be finite and non-negative.")
        }
        let sum = lossWeights.reduce(Float(0), +)
        guard sum > 0 else {
            throw .invalidRequestStructure(details: "lossWeights sum must be positive.")
        }
        return lossWeights.map { $0 / sum }
    }

    public func validated() throws(BasaltError) -> Self {
        _ = try resolvedLossWeights()
        for granularity in granularities {
            _ = try granularity.validatedCustomRatios()
        }
        guard selfDistillWeight.isFinite, selfDistillWeight >= 0 else {
            throw .invalidRequestStructure(details: "selfDistillWeight must be finite and >= 0.")
        }
        guard distillTemperature.isFinite, distillTemperature > 0 else {
            throw .invalidRequestStructure(details: "distillTemperature must be finite and > 0.")
        }
        guard learningRate.isFinite, learningRate > 0 else {
            throw .invalidRequestStructure(details: "learningRate must be finite and > 0.")
        }
        guard weightDecay.isFinite, weightDecay >= 0 else {
            throw .invalidRequestStructure(details: "weightDecay must be finite and >= 0.")
        }
        guard maxGradNorm.isFinite, maxGradNorm > 0 else {
            throw .invalidRequestStructure(details: "maxGradNorm must be finite and > 0.")
        }
        return self
    }
}

public struct MatryoshkaNestedStepMetrics: Codable, Equatable, Sendable {
    public let totalLoss: Float
    public let ceLossByGranularity: [String: Float]
    public let distillLossByGranularity: [String: Float]
    public let gradNorm: Float
    public let tokenCount: Int

    public init(
        totalLoss: Float,
        ceLossByGranularity: [String: Float],
        distillLossByGranularity: [String: Float],
        gradNorm: Float,
        tokenCount: Int
    ) {
        self.totalLoss = totalLoss
        self.ceLossByGranularity = ceLossByGranularity
        self.distillLossByGranularity = distillLossByGranularity
        self.gradNorm = gradNorm
        self.tokenCount = tokenCount
    }
}

public final class MatryoshkaNestedTrainer {
    public let config: MatryoshkaNestedTrainerConfig
    private let optimizer: AdamW

    public init(config: MatryoshkaNestedTrainerConfig = MatryoshkaNestedTrainerConfig()) throws(BasaltError) {
        let checked = try config.validated()
        self.config = checked
        self.optimizer = AdamW(learningRate: checked.learningRate, weightDecay: checked.weightDecay)
    }

    public func computeNestedLoss(
        model: MatFormerModel,
        inputTokens: MLXArray,
        targetTokens: MLXArray
    ) throws(BasaltError) -> (totalLoss: MLXArray, ceLosses: [MLXArray], distillLosses: [MLXArray]) {
        try validateBatch(inputTokens: inputTokens, targetTokens: targetTokens)
        let weights = try config.resolvedLossWeights()
        let slices = try resolveSlices(for: model)
        return evaluateSlices(
            model: model,
            inputTokens: inputTokens,
            targetTokens: targetTokens,
            slices: slices,
            weights: weights
        )
    }

    public func step(
        model: MatFormerModel,
        inputTokens: MLXArray,
        targetTokens: MLXArray
    ) throws(BasaltError) -> MatryoshkaNestedStepMetrics {
        try validateBatch(inputTokens: inputTokens, targetTokens: targetTokens)
        let weights = try config.resolvedLossWeights()
        let slices = try resolveSlices(for: model)
        let wasTraining = model.training
        model.train(true)
        defer { model.train(wasTraining) }

        let trainerConfig = config
        let gradFn = valueAndGrad(model: model as Module) { _, arrays in
            let result = Self.evaluateNestedLoss(
                model: model,
                inputTokens: arrays[0],
                targetTokens: arrays[1],
                slices: slices,
                weights: weights,
                config: trainerConfig
            )
            return [result.totalLoss]
                + result.ceLosses.map { stopGradient($0) }
                + result.distillLosses.map { stopGradient($0) }
        }

        let (values, grads) = gradFn(model, [inputTokens, targetTokens])
        let (clipped, gradNormArray) = clipGradNorm(gradients: grads, maxNorm: config.maxGradNorm)
        optimizer.update(model: model, gradients: clipped)
        eval(model, optimizer, gradNormArray)
        eval(values)

        return try buildMetrics(
            values: values,
            gradNormArray: gradNormArray,
            tokenCount: targetTokens.size
        )
    }

    private func validateBatch(inputTokens: MLXArray, targetTokens: MLXArray) throws(BasaltError) {
        guard inputTokens.size > 0, targetTokens.size > 0 else {
            throw .invalidRequestStructure(details: "Nested training batch cannot be empty.")
        }
        guard inputTokens.shape == targetTokens.shape else {
            throw .invalidRequestStructure(
                details: "inputTokens shape \(inputTokens.shape) must match targetTokens shape \(targetTokens.shape)."
            )
        }
    }

    private func resolveSlices(for model: MatFormerModel) throws(BasaltError) -> [MatryoshkaSliceSpec] {
        var resolved: [MatryoshkaSliceSpec] = []
        resolved.reserveCapacity(config.granularities.count)
        for granularity in config.granularities {
            resolved.append(try model.resolvedSlice(for: granularity))
        }
        return resolved
    }

    private func evaluateSlices(
        model: MatFormerModel,
        inputTokens: MLXArray,
        targetTokens: MLXArray,
        slices: [MatryoshkaSliceSpec],
        weights: [Float]
    ) -> (totalLoss: MLXArray, ceLosses: [MLXArray], distillLosses: [MLXArray]) {
        Self.evaluateNestedLoss(
            model: model,
            inputTokens: inputTokens,
            targetTokens: targetTokens,
            slices: slices,
            weights: weights,
            config: config
        )
    }

    private func buildMetrics(
        values: [MLXArray],
        gradNormArray: MLXArray,
        tokenCount: Int
    ) throws(BasaltError) -> MatryoshkaNestedStepMetrics {
        let count = config.granularities.count
        let total = values[0].item(Float.self)
        let gradNorm = gradNormArray.item(Float.self)
        guard total.isFinite, gradNorm.isFinite else {
            throw .nonFiniteLogits
        }
        var ceByGranularity: [String: Float] = [:]
        var klByGranularity: [String: Float] = [:]
        for idx in 0 ..< count {
            let label = config.granularities[idx].label
            let ce = values[1 + idx].item(Float.self)
            let kl = values[1 + count + idx].item(Float.self)
            guard ce.isFinite, kl.isFinite else {
                throw .nonFiniteLogits
            }
            ceByGranularity[label] = ce
            klByGranularity[label] = kl
        }
        return MatryoshkaNestedStepMetrics(
            totalLoss: total,
            ceLossByGranularity: ceByGranularity,
            distillLossByGranularity: klByGranularity,
            gradNorm: gradNorm,
            tokenCount: tokenCount
        )
    }

    private static func evaluateNestedLoss(
        model: MatFormerModel,
        inputTokens: MLXArray,
        targetTokens: MLXArray,
        slices: [MatryoshkaSliceSpec],
        weights: [Float],
        config: MatryoshkaNestedTrainerConfig
    ) -> (totalLoss: MLXArray, ceLosses: [MLXArray], distillLosses: [MLXArray]) {
        let temp = MLXArray(config.distillTemperature)
        let tempSq = MLXArray(config.distillTemperature * config.distillTemperature)
        var totalLoss = MLXArray(Float(0))
        var ceLosses: [MLXArray] = []
        var distillLosses: [MLXArray] = []
        ceLosses.reserveCapacity(slices.count)
        distillLosses.reserveCapacity(slices.count)
        var teacherLogProbs: MLXArray?

        for (index, slice) in slices.enumerated() {
            let logits = (try? model.forward(inputTokens, slice: slice, cache: nil)) ?? model(inputTokens, cache: nil)
            let logitsFP32 = logits.asType(.float32)
            let ce = crossEntropy(logits: logitsFP32, targets: targetTokens, axis: -1, reduction: .mean)
            ceLosses.append(ce)
            totalLoss = totalLoss + MLXArray(weights[index]) * ce

            if index == 0 {
                teacherLogProbs = logSoftmax(stopGradient(logitsFP32) / temp, axis: -1)
                distillLosses.append(MLXArray(Float(0)))
            } else if config.selfDistillWeight > 0, let teacher = teacherLogProbs {
                let studentLogProbs = logSoftmax(logitsFP32 / temp, axis: -1)
                let kl = klDivLoss(inputs: studentLogProbs, targets: teacher, axis: -1, reduction: .mean) * tempSq
                distillLosses.append(kl)
                totalLoss = totalLoss + MLXArray(config.selfDistillWeight * weights[index]) * kl
            } else {
                distillLosses.append(MLXArray(Float(0)))
            }
        }
        return (totalLoss, ceLosses, distillLosses)
    }
}
