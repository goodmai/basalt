import BasaltCore
import Foundation
import MLX
import MLXNN
import MLXOptimizers

public final class BERTMLMPredictionHead: Module {
    public let configuration: MaskedLMConfiguration

    @ModuleInfo(key: "dense") public var dense: Linear
    @ModuleInfo(key: "layer_norm") public var layerNorm: LayerNorm
    @ModuleInfo(key: "decoder") public var decoder: Linear?
    @ParameterInfo(key: "decoder_bias") public var decoderBias: MLXArray?

    public init(configuration: MaskedLMConfiguration) throws(BasaltError) {
        let validated = try configuration.validated()
        self.configuration = validated
        self._dense.wrappedValue = Linear(validated.hiddenSize, validated.hiddenSize, bias: true)
        self._layerNorm.wrappedValue = LayerNorm(
            dimensions: validated.hiddenSize,
            eps: validated.layerNormEps
        )
        if validated.tieWordEmbeddings {
            self._decoder.wrappedValue = nil
            self._decoderBias.wrappedValue = MLXArray.zeros([validated.vocabSize], dtype: .float32)
        } else {
            self._decoder.wrappedValue = Linear(validated.hiddenSize, validated.vocabSize, bias: true)
            self._decoderBias.wrappedValue = nil
        }
        super.init()
    }

    public func callAsFunction(
        _ hiddenStates: MLXArray,
        embeddingWeight: MLXArray? = nil
    ) throws(BasaltError) -> MLXArray {
        try validateInputs(hiddenStates: hiddenStates, embeddingWeight: embeddingWeight)
        return forwardUnchecked(hiddenStates, embeddingWeight: embeddingWeight)
    }

    package func validateInputs(
        hiddenStates: MLXArray,
        embeddingWeight: MLXArray?
    ) throws(BasaltError) {
        guard hiddenStates.ndim >= 2, hiddenStates.dim(-1) == configuration.hiddenSize else {
            throw .invalidRequestStructure(
                details: "masked_lm: expected hidden states trailing dim \(configuration.hiddenSize), got shape \(hiddenStates.shape)"
            )
        }
        guard decoder == nil else {
            return
        }
        guard let embeddingWeight else {
            throw .invalidRequestStructure(
                details: "masked_lm: tied MLM head requires embeddingWeight of shape [\(configuration.vocabSize), \(configuration.hiddenSize)]"
            )
        }
        guard
            embeddingWeight.ndim == 2,
            embeddingWeight.dim(0) == configuration.vocabSize,
            embeddingWeight.dim(1) == configuration.hiddenSize
        else {
            throw .invalidRequestStructure(
                details: "masked_lm: expected embeddingWeight shape [\(configuration.vocabSize), \(configuration.hiddenSize)], got \(embeddingWeight.shape)"
            )
        }
    }

    package func forwardUnchecked(
        _ hiddenStates: MLXArray,
        embeddingWeight: MLXArray?
    ) -> MLXArray {
        let transformed = layerNorm(MLXNN.gelu(dense(hiddenStates)))
        if let decoder {
            return decoder(transformed)
        }
        guard let embeddingWeight else {
            return transformed
        }
        return projectTied(transformed, embeddingWeight: embeddingWeight)
    }

    private func projectTied(
        _ transformed: MLXArray,
        embeddingWeight: MLXArray
    ) -> MLXArray {
        let weight = embeddingWeight.dtype == transformed.dtype
            ? embeddingWeight
            : embeddingWeight.asType(transformed.dtype)
        let projected = matmul(transformed, weight.transposed())
        if let decoderBias {
            return projected + decoderBias.asType(projected.dtype)
        }
        return projected
    }
}

public enum BERTMaskedLMTrainer {
    public static func maskedLanguageModelLoss(
        logits: MLXArray,
        labels: MLXArray,
        ignoreIndex: Int32 = -100
    ) throws(BasaltError) -> (loss: MLXArray, maskedTokenCount: Int) {
        guard logits.ndim >= 2 else {
            throw .invalidRequestStructure(
                details: "masked_lm: expected logits rank >= 2, got \(logits.shape)"
            )
        }
        let prefixShape = Array(logits.shape.dropLast())
        let vocabSize = logits.dim(-1)
        let maskedCount = try validateLabelsAndCount(
            prefixShape: prefixShape,
            vocabSize: vocabSize,
            labels: labels,
            ignoreIndex: ignoreIndex
        )
        guard maskedCount > 0 else {
            return (MLXArray(Float(0)), 0)
        }
        let loss = maskedLossTensor(logits: logits, labels: labels, ignoreIndex: ignoreIndex)
        return (loss, maskedCount)
    }

    public static func trainingStep<Opt: Optimizer>(
        head: BERTMLMPredictionHead,
        hiddenStates: MLXArray,
        labels: MLXArray,
        embeddingWeight: MLXArray? = nil,
        optimizer: Opt,
        ignoreIndex: Int32? = nil
    ) throws(BasaltError) -> Float {
        let effectiveIgnoreIndex = ignoreIndex ?? head.configuration.ignoreIndex
        try head.validateInputs(hiddenStates: hiddenStates, embeddingWeight: embeddingWeight)
        let prefixShape = Array(hiddenStates.shape.dropLast())
        let maskedCount = try validateLabelsAndCount(
            prefixShape: prefixShape,
            vocabSize: head.configuration.vocabSize,
            labels: labels,
            ignoreIndex: effectiveIgnoreIndex
        )
        guard maskedCount > 0 else {
            return 0.0
        }
        let wasTraining = head.training
        head.train(true)
        defer { head.train(wasTraining) }
        let hasTiedWeight = head.decoder == nil && embeddingWeight != nil
        let stepFn = MLXNN.valueAndGrad(model: head) { (model: BERTMLMPredictionHead, arrays: [MLXArray]) -> [MLXArray] in
            let weight = hasTiedWeight ? arrays[2] : nil
            let logits = model.forwardUnchecked(arrays[0], embeddingWeight: weight)
            return [maskedLossTensor(logits: logits, labels: arrays[1], ignoreIndex: effectiveIgnoreIndex)]
        }
        let stepInputs: [MLXArray] = if let embeddingWeight, hasTiedWeight {
            [hiddenStates, labels, embeddingWeight]
        } else {
            [hiddenStates, labels]
        }
        let (values, grads) = stepFn(head, stepInputs)
        eval(values, grads)
        let scalar = values[0].item(Float.self)
        guard scalar.isFinite else {
            throw .nonFiniteLogits
        }
        optimizer.update(model: head, gradients: grads)
        eval(head, optimizer)
        return scalar
    }

    private static func validateLabelsAndCount(
        prefixShape: [Int],
        vocabSize: Int,
        labels: MLXArray,
        ignoreIndex: Int32
    ) throws(BasaltError) -> Int {
        guard vocabSize > 0 else {
            throw .invalidRequestStructure(details: "masked_lm: vocab size must be positive")
        }
        guard labels.shape == prefixShape else {
            throw .invalidRequestStructure(
                details: "masked_lm: labels shape \(labels.shape) must match \(prefixShape)"
            )
        }
        guard labels.size > 0 else {
            return 0
        }
        let flatRaw = labels.reshaped(-1)
        switch labels.dtype {
        case .int8, .int16, .int32, .int64, .uint8, .uint16, .uint32:
            let flat64 = flatRaw.asType(.int64)
            let validMask = flat64 .!= MLXArray(Int64(ignoreIndex))
            let validCount = Int(validMask.asType(.int32).sum().item(Int32.self))
            guard validCount > 0 else { return 0 }
            let outOfRange = validMask .&& ((flat64 .< MLXArray(Int64(0))) .|| (flat64 .>= MLXArray(Int64(vocabSize))))
            if outOfRange.any().item(Bool.self) {
                throw .invalidRequestStructure(
                    details: "masked_lm: target label out of vocabulary bounds [0, \(vocabSize))"
                )
            }
            return validCount
        case .uint64:
            let validMask: MLXArray = ignoreIndex >= 0
                ? (flatRaw .!= MLXArray(UInt64(ignoreIndex)))
                : MLXArray.full(flatRaw.shape, values: MLXArray(true))
            let validCount = Int(validMask.asType(.int32).sum().item(Int32.self))
            guard validCount > 0 else { return 0 }
            let outOfRange = validMask .&& (flatRaw .>= MLXArray(UInt64(vocabSize)))
            if outOfRange.any().item(Bool.self) {
                throw .invalidRequestStructure(
                    details: "masked_lm: target label out of vocabulary bounds [0, \(vocabSize))"
                )
            }
            return validCount
        default:
            throw .invalidRequestStructure(
                details: "masked_lm: labels must use an integer dtype, got \(labels.dtype)"
            )
        }
    }

    private static func maskedLossTensor(
        logits: MLXArray,
        labels: MLXArray,
        ignoreIndex: Int32
    ) -> MLXArray {
        let vocabSize = logits.dim(-1)
        let flatLogits = logits.reshaped(-1, vocabSize).asType(.float32)
        let flatLabels = labels.reshaped(-1).asType(.int32)
        let validMask = flatLabels .!= MLXArray(ignoreIndex)
        let safeLabels = MLX.where(validMask, flatLabels, MLXArray(Int32(0)))
        let logZ = MLX.logSumExp(flatLogits, axis: -1)
        let targetLogits = MLX.takeAlong(
            flatLogits,
            safeLabels.expandedDimensions(axis: -1),
            axis: -1
        ).squeezed(axis: -1)
        let perTokenNLL = logZ - targetLogits
        let maskedNLL = MLX.where(validMask, perTokenNLL, MLXArray(Float(0)))
        let validCount = validMask.asType(.float32).sum()
        let safeDenominator = MLX.maximum(validCount, MLXArray(Float(1)))
        return maskedNLL.sum() / safeDenominator
    }
}
