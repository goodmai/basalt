import Foundation
import MLX
import MLXNN
import MLXLMCommon
import BasaltCore

final class SigLIP2TextEmbeddings: Module {
    @ModuleInfo(key: "token_embedding") var tokenEmbedding: Embedding
    @ModuleInfo(key: "position_embedding") var positionEmbedding: Embedding

    init(_ config: SigLIP2TextConfiguration) {
        self._tokenEmbedding.wrappedValue = Embedding(embeddingCount: config.vocabSize, dimensions: config.hiddenSize)
        self._positionEmbedding.wrappedValue = Embedding(embeddingCount: config.maxPositionEmbeddings, dimensions: config.hiddenSize)
    }

    func callAsFunction(_ inputIds: MLXArray) -> MLXArray {
        let seqLength = inputIds.dim(1)
        let positionIds = MLXArray(0 ..< seqLength)[.newAxis, 0...]
        return tokenEmbedding(inputIds) + positionEmbedding(positionIds)
    }
}

final class SigLIP2TextTransformer: Module {
    @ModuleInfo(key: "embeddings") var embeddings: SigLIP2TextEmbeddings
    @ModuleInfo(key: "encoder") var encoder: SigLIPEncoder
    @ModuleInfo(key: "final_layer_norm") var finalLayerNorm: LayerNorm
    @ModuleInfo(key: "head") var head: Linear

    init(_ config: SigLIP2TextConfiguration) {
        self._embeddings.wrappedValue = SigLIP2TextEmbeddings(config)
        self._encoder.wrappedValue = SigLIPEncoder(
            numHiddenLayers: config.numHiddenLayers,
            hiddenSize: config.hiddenSize,
            intermediateSize: config.intermediateSize,
            numAttentionHeads: config.numAttentionHeads,
            layerNormEps: config.layerNormEps,
            activation: config.activation)
        self._finalLayerNorm.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: config.layerNormEps)
        self._head.wrappedValue = Linear(config.hiddenSize, config.effectiveProjectionSize, bias: true)
    }

    func callAsFunction(inputIds: MLXArray, attentionMask: MLXArray?) -> MLXArray {
        let hidden = embeddings(inputIds)
        let sdpaMask: MLXFast.ScaledDotProductAttentionMaskMode = attentionMask.map {
            .array($0.asType(.bool)[0..., .newAxis, .newAxis, 0...])
        } ?? .none
        let encoded = encoder(hidden, mask: sdpaMask)
        let normed = finalLayerNorm(encoded)
        let pooled = normed[0..., normed.dim(1) - 1, 0...]
        return head(pooled)
    }
}

enum SigLIP2Sanitizer {
    static func sanitize(
        _ weights: [String: MLXArray],
        metadata: [String: String],
        visionOnly: Bool
    ) -> [String: MLXArray] {
        let isMLXFormat = metadata["format"] == "mlx"
        let hasVisionPrefix = weights.keys.contains(where: { $0.hasPrefix("vision_model.") })
        var result: [String: MLXArray] = [:]
        result.reserveCapacity(weights.count)
        for (rawKey, rawValue) in weights {
            var key = rawKey
            if visionOnly {
                if !hasVisionPrefix && isUnprefixedVisionKey(key) {
                    key = "vision_model." + key
                } else if key.hasPrefix("text_model.") || key == "logit_scale" || key == "logit_bias" {
                    continue
                }
            }
            if key.hasSuffix(".position_ids") {
                continue
            }
            if key.hasSuffix(".head.attention.in_proj_weight"), rawValue.dim(0) % 3 == 0 {
                let prefix = String(key.dropLast("in_proj_weight".count))
                let dim = rawValue.dim(0) / 3
                result[prefix + "q_proj.weight"] = rawValue[0 ..< dim, 0...]
                result[prefix + "k_proj.weight"] = rawValue[dim ..< (2 * dim), 0...]
                result[prefix + "v_proj.weight"] = rawValue[(2 * dim) ..< (3 * dim), 0...]
                continue
            }
            if key.hasSuffix(".head.attention.in_proj_bias"), rawValue.dim(0) % 3 == 0 {
                let prefix = String(key.dropLast("in_proj_bias".count))
                let dim = rawValue.dim(0) / 3
                result[prefix + "q_proj.bias"] = rawValue[0 ..< dim]
                result[prefix + "k_proj.bias"] = rawValue[dim ..< (2 * dim)]
                result[prefix + "v_proj.bias"] = rawValue[(2 * dim) ..< (3 * dim)]
                continue
            }
            if key == "vision_model.embeddings.patch_embedding.weight", rawValue.ndim == 4 {
                let nhwc = isMLXFormat ? rawValue : rawValue.transposed(0, 2, 3, 1)
                result[key] = nhwc.reshaped(nhwc.dim(0), -1)
                continue
            }
            if (key == "logit_scale" || key == "logit_bias"), rawValue.ndim == 0 {
                result[key] = rawValue.reshaped(1)
                continue
            }
            result[key] = rawValue
        }
        return result
    }

    private static func isUnprefixedVisionKey(_ key: String) -> Bool {
        key.hasPrefix("embeddings.") || key.hasPrefix("encoder.")
            || key.hasPrefix("post_layernorm.") || key.hasPrefix("head.")
    }
}

final class SigLIP2VisionModel: Module, BaseLanguageModel {
    let config: SigLIP2VisionConfiguration

    @ModuleInfo(key: "vision_model") var visionModel: SigLIP2VisionTransformer

    init(_ config: SigLIP2VisionConfiguration) {
        self.config = config
        self._visionModel.wrappedValue = SigLIP2VisionTransformer(config)
    }

    func encodeImages(_ images: [PreparedVisionImage]) -> MLXArray {
        visionModel(images)
    }

    func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        SigLIP2Sanitizer.sanitize(weights, metadata: [:], visionOnly: true)
    }

    func sanitize(weights: [String: MLXArray], metadata: [String: String]) -> [String: MLXArray] {
        SigLIP2Sanitizer.sanitize(weights, metadata: metadata, visionOnly: true)
    }
}

final class SigLIP2Model: Module, BaseLanguageModel {
    let visionConfig: SigLIP2VisionConfiguration
    let textConfig: SigLIP2TextConfiguration

    @ModuleInfo(key: "vision_model") var visionModel: SigLIP2VisionTransformer
    @ModuleInfo(key: "text_model") var textModel: SigLIP2TextTransformer
    @ParameterInfo(key: "logit_scale") var logitScale: MLXArray
    @ParameterInfo(key: "logit_bias") var logitBias: MLXArray

    init(vision: SigLIP2VisionConfiguration, text: SigLIP2TextConfiguration) {
        self.visionConfig = vision
        self.textConfig = text
        self._visionModel.wrappedValue = SigLIP2VisionTransformer(vision)
        self._textModel.wrappedValue = SigLIP2TextTransformer(text)
        self._logitScale.wrappedValue = zeros([1])
        self._logitBias.wrappedValue = zeros([1])
    }

    func encodeImages(_ images: [PreparedVisionImage]) -> MLXArray {
        visionModel(images)
    }

    func encodeText(inputIds: MLXArray, attentionMask: MLXArray?) -> MLXArray {
        textModel(inputIds: inputIds, attentionMask: attentionMask)
    }

    func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        SigLIP2Sanitizer.sanitize(weights, metadata: [:], visionOnly: false)
    }

    func sanitize(weights: [String: MLXArray], metadata: [String: String]) -> [String: MLXArray] {
        SigLIP2Sanitizer.sanitize(weights, metadata: metadata, visionOnly: false)
    }

    static func scoreSimilarity(
        imageVectors: [[Float]],
        textVectors: [[Float]],
        logitScale: Float,
        logitBias: Float
    ) -> ImageTextSimilarity {
        var cosines: [[Float]] = []
        var logits: [[Float]] = []
        var probabilities: [[Float]] = []
        cosines.reserveCapacity(imageVectors.count)
        logits.reserveCapacity(imageVectors.count)
        probabilities.reserveCapacity(imageVectors.count)
        for imageVector in imageVectors {
            var rowCosines: [Float] = []
            var rowLogits: [Float] = []
            var rowProbs: [Float] = []
            rowCosines.reserveCapacity(textVectors.count)
            rowLogits.reserveCapacity(textVectors.count)
            rowProbs.reserveCapacity(textVectors.count)
            for textVector in textVectors {
                let cos = EmbeddingMath.cosineSimilarity(imageVector, textVector)
                let (logit, prob) = EmbeddingMath.calibratedSimilarity(
                    cosine: cos,
                    logitScale: logitScale,
                    logitBias: logitBias)
                rowCosines.append(cos)
                rowLogits.append(logit)
                rowProbs.append(prob)
            }
            cosines.append(rowCosines)
            logits.append(rowLogits)
            probabilities.append(rowProbs)
        }
        return ImageTextSimilarity(cosines: cosines, logits: logits, probabilities: probabilities)
    }
}
