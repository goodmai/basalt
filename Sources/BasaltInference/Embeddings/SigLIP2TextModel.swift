import Foundation
import MLX
import MLXNN
import MLXLMCommon

enum SigLIP2TextSanitizer {
    static func sanitize(_ weights: [String: MLXArray]) -> [String: MLXArray] {
        let hasTextPrefix = weights.keys.contains(where: { $0.hasPrefix("text_model.") })
        var result: [String: MLXArray] = [:]
        result.reserveCapacity(weights.count)
        for rawKey in weights.keys.sorted() {
            guard let rawValue = weights[rawKey],
                  let key = resolvedKey(rawKey, hasTextPrefix: hasTextPrefix) else {
                continue
            }
            if result[key] != nil {
                result["__collision__.\(rawKey)"] = rawValue
            } else {
                result[key] = rawValue
            }
        }
        return result
    }

    private static func resolvedKey(_ rawKey: String, hasTextPrefix: Bool) -> String? {
        var key = rawKey
        if key.hasPrefix("vision_model.") || key == "logit_scale" || key == "logit_bias" {
            return nil
        }
        if !hasTextPrefix && isUnprefixedTextKey(key) {
            key = "text_model." + key
        }
        return key.hasSuffix(".position_ids") ? nil : key
    }

    private static func isUnprefixedTextKey(_ key: String) -> Bool {
        key.hasPrefix("embeddings.") || key.hasPrefix("encoder.")
            || key.hasPrefix("final_layer_norm.") || key.hasPrefix("head.")
    }
}

final class SigLIP2TextModel: Module, BaseLanguageModel {
    let config: SigLIP2TextConfiguration

    @ModuleInfo(key: "text_model") var textModel: SigLIP2TextTransformer

    init(_ config: SigLIP2TextConfiguration) {
        self.config = config
        self._textModel.wrappedValue = SigLIP2TextTransformer(config)
    }

    func encodeText(inputIds: MLXArray, attentionMask: MLXArray?) -> MLXArray {
        textModel(inputIds: inputIds, attentionMask: attentionMask)
    }

    func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        SigLIP2TextSanitizer.sanitize(weights)
    }

    func sanitize(weights: [String: MLXArray], metadata: [String: String]) -> [String: MLXArray] {
        SigLIP2TextSanitizer.sanitize(weights)
    }
}
