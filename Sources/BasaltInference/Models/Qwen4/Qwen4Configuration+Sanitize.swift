import Foundation
import MLX

enum Qwen4Checkpoint {
    static func sanitizeText(_ weights: [String: MLXArray], config: Qwen4Configuration) -> [String: MLXArray] {
        var out = [String: MLXArray](minimumCapacity: weights.count)
        let inChannels = config.visionConfig?.inChannels ?? 3
        for (rawKey, value) in weights {
            if isIgnoredTextKey(rawKey, config: config) { continue }
            var key = remapTextKey(rawKey)
            if config.tieWordEmbeddings && key.hasPrefix("lm_head.") { continue }
            if key.hasPrefix("lm_head.") || key.hasPrefix("model.") {
                out[key] = normalizeTensor(value, forKey: key, kernelSize: config.linearConvKernelDim, visionChannels: inChannels)
            } else {
                key = "model." + key
                out[key] = normalizeTensor(value, forKey: key, kernelSize: config.linearConvKernelDim, visionChannels: inChannels)
            }
        }
        return out
    }

    static func sanitizeMultimodal(_ weights: [String: MLXArray], config: Qwen4Configuration) -> [String: MLXArray] {
        var out = [String: MLXArray](minimumCapacity: weights.count)
        let inChannels = config.visionConfig?.inChannels ?? 3
        for (rawKey, value) in weights {
            if isMTPOrRoPEKey(rawKey) { continue }
            let key = remapMultimodalKey(rawKey)
            if config.tieWordEmbeddings && key.hasPrefix("lm_head.") { continue }
            out[key] = normalizeTensor(value, forKey: key, kernelSize: config.linearConvKernelDim, visionChannels: inChannels)
        }
        return out
    }

    private static func isMTPOrRoPEKey(_ key: String) -> Bool {
        key.contains("rotary_emb.inv_freq")
            || key.hasPrefix("mtp.")
            || key.contains(".mtp.")
            || key.hasPrefix("mtp_")
            || key.contains(".mtp_")
    }

    private static func isIgnoredTextKey(_ key: String, config: Qwen4Configuration) -> Bool {
        if isMTPOrRoPEKey(key) { return true }
        if key.hasPrefix("model.visual.") || key.hasPrefix("visual.") { return true }
        if let idx = layerIndex(from: key), idx >= config.numHiddenLayers { return true }
        return false
    }

    private static func layerIndex(from key: String) -> Int? {
        let stripped = remapTextKey(key)
        let parts = stripped.split(separator: ".", maxSplits: 3)
        guard parts.count >= 3, parts[0] == "model", parts[1] == "layers" else { return nil }
        return Int(parts[2])
    }

    private static func remapTextKey(_ key: String) -> String {
        if key.hasPrefix("model.language_model.") {
            return "model." + key.dropFirst("model.language_model.".count)
        }
        if key.hasPrefix("language_model.model.") {
            return "model." + key.dropFirst("language_model.model.".count)
        }
        if key.hasPrefix("language_model.lm_head.") {
            return "lm_head." + key.dropFirst("language_model.lm_head.".count)
        }
        if key.hasPrefix("language_model.") {
            return "model." + key.dropFirst("language_model.".count)
        }
        return key
    }

    private static func remapMultimodalKey(_ key: String) -> String {
        if key.hasPrefix("model.visual.") || key.hasPrefix("model.language_model.") || key.hasPrefix("lm_head.") {
            return key
        }
        if key.hasPrefix("visual.") {
            return "model." + key
        }
        if key.hasPrefix("language_model.model.") {
            return "model.language_model." + key.dropFirst("language_model.model.".count)
        }
        if key.hasPrefix("language_model.lm_head.") {
            return "lm_head." + key.dropFirst("language_model.lm_head.".count)
        }
        if key.hasPrefix("language_model.") {
            return "model." + key
        }
        if key.hasPrefix("model.") {
            return "model.language_model." + key.dropFirst("model.".count)
        }
        return "model.language_model." + key
    }

    private static func normalizeTensor(
        _ value: MLXArray,
        forKey key: String,
        kernelSize: Int,
        visionChannels: Int
    ) -> MLXArray {
        if key.hasSuffix(".conv1d.weight"),
           value.ndim == 3, value.dim(1) == 1, value.dim(2) == kernelSize, kernelSize != 1 {
            return value.swappedAxes(1, 2)
        }
        if key.hasSuffix(".patch_embed.proj.weight"),
           value.ndim == 5, value.dim(1) == visionChannels, value.dim(4) != visionChannels {
            return value.transposed(0, 2, 3, 4, 1)
        }
        return value
    }
}
