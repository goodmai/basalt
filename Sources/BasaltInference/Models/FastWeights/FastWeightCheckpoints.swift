import BasaltCore
import Foundation
import MLX
import MLXNN

enum TitansCheckpoint {
    private static let infixReplacements: [(String, String)] = [
        ("model.embeddings.", "model.embed_tokens."),
        (".neural_memory.", ".memory."),
        (".attn_norm.", ".input_layernorm."),
        (".norm_1.", ".input_layernorm."),
        (".mlp_norm.", ".post_attention_layernorm."),
        (".norm_2.", ".post_attention_layernorm."),
        (".attn.", ".self_attn."),
    ]

    private static let suffixReplacements: [(String, String)] = [
        (".memory.W1", ".memory.w1_init"),
        (".memory.b1", ".memory.b1_init"),
        (".memory.W2", ".memory.w2_init"),
        (".memory.b2", ".memory.b2_init"),
        (".q_conv.weight", ".q_conv.conv.weight"),
        (".q_conv.bias", ".q_conv.conv.bias"),
        (".k_conv.weight", ".k_conv.conv.weight"),
        (".k_conv.bias", ".k_conv.conv.bias"),
        (".v_conv.weight", ".v_conv.conv.weight"),
        (".v_conv.bias", ".v_conv.conv.bias"),
    ]

    static func canonicalKeyForPreflight(_ rawKey: String, config: TitansConfiguration) -> String? {
        var key = rawKey
        for (from, to) in infixReplacements where key.contains(from) {
            key = key.replacingOccurrences(of: from, with: to)
        }
        for (from, to) in suffixReplacements where key.hasSuffix(from) {
            key = String(key.dropLast(from.count)) + to
            break
        }
        return shouldDrop(key, config: config) ? nil : key
    }

    static func sanitize(_ weights: [String: MLXArray], config: TitansConfiguration) -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        out.reserveCapacity(weights.count)
        for (rawKey, value) in weights {
            guard let key = canonicalKeyForPreflight(rawKey, config: config) else { continue }
            out[key] = normalizeTensor(value, key: key, config: config)
        }
        return out
    }

    private static let convSubstrings = [".q_conv.", ".k_conv.", ".v_conv."]
    private static let depth2Suffixes = [".w2_init", ".b2_init"]

    private static func shouldDrop(_ key: String, config: TitansConfiguration) -> Bool {
        if (config.tieWordEmbeddings && key.hasPrefix("lm_head.")) || key.contains("rotary_emb.inv_freq") {
            return true
        }
        if config.convKernel <= 1, convSubstrings.contains(where: key.contains) {
            return true
        }
        if config.memoryDepth == 1, depth2Suffixes.contains(where: key.hasSuffix) {
            return true
        }
        return shouldDropVariantKey(key, config: config) || isOutOfRangeLayer(key, limit: config.numHiddenLayers)
    }

    private static func shouldDropVariantKey(_ key: String, config: TitansConfiguration) -> Bool {
        if config.numPersistentTokens == 0 && key.hasSuffix(".persistent_tokens") { return true }
        if config.variant != .mac && key.contains(".mac_ctx_proj.") { return true }
        return config.variant != .mal && key.contains(".post_memory_layernorm.")
    }

    private static func normalizeTensor(_ value: MLXArray, key: String, config: TitansConfiguration) -> MLXArray {
        let h = config.numAttentionHeads
        let d = config.headDim
        let inner = config.memoryDepth == 1 ? d : config.memoryHiddenDim
        if key.hasSuffix("_conv.conv.weight") {
            return FastWeightMath.normalizeConvWeight(value, kernelSize: config.convKernel)
        }
        if key.hasSuffix(".persistent_tokens"), value.ndim == 2 {
            return value.reshaped(1, config.numPersistentTokens, config.hiddenSize)
        }
        if key.hasSuffix(".w1_init") { return value.reshaped(1, h, d, inner) }
        if key.hasSuffix(".b1_init") { return value.reshaped(1, h, 1, inner) }
        if key.hasSuffix(".w2_init") { return value.reshaped(1, h, inner, d) }
        if key.hasSuffix(".b2_init") { return value.reshaped(1, h, 1, d) }
        return value
    }

    static func isOutOfRangeLayer(_ key: String, limit: Int) -> Bool {
        let parts = key.split(separator: ".", maxSplits: 3)
        return parts.count >= 3 && parts[0] == "model" && parts[1] == "layers"
            && (Int(parts[2]).map { $0 >= limit } ?? false)
    }
}

enum LaCTCheckpoint {
    private static let infixReplacements: [(String, String)] = [
        ("model.embeddings.", "model.embed_tokens."),
        (".attn_norm.", ".input_layernorm."),
        (".fw_norm.", ".fw_layernorm."),
        (".mlp_norm.", ".post_attention_layernorm."),
        (".attn.lr_proj.", ".fast_weight.lr_proj."),
        (".attn.q_conv.", ".fast_weight.q_conv."),
        (".attn.k_conv.", ".fast_weight.k_conv."),
        (".attn.v_conv.", ".fast_weight.v_conv."),
        (".attn.q_proj.", ".self_attn.q_proj."),
        (".attn.k_proj.", ".self_attn.k_proj."),
        (".attn.v_proj.", ".self_attn.v_proj."),
        (".attn.o_proj.", ".self_attn.o_proj."),
    ]

    private static let suffixReplacements: [(String, String)] = [
        (".attn.w0", ".fast_weight.w1_init"),
        (".attn.w1", ".fast_weight.w2_init"),
        (".attn.w2", ".fast_weight.w3_init"),
        (".fast_weight.w0", ".fast_weight.w1_init"),
        (".fast_weight.w1", ".fast_weight.w2_init"),
        (".fast_weight.w2", ".fast_weight.w3_init"),
        (".q_conv.weight", ".q_conv.conv.weight"),
        (".q_conv.bias", ".q_conv.conv.bias"),
        (".k_conv.weight", ".k_conv.conv.weight"),
        (".k_conv.bias", ".k_conv.conv.bias"),
        (".v_conv.weight", ".v_conv.conv.weight"),
        (".v_conv.bias", ".v_conv.conv.bias"),
    ]

    private static let fusedSuffixes = [".attn.qkv.weight", ".attn.qkv.scales", ".attn.qkv.biases"]

    static func sanitize(_ weights: [String: MLXArray], config: LaCTConfiguration) -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        out.reserveCapacity(weights.count)
        for (rawKey, value) in weights {
            if config.tieWordEmbeddings && rawKey.hasPrefix("lm_head.") { continue }
            if rawKey.contains("rotary_emb.inv_freq") || rawKey.contains(".momentum_proj.") { continue }
            if TitansCheckpoint.isOutOfRangeLayer(rawKey, limit: config.numHiddenLayers) { continue }
            if let suffix = fusedSuffixes.first(where: { rawKey.hasSuffix($0) }) {
                splitFusedQKV(rawKey, suffix: suffix, value: value, config: config, into: &out)
                continue
            }
            var key = rawKey
            for (from, to) in infixReplacements where key.contains(from) {
                key = key.replacingOccurrences(of: from, with: to)
            }
            for (from, to) in suffixReplacements where key.hasSuffix(from) {
                key = String(key.dropLast(from.count)) + to
                break
            }
            guard !shouldDrop(key, config: config) else { continue }
            out[key] = normalizeTensor(value, key: key, config: config)
        }
        return out
    }

    private static func shouldDrop(_ key: String, config: LaCTConfiguration) -> Bool {
        if config.convKernel <= 1 && (key.contains(".q_conv.") || key.contains(".k_conv.") || key.contains(".v_conv.")) { return true }
        if config.memoryMode == .linear && (key.contains(".lr_proj.") || key.hasSuffix(".w2_init") || key.hasSuffix(".w3_init")) { return true }
        return TitansCheckpoint.isOutOfRangeLayer(key, limit: config.numHiddenLayers)
    }

    private static func splitFusedQKV(
        _ rawKey: String,
        suffix: String,
        value: MLXArray,
        config: LaCTConfiguration,
        into out: inout [String: MLXArray]
    ) {
        let leaf = String(suffix.dropFirst(".attn.qkv.".count))
        let prefix = String(rawKey.dropLast(suffix.count)) + ".self_attn."
        let qDim = config.hiddenSize
        let kvDim = config.numKeyValueHeads * config.headDim
        guard value.ndim == 2, value.dim(0) == qDim + 2 * kvDim else {
            out[rawKey] = value
            return
        }
        out[prefix + "q_proj." + leaf] = value[0 ..< qDim, 0...]
        out[prefix + "k_proj." + leaf] = value[qDim ..< (qDim + kvDim), 0...]
        out[prefix + "v_proj." + leaf] = value[(qDim + kvDim)..., 0...]
    }

    private static func normalizeTensor(_ value: MLXArray, key: String, config: LaCTConfiguration) -> MLXArray {
        let h = config.numFastWeightHeads
        let d = config.fastWeightHeadDim
        let m = config.fastWeightHiddenDim
        if key.hasSuffix("_conv.conv.weight") {
            return FastWeightMath.normalizeConvWeight(value, kernelSize: config.convKernel)
        }
        if key.hasSuffix(".w1_init") {
            return config.memoryMode == .linear ? value.reshaped(1, h, d, d) : value.reshaped(1, h, m, d)
        }
        if key.hasSuffix(".w2_init") { return value.reshaped(1, h, d, m) }
        if key.hasSuffix(".w3_init") { return value.reshaped(1, h, m, d) }
        return value
    }
}
