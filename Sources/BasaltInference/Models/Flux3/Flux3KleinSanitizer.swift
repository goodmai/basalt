import BasaltCore
import Foundation
import MLX

package enum Flux3KleinSanitizer {
    package static func hasRealFlux3Keys<C: Collection>(_ keys: C) -> Bool where C.Element == String {
        keys.contains { key in
            let k = stripOuterPrefix(key)
            return k.hasPrefix("x_embedders.")
                || k.hasPrefix("emb_in.")
                || k.hasPrefix("mode_blocks.")
                || k.hasPrefix("content_mode_blocks.")
                || k.hasPrefix("txt_mode_blocks.")
                || k.hasPrefix("single_transformer_blocks.")
                || k.hasPrefix("early_stream_modulations.")
        }
    }

    package static func sanitizeTransformerWeights(
        _ weights: [String: MLXArray],
        config: Flux3KleinConfiguration
    ) -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        out.reserveCapacity(weights.count)
        for (rawKey, value) in weights {
            if isIgnoredNonTransformerKey(rawKey) { continue }
            let key = mapTransformerKey(rawKey)
            if !config.flowMap && key.hasPrefix("target_timestep_embedder.") {
                continue
            }
            if isOutOfRangeBlockKey(key, config: config) {
                continue
            }
            out[key] = value
        }
        return out
    }

    package static func mapQuantizationModulePath(_ rawPath: String) -> String {
        let mapped = mapTransformerKey(rawPath + ".weight")
        if mapped.hasSuffix(".weight") {
            return String(mapped.dropLast(".weight".count))
        }
        return mapped
    }

    package static func mapTransformerKey(_ rawKey: String) -> String {
        var key = stripOuterPrefix(rawKey)
        key = remapTopLevelPrefix(key)
        key = remapBlockPrefix(key)
        key = remapBlockLeaf(key)
        return key
    }

    package static func sanitizeTextEncoderKey(_ rawKey: String, maxLayers: Int = 32) -> String? {
        let prefix = "model.language_model."
        guard rawKey.hasPrefix(prefix) else { return nil }
        guard let tail = sanitizeQwen3TextKey(rawKey, maxLayers: maxLayers) else { return nil }
        return "model." + tail
    }

    package static func sanitizeQwen3TextKey(_ rawKey: String, maxLayers: Int = 36) -> String? {
        if rawKey.hasPrefix("visual.") || rawKey.hasPrefix("model.visual.") || rawKey.hasPrefix("lm_head.") {
            return nil
        }
        if rawKey.hasSuffix(".inv_freq") || rawKey.hasSuffix(".position_ids") {
            return nil
        }
        var tail = rawKey
        let prefixes = ["model.language_model.", "language_model.", "text_encoder.", "model."]
        var changed = true
        while changed {
            changed = false
            for prefix in prefixes where tail.hasPrefix(prefix) {
                tail = String(tail.dropFirst(prefix.count))
                changed = true
                break
            }
        }
        if tail.hasPrefix("lm_head.") { return nil }
        if tail.hasPrefix("layers.") {
            let parts = tail.split(separator: ".", maxSplits: 2)
            if parts.count >= 2, let idx = Int(parts[1]), idx >= maxLayers {
                return nil
            }
        }
        return tail
    }

    private static func stripOuterPrefix(_ raw: String) -> String {
        var key = raw
        let prefixes = ["transformer.", "model."]
        var changed = true
        while changed {
            changed = false
            for prefix in prefixes where key.hasPrefix(prefix) {
                key = String(key.dropFirst(prefix.count))
                changed = true
                break
            }
        }
        return key
    }

    private static func remapTopLevelPrefix(_ key: String) -> String {
        let rules: [(String, String)] = [
            ("emb_in.", "x_embedders."),
            ("txt_in.", "context_embedder."),
            ("time_in.in_layer.", "timestep_embedder.linear_1."),
            ("time_in.out_layer.", "timestep_embedder.linear_2."),
            ("ref_time_in.in_layer.", "target_timestep_embedder.linear_1."),
            ("ref_time_in.out_layer.", "target_timestep_embedder.linear_2."),
            ("final_layer.image.adaLN_modulation.1.", "norm_out.linear."),
            ("final_layer.image.linear.", "proj_out."),
        ]
        for (src, dst) in rules where key.hasPrefix(src) {
            return dst + key.dropFirst(src.count)
        }
        if key.hasPrefix("early_stream_modulations.") || key.hasPrefix("single_stream_modulations.") {
            return key.replacingOccurrences(of: ".lin.", with: ".linear.")
        }
        return key
    }

    private static func remapBlockPrefix(_ key: String) -> String {
        if key.hasPrefix("content_mode_blocks.") {
            return "mode_blocks." + key.dropFirst("content_mode_blocks.".count)
        }
        if key.hasPrefix("single_blocks.") {
            return "single_transformer_blocks." + key.dropFirst("single_blocks.".count)
        }
        return key
    }

    private static func remapBlockLeaf(_ key: String) -> String {
        let rules: [(String, String)] = [
            (".attn.to_out.0.", ".attn.to_out."),
            (".q_proj.", ".attn.to_q."),
            (".k_proj.", ".attn.to_k."),
            (".v_proj.", ".attn.to_v."),
            (".attn_out.", ".attn.to_out."),
            (".norm.query_norm.scale", ".attn.norm_q.weight"),
            (".norm.key_norm.scale", ".attn.norm_k.weight"),
            (".mlp_in.", ".ff.linear_in."),
            (".mlp_out.", ".ff.linear_out."),
        ]
        var current = key
        for (src, dst) in rules where current.contains(src) {
            current = current.replacingOccurrences(of: src, with: dst)
        }
        return current
    }

    private static func isIgnoredNonTransformerKey(_ rawKey: String) -> Bool {
        rawKey.hasSuffix(".inv_freq")
            || rawKey.hasSuffix(".position_ids")
            || rawKey.hasPrefix("vae.")
            || rawKey.hasPrefix("text_encoder.")
            || rawKey.hasPrefix("model.language_model.")
            || rawKey.hasPrefix("model.visual.")
            || rawKey == "initted"
            || rawKey == "step"
    }

    private static func isOutOfRangeBlockKey(_ key: String, config: Flux3KleinConfiguration) -> Bool {
        let parts = key.split(separator: ".")
        if parts.count >= 3, parts[0] == "mode_blocks", let idx = Int(parts[2]) {
            return idx < 0 || idx >= config.numLayers
        }
        if parts.count >= 2, parts[0] == "txt_mode_blocks", let idx = Int(parts[1]) {
            return idx < 0 || idx >= config.numLayers
        }
        if parts.count >= 2, parts[0] == "single_transformer_blocks", let idx = Int(parts[1]) {
            return idx < 0 || idx >= config.numSingleLayers
        }
        return false
    }
}
