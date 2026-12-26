import BasaltCore
import Foundation
import MLX

enum LLaDA2MoECheckpoint {
    private static let quantParts = ["weight", "scales", "biases", "bias", "global_scale"]
    private static let keyAliases: [(String, String)] = [
        ("model.word_embeddings.", "model.embed_tokens."),
        (".attention.", ".self_attn."),
        (".self_attn.dense.", ".self_attn.o_proj."),
        (".self_attn.query_layernorm.", ".self_attn.q_norm."),
        (".self_attn.key_layernorm.", ".self_attn.k_norm."),
        (".post_layernorm.", ".post_attention_layernorm."),
        (".mlp.shared_expert.", ".mlp.shared_experts."),
        (".mlp.gate.expert_bias", ".mlp.expert_bias"),
        (".mlp.gate.e_score_correction_bias", ".mlp.expert_bias"),
    ]

    static func canonicalKey(for rawKey: String) -> String {
        var key = rawKey
        for (from, to) in keyAliases where key.contains(from) {
            key = key.replacingOccurrences(of: from, with: to)
        }
        return key
    }

    static func destinationKeys(for rawKey: String, config: LLaDA2MoEConfiguration) -> [String] {
        guard !shouldDrop(rawKey, config: config) else { return [] }
        let mapped = canonicalKey(for: rawKey)
        for part in quantParts {
            let suffix = ".self_attn.query_key_value.\(part)"
            if mapped.hasSuffix(suffix) {
                let prefix = String(mapped.dropLast("query_key_value.\(part)".count))
                return ["\(prefix)q_proj.\(part)", "\(prefix)k_proj.\(part)", "\(prefix)v_proj.\(part)"]
            }
        }
        return [mapped]
    }

    static func detectCanonicalCollisions(
        in keys: some Collection<String>,
        config: LLaDA2MoEConfiguration
    ) -> [String] {
        var counts: [String: Int] = [:]
        for rawKey in keys.sorted() {
            for dest in destinationKeys(for: rawKey, config: config) {
                counts[dest, default: 0] += 1
            }
        }
        return counts.filter { $0.value > 1 }.map(\.key).sorted()
    }

    static func validateNoAliasCollisions(
        in keys: some Collection<String>,
        config: LLaDA2MoEConfiguration
    ) throws(BasaltError) {
        let collisions = detectCanonicalCollisions(in: keys, config: config)
        guard collisions.isEmpty else {
            let preview = collisions.prefix(4).joined(separator: ", ")
            throw .modelConfigurationInvalid(
                path: "llada2_moe",
                reason: "Conflicting canonical weight keys in checkpoint: \(preview)"
            )
        }
    }

    static func sanitize(_ weights: [String: MLXArray], config: LLaDA2MoEConfiguration) -> [String: MLXArray] {
        let collisions = Set(detectCanonicalCollisions(in: weights.keys, config: config))
        var out: [String: MLXArray] = [:]
        out.reserveCapacity(weights.count)
        for rawKey in weights.keys.sorted() {
            guard let value = weights[rawKey], !shouldDrop(rawKey, config: config) else { continue }
            let mapped = canonicalKey(for: rawKey)
            let dests = destinationKeys(for: rawKey, config: config)
            if dests.contains(where: { collisions.contains($0) }) {
                out["__llada2_alias_collision__.\(rawKey)"] = value
                continue
            }
            out[mapped] = value
        }
        for idx in 0 ..< config.numHiddenLayers {
            splitFusedQKV(&out, layerPrefix: "model.layers.\(idx).self_attn", config: config)
            if config.isMoELayer(idx) {
                stackLayerExperts(&out, mlpPrefix: "model.layers.\(idx).mlp", numExperts: config.numExperts)
            }
        }
        return out
    }

    private static func shouldDrop(_ key: String, config: LLaDA2MoEConfiguration) -> Bool {
        if config.tieWordEmbeddings && key.hasPrefix("lm_head.") { return true }
        if key.contains("rotary_emb.inv_freq") { return true }
        let parts = key.split(separator: ".", maxSplits: 3)
        return parts.count >= 3 && parts[0] == "model" && parts[1] == "layers"
            && (Int(parts[2]).map { $0 >= config.numHiddenLayers } ?? false)
    }

    private static func splitFusedQKV(_ out: inout [String: MLXArray], layerPrefix: String, config: LLaDA2MoEConfiguration) {
        let qDim = config.numAttentionHeads * config.headDim
        let kvDim = config.numKeyValueHeads * config.headDim
        for part in quantParts {
            guard let fused = out.removeValue(forKey: "\(layerPrefix).query_key_value.\(part)") else { continue }
            if part == "global_scale" && fused.size == 1 {
                out["\(layerPrefix).q_proj.\(part)"] = stopGradient(fused)
                out["\(layerPrefix).k_proj.\(part)"] = stopGradient(fused)
                out["\(layerPrefix).v_proj.\(part)"] = stopGradient(fused)
                continue
            }
            guard fused.ndim >= 1, fused.dim(0) == qDim + 2 * kvDim else {
                out["\(layerPrefix).query_key_value.\(part)"] = fused
                continue
            }
            out["\(layerPrefix).q_proj.\(part)"] = fused[0 ..< qDim]
            out["\(layerPrefix).k_proj.\(part)"] = fused[qDim ..< (qDim + kvDim)]
            out["\(layerPrefix).v_proj.\(part)"] = fused[(qDim + kvDim)...]
        }
    }

    private static func stackLayerExperts(_ out: inout [String: MLXArray], mlpPrefix: String, numExperts: Int) {
        let (experts, sw) = ("\(mlpPrefix).experts", "\(mlpPrefix).switch_mlp")
        for part in quantParts {
            if let gateUp = out.removeValue(forKey: "\(experts).gate_up_proj.\(part)") {
                let (g, u) = DeepseekV4Checkpoint.splitGateUp(gateUp, part: part)
                out["\(sw).gate_proj.\(part)"] = g
                out["\(sw).up_proj.\(part)"] = u
            }
            if let down = out.removeValue(forKey: "\(experts).down_proj.\(part)") {
                out["\(sw).down_proj.\(part)"] = down
            }
        }
        for proj in ["gate_proj", "up_proj", "down_proj"] {
            for part in quantParts {
                if let alreadyStacked = out.removeValue(forKey: "\(experts).\(proj).\(part)") {
                    out["\(sw).\(proj).\(part)"] = alreadyStacked
                    continue
                }
                guard numExperts > 0, out["\(experts).0.\(proj).\(part)"] != nil else { continue }
                let keys = (0 ..< numExperts).map { "\(experts).\($0).\(proj).\(part)" }
                if keys.allSatisfy({ out[$0] != nil }) {
                    out["\(sw).\(proj).\(part)"] = MLX.stacked(keys.compactMap { out.removeValue(forKey: $0) })
                }
            }
        }
    }
}
