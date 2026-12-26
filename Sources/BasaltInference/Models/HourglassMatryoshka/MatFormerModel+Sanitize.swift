import BasaltCore
import Foundation
import MLX

extension MatFormerModel {
    static func canonicalWeightKey(_ key: String) -> String {
        if key.hasPrefix("model.") || key.hasPrefix("lm_head.") {
            return key
        }
        if key.hasPrefix("embed_tokens.") || key.hasPrefix("norm.") {
            return "model." + key
        }
        if key.hasPrefix("layers.") {
            var rewritten = "model." + key
            for proj in ["q_proj.", "k_proj.", "v_proj.", "o_proj."] {
                if !rewritten.contains(".self_attn."), let range = rewritten.range(of: "." + proj) {
                    rewritten.replaceSubrange(range, with: ".self_attn." + proj)
                    return rewritten
                }
            }
            for proj in ["gate_proj.", "up_proj.", "down_proj."] {
                if !rewritten.contains(".mlp."), let range = rewritten.range(of: "." + proj) {
                    rewritten.replaceSubrange(range, with: ".mlp." + proj)
                    return rewritten
                }
            }
            return rewritten
        }
        return key
    }

    static func detectCanonicalCollisions(
        in keys: some Collection<String>,
        tieWordEmbeddings: Bool
    ) -> [String] {
        var counts: [String: Int] = [:]
        for rawKey in keys.sorted() {
            if tieWordEmbeddings && rawKey.hasPrefix("lm_head.") { continue }
            counts[canonicalWeightKey(rawKey), default: 0] += 1
        }
        return counts.filter { $0.value > 1 }.map(\.key).sorted()
    }

    static func validateNoAliasCollisions(
        in keys: some Collection<String>,
        tieWordEmbeddings: Bool
    ) throws(BasaltError) {
        let collisions = detectCanonicalCollisions(in: keys, tieWordEmbeddings: tieWordEmbeddings)
        guard collisions.isEmpty else {
            let preview = collisions.prefix(4).joined(separator: ", ")
            throw .modelConfigurationInvalid(
                path: "matformer",
                reason: "Conflicting canonical weight keys in checkpoint: \(preview)"
            )
        }
    }

    func sanitizeMatFormerWeights(_ weights: [String: MLXArray]) -> [String: MLXArray] {
        let collisions = Set(
            Self.detectCanonicalCollisions(in: weights.keys, tieWordEmbeddings: configuration.tieWordEmbeddings)
        )
        var mapped: [String: MLXArray] = [:]
        mapped.reserveCapacity(weights.count)
        for rawKey in weights.keys.sorted() {
            guard let tensor = weights[rawKey] else { continue }
            if configuration.tieWordEmbeddings, rawKey.hasPrefix("lm_head.") { continue }
            let canonical = Self.canonicalWeightKey(rawKey)
            if collisions.contains(canonical) {
                mapped["__matformer_alias_collision__.\(rawKey)"] = tensor
                continue
            }
            mapped[canonical] = tensor
        }
        guard collisions.isEmpty else { return mapped }
        FlintModel.quantizeModulesMatchingPackedWeights(in: self, weights: mapped)
        return mapped
    }
}
