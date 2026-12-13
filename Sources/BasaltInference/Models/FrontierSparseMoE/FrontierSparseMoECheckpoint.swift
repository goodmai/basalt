import BasaltCore
import Foundation
import MLX

enum FrontierSparseMoECheckpoint {
    private static let quantParts = ["weight", "scales", "biases", "bias", "global_scale"]

    static func sanitize(_ weights: [String: MLXArray], config: FrontierSparseMoEConfiguration) -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        out.reserveCapacity(weights.count)
        for (rawKey, value) in weights {
            if rawKey.contains("rotary_emb.inv_freq") || isIgnoredLayer(rawKey, numLayers: config.numHiddenLayers) { continue }
            var key = rawKey
            if key.hasPrefix("language_model.lm_head.") {
                key = "lm_head." + key.dropFirst("language_model.lm_head.".count)
            } else if key.hasPrefix("language_model.model.") {
                key = "model." + key.dropFirst("language_model.model.".count)
            } else if key.hasPrefix("language_model.") {
                key = "model." + key.dropFirst("language_model.".count)
            } else if !key.hasPrefix("model."), !key.hasPrefix("lm_head.") {
                key = "model." + key
            }
            key = key
                .replacingOccurrences(of: ".mlp.shared_expert.", with: ".mlp.shared_experts.")
                .replacingOccurrences(of: ".mlp.expert_bias", with: ".mlp.gate.e_score_correction_bias")
                .replacingOccurrences(of: ".self_attn.o_proj.", with: ".self_attn.dense.")
            if config.tieWordEmbeddings && key.hasPrefix("lm_head.") { continue }
            out[key] = value
        }
        dequantizeFP8(&out, blockSize: config.quantization?.resolvedBlockSize ?? (128, 128))
        for idx in 0 ..< config.numHiddenLayers where config.isMoELayer(idx) {
            canonicalizeExperts(&out, mlpPrefix: "model.layers.\(idx).mlp", count: config.nRoutedExperts)
        }
        return out
    }

    private static func isIgnoredLayer(_ key: String, numLayers: Int) -> Bool {
        let parts = key.split(separator: ".", maxSplits: 4)
        if let layersIdx = parts.firstIndex(of: "layers"), layersIdx + 1 < parts.count, let idx = Int(parts[layersIdx + 1]) {
            return idx >= numLayers
        }
        return false
    }

    private static func dequantizeFP8(_ out: inout [String: MLXArray], blockSize: (Int, Int)) {
        let dtype = out["model.embed_tokens.weight"]?.dtype ?? .bfloat16
        for scaleKey in Array(out.keys) where scaleKey.hasSuffix(".weight_scale_inv") {
            guard let scaleInv = out.removeValue(forKey: scaleKey) else { continue }
            let weightKey = String(scaleKey.dropLast(".weight_scale_inv".count)) + ".weight"
            if let weight = out[weightKey],
               let decoded = try? UniversalSourceReader.dequantizeHFMXFP8(weight, scaleInv: scaleInv, blockSize: blockSize, dtype: dtype) {
                out[weightKey] = decoded
            }
        }
    }

    private static func canonicalizeExperts(_ out: inout [String: MLXArray], mlpPrefix: String, count: Int) {
        let experts = "\(mlpPrefix).experts"
        let sw = "\(mlpPrefix).switch_mlp"
        for key in ["gate_up_proj", "down_proj"] {
            for part in quantParts {
                let rawKey = part == "weight"
                    ? (out["\(experts).\(key)"] != nil ? "\(experts).\(key)" : "\(experts).\(key).weight")
                    : "\(experts).\(key).\(part)"
                guard let arr = out.removeValue(forKey: rawKey) else { continue }
                if key == "down_proj" {
                    out["\(sw).down_proj.\(part)"] = arr
                } else {
                    let mid = arr.dim(-2) / 2
                    out["\(sw).gate_proj.\(part)"] = arr[.ellipsis, ..<mid, 0...]
                    out["\(sw).up_proj.\(part)"] = arr[.ellipsis, mid..., 0...]
                }
            }
        }
        for (raw, target) in [("gate_proj", "gate_proj"), ("up_proj", "up_proj"), ("down_proj", "down_proj"), ("w1", "gate_proj"), ("w3", "up_proj"), ("w2", "down_proj")] {
            for part in quantParts where out["\(experts).0.\(raw).\(part)"] != nil {
                let keys = (0 ..< count).map { "\(experts).\($0).\(raw).\(part)" }
                if keys.allSatisfy({ out[$0] != nil }) {
                    out["\(sw).\(target).\(part)"] = MLX.stacked(keys.compactMap { out.removeValue(forKey: $0) })
                }
            }
        }
    }
}
