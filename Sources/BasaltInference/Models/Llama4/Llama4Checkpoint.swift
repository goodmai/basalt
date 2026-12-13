import BasaltCore
import Foundation
import MLX

enum Llama4Checkpoint {
    private static let quantParts = ["weight", "scales", "biases", "bias", "global_scale"]

    static func sanitize(_ weights: [String: MLXArray], config: Llama4Configuration) -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        out.reserveCapacity(weights.count)
        for (rawKey, value) in weights {
            if rawKey.contains("rotary_emb.inv_freq")
                || rawKey.hasPrefix("vision_model.") || rawKey.contains(".vision_model.")
                || rawKey.hasPrefix("multi_modal_projector.") || rawKey.contains(".multi_modal_projector.") {
                continue
            }
            let key = canonicalizeKey(rawKey)
            if config.tieWordEmbeddings && key.hasPrefix("lm_head.") { continue }
            out[key] = value
        }
        for idx in 0 ..< config.numHiddenLayers where config.isMoELayer(idx) {
            canonicalizeExperts(&out, mlpPrefix: "model.layers.\(idx).mlp", config: config)
        }
        return out
    }

    private static func canonicalizeKey(_ rawKey: String) -> String {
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
        return key
            .replacingOccurrences(of: ".feed_forward.router.", with: ".mlp.gate.")
            .replacingOccurrences(of: ".feed_forward.shared_expert.", with: ".mlp.shared_experts.")
            .replacingOccurrences(of: ".feed_forward.", with: ".mlp.")
    }

    private static func canonicalizeExperts(_ out: inout [String: MLXArray], mlpPrefix: String, config: Llama4Configuration) {
        let experts = "\(mlpPrefix).experts"
        let sw = "\(mlpPrefix).switch_mlp"
        splitFusedExperts(&out, expertsPrefix: experts, switchPrefix: sw, config: config)
        stackUnfusedExperts(&out, expertsPrefix: experts, switchPrefix: sw, count: config.numLocalExperts)
    }

    private static func splitFusedExperts(
        _ out: inout [String: MLXArray], expertsPrefix: String, switchPrefix: String, config: Llama4Configuration
    ) {
        for key in ["gate_up_proj", "down_proj"] {
            for part in quantParts {
                let rawKey = part == "weight"
                    ? (out["\(expertsPrefix).\(key)"] != nil ? "\(expertsPrefix).\(key)" : "\(expertsPrefix).\(key).weight")
                    : "\(expertsPrefix).\(key).\(part)"
                guard var arr = out.removeValue(forKey: rawKey) else { continue }
                if key == "down_proj" {
                    if part == "weight", arr.ndim == 3, arr.dim(1) == config.intermediateSize, arr.dim(2) == config.hiddenSize {
                        arr = arr.swappedAxes(-1, -2)
                    }
                    out["\(switchPrefix).down_proj.\(part)"] = arr
                } else {
                    if part == "weight", arr.ndim == 3, arr.dim(1) == config.hiddenSize, arr.dim(2) == config.intermediateSize * 2 {
                        arr = arr.swappedAxes(-1, -2)
                    }
                    let mid = arr.dim(-2) / 2
                    out["\(switchPrefix).gate_proj.\(part)"] = arr[.ellipsis, ..<mid, 0...]
                    out["\(switchPrefix).up_proj.\(part)"] = arr[.ellipsis, mid..., 0...]
                }
            }
        }
    }

    private static func stackUnfusedExperts(
        _ out: inout [String: MLXArray], expertsPrefix: String, switchPrefix: String, count: Int
    ) {
        for (raw, target) in [("gate_proj", "gate_proj"), ("up_proj", "up_proj"), ("down_proj", "down_proj"), ("w1", "gate_proj"), ("w3", "up_proj"), ("w2", "down_proj")] {
            for part in quantParts {
                if let stacked = out.removeValue(forKey: "\(expertsPrefix).\(raw).\(part)") {
                    out["\(switchPrefix).\(target).\(part)"] = stacked
                } else if count > 0, out["\(expertsPrefix).0.\(raw).\(part)"] != nil {
                    let keys = (0 ..< count).map { "\(expertsPrefix).\($0).\(raw).\(part)" }
                    if keys.allSatisfy({ out[$0] != nil }) {
                        out["\(switchPrefix).\(target).\(part)"] = MLX.stacked(keys.compactMap { out.removeValue(forKey: $0) })
                    }
                }
            }
        }
    }
}
