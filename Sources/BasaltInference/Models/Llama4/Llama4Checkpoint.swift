import BasaltCore
import Foundation
import MLX

enum Llama4Checkpoint {
    private static let quantParts = ["weight", "scales", "biases", "bias", "global_scale"]

    static func sanitize(_ weights: [String: MLXArray], config: Llama4Configuration) -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        out.reserveCapacity(weights.count)
        let hasVision = config.visionConfig != nil
        for (rawKey, value) in weights {
            guard let key = canonicalizeKey(rawKey, hasVision: hasVision) else { continue }
            if config.tieWordEmbeddings && key.hasPrefix("lm_head.") { continue }
            out[key] = value
        }
        dequantizeFP8Blocks(&out, config: config)
        if let visionConfig = config.visionConfig {
            normalizeVisionWeights(&out, config: visionConfig)
        }
        for idx in 0 ..< config.numHiddenLayers where config.isMoELayer(idx) {
            canonicalizeExperts(&out, mlpPrefix: "model.layers.\(idx).mlp", config: config)
        }
        return out
    }

    private static func canonicalizeKey(_ rawKey: String, hasVision: Bool) -> String? {
        if rawKey.contains("rotary_emb.inv_freq") || rawKey.hasSuffix(".freqs_ci") || rawKey == "freqs_ci" {
            return nil
        }
        if isVisionOrProjectorKey(rawKey) {
            return hasVision ? canonicalizeVisionKey(rawKey) : nil
        }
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

    private static func isVisionOrProjectorKey(_ key: String) -> Bool {
        key.hasPrefix("vision_model.") || key.contains(".vision_model.")
            || key.hasPrefix("vision_tower.") || key.contains(".vision_tower.")
            || key.hasPrefix("multi_modal_projector.") || key.contains(".multi_modal_projector.")
    }

    private static func canonicalizeVisionKey(_ rawKey: String) -> String? {
        var key = rawKey
        for prefix in ["model.vision_model.", "model.vision_tower.", "model.multi_modal_projector."] where key.hasPrefix(prefix) {
            key = String(key.dropFirst("model.".count))
            break
        }
        if key.hasPrefix("vision_tower.") {
            key = "vision_model." + key.dropFirst("vision_tower.".count)
        }
        if key.hasPrefix("vision_model.encoder.layers.") {
            key = "vision_model.model.layers." + key.dropFirst("vision_model.encoder.layers.".count)
        } else if key.hasPrefix("vision_model.encoder.") {
            return nil
        }
        if key == "vision_model.positional_embedding" {
            return "vision_model.positional_embedding_vlm"
        }
        if key.hasPrefix("vision_model.patch_embedding."), !key.hasPrefix("vision_model.patch_embedding.linear.") {
            let suffix = key.dropFirst("vision_model.patch_embedding.".count)
            key = "vision_model.patch_embedding.linear.\(suffix)"
        }
        return key
            .replacingOccurrences(of: "vision_model.vision_adapter.fc1.", with: "vision_model.vision_adapter.mlp.fc1.")
            .replacingOccurrences(of: "vision_model.vision_adapter.fc2.", with: "vision_model.vision_adapter.mlp.fc2.")
            .replacingOccurrences(of: "multi_modal_projector.linear.", with: "multi_modal_projector.linear_1.")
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
                    let (gate, up) = DeepseekV4Checkpoint.splitGateUp(arr, part: part)
                    out["\(switchPrefix).gate_proj.\(part)"] = gate
                    out["\(switchPrefix).up_proj.\(part)"] = up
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

extension Llama4Checkpoint {
    static func dequantizeFP8Blocks(_ out: inout [String: MLXArray], config: Llama4Configuration) {
        let defaultBlock = config.quantization?.resolvedBlockSize ?? (128, 128)
        let targetDType = preferredFloatDType(in: out)
        for scaleKey in Array(out.keys) where scaleKey.hasSuffix("_scale_inv") {
            guard let scaleInv = out.removeValue(forKey: scaleKey) else { continue }
            guard let weightKey = fp8WeightKey(forScaleKey: scaleKey, in: out),
                  let weight = out[weightKey] else {
                continue
            }
            let blockSize = resolvedFP8BlockSize(weight: weight, scaleInv: scaleInv, defaultBlock: defaultBlock)
            guard let decoded = try? UniversalSourceReader.dequantizeHFMXFP8(
                weight, scaleInv: scaleInv, blockSize: blockSize, dtype: targetDType
            ) else {
                continue
            }
            out[weightKey] = decoded
        }
    }

    private static func fp8WeightKey(forScaleKey scaleKey: String, in out: [String: MLXArray]) -> String? {
        if scaleKey.hasSuffix(".weight_scale_inv") {
            let stem = String(scaleKey.dropLast(".weight_scale_inv".count))
            return out["\(stem).weight"] != nil ? "\(stem).weight" : (out[stem] != nil ? stem : nil)
        }
        let stem = String(scaleKey.dropLast("_scale_inv".count))
        return out[stem] != nil ? stem : (out["\(stem).weight"] != nil ? "\(stem).weight" : nil)
    }

    private static func resolvedFP8BlockSize(
        weight: MLXArray, scaleInv: MLXArray, defaultBlock: (Int, Int)
    ) -> (Int, Int) {
        guard weight.ndim >= 2, scaleInv.ndim >= 2 else { return defaultBlock }
        let (m, n) = (weight.dim(-2), weight.dim(-1))
        let (sm, sn) = (scaleInv.dim(-2), scaleInv.dim(-1))
        if sm * defaultBlock.0 >= m && sn * defaultBlock.1 >= n { return defaultBlock }
        let br = sm == 1 ? m : max(1, (m + sm - 1) / sm)
        let bc = sn == 1 ? n : max(1, (n + sn - 1) / sn)
        return (br, bc)
    }

    private static func preferredFloatDType(in weights: [String: MLXArray]) -> DType {
        if let embed = weights["model.embed_tokens.weight"], embed.dtype.isFloatingPoint {
            return embed.dtype
        }
        for key in weights.keys.sorted() where !key.hasSuffix("_scale_inv") {
            if let value = weights[key], value.dtype.isFloatingPoint { return value.dtype }
        }
        return .bfloat16
    }

    static func normalizeVisionWeights(_ out: inout [String: MLXArray], config: Llama4VisionConfig) {
        let patchKey = "vision_model.patch_embedding.linear.weight"
        if let w = out[patchKey], w.ndim == 4 {
            if w.dim(1) == config.numChannels, w.dim(2) == config.patchSize, w.dim(3) == config.patchSize {
                out[patchKey] = w.reshaped(w.dim(0), -1)
            } else if w.dim(3) == config.numChannels, w.dim(1) == config.patchSize, w.dim(2) == config.patchSize {
                out[patchKey] = w.transposed(0, 3, 1, 2).reshaped(w.dim(0), -1)
            }
        }
        if let cls = out["vision_model.class_embedding"], cls.ndim > 1, cls.size == config.hiddenSize {
            out["vision_model.class_embedding"] = cls.reshaped(config.hiddenSize)
        }
        if let pos = out["vision_model.positional_embedding_vlm"], pos.ndim == 3, pos.dim(0) == 1 {
            out["vision_model.positional_embedding_vlm"] = pos.squeezed(axis: 0)
        }
    }
}
