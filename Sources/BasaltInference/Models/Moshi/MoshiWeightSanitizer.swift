import Foundation
import MLX
import MLXNN
import BasaltCore

enum MoshiWeightSanitizer {
    static func sanitize(
        _ weights: [String: MLXArray],
        config: MoshiConfiguration,
        model: MoshiModel
    ) -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        out.reserveCapacity(weights.count)
        for (rawKey, value) in weights {
            if rawKey.hasPrefix("mimi.") { continue }
            if config.tieWordEmbeddings && rawKey == "text_linear.weight" { continue }
            let key = rawKey.hasPrefix("lm.") ? String(rawKey.dropFirst("lm.".count)) : rawKey
            if key.hasPrefix("transformer.layers.") {
                mapTemporalLayer(key, value: value, config: config, into: &out)
            } else if key.hasPrefix("depformer.layers.") {
                mapDepformerLayer(key, value: value, config: config, into: &out)
            } else {
                mapTopLevel(key, value: value, into: &out)
            }
        }
        FlintModel.quantizeModulesMatchingPackedWeights(in: model, weights: out)
        return out
    }

    private static func mapTopLevel(_ key: String, value: MLXArray, into out: inout [String: MLXArray]) {
        var target = key
        if target == "out_norm.alpha" { target = "out_norm.weight" }
        if target.hasPrefix("depformer_in.") || target.hasPrefix("depformer_emb.") || target.hasPrefix("linears.") || target.hasPrefix("depformer_text_emb.") {
            target = "depformer." + target
        }
        out[target] = value
    }

    private static func mapTemporalLayer(
        _ key: String,
        value: MLXArray,
        config: MoshiConfiguration,
        into out: inout [String: MLXArray]
    ) {
        let stripped = "transformer." + key.dropFirst("transformer.layers.".count)
        let parts = stripped.split(separator: ".", maxSplits: 2)
        guard parts.count == 3 else {
            out[stripped] = value
            return
        }
        let prefix = "\(parts[0]).\(parts[1])."
        let tail = String(parts[2])
        if tail == "self_attn.in_proj_weight" {
            splitQKV(
                value,
                prefix: prefix + "self_attn.",
                qWidth: config.numAttentionHeads * config.headDim,
                kvWidth: config.numKeyValueHeads * config.headDim,
                into: &out
            )
        } else if tail == "gating.linear_in.weight" {
            splitGateUp(value, prefix: prefix + "mlp.", into: &out)
        } else {
            out[prefix + normalizeLayerTail(tail)] = value
        }
    }

    private static func mapDepformerLayer(
        _ key: String,
        value: MLXArray,
        config: MoshiConfiguration,
        into out: inout [String: MLXArray]
    ) {
        let rest = String(key.dropFirst("depformer.layers.".count))
        let parts = rest.split(separator: ".", maxSplits: 1)
        guard parts.count == 2 else {
            out[key] = value
            return
        }
        let layerPrefix = "depformer.layers.\(parts[0])."
        let tail = String(parts[1])
        if tail.hasPrefix("steps.") {
            out[key] = value
            return
        }
        let dep = config.depformer
        if tail == "self_attn.in_proj_weight" {
            splitDepformerInProj(
                value,
                layerPrefix: layerPrefix,
                config: config,
                into: &out
            )
            return
        }
        if tail == "self_attn.out_proj.weight" {
            splitOrPlacePerStep(value, layerPrefix: layerPrefix, suffix: "self_attn.o_proj.weight", depQ: config.numAgentCodebooks, weightsPerStep: dep.weightsPerStep, into: &out)
            return
        }
        mapDepformerSubkey(tail, value: value, layerPrefix: layerPrefix, config: config, into: &out)
    }

    private static func mapDepformerSubkey(
        _ tail: String,
        value: MLXArray,
        layerPrefix: String,
        config: MoshiConfiguration,
        into out: inout [String: MLXArray]
    ) {
        if tail.hasPrefix("gating.") {
            let sub = String(tail.dropFirst("gating.".count))
            let comps = sub.split(separator: ".", maxSplits: 1)
            if comps.count == 2, let step = Int(comps[0]) {
                let gatingTail = String(comps[1])
                if gatingTail == "linear_in.weight" {
                    splitGateUp(value, prefix: "\(layerPrefix)steps.\(step).mlp.", into: &out)
                } else if gatingTail == "linear_out.weight" {
                    out["\(layerPrefix)steps.\(step).mlp.down_proj.weight"] = value
                } else {
                    out["\(layerPrefix)steps.\(step).mlp.\(gatingTail)"] = value
                }
                return
            }
            if sub == "linear_in.weight" {
                splitGateUp(value, prefix: "\(layerPrefix)steps.0.mlp.", into: &out)
                return
            }
            out["\(layerPrefix)steps.0.\(normalizeLayerTail(tail))"] = value
            return
        }
        out["\(layerPrefix)steps.0.\(normalizeLayerTail(tail))"] = value
    }

    private static func splitDepformerInProj(
        _ tensor: MLXArray,
        layerPrefix: String,
        config: MoshiConfiguration,
        into out: inout [String: MLXArray]
    ) {
        let dep = config.depformer
        let qWidth = dep.numAttentionHeads * dep.headDim
        let kvWidth = dep.numKeyValueHeads * dep.headDim
        let depQ = config.numAgentCodebooks
        let singleWidth = qWidth + 2 * kvWidth
        if dep.weightsPerStep && tensor.dim(0) == depQ * singleWidth {
            for s in 0 ..< depQ {
                let slice = tensor[(s * singleWidth) ..< ((s + 1) * singleWidth)]
                splitQKV(slice, prefix: "\(layerPrefix)steps.\(s).self_attn.", qWidth: qWidth, kvWidth: kvWidth, into: &out)
            }
            return
        }
        splitQKV(tensor, prefix: "\(layerPrefix)steps.0.self_attn.", qWidth: qWidth, kvWidth: kvWidth, into: &out)
    }

    private static func splitOrPlacePerStep(
        _ tensor: MLXArray,
        layerPrefix: String,
        suffix: String,
        depQ: Int,
        weightsPerStep: Bool,
        into out: inout [String: MLXArray]
    ) {
        if weightsPerStep && tensor.ndim == 2 && tensor.dim(0).isMultiple(of: depQ) {
            let chunk = tensor.dim(0) / depQ
            if chunk == tensor.dim(1) {
                for s in 0 ..< depQ {
                    out["\(layerPrefix)steps.\(s).\(suffix)"] = tensor[(s * chunk) ..< ((s + 1) * chunk)]
                }
                return
            }
        }
        out["\(layerPrefix)steps.0.\(suffix)"] = tensor
    }

    private static func splitQKV(
        _ tensor: MLXArray,
        prefix: String,
        qWidth: Int,
        kvWidth: Int,
        into out: inout [String: MLXArray]
    ) {
        guard tensor.dim(0) >= qWidth + 2 * kvWidth else { return }
        out[prefix + "q_proj.weight"] = tensor[0 ..< qWidth]
        out[prefix + "k_proj.weight"] = tensor[qWidth ..< (qWidth + kvWidth)]
        out[prefix + "v_proj.weight"] = tensor[(qWidth + kvWidth) ..< (qWidth + 2 * kvWidth)]
    }

    private static func splitGateUp(_ tensor: MLXArray, prefix: String, into out: inout [String: MLXArray]) {
        let half = tensor.dim(0) / 2
        out[prefix + "gate_proj.weight"] = tensor[0 ..< half]
        out[prefix + "up_proj.weight"] = tensor[half...]
    }

    private static func normalizeLayerTail(_ tail: String) -> String {
        tail.replacingOccurrences(of: "self_attn.out_proj.", with: "self_attn.o_proj.")
            .replacingOccurrences(of: "gating.linear_out.", with: "mlp.down_proj.")
            .replacingOccurrences(of: "norm1.alpha", with: "input_layernorm.weight")
            .replacingOccurrences(of: "norm1.weight", with: "input_layernorm.weight")
            .replacingOccurrences(of: "norm2.alpha", with: "post_attention_layernorm.weight")
            .replacingOccurrences(of: "norm2.weight", with: "post_attention_layernorm.weight")
    }
}
