import BasaltCore
import Foundation
import MLX

enum FrontierSparseMoECheckpoint {
    private static let quantParts = ["weight", "scales", "biases", "bias", "global_scale"]
    private static let expertAliases: [(raw: String, target: String)] = [
        ("gate_proj", "gate_proj"), ("up_proj", "up_proj"), ("down_proj", "down_proj"),
        ("w1", "gate_proj"), ("w3", "up_proj"), ("w2", "down_proj"),
    ]
    private static let fusedGateUpAliases = ["gate_up_proj", "w1_w3"]

    static func sanitize(_ weights: [String: MLXArray], config: FrontierSparseMoEConfiguration) -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        out.reserveCapacity(weights.count)
        for (rawKey, value) in weights {
            if isIgnoredRawKey(rawKey, numLayers: config.numHiddenLayers) { continue }
            let key = canonicalizeKey(rawKey, config: config)
            if shouldDropCanonical(key, config: config) { continue }
            out[key] = value
        }
        let moePrefixes = (0 ..< config.numHiddenLayers)
            .filter { config.isMoELayer($0) }
            .map { ("model.layers.\($0).mlp", config.nRoutedExperts) }
        dequantizeFP8(&out, blockSize: config.quantization?.resolvedBlockSize ?? (128, 128), moePrefixes: moePrefixes)
        for (mlpPrefix, count) in moePrefixes {
            canonicalizeExperts(&out, mlpPrefix: mlpPrefix, count: count)
            if config.routerExpertBias,
               out["\(mlpPrefix).gate.weight"] != nil,
               out["\(mlpPrefix).gate.e_score_correction_bias"] == nil {
                out["\(mlpPrefix).gate.e_score_correction_bias"] = MLXArray.zeros([count], dtype: .float32)
            }
        }
        return out
    }

    static func isIgnoredRawKey(_ key: String, numLayers: Int) -> Bool {
        if key.contains("rotary_emb.inv_freq")
            || key.hasPrefix("vision_tower.") || key.contains(".vision_tower.")
            || key.hasPrefix("visual.") || key.contains(".visual.") {
            return true
        }
        let parts = key.split(separator: ".", maxSplits: 5)
        if let layersIdx = parts.firstIndex(of: "layers"), layersIdx + 1 < parts.count, let idx = Int(parts[layersIdx + 1]) {
            return idx >= numLayers
        }
        return false
    }

    static func normalizeTopLevelPrefix(_ rawKey: String) -> String {
        let prefixes: [(String, String)] = [
            ("model.language_model.lm_head.", "lm_head."),
            ("language_model.lm_head.", "lm_head."),
            ("language_model.model.", "model."),
            ("model.language_model.", "model."),
            ("language_model.", "model."),
        ]
        var key = rawKey
        for (from, to) in prefixes where key.hasPrefix(from) {
            key = to + key.dropFirst(from.count)
            break
        }
        if !key.hasPrefix("model."), !key.hasPrefix("lm_head.") {
            key = "model." + key
        }
        if key.hasPrefix("model.word_embeddings.") {
            key = "model.embed_tokens." + key.dropFirst("model.word_embeddings.".count)
        }
        return key
    }
}

extension FrontierSparseMoECheckpoint {
    private static let attnHCPrefixes = [
        "hc_attn.", "hyper_conn.attn.", "hyper_conn.self_attn.", "hyper_conn.0.",
        "hyper_conn_attn.", "attn_hyper_conn.", "attn_hyper_connection.", "attn_hc.", "mhc_attn.", "ihc_attn.",
    ]
    private static let mlpHCPrefixes = [
        "hc_mlp.", "hyper_conn.mlp.", "hyper_conn.ffn.", "hyper_conn.feed_forward.", "hyper_conn.1.",
        "hyper_conn_mlp.", "mlp_hyper_conn.", "mlp_hyper_connection.", "mlp_hc.", "mhc_mlp.", "ihc_mlp.",
    ]

    private static func canonicalizeKey(_ rawKey: String, config: FrontierSparseMoEConfiguration) -> String {
        let normalized = normalizeTopLevelPrefix(rawKey)
        let parts = normalized.split(separator: ".", maxSplits: 3)
        guard parts.count == 4, parts[0] == "model", parts[1] == "layers", Int(parts[2]) != nil else {
            return normalized
        }
        let layerPrefix = "model.layers.\(parts[2])."
        var rest = String(parts[3])
        rest = canonicalizeAttentionAndIndexerRest(rest, config: config)
        rest = canonicalizeHyperConnectionRest(rest)
        rest = canonicalizeMLPRest(rest)
        return layerPrefix + rest
    }

    private static func canonicalizeAttentionAndIndexerRest(_ raw: String, config: FrontierSparseMoEConfiguration) -> String {
        var rest = replacePrefix(raw, from: ["indexer.", "sparse_indexer.", "dsa_indexer.", "lightning_indexer."], to: "self_attn.indexer.")
        rest = replacePrefix(
            rest,
            from: ["self_attn.sparse_indexer.", "self_attn.dsa_indexer.", "self_attn.lightning_indexer."],
            to: "self_attn.indexer."
        )
        rest = replacePrefix(rest, from: ["self_attn.indexer.q_proj."], to: "self_attn.indexer.wq_b.")
        rest = replacePrefix(rest, from: ["self_attn.indexer.k_proj."], to: "self_attn.indexer.wk.")
        rest = replacePrefix(rest, from: ["self_attn.indexer.w_proj."], to: "self_attn.indexer.weights_proj.")
        rest = replacePrefix(rest, from: ["self_attn.o_proj.", "self_attn.out_proj."], to: "self_attn.dense.")
        rest = replacePrefix(rest, from: ["self_attn.output_norm."], to: "self_attn.o_norm.")
        rest = replacePrefix(
            rest,
            from: ["self_attn.output_gate.", "self_attn.output_gate_proj.", "self_attn.o_gate_proj.", "self_attn.o_gate.", "self_attn.gate_proj."],
            to: "self_attn.g_proj."
        )
        let valueTarget = config.valueGate == "latent_gate" ? "self_attn.latent_gate_proj." : "self_attn.v_gate_proj."
        rest = replacePrefix(rest, from: ["self_attn.value_gate.", "self_attn.value_gate_proj."], to: valueTarget)
        rest = replacePrefix(rest, from: ["self_attn.latent_gate."], to: "self_attn.latent_gate_proj.")
        rest = replacePrefix(rest, from: ["self_attn.v_gate."], to: "self_attn.v_gate_proj.")
        return rest
    }

    private static func canonicalizeHyperConnectionRest(_ raw: String) -> String {
        for (prefixes, target) in [(attnHCPrefixes, "hc_attn."), (mlpHCPrefixes, "hc_mlp.")] {
            for prefix in prefixes where raw.hasPrefix(prefix) {
                let param = canonicalizeHCParam(String(raw.dropFirst(prefix.count)))
                return target + param
            }
        }
        return raw
    }

    private static func canonicalizeHCParam(_ param: String) -> String {
        switch param {
        case "phi", "phi.weight": "phi_weight"
        case "h_pre_alpha": "alpha_pre"
        case "h_post_alpha": "alpha_post"
        case "h_res_alpha": "alpha_res"
        case "h_pre_bias": "bias_pre"
        case "h_post_bias": "bias_post"
        case "h_res_bias": "bias_res"
        default: param
        }
    }

    private static func canonicalizeMLPRest(_ raw: String) -> String {
        var rest = replacePrefix(raw, from: ["feed_forward."], to: "mlp.")
        rest = replacePrefix(rest, from: ["mlp.shared_expert."], to: "mlp.shared_experts.")
        rest = replacePrefix(rest, from: ["mlp.router."], to: "mlp.gate.")
        rest = replacePrefix(
            rest,
            from: ["mlp.gate.expert_bias", "mlp.expert_bias"],
            to: "mlp.gate.e_score_correction_bias"
        )
        return rest
    }

    private static func replacePrefix(_ value: String, from prefixes: [String], to replacement: String) -> String {
        for prefix in prefixes where value.hasPrefix(prefix) {
            return replacement + value.dropFirst(prefix.count)
        }
        return value
    }

    private static func shouldDropCanonical(_ key: String, config: FrontierSparseMoEConfiguration) -> Bool {
        if config.tieWordEmbeddings && key.hasPrefix("lm_head.") { return true }
        if config.indexTopK == nil && key.contains(".self_attn.indexer.") { return true }
        if config.outputGate == "none" && key.contains(".self_attn.g_proj.") { return true }
        if !config.useOutputNorm && key.contains(".self_attn.o_norm.") { return true }
        if !config.routerExpertBias && key.hasSuffix(".mlp.gate.e_score_correction_bias") { return true }
        if shouldDropValueGateKey(key, valueGate: config.valueGate) { return true }
        return shouldDropHyperConnectionKey(key, hc: config.hyperConnectionSpec)
    }

    private static func shouldDropValueGateKey(_ key: String, valueGate: String) -> Bool {
        let isLatent = key.contains(".self_attn.latent_gate_proj.")
        let isVGate = key.contains(".self_attn.v_gate_proj.")
        if !isLatent && !isVGate { return false }
        if valueGate == "none" { return true }
        return valueGate == "latent_gate" ? isVGate : isLatent
    }

    private static func shouldDropHyperConnectionKey(_ key: String, hc: HyperConnectionSpec?) -> Bool {
        guard key.contains(".hc_attn.") || key.contains(".hc_mlp.") else { return false }
        guard let hc else { return true }
        return hc.variant == .ihc && (key.hasSuffix(".alpha_res") || key.hasSuffix(".bias_res"))
    }
}

extension FrontierSparseMoECheckpoint {
    private struct FP8DecodeSpec {
        let blockSize: (Int, Int)
        let dtype: DType
    }

    static func dequantizeFP8(
        _ out: inout [String: MLXArray],
        blockSize: (Int, Int),
        moePrefixes: [(prefix: String, count: Int)] = []
    ) {
        let spec = FP8DecodeSpec(blockSize: blockSize, dtype: preferredFloatDType(in: out))
        dequantizeStrandedSwitchFP8(&out, moePrefixes: moePrefixes, spec: spec)
        let scaleKeys = out.keys.filter { $0.hasSuffix(".weight_scale_inv") || $0.hasSuffix("_scale_inv") }.sorted()
        for scaleKey in scaleKeys {
            guard let scaleInv = out.removeValue(forKey: scaleKey),
                  let weightKey = matchingFP8WeightKey(for: scaleKey, in: out),
                  let weight = out[weightKey],
                  let decoded = decodeFP8Tensor(weight, scaleInv: scaleInv, spec: spec) else {
                continue
            }
            out[weightKey] = decoded
        }
    }

    static func canonicalizeExperts(_ out: inout [String: MLXArray], mlpPrefix: String, count: Int) {
        let experts = "\(mlpPrefix).experts"
        let sw = "\(mlpPrefix).switch_mlp"
        canonicalizeFusedExperts(&out, experts: experts, sw: sw, count: count)
        canonicalizeSplitExperts(&out, experts: experts, sw: sw, count: count)
    }

    private static func preferredFloatDType(in weights: [String: MLXArray]) -> DType {
        if let embed = weights["model.embed_tokens.weight"], embed.dtype.isFloatingPoint {
            return embed.dtype
        }
        return weights.values.first(where: { $0.dtype.isFloatingPoint })?.dtype ?? .bfloat16
    }

    private static func dequantizeStrandedSwitchFP8(
        _ out: inout [String: MLXArray],
        moePrefixes: [(prefix: String, count: Int)],
        spec: FP8DecodeSpec
    ) {
        for (mlpPrefix, count) in moePrefixes where count > 0 {
            let experts = "\(mlpPrefix).experts"
            let sw = "\(mlpPrefix).switch_mlp"
            for (raw, target) in expertAliases {
                let swKey = "\(sw).\(target).weight"
                guard let switchWeight = out[swKey], out["\(experts).0.\(raw).weight_scale_inv"] != nil else { continue }
                let scaleKeys = (0 ..< count).map { "\(experts).\($0).\(raw).weight_scale_inv" }
                guard scaleKeys.allSatisfy({ out[$0] != nil }) else { continue }
                let stackedScale = MLX.stacked(scaleKeys.compactMap { out.removeValue(forKey: $0) }, axis: 0)
                if let decoded = decodeFP8Tensor(switchWeight, scaleInv: stackedScale, spec: spec) {
                    out[swKey] = decoded
                }
            }
        }
    }

    private static func matchingFP8WeightKey(for scaleKey: String, in out: [String: MLXArray]) -> String? {
        if scaleKey.hasSuffix(".weight_scale_inv") {
            let stem = String(scaleKey.dropLast(".weight_scale_inv".count))
            if out["\(stem).weight"] != nil { return "\(stem).weight" }
            return out[stem] != nil ? stem : nil
        }
        guard scaleKey.hasSuffix("_scale_inv") else { return nil }
        let stem = String(scaleKey.dropLast("_scale_inv".count))
        if out[stem] != nil { return stem }
        return out["\(stem).weight"] != nil ? "\(stem).weight" : nil
    }

    private static func decodeFP8Tensor(_ weight: MLXArray, scaleInv: MLXArray, spec: FP8DecodeSpec) -> MLXArray? {
        guard weight.ndim >= 2 else { return nil }
        let normalizedScale: MLXArray
        if scaleInv.size == 1 {
            let targetShape = Array(weight.shape.dropLast(2)) + [1, 1]
            normalizedScale = broadcast(scaleInv.reshaped(Array(repeating: 1, count: weight.ndim)), to: targetShape)
        } else if scaleInv.ndim == 1, weight.ndim == 3, scaleInv.dim(0) == weight.dim(0) {
            normalizedScale = scaleInv.reshaped(weight.dim(0), 1, 1)
        } else {
            normalizedScale = scaleInv
        }
        let effectiveBlock: (Int, Int) = (normalizedScale.ndim >= 2 && normalizedScale.dim(-2) == 1 && normalizedScale.dim(-1) == 1)
            ? (max(spec.blockSize.0, weight.dim(-2)), max(spec.blockSize.1, weight.dim(-1)))
            : spec.blockSize
        return try? UniversalSourceReader.dequantizeHFMXFP8(
            weight, scaleInv: normalizedScale, blockSize: effectiveBlock, dtype: spec.dtype
        )
    }

    private static func canonicalizeFusedExperts(_ out: inout [String: MLXArray], experts: String, sw: String, count: Int) {
        for key in fusedGateUpAliases + ["down_proj"] {
            for part in quantParts {
                let rawKey = part == "weight"
                    ? (out["\(experts).\(key)"] != nil ? "\(experts).\(key)" : "\(experts).\(key).weight")
                    : "\(experts).\(key).\(part)"
                if let arr = out.removeValue(forKey: rawKey) {
                    assignFused(arr, key: key, part: part, sw: sw, into: &out)
                }
            }
        }
        guard count > 0 else { return }
        for key in fusedGateUpAliases {
            for part in quantParts where out["\(experts).0.\(key).\(part)"] != nil {
                guard let stacked = stackUnfused(&out, experts: experts, raw: key, part: part, count: count) else { continue }
                assignFused(stacked, key: key, part: part, sw: sw, into: &out)
            }
        }
    }

    private static func canonicalizeSplitExperts(_ out: inout [String: MLXArray], experts: String, sw: String, count: Int) {
        for (raw, target) in expertAliases {
            for part in quantParts {
                if let preStacked = out.removeValue(forKey: "\(experts).\(raw).\(part)") {
                    out["\(sw).\(target).\(part)"] = preStacked
                } else if count > 0, out["\(experts).0.\(raw).\(part)"] != nil,
                          let stacked = stackUnfused(&out, experts: experts, raw: raw, part: part, count: count) {
                    out["\(sw).\(target).\(part)"] = stacked
                }
            }
        }
    }

    private static func assignFused(_ arr: MLXArray, key: String, part: String, sw: String, into out: inout [String: MLXArray]) {
        if key == "down_proj" {
            out["\(sw).down_proj.\(part)"] = arr
            return
        }
        let (gate, up) = DeepseekV4Checkpoint.splitGateUp(arr, part: part)
        out["\(sw).gate_proj.\(part)"] = gate
        out["\(sw).up_proj.\(part)"] = up
    }

    private static func stackUnfused(
        _ out: inout [String: MLXArray], experts: String, raw: String, part: String, count: Int
    ) -> MLXArray? {
        let keys = (0 ..< count).map { "\(experts).\($0).\(raw).\(part)" }
        guard keys.allSatisfy({ out[$0] != nil }) else { return nil }
        let slices = keys.compactMap { out.removeValue(forKey: $0) }.map { tensor -> MLXArray in
            part == "global_scale" && tensor.ndim == 1 && tensor.dim(0) == 1 ? tensor.reshaped([]) : tensor
        }
        return MLX.stacked(slices, axis: 0)
    }
}
