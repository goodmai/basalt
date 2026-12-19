import BasaltCore
import Foundation
import MLX

enum UzuMiraiFamily {
    case generic
    case lfm2
    case qwen35

    static func detect(from config: UzuLanguageModelConfig?) -> UzuMiraiFamily {
        guard let layers = config?.decoderConfig.transformerConfig.layerConfigs else { return .generic }
        if layers.contains(where: { $0.bodyType == "DeltaNetConfig" }) { return .qwen35 }
        if layers.contains(where: { $0.bodyType == "ShortConvConfig" }) { return .lfm2 }
        return .generic
    }
}

extension UzuCheckpointReader {
    static func mapMiraiMatrix(
        base: String,
        decoded: MLXArray,
        config: UzuLanguageModelConfig?,
        family: UzuMiraiFamily
    ) -> [String: MLXArray] {
        switch family {
        case .generic:
            return ["\(base).weight": decoded]
        case .lfm2:
            return mapLFM2Matrix(base: base, decoded: decoded, config: config)
        case .qwen35:
            return mapQwen35Matrix(base: base, decoded: decoded, config: config)
        }
    }

    static func mapMiraiPassThrough(
        key: String,
        tensor: MLXArray,
        family: UzuMiraiFamily,
        dtype: DType
    ) -> [String: MLXArray]? {
        guard family != .generic else { return nil }
        let casted = tensor.dtype.isFloatingPoint ? tensor.asType(dtype) : tensor
        if family == .lfm2 {
            return mapLFM2PassThrough(key: key, tensor: casted)
        }
        return mapQwen35PassThrough(key: key, tensor: casted)
    }

    private static func mapLFM2Matrix(
        base: String,
        decoded: MLXArray,
        config: UzuLanguageModelConfig?
    ) -> [String: MLXArray] {
        if base == "decoder.embedding.embedding" {
            return ["model.embed_tokens.weight": decoded]
        }
        guard let (layerIdx, rest) = splitLayer(base) else {
            return ["\(base).weight": decoded]
        }
        let p = "model.layers.\(layerIdx)"
        if rest == "mixer.body.in_projection" { return ["\(p).conv.in_proj.weight": decoded] }
        if rest == "mixer.body.out_projection" {
            let isConv = config?.decoderConfig.transformerConfig.layerConfigs[safe: layerIdx]?.bodyType == "ShortConvConfig"
            return [isConv ? "\(p).conv.out_proj.weight" : "\(p).self_attn.out_proj.weight": decoded]
        }
        if rest == "mixer.body.qkvg_projection" {
            let layer = config?.decoderConfig.transformerConfig.layerConfigs[safe: layerIdx]
            let hd = layer?.headDim ?? 64
            let qDim = (layer?.numHeads ?? 32) * hd
            let kvDim = (layer?.numGroups ?? 8) * hd
            return [
                "\(p).self_attn.q_proj.weight": decoded[0 ..< qDim, 0...],
                "\(p).self_attn.k_proj.weight": decoded[qDim ..< (qDim + kvDim), 0...],
                "\(p).self_attn.v_proj.weight": decoded[(qDim + kvDim) ..< (qDim + 2 * kvDim), 0...],
            ]
        }
        if rest == "mlp.body.up_projection" {
            let half = decoded.dim(0) / 2
            return [
                "\(p).feed_forward.w3.weight": decoded[0 ..< half, 0...],
                "\(p).feed_forward.w1.weight": decoded[half..., 0...],
            ]
        }
        if rest == "mlp.body.down_projection" {
            return ["\(p).feed_forward.w2.weight": decoded]
        }
        return ["\(base).weight": decoded]
    }

    private static func mapQwen35Matrix(
        base: String,
        decoded: MLXArray,
        config: UzuLanguageModelConfig?
    ) -> [String: MLXArray] {
        if base == "decoder.embedding.embedding" {
            return ["model.embed_tokens.weight": decoded]
        }
        guard let (layerIdx, rest) = splitLayer(base) else {
            return ["\(base).weight": decoded]
        }
        let p = "model.layers.\(layerIdx)"
        let layer = config?.decoderConfig.transformerConfig.layerConfigs[safe: layerIdx]
        if rest == "mixer.body.in_proj" {
            let kDim = (layer?.numGroups ?? 16) * (layer?.headDim ?? 128)
            let vHeads = layer?.numHeads ?? 32
            let vDim = vHeads * (layer?.valueHeadDim ?? 128)
            let qkvEnd = 2 * kDim + vDim
            let zEnd = qkvEnd + vDim
            let bEnd = zEnd + vHeads
            return [
                "\(p).linear_attn.in_proj_qkv.weight": decoded[0 ..< qkvEnd, 0...],
                "\(p).linear_attn.in_proj_z.weight": decoded[qkvEnd ..< zEnd, 0...],
                "\(p).linear_attn.in_proj_b.weight": decoded[zEnd ..< bEnd, 0...],
                "\(p).linear_attn.in_proj_a.weight": decoded[bEnd ..< (bEnd + vHeads), 0...],
            ]
        }
        if rest == "mixer.body.out_proj" { return ["\(p).linear_attn.out_proj.weight": decoded] }
        if rest == "mixer.body.out_projection" { return ["\(p).self_attn.o_proj.weight": decoded] }
        if rest == "mixer.body.qkvg_projection" {
            return splitQwen35QKVG(decoded, layer: layer, prefix: p)
        }
        if rest == "mlp.body.up_projection" {
            let half = decoded.dim(0) / 2
            return [
                "\(p).mlp.up_proj.weight": decoded[0 ..< half, 0...],
                "\(p).mlp.gate_proj.weight": decoded[half..., 0...],
            ]
        }
        if rest == "mlp.body.down_projection" { return ["\(p).mlp.down_proj.weight": decoded] }
        return ["\(base).weight": decoded]
    }

    private static func splitQwen35QKVG(
        _ decoded: MLXArray,
        layer: UzuLayerRawConfig?,
        prefix p: String
    ) -> [String: MLXArray] {
        let heads = layer?.numHeads ?? 16
        let kvHeads = layer?.numGroups ?? 4
        let hd = layer?.headDim ?? 256
        let qDim = heads * hd
        let kvDim = kvHeads * hd
        let qPart = decoded[0 ..< qDim, 0...]
        let kPart = decoded[qDim ..< (qDim + kvDim), 0...]
        let vPart = decoded[(qDim + kvDim) ..< (qDim + 2 * kvDim), 0...]
        let gStart = qDim + 2 * kvDim
        let qOut: MLXArray
        if layer?.hasGate == true, decoded.dim(0) >= gStart + qDim {
            let gPart = decoded[gStart ..< (gStart + qDim), 0...]
            let inDim = decoded.dim(1)
            qOut = concatenated(
                [qPart.reshaped(heads, hd, inDim), gPart.reshaped(heads, hd, inDim)],
                axis: 1
            ).reshaped(2 * qDim, inDim)
        } else {
            qOut = qPart
        }
        return [
            "\(p).self_attn.q_proj.weight": qOut,
            "\(p).self_attn.k_proj.weight": kPart,
            "\(p).self_attn.v_proj.weight": vPart,
        ]
    }

    private static func mapLFM2PassThrough(key: String, tensor: MLXArray) -> [String: MLXArray] {
        if key == "decoder.transformer.output_norm.scales" {
            return ["model.embedding_norm.weight": tensor]
        }
        guard let (idx, rest) = splitLayer(key) else { return [key: tensor] }
        let p = "model.layers.\(idx)"
        switch rest {
        case "mixer.pre_norm.scales": return ["\(p).operator_norm.weight": tensor]
        case "mlp.pre_norm.scales": return ["\(p).ffn_norm.weight": tensor]
        case "mixer.body.conv.weights": return ["\(p).conv.conv.weight": tensor.expandedDimensions(axis: -1)]
        case "mixer.body.query_norm.scales": return ["\(p).self_attn.q_layernorm.weight": tensor]
        case "mixer.body.key_norm.scales": return ["\(p).self_attn.k_layernorm.weight": tensor]
        default: return [key: tensor]
        }
    }

    static func synthesizeTokenizerConfigIfMissing(from source: URL, to output: URL) throws {
        let fm = FileManager.default
        let dst = output.appending(component: "tokenizer_config.json")
        guard !fm.fileExists(atPath: dst.path),
              let tokData = try? Data(contentsOf: output.appending(component: "tokenizer.json")),
              let tokJSON = (try? JSONSerialization.jsonObject(with: tokData)) as? [String: Any] else {
            return
        }
        let srcCfgData = try? Data(contentsOf: source.appending(component: "config.json"))
        let srcCfg = srcCfgData.flatMap { (try? JSONSerialization.jsonObject(with: $0)) as? [String: Any] }
        let codec = srcCfg?["token_codec_config"] as? [String: Any]
        let added = (tokJSON["added_tokens"] as? [[String: Any]]) ?? []
        var decoder: [String: Any] = [:]
        var padToken: String?
        for entry in added {
            guard let id = entry["id"] as? Int, let content = entry["content"] as? String else { continue }
            decoder[String(id)] = [
                "content": content,
                "lstrip": (entry["lstrip"] as? Bool) ?? false,
                "normalized": (entry["normalized"] as? Bool) ?? false,
                "rstrip": (entry["rstrip"] as? Bool) ?? false,
                "single_word": (entry["single_word"] as? Bool) ?? false,
                "special": (entry["special"] as? Bool) ?? false,
            ]
            if padToken == nil, content == "<|pad|>" { padToken = content }
            if padToken == nil, content == "<|endoftext|>" { padToken = content }
        }
        var out: [String: Any] = [
            "tokenizer_class": "PreTrainedTokenizerFast",
            "added_tokens_decoder": decoder,
        ]
        if let bos = codec?["bos_token"] as? String { out["bos_token"] = bos }
        if let eos = codec?["eos_token"] as? String { out["eos_token"] = eos }
        if let pad = padToken ?? (codec?["eos_token"] as? String) { out["pad_token"] = pad }
        if let tpl = codec?["prompt_template"] as? String { out["chat_template"] = tpl }
        let data = try JSONSerialization.data(withJSONObject: out, options: [.prettyPrinted, .sortedKeys])
        try data.write(to: dst)
    }

    private static func mapQwen35PassThrough(key: String, tensor: MLXArray) -> [String: MLXArray] {
        func shifted() -> MLXArray { (tensor + Float(1.0)).asType(tensor.dtype) }
        if key == "decoder.transformer.output_norm.scales" {
            return ["model.norm.weight": shifted()]
        }
        guard let (idx, rest) = splitLayer(key) else { return [key: tensor] }
        let p = "model.layers.\(idx)"
        switch rest {
        case "mixer.pre_norm.scales": return ["\(p).input_layernorm.weight": shifted()]
        case "mlp.pre_norm.scales": return ["\(p).post_attention_layernorm.weight": shifted()]
        case "mixer.body.query_norm.scales": return ["\(p).self_attn.q_norm.weight": shifted()]
        case "mixer.body.key_norm.scales": return ["\(p).self_attn.k_norm.weight": shifted()]
        case "mixer.body.norm.scales": return ["\(p).linear_attn.norm.weight": tensor]
        case "mixer.body.conv.weights": return ["\(p).linear_attn.conv1d.weight": tensor.expandedDimensions(axis: -1)]
        case "mixer.body.a_log": return ["\(p).linear_attn.A_log": tensor.asType(.float32)]
        case "mixer.body.dt_bias": return ["\(p).linear_attn.dt_bias": tensor]
        default: return [key: tensor]
        }
    }

    private static func splitLayer(_ key: String) -> (Int, String)? {
        let marker = "decoder.transformer.layers."
        guard key.hasPrefix(marker) else { return nil }
        let tail = key.dropFirst(marker.count)
        guard let dot = tail.firstIndex(of: "."), let idx = Int(tail[..<dot]) else { return nil }
        return (idx, String(tail[tail.index(after: dot)...]))
    }
}

private extension Array {
    subscript(safe index: Int) -> Element? {
        indices.contains(index) ? self[index] : nil
    }
}
