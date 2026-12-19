import BasaltCore
import Foundation
import MLX

extension UzuCheckpointReader {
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
        var hasPad = false
        var hasEndOfText = false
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
            if content == "<|pad|>" { hasPad = true }
            if content == "<|endoftext|>" { hasEndOfText = true }
        }
        var out: [String: Any] = [
            "tokenizer_class": "PreTrainedTokenizerFast",
            "added_tokens_decoder": decoder,
        ]
        if let bos = codec?["bos_token"] as? String { out["bos_token"] = bos }
        if let eos = codec?["eos_token"] as? String { out["eos_token"] = eos }
        let padToken = (codec?["pad_token"] as? String)
            ?? (hasPad ? "<|pad|>" : nil)
            ?? (hasEndOfText ? "<|endoftext|>" : nil)
            ?? (codec?["eos_token"] as? String)
        if let padToken { out["pad_token"] = padToken }
        if let tpl = codec?["prompt_template"] as? String { out["chat_template"] = tpl }
        let data = try JSONSerialization.data(withJSONObject: out, options: [.prettyPrinted, .sortedKeys])
        try data.write(to: dst)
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
}
