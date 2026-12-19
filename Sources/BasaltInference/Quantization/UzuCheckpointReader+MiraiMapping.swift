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

    static func splitLayer(_ key: String) -> (Int, String)? {
        let marker = "decoder.transformer.layers."
        guard key.hasPrefix(marker) else { return nil }
        let tail = key.dropFirst(marker.count)
        guard let dot = tail.firstIndex(of: "."), let idx = Int(tail[..<dot]) else { return nil }
        return (idx, String(tail[tail.index(after: dot)...]))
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
}

private extension Array {
    subscript(safe index: Int) -> Element? {
        indices.contains(index) ? self[index] : nil
    }
}
