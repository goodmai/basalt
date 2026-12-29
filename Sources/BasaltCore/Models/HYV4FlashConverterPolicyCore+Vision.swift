import Foundation

extension HYV4FlashConverterPolicyCore {
    static func verifyVisionTensor(
        _ header: HYV4FlashTensorHeaderSpec,
        config: HYV4FlashConfiguration,
        violations: inout [String]
    ) -> Bool {
        guard let vis = config.visionConfig, vis.validPatchShapes else {
            violations.append("invalid or missing vision_config for \(header.name)")
            return false
        }
        let key = String(header.name.drop(while: { $0 != "." }).dropFirst())
        let shapes: [[Int]]
        if key.hasPrefix("layers.") || key.hasPrefix("blocks.") {
            guard let layer = parseIndexedSegment(in: key, anchor: key.hasPrefix("layers.") ? "layers" : "blocks"),
                  layer.index >= 0, layer.index < vis.numHiddenLayers else {
                violations.append("invalid vision layer index for \(header.name)")
                return false
            }
            shapes = visionBlockShapes(layer.rest, vis)
        } else {
            shapes = visionAdapterShapes(key, vis, config.hiddenSize)
        }
        guard !shapes.isEmpty else {
            violations.append("unexpected vision tensor \(header.name)")
            return false
        }
        if !shapes.contains(header.shape) {
            violations.append("vision shape mismatch for \(header.name): got \(header.shape), expected one of \(shapes)")
        }
        return true
    }

    private static func visionBlockShapes(_ key: String, _ vis: HYV4FlashVisionConfig) -> [[Int]] {
        let dim = vis.hiddenSize
        let width = vis.intermediateSize
        switch key {
        case "input_layernorm.weight", "input_layernorm.bias", "post_attention_layernorm.weight", "post_attention_layernorm.bias",
             "self_attn.q_proj.bias", "self_attn.k_proj.bias", "self_attn.v_proj.bias", "self_attn.o_proj.bias", "mlp.dense_4h_to_h.bias":
            return [[dim]]
        case "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight":
            return [[dim, dim]]
        case "mlp.dense_h_to_4h.weight": return [[width, dim]]
        case "mlp.dense_h_to_4h.bias": return [[width]]
        case "mlp.dense_4h_to_h.weight": return [[dim, width]]
        default: return []
        }
    }

    private static func visionAdapterShapes(_ key: String, _ vis: HYV4FlashVisionConfig, _ text: Int) -> [[Int]] {
        let dim = vis.hiddenSize
        let patch = vis.patchSize
        let merge = vis.spatialMergeSize
        let width = dim * merge * merge
        switch key {
        case "embeddings.patch_embedding.weight", "patch_embedding.weight":
            return [[dim, 3, patch, patch], [dim, patch, patch, 3]]
        case "embeddings.position_embedding.weight", "position_embedding.weight":
            return [[vis.positionEdge * vis.positionEdge + 1, dim]]
        case "embeddings.patch_embedding.bias", "patch_embedding.bias", "perceive.norm.weight":
            return [[dim]]
        case "perceive.proj.0.weight", "perceive.proj_0.weight":
            return [[width, dim, merge, merge], [width, width]]
        case "perceive.proj.0.bias", "perceive.proj_0.bias":
            return [[width]]
        case "perceive.proj.1.weight", "perceive.proj.2.weight", "perceive.proj_1.weight":
            return [[text, width, 1, 1], [text, width]]
        case "perceive.proj.1.bias", "perceive.proj.2.bias", "perceive.proj_1.bias", "perceive.image_newline":
            return [[text]]
        default: return []
        }
    }
}
