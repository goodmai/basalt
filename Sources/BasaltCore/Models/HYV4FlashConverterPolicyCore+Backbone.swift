extension HYV4FlashConverterPolicyCore {
    static func verifyEngramTensor(
        _ header: HYV4FlashTensorHeaderSpec,
        layerIndex: Int,
        rest: String,
        config: HYV4FlashConfiguration,
        violations: inout [String]
    ) -> Bool {
        guard config.hasEngram(atLayer: layerIndex) else {
            let hint = config.engram?.rawLayerIDs.contains(layerIndex) == true
                ? " (1-based engram_layer_ids mismatch vs 0-based layer index)"
                : ""
            violations.append("engram_layer at 0-based layer \(layerIndex) is not configured\(hint): \(header.name)")
            return true
        }
        let key = String(rest.dropFirst("engram_layer.".count))
        guard let engram = config.engram, engram.validLayout(layerCount: config.numHiddenLayers),
              let shape = engramShape(key, layer: layerIndex, layout: engram, hidden: config.hiddenSize) else {
            violations.append("invalid Engram layout or head for \(header.name)")
            return true
        }
        if key == "unified_per_hc_scales", header.shape == [engram.hcMult] { return true }
        checkShape(header, expected: shape, violations: &violations)
        return true
    }

    private static func engramShape(
        _ key: String, layer: Int, layout: HYV4FlashEngramConfig, hidden: Int
    ) -> [Int]? {
        let orders = layout.maxNgramSize - 1
        let heads = orders * layout.nHeadPerNgram
        let dim = layout.nEmbedPerNgram / layout.nHeadPerNgram
        let inner = orders * layout.nEmbedPerNgram
        switch key {
        case "multi_head_embedding.embedding.weight", "multi_head_embedding.weight":
            guard let rows = embeddingRows(layer: layer, layout: layout, heads: heads) else { return nil }
            return [rows, dim]
        case "lookup_table": return [layout.lookupTableSize]
        case "value_proj.weight": return [hidden, inner]
        case "value_proj.bias", "unified_pre_gamma": return [hidden]
        case "unified_per_hc_scales": return [layout.hcMult, hidden]
        default: return indexedEngramShape(key, layout: layout, hidden: hidden, heads: heads, inner: inner, dim: dim)
        }
    }

    private static func indexedEngramShape(
        _ key: String, layout: HYV4FlashEngramConfig, hidden: Int, heads: Int, inner: Int, dim: Int
    ) -> [Int]? {
        let parts = key.split(separator: ".", omittingEmptySubsequences: false)
        guard parts.count >= 2, let index = Int(parts[1]), index >= 0 else { return nil }
        if parts[0] == "lookup_per_head_norms" {
            return index < heads && parts.count == 3 && parts[2] == "weight" ? [dim] : nil
        }
        guard index < layout.hcMult else { return nil }
        if parts[0] == "unified_per_hc_scales" { return parts.count == 2 ? [hidden] : nil }
        guard parts.count == 3 else { return nil }
        switch (parts[0], parts[2]) {
        case ("key_projs", "weight"): return [hidden, inner]
        case ("key_projs", "bias"), ("norm_key", "weight"), ("norm_query", "weight"): return [hidden]
        default: return nil
        }
    }

    private static func embeddingRows(
        layer: Int, layout: HYV4FlashEngramConfig, heads: Int
    ) -> Int? {
        if layout.vocabSizesPerHead.isEmpty {
            let rows = HYV4FlashEngramLayout.defaultRows(heads: heads, layers: [layer])
            return rows <= Int32.max ? Int(rows) : nil
        }
        if layout.vocabSizesPerHead.count == layout.maxNgramSize - 1 {
            return layout.vocabSizesPerHead.reduce(0, +) * layout.nHeadPerNgram
        }
        let widths = layout.widths(forZeroBasedLayer: layer)
        return widths.count == heads ? widths.reduce(0, +) : nil
    }

    static func verifyIndexerTensor(
        _ header: HYV4FlashTensorHeaderSpec,
        layerIndex: Int,
        rest: String,
        config: HYV4FlashConfiguration,
        violations: inout [String]
    ) -> Bool {
        guard config.attentionTier(forLayer: layerIndex) == .deepseekSparseAttention else {
            violations.append("compressed_indexer present on SWA layer \(layerIndex): \(header.name)")
            return true
        }
        guard let ci = config.compressedIndexer, ci.headDim > 0, ci.numHeads > 0,
              ci.compressRatio > 0, ci.numHeads <= Int.max / ci.headDim else {
            violations.append("invalid compressed_indexer dimensions for \(header.name)")
            return true
        }
        let dim = ci.headDim
        let expected: [String: [Int]] = [
            "query_projection.weight": [ci.numHeads * dim, config.qLoraRank],
            "head_weight_projection.weight": [ci.numHeads, config.hiddenSize],
            "key_norm.weight": [dim],
            "token_key_norm.weight": [dim],
            "key_gate_projection.weight": [dim, dim],
            "key_value_projection.weight": [dim, dim],
            "token_key_projection.weight": [dim, config.hiddenSize],
            "intra_group_ape": [ci.compressRatio, dim],
        ]
        let key = String(rest.dropFirst("self_attn.compressed_indexer.".count))
        guard let shape = expected[key] else { return false }
        checkShape(header, expected: shape, violations: &violations)
        return true
    }
}
