import Foundation

private struct HYV4FlashCacheLayout {
    let dsaCount: Int
    let swaCount: Int
    let dsaKeyElements: Double
    let dsaElements: Double
    let swaElements: Double
    let indexElements: Double
    let positionBytes: Double

    init(_ config: HYV4FlashConfiguration) {
        let count = max(0, config.numHiddenLayers)
        swaCount = config.swaPattern.prefix(count).count { $0 == 1 }
        dsaCount = count - swaCount
        let key = Double(config.qkNopeHeadDim) + Double(config.qkRopeHeadDim)
        let pair = key + Double(config.vHeadDim)
        let dsaHeads = Double(dsaCount) * Double(config.numAttentionHeads)
        dsaKeyElements = dsaHeads * key
        dsaElements = dsaHeads * pair
        swaElements = Double(swaCount) * Double(config.swaNumAttentionHeads) * pair
        indexElements = Double(dsaCount) * Double(config.compressedIndexer?.headDim ?? 0)
        positionBytes = config.compressedIndexer == nil ? 0 : Double(dsaCount) * 3 * Double(MemoryLayout<Int32>.stride)
    }

    static func bytes(_ value: Double) -> Int64 {
        guard value >= 0, value < Double(Int64.max) else { return Int64.max }
        return Int64(value.rounded(.up))
    }
}

extension HYV4FlashGeometryCore {
    public static func kvCacheFootprint(
        for config: HYV4FlashConfiguration, contextTokens: Int, bytesPerElement: Int = 2, mmapEngram: Bool = true
    ) -> HYV4FlashKVCacheFootprint {
        let layout = HYV4FlashCacheLayout(config)
        let tokens = Double(max(0, contextTokens))
        let bpe = Double(max(1, bytesPerElement))
        let window = min(tokens, Double(max(1, config.slidingWindow)))
        let dsa = HYV4FlashCacheLayout.bytes(layout.dsaElements * tokens * bpe)
        let swa = HYV4FlashCacheLayout.bytes(layout.swaElements * window * bpe)
        let index = HYV4FlashCacheLayout.bytes((layout.indexElements * bpe + layout.positionBytes) * tokens)
        let engram = mmapEngram ? 0 : engramResidentBytes(for: config.engram, bytesPerElement: bytesPerElement)
        let total = Int128(dsa) + Int128(swa) + Int128(index) + Int128(engram)
        return HYV4FlashKVCacheFootprint(
            contextTokens: max(0, contextTokens), dsaLayerCount: layout.dsaCount, swaLayerCount: layout.swaCount,
            dsaKVBytes: dsa, indexerKeyBytes: index, swaKVBytes: swa,
            engramGPURAMBytes: engram, totalGPURAMBytes: Int64(clamping: total)
        )
    }

    public static func kvCacheGeometry(for config: HYV4FlashConfiguration) -> KVCacheGeometry {
        let layout = HYV4FlashCacheLayout(config)
        let index = layout.indexElements + layout.positionBytes / KVCacheGeometry.activationBytes
        var geometry = KVCacheGeometry(
            elementsPerToken: layout.dsaElements + index, keyElementsPerToken: layout.dsaKeyElements,
            windowedElementsPerToken: layout.swaElements, window: config.slidingWindow,
            fixedStateBytes: 0, quantizedGroupSize: KVCacheGeometry.defaultQuantizedGroupSize
        )
        geometry.keepsNativeKVPrecision = true
        return geometry
    }
}

extension KVCacheGeometry {
    static func usesHYV4Flash(_ root: [String: Any], text: [String: Any]) -> Bool {
        let model = text["model_type"] as? String ?? root["model_type"] as? String ?? ""
        return HYV4FlashConfiguration.supportedModelTypes.contains(model.lowercased())
    }

    static func hyV4FlashGeometry(_ text: [String: Any]) -> KVCacheGeometry? {
        guard JSONSerialization.isValidJSONObject(text),
              let data = try? JSONSerialization.data(withJSONObject: text),
              let config = try? HYV4FlashConfiguration.decodeFlexible(from: data) else { return nil }
        let dimensions = [
            config.numHiddenLayers, config.numAttentionHeads, config.swaNumAttentionHeads,
            config.qkNopeHeadDim, config.qkRopeHeadDim, config.vHeadDim, config.compressedIndexer?.headDim ?? 1,
        ]
        guard dimensions.allSatisfy({ (1 ... maxDimension).contains($0) }) else { return nil }
        return HYV4FlashGeometryCore.kvCacheGeometry(for: config)
    }
}
