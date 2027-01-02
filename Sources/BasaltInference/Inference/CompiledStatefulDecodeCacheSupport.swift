import BasaltCore
import MLX
import MLXLMCommon

extension CompiledRecurrentStateBox {
    public static func classifyCache(_ cache: any KVCache) -> CompiledStateSlotKind {
        if isRecurrentCache(cache) { return .recurrent }
        if isStandardAttentionCache(cache) || isBasaltAttentionCache(cache) { return .attentionKV }
        return .custom
    }

    public static func attentionSlotCapacities(
        from caches: [any KVCache]
    ) -> (slots: [CompiledAttentionSlotCapacity], hasUninitializedAttention: Bool) {
        var result: [CompiledAttentionSlotCapacity] = []
        for (index, cache) in caches.enumerated() where classifyCache(cache) == .attentionKV {
            let tensors = cache.innerState()
            guard tensors.count >= 2, tensors[0].ndim >= 3 else { return ([], true) }
            let backingCapacity = tensors[0].dim(2)
            let capacity = cache.maxSize.map { backingCapacity >= $0 ? Int.max : backingCapacity } ?? backingCapacity
            result.append(CompiledAttentionSlotCapacity(layerIndex: index, offset: cache.offset, capacity: capacity))
        }
        return (result, false)
    }

    public static func hasUnsupportedCacheState(in caches: [any KVCache]) -> Bool {
        caches.contains(where: isUnsupportedCache)
    }

    static func advanceCacheOffsets(_ caches: [any KVCache], by deltas: [Int]) {
        for (cache, delta) in zip(caches, deltas) where delta > 0 {
            advanceSingleCacheOffset(cache, by: delta)
        }
    }

    private static func isUnsupportedCache(_ cache: any KVCache) -> Bool {
        if classifyCache(cache) == .custom { return true }
        if let nemotron = cache as? NemotronMambaCache, nemotron.isRewindArmed { return true }
        if let gdn = cache as? Qwen4GDNCache, gdn.hasCheckpoints || gdn.verifyWindow != nil { return true }
        if let kda = cache as? AliceAIKDACache, kda.hasCheckpoints { return true }
        if let linear = cache as? GigaChat4LinearCache, linear.isTrimmable { return true }
        return false
    }

    private static func isRecurrentCache(_ cache: any KVCache) -> Bool {
        cache is MambaCache || cache is NemotronMambaCache || cache is ArraysCache
            || cache is Qwen4GDNCache || cache is RWKV7LayerCache || cache is AliceAIKDACache
            || cache is XLSTMLayerCache || cache is GigaChat4LinearCache
            || cache is ConvolutionStatesCache
    }

    private static func isStandardAttentionCache(_ cache: any KVCache) -> Bool {
        cache is KVCacheSimple || cache is RotatingKVCache || cache is TurboQuantKVCache
            || cache is any QuantizedKVCacheProtocol || cache is any KVCacheAttentionProtocol
    }

    private static func isBasaltAttentionCache(_ cache: any KVCache) -> Bool {
        cache is BatchRotatingKVCache || cache is BatchKVCache || cache is EvictingKVCache
            || cache is GaugeRoPEKVCache || cache is PagedKVCache || cache is Qwen4QSACache
            || cache is DSALatentKVCache || cache is KEqVRowKVCache || cache is PHOTONLevelCache
            || isExtendedBasaltAttentionCache(cache)
    }

    private static func isExtendedBasaltAttentionCache(_ cache: any KVCache) -> Bool {
        cache is Inkling2WindowKVCache || cache is MuseGlimmerSWACache
            || cache is Inkling2ZeroWrapSWACache || cache is Inkling2FP8KVCache
            || cache is LumineSASHKVCache || cache is CSAHCAKVCache
            || cache is DFlashRingKVCache || cache is MirageKVCache
    }

    private static func advanceSingleCacheOffset(_ cache: any KVCache, by delta: Int) {
        if let rwkv = cache as? RWKV7LayerCache {
            rwkv.advance(by: delta)
        } else if let xlstm = cache as? XLSTMLayerCache {
            xlstm.advance(by: delta)
        } else if let gdn = cache as? Qwen4GDNCache {
            gdn.advance(delta)
        } else if let kda = cache as? AliceAIKDACache {
            kda.advance(delta)
        } else if let linear = cache as? GigaChat4LinearCache {
            linear.advance(delta)
        } else if let nemotron = cache as? NemotronMambaCache {
            nemotron.offset += delta
        } else if let arrays = cache as? ArraysCache {
            arrays.offset += delta
        }
    }
}
