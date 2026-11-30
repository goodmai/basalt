import MLXLMCommon

extension GenerationLauncher {
    func sharded(_ prompt: CachedPrompt, shards: Int, keepsCache: Bool) throws -> MLXInferenceEngine.GenerationLaunch {
        guard keepsCache else {
            let fresh = ShardedKVCache.replacingFullAttention(try context.model.newCache(parameters: params), shards: shards)
            return uncached(
                try TokenIterator(input: input, model: context.model, cache: fresh, parameters: params.lastRowPrefill, components: components),
                layers: fresh)
        }
        let layers = try prompt.reuse?.cache.layers ?? context.model.newCache(parameters: params)
        let cache = PromptCache(ShardedKVCache.replacingFullAttention(layers, shards: shards))
        cache.state = prompt.reuse?.cache.state
        var routed = prompt
        routed.reuse = (cache: cache, reusedTokens: prompt.reuse?.reusedTokens ?? 0)
        routed.blend = nil
        return try cached(routed, batch: nil, lookup: LookupOptions())
    }
}
