import Foundation
import BasaltCore
import MLXLMCommon

extension MLXInferenceEngine {
    var pagedKVConflict: String? {
        if configuration.promptCacheBytes == 0 { return "the prompt cache turned off" }
        if let precision = configuration.kvPrecision, !precision.isFP8 { return "non-FP8 KV quantization" }
        if configuration.kvZones != nil { return "KV zones" }
        if configuration.kvHeadSplit != nil || configuration.questTopK != nil || configuration.attentionBackend != .standard {
            return "a head-split, Quest or sparse-attention cache"
        }
        if kvRowRequested { return "the Gemma 4 K=V row cache" }
        if configuration.ringShards != nil { return "Ring Attention shards" }
        if configuration.mtp || configuration.speculativeLookup || configuration.cacheBlendRatio != nil {
            return "MTP drafting, speculative lookup or CacheBlend"
        }
        return nil
    }

    var pagedKVBlockTokens: Int? {
        configuration.pagedKV && pagedKVConflict == nil && configuration.kvPrecision?.isFP8 != true
            ? KVBlockTable.defaultBlockTokens : nil
    }

    var pagedKVFP8Format: FP8KVFormat? {
        guard configuration.pagedKV, pagedKVConflict == nil, let fmt = configuration.kvPrecision?.fp8Format else { return nil }
        return FP8KVFormat(fmt)
    }

    func probePagedKV() async {
        guard configuration.pagedKV, let container = warmingContainer else { return }
        if let conflict = pagedKVConflict {
            return logger.warn("--experimental-paged-kv does not apply with \(conflict); the KV cache stays stock")
        }
        if let fp8Format = pagedKVFP8Format {
            let attends = (try? await container.perform { context in
                try FP8PagedKVCache.modelAttendsThroughCache(context.model, format: fp8Format)
            }) ?? false
            if attends {
                logger.info("Paged KV FP8 (\(fp8Format == .e5m2 ? "fp8_e5m2" : "fp8_e4m3")) enabled with Metal paged-decode SDPA")
            } else {
                logger.warn("--experimental-paged-kv with FP8 did not attend through cache; falling back to materialized FP8 KV reads")
            }
            return
        }
        let layers = (try? await container.perform { context -> (paged: Int, total: Int) in
            let caches = try context.model.newCache(parameters: nil)
            return (PagedKVCache.replacingFullAttention(caches).filter { $0 is PagedKVCache }.count, caches.count)
        }) ?? (paged: 0, total: 0)
        guard layers.paged > 0 else {
            return logger.warn("--experimental-paged-kv does not apply: the model has no full-attention KV cache layer, and sliding-window or recurrent state is not paged; the KV cache stays stock")
        }
        logger.info("Paged KV (experimental, #999): a request that reuses a cached prefix leases \(layers.paged) of \(layers.total) cache layers as shared \(KVBlockTable.defaultBlockTokens)-token blocks instead of copying them and copies only the partial tail block it appends into; batched decode shares prefix blocks zero-copy across concurrent rows via the Metal paged-decode kernel; the other \(layers.total - layers.paged) layers (sliding-window or recurrent state) and cold requests keep the stock cache")
    }
}
