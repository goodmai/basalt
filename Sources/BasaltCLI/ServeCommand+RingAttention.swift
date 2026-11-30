import ArgumentParser
import BasaltCore

extension ServeCommand {
    func validateRingAttention() throws {
        guard let shards = experimental.ringAttention else { return }
        let range = RingAttentionShards.range
        guard range.contains(shards) else {
            throw ValidationError("--experimental-ring-attention takes a number of shards in \(range.lowerBound)...\(range.upperBound), got \(shards)")
        }
        if kvCache.bits != nil || kvCache.zoned || kvCache.headSplit != nil || kvCache.questTopK != nil || kvCache.attentionBackend != .standard {
            throw ValidationError("--experimental-ring-attention shards the stock full-precision KV cache; it does not combine with --kv-bits, --kv-zones, --kv-head-split, --quest-top-k or --attention-backend")
        }
        if experimental.kvSharedRow || experimental.kvUnrotatedKey {
            throw ValidationError("--experimental-ring-attention does not combine with --experimental-kv-shared-row or --experimental-kv-unrotated-key")
        }
        if speculative.mtp {
            throw ValidationError("--experimental-ring-attention does not combine with --mtp: drafting requests build a stock KV cache and would not be sharded")
        }
    }
}
