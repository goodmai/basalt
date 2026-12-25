import ArgumentParser
import BasaltCore
import BasaltInference

extension ServeCommand {
    func validatePagedKV() throws {
        guard experimental.pagedKV else { return }
        let fp8Paged = kvCache.bits?.fixedPrecision?.isFP8 == true
        if (kvCache.bits != nil && !fp8Paged) || kvCache.zoned || kvCache.headSplit != nil || kvCache.questTopK != nil {
            throw ValidationError("--experimental-paged-kv pages plain full-precision or FP8 (fp8_e4m3, fp8_e5m2) keys and values; it does not combine with other --kv-bits modes, --kv-zones, --kv-head-split, --quest-top-k or --attention-backend")
        }
        if kvCache.attentionBackend != .standard || experimental.kvSharedRow || experimental.kvUnrotatedKey {
            throw ValidationError("--experimental-paged-kv does not combine with --attention-backend, --experimental-kv-shared-row or --experimental-kv-unrotated-key")
        }
        try validateSpeculativeAndRingForPagedKV()
    }

    private func validateSpeculativeAndRingForPagedKV() throws {
        if speculative.mtp || experimental.dflash || speculative.speculativeLookup || promptCache.cacheBlend || speculative.speculative == .always {
            throw ValidationError("--experimental-paged-kv does not combine with --mtp, --experimental-dflash, --speculative always, --speculative-lookup or --cache-blend: they roll back or rewrite the leased prefix, which the paged reference path does not cover yet")
        }
        if experimental.ringAttention != nil {
            throw ValidationError("--experimental-paged-kv does not combine with --experimental-ring-attention: each replaces the stock full-attention cache with its own layout")
        }
        if promptCache.promptCacheMB == 0 {
            throw ValidationError("--experimental-paged-kv shares blocks leased from the prompt cache, which --prompt-cache-mb 0 turns off")
        }
    }
}
