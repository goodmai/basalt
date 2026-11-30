import Foundation
import BasaltCore
import MLXLMCommon

extension MLXInferenceEngine {
    var ringShards: Int? { modelFacts.ringApplies ? configuration.ringShards : nil }

    public var ringAttentionApplies: Bool { ringShards != nil }

    var ringAttentionYields: Bool {
        configuration.kvPrecision != nil || configuration.kvZones != nil || configuration.kvHeadSplit != nil
            || configuration.questTopK != nil || configuration.attentionBackend != .standard || kvRowRequested || configuration.mtp
    }

    func probeRingAttention() async {
        guard let shards = configuration.ringShards, let container = warmingContainer else { return }
        let epoch = modelEpoch
        let flag = "--experimental-ring-attention"
        guard !ringAttentionYields else {
            return logger.warn("\(flag) is off: it shards only the stock full-precision KV cache and does not combine with --kv-bits, --kv-zones, --kv-head-split, --quest-top-k, --attention-backend, the Gemma 4 K=V row flags or --mtp")
        }
        guard modelFacts.capabilities.allows(.quest) else {
            return logger.warn("\(flag) does not apply: a cache that owns full attention is not verified on this model family; the KV cache stays stock")
        }
        do {
            guard try await container.perform({ try ShardedKVCache.modelAttendsThroughShards($0.model) }) else {
                return logger.warn("\(flag) does not apply to this model: it has sliding-window, recurrent or latent-cache layers, or its attention reads the whole cache through cache.update (Gemma 4 does); the KV cache stays stock")
            }
        } catch {
            return logger.warn("\(flag) probe failed (\(error.localizedDescription)); the KV cache stays stock")
        }
        record(.learned(epoch) { $0.ringApplies = true })
        logger.info("Ring Attention (experimental, #1000 P1): each full-attention layer keeps its KV in \(shards) contiguous sequence shards in this process and merges per-shard partial attention with an exact online softmax; a multi-token step rebalances the shards, a decode step appends to the last one; sharded requests decode without speculative lookup, cache blend or batched rows")
    }
}
