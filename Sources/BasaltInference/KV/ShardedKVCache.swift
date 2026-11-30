import Foundation
import MLX
import MLXLMCommon

protocol RingPartialTransport {
    func gathered(_ local: [RingAttentionCore.Partial]) -> [RingAttentionCore.Partial]
}

struct InProcessRingTransport: RingPartialTransport {
    func gathered(_ local: [RingAttentionCore.Partial]) -> [RingAttentionCore.Partial] { local }
}

final class ShardedKVCache: KVCacheAttentionProtocol {
    let shardCount: Int
    let transport: any RingPartialTransport
    private var shards: [KVCacheSimple]
    private(set) var materializedForCaller = false
    private(set) var mergedSteps = 0
    private(set) var denseSteps = 0

    init(shards: Int, transport: any RingPartialTransport = InProcessRingTransport()) {
        precondition(shards >= 1, "a ring has at least one shard")
        shardCount = shards
        self.transport = transport
        self.shards = (0 ..< shards).map { _ in KVCacheSimple() }
    }

    static func replacingFullAttention(_ caches: [any KVCache], shards: Int) -> [any KVCache] {
        caches.map { cache -> any KVCache in
            guard type(of: cache) == KVCacheSimple.self else { return cache }
            let sharded = ShardedKVCache(shards: shards)
            sharded.state = cache.state
            return sharded
        }
    }

    static func modelAttendsThroughShards(_ model: any LanguageModel) throws -> Bool {
        let caches = replacingFullAttention(try model.newCache(parameters: nil), shards: 2)
        let sharded = caches.compactMap { $0 as? ShardedKVCache }
        guard !sharded.isEmpty, sharded.count == caches.count, !model.usesLatentMLACache else { return false }
        _ = model(LMInput.Text(tokens: MLXArray([Int32(0)]).reshaped(1, 1)), cache: caches, state: nil)
        return sharded.allSatisfy { !$0.materializedForCaller && $0.offset == 1 }
    }

    var offset: Int { shards.reduce(0) { $0 + $1.offset } }
    var maxSize: Int? { nil }
    var isTrimmable: Bool { true }
    var shardSizes: [Int] { shards.map(\.offset) }

    func innerState() -> [MLXArray] { shards.flatMap { $0.innerState() } }

    var state: [MLXArray] {
        get {
            let held = shards.filter { $0.offset > 0 }.map(\.state)
            guard let first = held.first else { return [] }
            return held.count == 1 ? first : first.indices.map { part in concatenated(held.map { $0[part] }, axis: 2) }
        }
        set { adopt(newValue) }
    }

    var metaState: [String] {
        get { [""] }
        set { precondition(newValue == [""], "ShardedKVCache keeps the stock KV cache's empty meta state") }
    }

    func updateAndAttend(
        queries: MLXArray, keys: MLXArray, values: MLXArray, scale: Float,
        mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> MLXArray {
        append(keys: keys, values: values)
        let total = offset
        guard RingAttentionCore.covers(mask, keys: total) else {
            denseSteps += 1
            let whole = state
            return MLXFast.scaledDotProductAttention(queries: queries, keys: whole[0], values: whole[1], scale: scale, mask: mask)
        }
        var partials: [RingAttentionCore.Partial] = []
        var start = 0
        for shard in shards where shard.offset > 0 {
            let range = start ..< (start + shard.offset)
            start = range.upperBound
            let held = shard.state
            partials.append(RingAttentionCore.partial(
                queries: queries, keys: held[0], values: held[1], scale: scale,
                mask: RingAttentionCore.shardMask(mask, queries: queries.dim(2), shard: range, total: total)))
        }
        mergedSteps += 1
        return RingAttentionCore.merge(transport.gathered(partials)).output
    }

    func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        materializedForCaller = true
        append(keys: keys, values: values)
        let whole = state
        return (whole[0], whole[1])
    }

    @discardableResult
    func trim(_ n: Int) -> Int {
        let trimmed = max(0, min(n, offset))
        var remaining = trimmed
        for shard in shards.reversed() where remaining > 0 {
            remaining -= shard.trim(remaining)
        }
        return trimmed
    }

    func makeMask(n: Int, windowSize: Int?, returnArray: Bool) -> MLXFast.ScaledDotProductAttentionMaskMode {
        if n == 1 { return .none }
        guard returnArray || windowSize.map({ n > $0 }) == true else { return .causal }
        return .array(createCausalMask(n: n, offset: offset, windowSize: windowSize))
    }

    func copy() -> any KVCache {
        let copied = ShardedKVCache(shards: shardCount, transport: transport)
        copied.shards = shards.map { shard in
            guard let duplicate = shard.copy() as? KVCacheSimple else {
                preconditionFailure("KVCacheSimple copies to its own type")
            }
            return duplicate
        }
        (copied.materializedForCaller, copied.mergedSteps, copied.denseSteps) = (materializedForCaller, mergedSteps, denseSteps)
        return copied
    }

    private func append(keys: MLXArray, values: MLXArray) {
        _ = shards[shardCount - 1].update(keys: keys, values: values)
        if keys.dim(2) > 1 { adopt(state) }
    }

    private func adopt(_ whole: [MLXArray]) {
        shards = (0 ..< shardCount).map { _ in KVCacheSimple() }
        guard whole.count == 2, whole[0].dim(2) > 0 else { return }
        for (shard, range) in zip(shards, RingAttentionCore.split(whole[0].dim(2), into: shardCount)) where !range.isEmpty {
            shard.state = [whole[0][.ellipsis, range, 0...], whole[1][.ellipsis, range, 0...]]
        }
    }
}
