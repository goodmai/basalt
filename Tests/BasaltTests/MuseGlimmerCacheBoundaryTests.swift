import MLX
import MLXLMCommon
import Testing
@testable import BasaltInference

@Suite("Muse Glimmer SWA position and restore bounds", .serialized)
struct MuseGlimmerCacheBoundaryTests {
    private static let limit = Int(Int32.max)

    @Test("Stock decode uses the requested window even when the ring holds more keys", arguments: [false, true])
    func decodeWindowFallback(wrapped: Bool) throws {
        let q = MLXArray.zeros([1, 2, 1, 64], dtype: .float32)
        let k = MLXArray.zeros([1, 1, 1, 64], dtype: .float32)
        let values: [Float] = wrapped ? [101, 103, 1, 3, 7] : [1, 3, 7]
        let prior = MLXArray(values.flatMap { Array(repeating: $0, count: 64) }).reshaped(1, 1, values.count, 64)
        let v = MLXArray.ones(like: k) * Float(9)
        for (window, expected) in [(0, 0), (1, 9), (2, 8), (4, 5), (8, 5)] {
            let cache = MuseGlimmerSWACache(window: 4, maxVerifyTokens: 0)
            _ = cache.update(keys: MLXArray.zeros(like: prior), values: prior)
            let (output, status) = MuseGlimmerGQAAttentionKernel.withTelemetryScope {
                MuseGlimmerGQAAttentionKernel.attendWithCacheUpdate(
                    queries: q, keys: k, values: v, cache: cache,
                    spec: MuseGlimmerGQAAttentionSpec(scale: 1, windowSize: window), mask: .none
                )
            }
            try #require(output.shape == q.shape)
            #expect(output.asArray(Float.self).allSatisfy { abs($0 - Float(expected)) < 1e-5 })
            #expect(status.splitKVHits == 0 && status.fallbackHits == 1)
            #expect(cache.offset == values.count + 1)
        }
    }

    @Test("Zero visible keys give a zero vector in the stock simple cache path")
    func zeroDecodeWindow() {
        let q = MLXArray.ones([1, 2, 1, 64], dtype: .float32)
        let kv = MLXArray.ones([1, 1, 1, 64], dtype: .float32)
        let cache = KVCacheSimple()
        let (output, status) = MuseGlimmerGQAAttentionKernel.withTelemetryScope {
            MuseGlimmerGQAAttentionKernel.attendWithCacheUpdate(
                queries: q, keys: kv, values: kv, cache: cache,
                spec: MuseGlimmerGQAAttentionSpec(scale: 1, windowSize: 0), mask: .none
            )
        }
        #expect(output.asArray(Float.self) == Array(repeating: Float(0), count: 128))
        #expect(status.splitKVHits == 0 && status.fallbackHits == 1)
        #expect(cache.offset == 1)
    }

    @Test("An invalid metadata pair leaves the previous window intact in either order", arguments: [false, true])
    func rejectMalformedRestore(metadataFirst: Bool) throws {
        let cache = MuseGlimmerSWACache(window: 4, maxVerifyTokens: 2)
        let prior = MLXArray.ones([1, 1, 4, 8], dtype: .float32)
        _ = cache.update(keys: prior, values: prior)
        let before = cache.keyPositions.asArray(Int32.self)
        let badMeta = [
            (Self.limit + 1, 2, 4), (Int.max, 2, 4), (8, Int.max, 4),
            (8, 0, 5), (8, 2, 3), (3, 2, 4), (-1, 2, 4)
        ]
        for (offset, reserve, count) in badMeta {
            let replacement = MLXArray.zeros([1, 1, count, 8], dtype: .float32)
            let meta = [cache.metaState[0], "4", String(reserve), String(offset), String(count)]
            let rejects = cache.rejectedMutationCount
            if metadataFirst { cache.metaState = meta }
            cache.state = [replacement, replacement]
            if !metadataFirst { cache.metaState = meta }
            #expect(cache.rejectedMutationCount > rejects)
            #expect(cache.offset == 4)
            #expect(cache.keyPositions.asArray(Int32.self) == before)
            let state = cache.state
            try #require(state.count == 2)
            for part in state { #expect(part.asArray(Float.self) == prior.asArray(Float.self)) }
        }
        let tail = MLXArray.zeros([1, 1, 1, 8], dtype: .float32)
        _ = cache.update(keys: tail, values: tail)
        #expect(cache.offset == 5)
    }

    @Test("Verify admission, append and trim agree at the Int32 boundary", arguments: [false, true])
    func lastPosition(metadataFirst: Bool) throws {
        let cache = MuseGlimmerSWACache(window: 4, maxVerifyTokens: 2)
        let kv = MLXArray.ones([1, 1, 4, 8], dtype: .float32)
        let meta = [cache.metaState[0], "4", "2", String(Self.limit - 1), "4"]
        if metadataFirst { cache.metaState = meta }
        cache.state = [kv, kv]
        if !metadataFirst { cache.metaState = meta }
        try #require(cache.offset == Self.limit - 1)
        for count in [2, Self.limit, Int.max] {
            #expect(!cache.isTrimmable(after: count))
            #expect(!cache.beginVerify(maxTokens: count))
        }
        let chunk = MLXArray.ones([1, 1, 2, 8], dtype: .float32)
        _ = cache.update(keys: chunk, values: chunk)
        #expect(cache.offset == Self.limit - 1)
        try #require(cache.isTrimmable(after: 1))
        try #require(cache.beginVerify(maxTokens: 1))
        let one = MLXArray.ones([1, 1, 1, 8], dtype: .float32)
        let view = try #require(cache.appendForDecode(keys: one, values: one))
        #expect(view.positions.queryPositions.asArray(Int32.self) == [Int32.max - 1])
        try #require(cache.commitVerify(retaining: 1))
        let finalPositions = cache.keyPositions.asArray(Int32.self)
        #expect(cache.offset == Self.limit)
        #expect(!cache.canBeginVerify(maxTokens: 1))
        #expect(cache.appendForDecode(keys: one, values: one) == nil)
        #expect(cache.keyPositions.asArray(Int32.self) == finalPositions)
        #expect(cache.trim(1) == 1)
        #expect(cache.isTrimmable(after: 1))
    }

    @Test("Capacity arithmetic stays representable without reserving storage")
    func boundedCapacity() {
        let large = MuseGlimmerSWACache(window: Int.max, maxVerifyTokens: Int.max)
        #expect(large.window == Self.limit)
        #expect(large.ringCapacity == Self.limit)
        #expect(large.innerState().isEmpty)
        let small = MuseGlimmerSWACache(window: 4, maxVerifyTokens: Int.max)
        #expect(small.ringCapacity == Self.limit)
        #expect(!small.isTrimmable(after: Int.max))
        #expect(!small.canBeginVerify(maxTokens: Int.max))
        #expect(small.innerState().isEmpty)
    }

    @Test("A wrapped Glimmer prefix keeps its own sliding state across divergent continuations")
    func wrappedPrefixIsolation() throws {
        let local = MuseGlimmerSWACache(window: 3, maxVerifyTokens: 2)
        let full = KVCacheSimple()
        let cache = PromptCache([local, full])
        let first = MLXArray((0 ..< 9).map(Float.init)).reshaped(1, 1, 9, 1)
        for layer in cache.layers { _ = layer.update(keys: first, values: first) }
        #expect(!cache.isSharable)
        try #require(cache.isHybrid)
        let saved = cache.snapshot(at: 9, state: nil)
        let prefix = try #require(RecurrentSnapshot(of: saved))
        #expect(prefix.layers.count == 1)
        let ring = try #require(prefix.layers[0] as? MuseGlimmerSWACache)
        #expect(ring !== local)
        let other = try #require(ring.copy() as? MuseGlimmerSWACache)
        let left = MLXArray([Float(10)]).reshaped(1, 1, 1, 1)
        let right = left * -1
        _ = local.update(keys: left, values: left)
        _ = other.update(keys: right, values: right)
        #expect(saved.isSnapshot(of: 9))
        #expect(!saved.isSnapshot(of: 10))
        let original = try #require(ring.chronologicalWindowKV())
        let positive = try #require(local.chronologicalWindowKV())
        let negative = try #require(other.chronologicalWindowKV())
        #expect(original.0.asArray(Float.self) == [6, 7, 8])
        #expect(original.1.asArray(Float.self) == [6, 7, 8])
        #expect(positive.1.asArray(Float.self) == [7, 8, 10])
        #expect(negative.1.asArray(Float.self) == [7, 8, -10])
    }
}
