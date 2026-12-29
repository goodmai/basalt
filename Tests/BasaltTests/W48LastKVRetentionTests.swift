import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("W48LastKVRetentionTests", .serialized)
struct W48LastKVRetentionTests {
    private static let heads = 2
    private static let headDim = 8

    static func makePositionalKV(
        startPos: Int,
        count: Int,
        batch: Int = 1,
        dtype: DType = .float32,
        tag: Float = 0
    ) -> (keys: MLXArray, values: MLXArray) {
        let kvHeads = heads
        let dim = headDim
        var kVals: [Float] = []
        var vVals: [Float] = []
        kVals.reserveCapacity(batch * kvHeads * count * dim)
        vVals.reserveCapacity(batch * kvHeads * count * dim)
        for b in 0 ..< batch {
            for h in 0 ..< kvHeads {
                for t in 0 ..< count {
                    let pos = startPos + t
                    for d in 0 ..< dim {
                        let base = tag + Float(b * 1000 + h * 100 + pos * 10 + d) * 0.25
                        kVals.append(base)
                        vVals.append(-base - 0.125)
                    }
                }
            }
        }
        let shape = [batch, kvHeads, count, dim]
        return (
            keys: MLXArray(kVals, shape).asType(dtype),
            values: MLXArray(vVals, shape).asType(dtype)
        )
    }

    static func makeAlignedKV(
        totalTokens: Int,
        boostedPositions: [Int: Float],
        tailDirection: [Float],
        kvHeads: Int = heads,
        dtype: DType = .float16
    ) -> (keys: MLXArray, values: MLXArray) {
        let dim = tailDirection.count
        var kVals: [Float] = []
        var vVals: [Float] = []
        kVals.reserveCapacity(kvHeads * totalTokens * dim)
        vVals.reserveCapacity(kvHeads * totalTokens * dim)
        for h in 0 ..< kvHeads {
            for pos in 0 ..< totalTokens {
                let scale = boostedPositions[pos] ?? -1.0
                for d in 0 ..< dim {
                    let kVal = scale * tailDirection[d]
                    kVals.append(kVal)
                    vVals.append(Float(h * 1000 + pos * 10 + d))
                }
            }
        }
        let shape = [1, kvHeads, totalTokens, dim]
        return (
            keys: MLXArray(kVals, shape).asType(dtype),
            values: MLXArray(vVals, shape).asType(dtype)
        )
    }

    static func bitIdentical(_ lhs: MLXArray, _ rhs: MLXArray) -> Bool {
        guard lhs.shape == rhs.shape, lhs.dtype == rhs.dtype else { return false }
        return all(lhs .== rhs).item(Bool.self)
    }

    static func greedyTokens(
        _ model: any LanguageModel,
        prompt: [Int],
        cache: [any KVCache],
        maxTokens: Int
    ) throws -> [Int] {
        let input = LMInput(tokens: MLXArray(prompt.map(Int32.init)))
        var iterator = try TokenIterator(
            input: input,
            model: model,
            cache: cache,
            parameters: GenerateParameters(maxTokens: maxTokens, temperature: 0)
        )
        var generated: [Int] = []
        while let token = iterator.next() {
            generated.append(token)
        }
        return generated
    }

    static func assertRoPEOffsetEquals(_ cache: LastKVSelectiveRetentionCache, expected: Int) {
        if case .scalar(let actual) = cache.ropeOffset {
            #expect(actual == expected)
        } else {
            Issue.record("Expected scalar RoPEOffset(\(expected)), got \(cache.ropeOffset)")
        }
    }

    @Test(
        "Full-budget LastKVSelectiveRetentionCache is 100% bit-identical to KVCacheSimple across prefill and incremental decode",
        arguments: [DType.float16, .bfloat16, .float32]
    )
    func fullBudgetBitExactParityAgainstKVCacheSimple(dtype: DType) throws {
        let config = try LastKVSelectiveRetentionConfig(sinkCount: 4, recentWindow: 8, maxBudget: 32)
        let retention = LastKVSelectiveRetentionCache(config: config)
        let baseline = KVCacheSimple()
        let schedule = [6, 5, 1, 1, 4, 1, 1, 3, 1, 9]
        var cursor = 0
        for count in schedule {
            let chunk = Self.makePositionalKV(startPos: cursor, count: count, dtype: dtype)
            let (retK, retV) = retention.update(keys: chunk.keys, values: chunk.values)
            let (baseK, baseV) = baseline.update(keys: chunk.keys, values: chunk.values)
            cursor += count
            #expect(Self.bitIdentical(retK, baseK))
            #expect(Self.bitIdentical(retV, baseV))
            #expect(retention.offset == baseline.offset)
            #expect(retention.storedCount == cursor)
            #expect(retention.evictedCount == 0)
            #expect(retention.isTrimmable)
            #expect(retention.retainedPositions == Array(0 ..< cursor))
            Self.assertRoPEOffsetEquals(retention, expected: cursor)
        }
        let retState = retention.state
        let baseState = baseline.state
        try #require(retState.count == 2 && baseState.count == 2)
        #expect(Self.bitIdentical(retState[0], baseState[0]))
        #expect(Self.bitIdentical(retState[1], baseState[1]))
    }
}

extension W48LastKVRetentionTests {
    @Test("TinyModel full-budget greedy decode matches stock KVCacheSimple token-for-token and bounded decode enforces maxBudget")
    func tinyModelFullBudgetParityAndBoundedDecode() throws {
        let model = try TinyModel.make(.qwen3Small)
        let prompt = (0 ..< 16).map { 1 + ($0 * 17 + 3) % 61 }

        let fullConfig = try LastKVSelectiveRetentionConfig(sinkCount: 4, recentWindow: 8, maxBudget: 64)
        let stock = try Self.greedyTokens(model, prompt: prompt, cache: try model.newCache(parameters: nil), maxTokens: 10)
        let fullCaches = LastKVSelectiveRetentionCache.replacingFullAttention(try model.newCache(parameters: nil), config: fullConfig)
        let fullRetention = try Self.greedyTokens(model, prompt: prompt, cache: fullCaches, maxTokens: 10)
        #expect(stock.count == 10)
        #expect(fullRetention == stock)
        for cache in fullCaches.compactMap({ $0 as? LastKVSelectiveRetentionCache }) {
            #expect(cache.evictedCount == 0)
            #expect(cache.storedCount == cache.offset)
        }

        let tightConfig = try LastKVSelectiveRetentionConfig(sinkCount: 2, recentWindow: 4, maxBudget: 10, observationWindow: 2)
        let tightCaches = LastKVSelectiveRetentionCache.replacingFullAttention(try model.newCache(parameters: nil), config: tightConfig)
        let bounded = try Self.greedyTokens(model, prompt: prompt, cache: tightCaches, maxTokens: 10)
        #expect(bounded.count == 10)
        let layers = tightCaches.compactMap { $0 as? LastKVSelectiveRetentionCache }
        #expect(!layers.isEmpty)
        for layer in layers {
            #expect(layer.evictedCount > 0)
            #expect(layer.storedCount <= tightConfig.maxBudget)
            #expect(layer.storedCount + layer.evictedCount == layer.offset)
            #expect(Array(layer.retainedPositions.prefix(2)) == [0, 1])
            #expect(zip(layer.retainedPositions, layer.retainedPositions.dropFirst()).allSatisfy { $0 < $1 })
            Self.assertRoPEOffsetEquals(layer, expected: layer.offset)
        }
    }

    @Test("Budget-constrained eviction preserves sinks, recent window, and top-k last-query/last-layer middle tokens in ascending RoPE order")
    func budgetConstrainedEvictionPreservesSinkRecentAndTopMiddleInAscendingOrder() throws {
        let config = try LastKVSelectiveRetentionConfig(sinkCount: 3, recentWindow: 4, maxBudget: 10)
        let total = 18
        let direction: [Float] = [1, 0, 0, 0, 0, 0, 0, 0]
        let boosted: [Int: Float] = [5: 6.0, 9: 8.5, 12: 7.2, 14: 1.0, 15: 1.0, 16: 1.0, 17: 1.0]
        let kv = Self.makeAlignedKV(totalTokens: total, boostedPositions: boosted, tailDirection: direction, dtype: .float16)

        let queryCache = LastKVSelectiveRetentionCache(config: config)
        let gqaQuery = MLXArray(Array(repeating: direction, count: 4).flatMap { $0 }, [1, 4, 1, 8]).asType(.float16)
        _ = queryCache.update(keys: kv.keys, values: kv.values, queries: gqaQuery)
        let expectedPositions = [0, 1, 2, 5, 9, 12, 14, 15, 16, 17]
        #expect(queryCache.retainedPositions == expectedPositions)
        #expect(queryCache.storedCount == config.maxBudget)
        #expect(queryCache.evictedCount == total - config.maxBudget)
        #expect(queryCache.offset == total)
        #expect(!queryCache.isTrimmable)
        Self.assertRoPEOffsetEquals(queryCache, expected: total)
        let gather = MLXArray(expectedPositions.map(Int32.init))
        #expect(Self.bitIdentical(queryCache.state[0], kv.keys.take(gather, axis: 2)))
        #expect(Self.bitIdentical(queryCache.state[1], kv.values.take(gather, axis: 2)))

        let tailProxyCache = LastKVSelectiveRetentionCache(config: config)
        _ = tailProxyCache.update(keys: kv.keys, values: kv.values)
        #expect(tailProxyCache.retainedPositions == expectedPositions)
        #expect(Self.bitIdentical(tailProxyCache.state[0], kv.keys.take(gather, axis: 2)))

        let importanceCache = LastKVSelectiveRetentionCache(config: config)
        var scores = Array(repeating: Float(0.05), count: total)
        scores[4] = .nan
        scores[6] = 100.0
        scores[11] = 100.0
        scores[13] = 250.0
        scores[8] = 100.0
        importanceCache.recordLastLayerImportance(MLXArray(scores))
        _ = importanceCache.update(keys: kv.keys, values: kv.values)
        #expect(importanceCache.retainedPositions == [0, 1, 2, 8, 11, 13, 14, 15, 16, 17])
        let expectedPlan = try #require(importanceCache.lastPlan)
        #expect(expectedPlan.sinkPositions == [0, 1, 2])
        #expect(expectedPlan.middlePositions == [8, 11, 13])
        #expect(expectedPlan.recentPositions == [14, 15, 16, 17])
    }

    @Test("updateAndAttend with GQA queries matches FP32 last-query attention importance and exact SDPA output")
    func updateAndAttendGQAUsesRealQueriesForImportance() throws {
        let config = try LastKVSelectiveRetentionConfig(sinkCount: 2, recentWindow: 2, maxBudget: 6, observationWindow: 2)
        let direction: [Float] = [0, 1, 0, 0, 0, 0, 0, 0]
        let kv = Self.makeAlignedKV(
            totalTokens: 10,
            boostedPositions: [3: 9.0, 6: 7.5, 8: 0.5, 9: 0.5],
            tailDirection: direction,
            dtype: .float16
        )
        let qRows = (0 ..< 4 * 10).flatMap { _ in direction }
        let queries = MLXArray(qRows, [1, 4, 10, 8]).asType(.float16)
        let scale = 1.0 / Float(8).squareRoot()

        let cache = LastKVSelectiveRetentionCache(config: config)
        let mask = cache.makeMask(n: 10, windowSize: nil, returnArray: false)
        let attended = cache.updateAndAttend(queries: queries, keys: kv.keys, values: kv.values, scale: scale, mask: mask)
        let reference = MLXFast.scaledDotProductAttention(queries: queries, keys: kv.keys, values: kv.values, scale: scale, mask: .causal)
        #expect(Self.bitIdentical(attended, reference))
        #expect(cache.retainedPositions == [0, 1, 3, 6, 8, 9])
    }
}

extension W48LastKVRetentionTests {
    @Test(
        "Multi-token (>1 token/step) updates enforce maxBudget, mask width alignment, and RoPE monotonicity",
        arguments: [
            [16, 4, 4, 3, 5, 1, 6],
            [3, 7, 11, 2, 9, 4, 8],
            [25, 6, 1, 5, 2],
        ]
    )
    func multiTokenEvictionSafetyAndMaskWidthParity(chunks: [Int]) throws {
        let config = try LastKVSelectiveRetentionConfig(sinkCount: 2, recentWindow: 4, maxBudget: 10, observationWindow: 2)
        let cache = LastKVSelectiveRetentionCache(config: config)
        var seen = 0
        for count in chunks {
            let priorStored = cache.storedCount
            let arrayMask = cache.makeMask(n: count, windowSize: nil, returnArray: true)
            let symbolicMask = cache.makeMask(n: count, windowSize: nil, returnArray: false)
            let chunk = Self.makePositionalKV(startPos: seen, count: count, dtype: .float16)
            let (handedK, handedV) = cache.update(keys: chunk.keys, values: chunk.values)
            seen += count

            #expect(handedK.dim(2) == priorStored + count)
            #expect(handedV.dim(2) == priorStored + count)
            if count == 1 {
                if case .none = arrayMask {} else { Issue.record("Expected .none mask for single token") }
            } else {
                if case .array(let maskArr) = arrayMask, case .causal = symbolicMask {
                    #expect(maskArr.dim(-1) == handedK.dim(2))
                    let expectedMask = createCausalMask(n: count, offset: priorStored)
                    #expect(all(maskArr .== expectedMask).item(Bool.self))
                } else {
                    Issue.record("Expected .array and .causal masks for chunk size \(count)")
                }
            }

            #expect(cache.offset == seen)
            #expect(cache.storedCount <= config.maxBudget)
            #expect(cache.storedCount + cache.evictedCount == seen)
            #expect(cache.retainedPositions.count == cache.storedCount)
            #expect(zip(cache.retainedPositions, cache.retainedPositions.dropFirst()).allSatisfy { $0 < $1 })
            Self.assertRoPEOffsetEquals(cache, expected: seen)

            let expectedSinks = Array(0 ..< min(config.sinkCount, seen))
            #expect(Array(cache.retainedPositions.prefix(expectedSinks.count)) == expectedSinks)
            if seen >= config.recentWindow {
                let expectedRecent = Array((seen - config.recentWindow) ..< seen)
                #expect(Array(cache.retainedPositions.suffix(config.recentWindow)) == expectedRecent)
            }
        }
        #expect(cache.evictedCount > 0)
        #expect(cache.compactionCount > 0)
    }

    @Test("Deep copy enforces strict 2-secret isolation (SECRET_A vs SECRET_B zero bleed) before and after eviction")
    func deepCopyTwoSecretIsolationZeroBleed() throws {
        let config = try LastKVSelectiveRetentionConfig(sinkCount: 2, recentWindow: 4, maxBudget: 10)
        let base = LastKVSelectiveRetentionCache(config: config)
        let prefix = Self.makePositionalKV(startPos: 0, count: 6, dtype: .float32, tag: 0)
        _ = base.update(keys: prefix.keys, values: prefix.values)
        let baseSnapshotK = MLX.contiguous(base.state[0])
        let baseSnapshotV = MLX.contiguous(base.state[1])
        eval(baseSnapshotK, baseSnapshotV)

        let branchA = try #require(base.copy() as? LastKVSelectiveRetentionCache)
        let branchB = try #require(base.copy() as? LastKVSelectiveRetentionCache)
        #expect(branchA !== base && branchB !== base && branchA !== branchB)

        let secretA = Self.makePositionalKV(startPos: 6, count: 10, dtype: .float32, tag: 10_000)
        let secretB = Self.makePositionalKV(startPos: 6, count: 10, dtype: .float32, tag: -20_000)
        _ = branchA.update(keys: secretA.keys, values: secretA.values)
        _ = branchB.update(keys: secretB.keys, values: secretB.values)

        #expect(base.offset == 6 && base.storedCount == 6 && base.evictedCount == 0)
        #expect(Self.bitIdentical(base.state[0], baseSnapshotK))
        #expect(Self.bitIdentical(base.state[1], baseSnapshotV))

        let postForkBase = Self.makePositionalKV(startPos: 6, count: 3, dtype: .float32, tag: 50_000)
        _ = base.update(keys: postForkBase.keys, values: postForkBase.values)

        let aKeys = branchA.state[0][.ellipsis, 2..., 0...].asArray(Float.self)
        let bKeys = branchB.state[0][.ellipsis, 2..., 0...].asArray(Float.self)
        let aVals = branchA.state[1][.ellipsis, 2..., 0...].asArray(Float.self)
        let bVals = branchB.state[1][.ellipsis, 2..., 0...].asArray(Float.self)
        #expect(aKeys.allSatisfy { $0 >= 0 && $0 < 40_000 })
        #expect(bKeys.allSatisfy { $0 <= 1000 })
        #expect(aKeys.contains { $0 >= 10_000 })
        #expect(bKeys.contains { $0 <= -10_000 })
        #expect(aVals.contains { $0 <= -10_000 } && !aVals.contains { $0 >= 10_000 })
        #expect(bVals.contains { $0 >= 10_000 } && !bVals.contains { $0 <= -10_000 })
        #expect(branchA.offset == 16 && branchB.offset == 16)
        #expect(Self.bitIdentical(branchA.state[0][.ellipsis, ..<2, 0...], baseSnapshotK[.ellipsis, ..<2, 0...]))
        #expect(Self.bitIdentical(branchB.state[0][.ellipsis, ..<2, 0...], baseSnapshotK[.ellipsis, ..<2, 0...]))

        let branchATrimmed = branchA.trim(2)
        #expect(branchATrimmed == 2)
        #expect(branchA.offset == 14)
        #expect(branchB.offset == 16)
    }

    @Test("TinyModel forked LastKVSelectiveRetentionCache branches isolate SECRET_A and SECRET_B across eviction and decode")
    func tinyModelTwoSecretForkIsolation() throws {
        let model = try TinyModel.make(.qwen3Small)
        let modelConfig = try LastKVSelectiveRetentionConfig(sinkCount: 2, recentWindow: 4, maxBudget: 12)
        let sharedPrompt = [1, 2, 3, 4, 5, 6]
        let secretA = [7, 8, 9, 10, 11, 12, 13, 14]
        let secretB = [21, 22, 23, 24, 25, 26, 27, 28]
        let probe = [3]

        func forwardTokens(_ tokens: [Int], cache: [any KVCache]) -> MLXArray {
            let input = LMInput.Text(tokens: MLXArray(tokens.map(Int32.init)).reshaped(1, -1))
            let output = model(input, cache: cache, state: nil)
            eval(output.logits)
            return output.logits
        }

        let sharedCaches = LastKVSelectiveRetentionCache.replacingFullAttention(
            try model.newCache(parameters: nil),
            config: modelConfig
        )
        _ = forwardTokens(sharedPrompt, cache: sharedCaches)
        let forkA = sharedCaches.map { $0.copy() }
        let forkB = sharedCaches.map { $0.copy() }

        let prefA = forwardTokens(secretA, cache: forkA)
        let prefB = forwardTokens(secretB, cache: forkB)
        let decA = forwardTokens(probe, cache: forkA)
        let decB = forwardTokens(probe, cache: forkB)

        let freshA = LastKVSelectiveRetentionCache.replacingFullAttention(try model.newCache(parameters: nil), config: modelConfig)
        _ = forwardTokens(sharedPrompt, cache: freshA)
        let refPrefA = forwardTokens(secretA, cache: freshA)
        let refDecA = forwardTokens(probe, cache: freshA)

        let freshB = LastKVSelectiveRetentionCache.replacingFullAttention(try model.newCache(parameters: nil), config: modelConfig)
        _ = forwardTokens(sharedPrompt, cache: freshB)
        let refPrefB = forwardTokens(secretB, cache: freshB)
        let refDecB = forwardTokens(probe, cache: freshB)

        #expect(Self.bitIdentical(prefA, refPrefA) && Self.bitIdentical(decA, refDecA))
        #expect(Self.bitIdentical(prefB, refPrefB) && Self.bitIdentical(decB, refDecB))
        #expect(!Self.bitIdentical(decA, decB))
    }
}

extension W48LastKVRetentionTests {
    @Test("trim(_:) achieves bit-exact rollback parity before eviction and safe contiguous-tail rollback after eviction")
    func trimRollbackParityPreAndPostEviction() throws {
        let config = try LastKVSelectiveRetentionConfig(sinkCount: 2, recentWindow: 4, maxBudget: 12)
        let cache = LastKVSelectiveRetentionCache(config: config)
        let reference = KVCacheSimple()

        let first = Self.makePositionalKV(startPos: 0, count: 6, dtype: .float32)
        _ = cache.update(keys: first.keys, values: first.values)
        _ = reference.update(keys: first.keys, values: first.values)
        #expect(cache.isTrimmable && cache.isTrimmable(after: 6) && !cache.isTrimmable(after: 7))

        let draft = Self.makePositionalKV(startPos: 6, count: 4, dtype: .float32, tag: 500)
        _ = cache.update(keys: draft.keys, values: draft.values)
        _ = reference.update(keys: draft.keys, values: draft.values)
        #expect(cache.trim(4) == reference.trim(4))
        #expect(cache.offset == 6 && cache.storedCount == 6 && cache.retainedPositions == [0, 1, 2, 3, 4, 5])
        Self.assertRoPEOffsetEquals(cache, expected: 6)

        let accepted = Self.makePositionalKV(startPos: 6, count: 3, dtype: .float32, tag: 100)
        let (retK, retV) = cache.update(keys: accepted.keys, values: accepted.values)
        let (refK, refV) = reference.update(keys: accepted.keys, values: accepted.values)
        #expect(Self.bitIdentical(retK, refK) && Self.bitIdentical(retV, refV))

        #expect(cache.trim(99) == 9)
        #expect(cache.offset == 0 && cache.storedCount == 0 && cache.state.isEmpty && cache.innerState().isEmpty)

        let overflow = Self.makePositionalKV(startPos: 0, count: 18, dtype: .float32)
        var scores = Array(repeating: Float(0.1), count: 18)
        for pos in [2, 3, 4, 5, 6, 7] { scores[pos] = Float(pos) }
        _ = cache.update(keys: overflow.keys, values: overflow.values, importanceScores: MLXArray(scores))
        #expect(!cache.isTrimmable && !cache.isTrimmable(after: 0))
        #expect(cache.retainedPositions == [0, 1, 2, 3, 4, 5, 6, 7, 14, 15, 16, 17])

        #expect(cache.trim(2) == 2)
        #expect(cache.offset == 16 && cache.storedCount == 10 && cache.evictedCount == 6)
        #expect(cache.retainedPositions == [0, 1, 2, 3, 4, 5, 6, 7, 14, 15])
        Self.assertRoPEOffsetEquals(cache, expected: 16)

        #expect(cache.trim(10) == 2)
        #expect(cache.offset == 14 && cache.storedCount == 8 && cache.evictedCount == 6)
        #expect(cache.retainedPositions == [0, 1, 2, 3, 4, 5, 6, 7])
        #expect(cache.trim(1) == 0)

        let resume = Self.makePositionalKV(startPos: 14, count: 2, dtype: .float32)
        _ = cache.update(keys: resume.keys, values: resume.values)
        #expect(cache.offset == 16 && cache.storedCount == 10)
        #expect(cache.retainedPositions == [0, 1, 2, 3, 4, 5, 6, 7, 14, 15])
    }

    @Test("state and metaState round-trip cleanly in both assignment orders and config validation fails closed")
    func stateMetaStateRoundTripAndConfigValidation() throws {
        let config = try LastKVSelectiveRetentionConfig(sinkCount: 2, recentWindow: 3, maxBudget: 8)
        let source = LastKVSelectiveRetentionCache(config: config)
        let kv = Self.makePositionalKV(startPos: 0, count: 14, dtype: .float16)
        _ = source.update(keys: kv.keys, values: kv.values)

        let restoredA = LastKVSelectiveRetentionCache(config: config)
        restoredA.state = source.state
        restoredA.metaState = source.metaState
        #expect(restoredA.offset == source.offset && restoredA.evictedCount == source.evictedCount)
        #expect(restoredA.retainedPositions == source.retainedPositions)
        #expect(Self.bitIdentical(restoredA.state[0], source.state[0]))
        #expect(Self.bitIdentical(restoredA.state[1], source.state[1]))

        let restoredB = LastKVSelectiveRetentionCache(config: config)
        restoredB.metaState = source.metaState
        restoredB.state = source.state
        #expect(restoredB.offset == source.offset && restoredB.evictedCount == source.evictedCount)
        #expect(restoredB.retainedPositions == source.retainedPositions)
        #expect(Self.bitIdentical(restoredB.state[0], source.state[0]))

        restoredB.metaState = ["wrong-version", "2", "3", "8", "1", "10", "2", "1", "0,1,2,3,4,5,6,7"]
        restoredB.metaState = ["lastkv-retention-v1", "2", "3", "99", "1", "10", "2", "1", "0,1,2,3,4,5,6,7"]
        restoredB.metaState = ["lastkv-retention-v1", "2", "3", "8", "1", "14", "\(Int.max)", "1", "0,1,2,3,4,5,6,7"]
        #expect(restoredB.offset == source.offset && restoredB.retainedPositions == source.retainedPositions)

        let encoded = try JSONEncoder().encode(config)
        #expect(try JSONDecoder().decode(LastKVSelectiveRetentionConfig.self, from: encoded) == config)
        let badJSON = Data("{\"sinkCount\":5,\"recentWindow\":5,\"maxBudget\":8,\"observationWindow\":1}".utf8)
        #expect(throws: Error.self) { _ = try JSONDecoder().decode(LastKVSelectiveRetentionConfig.self, from: badJSON) }

        let lastKVConfig = try LastKVCacheTests.makeConfig(layers: 2, chunkSize: 8, maxPositionEmbeddings: 64)
        let derived = try LastKVSelectiveRetentionConfig.forLastKV(lastKVConfig, sinkCount: 2)
        #expect(derived.sinkCount == 2 && derived.maxBudget == 16 && derived.recentWindow == 8 && derived.middleBudget == 6)

        #expect(throws: BasaltError.self) { _ = try LastKVSelectiveRetentionConfig(sinkCount: -1, recentWindow: 4, maxBudget: 8) }
        #expect(throws: BasaltError.self) { _ = try LastKVSelectiveRetentionConfig(sinkCount: 4, recentWindow: 5, maxBudget: 8) }
        #expect(throws: BasaltError.self) { _ = try LastKVSelectiveRetentionConfig(sinkCount: 0, recentWindow: 0, maxBudget: 0) }
        #expect(throws: BasaltError.self) { _ = try LastKVSelectiveRetentionConfig(sinkCount: 1, recentWindow: 1, maxBudget: 4, observationWindow: 0) }
    }
}

extension W48LastKVRetentionTests {
    @Test("Derived budgets and restored compaction counters must be reachable before arithmetic")
    func rejectImpossibleBudgetAndCounters() throws {
        let model = try LastKVCacheTests.makeConfig(layers: 2, chunkSize: 8, maxPositionEmbeddings: 64)
        for budget in [Int.min, Int.min + 1, -1, 0, 3, Int.max] {
            #expect(throws: BasaltError.self) {
                _ = try LastKVSelectiveRetentionConfig.forLastKV(model, maxBudget: budget)
            }
        }
        let config = try LastKVSelectiveRetentionConfig(sinkCount: 1, recentWindow: 3, maxBudget: 4)
        let source = LastKVSelectiveRetentionCache(config: config)
        let kv = Self.makePositionalKV(startPos: 0, count: 5)
        _ = source.update(keys: kv.keys, values: kv.values)
        let valid = source.metaState
        #expect(source.compactionCount == 1 && source.evictedCount == 1)
        for count in [Int.max, 2, 0, -1] {
            var invalid = valid
            invalid[7] = String(count)
            source.metaState = invalid
            try #require(source.metaState == valid)
            let pending = LastKVSelectiveRetentionCache(config: config)
            pending.metaState = invalid
            pending.state = source.state
            #expect(pending.compactionCount == 0 && pending.evictedCount == 0)
        }
        let more = Self.makePositionalKV(startPos: 5, count: 2)
        _ = source.update(keys: more.keys, values: more.values)
        #expect(source.compactionCount == 2 && source.evictedCount == 3)
    }
}
