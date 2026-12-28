import BasaltCore
import MLX
import MLXLMCommon
import Testing
@testable import BasaltInference

@Suite("LastKV generation and cache ownership", .serialized)
struct LastKVLanguageModelTests {
    @Test("Chunked greedy generation agrees with eager full-prefix logits", arguments: [1, 2, 5])
    func greedy(limit: Int) throws {
        let model = try #require(try TinyModel.make(.lastKV) as? LastKVModel)
        var prefix = (0 ..< 11).map { Int32(1 + 3 * $0) }
        let input = LMInput(tokens: MLXArray(prefix))
        let params = GenerateParameters(maxTokens: limit, temperature: 0, prefill: .init(stepSize: 3))
        let cache = try model.newCache(parameters: params)
        let actual = Array(try TokenIterator(input: input, model: model, cache: cache, parameters: params))
        try #require(actual.count == limit)
        for token in actual {
            let ids = MLXArray(prefix, [1, prefix.count])
            let logits = LastKVModelParityTests.eagerReferenceForward(model: model, inputIds: ids)
            let expected = argMax(logits[0, -1], axis: -1).item(Int.self)
            #expect(token == expected)
            prefix.append(Int32(expected))
        }
        #expect(cache.allSatisfy { $0.offset == prefix.count })
    }

    @Test("Forked prompts can diverge across a promotion without mutating their source")
    func forkPrompt() throws {
        let model = try #require(try TinyModel.make(.lastKV) as? LastKVModel)
        let cache = try model.newCache(parameters: nil)
        let prefix: [Int32] = [8, 2, 3, 5, 6, 8, 7]
        eval(model(MLXArray(prefix), cache: cache))
        let prompt = PromptCache(cache)
        try #require(prompt.isHybrid)
        let frozen = prompt.snapshot(at: prefix.count, state: nil)
        try #require(frozen.isSnapshot(of: prefix.count))
        #expect(!frozen.isSnapshot(of: prefix.count - 1))
        let fork = frozen.layers
        let forkSequence = try #require(try model.sequenceCache(fork))
        let original = try #require(try model.sequenceCache(cache))
        #expect(forkSequence !== original)
        for (next, branch) in [(Int32(12), fork), (Int32(33), cache)] {
            let tail: [Int32] = [next, 7]
            let inputs = MLXArray(prefix + tail, [1, prefix.count + tail.count])
            let eager = LastKVModelParityTests.eagerReferenceForward(model: model, inputIds: inputs)
            let actual = model(MLXArray(tail), cache: branch)
            try #require(actual.shape == [1, 2, model.vocabularySize])
            #expect(max(abs(actual - eager[0..., 7..., 0...])).item(Float.self) < 1e-4)
            #expect(branch.allSatisfy { $0.offset == 9 })
            if next == 12 {
                #expect(cache.allSatisfy { $0.offset == 7 })
            }
        }
    }

    @Test("Reject invalid adapters and malformed prompts before prefill")
    func ownerChecks() throws {
        let model = try #require(try TinyModel.make(.lastKV) as? LastKVModel)
        let a = try model.newCache(parameters: nil)
        let b = try model.newCache(parameters: nil)
        try #require(a.count == 3 && b.count == 3)
        let input = LMInput(tokens: MLXArray([Int32(3), 8, 7, 5, 1]))
        for cache in [Array(a.dropLast()), [a[0], b[1], a[2]], [a[0], a[2], a[1]], [a[0], a[1], a[1]]] {
            #expect(throws: BasaltError.self) {
                try model.prepare(input, cache: cache, state: nil, prefill: .init(stepSize: 2))
            }
        }
        for tokens in [MLXArray.zeros([0], dtype: .int32), MLXArray.ones([2, 2], dtype: .int32), MLXArray([Float(1)])] {
            #expect(throws: BasaltError.self) {
                try model.prepare(LMInput(tokens: tokens), cache: a, state: nil, prefill: .init(stepSize: 1))
            }
        }
        #expect((a + b).allSatisfy { $0.offset == 0 })
    }

    @Test("Honor partial KV compatibility and reject unsupported strict requests")
    func nativeCacheOnly() throws {
        let model = try TinyModel.make(.lastKV)
        var params = GenerateParameters()
        params.maxKVSize = 128
        #expect(throws: BasaltError.self) { try model.newCache(parameters: params) }
        params.maxKVSize = 0
        #expect(throws: KVCacheConfigurationError.self) { try model.newCache(parameters: params) }
        params.maxKVSize = nil
        params.kvBits = 4
        #expect(try model.newCache(parameters: params).count == 3)
        params.kvBits = nil
        params.kvCache = KVCacheConfiguration(strategy: .affine(try .init(bits: 4)))
        #expect(throws: BasaltError.self) { try model.newCache(parameters: params) }
        params.kvCache?.compatibility = .allowPartial
        let fallback = try model.newCache(parameters: params)
        #expect(fallback.count == 3 && fallback.allSatisfy { $0 is LastKVLayerCacheAdapter })
    }
}
