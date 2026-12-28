import BasaltCore
import MLX
import MLXLMCommon
import Testing
@testable import BasaltInference

private struct NoOpLogitProcessor: LogitProcessor {
    mutating func prompt(_ prompt: MLXArray) {}
    func process(logits: MLXArray) -> MLXArray { logits }
    mutating func didSample(token: MLXArray) {}
}

private final class NoOpForwardProbe: ForwardProbe {
    func residual(layer: Int, _ hidden: MLXArray) -> MLXArray { hidden }
    func attentionWeights(layer: Int, _ weights: MLXArray) {}
    func wantsAttention(layer: Int) -> Bool { false }
    func headMask(layer: Int) -> MLXArray? { nil }
    func routerLogits(layer: Int, _ logits: MLXArray) {}
    func expertMask(layer: Int) -> MLXArray? { nil }
}

@Suite("Qwen4 repeated prompts and first-token scheduling", .serialized)
struct Qwen4RepeatPrefixTests {
    @Test("The resolved loop settings and both budgets gate repeat snapshots")
    func admission() {
        var config = EngineConfiguration.standard
        var options = LaunchOptions(params: .init(), keepsCache: true)
        #expect(options.canReserveRepeatedPrefix(observed: 5, available: 10, availableSnapshots: 11))
        #expect(!options.canReserveRepeatedPrefix(observed: 5, available: 9, availableSnapshots: 11))
        #expect(!options.canReserveRepeatedPrefix(observed: 5, available: 11, availableSnapshots: 9))
        #expect(!options.canReserveRepeatedPrefix(observed: 0, available: 11, availableSnapshots: 11))
        let full = ByteCount(Int64.max)
        #expect(!options.canReserveRepeatedPrefix(observed: full, available: full, availableSnapshots: full))
        options.keepsCache = false
        #expect(!options.canReserveRepeatedPrefix(observed: 5, available: 10, availableSnapshots: 10))
        options.keepsCache = true
        config.loopDirectT1 = true
        options.loopRequest = config.mergedLoopRequest(nil)
        #expect(!options.canReserveRepeatedPrefix(observed: 5, available: 10, availableSnapshots: 10))
        config.loopDirectT1 = false
        config.loopRequest = LoopedRequestConfig(loopPasses: 2)
        options.loopRequest = config.mergedLoopRequest(nil)
        #expect(!options.canReserveRepeatedPrefix(observed: 5, available: 10, availableSnapshots: 10))
        config.loopRequest = nil
        options.loopRequest = config.mergedLoopRequest(LoopedRequestConfig(loopPasses: 2))
        #expect(!options.canReserveRepeatedPrefix(observed: 5, available: 10, availableSnapshots: 10))
    }

    @Test("Deferred first lookahead preserves stock greedy IDs and GDN state", arguments: [1, 2, 5])
    func deferredFirstLookahead(limit: Int) throws {
        let model = try TinyModel.make(.qwen4Moe)
        let input = LMInput(tokens: MLXArray((0 ..< 38).map { Int32(1 + $0 % 20) }))
        let params = GenerateParameters(maxTokens: limit, temperature: 0, prefill: .init(stepSize: 16))
        let stockCache = try model.newCache(parameters: params)
        let expected = Array(try TokenIterator(input: input, model: model, cache: stockCache, parameters: params))
        var actual = try ProbedTokenIterator(input: input, model: model, parameters: params)
        try #require(expected.count == limit)
        try #require(actual.cache.contains { $0 is Qwen4GDNCache })
        try #require(actual.processor == nil)
        for token in expected {
            let value = actual.next()
            let next = try #require(value)
            #expect(next == token)
        }
        let end = actual.next()
        #expect(end == nil)
        try #require(actual.cache.count == stockCache.count)
        for (lhs, rhs) in zip(actual.cache, stockCache) {
            #expect(lhs.offset == rhs.offset)
            guard lhs is Qwen4GDNCache else { continue }
            let state = lhs.state
            let reference = rhs.state
            try #require(!state.isEmpty && state.count == reference.count)
            for (a, b) in zip(state, reference) {
                try #require(a.shape == b.shape)
                #expect(arrayEqual(a, b).item(Bool.self))
            }
        }
    }

    @Test("Unlimited maxTokens defers first lookahead while processor, probe, and non-Qwen4 models stay eager")
    func deferFirstGuards() throws {
        let qwen4 = try TinyModel.make(.qwen4Moe)
        let qwen3 = try TinyModel.make(.qwen3)
        let input = LMInput(tokens: MLXArray([Int32(1), 2, 3]))

        var unlimitedSubs = [Int]()
        var unlimited = try ProbedTokenIterator(
            input: input, model: qwen4, cache: try qwen4.newCache(parameters: nil),
            decoding: DecodingSettings(processor: nil, sampler: ArgMaxSampler(), prefill: .init(), maxTokens: nil)
        )
        let u0Raw = unlimited.next { unlimitedSubs.append($0.count); asyncEval($0) }
        let u0 = try #require(u0Raw)
        #expect(unlimitedSubs.isEmpty)
        let u1Raw = unlimited.next { unlimitedSubs.append($0.count); asyncEval($0) }
        let u1 = try #require(u1Raw)
        #expect(unlimitedSubs.count == 2)

        var stockIter = try TokenIterator(
            input: input, model: qwen4, cache: try qwen4.newCache(parameters: nil),
            parameters: GenerateParameters(maxTokens: 2, temperature: 0)
        )
        let s0Raw = stockIter.next()
        let s1Raw = stockIter.next()
        let expected = [try #require(s0Raw), try #require(s1Raw)]
        #expect([u0, u1] == expected)

        var procSubs = [Int]()
        var withProc = try ProbedTokenIterator(
            input: input, model: qwen4, cache: try qwen4.newCache(parameters: nil),
            decoding: DecodingSettings(processor: NoOpLogitProcessor(), sampler: ArgMaxSampler(), prefill: .init(), maxTokens: 3)
        )
        let p0 = withProc.next { procSubs.append($0.count); asyncEval($0) }
        _ = try #require(p0)
        #expect(procSubs.count == 1)

        var probeSubs = [Int]()
        var withProbe = try ProbedTokenIterator(
            input: input, model: qwen4, cache: try qwen4.newCache(parameters: nil),
            decoding: DecodingSettings(processor: nil, sampler: ArgMaxSampler(), prefill: .init(), maxTokens: 3, forwardProbe: NoOpForwardProbe())
        )
        let pr0 = withProbe.next { probeSubs.append($0.count); asyncEval($0) }
        _ = try #require(pr0)
        #expect(probeSubs.count == 1)

        var qwen3Subs = [Int]()
        var dense = try ProbedTokenIterator(
            input: input, model: qwen3, cache: try qwen3.newCache(parameters: nil),
            decoding: DecodingSettings(processor: nil, sampler: ArgMaxSampler(), prefill: .init(), maxTokens: 3)
        )
        let d0 = dense.next { qwen3Subs.append($0.count); asyncEval($0) }
        _ = try #require(d0)
        #expect(qwen3Subs.count == 1)
    }
}
