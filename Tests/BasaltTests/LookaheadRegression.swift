import MLX
import MLXLMCommon
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Qwen4 lookahead submissions", .serialized)
struct LookaheadRegression {
    @Test(arguments: [1, 2])
    func initialSubmission(stopAfter: Int) throws {
        let model = try TinyModel.make(.qwen4Moe)
        let input = LMInput(tokens: MLXArray([Int32(1), 2, 3]))
        var submissions = [Int]()
        func generate(limit: Int, steps: Int) throws -> [Int] {
            let cache = try model.newCache(parameters: nil)
            try #require(cache.first is Qwen4GDNCache)
            var iterator = try ProbedTokenIterator(
                input: input, model: model, cache: cache,
                decoding: DecodingSettings(processor: nil, sampler: ArgMaxSampler(), prefill: .init(), maxTokens: limit))
            var result = [Int]()
            for step in 0 ..< steps {
                let token = iterator.next { targets in
                    submissions.append(targets.count)
                    asyncEval(targets)
                }
                result.append(try #require(token))
                let expected = limit == 1 ? 1 : (step == 0 ? 0 : 2)
                #expect(submissions.count == expected)
            }
            return result
        }
        let eager = try generate(limit: 1, steps: 1)
        submissions.removeAll()
        let deferred = try generate(limit: 3, steps: stopAfter)
        #expect(eager.first == deferred.first)
        #expect(submissions.count == (stopAfter == 1 ? 0 : 2))
        #expect(submissions.allSatisfy { $0 > 1 })
    }
}
