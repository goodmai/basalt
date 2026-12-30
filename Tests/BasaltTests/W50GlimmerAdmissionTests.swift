import MLX
import MLXLMCommon
import Testing
@testable import BasaltInference

private final class FailingGlimmerProbe: ForwardProbe {
    var failed = false

    func residual(layer _: Int, _ hidden: MLXArray) -> MLXArray {
        if !failed {
            failed = true
            _ = matmul(MLXArray.ones([1, 2]), MLXArray.ones([3, 1]))
        }
        return hidden
    }

    func attentionWeights(layer _: Int, _: MLXArray) {}
    func wantsAttention(layer _: Int) -> Bool { false }
    func headMask(layer _: Int) -> MLXArray? { nil }
    func routerLogits(layer _: Int, _: MLXArray) {}
    func expertMask(layer _: Int) -> MLXArray? { nil }
}

@Suite("Muse Glimmer load probe errors", .serialized)
struct W50GlimmerAdmissionTests {
    @Test(arguments: [0, 3, 24])
    func forwardErrorEscapesProbe(length: Int) throws {
        let model = try TinyModel.make(.museGlimmerText)
        model.train(false)
        let tokenizer = ASCIITokenizer()
        let failure = FailingGlimmerProbe()
        try withError { outer in
            _ = withBasaltForwardProbe(failure) {
                #expect(throws: MLXError.self) {
                    if length == 0 {
                        _ = try ModelProbe.facts(model: model, tokenizer: tokenizer, stopTokenIds: [4])
                    } else {
                        _ = try ModelProbe.greedy(
                            Array(repeating: 6, count: length), model: model,
                            tokenizer: tokenizer, tokens: 2, activeMemoryBytes: ModelProbe.lowMemoryThresholdBytes
                        )
                    }
                }
            }
            #expect(outer.firstError == nil)
        }
        #expect(failure.failed)
        let reply = try ModelProbe.greedy([6, 7], model: model, tokenizer: tokenizer, tokens: 2)
        #expect(!reply.isEmpty)
    }
}
