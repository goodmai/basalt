import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import Testing
@testable import BasaltInference

@Suite("Wave H6 Fork Convergence: absorbed BasaltInference shims & ModelContext seam", .serialized)
struct ForkConvergenceAuditTests {
    @Test("BasaltChunkedPrefill leaves short prompts whole and matches LLMModel.prepare across chunking modes",
          arguments: [PrefillParameters.Chunking.balanced, .remainder, .unchunked])
    func chunkedPrefillMatchesStockPrepare(chunking: PrefillParameters.Chunking) throws {
        let model = try TinyModel.make(.qwen3)
        let prompt = MLXArray([Int32](1 ... 12))
        let input = LMInput(tokens: prompt)
        let prefill = PrefillParameters(stepSize: 5, chunking: chunking)

        let basaltCache = try model.newCache(parameters: nil)
        let stockCache = try model.newCache(parameters: nil)
        let basaltTail = try BasaltChunkedPrefill.prefillAllButTail(
            model: model, input: input, cache: basaltCache, state: nil, prefill: prefill)
        let stockResult = try model.prepare(input, cache: stockCache, state: nil, prefill: prefill)

        guard case .tokens(let stockTail) = stockResult else {
            Issue.record("expected .tokens from TinyModel .qwen3 prepare")
            return
        }
        #expect(basaltTail.tokens.asArray(Int.self) == stockTail.tokens.asArray(Int.self))

        let basaltLogits = model(basaltTail[.newAxis, 0...], cache: basaltCache, state: nil).logits
        let stockLogits = model(stockTail[.newAxis, 0...], cache: stockCache, state: nil).logits
        eval(basaltLogits, stockLogits)
        #expect(basaltLogits.shape == stockLogits.shape)
        let maxDiff = abs(basaltLogits - stockLogits).max().item(Float.self)
        #expect(maxDiff < 1e-5)
    }

    @Test("BasaltChunkedPrefill returns entire prompt untouched when within stepSize")
    func shortPromptSkipsChunkedPrefill() throws {
        let model = try TinyModel.make(.qwen3)
        let prompt = MLXArray([Int32](1 ... 4))
        let input = LMInput(tokens: prompt)
        let cache = try model.newCache(parameters: nil)
        let tail = try BasaltChunkedPrefill.prefillAllButTail(
            model: model, input: input, cache: cache, state: nil, prefill: PrefillParameters(stepSize: 8))
        #expect(tail.tokens.asArray(Int.self) == [1, 2, 3, 4])
        #expect(cache.allSatisfy { $0.offset == 0 })
    }

    @Test("BasaltSigmoidBiasRouter fused kernel matches reference and fork sigmoidBiasRouterTopK bitwise",
          arguments: [(32, 4, true), (64, 4, true), (64, 8, false), (256, 8, true)])
    func sigmoidBiasRouterMatchesReferenceAndFork(experts: Int, k: Int, normalize: Bool) throws {
        withRandomState(MLXRandom.RandomState(seed: UInt64(experts * 100 + k))) {
            let rows = 512
            let gates = (MLXRandom.normal([rows, experts]) * 4).asType(.bfloat16)
            let tied = concatenated([gates[..<(rows / 2)], (gates[(rows / 2)...] * 2).round() / 2], axis: 0)
            let bias = (MLXRandom.normal([experts]) * 0.1).round() / 10

            let reference = BasaltSigmoidBiasRouter.route(tied, bias: bias, k: k, normalize: normalize, fused: false)
            let fused = BasaltSigmoidBiasRouter.route(tied, bias: bias, k: k, normalize: normalize, fused: true)
            let forkFused = sigmoidBiasRouterTopK(tied, bias: bias, k: k, normalize: normalize, fused: true)
            eval(reference.indices, reference.weights, fused.indices, fused.weights, forkFused.indices, forkFused.weights)

            #expect(fused.indices.dtype == .uint32)
            #expect(arrayEqual(fused.indices, reference.indices.asType(.uint32)).item(Bool.self))
            #expect(arrayEqual(fused.weights, reference.weights).item(Bool.self))
            #expect(arrayEqual(fused.indices, forkFused.indices).item(Bool.self))
            #expect(arrayEqual(fused.weights, forkFused.weights).item(Bool.self))
        }
    }

    @Test("BasaltModelContextSeam isolates attachments under one typed key and preserves value semantics")
    func modelContextSeamPreservesValueSemantics() throws {
        let model = try TinyModel.make(.qwen3)
        var context = ModelContext(
            configuration: ModelConfiguration(id: "fork-convergence-test"),
            model: model,
            processor: ByteInputProcessor(),
            tokenizer: ByteTokenizer())
        #expect(BasaltModelContextSeam.attachments(in: context).isEmpty)
        #expect(context.userInfo.isEmpty)

        let core = BatchCore(model: model, slots: 2)
        context.batch = core
        #expect(context.batch === core)
        #expect(BasaltModelContextSeam.attachments(in: context).batch === core)
        #expect(context.userInfo[BasaltModelContextSeam.attachmentsUserInfoKey] != nil)
        #expect(context.userInfo.count == 1)

        var copied = context
        copied.batch = nil
        #expect(copied.batch == nil)
        #expect(copied.userInfo[BasaltModelContextSeam.attachmentsUserInfoKey] == nil)
        #expect(context.batch === core)

        let runtime = BasaltRuntimeContext(modelContext: context)
        #expect(runtime.attachments.batch === core)
        #expect(runtime.forwardProbe == nil)
    }
}
