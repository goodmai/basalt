import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltInference

@Suite("DeepSeek packed projection and routing parity (#1646)", .serialized)
struct DeepseekV3NumericsTests {
    @Test func gateWeightRounding() {
        let values = (0..<512).map { Float(($0 * 37) % 97 - 50) / 9 }
        let logits = MLXArray(values).reshaped([1, 8, 64]).asType(.bfloat16)
        let bias = MLXArray.zeros([64], dtype: .bfloat16)
        let (ids, scores) = DeepseekV3MoEGateKernel.run(
            logits: logits, bias: bias, topK: 2, normTopkProb: true, routedScalingFactor: 1
        )
        let probabilities = sigmoid(logits.asType(.float32))
        let top = argPartition(-probabilities, kth: 1, axis: -1)[.ellipsis, ..<2]
        let weights = takeAlong(probabilities, top, axis: -1)
        let normalized = weights / weights.sum(axis: -1, keepDims: true)
        #expect(ids.asArray(UInt32.self) == top.asArray(UInt32.self))
        #expect(scores.asArray(Float.self) == normalized.asArray(Float.self))
    }

    @Test func quantizedDecodeKeepsFusionAndPrefillUsesTheOriginalProjections() throws {
        let model = try TinyModel.make(.qwen3, adding: "\"hidden_size\": 256, \"intermediate_size\": 512, ")
        model.update(parameters: model.parameters().mapValues { $0.asType(.bfloat16) })
        quantize(model: model, groupSize: 64, bits: 4)
        let modules = Dictionary(model.namedModules(), uniquingKeysWith: { first, _ in first })
        let first = try #require(modules["model.layers.0.self_attn.q_proj"] as? QuantizedLinear)
        let second = try #require(modules["model.layers.0.self_attn.k_proj"] as? QuantizedLinear)
        let fusion = DeepseekFusedLinearPair()
        fusion.prepare(first: first, second: second, training: false)
        let sequence = MLXArray((0..<(7 * 256)).map { Float($0 % 37) / 8 }).reshaped([1, 7, 256]).asType(.bfloat16)
        let token = sequence[0..., 0..<1, 0...]
        let pair = try #require(fusion.project(token, first: first, second: second, training: false))
        #expect(pair.0.asType(.float32).asArray(Float.self) == first(token).asType(.float32).asArray(Float.self))
        #expect(pair.1.asType(.float32).asArray(Float.self) == second(token).asType(.float32).asArray(Float.self))
        #expect(fusion.project(sequence, first: first, second: second, training: false) == nil)
        #expect(fusion.project(sequence.transposed(1, 0, 2), first: first, second: second, training: false) == nil)
    }

    @Test func densePairsKeepTheirPrecision() throws {
        let x = MLXArray.ones([2, 4], dtype: .float16)
        let a = Linear(weight: MLXArray.ones([6, 4], dtype: .float16))
        let b = Linear(weight: MLXArray.ones([2, 4], dtype: .float16))
        let c = Linear(weight: b.weight.asType(.float32))
        let pair = try #require(DeepseekFusedLinearPair().project(x, first: a, second: b, training: false))
        #expect(pair.0.dtype == .float16)
        #expect(pair.1.dtype == .float16)
        #expect(DeepseekFusedLinearPair().project(x, first: a, second: c, training: false) == nil)
    }
}
