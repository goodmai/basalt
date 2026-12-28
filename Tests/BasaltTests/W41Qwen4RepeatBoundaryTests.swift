import MLX
import MLXLMCommon
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Qwen4 packed recurrent prefix stability", .serialized)
struct W41Qwen4RepeatBoundaryTests {
    @Test("Packed repeats retain the cold suffix split even with enough space for promotion")
    func repeats() async throws {
        let engine = MLXInferenceEngine(EngineConfiguration(promptCacheBytes: 1 << 26, hybridAnchors: 8))
        await engine.setHeadroomProbe { (ByteCount(16 << 30), ByteCount(1 << 30)) }
        let container = try TinyModel.container(.qwen4Moe, processor: SuffixedInputProcessor())
        try await container.perform { context in
            let model = try #require(context.model as? Qwen4ExpModel)
            #expect(!HybridRecurrentCacheEligibility.preservesTemplateBoundary(model))
            try Self.packSharedGate(model)
            #expect(HybridRecurrentCacheEligibility.preservesTemplateBoundary(model))
        }
        await engine.attach(container)
        let request = greedy(Conversation.firstTurn, key: "packed-repeat", maxTokens: 10).with { $0.logprobs = true }
        let cold = try await engine.generate(request: request)
        let boundary = cold.promptTokens - SuffixedInputProcessor.suffix.count
        try #require(boundary > 0 && boundary < cold.promptTokens - 1)
        try #require(cold.cachedPromptTokens == 0)
        let reference = try #require(cold.tokenTelemetry)
        try #require(reference.count == cold.completionTokens && !reference.isEmpty)
        for _ in 0..<2 {
            let result = try await engine.generate(request: request)
            let tokens = try #require(result.tokenTelemetry)
            #expect(result.cachedPromptTokens == boundary)
            #expect(result.generatedText == cold.generatedText)
            #expect(tokens.map(\.tokenId) == reference.map(\.tokenId))
            #expect(tokens.map(\.logprob) == reference.map(\.logprob))
            let report = await engine.promptCacheReport(namespace: nil)
            #expect(report.namespaces.map(\.tokens) == [boundary])
        }
        await engine.unload()
    }

    private static func packSharedGate(_ model: Qwen4ExpModel) throws {
        let layer = try #require(model.model.layers.first?.mlp as? Qwen4ExpSparseMoeBlock)
        let gate = try #require(layer.sharedExpert?.gateProj)
        let weight = MACaQMath.rotateBlocks(gate.weight.asType(.float32), blockSize: 32)
        let packed = MACaQPackedWeights.quantized(weight, groupSize: 32, bits: 4, mode: .affine, scaleDType: .bfloat16)
        let spec = MACaQLayerSpec(bits: 4, groupSize: 32, mode: .affine, hadamardBlock: 32)
        let scale = MLXArray.ones([gate.weight.dim(1)], dtype: .bfloat16)
        let replacement = MACaQQuantizedLinear(packed: packed, bias: gate.bias, preScale: scale, spec: spec)
        try FlintModel.applyLeafModuleUpdatesChecked([("model.layers.0.mlp.shared_expert.gate_proj", replacement)], in: model)
        eval(model)
    }
}
