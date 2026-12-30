import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Qwen4 packed recurrent prefix stability", .serialized)
struct W41Qwen4RepeatBoundaryTests {
    @Test("Packed repeats retain the cold suffix split even with enough space for promotion")
    func repeats() async throws {
        let container = try TinyModel.container(.qwen4Moe, processor: SuffixedInputProcessor())
        try await container.perform { context in
            let model = try #require(context.model as? Qwen4ExpModel)
            #expect(!HybridRecurrentCacheEligibility.preservesTemplateBoundary(model))
            try Self.packSharedGate(model)
            #expect(HybridRecurrentCacheEligibility.preservesTemplateBoundary(model))
        }
        try await checkRepeats(container)
    }

    @Test("Affine Qwen4 MoE text and VL repeats keep the template prefix and cold token trace", arguments: [false, true])
    func affineRepeats(vision: Bool) async throws {
        let container: ModelContainer
        if vision {
            let model = try Qwen4TestFixtures.makeMoeVL()
            #expect(!HybridRecurrentCacheEligibility.preservesTemplateBoundary(model))
            try Self.installAffineGate(model.model.languageModel)
            #expect(HybridRecurrentCacheEligibility.preservesTemplateBoundary(model))
            container = ModelContainer(context: ModelContext(
                configuration: ModelConfiguration(id: "affine-vl-repeat"), model: model,
                processor: SuffixedInputProcessor(), tokenizer: ByteTokenizer()))
        } else {
            container = try TinyModel.container(.qwen4Moe, processor: SuffixedInputProcessor())
            try await container.perform { context in
                let model = try #require(context.model as? Qwen4ExpModel)
                try Self.installAffineGate(model.model)
                #expect(HybridRecurrentCacheEligibility.preservesTemplateBoundary(model))
            }
        }
        try await checkRepeats(container)
    }

    @Test("Quantizing only the vision merger or output head leaves prefix promotion enabled")
    func visionAndHeadOnly() throws {
        let model = try Qwen4TestFixtures.makeMoeVL()
        let vision = model.model.visual.merger.linearFC1
        let head = try #require(model.lmHead)
        try FlintModel.applyLeafModuleUpdatesChecked([
            ("model.visual.merger.linear_fc1", QuantizedLinear(vision, groupSize: 64, bits: 4, mode: .affine)),
            ("lm_head", QuantizedLinear(head, groupSize: 64, bits: 4, mode: .affine)),
        ], in: model)
        #expect(!HybridRecurrentCacheEligibility.preservesTemplateBoundary(model))
    }

    @Test("Switched affine experts enable repeat-boundary preservation across group sizes", arguments: [64, 32])
    func switchedExperts(group: Int) throws {
        let model = try #require(TinyModel.make(.qwen4Moe) as? Qwen4ExpModel)
        let path = "model.layers.0.mlp.switch_mlp.gate_proj"
        let gate = try #require(model.namedModules().first(where: { $0.0 == path })?.1 as? SwitchLinear)
        let packed = QuantizedSwitchLinear(gate, groupSize: group, bits: 4, mode: .affine)
        try FlintModel.applyLeafModuleUpdatesChecked([(path, packed)], in: model)
        #expect(HybridRecurrentCacheEligibility.preservesTemplateBoundary(model))
    }

    private static func installAffineGate(_ text: Qwen4ExpTextModel) throws {
        let layer = try #require(text.layers.first?.mlp as? Qwen4ExpSparseMoeBlock)
        let gate = try #require(layer.sharedExpert?.gateProj)
        let quantized = QuantizedLinear(gate, groupSize: 64, bits: 4, mode: .affine)
        try FlintModel.applyLeafModuleUpdatesChecked([("layers.0.mlp.shared_expert.gate_proj", quantized)], in: text)
        eval(text)
    }

    private func checkRepeats(_ container: ModelContainer) async throws {
        let engine = MLXInferenceEngine(EngineConfiguration(promptCacheBytes: 1 << 26, hybridAnchors: 8))
        await engine.setHeadroomProbe { (ByteCount(16 << 30), ByteCount(1 << 30)) }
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
