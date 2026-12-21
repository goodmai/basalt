import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltInference

private final class TracedTinyDecoder: Module {
    @ModuleInfo(key: "tiny") var tiny: Module

    let normalize = CompiledTrace<TracedTinyDecoder> { owner, inputs in
        guard let norm = owner.inputNorm else { return [inputs[0] * Float(-1)] }
        return [norm(inputs[0])]
    }

    var inputNorm: RMSNorm? {
        tiny.namedModules().first { $0.0 == "model.layers.0.input_layernorm" }?.1 as? RMSNorm
    }

    init(_ model: Module) {
        self._tiny.wrappedValue = model
        super.init()
    }
}

@Suite("Invalidate warmed traces after model leaf replacement (#1656)", .serialized)
struct ModuleSwapTraceTests {
    @Test func fusedInstallerDropsTheOldNormAndPreservesNoOps() throws {
        let model = try TinyModel.make(.qwen3, adding: "\"hidden_size\": 256, \"intermediate_size\": 512, ")
        model.update(parameters: model.parameters().mapValues { $0.asType(.float16) })
        quantize(model: model, groupSize: 64, bits: 4)
        let root = TracedTinyDecoder(model)
        root.train(false)
        let input = MLXArray.ones([1, 1, 256], dtype: .float16) * Float(3)
        let original = try #require(root.inputNorm)
        let before = root.normalize(root, input)
        eval(before)
        try #require(root.normalize.isCompiled)
        #expect(abs(before - input).max().item(Float.self) > 1)
        let installed = FusedRMSNormQuantizedLinear.install(in: root)
        try #require(installed > 0)
        #expect(root.inputNorm !== original)
        try #require(root.inputNorm is PassthroughRMSNorm)
        #expect(!root.normalize.isCompiled)
        let after = root.normalize(root, input)
        eval(after)
        #expect(abs(after - input).max().item(Float.self) == 0)
        try #require(root.normalize.isCompiled)
        let repeated = FusedRMSNormQuantizedLinear.install(in: root)
        #expect(repeated == 0)
        #expect(root.normalize.isCompiled)
    }
}
