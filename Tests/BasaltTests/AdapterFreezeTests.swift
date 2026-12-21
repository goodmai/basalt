import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Adapter cleanup preserves packed exclusions (#1648)", .serialized)
struct AdapterFreezeTests {
    enum Cleanup: CaseIterable, Sendable {
        case ia3, fish, sparseRows, wsc
    }

    private let target = "model.layers.0.self_attn.q_proj"
    private let affine = "model.layers.1.self_attn.q_proj"
    private let normalFloat = "model.layers.2.self_attn.q_proj"

    @Test(arguments: Cleanup.allCases)
    func preservesPackedNeighbors(_ cleanup: Cleanup) throws {
        let model = try TinyModel.make(.qwen3Moe)
        let expert = try #require(model.namedModules().first { $0.1 is SwitchLinear })
        let original = try #require(expert.1 as? SwitchLinear)
        let packed = QuantizedLinear(Linear(64, 64, bias: true), groupSize: 32, bits: 4, mode: .affine)
        let nf4 = NF4Linear(dense: Linear(64, 64).weight, bias: MLXArray.ones([64]))
        let neighbors: [(String, Module)] = [(affine, packed), (normalFloat, nf4), (expert.0, NF4SwitchLinear(original))]
        for (path, module) in neighbors {
            try MLXInferenceEngine.replace(path, with: module, in: model)
            #expect(module.trainableParameters().flattened().isEmpty)
        }
        try exercise(cleanup, model: model)
        let trainable = Set(model.trainableParameters().flattened().map(\.0))
        #expect(trainable.contains(target + ".weight"))
        for (path, module) in neighbors {
            #expect(MLXInferenceEngine.resolveModule(at: path, in: model) === module)
            #expect(module.trainableParameters().flattened().isEmpty, "Unfrozen module at \(path)")
            #expect(!trainable.contains { $0.hasPrefix(path + ".") }, "Trainable packed parameter at \(path)")
        }
    }

    private func exercise(_ cleanup: Cleanup, model: any LanguageModel) throws {
        switch cleanup {
        case .ia3:
            let config = IA3AdapterConfiguration(numLayers: 1, ia3Parameters: .init(targets: ["q_proj"]), layers: [0])
            let adapter = IA3AdapterContainer(
                configuration: config, tensors: [target + ".ia3_scale": .init(MLXArray.ones([64]))])
            try adapter.fuse(with: model)
            #expect(!(MLXInferenceEngine.resolveModule(at: target, in: model) is any IA3LayerProtocol))
        case .fish:
            let layer = try #require(MLXInferenceEngine.resolveModule(at: target, in: model) as? Linear)
            let replacements = try FishMaskCalibrator.selectAndBuildReplacements(
                in: model,
                targets: [.init(fullPath: target, relativeKey: "self_attn.q_proj", linear: layer)],
                config: .init(kind: .fishmask, sparsityCount: 4, scale: 1, seed: 1),
                calibrationBatches: [MLXArray([Int32(1), 2, 3]).reshaped(1, 3)])
            #expect(replacements.map(\.0) == [target])
            #expect(MLXInferenceEngine.resolveModule(at: target, in: model) === layer)
        case .sparseRows:
            _ = try SparseTokenRowAdapter.attach(to: model, tokenIds: [1, 2])
            #expect(SparseTokenRowAdapter.revert(in: model).count == 2)
        case .wsc:
            let path = try WSCResidualApplicator.apply(
                to: model, config: .init(bottleneckDim: 32, tableDropout: 0, topK: 4), seed: 3)
            #expect(WSCResidualApplicator.revert(in: model) == [path])
        }
    }
}
