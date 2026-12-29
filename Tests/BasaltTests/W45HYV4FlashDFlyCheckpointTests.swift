@testable import BasaltInference
import BasaltCore
import MLX
import MLXNN
import Testing

@Suite
struct W45HYV4FlashDFlyCheckpointTests {
    private func fixture() throws -> HYV4FlashDFly21Drafter {
        let model = try TinyModel.make(.hyV4Flash)
        model.train(false)
        let target = try #require(model as? HYV4FlashModel)
        return try #require(target.dfly)
    }

    @Test
    func sharedAndLayerWeightsLoadStrictly() throws {
        let draft = try fixture()
        let flat = Dictionary(uniqueKeysWithValues: draft.parameters().flattened())
        let shared = flat.filter { !$0.key.hasPrefix("dfly_layers.") }
        #expect(shared.count == 16)
        #expect(flat.count == 16 + 2 * 15)
        #expect(shared["confidence_head.proj.weight"]?.shape == [1, 144])
        #expect(shared["confidence_head.proj.bias"]?.shape == [1])
        #expect(shared["mtp_fusion.eh_proj.weight"]?.shape == [128, 256])
        #expect(shared["logit_correction.gate_proj.weight"]?.shape == [64, 256])
        #expect(shared["logit_correction.up_proj.weight"]?.shape == [64, 256])
        #expect(shared["logit_correction.down_proj.weight"]?.shape == [16, 64])
        #expect(shared["logit_correction.out_proj.weight"]?.shape == [256, 16])
        #expect(shared["logit_correction.slot_scale"]?.shape == [7])
        #expect(!flat.keys.contains { $0.contains(".compressed_indexer.") || $0.contains(".post_fc2_norm.") })

        var raw: [String: MLXArray] = [:]
        for (key, tensor) in flat {
            raw[key.hasPrefix("dfly_layers.") ? "model." + key : "model.dfly_layers." + key] = tensor
        }
        let mapped = HYV4FlashCheckpoint.sanitize(raw, config: draft.config)
        try #require(Set(mapped.keys) == Set(flat.keys.map { "dfly." + $0 }))
        let again = HYV4FlashCheckpoint.sanitize(mapped, config: draft.config)
        #expect(Set(again.keys) == Set(mapped.keys))
        let reload = HYV4FlashDFly21Drafter(config: draft.config)
        let weights = ModuleParameters.unflattened(mapped.map { (String($0.key.dropFirst(5)), $0.value) })
        try reload.update(parameters: weights, verify: .all)
        let loaded = Dictionary(uniqueKeysWithValues: reload.parameters().flattened())
        for (key, tensor) in flat {
            let actual = try #require(loaded[key])
            #expect(MLX.arrayEqual(actual, tensor).item(Bool.self))
        }
    }

    @Test
    func fuse012ProjectsAnchorOnceAndPreservesSuffix() throws {
        let draft = try fixture()
        let fusion = draft.mtpFusion
        let width = draft.config.hiddenSize
        let scales: [Float] = [1, 0.5, -0.75]
        let changes = zip(["gate", "gate1", "gate2"], scales).map { key, scale in
            (key, MLXArray.full([width], values: MLXArray(scale)))
        }
        try fusion.update(parameters: ModuleParameters.unflattened(changes), verify: [.noUnusedKeys, .shapeMismatch])
        let embeds = MLXRandom.normal([2, 8, width], key: MLXRandom.key(101))
        let hidden = MLXRandom.normal([2, 8, width], key: MLXRandom.key(102))
        let features = concatenated([fusion.enorm(embeds[0..., 0]), fusion.hnorm(hidden[0..., 0])], axis: -1)
        let projected = matmul(features, fusion.ehProj.weight.T)
        let actual = fusion(hiddenStates: hidden, tokenEmbeddings: embeds)
        for (slot, scale) in scales.enumerated() {
            let expected = embeds[0..., slot] + projected * scale
            #expect(MLX.abs(actual[0..., slot] - expected).max().item(Float.self) < 1e-5)
        }
        #expect(MLX.arrayEqual(actual[0..., 3...], embeds[0..., 3...]).item(Bool.self))
        let vector = fusion(hiddenStates: hidden[0..., 0], tokenEmbeddings: embeds[0..., 0])
        #expect(MLX.abs(vector - actual[0..., 0]).max().item(Float.self) < 1e-5)
        let single = fusion(hiddenStates: hidden[0..., 0], tokenEmbeddings: embeds[0..., 0 ..< 1])
        #expect(MLX.abs(single - actual[0..., 0 ..< 1]).max().item(Float.self) < 1e-5)
    }
}
