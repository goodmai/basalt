@testable import BasaltInference
import MLX
import MLXNN
import Testing

@Suite(.serialized)
struct HYV4FlashRouterCheckpointTests {
    private let aliases = [
        ("gate.weight", "router.gate.weight"),
        ("gate.e_score_correction_bias", "router.e_score_correction_bias"),
    ]

    @Test("Tencent router weights and correction biases bind strictly across sparse layers")
    func loadRouterAliases() throws {
        let source = try #require(try TinyModel.make(.hyV4Flash) as? HYV4FlashModel)
        let target = try #require(try TinyModel.make(.hyV4Flash) as? HYV4FlashModel)
        var raw = Dictionary(uniqueKeysWithValues: source.parameters().flattened())
        var expected: [String: MLXArray] = [:]
        let prefixes = ["model.layers.1.mlp.", "language_model.model.layers.2.mlp.", "language_model.layers.3.mlp."]
        for (index, rawPrefix) in prefixes.enumerated() {
            let layer = index + 1
            let prefix = "model.layers.\(layer).mlp."
            for (from, to) in aliases {
                let removed = raw.removeValue(forKey: prefix + to)
                let original = try #require(removed)
                let dtype: DType = from == "gate.weight" ? .bfloat16 : .float32
                let value = MLXArray.full(original.shape, values: MLXArray(Float(layer)), dtype: dtype)
                raw[rawPrefix + from] = value
                expected[prefix + to] = value
            }
        }
        let mapped = target.sanitize(weights: raw)
        try target.update(parameters: ModuleParameters.unflattened(mapped), verify: .all)
        let loaded = Dictionary(uniqueKeysWithValues: target.parameters().flattened())
        for (key, value) in expected {
            let actual = try #require(loaded[key])
            #expect(actual.dtype == value.dtype)
            #expect(MLX.arrayEqual(actual, value).item(Bool.self))
        }
        let again = target.sanitize(weights: mapped)
        #expect(Set(again.keys) == Set(mapped.keys))
    }

    @Test("Conflicting router names fail strict loading even after repeated sanitization")
    func rejectDuplicateSources() throws {
        let model = try #require(try TinyModel.make(.hyV4Flash) as? HYV4FlashModel)
        let prefix = "model.layers.1.mlp."
        for (from, to) in aliases {
            var base = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
            let original = base.removeValue(forKey: prefix + to)
            let value = try #require(original)
            let wrapped = "language_model." + prefix
            let short = "language_model.layers.1.mlp."
            for (a, b) in [(prefix + from, wrapped + from), (prefix + to, short + to),
                           (wrapped + from, short + from), (prefix + from, prefix + to)] {
                var raw = base
                raw[a] = value
                raw[b] = MLXArray.ones(value.shape)
                for _ in 0..<2 {
                    raw = model.sanitize(weights: raw)
                    #expect(raw.count == base.count + 2)
                    #expect(throws: UpdateError.self) {
                        try model.update(parameters: ModuleParameters.unflattened(raw), verify: .all)
                    }
                }
            }
        }
    }

    @Test("Dense layers, unrelated gate keys and conflicting router aliases remain visible to strict verification")
    func keepUnrecognizedAndDuplicateKeys() throws {
        let model = try #require(try TinyModel.make(.hyV4Flash) as? HYV4FlashModel)
        let raw = [
            "model.layers.0.mlp.gate.weight": MLXArray(1),
            "model.layers.1.mlp.gate.weight_scale": MLXArray(2),
            "model.layers.1.mlp.gate.weight": MLXArray(3),
            "model.layers.1.mlp.router.gate.weight": MLXArray(4),
            "model.layers.1.mlp.gate.e_score_correction_bias": MLXArray(5),
            "model.layers.1.mlp.router.e_score_correction_bias": MLXArray(6),
        ]
        let mapped = model.sanitize(weights: raw)
        #expect(Set(mapped.keys) == Set(raw.keys))
        for (key, value) in raw {
            #expect(mapped[key] === value)
        }
    }
}
