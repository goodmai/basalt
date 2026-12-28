import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@Suite("TFQ6 R1 validation and MoE round-trip")
struct TFQ6ValidationAndRoundtripTests {
    @Test("H6: QuantizationTarget rejects overflowing, negative, NaN, and out-of-range TFQ specs")
    func rejectsInvalidTFQTargetSpecs() {
        for bad in ["tfq:1e30", "tfq:1e300", "tfq:-1.0", "tfq:nan", "tfq:inf", "tfq:0.0", "tfq:6.5", "tfq:2.25"] {
            #expect(throws: BasaltError.self) { _ = try QuantizationTarget.parse(bad) }
        }
    }

    private static func makeInput(
        name: String = "w", rows: Int = 128, rateX2: Int = 2,
        su: [UInt16]? = nil, words: [UInt32]? = nil, rowBlockRates: [UInt8]? = nil
    ) -> TFQ6ShardTensorInput {
        let nbr = max(1, abs(rows) / 128)
        return TFQ6ShardTensorInput(
            name: name, geometry: .init(rows: rows, cols: 128),
            encoding: (rateX2: rateX2, a8Hadamard: false, snrDB: 10.0),
            payload: .init(
                scales: [UInt16](repeating: 0x3C00, count: nbr), su: su,
                words: words ?? [UInt32](repeating: 0, count: nbr * 256 * max(0, rateX2)),
                rowBlockRates: rowBlockRates
            )
        )
    }

    @Test("H7: TFQ6ParsedShard.encodeShard rejects short payloads, bad dimensions, bad rates, and duplicates")
    func encodeShardValidatesInputs() {
        let cases: [TFQ6ShardTensorInput] = [
            Self.makeInput(su: [0x3C00]),
            Self.makeInput(words: [UInt32](repeating: 0, count: 16)),
            Self.makeInput(rows: -128, words: []),
            Self.makeInput(rateX2: 99, words: []),
            Self.makeInput(rows: 256, rateX2: 0, words: [UInt32](repeating: 0, count: 1024), rowBlockRates: [2]),
        ]
        for bad in cases {
            #expect(throws: TFQ6FormatError.self) { _ = try TFQ6ParsedShard.encodeShard(tensors: [bad]) }
        }
        let valid = Self.makeInput(name: "dup")
        #expect(throws: TFQ6FormatError.self) { _ = try TFQ6ParsedShard.encodeShard(tensors: [valid, valid]) }
    }

    @Test("H1, H8, M1, M2: 2-layer MoE + long VLM path round-trips TFQ6 -> canonical dense -> reload with no .tffp6 leak")
    func twoLayerMoEAndLongPathCanonicalRoundTrip() async throws {
        guard Device.defaultDevice() == .gpu else { return }
        let root = FileManager.default.temporaryDirectory.appending(component: "tfq6-h1-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let (src, tfq, dense) = (root.appending(component: "src"), root.appending(component: "tfq"), root.appending(component: "dense"))
        try FileManager.default.createDirectory(at: src, withIntermediateDirectories: true)
        try Data(#"{"model_type":"qwen3"}"#.utf8).write(to: src.appending(component: "config.json"))
        let longKey = "language_model.model.layers.10.mlp.shared_experts.down_proj.weight"
        let arrays: [String: MLXArray] = [
            "model.layers.0.mlp.switch_mlp.gate_proj.weight": (MLXRandom.normal([2, 128, 128], key: MLXRandom.key(11)) * Float(0.05)).asType(.bfloat16),
            "model.layers.1.mlp.switch_mlp.gate_proj.weight": (MLXRandom.normal([2, 128, 128], key: MLXRandom.key(12)) * Float(0.05)).asType(.bfloat16),
            longKey: (MLXRandom.normal([128, 128], key: MLXRandom.key(13)) * Float(0.05)).asType(.bfloat16),
            "t00000.weight": (MLXRandom.normal([128, 128], key: MLXRandom.key(14)) * Float(0.05)).asType(.bfloat16),
        ]
        try save(arrays: arrays, url: src.appending(component: "model.safetensors"))
        let req = ModelConversionRequest(source: src.path, outputId: "local/h1", target: .tfq(rateX2: 4), recipe: "rtn")
        _ = try await UniversalModelConverter.convertToDirectory(request: req, sourceURL: src, outputURL: tfq) { _ in }
        #expect(UniversalSourceReader.directoryWeightBytes(tfq) > 0)
        #expect(TFQ6NativeLoader.shardURLs(in: tfq).count >= 3)
        _ = try UniversalSourceReader.exportTFQ6Shards(from: tfq, to: dense, dtype: .bfloat16, onStep: nil)
        #expect(TFQ6NativeLoader.shardURLs(in: dense).isEmpty)
        #expect((try UniversalSourceReader.detect(at: dense)).format == "dense:bf16")
        let reloaded = try loadArrays(url: dense.appending(component: "model.safetensors"))
        #expect(reloaded["model.layers.0.mlp.switch_mlp.gate_proj.weight"]?.shape == [2, 128, 128])
        #expect(reloaded["model.layers.1.mlp.switch_mlp.gate_proj.weight"]?.shape == [2, 128, 128])
        #expect(reloaded[longKey]?.shape == [128, 128])
        #expect(reloaded["t00000.weight"]?.shape == [128, 128])
        #expect(!reloaded.keys.contains(where: { $0.hasPrefix("e000.") }))
        try FileManager.default.removeItem(at: tfq.appending(component: "moe_L01.tffp6"))
        let denseMissing = root.appending(component: "dense-missing")
        #expect(throws: Error.self) {
            _ = try UniversalSourceReader.exportTFQ6Shards(from: tfq, to: denseMissing, dtype: .bfloat16, onStep: nil)
        }
    }

    @Test("H2 & H3: TFQ6NativeLoader rejects sparse/duplicate/mismatched experts, unresolved keys, and missing shards")
    func loaderRejectsMalformedShardsAndIncompleteModels() throws {
        let root = FileManager.default.temporaryDirectory.appending(component: "tfq6-h2h3-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let hostMoE = MoEHost(layer0: SwitchGLU(inputDims: 128, hiddenDims: 128, numExperts: 3))
        let moeURL = root.appending(component: "moe_L00.tffp6")
        for badTensors in [
            [Self.makeInput(name: "e000.gate"), Self.makeInput(name: "e002.gate")],
            [Self.makeInput(name: "e000.gate", rateX2: 2), Self.makeInput(name: "e001.gate", rateX2: 4), Self.makeInput(name: "e002.gate", rateX2: 2)],
            [Self.makeInput(name: "e001.gate"), Self.makeInput(name: "e002.gate")],
        ] {
            try TFQ6ParsedShard.encodeShard(tensors: badTensors).write(to: moeURL)
            #expect(throws: Error.self) { _ = try TFQ6NativeLoader.applyShards([moeURL], to: hostMoE, directory: root) }
        }
        let unresolvedURL = root.appending(component: "tfq6-00001.tffp6")
        try TFQ6ParsedShard.encodeShard(tensors: [Self.makeInput(name: "model.layers.99.self_attn.q_proj")]).write(to: unresolvedURL)
        #expect(throws: Error.self) { _ = try TFQ6NativeLoader.applyShards([unresolvedURL], to: hostMoE, directory: root) }
        let linHost = LinearHost(a: Linear(128, 128, bias: false), b: Linear(128, 128, bias: false))
        let (dup1, dup2) = (root.appending(component: "tfq6-dup.tffp6"), root.appending(component: "tfq6-dup2.tffp6"))
        try TFQ6ParsedShard.encodeShard(tensors: [Self.makeInput(name: "a")]).write(to: dup1)
        try TFQ6ParsedShard.encodeShard(tensors: [Self.makeInput(name: "a")]).write(to: dup2)
        #expect(throws: Error.self) { _ = try TFQ6NativeLoader.applyShards([dup1, dup2], to: linHost, directory: root) }
        #expect(throws: Error.self) {
            try TFQ6NativeLoader.verifyModelCompleteness(
                requiredKeys: ["a.weight", "b.weight"], coveredTFQPaths: ["a"], loadedResidualKeys: [], path: root.path
            )
        }
        #expect(throws: Error.self) {
            try TFQ6NativeLoader.verifyModelCompleteness(
                requiredKeys: ["a.weight", "a.bias"], coveredTFQPaths: ["a"], loadedResidualKeys: [], path: root.path
            )
        }
        #expect(throws: Error.self) {
            try TFQ6NativeLoader.verifyModelCompleteness(
                requiredKeys: ["a.weight"], coveredTFQPaths: ["a"], loadedResidualKeys: ["a.weight"], path: root.path
            )
        }
        #expect(throws: Error.self) {
            try TFQ6NativeLoader.validateResidualShapes(["a.weight": MLXArray.zeros([64, 128])], on: linHost, path: root.path)
        }
    }

    @Test("H5: 96-wide residual embedding and head with group_size=32 overrides load cleanly")
    func residualOverrideQuantizationGeometry() throws {
        let root = FileManager.default.temporaryDirectory.appending(component: "tfq6-h5-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let (ewq, esc, ebi) = quantized((MLXRandom.normal([16, 96]) * Float(0.05)).asType(.bfloat16), groupSize: 32, bits: 2, mode: .affine)
        let (hwq, hsc, hbi) = quantized((MLXRandom.normal([16, 96]) * Float(0.05)).asType(.bfloat16), groupSize: 32, bits: 4, mode: .affine)
        try save(arrays: [
            "embed.weight": ewq, "embed.scales": esc, "embed.biases": ebi!,
            "head.weight": hwq, "head.scales": hsc, "head.biases": hbi!,
        ], url: root.appending(component: "model.safetensors"))
        let cfg: [String: Any] = [
            "quantization": [
                "quant_method": "tfq6", "rate_x2": 4,
                "residual_quantization": [
                    "bits": 4, "group_size": 64, "ple_bits": 2,
                    "overrides": ["embed": ["bits": 2, "group_size": 32], "head": ["bits": 4, "group_size": 32]],
                ],
            ],
        ]
        try JSONSerialization.data(withJSONObject: cfg).write(to: root.appending(component: "config.json"))
        let model = ResidualHost(embed: Embedding(embeddingCount: 16, dimensions: 96), head: Linear(96, 16, bias: false))
        try TFQ6NativeLoader.installResidualsAndTFQ6([], on: model, directory: root)
        let qEmbed = try #require(model.embed as? QuantizedEmbedding)
        let qHead = try #require(model.head as? QuantizedLinear)
        #expect(qEmbed.bits == 2 && qEmbed.groupSize == 32)
        #expect(qHead.bits == 4 && qHead.groupSize == 32)
    }
}

private final class MoEHost: Module {
    @ModuleInfo(key: "model") var model: MoELayersHost
    init(layer0: SwitchGLU) { self._model.wrappedValue = MoELayersHost(layer0: layer0) }
}
private final class MoELayersHost: Module {
    @ModuleInfo(key: "layers") var layers: [MoEMLPHost]
    init(layer0: SwitchGLU) { self._layers.wrappedValue = [MoEMLPHost(mlp: MoESwitchHost(sw: layer0))] }
}
private final class MoEMLPHost: Module {
    @ModuleInfo(key: "mlp") var mlp: MoESwitchHost
    init(mlp: MoESwitchHost) { self._mlp.wrappedValue = mlp }
}
private final class MoESwitchHost: Module {
    @ModuleInfo(key: "switch_mlp") var switchMLP: SwitchGLU
    init(sw: SwitchGLU) { self._switchMLP.wrappedValue = sw }
}
private final class LinearHost: Module {
    @ModuleInfo(key: "a") var a: Linear
    @ModuleInfo(key: "b") var b: Linear
    init(a: Linear, b: Linear) { self._a.wrappedValue = a; self._b.wrappedValue = b }
}
private final class ResidualHost: Module, LanguageModel {
    @ModuleInfo(key: "embed") var embed: Module
    @ModuleInfo(key: "head") var head: Module
    init(embed: Embedding, head: Linear) { self._embed.wrappedValue = embed; self._head.wrappedValue = head }
    func prepare(_ input: LMInput, cache: [any KVCache], state: LMOutput.State?, prefill: PrefillParameters) throws -> PrepareResult {
        .logits(LMOutput(logits: MLXArray.zeros([1, 1, 16], dtype: .float32)))
    }
    func callAsFunction(_ inputs: LMInput.Text, cache: [any KVCache]?, state: LMOutput.State?) -> LMOutput {
        LMOutput(logits: MLXArray.zeros([1, 1, 16], dtype: .float32))
    }
    func newCache(parameters: GenerateParameters?) -> [any KVCache] { [] }
    func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] { weights }
}

extension TFQ6ValidationAndRoundtripTests {
    @Test("TFQ rejects incompatible packed residuals before mutating modules", arguments: [
        "zeroGroup", "missingBias", "missingScale", "wrongWidth", "duplicate", "layout", "overrides",
    ])
    func rejectsBrokenResiduals(_ defect: String) throws {
        let root = FileManager.default.temporaryDirectory.appending(component: "tfq-broken-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let model = ResidualHost(embed: Embedding(embeddingCount: 16, dimensions: 64), head: Linear(64, 16, bias: false))
        let original = model.embed
        let scale = MLXArray.ones([16, 1], dtype: .bfloat16)
        let packed = MLXArray.zeros([16, 8], dtype: .uint32)
        var w = [
            "embed.weight": packed, "embed.scales": scale, "embed.biases": scale,
            "head.weight": packed, "head.scales": scale, "head.biases": scale,
        ]
        if defect == "missingBias" { w.removeValue(forKey: "head.biases") }
        if defect == "missingScale" { w.removeValue(forKey: "head.scales") }
        if defect == "wrongWidth" { w["head.weight"] = MLXArray.zeros([16, 3], dtype: .uint32) }
        try save(arrays: w, url: root.appending(component: "model-00001-of-00002.safetensors"))
        if defect == "duplicate" {
            try save(arrays: ["head.scales": scale], url: root.appending(component: "model-00002-of-00002.safetensors"))
        }
        var layout: [String: Any] = ["bits": 4, "group_size": defect == "zeroGroup" ? 0 : 64]
        if defect == "overrides" { layout["overrides"] = "invalid" }
        let residual: Any = defect == "layout" ? NSNull() : layout as Any
        let quant: [String: Any] = ["quant_method": "tfq6", "rate_x2": 6, "residual_quantization": residual]
        try JSONSerialization.data(withJSONObject: ["quantization": quant]).write(to: root.appending(component: "config.json"))
        #expect(throws: BasaltError.self) {
            try TFQ6NativeLoader.installResidualsAndTFQ6([], on: model, directory: root)
        }
        #expect(model.embed === original)
        let destination = root.deletingLastPathComponent().appending(component: "tfq6-dense-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: destination) }
        #expect(throws: BasaltError.self) {
            _ = try UniversalSourceReader.exportTFQ6Shards(from: root, to: destination, dtype: .bfloat16, onStep: nil)
        }
    }
}

extension TFQ6ValidationAndRoundtripTests {
    @Test("TFP6 encoder validates dimensions and Metal grid before creating buffers")
    func encoderGeometry() throws {
        for shape in [[], [128], [1, 128, 128], [128, 0], [-1, 128], [Int.max, 1], [1, Int(Int32.max)], [131_072, 131_072]] {
            #expect(throws: TFQ6FormatError.self) { try TFQ6EncoderMetal.paddedShape(shape) }
        }
        let nearLimit = try TFQ6EncoderMetal.paddedShape([131_071, 130_944])
        #expect(nearLimit.rows == 131_072 && nearLimit.cols == 130_944)
        let small = try TFQ6EncoderMetal.paddedShape([1, 129])
        #expect(small.rows == 128 && small.cols == 256)
    }
}
