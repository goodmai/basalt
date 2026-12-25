import BasaltAppCore
import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXNN
import Testing

@Suite("TFQ6 universal converter surface parity and pipeline")
struct TFQ6PipelineTests {
    @Test("QuantizationTarget parses all 12 TFQ rates, aliases, and rejects invalid specs")
    func targetParsingAndParity() throws {
        for rx2 in 1 ... 12 {
            let bpw = Double(rx2) * 0.5
            let spec = String(format: "tfq:%.1f", bpw)
            let parsed = try QuantizationTarget.parse(spec)
            #expect(parsed == .tfq(rateX2: rx2))
            #expect(parsed.specString == spec)
            #expect(QuantizationTarget.standardCatalogSpecs.contains(spec))
            #expect(QuantizationRecipe.rtn.supports(target: parsed))
            #expect(QuantizationRecipe.sinq.supports(target: parsed))
            #expect(!QuantizationRecipe.loftq.supports(target: parsed))
        }
        #expect(try QuantizationTarget.parse("tfq:micro") == .tfq(rateX2: 4))
        #expect(try QuantizationTarget.parse("tfq:compact") == .tfq(rateX2: 5))
        #expect(try QuantizationTarget.parse("tfq:balanced") == .tfq(rateX2: 6))
        #expect(try QuantizationTarget.parse("tfq:pro") == .tfq(rateX2: 8))
        #expect(try QuantizationTarget.parse("tfq:ultra") == .tfq(rateX2: 9))
        #expect(try QuantizationTarget.parse("tfp6:2.0") == .tfq(rateX2: 4))
        #expect(try QuantizationTarget.parse("tfq6:4") == .tfq(rateX2: 8))
        #expect(throws: BasaltError.self) { _ = try QuantizationTarget.parse("tfq:0.25") }
        #expect(throws: BasaltError.self) { _ = try QuantizationTarget.parse("tfq:6.5") }
        #expect(throws: BasaltError.self) { _ = try QuantizationTarget.parse("tfq:2.3") }
        #expect(throws: BasaltError.self) { _ = try QuantizationTarget.parse("tfq:unknown") }

        var draft = ConversionDraft(sourceId: "local/demo", sourceBytes: 1_000_000)
        draft.family = .tfq
        draft.tfqBPW = 2.0
        draft = draft.clampingBits()
        #expect(draft.resolvedTarget == .tfq(rateX2: 4))
        #expect(draft.containerFormat == .safetensors)
        #expect(draft.toRequest().target == .tfq(rateX2: 4))
    }

    @Test("UniversalSourceReader detects TFQ6 checkpoints and preflight marks streaming mode")
    func preflightAndSourceDetection() throws {
        let dir = FileManager.default.temporaryDirectory.appending(component: "tfq6-det-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let cfg: [String: Any] = [
            "model_type": "qwen3",
            "quantization": ["quant_method": "tfq6", "mode": "tfq6", "rate_x2": 4, "bits": 2, "bpw": 2.0],
        ]
        try JSONSerialization.data(withJSONObject: cfg).write(to: dir.appending(component: "config.json"))
        let detected = try UniversalSourceReader.detect(at: dir)
        #expect(detected.format == "tfq:2.0")
        #expect(detected.requiresCanonicalDecode)
        #expect(!UniversalModelConverter.isResidentConversion(detected: detected, target: .tfq(rateX2: 4)))
        let affineSrc = DetectedSourceCheckpoint(format: "affine:3:64", effectiveBPW: 3.5, totalBytes: 1000, requiresCanonicalDecode: false)
        #expect(!UniversalModelConverter.needsCanonicalStaging(detected: affineSrc, target: .tfq(rateX2: 4)))
    }

    @Test("TinyModel converts dense -> tfq:2.0 -> affine:4:64 cleanly and emits decodable .tffp6 shards")
    func tinyModelRoundTrip() async throws {
        guard Device.defaultDevice() == .gpu else { return }
        let root = FileManager.default.temporaryDirectory.appending(component: "tfq6-tiny-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let srcDir = root.appending(component: "src")
        try makeTinyQwen3Directory(at: srcDir)
        let tfqDir = root.appending(component: "tfq2")
        let affineDir = root.appending(component: "affine4")
        let reqTFQ = ModelConversionRequest(source: srcDir.path, outputId: "local/tiny-tfq2", target: .tfq(rateX2: 4), recipe: "rtn")
        _ = try await UniversalModelConverter.convertToDirectory(request: reqTFQ, sourceURL: srcDir, outputURL: tfqDir) { _ in }
        let detectedTFQ = try UniversalSourceReader.detect(at: tfqDir)
        #expect(detectedTFQ.format == "tfq:2.0")
        let reqAffine = ModelConversionRequest(source: tfqDir.path, outputId: "local/tiny-aff4", target: .affine(bits: 4, groupSize: 64), recipe: "rtn")
        _ = try await UniversalModelConverter.convertToDirectory(request: reqAffine, sourceURL: tfqDir, outputURL: affineDir) { _ in }
        let detectedAff = try UniversalSourceReader.detect(at: affineDir)
        #expect(detectedAff.format.hasPrefix("affine:4:"))

        let shardSrc = root.appending(component: "shard128")
        try FileManager.default.createDirectory(at: shardSrc, withIntermediateDirectories: true)
        try save(arrays: ["model.layers.0.self_attn.q_proj.weight": (MLXRandom.normal([128, 128]) * Float(0.05)).asType(.bfloat16)],
                 url: shardSrc.appending(component: "model.safetensors"))
        try Data(#"{"model_type":"qwen3"}"#.utf8).write(to: shardSrc.appending(component: "config.json"))
        let shardTFQ = root.appending(component: "shard128-tfq2")
        let shardReq = ModelConversionRequest(source: shardSrc.path, outputId: "local/s128", target: .tfq(rateX2: 4), recipe: "rtn")
        _ = try await UniversalModelConverter.convertToDirectory(request: shardReq, sourceURL: shardSrc, outputURL: shardTFQ) { _ in }
        #expect(!TFQ6NativeLoader.shardURLs(in: shardTFQ).isEmpty)
        let shardDec = root.appending(component: "shard128-dec")
        _ = try UniversalSourceReader.exportTFQ6Shards(from: shardTFQ, to: shardDec, dtype: .bfloat16, onStep: nil)
        #expect(TFQ6NativeLoader.shardURLs(in: shardDec).isEmpty)
        #expect((try UniversalSourceReader.detect(at: shardDec)).format == "dense:bf16")
        let decoded = try loadArrays(url: shardDec.appending(component: "model.safetensors"))
        #expect(decoded["model.layers.0.self_attn.q_proj.weight"]?.shape == [128, 128])
    }

    @Test("Half-bit TFQ6 inspects intact and loader sanitizes config and resolves VLM module prefixes")
    func halfBitInspectAndLoaderHelpers() async throws {
        let root = FileManager.default.temporaryDirectory.appending(component: "tfq6-half-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let srcDir = root.appending(component: "src")
        try makeTinyQwen3Directory(at: srcDir)
        let tfqDir = root.appending(component: "tfq15")
        let req = ModelConversionRequest(source: srcDir.path, outputId: "local/tiny-tfq15", target: .tfq(rateX2: 3), recipe: "rtn")
        _ = try await UniversalModelConverter.convertToDirectory(request: req, sourceURL: srcDir, outputURL: tfqDir) { _ in }
        let report = await ModelInspector().inspect(modelIdOrPath: tfqDir.path)
        #expect(report.intact)
        #expect(report.errors.isEmpty)
        #expect(report.bitWidthDescription.contains("1.5-bit TFQ6"))

        let rawCfg = Data(#"{"model_type":"qwen3_5","quantization":{"quant_method":"tfq6","rate_x2":3},"quantization_config":{"bits":4}}"#.utf8)
        let clean = TFQ6NativeLoader.sanitizedConfigData(rawCfg)
        let cleanJSON = try #require(try JSONSerialization.jsonObject(with: clean) as? [String: Any])
        #expect(cleanJSON["model_type"] as? String == "qwen3_5")
        #expect(cleanJSON["quantization"] == nil)
        #expect(cleanJSON["quantization_config"] == nil)

        let dummy = Linear(4, 4)
        let vlmMap: [String: Module] = ["language_model.model.layers.0.mlp.gate_proj": dummy]
        let llmMap: [String: Module] = ["model.layers.0.mlp.gate_proj": dummy]
        #expect(TFQ6NativeLoader.resolveModulePath("language_model.model.layers.0.mlp.gate_proj", in: vlmMap) == "language_model.model.layers.0.mlp.gate_proj")
        #expect(TFQ6NativeLoader.resolveModulePath("model.layers.0.mlp.gate_proj", in: vlmMap) == "language_model.model.layers.0.mlp.gate_proj")
        #expect(TFQ6NativeLoader.resolveModulePath("language_model.model.layers.0.mlp.gate_proj", in: llmMap) == "model.layers.0.mlp.gate_proj")
        #expect(TFQ6NativeLoader.resolveModulePath("vision_tower.patch_embed.proj", in: llmMap) == nil)
        #expect(!UniversalModelConverter.isTFQ6EligibleLinear(base: "vision_tower.pos_embed", tensor: MLXArray.zeros([2304, 1024])))
        #expect(!UniversalModelConverter.isTFQ6EligibleLinear(base: "vision_tower.blocks.0.attn.qkv", tensor: MLXArray.zeros([3072, 1024])))
        #expect(!UniversalModelConverter.isTFQ6EligibleLinear(base: "model.word_embeddings", tensor: MLXArray.zeros([1024, 1024])))
        #expect(UniversalModelConverter.isTFQ6ResidualEmbedding(base: "model.word_embeddings", tensor: MLXArray.zeros([1024, 1024]), key: "model.word_embeddings.weight"))
    }

    private func makeTinyQwen3Directory(at dir: URL) throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let model = try TinyModel.make(.qwen3)
        let flat = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        try save(arrays: flat, url: dir.appending(component: "model.safetensors"))
        var cfg = (try JSONSerialization.jsonObject(with: Data(TinyModel.Family.qwen3.config.utf8)) as? [String: Any]) ?? [:]
        cfg["model_type"] = "qwen3"
        try JSONSerialization.data(withJSONObject: cfg).write(to: dir.appending(component: "config.json"))
        try Data(#"{"tokenizer_class": "LlamaTokenizerFast", "legacy": false}"#.utf8)
            .write(to: dir.appending(component: "tokenizer_config.json"))
    }
}
