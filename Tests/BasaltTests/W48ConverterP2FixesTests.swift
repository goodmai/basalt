import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("W48ConverterP2FixesTests", .serialized)
struct W48ConverterP2FixesTests {
    static func makeTempDir(_ name: String) throws -> URL {
        let url = FileManager.default.temporaryDirectory.appending(component: "w48-p2-\(name)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    static func writeJSON(_ object: [String: Any], to url: URL) throws {
        let data = try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys])
        try data.write(to: url)
    }

    static func readJSON(at url: URL) throws -> [String: Any] {
        let data = try Data(contentsOf: url)
        return try #require(try JSONSerialization.jsonObject(with: data) as? [String: Any])
    }

    static func assertFiniteLogits(in container: ModelContainer) async {
        let finite = await container.perform { ctx in
            let prompt = MLXArray([Int32(1), 2, 3, 4], [1, 4])
            let logits = ctx.model(LMInput.Text(tokens: prompt), cache: nil, state: nil).logits.asType(.float32)
            eval(logits)
            return logits.asArray(Float.self).allSatisfy(\.isFinite)
        }
        #expect(finite)
    }

    @Test("GGUFImporter.layout resolves generic qwen2, qwen3, llama, mistral, gemma4, and qwen3_vl templates while preserving linear-attention validation")
    func ggufImporterGenericLayoutFallback() throws {
        let root = try Self.makeTempDir("gguf-layouts")
        defer { try? FileManager.default.removeItem(at: root) }

        func resolvedLayout(name: String, config: [String: Any]) throws -> any GGUFTensorLayout {
            let dir = root.appending(component: name)
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            try Self.writeJSON(config, to: dir.appending(component: "config.json"))
            return try GGUFImporter.layout(template: dir)
        }

        let qwen2 = try #require(try resolvedLayout(name: "qwen2", config: ["model_type": "qwen2"]) as? GGUFQwen2Layout)
        #expect(qwen2.prefix == "model.")
        let qwen3 = try #require(try resolvedLayout(name: "qwen3", config: ["model_type": "qwen3"]) as? GGUFQwen3Layout)
        #expect(qwen3.prefix == "model.")
        let mistral = try #require(try resolvedLayout(name: "mistral", config: ["model_type": "mistral"]) as? GGUFLlamaLayout)
        #expect(mistral.prefix == "model.")
        let gemma4 = try #require(try resolvedLayout(name: "gemma4", config: ["model_type": "gemma4_text"]) as? GGUFGemma4Layout)
        #expect(gemma4.prefix == "model.")
        let gemma4VLM = try #require(
            try resolvedLayout(name: "gemma4-vlm", config: ["model_type": "gemma4", "text_config": ["model_type": "gemma4_text"]]) as? GGUFGemma4Layout
        )
        #expect(gemma4VLM.prefix == "language_model.model.")
        let qwen3VL = try #require(
            try resolvedLayout(name: "qwen3-vl", config: ["model_type": "qwen3_vl", "text_config": ["model_type": "qwen3_vl_text"]]) as? GGUFQwen3VLLayout
        )
        #expect(qwen3VL.prefix == "language_model.model.")

        let unsupported = root.appending(component: "unsupported")
        try FileManager.default.createDirectory(at: unsupported, withIntermediateDirectories: true)
        try Self.writeJSON(["model_type": "unsupported_family"], to: unsupported.appending(component: "config.json"))
        #expect(throws: BasaltError.self) { _ = try GGUFImporter.layout(template: unsupported) }

        let badLinear = root.appending(component: "bad-linear")
        try FileManager.default.createDirectory(at: badLinear, withIntermediateDirectories: true)
        try Self.writeJSON([
            "model_type": "qwen3_5",
            "linear_num_key_heads": 0,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 16,
        ], to: badLinear.appending(component: "config.json"))
        #expect(throws: BasaltError.self) { _ = try GGUFImporter.layout(template: badLinear) }
    }

    @Test("GGUFImporter imports a generic qwen3 GGUF checkpoint with affine grid via layout(template:)")
    func ggufImporterGenericAffineImport() throws {
        let root = try Self.makeTempDir("gguf-affine")
        defer { try? FileManager.default.removeItem(at: root) }
        let template = root.appending(component: "template")
        let output = root.appending(component: "out")
        try FileManager.default.createDirectory(at: template, withIntermediateDirectories: true)
        try Self.writeJSON(["model_type": "qwen3", "hidden_size": 64], to: template.appending(component: "config.json"))

        let tensors = [
            GGUFImportTests.Tensor(name: "token_embd.weight", type: .q8_0, dims: [64, 16], bytes: GGUFKernelTests.blocks(.q8_0, count: 32, seed: 1)),
            GGUFImportTests.Tensor(name: "blk.0.attn_q.weight", type: .q8_0, dims: [64, 64], bytes: GGUFKernelTests.blocks(.q8_0, count: 128, seed: 2)),
            GGUFImportTests.Tensor(name: "blk.0.attn_q_norm.weight", type: .f32, dims: [16], bytes: GGUFImportTests.floats([Float](repeating: 1.0, count: 16))),
            GGUFImportTests.Tensor(name: "output_norm.weight", type: .f32, dims: [64], bytes: GGUFImportTests.floats([Float](repeating: 1.0, count: 64))),
        ]
        let ggufURL = root.appending(component: "tiny-qwen3.gguf")
        try GGUFImportTests.gguf(tensors).write(to: ggufURL)

        let layout = try #require(try GGUFImporter.layout(template: template) as? GGUFQwen3Layout)
        let importer = GGUFImporter(file: try GGUFFile(url: ggufURL), layout: layout, grid: .affine, groupSize: 64, minimumBits: 4)
        let summary = try importer.run(output: output, template: template)
        #expect(summary.skipped.isEmpty)
        #expect(summary.tensors == 4)
        #expect((summary.bits[8] ?? 0) == 2)

        let outCfg = try Self.readJSON(at: output.appending(component: "config.json"))
        let quant = try #require(outCfg["quantization"] as? [String: Any])
        #expect(quant["mode"] as? String == "affine")
        #expect(quant["group_size"] as? Int == 64)
    }
}

extension W48ConverterP2FixesTests {
    @Test("BasisTransformConverter strips stale quantization and quantization_config keys when converting affine source to FlatQuant and LIRQuant")
    func basisTransformStripsStaleQuantizationKeys() async throws {
        let root = try Self.makeTempDir("basis-strip")
        defer { try? FileManager.default.removeItem(at: root) }
        let denseDir = try PackedCheckpointFixtures.source(.qwen3Small, under: root)
        let affineDir = root.appending(component: "affine-4-64")
        _ = try WeightConverter(precision: .affine(bits: 4, groupSize: 64)).run(source: denseDir, output: affineDir)
        let affineCfg = try Self.readJSON(at: affineDir.appending(component: "config.json"))
        #expect(affineCfg["quantization"] != nil && affineCfg["quantization_config"] != nil)

        let targets: [(String, QuantizationTarget, String, String)] = [
            ("fq", .flatQuant(bits: 4, groupSize: 64), BasisTransformNativeLoader.flatQuantConfigKey, "flatquant:4:64"),
            ("lir", .lirQuant(bits: 4, groupSize: 64, subspaceDim: 64), BasisTransformNativeLoader.lirQuantConfigKey, "lirquant:4:64:64"),
        ]
        for (slug, target, manifestKey, expectedFormat) in targets {
            let outDir = root.appending(component: slug)
            let res = try await BasisTransformConverter.convertDirectory(
                source: affineDir, output: outDir, target: target, calibrationText: "a b ab a b ab"
            )
            #expect(res.quantizedLayers > 0 && res.shards >= 1)

            let outCfg = try Self.readJSON(at: outDir.appending(component: "config.json"))
            #expect(outCfg["quantization"] == nil && outCfg["quantization_config"] == nil)
            #expect(outCfg[manifestKey] != nil)
            #expect(try UniversalSourceReader.detect(at: outDir).format == expectedFormat)

            let container = try #require(
                try await BasisTransformNativeLoader.loadContainer(from: outDir, tokenizerLoader: ByteTokenizerLoader())
            )
            await Self.assertFiniteLogits(in: container)
            let inspected = await ModelInspector().inspect(modelIdOrPath: outDir.path)
            #expect(inspected.intact)
        }
    }

    private static func makeFP8Fixture(
        in root: URL,
        name: String,
        quantConfig: [String: Any],
        weight: MLXArray,
        scale: MLXArray
    ) throws -> URL {
        let dir = root.appending(component: name)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try writeJSON(["model_type": "qwen3", "quantization_config": quantConfig], to: dir.appending(component: "config.json"))
        try save(
            arrays: ["model.layers.0.proj.weight": weight, "model.layers.0.proj.weight_scale_inv": scale],
            url: dir.appending(component: "model.safetensors")
        )
        return dir
    }

    @Test("UniversalSourceReader distinguishes block-FP8 [128,128], [32,32], and unblocked weight_scale_inv from true hf:mxfp8")
    func blockFP8VsHFMXFP8Detection() async throws {
        let root = try Self.makeTempDir("fp8-detect")
        defer { try? FileManager.default.removeItem(at: root) }
        let w4x4 = MLXArray([UInt8](repeating: 0x38, count: 16), [4, 4])
        let w2x32 = MLXArray([UInt8](repeating: 0x38, count: 64), [2, 32])

        let block128 = try Self.makeFP8Fixture(
            in: root, name: "block128",
            quantConfig: ["quant_method": "fp8", "fmt": "e4m3", "activation_scheme": "dynamic", "weight_block_size": [128, 128]],
            weight: w4x4, scale: MLXArray([Float(0.5)], [1, 1])
        )
        let det128 = try UniversalSourceReader.detect(at: block128)
        #expect(det128.format == "hf:fp8" && det128.effectiveBPW == 8.0 && det128.requiresCanonicalDecode)
        let dense128 = root.appending(component: "dense128")
        _ = try await UniversalSourceReader.exportCanonicalDense(from: block128, to: dense128, dtype: .float32)
        let decoded128 = try #require(try loadArrays(url: dense128.appending(component: "model.safetensors"))["model.layers.0.proj.weight"])
        eval(decoded128)
        #expect(decoded128.asArray(Float.self).allSatisfy { abs($0 - 0.5) < 1e-5 })

        let cases: [(String, [String: Any], MLXArray, MLXArray, String)] = [
            ("block32", ["quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [32, 32]], w4x4, MLXArray([Float(1.0)], [1, 1]), "hf:fp8"),
            ("pertensor", ["quant_method": "fp8", "fmt": "e4m3"], w4x4, MLXArray([Float(2.0)], [1]), "hf:fp8"),
            ("fp8-1x32", ["quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [1, 32]], w2x32, MLXArray([UInt8](repeating: 127, count: 2), [2, 1]), "hf:mxfp8"),
            ("explicit-mxfp8", ["quant_method": "mxfp8", "weight_block_size": [1, 32]], w2x32, MLXArray([UInt8](repeating: 127, count: 2), [2, 1]), "hf:mxfp8"),
        ]
        for (name, quant, weight, scale, expected) in cases {
            let dir = try Self.makeFP8Fixture(in: root, name: name, quantConfig: quant, weight: weight, scale: scale)
            #expect(try UniversalSourceReader.detect(at: dir).format == expected)
        }
    }
}

extension W48ConverterP2FixesTests {
    @Test("FP8 converter quantizes 3D MoE stacked expert tensors, skips conv1d, and round-trips to dense")
    func fp8Supports3DMoETensors() async throws {
        #expect(UniversalModelConverter.isEligibleForFP8Quantization(
            key: "model.layers.0.mlp.switch_mlp.gate_proj.weight", shape: [8, 32, 64], dtype: .bfloat16, mode: .mxfp8
        ))
        #expect(!UniversalModelConverter.isEligibleForFP8Quantization(
            key: "model.layers.0.mlp.switch_mlp.gate_proj.weight", shape: [8, 32, 48], dtype: .bfloat16, mode: .mxfp8
        ))
        #expect(UniversalModelConverter.isEligibleForFP8Quantization(
            key: "model.layers.0.mlp.switch_mlp.gate_proj.weight", shape: [8, 32, 48], dtype: .bfloat16, mode: .fp8E4M3
        ))
        #expect(!UniversalModelConverter.isEligibleForFP8Quantization(
            key: "model.layers.0.linear_attn.conv1d.weight", shape: [128, 4, 1], dtype: .bfloat16, mode: .fp8E4M3
        ))
        #expect(!UniversalModelConverter.isEligibleForFP8Quantization(
            key: "model.layers.0.mlp.switch_mlp.gate_proj.weight", shape: [2, 8, 32, 64], dtype: .bfloat16, mode: .fp8E4M3
        ))

        let root = try Self.makeTempDir("fp8-moe")
        defer { try? FileManager.default.removeItem(at: root) }
        let source = try PackedCheckpointFixtures.source(.qwen3Moe, under: root)
        let moeKey = "model.layers.0.mlp.switch_mlp.gate_proj.weight"
        let moeStem = "model.layers.0.mlp.switch_mlp.gate_proj"
        let origWeight = try #require(try loadArrays(url: source.appending(component: "model.safetensors"))[moeKey])

        for gran in [FP8ScaleGranularity.perChannel, .perTensor] {
            let fp8Dir = root.appending(component: "fp8-\(gran.rawValue)")
            let denseDir = root.appending(component: "fp8-dense-\(gran.rawValue)")
            _ = try await UniversalModelConverter.convertFP8Directory(
                request: FP8ExportRequest(mode: .fp8E4M3, granularity: gran, sourceURL: source, outputURL: fp8Dir)
            )
            let packed = try loadArrays(url: fp8Dir.appending(component: "model.safetensors"))
            let qW = try #require(packed[moeKey])
            let qS = try #require(packed[moeStem + ".weight_scale"])
            #expect(qW.dtype == .uint8 && qW.shape == origWeight.shape)
            #expect(qS.shape == (gran == .perTensor ? [1] : [origWeight.dim(0), origWeight.dim(1), 1]))
            #expect(try UniversalSourceReader.detect(at: fp8Dir).format == "hf:fp8")
            _ = try await UniversalSourceReader.exportCanonicalDense(from: fp8Dir, to: denseDir, dtype: .float32)
            let rec = try #require(try loadArrays(url: denseDir.appending(component: "model.safetensors"))[moeKey])
            eval(rec)
            #expect(rec.shape == origWeight.shape && Wave2425TinyModelParityTests.relError(rec, origWeight) < 0.15)
        }
    }

    @Test("MXFP8 converter quantizes 3D MoE stacked expert tensors, round-trips to dense, and loads QuantizedSwitchLinear natively")
    func mxfp8Supports3DMoETensors() async throws {
        let root = try Self.makeTempDir("mxfp8-moe")
        defer { try? FileManager.default.removeItem(at: root) }
        let source = try PackedCheckpointFixtures.source(.qwen3Moe, under: root)
        let moeKey = "model.layers.0.mlp.switch_mlp.gate_proj.weight"
        let moeStem = "model.layers.0.mlp.switch_mlp.gate_proj"
        let origWeight = try #require(try loadArrays(url: source.appending(component: "model.safetensors"))[moeKey])

        let mxDir = root.appending(component: "mxfp8-moe")
        let mxDense = root.appending(component: "mxfp8-moe-dense")
        _ = try await UniversalModelConverter.convertFP8Directory(
            request: FP8ExportRequest(mode: .mxfp8, sourceURL: source, outputURL: mxDir)
        )
        let mxArrays = try loadArrays(url: mxDir.appending(component: "model.safetensors"))
        #expect(mxArrays[moeKey]?.dtype == .uint8 && mxArrays[moeKey]?.shape == origWeight.shape)
        #expect(mxArrays[moeStem + ".weight_scale_inv"]?.dtype == .uint8)
        #expect(mxArrays[moeStem + ".weight_scale_inv"]?.shape == [origWeight.dim(0), origWeight.dim(1), origWeight.dim(2) / 32])
        #expect(try UniversalSourceReader.detect(at: mxDir).format == "hf:mxfp8")
        _ = try await UniversalSourceReader.exportCanonicalDense(from: mxDir, to: mxDense, dtype: .float32)
        let mxRec = try #require(try loadArrays(url: mxDense.appending(component: "model.safetensors"))[moeKey])
        eval(mxRec)
        #expect(mxRec.shape == origWeight.shape && Wave2425TinyModelParityTests.relError(mxRec, origWeight) < 0.15)

        let mxContainer = try #require(
            try await HFBlockFP8NativeLoader.loadContainer(from: mxDir, tokenizerLoader: ByteTokenizerLoader())
        )
        let switchModes = await mxContainer.perform { ctx in
            ctx.model.leafModules().flattened().compactMap { ($0.1 as? QuantizedSwitchLinear)?.mode }
        }
        #expect(!switchModes.isEmpty && switchModes.allSatisfy { $0 == .mxfp8 })
        await Self.assertFiniteLogits(in: mxContainer)
    }

    @Test("MXFP6 converter, canonical decoder, and native loader support 3D MoE stacked expert tensors while rejecting conv1d")
    func mxfp6Supports3DMoETensors() async throws {
        #expect(UniversalModelConverter.isMXFP6EligibleWeight(
            key: "model.layers.0.mlp.switch_mlp.gate_proj.weight", shape: [8, 32, 64], dtypeString: "BF16"
        ))
        #expect(!UniversalModelConverter.isMXFP6EligibleWeight(
            key: "model.layers.0.mlp.switch_mlp.gate_proj.weight", shape: [8, 32, 48], dtypeString: "BF16"
        ))
        #expect(!UniversalModelConverter.isMXFP6EligibleWeight(
            key: "model.layers.0.linear_attn.conv1d.weight", shape: [64, 4, 32], dtypeString: "BF16"
        ))

        let synth3D = (MLXRandom.normal([4, 16, 64], key: MLXRandom.key(4803)) * Float(0.25)).asType(.bfloat16)
        let encoded3D = try UniversalModelConverter.encodeMXFP6Tensor(
            baseKey: "model.layers.0.mlp.switch_mlp.gate_proj", weight: synth3D, format: .e3m2
        )
        #expect(encoded3D["model.layers.0.mlp.switch_mlp.gate_proj.weight"]?.shape == [4, 16, 48])
        #expect(encoded3D["model.layers.0.mlp.switch_mlp.gate_proj.scales"]?.shape == [4, 16, 2])

        let root = try Self.makeTempDir("mxfp6-moe")
        defer { try? FileManager.default.removeItem(at: root) }
        let source = try PackedCheckpointFixtures.source(.qwen3Moe, under: root)
        let moeKey = "model.layers.0.mlp.switch_mlp.gate_proj.weight"
        let moeStem = "model.layers.0.mlp.switch_mlp.gate_proj"
        let origWeight = try #require(try loadArrays(url: source.appending(component: "model.safetensors"))[moeKey])

        let outDir = root.appending(component: "mxfp6-moe")
        let denseDir = root.appending(component: "mxfp6-moe-dense")
        let req = ModelConversionRequest(source: source.path, outputId: "mxfp6-moe", target: .mxfp6(format: .e3m2))
        _ = try await UniversalModelConverter.convertMXFP6Directory(
            request: req, sourceURL: source, outputURL: outDir, format: .e3m2, onProgress: { _ in }
        )

        let (raw, meta) = try loadArraysAndMetadata(url: outDir.appending(component: "model.safetensors"))
        #expect(raw[moeKey]?.dtype == .uint8 && raw[moeKey]?.shape == [origWeight.dim(0), origWeight.dim(1), (origWeight.dim(2) / 4) * 3])
        #expect(raw[moeStem + ".scales"]?.dtype == .uint8 && raw[moeStem + ".scales"]?.shape == [origWeight.dim(0), origWeight.dim(1), origWeight.dim(2) / 32])
        let metaText = try #require(meta[UniversalModelConverter.mxfp6MetadataPrefix + moeStem])
        let decodedMeta = try JSONDecoder().decode(MXFP6TensorMeta.self, from: Data(metaText.utf8))
        #expect(decodedMeta.experts == origWeight.dim(0) && decodedMeta.rows == origWeight.dim(1) && decodedMeta.cols == origWeight.dim(2))

        let cfgData = try Data(contentsOf: outDir.appending(component: "config.json"))
        let headerTensors = raw.mapValues { ModelInspector.Tensor(dtype: $0.dtype == .uint8 ? "U8" : "F32", shape: $0.shape, end: 0) }
        let problems = await ModelDeepCheck.loadProblems(configuration: cfgData, tensors: headerTensors, metadata: meta)
        #expect(problems.isEmpty)

        #expect(try UniversalSourceReader.detect(at: outDir).format == "mxfp6:e3m2")
        _ = try await UniversalSourceReader.exportCanonicalDense(from: outDir, to: denseDir, dtype: .float32)
        let rec = try #require(try loadArrays(url: denseDir.appending(component: "model.safetensors"))[moeKey])
        eval(rec)
        #expect(rec.shape == origWeight.shape && Wave2425TinyModelParityTests.relError(rec, origWeight) < 0.25)

        let loaded = try #require(
            try await NativePackedLoader.loadContainer(from: outDir, tokenizerLoader: ByteTokenizerLoader())
        )
        await Self.assertFiniteLogits(in: loaded)
    }
}

extension W48ConverterP2FixesTests {
    @Test("MXFP6 rejects oversized flattened axes and decoded widths before MLX shape conversion")
    func mxfp6BoundsDecodedAxes() throws {
        let key = "model.layers.0.mlp.switch_mlp.gate_proj.weight"
        let limit = Int(Int32.max)
        let shape = [65_536, 32_768, 32]
        for invalid in [shape, [2, limit, 32], [1, limit + 1], [1, 1, limit + 1], [Int.max, Int.max, 64]] {
            try #require(!UniversalModelConverter.isMXFP6EligibleWeight(key: key, shape: invalid, dtypeString: "F16"))
        }
        for valid in [[1, 32], [8, 1024, 64], [limit, 32], [1, limit - 31], [65_535, 32_768, 64]] {
            #expect(UniversalModelConverter.isMXFP6EligibleWeight(key: key, shape: valid, dtypeString: "BF16"))
        }
        Device.withDefaultDevice(.cpu) {
            let weight = broadcast(MLXArray(Float16(0)), to: shape)
            #expect(throws: MXFP6Error.self) {
                try UniversalModelConverter.encodeMXFP6Tensor(baseKey: key, weight: weight, format: .e3m2)
            }
            let byte = MLXArray(UInt8(0))
            let wide = MXFP6Buffers(
                packed: broadcast(byte, to: [1, 1_610_612_736]),
                scales: broadcast(byte, to: [1, 67_108_864]), rows: 1, cols: limit + 1, format: .e3m2)
            #expect(throws: MXFP6Error.invalidDimensions(rows: 1, cols: limit + 1)) {
                try MXFP6MetalKernels.validateBuffers(wide)
            }
        }
    }
}
