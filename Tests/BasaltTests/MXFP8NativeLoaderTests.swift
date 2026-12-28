import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("MXFP8 directory export and native reload (#1779)", .serialized)
struct MXFP8NativeLoaderTests {
    private func export(_ family: TinyModel.Family, under root: URL) async throws -> URL {
        let source = root.appending(component: "source")
        try FileManager.default.createDirectory(at: source, withIntermediateDirectories: true)
        var config = try #require(try JSONSerialization.jsonObject(with: Data(family.config.utf8)) as? [String: Any])
        if family == .qwen3Small { config["model_type"] = "qwen3" }
        try JSONSerialization.data(withJSONObject: config).write(to: source.appending(component: "config.json"))
        let model = try TinyModel.make(family)
        let arrays = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        try save(arrays: arrays, metadata: ["format": "mlx"], url: source.appending(component: "model.safetensors"))
        let directory = root.appending(component: "mxfp8")
        let request = FP8ExportRequest(mode: .mxfp8, sourceURL: source, outputURL: directory)
        _ = try await UniversalModelConverter.convertFP8Directory(request: request)
        return directory
    }

    private func reference(_ family: TinyModel.Family, raw: [String: MLXArray]) throws -> any LanguageModel {
        var dense = raw
        for (key, scale) in raw where key.hasSuffix(".weight_scale_inv") {
            let name = String(key.dropLast(".weight_scale_inv".count)) + ".weight"
            let codes = try #require(raw[name])
            dense[name] = try UniversalSourceReader.dequantizeHFMXFP8(codes, scaleInv: scale, dtype: .float32)
            dense.removeValue(forKey: key)
        }
        let model = try TinyModel.make(family)
        try model.update(parameters: ModuleParameters.unflattened(dense), verify: [.all])
        try model.prepare()
        return model
    }

    @Test(arguments: [TinyModel.Family.qwen3Small, .qwen35])
    func converterToNativeDecode(_ family: TinyModel.Family) async throws {
        let root = try BlockFP8TestFixtures.makeTempDirectory("mx-load")
        defer { try? FileManager.default.removeItem(at: root) }
        let directory = try await export(family, under: root)
        try #require(HFBlockFP8NativeLoader.isBlockFP8Checkpoint(at: directory))
        let manifest = try SafetensorsIndexResolver.resolve(in: directory)
        try #require(manifest.shardURLs.count == 1)
        let (raw, metadata) = try loadArraysAndMetadata(url: manifest.shardURLs[0])
        let config = try Data(contentsOf: directory.appending(component: "config.json"))
        let tensors = raw.mapValues { ModelInspector.Tensor(dtype: $0.dtype == .uint8 ? "U8" : "F32", shape: $0.shape, end: 0) }
        let problems = await ModelDeepCheck.loadProblems(configuration: config, tensors: tensors, metadata: metadata)
        #expect(problems.isEmpty)
        let prompt: [Int32] = [3, 7, 11, 15, 19, 23, 27, 31]
        let baseline = try BlockFP8TestFixtures.runPrefillAndDecode(
            model: reference(family, raw: raw), prompt: prompt, decodeSteps: 3)
        let expected = raw.keys.filter { $0.hasSuffix(".weight_scale_inv") }.count
        let stem = family == .qwen3Small ? "model.layers.0.mlp.down_proj" : "model.layers.0.linear_attn.in_proj_a"
        let codes = try #require(raw[stem + ".weight"]).asArray(UInt8.self)
        let scales = try #require(raw[stem + ".weight_scale_inv"]).asArray(UInt8.self)
        let container = try #require(try await HFBlockFP8NativeLoader.loadContainer(from: directory, tokenizerLoader: ByteTokenizerLoader()))
        try await container.perform { context in
            let layers = context.model.leafModules().flattened().compactMap { path, module in
                (module as? QuantizedLinear).map { (path, $0) }
            }
            try #require(layers.count == expected)
            let layer = try #require(layers.first { $0.0 == stem }?.1)
            #expect(layer.mode == .mxfp8)
            #expect(layer.weight.dtype == .uint32)
            #expect(layer.weight.view(dtype: .uint8).asArray(UInt8.self) == codes)
            #expect(layer.scales.asArray(UInt8.self) == scales)
            let run = try BlockFP8TestFixtures.runPrefillAndDecode(model: context.model, prompt: prompt, decodeSteps: 3)
            #expect(run.greedyTokens == baseline.greedyTokens)
            #expect(try BlockFP8TestFixtures.maxAbsDiff(run.prefillFlat, baseline.prefillFlat) < 1e-3)
            #expect(try BlockFP8TestFixtures.maxDecodeDiff(run.decodeFlats, baseline.decodeFlats) < 1e-3)
        }
    }

    @Test func rejectsInvalidPairsAndMixedFormats() throws {
        let codes = MLXArray.zeros([4, 64], dtype: .uint8)
        let scales = MLXArray.ones([4, 2], dtype: .uint8)
        let valid = ["m.weight": codes, "m.weight_scale_inv": scales]
        let packed = try HFBlockFP8NativeLoader.packMXFP8(valid)
        #expect(packed["m.weight"]?.shape == [4, 16])
        #expect(packed["m.scales"]?.shape == [4, 2])
        #expect(packed["m.weight_scale_inv"] == nil)
        let invalid = [
            ["m.weight": codes],
            ["m.weight_scale_inv": scales],
            ["m.weight": codes, "m.weight_scale_inv": scales.asType(.float32)],
            ["m.weight": codes.asType(.float16), "m.weight_scale_inv": scales],
            ["m.weight": codes, "m.weight_scale_inv": scales.reshaped(2, 4)],
            ["m.weight": MLXArray.zeros([4, 63], dtype: .uint8), "m.weight_scale_inv": scales],
        ] + [".scales", ".biases", ".weight_scale"].map { valid.merging(["m" + $0: scales]) { _, value in value } }
        for weights in invalid {
            #expect(throws: BasaltError.self) { try HFBlockFP8NativeLoader.packMXFP8(weights) }
        }
    }

    @Test func splitIndexedPairsAndUnindexedDuplicates() async throws {
        let root = try BlockFP8TestFixtures.makeTempDirectory("mx-split")
        defer { try? FileManager.default.removeItem(at: root) }
        let source = try await export(.qwen3Small, under: root)
        let dir = root.appending(component: "split")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: false)
        try FileManager.default.copyItem(at: source.appending(component: "config.json"), to: dir.appending(component: "config.json"))
        let manifest = try SafetensorsIndexResolver.resolve(in: source)
        let (raw, meta) = try loadArraysAndMetadata(url: #require(manifest.shardURLs.first))
        var codes = raw.filter { !$0.key.hasSuffix(".weight_scale_inv") }
        let scales = raw.filter { $0.key.hasSuffix(".weight_scale_inv") }
        let a = "model-1.safetensors"
        let b = "model-2.safetensors"
        let map = Dictionary(uniqueKeysWithValues: raw.keys.map { ($0, codes[$0] == nil ? b : a) })
        let pair = try #require(scales.first)
        codes[pair.key] = MLXArray.zeros([1], dtype: .float32)
        try save(arrays: codes, metadata: meta, url: dir.appending(component: a))
        try save(arrays: scales, metadata: meta, url: dir.appending(component: b))
        let index = dir.appending(component: SafetensorsIndexResolver.indexFilename)
        try JSONSerialization.data(withJSONObject: ["weight_map": map]).write(to: index)
        _ = try #require(try await HFBlockFP8NativeLoader.loadContainer(from: dir, tokenizerLoader: ByteTokenizerLoader()))
        try FileManager.default.removeItem(at: index)
        await #expect(throws: BasaltError.self) {
            _ = try await HFBlockFP8NativeLoader.load(from: dir, tokenizerLoader: ByteTokenizerLoader())
        }
    }

    @Test func nativeMLXAndOtherFormatsKeepTheirOwnRoutes() throws {
        #expect(!HFBlockFP8NativeLoader.hasMXFP8Storage(["m.weight", "m.scales"]))
        var q = UniversalModelConverter.buildFP8QuantizationConfig(mode: .mxfp8, granularity: .perChannel)
        #expect(HFBlockFP8NativeLoader.isExportedMXFP8(["quantization_config": q]))
        #expect(!HFBlockFP8NativeLoader.isExportedMXFP8(["quantization_config": q, "quantization": q]))
        q["weight_block_size"] = [true, 32] as [Any]
        #expect(!HFBlockFP8NativeLoader.isExportedMXFP8(["quantization_config": q]))
        q["weight_block_size"] = [1, 32]
        q["fmt"] = "e5m2"
        #expect(!HFBlockFP8NativeLoader.isExportedMXFP8(["quantization_config": q]))
    }
}
