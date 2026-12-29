import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

enum PackedCheckpointFixtures {
    static func source(_ family: TinyModel.Family, under root: URL) throws -> URL {
        let source = root.appending(component: "source")
        try FileManager.default.createDirectory(at: source, withIntermediateDirectories: true)
        var config = try #require(try JSONSerialization.jsonObject(with: Data(family.config.utf8)) as? [String: Any])
        if family == .qwen3Small { config["model_type"] = "qwen3" }
        try JSONSerialization.data(withJSONObject: config).write(to: source.appending(component: "config.json"))
        let model = try TinyModel.make(family)
        let arrays = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        try save(arrays: arrays, metadata: ["format": "mlx"], url: source.appending(component: "model.safetensors"))
        return source
    }
}

@Suite("MXFP6 native checkpoint reload (#1779)", .serialized)
struct MXFP6NativeLoaderTests {
    private func export(
        _ family: TinyModel.Family, format: MXFP6Format, under root: URL
    ) async throws -> URL {
        let source = try PackedCheckpointFixtures.source(family, under: root)
        let directory = root.appending(component: "mxfp6")
        let request = ModelConversionRequest(source: source.path, outputId: "mxfp6", target: .mxfp6(format: format))
        _ = try await UniversalModelConverter.convertMXFP6Directory(
            request: request, sourceURL: source, outputURL: directory, format: format, onProgress: { _ in })
        return directory
    }

    private func reference(
        _ family: TinyModel.Family, raw: [String: MLXArray], format: MXFP6Format
    ) throws -> any LanguageModel {
        var dense = raw
        for (key, scales) in raw where key.hasSuffix(".scales") {
            let name = String(key.dropLast(".scales".count)) + ".weight"
            let packed = try #require(raw[name])
            let cols = scales.dim(1) * MXFP6Constants.blockSize
            let values = try MXFP6FormatCore.dequantize(
                packed: packed.asArray(UInt8.self), scales: scales.asArray(UInt8.self),
                rows: scales.dim(0), cols: cols, format: format)
            dense[name] = MLXArray(values, [scales.dim(0), cols])
            dense.removeValue(forKey: key)
        }
        let model = try TinyModel.make(family)
        try model.update(parameters: ModuleParameters.unflattened(dense), verify: [.all])
        try model.prepare()
        return model
    }

    @Test(arguments: [TinyModel.Family.qwen3Small, .qwen35], MXFP6Format.allCases)
    func nativeRoundTrip(_ family: TinyModel.Family, format: MXFP6Format) async throws {
        let root = try BlockFP8TestFixtures.makeTempDirectory("mx6-load")
        defer { try? FileManager.default.removeItem(at: root) }
        let directory = try await export(family, format: format, under: root)
        let manifest = try SafetensorsIndexResolver.resolve(in: directory)
        try #require(manifest.shardURLs.count == 1)
        let (raw, metadata) = try loadArraysAndMetadata(url: manifest.shardURLs[0])
        let config = try Data(contentsOf: directory.appending(component: "config.json"))
        let tensors = raw.mapValues { ModelInspector.Tensor(dtype: $0.dtype == .uint8 ? "U8" : "F32", shape: $0.shape, end: 0) }
        let problems = await ModelDeepCheck.loadProblems(configuration: config, tensors: tensors, metadata: metadata)
        try #require(problems.isEmpty)
        let prompt: [Int32] = [3, 7, 11, 15, 19, 23, 27, 31]
        let baseline = try BlockFP8TestFixtures.runPrefillAndDecode(
            model: reference(family, raw: raw, format: format), prompt: prompt, decodeSteps: 3)
        let expected = raw.keys.filter { $0.hasSuffix(".scales") }.count
        let stem = family == .qwen3Small ? "model.layers.0.mlp.down_proj" : "model.layers.0.linear_attn.in_proj_a"
        let codes = try #require(raw[stem + ".weight"]).asArray(UInt8.self)
        let scales = try #require(raw[stem + ".scales"]).asArray(UInt8.self)
        try Qwen4MoeWave12Fixtures.writeMinimalTokenizer(to: directory)
        let engine = MLXInferenceEngine(EngineConfiguration(wiresWorkingSet: false))
        let container = try await engine.loadContainer(from: directory)
        try await container.perform { context in
            let layers = context.model.leafModules().flattened().compactMap { path, module in
                (module as? MXFP6Linear).map { (path, $0) }
            }
            try #require(layers.count == expected)
            let layer = try #require(layers.first { $0.0 == stem }?.1)
            #expect(layer.format == format)
            #expect(layer.weight.asArray(UInt8.self) == codes)
            #expect(layer.scales.asArray(UInt8.self) == scales)
            let registry = NativeKernelStatusRegistry()
            let run = try MXFP6MetalKernels.$registry.withValue(registry) {
                try BlockFP8TestFixtures.runPrefillAndDecode(model: context.model, prompt: prompt, decodeSteps: 3)
            }
            if Device.defaultDevice() == .gpu {
                let entry = try #require(registry.snapshot().kernels.first { $0.name == MXFP6MetalKernels.gemvKernelName })
                #expect(entry.hitCount > 0)
                #expect(entry.fallbackCount == 0)
                #expect(entry.uses64BitOffsets)
            }
            #expect(run.greedyTokens == baseline.greedyTokens)
            #expect(try BlockFP8TestFixtures.maxAbsDiff(run.prefillFlat, baseline.prefillFlat) < 1e-3)
            #expect(try BlockFP8TestFixtures.maxDecodeDiff(run.decodeFlats, baseline.decodeFlats) < 1e-3)
        }
        #expect(try Data(contentsOf: directory.appending(component: "config.json")) == config)
    }

    @Test
    func publicParametersAndBias() throws {
        let layer = try MXFP6Linear.fromWeight(.ones([32, 64]), bias: .ones([32]))
        let parameters = Dictionary(uniqueKeysWithValues: layer.parameters().flattened())
        #expect(layer.shape.0 == 32)
        #expect(layer.shape.1 == 64)
        #expect(parameters["weight"]?.shape == [32, 48])
        #expect(parameters["bias"]?.shape == [32])
        #expect(parameters["scales"]?.shape == [32, 2])
        let values = layer(.zeros([1, 64])).asArray(Float.self)
        #expect(values == Array(repeating: Float(1), count: 32))
    }

    @Test
    func malformedStorageAndConfiguration() async throws {
        let root = try BlockFP8TestFixtures.makeTempDirectory("mx6-invalid")
        defer { try? FileManager.default.removeItem(at: root) }
        let directory = try await export(.qwen3Small, format: .e3m2, under: root)
        let data = try Data(contentsOf: directory.appending(component: "config.json"))
        let fields = try #require(try JSONSerialization.jsonObject(with: data) as? [String: Any])
        let q = try #require(fields["quantization"] as? [String: Any])
        let config = try #require(try MXFP6NativeLoader.Configuration(fields))
        for (key, value) in ["bits": 4, "group_size": 64, "scale_dtype": "float16", "element_format": "e2m3",
                             "mode": "affine", "quant_method": "mxfp6_e2m3"] as [String: Any] {
            var changed = fields
            changed["quantization"] = q.merging([key: value]) { _, new in new }
            #expect(throws: BasaltError.self) { _ = try MXFP6NativeLoader.Configuration(changed) }
        }
        let manifest = try SafetensorsIndexResolver.resolve(in: directory)
        let (raw, metadata) = try loadArraysAndMetadata(url: #require(manifest.shardURLs.first))
        let stem = "model.layers.0.mlp.down_proj"
        let scales = try #require(raw[stem + ".scales"])
        let model = try TinyModel.make(.qwen3Small)
        func prepare(_ arrays: [String: MLXArray], _ meta: [String: String]) throws {
            _ = try MXFP6NativeLoader.prepareWeights(arrays, metadata: meta, model: model, config: config)
        }
        for suffix in [".weight", ".scales"] {
            let missing = raw.filter { $0.key != stem + suffix }
            #expect(throws: BasaltError.self) { try prepare(missing, metadata) }
        }
        for bad in [scales.flattened(), scales.asType(.float32)] {
            let changed = raw.merging([stem + ".scales": bad]) { _, new in new }
            #expect(throws: MXFP6Error.self) { try prepare(changed, metadata) }
        }
        var wrong = metadata
        wrong["mxfp6.element_format"] = "e2m3"
        #expect(throws: BasaltError.self) { try prepare(raw, wrong) }
        #expect(model.leafModules().flattened().allSatisfy { !($0.1 is MXFP6Linear) })
    }

    @Test
    func splitScalesByIndex() async throws {
        let root = try BlockFP8TestFixtures.makeTempDirectory("mx6-split")
        defer { try? FileManager.default.removeItem(at: root) }
        let directory = try await export(.qwen3Small, format: .e2m3, under: root)
        let manifest = try SafetensorsIndexResolver.resolve(in: directory)
        let (raw, metadata) = try loadArraysAndMetadata(url: #require(manifest.shardURLs.first))
        let companions = raw.filter { $0.key.hasSuffix(".scales") }
        try #require(!companions.isEmpty)
        let map = Dictionary(uniqueKeysWithValues: raw.keys.map { ($0, companions[$0] == nil ? "a.safetensors" : "b.safetensors") })
        try save(arrays: raw.filter { companions[$0.key] == nil }, metadata: metadata, url: directory.appending(component: "a.safetensors"))
        try save(arrays: companions, metadata: metadata, url: directory.appending(component: "b.safetensors"))
        try BlockFP8HardeningFixtures.writeIndex(weightMap: map, to: directory)
        let container = try #require(try await NativePackedLoader.loadContainer(from: directory, tokenizerLoader: ByteTokenizerLoader()))
        let count = await container.perform { context in
            context.model.leafModules().flattened().count { $0.1 is MXFP6Linear }
        }
        #expect(count == companions.count)
        var wrong = metadata
        wrong["mxfp6.element_format"] = "e3m2"
        try save(arrays: companions, metadata: wrong, url: directory.appending(component: "conflict.safetensors"))
        let conflict = map.mapValues { $0 == "b.safetensors" ? "conflict.safetensors" : $0 }
        try BlockFP8HardeningFixtures.writeIndex(weightMap: conflict, to: directory)
        await #expect(throws: BasaltError.self) {
            _ = try await NativePackedLoader.loadContainer(from: directory, tokenizerLoader: ByteTokenizerLoader())
        }
    }
}
