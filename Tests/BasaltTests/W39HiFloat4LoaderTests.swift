import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("HiFloat4 native reload (#1779)", .serialized)
struct HiFloat4NativeLoaderTests {
    private func export(_ family: TinyModel.Family, under root: URL) async throws -> URL {
        let source = try PackedCheckpointFixtures.source(family, under: root)
        let directory = root.appending(component: "hifloat4")
        let request = ModelConversionRequest(source: source.path, outputId: "hifloat4", target: .hiFloat4)
        _ = try await UniversalModelConverter.convertHiFloat4Directory(
            request: request, sourceURL: source, outputURL: directory, onProgress: { _ in })
        return directory
    }

    private func reference(
        _ family: TinyModel.Family, raw: [String: MLXArray], metadata: [String: String]
    ) throws -> any LanguageModel {
        var dense = raw
        for key in raw.keys where key.hasSuffix(".codes") {
            let stem = String(key.dropLast(".codes".count))
            let text = try #require(metadata["hifloat4." + stem])
            let meta = try JSONDecoder().decode(HiFloat4TensorMeta.self, from: Data(text.utf8))
            let codes = try #require(raw[key])
            let s0 = try #require(raw[stem + ".s0"])
            let s1 = try #require(raw[stem + ".s1"])
            let s2 = try #require(raw[stem + ".s2"])
            for suffix in [".codes", ".s0", ".s1", ".s2"] { dense.removeValue(forKey: stem + suffix) }
            dense[stem + ".weight"] = try FisherQuantHiFloat4MLX.decodeWeight(codes: codes, s0: s0, s1: s1, s2: s2, meta: meta)
        }
        let model = try TinyModel.make(family)
        try model.update(parameters: ModuleParameters.unflattened(dense), verify: [.all])
        try model.prepare()
        return model
    }

    @Test(arguments: [TinyModel.Family.qwen3Small, .qwen35])
    func nativeRoundTrip(_ family: TinyModel.Family) async throws {
        let root = try BlockFP8TestFixtures.makeTempDirectory("hi4-load")
        defer { try? FileManager.default.removeItem(at: root) }
        let directory = try await export(family, under: root)
        let manifest = try SafetensorsIndexResolver.resolve(in: directory)
        try #require(manifest.shardURLs.count == 1)
        let (raw, metadata) = try loadArraysAndMetadata(url: manifest.shardURLs[0])
        let config = try Data(contentsOf: directory.appending(component: "config.json"))
        let tensors = raw.mapValues {
            let dtype = $0.dtype == .uint8 ? "U8" : ($0.dtype == .uint16 ? "U16" : "F32")
            return ModelInspector.Tensor(dtype: dtype, shape: $0.shape, end: 0)
        }
        let problems = await ModelDeepCheck.loadProblems(configuration: config, tensors: tensors, metadata: metadata)
        try #require(problems.isEmpty)
        let prompt: [Int32] = [3, 7, 11, 15, 19, 23, 27, 31]
        let baseline = try BlockFP8TestFixtures.runPrefillAndDecode(
            model: reference(family, raw: raw, metadata: metadata), prompt: prompt, decodeSteps: 3)
        let stem = family == .qwen3Small ? "model.layers.0.mlp.down_proj" : "model.layers.0.linear_attn.in_proj_a"
        let bytes = try #require(raw[stem + ".codes"]).asArray(UInt8.self)
        try Qwen4MoeWave12Fixtures.writeMinimalTokenizer(to: directory)
        let engine = MLXInferenceEngine(EngineConfiguration(wiresWorkingSet: false))
        let container = try await engine.loadContainer(from: directory)
        try await container.perform { context in
            let leaves = context.model.leafModules().flattened()
            let layer = try #require(leaves.first { $0.0 == stem }?.1 as? HiFloat4Linear)
            #expect(layer.weight.view(dtype: .uint8).asArray(UInt8.self) == bytes)
            #expect(layer.scales.dim(1) * 16 == layer.shape.1)
            #expect(leaves.contains { $0.1 is HiFloat4Embedding })
            let registry = NativeKernelStatusRegistry()
            let run = try HiFloat4Projection.$registry.withValue(registry) {
                try BlockFP8TestFixtures.runPrefillAndDecode(model: context.model, prompt: prompt, decodeSteps: 3)
            }
            if Device.defaultDevice() == .gpu {
                let hits = registry.snapshot().kernels.filter { $0.hitCount > 0 }.map(\.name)
                #expect(hits.contains("basalt_hifloat4_qmv"))
                #expect(hits.contains("basalt_hifloat4_prefill_gemm"))
            }
            #expect(run.greedyTokens == baseline.greedyTokens)
            #expect(try BlockFP8TestFixtures.maxAbsDiff(run.prefillFlat, baseline.prefillFlat) < 1e-3)
            #expect(try BlockFP8TestFixtures.maxDecodeDiff(run.decodeFlats, baseline.decodeFlats) < 1e-3)
        }
        #expect(try Data(contentsOf: directory.appending(component: "config.json")) == config)
    }
}

extension HiFloat4NativeLoaderTests {
    @Test
    func splitCompanionsAndDescriptors() async throws {
        let root = try BlockFP8TestFixtures.makeTempDirectory("hi4-split")
        defer { try? FileManager.default.removeItem(at: root) }
        let directory = try await export(.qwen3Small, under: root)
        let manifest = try SafetensorsIndexResolver.resolve(in: directory)
        let original = try #require(manifest.shardURLs.first)
        let (raw, metadata) = try loadArraysAndMetadata(url: original)
        eval(raw)
        let companions = raw.filter { $0.key.hasSuffix(".s2") }
        let map = raw.mapValues { _ in "a.safetensors" }.merging(companions.mapValues { _ in "b.safetensors" }) { _, v in v }
        try save(arrays: raw.filter { companions[$0.key] == nil }, metadata: metadata, url: directory.appending(component: "a.safetensors"))
        try save(arrays: companions, metadata: metadata, url: directory.appending(component: "b.safetensors"))
        try BlockFP8HardeningFixtures.writeIndex(weightMap: map, to: directory)
        try FileManager.default.removeItem(at: original)
        let loaded = try await NativePackedLoader.loadContainer(from: directory, tokenizerLoader: ByteTokenizerLoader())
        try #require(loaded != nil)
        let summary = try UniversalSourceReader.exportHiFloat4Shards(
            from: directory, to: root.appending(component: "dense"), dtype: .float32, onStep: nil)
        #expect(summary.outputTensors == raw.count - 3 * companions.count)
        var wrong = metadata
        let key = try #require(metadata.keys.first { $0.hasPrefix("hifloat4.") })
        wrong[key] = try #require(metadata[key]).replacingOccurrences(of: "float32", with: "float16")
        try #require(wrong[key] != metadata[key])
        try save(arrays: companions, metadata: wrong, url: directory.appending(component: "conflict.safetensors"))
        let conflict = map.mapValues { $0 == "b.safetensors" ? "conflict.safetensors" : $0 }
        try BlockFP8HardeningFixtures.writeIndex(weightMap: conflict, to: directory)
        await #expect(throws: BasaltError.self) {
            _ = try await NativePackedLoader.loadContainer(from: directory, tokenizerLoader: ByteTokenizerLoader())
        }
        #expect(throws: BasaltError.self) {
            _ = try UniversalSourceReader.exportHiFloat4Shards(
                from: directory, to: root.appending(component: "bad"), dtype: .float32, onStep: nil)
        }
    }

    @Test
    func rejectMalformedHierarchy() async throws {
        let root = try BlockFP8TestFixtures.makeTempDirectory("hi4-invalid")
        defer { try? FileManager.default.removeItem(at: root) }
        let directory = try await export(.qwen3Small, under: root)
        let data = try Data(contentsOf: directory.appending(component: "config.json"))
        let fields = try #require(try JSONSerialization.jsonObject(with: data) as? [String: Any])
        let q = try #require(fields["quantization"] as? [String: Any])
        for (key, value) in ["bits": 6, "group1_size": 0, "group2_size": 32, "mode": "affine", "quant_method": "mx"] as [String: Any] {
            var changed = fields
            changed["quantization"] = q.merging([key: value]) { _, new in new }
            #expect(throws: BasaltError.self) { _ = try NativePackedLoader(changed) }
        }
        let loader = try #require(try NativePackedLoader(fields))
        let manifest = try SafetensorsIndexResolver.resolve(in: directory)
        let (raw, metadata) = try loadArraysAndMetadata(url: #require(manifest.shardURLs.first))
        let stem = "model.layers.0.mlp.down_proj"
        let shape1 = try #require(raw[stem + ".s1"]).shape
        let shape2 = try #require(raw[stem + ".s2"]).shape
        let model = try TinyModel.make(.qwen3Small)
        func reject(_ arrays: [String: MLXArray], _ meta: [String: String]) {
            #expect(throws: BasaltError.self) {
                _ = try loader.prepare(arrays, metadata: meta, model: model, headersOnly: false)
            }
        }
        reject(raw, metadata.filter { $0.key != "hifloat4." + stem })
        reject(raw.filter { $0.key != stem + ".s0" }, metadata)
        let extra: [String: MLXArray] = [
            ".codes": .zeros([0], dtype: .uint8), ".s0": MLXArray([Float(-1)]),
            ".s1": .full(shape1, values: MLXArray(UInt8(255))), ".s2": .full(shape2, values: MLXArray(UInt16(0x7e00))),
            ".weight": .zeros([1]), ".scales": .zeros([1])
        ]
        for (suffix, tensor) in extra {
            var bad = raw
            bad[stem + suffix] = tensor
            reject(bad, metadata)
        }
    }
}

@Suite("HiFloat4 lookup and Metal dispatch (#1779)", .serialized)
struct HiFloat4LookupTests {
    @Test
    func oversizedPlansDoNotOverflow() {
        let plan = NF4PrefillPlan(rows: .max, outputs: .max, inputs: 64, groupSize: 64, dtype: .float16)
        #expect(plan.mTiles == Int.max / 32 + 1)
        #expect(plan.nTiles == Int.max / 64 + 1)
        #expect(!NF4Metal.validatedPrefillBounds(rows: .max, outputs: 32, inputs: 64, groupSize: 64))
        #expect(!NF4Metal.validatedPrefillBounds(rows: 32, outputs: .max, inputs: 64, groupSize: 64))
        #expect(!NF4Metal.validatedPrefillBounds(rows: 32, outputs: 64, inputs: 64, groupSize: 0))
    }

    @Test(arguments: [DType.float32, .bfloat16, .float16])
    func independentlyScaledGroups(_ dtype: DType) throws {
        let matrix = (0 ..< 67 * 16).map { $0.isMultiple(of: 2) ? UInt32(0x76543210) : UInt32(0xfedcba98) }
        let words = MLXArray(matrix, [67, 16])
        let groups = (0 ..< 67 * 8).map { Float(1 + $0 % 11) / 32 }
        let scales = MLXArray(groups, [67, 8])
        let floats = (0 ..< 67 * 128).map { index in
            FisherQuantHiFloat4Core.decodeE2M1Code(UInt8(index % 16)) * groups[index / 16]
        }
        let dense = MLXArray(floats, [67, 128])
        let layer = HiFloat4Embedding(weight: words, scales: scales, dtype: dtype)
        let ids = MLXArray([Int32(1), 66, 0, 22], [2, 2])
        #expect(try BlockFP8TestFixtures.maxAbsDiff(layer(ids), dense.asType(dtype)[ids]) < 0.008)
        let registry = NativeKernelStatusRegistry()
        try HiFloat4Projection.$registry.withValue(registry) {
            for rows in [1, 2, 8, 9, 16, 17, 33] {
                let input = MLXArray((0 ..< rows * 128).map { Float(($0 * 7) % 17 - 8) / 8 }, [1, rows, 128]).asType(dtype)
                let actual = layer.asLinear(input)
                let expected = matmul(input.asType(.float32), dense.T)
                let diff = try BlockFP8TestFixtures.maxAbsDiff(actual, expected)
                let bound = max(1, abs(expected).max().item(Float.self))
                let tolerance: Float = dtype == .float32 ? 1e-4 : (dtype == .float16 ? 0.005 : 0.01)
                #expect(diff / bound < tolerance)
            }
        }
        let hits = registry.snapshot().kernels
        let gpu = Device.defaultDevice() == .gpu
        #expect(hits.first { $0.name == "basalt_hifloat4_qmv" }?.hitCount ?? 0 == (gpu ? 1 : 0))
        #expect(hits.first { $0.name == "basalt_hifloat4_prefill_gemm" }?.hitCount ?? 0 == (gpu ? 6 : 0))
    }
}
