import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Native D4S4 lattice loading (#1779)", .serialized)
struct W39D4S4NativeLoaderTests {
    private func export(_ family: TinyModel.Family, under root: URL) async throws -> URL {
        let source = try PackedCheckpointFixtures.source(family, under: root)
        let directory = root.appending(component: "d4s4")
        let request = ModelConversionRequest(source: source.path, outputId: "d4s4", target: .d4s4)
        _ = try await UzuD4S4Converter.convertDirectory(
            request: request, sourceURL: source, outputURL: directory, onProgress: { _ in })
        return directory
    }

    private func reference(
        _ family: TinyModel.Family, raw: [String: MLXArray], metadata: [String: String]
    ) throws -> any LanguageModel {
        var dense = raw
        var consumed: Set<String> = []
        var packedKeys: Set<String> = []
        for (prefix, spec) in try UzuCheckpointConfigDetector.parseMetadataSpecs(metadata) {
            let request = UzuMatrixDecodeRequest(
                spec: spec, prefix: prefix, dtype: .float32, preserveInputOutputForEmbedding: spec.layout == .inputOutput
            )
            let key = prefix + ".weight"
            dense[key] = try UzuCheckpointReader.decodeSpecMatrix(
                request, arrays: raw, consumed: &consumed)
            packedKeys.insert(key)
        }
        try #require(!consumed.isEmpty)
        for key in consumed { dense.removeValue(forKey: key) }
        let model = try TinyModel.make(family)
        try model.update(parameters: ModuleParameters.unflattened(dense), verify: [.all])
        try W39DenseAccumulation.install(dense.filter { packedKeys.contains($0.key) }, in: model)
        try model.prepare()
        return model
    }

    @Test(arguments: [TinyModel.Family.qwen3Small, .qwen35])
    func packedRoundTrip(_ family: TinyModel.Family) async throws {
        let root = try BlockFP8TestFixtures.makeTempDirectory("d4-load")
        defer { try? FileManager.default.removeItem(at: root) }
        let directory = try await export(family, under: root)
        let shards = try SafetensorsIndexResolver.resolve(in: directory).shardURLs
        try #require(shards.count == 1)
        let (raw, metadata) = try loadArraysAndMetadata(url: shards[0])
        let byteCount = try #require(try shards[0].resourceValues(forKeys: [.fileSizeKey]).fileSize)
        let header = try ModelInspector.readSafetensors(at: shards[0], fileSize: Int64(byteCount)).get()
        let config = try Data(contentsOf: directory.appending(component: "config.json"))
        let problems = await ModelDeepCheck.loadProblems(configuration: config, tensors: header.tensors, metadata: metadata)
        try #require(problems.isEmpty)
        let prompt: [Int32] = [3, 7, 11, 15, 19, 23, 27, 31]
        let baseline = try BlockFP8TestFixtures.runPrefillAndDecode(
            model: reference(family, raw: raw, metadata: metadata), prompt: prompt, decodeSteps: 3)
        let stem = "model.layers.0.mlp.down_proj"
        let bytes = try #require(raw[stem + ".codes"]).asArray(UInt8.self)
        try Qwen4MoeWave12Fixtures.writeMinimalTokenizer(to: directory)
        let engine = MLXInferenceEngine(EngineConfiguration(wiresWorkingSet: false))
        let container = try await engine.loadContainer(from: directory)
        try await container.perform { context in
            let leaves = context.model.leafModules().flattened()
            let layer = try #require(leaves.first { $0.0 == stem }?.1 as? D4S4Linear)
            #expect(layer.weight.asArray(UInt8.self) == bytes)
            #expect(layer.shape.1 == layer.weight.dim(1) * 4)
            let registry = NativeKernelStatusRegistry()
            let run = try D4S4Metal.$registry.withValue(registry) {
                try BlockFP8TestFixtures.runPrefillAndDecode(model: context.model, prompt: prompt, decodeSteps: 3)
            }
            if Device.defaultDevice() == .gpu {
                let hits = registry.snapshot().kernels.filter { $0.hitCount > 0 }.map(\.name)
                #expect(hits.contains("basalt_d4s4_qmv"))
                #expect(hits.contains("basalt_d4s4_prefill"))
            }
            #expect(run.greedyTokens == baseline.greedyTokens)
            #expect(try BlockFP8TestFixtures.maxAbsDiff(run.prefillFlat, baseline.prefillFlat) < 1e-3)
            #expect(try BlockFP8TestFixtures.maxDecodeDiff(run.decodeFlats, baseline.decodeFlats) < 1e-3)
        }
        #expect(try Data(contentsOf: directory.appending(component: "config.json")) == config)
    }
}

extension W39D4S4NativeLoaderTests {
    @Test
    func malformedStorageBeforeMutation() async throws {
        let root = try BlockFP8TestFixtures.makeTempDirectory("d4-invalid")
        defer { try? FileManager.default.removeItem(at: root) }
        let directory = try await export(.qwen3Small, under: root)
        let shard = try #require(try SafetensorsIndexResolver.resolve(in: directory).shardURLs.first)
        let (raw, metadata) = try loadArraysAndMetadata(url: shard)
        let path = "model.layers.0.mlp.down_proj"
        let model = try TinyModel.make(.qwen3Small)
        let before = try #require(model.namedModules().first { $0.0 == path }?.1)
        func reject(_ weights: [String: MLXArray], _ metadata: [String: String], _ label: String) {
            #expect(throws: BasaltError.self, "\(label)") {
                _ = try D4S4NativeLoader.prepareWeights(weights, metadata: metadata, model: model, dtype: .bfloat16)
            }
        }
        reject(raw, [:], "absent descriptors")
        reject(raw, metadata.merging([path + ".spec": "{}"]) { $1 }, "malformed descriptor")
        for suffix in [".codes", ".row_scales", ".ladder_indices", ".ladder", ".table", ".output_hadamard_factors"] {
            var damaged = raw
            damaged.removeValue(forKey: path + suffix)
            reject(damaged, metadata, "missing \(suffix)")
        }
        let corrupt: [String: MLXArray] = [
            ".codes": .zeros([64, 32], dtype: .int8),
            ".weight": .zeros([64, 128], dtype: .bfloat16),
            ".row_scales": .zeros([64, 1], dtype: .float32),
            ".ladder_indices": .zeros([1, 64], dtype: .uint8),
            ".ladder": .zeros([16], dtype: .float32),
            ".table": .zeros([4, 256], dtype: .int8),
            ".output_hadamard_factors": .zeros([128], dtype: .bfloat16),
        ]
        for (suffix, bad) in corrupt {
            reject(raw.merging([path + suffix: bad]) { $1 }, metadata, "corrupt \(suffix)")
        }
        let scales = try #require(raw[path + ".row_scales"])
        for bad in [Float.nan, .infinity, -.infinity] {
            var damaged = raw
            damaged[path + ".row_scales"] = MLXArray([Float](repeating: bad, count: scales.size))
            reject(damaged, metadata, "non-finite scales")
        }
        var nonfinite = raw
        nonfinite[path + ".ladder"] = MLXArray([Float16](repeating: .infinity, count: D4S4Constants.ladderSize))
        reject(nonfinite, metadata, "non-finite ladder")
        var overflow = raw
        overflow[path + ".row_scales"] = MLXArray([Float](repeating: .greatestFiniteMagnitude, count: scales.size))
        overflow[path + ".ladder"] = MLXArray([Float16](repeating: 2, count: D4S4Constants.ladderSize))
        reject(overflow, metadata, "finite inputs with overflow")
        #expect(model.namedModules().first { $0.0 == path }?.1 === before)
        var headers = raw
        headers[path + ".row_scales"] = MLXArray([Float](repeating: .nan, count: scales.size))
        let headerModel = try TinyModel.make(.qwen3Small)
        _ = try D4S4NativeLoader.prepareWeights(
            headers, metadata: metadata, model: headerModel, dtype: .bfloat16, headersOnly: true)
        var merged = metadata
        #expect(throws: BasaltError.self) {
            try NativeCheckpointConfiguration.mergeMetadata([path + ".spec": "bad"], into: &merged, shard: "two")
        }
        let config = try Data(contentsOf: directory.appending(component: "config.json"))
        var fields = try #require(JSONSerialization.jsonObject(with: config) as? [String: Any])
        var quantization = try #require(fields["quantization"] as? [String: Any])
        quantization["ladder_size"] = 256
        fields["quantization"] = quantization
        #expect(throws: BasaltError.self) { _ = try NativePackedLoader(fields) }
    }
}

@Suite("D4S4 embedding, tied head and projection (#1779)")
struct W39D4S4ProjectionTests {
    private func fixture() -> D4S4Payload {
        D4S4Payload(
            codes: (0 ..< 67 * 64).map { UInt8(truncatingIfNeeded: $0 * 13 + 19) },
            rowScales: (0 ..< 67).map { Float($0 % 5 + 1) / 16 },
            ladderIndices: (0 ..< 67 * 2).map { UInt8(truncatingIfNeeded: $0 * 53 + 7) },
            ladder: (1 ... 16).map { Float($0) / 32 },
            table: D4S4MathCore.canonicalCodebook(),
            shape: D4S4Shape(rows: 67, columns: 256)
        )
    }

    @Test(arguments: [DType.float32, .bfloat16, .float16])
    func independentlyScaledGroups(_ dtype: DType) throws {
        let values = fixture()
        let storage = D4S4Storage(
            codes: MLXArray(values.codes, [67, 64]), rowScales: MLXArray(values.rowScales),
            indices: MLXArray(values.ladderIndices, [67, 2]), ladder: MLXArray(values.ladder).asType(.float16),
            table: MLXArray(values.table, [256, 4])
        )
        let dense = MLXArray(try D4S4MathCore.dequantizeRows(values), [67, 256]).asType(dtype)
        let embedding = D4S4Embedding(storage, dtype: dtype)
        let ids = MLXArray([Int32(1), 66, 0, 22], [2, 2])
        #expect(try BlockFP8TestFixtures.maxAbsDiff(embedding(ids), dense[ids]) == 0)
        #expect(embedding(MLXArray.zeros([0], dtype: .int32)).shape == [0, 256])
        let registry = NativeKernelStatusRegistry()
        try D4S4Metal.$registry.withValue(registry) {
            for rows in [1, 2, 3, 7, 9, 16, 64] {
                let input = MLXArray((0 ..< rows * 256).map { Float(($0 * 7) % 17 - 8) / 8 }, [1, rows, 256]).asType(dtype)
                let actual = embedding.asLinear(input)
                let expected = matmul(input.asType(.float32), dense.asType(.float32).T)
                let diff = try BlockFP8TestFixtures.maxAbsDiff(actual, expected)
                let tolerance: Float = dtype == .float32 ? 1e-4 : (dtype == .float16 ? 0.002 : 0.005)
                #expect(diff <= tolerance * max(1, abs(expected).max().item(Float.self)))
            }
            embedding.train(true)
            let vector = MLXArray.ones([256], dtype: dtype)
            let reference = matmul(vector, dense.T)
            #expect(try BlockFP8TestFixtures.maxAbsDiff(embedding.asLinear(vector), reference) == 0)
        }
        let hits = registry.snapshot().kernels
        let gpu = Device.defaultDevice() == .gpu
        #expect((hits.first { $0.name == "basalt_d4s4_qmv" }?.hitCount ?? 0) == (gpu ? 1 : 0))
        #expect((hits.first { $0.name == "basalt_d4s4_prefill" }?.hitCount ?? 0) == (gpu ? 6 : 0))
    }
}
