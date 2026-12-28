import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Native nested4 loading (#1779)", .serialized)
struct W39LAMQRoundTripTests {
    private func export(_ family: TinyModel.Family, under root: URL) async throws -> URL {
        let source = try PackedCheckpointFixtures.source(family, under: root)
        let directory = root.appending(component: "lamqNested4")
        let request = ModelConversionRequest(source: source.path, outputId: "lamqNested4", target: .lamqNested4)
        _ = try await LAMQUniversalConverter.convertDirectory(
            request: request, sourceURL: source, outputURL: directory, onProgress: { _ in })
        return directory
    }

    private func reference(
        _ family: TinyModel.Family, raw: [String: MLXArray], manifest: LAMQPackedManifest
    ) throws -> any LanguageModel {
        var dense = raw
        for (prefix, entry) in manifest.layers {
            let codes = try #require(raw[prefix + ".lamq_codes"])
            let scales = try #require(raw[prefix + ".lamq_scales"])
            dense.removeValue(forKey: prefix + ".lamq_codes")
            dense.removeValue(forKey: prefix + ".lamq_scales")
            dense[prefix + ".weight"] = try LAMQCodebooks.decodeLinear(
                codes: codes, scales: scales, entry: entry, dtype: .float32)
        }
        let model = try TinyModel.make(family)
        try model.update(parameters: ModuleParameters.unflattened(dense), verify: [.all])
        let packedKeys = Set(manifest.layers.keys.map { $0 + ".weight" })
        try W39DenseAccumulation.install(dense.filter { packedKeys.contains($0.key) }, in: model)
        try model.prepare()
        return model
    }

    @Test(arguments: [TinyModel.Family.qwen3Small, .qwen35])
    func packedRoundTrip(_ family: TinyModel.Family) async throws {
        let root = try BlockFP8TestFixtures.makeTempDirectory("lamq4-load")
        defer { try? FileManager.default.removeItem(at: root) }
        let directory = try await export(family, under: root)
        let shards = try SafetensorsIndexResolver.resolve(in: directory).shardURLs
        try #require(shards.count == 1)
        let (raw, metadata) = try loadArraysAndMetadata(url: shards[0])
        let byteCount = try #require(try shards[0].resourceValues(forKeys: [.fileSizeKey]).fileSize)
        let header = try ModelInspector.readSafetensors(at: shards[0], fileSize: Int64(byteCount)).get()
        let config = try Data(contentsOf: directory.appending(component: "config.json"))
        let data = try Data(contentsOf: directory.appending(component: "lamq.json"))
        let manifest = try JSONDecoder().decode(LAMQPackedManifest.self, from: data)
        let problems = await ModelDeepCheck.loadProblems(
            configuration: config, tensors: header.tensors, metadata: metadata, lamqManifest: data)
        try #require(problems.isEmpty)
        let prompt: [Int32] = [3, 7, 11, 15, 19, 23, 27, 31]
        let baseline = try BlockFP8TestFixtures.runPrefillAndDecode(
            model: reference(family, raw: raw, manifest: manifest), prompt: prompt, decodeSteps: 3)
        let stem = "model.layers.0.mlp.down_proj"
        let encoded = try #require(raw[stem + ".lamq_codes"])
        let packed = LAMQNestedLinear.pack(encoded).asArray(UInt32.self)
        try Qwen4MoeWave12Fixtures.writeMinimalTokenizer(to: directory)
        let engine = MLXInferenceEngine(EngineConfiguration(wiresWorkingSet: false))
        let container = try await engine.loadContainer(from: directory)
        try await container.perform { context in
            let leaves = context.model.leafModules().flattened()
            let layer = try #require(leaves.first { $0.0 == stem }?.1 as? LAMQNestedLinear)
            #expect(layer.weight.asArray(UInt32.self) == packed)
            #expect(layer.shape.1 == layer.weight.dim(1) * 8)
            let registry = NativeKernelStatusRegistry()
            let run = try LAMQNestedLinear.$registry.withValue(registry) {
                try BlockFP8TestFixtures.runPrefillAndDecode(model: context.model, prompt: prompt, decodeSteps: 3)
            }
            if Device.defaultDevice() == .gpu {
                let hits = registry.snapshot().kernels.filter { $0.hitCount > 0 }.map(\.name)
                #expect(hits.contains("basalt_lamq_nested4_qmv"))
                #expect(hits.contains("basalt_lamq_nested4_prefill_gemm"))
            }
            #expect(run.greedyTokens == baseline.greedyTokens)
            #expect(try BlockFP8TestFixtures.maxAbsDiff(run.prefillFlat, baseline.prefillFlat) < 0.05)
            #expect(try BlockFP8TestFixtures.maxDecodeDiff(run.decodeFlats, baseline.decodeFlats) < 0.05)
        }
        #expect(try Data(contentsOf: directory.appending(component: "config.json")) == config)
    }
}

extension W39LAMQRoundTripTests {
    @Test
    func planeOrderAndScalesMatchReference() throws {
        let planes = MLXArray((0 ..< 1_024).map { UInt8(truncatingIfNeeded: $0 * 13 + $0 / 8) }, [32, 4, 8])
        let scales = MLXArray((1 ... 32).map { Float($0) / 32 }).asType(.float16)
        let ref = LAMQNestedPackedWeight(
            bitPlanes: planes, scales: scales, columns: 64, config: LAMQNestedQuantConfig(rhtSeed: 193, rhtBlock: 64))
        let words = LAMQNestedLinear.pack(planes)
        let expected = try ref.readTop(bits: 4).asArray(UInt8.self)
        let decoded = words.asArray(UInt32.self).flatMap { word in
            (0 ..< 8).map { UInt8((word >> ($0 * 4)) & 15) }
        }
        #expect(decoded == expected)
        let layer = LAMQNestedLinear(
            weight: words, scales: scales.reshaped([32, 1]).asType(.float32),
            signs: LAMQCodebooks.rhtSigns(length: 64, seed: 193), block: 64, bias: nil)
        for rows in [1, 2, 8, 9, 16, 33] {
            let x = MLXArray((0 ..< (rows * 64)).map { Float($0 % 37 - 18) / 128 }, [1, rows, 64])
            let expectedOutput = try ref.linearForward(x: x)
            #expect(abs(layer(x) - expectedOutput).max().item(Float.self) < 1e-4)
        }
    }

    @Test
    func rejectsBrokenPlanesBeforePatching() async throws {
        let root = try BlockFP8TestFixtures.makeTempDirectory("lamq-invalid")
        defer { try? FileManager.default.removeItem(at: root) }
        let dir = try await export(.qwen3Small, under: root)
        let config = try Data(contentsOf: dir.appending(component: "config.json"))
        let fields = try #require(try JSONSerialization.jsonObject(with: config) as? [String: Any])
        let data = try Data(contentsOf: dir.appending(component: "lamq.json"))
        let loader = try #require(try NativePackedLoader(fields, lamqManifest: data))
        #expect(throws: BasaltError.self) { _ = try NativePackedLoader(fields) }
        let shard = try #require(try SafetensorsIndexResolver.resolve(in: dir).shardURLs.first)
        let (raw, metadata) = try loadArraysAndMetadata(url: shard)
        let path = "model.layers.0.mlp.down_proj"
        let model = try TinyModel.make(.qwen3Small)
        for suffix in [".lamq_codes", ".lamq_scales", ".weight", ".lamq_signs"] {
            var changed = raw
            changed[path + suffix] = suffix == ".lamq_scales" ? nil : MLXArray([UInt8(0)])
            #expect(throws: BasaltError.self) {
                _ = try loader.prepare(changed, metadata: metadata, model: model, headersOnly: false)
            }
            #expect(!model.leafModules().flattened().contains { $0.1 is LAMQNestedLinear })
        }
    }
}

final class W39DenseAccumulation: Linear {
    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        super.callAsFunction(x.asType(.float32)).asType(x.dtype)
    }

    static func install(_ weights: [String: MLXArray], in model: any LanguageModel) throws {
        var replacements: [(String, Module)] = []
        for (path, module) in model.leafModules().flattened() {
            guard let linear = module as? Linear, let weight = weights[path + ".weight"] else { continue }
            let dense = W39DenseAccumulation(weight: weight.asType(.float32), bias: linear.bias?.asType(.float32))
            replacements.append((path, dense))
        }
        try #require(!replacements.isEmpty)
        model.update(modules: ModuleChildren.unflattened(replacements))
    }
}
