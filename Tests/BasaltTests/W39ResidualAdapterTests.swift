import ArgumentParser
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference

@Suite("QPiSSA residual checkpoint serving (#1779)", .serialized)
struct W39ResidualAdapterTests {
    @Test
    func legacyManifestForms() throws {
        let root = try BlockFP8TestFixtures.makeTempDirectory("qpissa-legacy")
        defer { try? FileManager.default.removeItem(at: root) }
        let config = root.appending(component: "config.json")
        let command = try ServeCommand.parse(["--model", root.path])
        for raw in [#""qpissa""#, #"{"method":"QPiSSA","adapter_subdirectory":"../elsewhere"}"#] {
            try Data("{\"quant_aligned_init\":\(raw)}".utf8).write(to: config)
            #expect(PEFTBaseContext.fromModelDirectory(root).quantAlignedInit == nil)
            #expect(throws: ValidationError.self) { try command.validateResidualAdapter(at: root) }
        }
        try Data(#"{"quant_aligned_init":true}"#.utf8).write(to: config)
        #expect(PEFTBaseContext.detect(fromModelDirectory: root).allowsResidualInit)
        for raw in ["null", "false", #""ir-qlora""#, #"{"method":"loftq"}"#] {
            try Data("{\"quant_aligned_init\":\(raw)}".utf8).write(to: config)
            try command.validateResidualAdapter(at: root)
        }
    }

    @Test
    func explicitPairRestoresProjection() async throws {
        let root = try BlockFP8TestFixtures.makeTempDirectory("qpissa-serve")
        defer { try? FileManager.default.removeItem(at: root) }
        let source = try PackedCheckpointFixtures.source(.qwen3Small, under: root)
        try Qwen4MoeWave12Fixtures.writeMinimalTokenizer(to: source)
        let out = root.appending(component: "residual")
        let convert = try ConvertSubcommand.parse([
            source.path, "--to", "affine:4:32", "--quant-recipe", "qpissa",
            "--loftq-rank", "4", "--loftq-iters", "1", "--out", out.path,
        ])
        try await convert.runUnifiedConversion()
        let bare = try ServeCommand.parse(["--model", out.path])
        #expect(throws: ValidationError.self) { try bare.validateResidualAdapter(at: out) }
        let initial = out.appending(component: "initial_adapter")
        let paired = try ServeCommand.parse([
            "--model", out.path, "--adapter", "init=\(initial.path)", "--default-adapter", "init",
        ])
        try paired.validateResidualAdapter(at: out)
        let routes = try paired.harnessRoutingTable()
        let route = HarnessRoute.resolve(.init(), table: routes)
        #expect(route.adapterName == "init")
        #expect(HarnessRoute.resolve(.init(explicitAdapterHeader: "base"), table: routes).adapterName == nil)
        let directories = try await paired.adapterDirectories()
        let directory = try #require(directories["init"])
        let engine = MLXInferenceEngine(EngineConfiguration(wiresWorkingSet: false))
        let container = try await engine.loadContainer(from: out)
        try await container.perform { context in
            try Self.verifyProjection(context.model, base: out, adapter: directory)
        }
    }

    private static func verifyProjection(_ model: any LanguageModel, base: URL, adapter: URL) throws {
        let context = PEFTBaseContext.detect(fromModelDirectory: base)
        let manifest = try #require(context.quantAlignedInit)
        let path = "model.layers.0.self_attn.q_proj"
        let plain = try #require(MLXInferenceEngine.resolveModule(at: path, in: model) as? QuantizedLinear)
        let factors = try loadArrays(url: adapter.appending(component: "adapters.safetensors"))
        let a = try #require(factors[path + ".lora_a"])
        let b = try #require(factors[path + ".lora_b"])
        let x = MLXArray.eye(plain.shape.1, dtype: a.dtype)
        let residual = plain(x)
        let reference = residual.asType(.float32) + matmul(a.asType(.float32), b.asType(.float32)) * manifest.scale
        let weights = try MLXInferenceEngine.loadServedAdapter(at: adapter, into: model, baseContext: context) {
            .invalidRequestStructure(details: $0)
        }
        try model.load(adapter: weights)
        let paired = try #require(MLXInferenceEngine.resolveModule(at: path, in: model) as? Linear)
        let restored = paired(x)
        #expect(try BlockFP8TestFixtures.maxAbsDiff(restored, reference) < 0.01)
        #expect(try BlockFP8TestFixtures.maxAbsDiff(restored, residual) > 0.01)
        weights.unload(from: model)
        let unloaded = try #require(MLXInferenceEngine.resolveModule(at: path, in: model) as? QuantizedLinear)
        #expect(try BlockFP8TestFixtures.maxAbsDiff(unloaded(x), residual) == 0)
    }
}
