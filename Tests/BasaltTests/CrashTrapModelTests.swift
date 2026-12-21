import Foundation
import MLX
import MLXLMCommon
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Real checkpoints for batch cache and Raon scale regressions (#1634)", .serialized)
struct CrashTrapModelTests {
    private static let environment = ProcessInfo.processInfo.environment
    private static let path = environment["BASALT_E2E"] == "1" ? environment["BASALT_CACHE_REPLAY_MODEL"] : nil
    private static let mini = environment["BASALT_E2E"] == "1" ? environment["BASALT_RAON_NVFP4_MODEL"] : nil

    @Test(.enabled(if: path != nil, "Requires BASALT_E2E=1 and BASALT_CACHE_REPLAY_MODEL"))
    func replay() async throws {
        let path = try #require(Self.path)
        let log = try await ModelRunLog("batch-cache-replay", modelPath: path)
        defer { log.releaseGPU() }
        let engine = MLXInferenceEngine()
        defer { await withTaskCancellationShield { await engine.unload() } }
        try await log.step("load") { try await engine.load(modelPath: path) }
        let container = try #require(await engine.container)
        let outcome = try await log.step("replay") {
            try await container.perform { context in
                try withError { try Self.compare(context.model, log: log) }
            }
        }
        let expected = Self.environment["BASALT_CACHE_EXPECT_REFUSAL"] != "1"
        #expect(outcome == expected)
    }

    private static func compare(_ model: any LanguageModel, log: ModelRunLog) throws -> Bool {
        let initial = try model.newCache(parameters: nil)
        let kinds = Set(initial.map { String(describing: type(of: $0)) }).sorted()
        guard BatchedTokenIterator.batchableLayers(initial, for: model) != nil else {
            log.record("refused", "cache types \(kinds)")
            return false
        }
        let prompts = BatchFixture.prompts.prefix(2).map { MLXArray($0.map(Int32.init)) }
        let rows = try prompts.map { try BatchProbe.prefilled(model, $0) }
        let resident = try joined(model, rows: rows)
        let fork = resident.map { $0.copy() }
        let layers = Set(fork.map { String(describing: type(of: $0)) }).sorted()
        log.record("prefill", "lengths \(prompts.map { $0.size }) layers \(resident.count) types \(layers)")
        for tokens in [[7, 42], [11, 99]] {
            let expected = BatchKVCacheTests.batchStep(model, resident, tokens).asType(.float32)
            eval(expected)
            let actual = BatchKVCacheTests.batchStep(model, fork, tokens).asType(.float32)
            let error = BatchProbe.maxAbs(actual, expected)
            let same = arrayEqual(argMax(actual, axis: -1), argMax(expected, axis: -1)).item(Bool.self)
            log.record("compare", "maxAbs \(error) sameIDs \(same)")
            #expect(error == 0)
            #expect(same)
        }
        return true
    }

    private static func joined(_ model: any LanguageModel, rows: [[KVCache]]) throws -> [KVCache] {
        guard environment["BASALT_CACHE_REPLAY_PAGED"] == "1" else { return BatchProbe.joined(rows) }
        let first = try #require(rows.first)
        try #require(!first.isEmpty && first.allSatisfy { type(of: $0) == KVCacheSimple.self })
        let route = try BatchPagedKVCache.modelAttendsThroughCache(model)
        return first.indices.map { index in
            let batch = BatchPagedKVCache(blockTokens: 16, requiresAttentionThroughCache: route)
            batch.append(rows.map { $0[index] })
            return batch
        }
    }

    @Test(.enabled(if: mini != nil, "Requires BASALT_E2E=1 and BASALT_RAON_NVFP4_MODEL"))
    func raonMiniProjections() async throws {
        let path = try #require(Self.mini)
        let log = try await ModelRunLog("raon-scale-replay", modelPath: path)
        defer { log.releaseGPU() }
        try await log.step("layer 0 NVFP4") {
            try Self.checkProjections(path, log: log)
        }
    }

    private static func checkProjections(_ path: String, log: ModelRunLog) throws {
        let first = URL(fileURLWithPath: path).appending(path: "model-00001-of-00004.safetensors")
        let weights = try loadArrays(url: first)
        for name in ["model.layers.0.mlp.down_proj", "model.layers.0.self_attn.o_proj"] {
            try withError { try compareScale(name, weights: weights, log: log) }
        }
    }

    private static func compareScale(_ name: String, weights: [String: MLXArray], log: ModelRunLog) throws {
        let weight = try #require(weights[name + ".weight"])
        let scales = try #require(weights[name + ".scales"])
        let scalar = try #require(weights[name + ".global_scale"])
        try #require(weight.ndim == 2 && weight.dtype == .uint32)
        try #require(scales.shape == [weight.dim(0), weight.dim(1) / 2] && scales.dtype == .uint8)
        try #require(scalar.size == 1)
        let layer = Raon1GlobalScaledLinear(weight: weight, scales: scales, globalScale: scalar)
        let folded = try #require(Raon1GlobalScaledLinear.foldableOutput(layer, dtype: .float32))
        let inputs = (MLXArray(0 ..< layer.shape.1).asType(.float32) * 0.01).sin().reshaped(1, -1)
        let reference = layer(inputs)
        let output = folded.callUnscaled(inputs * folded.globalScale.reshaped([]))
        let delta = BatchProbe.maxAbs(reference, output)
        let scale = max(1, abs(reference).max().item(Float.self))
        log.record(name, "shape \(layer.shape) maxAbs \(delta) normalized \(delta / scale)")
        #expect(MLX.isFinite(reference).all().item(Bool.self))
        #expect(delta / scale <= 1e-4)
    }
}
