import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Cascade ReLU2 streamed experts (#1686)", .serialized)
struct NemotronStreamingTests {
    private struct Trace: Sendable {
        let logits: [Float]
        let tokens: [Int]
        let routes: [[Int32]]
    }

    private final class Probe: ForwardProbe {
        var routes: [[Int32]] = []

        func routerTopK(layer: Int, indices: MLXArray, gates: MLXArray) {
            routes.append(indices.asType(.int32).flattened().asArray(Int32.self))
        }

        func residual(layer: Int, _ hidden: MLXArray) -> MLXArray { hidden }
        func wantsAttention(layer: Int) -> Bool { false }
        func attentionWeights(layer: Int, _ weights: MLXArray) {}
        func headMask(layer: Int) -> MLXArray? { nil }
        func routerLogits(layer: Int, _ logits: MLXArray) {}
        func expertMask(layer: Int) -> MLXArray? { nil }
    }

    @Test("Projection order follows execution even if the module traversal returns fc2 first")
    func expertLayerOrder() throws {
        let weight = ExpertTensor(file: 0, offset: 0, expertBytes: 32, shape: [4, 4], dtype: .bfloat16)
        let reversed = ["fc2", "fc1"].map {
            ExpertLayout(path: "backbone.layers.3.mixer.switch_mlp." + $0, numExperts: 8, weight: weight)
        }
        let group = try #require(LayerState.partition(reversed).groups.first)
        #expect(group.entry == 1)
        #expect(group.exit == 0)
        #expect(group.layer == 3)
    }

    @Test("fc1/fc2 preserve expert indices, logits and tokens through cold and warm SSD reads", arguments: [2, 3, 4])
    func checkpointParity(bits: Int) async throws {
        let root = FileManager.default.temporaryDirectory.appending(component: "cascade-stream-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let stock = try Self.replay(TinyModel.cascadeStreamReference(at: root, bits: bits))
        #expect(ModelFitAnalyzer.hasStackedExperts(in: root))
        #expect(ExpertStreamingLoader.canStream(root))
        let summary = try #require(ModelFitAnalyzer.stackedExperts(in: root))
        let resident = try #require(try await MACaQNativeLoader.loadContainer(
            from: root, tokenizerLoader: ByteTokenizerLoader()))
        let packed = try await resident.perform { try Self.replay($0.model) }
        try Self.compare(packed, with: stock, tolerance: 1e-3)
        let streaming = ExpertStreaming(cacheBytes: summary.expertBytes, wireArena: false)
        let live = try #require(try await ExpertStreamingLoader.loadContainer(
            from: root, streaming: streaming, kvBytes: .zero, tokenizerLoader: ByteTokenizerLoader()))
        try await live.perform { context in
            let store = try #require(ExpertStreamingLoader.store(in: context.model))
            let paths = context.model.namedModules().filter { $0.1 is MACaQStreamedSwitchLinear }.map { $0.0 }
            #expect(paths.sorted() == ["backbone.layers.0.mixer.switch_mlp.fc1", "backbone.layers.0.mixer.switch_mlp.fc2"])
            let group = try #require(store.groups.first)
            #expect(store.layouts[group.entry].path.hasSuffix(".fc1"))
            #expect(store.layouts[group.exit].path.hasSuffix(".fc2"))
            #expect(store.expertBytes == summary.expertBytes)
            #expect(store.macaqShared.count == 2)
            #expect(store.macaqShared.values.allSatisfy { $0.preScale?.shape.first == 8 })
            try store.configureSlots(capacity: store.expertBytes)
            store.resetStats()
            try Self.compare(Self.replay(context.model), with: packed, tolerance: 1e-4)
            let cold = store.stats
            #expect(cold.bytesRead > .zero)
            try Self.compare(Self.replay(context.model), with: packed, tolerance: 1e-4)
            #expect(store.stats.hits > cold.hits)
            #expect(store.stats.bytesRead == cold.bytesRead)
            try store.configureSlots(capacity: store.expertBytes / 4)
            store.resetStats()
            try Self.compare(Self.replay(context.model), with: packed, tolerance: 1e-4)
            #expect(store.stats.evictions > 0)
        }
    }

    private static func replay(_ model: any LanguageModel) throws -> Trace {
        let prompt = Array(1 ... 36)
        let probe = Probe()
        return try withBasaltForwardProbe(probe) {
            let input = MLXArray(prompt.map(Int32.init)).reshaped(1, -1)
            let scores = model(input, cache: try model.newCache(parameters: nil)).asType(.float32)
            let logits = scores.flattened().asArray(Float.self)
            let tokens = try CacheBlendQualityTests.greedy(prompt, count: 6, model: model)
            for token in [1, 2, 7, 9, 21, 33] {
                let single = MLXArray([Int32(token)]).reshaped(1, 1)
                eval(model(single, cache: try model.newCache(parameters: nil)))
            }
            return Trace(logits: logits, tokens: tokens, routes: probe.routes)
        }
    }

    private static func compare(_ result: Trace, with expected: Trace, tolerance: Float) throws {
        try #require(expected.tokens.count == 6)
        try #require(expected.logits.count == 36 * 256)
        try #require(result.logits.count == expected.logits.count)
        try #require(expected.routes.first?.count == 72)
        #expect(expected.routes.last?.count == 2)
        #expect(Set(expected.routes.suffix(6).flatMap { $0 }).count > 2)
        #expect(result.routes == expected.routes)
        #expect(result.tokens == expected.tokens)
        #expect(result.logits.allSatisfy(\.isFinite) && expected.logits.allSatisfy(\.isFinite))
        let peak = zip(result.logits, expected.logits).reduce(Float(0)) { max($0, abs($1.0 - $1.1)) }
        #expect(peak <= tolerance)
    }
}
