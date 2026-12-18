@testable import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import Testing

@Suite("Qwen4 MACaQ ExpertStreaming + NGramRowStore disk PLE parity (#1242)", .serialized)
struct Qwen4MACaQExpertStreamingTests {
    private static func checkSplitLoad(_ store: ExpertStore) throws {
        try store.configureSlots(capacity: store.expertBytes)
        let group = try #require(store.groups.first)
        let count = store.layouts[group.entry].numExperts
        try #require(count >= 4)
        #expect(store.beginSplitVerifyLoad(group: 0, routed: []) == nil)
        #expect(store.beginSplitVerifyLoad(group: 0, routed: [-1]) == nil)
        #expect(store.beginSplitVerifyLoad(group: 0, routed: [count]) == nil)
        let cold = try #require(store.beginSplitVerifyLoad(group: 0, routed: [0, 0]))
        #expect(!cold.hasFlight)
        let mixed = try #require(store.beginSplitVerifyLoad(group: 0, routed: [1, 0, 1, 0]))
        store.finishSplitVerifyLoad(mixed)
        #expect(mixed.hasFlight)
        #expect(mixed.residentPairs == [1, 3])
        #expect(mixed.missingPairs == [0, 2])
        #expect(mixed.combineInv == [2, 0, 3, 1])
        store.beginNextLayerVerifyPrefetch(group: 0, predicted: [2, 3, 2, -1, count])
        let hot = try #require(store.beginSplitVerifyLoad(group: 0, routed: [2, 0, 1]))
        store.finishSplitVerifyLoad(hot)
        #expect(!hot.hasFlight)
        #expect(hot.residentPairs == [0, 1, 2])
        for module in group.modules {
            #expect(store.modules[module].table.slot(of: 3) == nil)
        }
    }

    @Test("ExpertStreamingLoader preserves NGramRowStore on MACaQ checkpoints without stub fallback")
    func e2eMACaQExpertStreamingWithDiskPLEParity() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "qwen4moe-macaq-stream-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let resident = try #require(try TinyModel.make(.qwen4Moe) as? Qwen4ExpModel)
        try Qwen4MoeWave12Fixtures.writeMACaQQwen4MoeFixture(from: resident, to: root)

        let macaqDisk = try #require(await MACaQNativeLoader.loadContainer(
            from: root, tokenizerLoader: DefaultTokenizerLoader(), pleOnDisk: true
        ))
        let streamed = try #require(await ExpertStreamingLoader.loadContainer(
            from: root, streaming: ExpertStreaming(), kvBytes: .zero, tokenizerLoader: DefaultTokenizerLoader()
        ))

        let promptIDs: [Int32] = [4, 19, 255, 31]
        let refValues = await macaqDisk.perform { context -> [Float] in
            let out = (context.model as! Qwen4ExpModel)(MLXArray(promptIDs).reshaped(1, 4), cache: nil).asType(.float32)
            eval(out)
            return out.asArray(Float.self)
        }
        let streamValues = try await streamed.perform { context -> [Float] in
            let qwen = context.model as! Qwen4ExpModel
            try Self.checkSplitLoad(#require(ExpertStreamingLoader.store(in: qwen)))
            let ple = qwen.model.layers[1].ple as! Qwen4MoePLEBlock
            #expect(ExpertStreamingLoader.isStreamingModel(qwen))
            #expect(qwen.hasAttachedNGramRowStore)
            #expect(ple.pleEmbedding.ngramEmbedding.allSatisfy { $0.weight.shape == [1] })
            let out = qwen(MLXArray(promptIDs).reshaped(1, 4), cache: nil).asType(.float32)
            eval(out)
            return out.asArray(Float.self)
        }
        let maxDiff = zip(refValues, streamValues).reduce(Float(0)) { max($0, abs($1.0 - $1.1)) }
        #expect(maxDiff < 1e-4)
    }
}
