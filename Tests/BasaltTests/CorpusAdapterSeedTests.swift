import Foundation
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Seeded initialization of corpus adapters", .serialized, TrainingScratch())
struct CorpusAdapterSeedTests {
    private static func run(
        _ engine: MLXInferenceEngine, method: AdapterMethod, seed: UInt64, checkpointEvery: Int
    ) async throws -> CorpusTrainReport {
        let directory = try TrainingScratch.make()
        let rows = (0 ..< 6).map { index in
            SpecializerRecord(
                rowIndex: index, prompt: "Item \(index) color?", target: "Answer is blue.",
                label: "A", groupKey: "g\(index)"
            )
        }
        var request = CorpusTrainRequest(corpus: CorpusSourceSpec(source: "local", maxRows: rows.count))
        request.corpus.seed = seed
        request.method = method
        request.learningRate = 0.003
        request.iterations = 4
        request.batchSize = 2
        request.maxSeqLen = 128
        request.checkpointEvery = checkpointEvery
        request.output = directory.appending(component: "adapter").path
        return try await engine.trainPreSplitSpecializer(
            request, train: Array(rows.prefix(4)), validation: Array(rows.suffix(2)), systemPromptOverride: nil,
            sampler: CorpusTrainingFixture.stableSample
        )
    }

    @Test("Identical seeds survive unrelated training and the eager checkpoint path", arguments: [false, true])
    func reproducibleProjection(dora: Bool) async throws {
        let method: AdapterMethod = dora ? .dora(rank: 4, scale: 8) : .lora(rank: 4, scale: 8)
        let engine = try await TinyModel.engine(.qwen3)
        let container = try #require(await engine.container)
        let before = await DistillTests.baseWeights(container)
        let original = try await Self.run(engine, method: method, seed: 42, checkpointEvery: 0)
        let other = try await Self.run(engine, method: method, seed: 43, checkpointEvery: 0)
        let repeated = try await Self.run(engine, method: method, seed: 42, checkpointEvery: 0)
        let eager = try await Self.run(engine, method: method, seed: 42, checkpointEvery: 2)
        #expect(original.losses.count == 4)
        #expect(original.losses.allSatisfy { $0.isFinite })
        #expect(original.nllAfter?.isFinite == true)
        #expect(original.losses != other.losses)
        #expect(original.losses == repeated.losses)
        #expect(original.nllAfter == repeated.nllAfter)
        #expect(original.losses == eager.losses)
        #expect(original.nllAfter == eager.nllAfter)
        #expect(await DistillTests.baseWeights(container) == before)
    }
}
