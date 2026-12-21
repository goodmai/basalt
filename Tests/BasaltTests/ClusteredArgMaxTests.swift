import MLX
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Clustered draft vocabulary-order argmax", .serialized)
struct ClusteredArgMaxTests {
    private func runtime(probes: Int) throws -> ClusteredOutputHeadRuntime {
        let weights = MLXArray([1, 0, 1, 0, 1, 1] as [Float], [3, 2])
        let spec = ClusteredHeadRuntimeSpec(enabled: true, clusters: 2, probes: probes, reduction: "raw", vocabThreshold: 1)
        var runtime = try ClusteredOutputHeadRuntime.build(spec: spec, weight: weights)
        runtime.head = ClusteredOutputHead(
            weight: ClusteredHeadWeight(dense: weights),
            centroids: MLXArray([1, 0, 0, 1] as [Float], [2, 2]),
            layout: ClusteredVocabularyLayout(assignments: [1, 0, 0], clusters: 2),
            probes: probes
        )
        return runtime
    }

    @Test("An exact tie across slots uses the lowest eligible vocabulary ID", arguments: [1, 2])
    func tie(probes: Int) throws {
        let runtime = try runtime(probes: probes)
        let query = MLXArray([1, 0] as [Float])
        let expected = Int32(probes == 1 ? 1 : 0)
        let direct = runtime.argMax(query)
        #expect(direct.shape == [1])
        #expect(direct.dtype == .int32)
        #expect(direct.item(Int32.self) == expected)
        #expect(runtime.sparseLogits(query).argMax().item(UInt32.self) == UInt32(expected))
        #expect(runtime.topK(query, k: 2).tokens == [expected, expected + 1])
        let dense = matmul(query, runtime.head.weight.weight.T)
        let report = try runtime.validateConsistency(hiddenStates: query, denseLogits: dense, topK: 2)
        #expect(report.allArgMaxMatched == (probes == 2))
        #expect(report.allTopKMatched == (probes == 2))
    }

    @Test("Padding cannot set the maximum and NaNs never select a sentinel")
    func paddingAndNaN() {
        let tokens = MLXArray([Int32(-1), 2, 1, -1])
        let logits = MLXArray([10, 1, Float.nan, Float.infinity])
        let selected = ClusteredOutputHead.winningToken(tokens: tokens, logits: logits)
        #expect(selected.item(Int32.self) == 2)
        let invalid = MLXArray([Float](repeating: .nan, count: 4))
        let fallback = ClusteredOutputHead.winningToken(tokens: tokens, logits: invalid)
        #expect(fallback.item(Int32.self) == 1)
    }

    @Test("One ULP is not a tie and padding cannot win")
    func closeScores() throws {
        let runtime = try runtime(probes: 2)
        let query = MLXArray([1, Float.ulpOfOne])
        #expect(runtime.candidates(query).tokens.asArray(Int32.self) == [1, 2, 0, -1])
        #expect(runtime.argMax(query).item(Int32.self) == 2)
        #expect(runtime.argMax(MLXArray.zeros([2])).item(Int32.self) == 0)
    }
}
