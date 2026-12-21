import MLX
import MLXLMCommon
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("H-Net cache snapshot compatibility (#1633)", .serialized)
struct HNetCacheRestoreTests {
    @Test func incompatibleLayerCountsPreserveRollbackAndNextLogits() throws {
        var config = try HNetInferenceTests.makeTinyConfig(stages: 1)
        let foreign = try HNetCache(configuration: config)
        config.archLayout = ["m2", "T1", "m2"]
        let model = try HNetModel(config)
        let resident = try model.newCache(parameters: nil)
        let cache = try #require(resident.hnetCache)
        let prefix = MLXArray([Int32(1), 2, 3, 4]).reshaped(1, 4)
        let probe = MLXArray([Int32(5)]).reshaped(1, 1)
        eval(model(prefix, cache: resident))
        eval(model(probe, cache: resident))
        let history = cache.rollbackPointCount
        resident.restoreHNetSnapshot(foreign.captureSnapshot())
        #expect(cache.offset == 5)
        #expect(cache.rollbackPointCount == history)
        try #require(cache.stages[0].encoderState.count == 2 && cache.stages[0].decoderState.count == 2)
        try #require(cache.trim(1) == 1)
        let next = model(probe, cache: resident)
        let fresh = try model.newCache(parameters: nil)
        eval(model(prefix, cache: fresh))
        let control = model(probe, cache: fresh)
        #expect(MLX.abs(next - control).max().item(Float.self) < 1e-4)
    }

    private func modifying(
        _ snapshot: HNetCacheSnapshot, _ change: (inout HNetStageState) -> Void
    ) -> HNetCacheSnapshot {
        var stages = snapshot.stages
        change(&stages[0])
        return HNetCacheSnapshot(tokenOffset: snapshot.tokenOffset, stages: stages, trunkState: snapshot.trunkState)
    }

    @Test func malformedSnapshotsLeaveAllArraysAndHistoryUntouched() throws {
        let config = try HNetInferenceTests.makeTinyConfig(stages: 2)
        let model = try HNetModel(config)
        let cache = try HNetCache(configuration: config)
        eval(model(MLXArray([Int32(2), 5, 6]).reshaped(1, 3), cache: [cache]))
        let otherBatch = try HNetCache(configuration: config)
        eval(model(MLXArray([Int32(2), 5, 6, 8]).reshaped(2, 2), cache: [otherBatch]))
        let original = cache.innerState()
        let saved = cache.captureSnapshot()
        var trunk = saved.trunkState
        trunk[0].keys = MLXArray.zeros([1, 1, 1])
        let candidates = [
            otherBatch.captureSnapshot(),
            HNetCacheSnapshot(tokenOffset: 4, stages: saved.stages, trunkState: saved.trunkState),
            HNetCacheSnapshot(tokenOffset: 3, stages: saved.stages, trunkState: trunk),
            modifying(saved) { $0.encoderState.removeLast() },
            modifying(saved) { $0.decoderState.removeLast() },
            modifying(saved) { $0.chunkOffset = -1 },
            modifying(saved) { $0.chunkOffset = 4 },
            modifying(saved) { $0.chunkOffset = 0 },
            modifying(saved) { $0.decoderState[0].offset += 1 },
            modifying(saved) { $0.encoderState[0].ssmState = MLXArray.zeros([1, 1, 2, 7]) },
            modifying(saved) { $0.decoderState[0].convState = nil },
            modifying(saved) { $0.lastRoutingKey = MLXArray.zeros([2, 1, 16]) },
            modifying(saved) { $0.lastSelectedMainOutput = MLXArray.zeros([1, 16]) },
            modifying(saved) { $0.lastEMAState = MLXArray.zeros([1, 1, 16], dtype: .int32) },
            modifying(saved) { $0.lastEMAState = MLXArray.zeros([1, 1, 16], dtype: .complex64) },
            modifying(saved) { $0.lastEMAState = nil }
        ]
        for (index, candidate) in candidates.enumerated() {
            cache.restore(from: candidate)
            let unchanged = cache.innerState().elementsEqual(original) { $0 === $1 }
            #expect(unchanged && cache.rollbackPointCount == 1 && cache.offset == 3, "snapshot \(index)")
        }
    }

    @Test func failedInternalRollbackRetainsTheLaterPoint() throws {
        let config = try HNetInferenceTests.makeTinyConfig(stages: 1)
        let model = try HNetModel(config)
        let cache = try HNetCache(configuration: config)
        eval(model(MLXArray([Int32(1), 2]).reshaped(1, 2), cache: [cache]))
        let original = cache.stages
        cache.stages[0].decoderState.removeLast()
        cache.recordRollbackPoint()
        cache.stages = original
        eval(model(MLXArray([Int32(3)]).reshaped(1, 1), cache: [cache]))
        #expect(!cache.rollback(toOffset: 2))
        #expect(cache.offset == 3 && cache.rollbackPointCount == 2)
    }

    @Test(arguments: [1, 2])
    func validMixedSnapshotsCanBeCopiedRestoredAndTrimmed(stages: Int) throws {
        var config = try HNetInferenceTests.makeTinyConfig(stages: stages)
        config.archLayout[0] = "T1m1"
        config.dConv = 1
        let model = try HNetModel(config)
        let cache = try HNetCache(configuration: config)
        let empty = cache.captureSnapshot()
        eval(model(MLXArray([Int32(3), 4, 5, 6]).reshaped(2, 2), cache: [cache]))
        let saved = cache.captureSnapshot()
        let probe = MLXArray([Int32(7), 8]).reshaped(2, 1)
        let expected = model(probe, cache: [cache])
        eval(expected)
        let copy = try #require(cache.copy() as? HNetCache)
        try #require(copy.trim(1) == 1)
        #expect(cache.offset == 3)
        cache.restore(from: saved)
        try #require(cache.offset == 2 && cache.rollbackPointCount == 0)
        for restored in [cache, copy] {
            let actual = model(probe, cache: [restored])
            #expect(MLX.abs(actual - expected).max().item(Float.self) < 1e-4)
        }
        cache.restore(from: empty)
        #expect(cache.offset == 0 && cache.innerState().isEmpty && cache.rollbackPointCount == 0)
    }
}
