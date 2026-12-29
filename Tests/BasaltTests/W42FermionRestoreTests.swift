import MLX
import Testing
@testable import BasaltInference

@Suite("Fermion zoned restore invariants", .serialized)
struct W42FermionRestoreTests {
    private typealias Cache = Inkling2Fermion4BitKVCache

    private func cache() -> Cache {
        Cache(groupSize: 32, sinkTokens: 1, hotTailTokens: 1)
    }

    private func populated() -> Cache {
        let c = cache()
        _ = c.update(
            keys: MLXArray.ones([1, 2, 5, 40], dtype: .float16),
            values: MLXArray.ones([1, 2, 5, 70], dtype: .float16)
        )
        return c
    }

    @Test
    func oversizedCountsPreserveActiveState() {
        let c = populated()
        let current = c.metaState
        for counts in [["1", String(Int.max), "0"], ["0", String(Int.max), "1"], ["1", "-1", "1"]] {
            c.metaState = ["z2", "1", "32", "f16"] + counts
            #expect(c.metaState == current)
        }
    }

    @Test
    func invalidMetaDiscardsStagedPayload() {
        let source = populated()
        let c = cache()
        c.state = source.state
        c.metaState = ["bad"]
        c.metaState = source.metaState
        #expect(c.offset == 0)
        c.state = source.state
        #expect(c.offset == 5)
    }

    @Test
    func emptyMetaClearsOutstandingRestore() {
        let source = populated()
        let c = cache()
        let empty = c.metaState
        c.metaState = source.metaState
        c.metaState = empty
        c.state = source.state
        #expect(c.offset == 0)
        c.metaState = source.metaState
        #expect(c.offset == 5)
    }

    @Test(arguments: [true, false])
    func packedWidthsMustCoverLogicalDimensions(metaFirst: Bool) throws {
        let source = populated()
        let saved = source.state
        try #require(saved.count == 10)
        for (index, width) in [(0, 65), (0, 32), (1, 97), (1, 64)] {
            let c = cache()
            var bad = saved
            let wrong = MLXArray.ones([1, 2, 1, width], dtype: .float16)
            bad[index] = wrong
            bad[8 + index] = wrong
            if metaFirst { c.metaState = source.metaState }
            c.state = bad
            if !metaFirst { c.metaState = source.metaState }
            #expect(c.offset == 0)
            #expect(c.state.isEmpty)
            if metaFirst { c.metaState = source.metaState }
            c.state = saved
            if !metaFirst { c.metaState = source.metaState }
            let restored = try #require(c.dequantizedState())
            #expect(restored.0.shape == [1, 2, 5, 40])
            #expect(restored.1.shape == [1, 2, 5, 70])
            #expect(c.metaState == source.metaState)
        }
    }
}
