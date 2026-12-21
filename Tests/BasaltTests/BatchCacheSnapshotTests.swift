import BasaltCore
import MLX
import MLXLMCommon
import Testing
@testable import BasaltInference

@Suite("Batch cache copies and transactional restoration (#1634)", .serialized)
struct BatchCacheSnapshotTests {
    private func data(_ length: Int, rows: Int = 1, start: Int = 0) -> MLXArray {
        MLXArray((0 ..< length * rows * 64).map { Float(($0 + start) % 97) / 97 })
            .reshaped(rows, 1, length, 64)
    }

    private func simple(_ length: Int) -> KVCacheSimple {
        let row = KVCacheSimple()
        _ = row.update(keys: data(length), values: data(length, start: 17))
        return row
    }

    private func check(_ cache: any KVCache, against reference: any KVCache) throws {
        #expect(cache.offset == reference.offset)
        #expect(cache.metaState == reference.metaState)
        let actual = cache.state
        let expected = reference.state
        try #require(actual.count == expected.count)
        for (lhs, rhs) in zip(actual, expected) {
            #expect(lhs.dtype == rhs.dtype)
            try #require(lhs.shape == rhs.shape)
            #expect(arrayEqual(lhs, rhs).item(Bool.self))
        }
        let a = cache.makeMask(n: 2, windowSize: cache.maxSize, returnArray: true)
        let b = reference.makeMask(n: 2, windowSize: reference.maxSize, returnArray: true)
        guard case .array(let left) = a, case .array(let right) = b else {
            Issue.record("Missing attention mask")
            return
        }
        #expect(arrayEqual(left, right).item(Bool.self))
    }

    @Test func emptyOffsetsBroadcastToTheFirstBatch() {
        let caches: [any KVCache] = [BatchKVCache(), BatchQuantizedKVCache(), BatchRotatingKVCache(window: 8), BatchPagedKVCache()]
        for cache in caches {
            guard case .scalar(let offset) = cache.ropeOffset else {
                Issue.record("An empty cache must use a scalar position")
                continue
            }
            #expect(offset == 0)
        }
    }

    @Test func denseRoundTripIsIndependentAndDiscardsIncompleteWrites() throws {
        let source = BatchKVCache()
        source.append([simple(2), simple(5)])
        let restored = BatchKVCache()
        restored.state = [data(1)]
        restored.state = source.state
        #expect(restored.state.isEmpty)
        let empty = try #require(restored.copy() as? BatchKVCache)
        empty.metaState = source.metaState
        #expect(empty.state.isEmpty)
        restored.metaState = source.metaState
        try check(restored, against: source)
        let copied = try #require(restored.copy() as? BatchKVCache)
        try check(copied, against: restored)
        copied.filter(rows: [0])
        #expect(copied.offset == 2 && copied.leftPadding == [0])
        try check(restored, against: source)
        restored.metaState = source.metaState
        let next = data(1, rows: 2, start: 7)
        _ = restored.update(keys: next, values: next)
        restored.state = source.state
        #expect(restored.offset == 6)
        restored.metaState = ["batch", "5", "0", "6"]
        #expect(restored.offset == 6)
        restored.state = []
        restored.metaState = []
        #expect(restored.offset == 0 && restored.leftPadding.isEmpty && restored.innerState().isEmpty)
    }

    @Test func invalidPairsPreserveCommittedState() throws {
        let source = BatchKVCache()
        source.append([simple(2), simple(5)])
        let target = try #require(source.copy() as? BatchKVCache)
        let invalid = [
            [data(5)], [data(5), data(5)], [data(5, rows: 2), data(3, rows: 2)],
            [data(5, rows: 2), MLXArray(Int32(1))],
            [data(5, rows: 2).asType(.int32), data(5, rows: 2)],
            [data(5, rows: 2).asType(.complex64), data(5, rows: 2).asType(.complex64)]
        ]
        for pair in invalid {
            target.metaState = source.metaState
            target.state = pair
            try check(target, against: source)
        }
        for metadata in [["batch", "6", "0", "0"], ["batch", "5", "-1", "0"], ["batch", "5", "x", "0"]] {
            target.state = [data(5, rows: 2), data(5, rows: 2)]
            target.metaState = metadata
            try check(target, against: source)
        }
    }

    @Test(arguments: [4, 8])
    func packedRowsPreserveScaleBiasAndConfiguration(bits: Int) throws {
        let source = BatchQuantizedKVCache(bits: bits)
        source.append([simple(3), simple(5)])
        let copied = try #require(source.copy() as? BatchQuantizedKVCache)
        try check(copied, against: source)
        let target = BatchQuantizedKVCache(bits: bits)
        target.metaState = source.metaState
        target.state = source.state
        try check(target, against: source)
        let wrong = BatchQuantizedKVCache(bits: bits == 4 ? 8 : 4)
        wrong.state = source.state
        wrong.metaState = source.metaState
        #expect(wrong.state.isEmpty)
        for index in [0, 1, 2, 4, 5] {
            var damaged = source.state
            damaged[index] = data(5, rows: 2)
            target.state = damaged
            target.metaState = source.metaState
            try check(target, against: source)
        }
        let next = data(1, rows: 2, start: 42)
        let actual = target.update(keys: next, values: next)
        let expected = copied.update(keys: next, values: next)
        #expect(arrayEqual(actual.0, expected.0).item(Bool.self))
        #expect(arrayEqual(actual.1, expected.1).item(Bool.self))
        #expect(source.offset == 5 && source.leftPadding == [2, 0])
        target.filter(rows: [0])
        #expect(target.offset == 4 && target.leftPadding == [0])
        target.metaState = BatchQuantizedKVCache(bits: bits).metaState
        target.state = []
        #expect(target.offset == 0 && target.state.isEmpty)
    }

    @Test(arguments: [1, 3, 5, 9])
    func firstRotatingUpdateKeepsAllQueriesAndOnlyTheLiveTail(length: Int) throws {
        let ring = BatchRotatingKVCache(window: 3)
        let mask = ring.makeMask(n: length, windowSize: 3, returnArray: true)
        guard case .array(let prefill) = mask else {
            Issue.record("Expected a materialized first mask")
            return
        }
        #expect(prefill.shape == [1, 1, length, length])
        let keys = data(length, rows: 2)
        let values = data(length, rows: 2, start: 19)
        let output = ring.update(keys: keys, values: values)
        #expect(arrayEqual(output.0, keys).item(Bool.self))
        #expect(arrayEqual(output.1, values).item(Bool.self))
        #expect(ring.wrapped == (length > 3))
        #expect(ring.positions == [length, length] && ring.leftPadding == [0, 0])
        let tail = keys[.ellipsis, max(0, length - 3)..., 0...]
        #expect(arrayEqual(ring.state[0], tail).item(Bool.self))
        let copy = try #require(ring.copy() as? BatchRotatingKVCache)
        try check(copy, against: ring)
        let token = data(1, rows: 2, start: 45)
        _ = copy.update(keys: token, values: token)
        #expect(copy.offset == length + 1)
        #expect(ring.offset == length)
        #expect(arrayEqual(ring.state[0], tail).item(Bool.self))
    }

    @Test func paddedRotatingRowsKeepTheirPositionsAcrossWrapAndRestore() throws {
        let source = BatchRotatingKVCache(window: 4)
        let rows = [1, 4].map { length in
            let row = RotatingKVCache(maxSize: 4, keep: 0)
            _ = row.update(keys: data(length), values: data(length, start: 5))
            return row
        }
        source.append(rows)
        let next = data(1, rows: 2, start: 17)
        _ = source.update(keys: next, values: next)
        let target = BatchRotatingKVCache(window: 4)
        target.state = source.state
        target.metaState = source.metaState
        try check(target, against: source)
        #expect(target.positions == [2, 5] && target.leftPadding == [2, 0])
        for (index, replacement) in [(2, "3"), (3, "5"), (4, "bad"), (7, "0")] {
            var metadata = source.metaState
            metadata[index] = replacement
            target.metaState = metadata
            target.state = [data(4, rows: 2), data(4, rows: 2)]
            try check(target, against: source)
        }
        target.filter(rows: [0])
        #expect(target.positions == [2] && target.idx == 2 && !target.wrapped)
        target.state = []
        target.metaState = BatchRotatingKVCache(window: 4).metaState
        #expect(target.offset == 0 && target.state.isEmpty && target.positions.isEmpty)
    }
}

extension BatchCacheSnapshotTests {
    @Test func copiedRowsMatchSoloDecodeAfterTheSourceDiverges() throws {
        let model = try TinyModel.make()
        let prompts = BatchFixture.prompts
        let solo = try prompts.map { try BatchKVCacheTests.Solo(model, $0) }
        let rows = try prompts.map { try BatchFixture.prefilled(model, $0) }
        let first = try #require(rows.first)
        try #require(!first.isEmpty)
        let layers = first.indices.map { index in
            let layer = BatchCore.batchLayer(first[index])
            BatchCore.join(rows.map { $0[index] }, into: layer)
            return layer
        }
        let copies = layers.map { $0.copy() }
        eval(BatchKVCacheTests.batchStep(model, layers, [11, 12, 13, 14]))
        for tokens in [[7, 42, 99, 3], [15, 11, 8, 24]] {
            let actual = BatchKVCacheTests.batchStep(model, copies, tokens)
            BatchKVCacheTests.expectRowsMatch(actual, zip(solo, tokens).map { $0.step($1) })
        }
    }

    @Test func rollbackHandlesDistinctWidthsAndCannotConsumePadding() throws {
        let source = BatchKVCache()
        let keys = data(4, rows: 2)
        let values = keys[.ellipsis, ..<32]
        _ = source.update(keys: keys, values: values)
        let copied = try #require(source.copy() as? BatchKVCache)
        copied.rollbackRejectedSlot(rowIndex: 1, count: 3)
        #expect(copied.leftPadding == [0, 3])
        #expect(copied.state[0].shape == [2, 1, 4, 64])
        #expect(copied.state[1].shape == [2, 1, 4, 32])
        #expect(arrayEqual(copied.state[1][1, 0, 3], values[1, 0, 0]).item(Bool.self))
        copied.rollbackRejectedSlot(rowIndex: 1, count: 2)
        #expect(copied.leftPadding == [0, 3])
        try check(copied.copy(), against: copied)
        #expect(source.leftPadding == [0, 0])
    }

    @Test func packedMicroscalingRoundTripPreservesBothRows() throws {
        let source = BatchQuantizedKVCache(groupSize: 32, bits: 4, mode: .mxfp4)
        _ = source.updateQuantized(keys: data(3, rows: 2), values: data(3, rows: 2, start: 5))
        let restored = try #require(source.copy() as? BatchQuantizedKVCache)
        #expect(restored.state.count == 4)
        try check(restored, against: source)
        let original = try #require(source.dequantizedState())
        let replay = try #require(restored.dequantizedState())
        #expect(arrayEqual(original.0, replay.0).item(Bool.self))
        #expect(arrayEqual(original.1, replay.1).item(Bool.self))
        let unsupported = BatchQuantizedKVCache(groupSize: 32, bits: 4, mode: .nvfp4)
        unsupported.state = source.state
        unsupported.metaState = ["256", "3", "32", "4", "nvfp4", "0", "0"]
        #expect(unsupported.offset == 0 && unsupported.state.isEmpty)
    }

    @Test func rotatedPositionsReserveOneRequestOfRoPEHeadroom() throws {
        let ring = BatchRotatingKVCache(window: 1)
        let token = data(1, rows: 2)
        _ = ring.update(keys: token, values: token)
        let cutoff = Int(Int32.max) - GenerationRequest.maximumTokens
        var metadata = ring.metaState
        for invalid in [cutoff + 1, Int(Int32.max) - 1, Int.max] {
            metadata[7] = String(invalid)
            ring.state = [token, token]
            ring.metaState = metadata
            #expect(ring.positions == [1, 1])
        }
        metadata[7] = String(cutoff)
        ring.metaState = metadata
        ring.state = [token, token]
        try #require(ring.positions == [cutoff, 1])
        _ = ring.update(keys: token, values: token)
        let fork = try #require(ring.copy() as? BatchRotatingKVCache)
        try check(fork, against: ring)
        guard case .batch(let offsets) = fork.ropeOffset else {
            Issue.record("Expected independent RoPE positions")
            return
        }
        #expect(offsets.asArray(Int32.self) == [Int32(cutoff + 1), 2])
        guard case .array(let wide) = fork.makeMask(n: 2, windowSize: .max, returnArray: true),
              case .array(let exact) = fork.makeMask(n: 2, windowSize: 2, returnArray: true) else {
            Issue.record("Expected materialized masks")
            return
        }
        #expect(arrayEqual(wide, exact).item(Bool.self))
    }

    @Test func emptyRotatingStepReturnsOnlyTheLivePrefix() {
        let cache = BatchRotatingKVCache(window: 8)
        let step = data(1)
        _ = cache.update(keys: step, values: step)
        _ = cache.update(keys: step, values: step)
        let empty = step[.ellipsis, ..<0, 0...]
        let (keys, values) = cache.update(keys: empty, values: empty)
        #expect(keys.dim(2) == 2 && values.dim(2) == 2)
        #expect(cache.offset == 2)
    }
}

extension BatchCacheSnapshotTests {
    @Test(arguments: [false, true])
    func pagedEmptyAndMixedRows(metadataFirst: Bool) throws {
        let source = BatchPagedKVCache(blockTokens: 4)
        let target = BatchPagedKVCache(blockTokens: 4)
        for length in [0, 5] {
            source.reset()
            source.append([KVCacheSimple(), length == 0 ? KVCacheSimple() : simple(length)])
            let fields = source.metaState
            let tensors = source.state
            #expect(fields == ["paged-v1", "4", String(length), String(length), "0"])
            if metadataFirst {
                target.metaState = fields
                target.state = tensors
            } else {
                target.state = tensors
                target.metaState = fields
            }
            try check(target, against: source)
            #expect(target.sequences.count == 2 && target.checkInvariants().isEmpty)
            if length == 0 {
                #expect(tensors.isEmpty && target.allocatedPhysicalSlots == 0)
            } else {
                try #require(tensors.count == 2)
                #expect(arrayEqual(tensors[0][0], MLXArray.zeros([1, length, 64])).item(Bool.self))
                #expect(arrayEqual(tensors[1][1], data(length, start: 17)[0]).item(Bool.self))
            }
            let copy = try #require(source.copy() as? BatchPagedKVCache)
            let next = data(1, rows: 2, start: 7)
            _ = copy.update(keys: next, values: next)
            _ = target.update(keys: next, values: next)
            try check(copy, against: target)
            #expect(source.offset == length && copy.offset == length + 1)
            copy.filter(rows: [0])
            #expect(copy.offset == 1 && copy.checkInvariants().isEmpty)
            #expect(source.metaState == fields)
        }
    }

    @Test func pagedRestoreRejectsInvalidMetadataAndStaleHalves() throws {
        let source = BatchPagedKVCache(blockTokens: 4, requiresAttentionThroughCache: false)
        let keys = data(3, rows: 2)
        let values = data(3, rows: 2, start: 12)[.ellipsis, ..<32]
        let (k, v) = source.update(keys: keys, values: values)
        #expect(arrayEqual(k, keys).item(Bool.self) && arrayEqual(v, values).item(Bool.self))
        let copy = try #require(source.copy() as? BatchPagedKVCache)
        #expect(!copy.requiresAttentionThroughCache && copy.blockTokens == 4)
        let badHeaders = [
            ["paged-v1", "8", "3", "0", "0"], ["paged-v1", "4", "3", "1", "2"],
            ["paged-v1", "4", "3", "0", "4"], ["paged-v1", "4", "3", "0"],
            ["paged-v1", "4", "0", "1", "0"], ["paged-v2", "4", "3", "0", "0"]
        ]
        for fields in badHeaders {
            copy.metaState = fields
            copy.state = fields[2] == "0" ? [] : [values, keys]
            try check(copy, against: source)
        }
        copy.metaState = source.metaState
        let next = data(1, rows: 2)
        _ = copy.update(keys: next, values: next[.ellipsis, ..<32])
        copy.state = source.state
        #expect(copy.offset == 4 && copy.checkInvariants().isEmpty)
        copy.filter(rows: [1])
        copy.metaState = source.metaState
        #expect(copy.sequences.count == 1 && copy.offset == 4)
        copy.reset()
        copy.state = source.state
        #expect(copy.sequences.isEmpty && copy.state.isEmpty)
        copy.metaState = source.metaState
        try check(copy, against: source)
    }
}
