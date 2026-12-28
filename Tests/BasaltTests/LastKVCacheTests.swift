import Foundation
import Testing
import MLX
import MLXLMCommon
@testable import BasaltCore
@testable import BasaltInference

@Suite("LastKVSequenceCache", .serialized)
struct LastKVCacheTests {
    private static let testHeads = 2
    private static let testHeadDim = 4

    static func makeConfig(
        layers: Int = 3,
        chunkSize: Int = 4,
        maxPositionEmbeddings: Int = 64
    ) throws -> LastKVConfiguration {
        let kvHeads = testHeads
        let headDim = testHeadDim
        let raw: [String: Any] = [
            "model_type": LastKVConfiguration.modelType,
            "architectures": [LastKVConfiguration.architecture],
            "hidden_size": kvHeads * 2 * headDim,
            "intermediate_size": kvHeads * 4 * headDim,
            "num_attention_heads": kvHeads * 2,
            "num_key_value_heads": kvHeads,
            "head_dim": headDim,
            "num_hidden_layers": layers,
            "max_position_embeddings": maxPositionEmbeddings,
            "chunk_size": chunkSize,
            "vocab_size": 128,
        ]
        let data = try JSONSerialization.data(withJSONObject: raw)
        return try JSONDecoder().decode(LastKVConfiguration.self, from: data)
    }

    static func makeTensor(
        batch: Int = 1,
        startPos: Int,
        count: Int,
        layer: Int,
        isValue: Bool
    ) -> MLXArray {
        let heads = testHeads
        let dim = testHeadDim
        var values: [Float] = []
        values.reserveCapacity(batch * heads * count * dim)
        let roleOffset = isValue ? 500_000 : 0
        for b in 0 ..< batch {
            for h in 0 ..< heads {
                for t in 0 ..< count {
                    let pos = startPos + t
                    for d in 0 ..< dim {
                        let code = b * 1_000_000 + roleOffset + layer * 10_000 + pos * 100 + h * 10 + d
                        values.append(Float(code))
                    }
                }
            }
        }
        return MLXArray(values, [batch, heads, count, dim])
    }

    static func equalArrays(_ lhs: MLXArray?, _ rhs: MLXArray?) -> Bool {
        guard let lhs, let rhs, lhs.shape == rhs.shape else { return false }
        return all(lhs .== rhs).item(Bool.self)
    }

    @discardableResult
    static func stepAllLayers(
        _ cache: LastKVSequenceCache,
        count: Int,
        batch: Int = 1
    ) throws -> Bool {
        let startPos = cache.seenTokens
        let expectedActive = (startPos % cache.chunkSize) + count
        for layer in 0 ..< cache.numLayers {
            let k = makeTensor(batch: batch, startPos: startPos, count: count, layer: layer, isValue: false)
            let v = makeTensor(batch: batch, startPos: startPos, count: count, layer: layer, isValue: true)
            let appended = try cache.appendCurrent(layerIndex: layer, keys: k, values: v)
            #expect(appended.keys.dim(2) == expectedActive)
            #expect(appended.values.dim(2) == expectedActive)
        }
        return try cache.advanceAndCommitIfBoundary(tokens: count)
    }

    @Test("Multi-chunk commits at C-1, C, C+1, 2C, 2C+3, 3C keep only last layer L-1 in deep history")
    func multiChunkCommitsAndLastLayerDeduplication() throws {
        let cache = try LastKVSequenceCache(numLayers: 3, chunkSize: 4)
        let last = cache.numLayers - 1
        #expect(try cache.olderDeepSlice() == nil)
        #expect(try cache.previousDeepSlice() == nil)

        #expect(try Self.stepAllLayers(cache, count: 3) == false)
        #expect(cache.seenTokens == 3)
        #expect(cache.deepKeys == nil && cache.previousKeys.allSatisfy { $0 == nil })
        #expect(cache.currentKeys.allSatisfy { $0?.dim(2) == 3 })
        #expect(try cache.olderDeepSlice() == nil && cache.previousDeepSlice() == nil)

        #expect(try Self.stepAllLayers(cache, count: 1) == true)
        #expect(cache.seenTokens == 4)
        #expect(cache.currentKeys.allSatisfy { $0 == nil } && cache.currentValues.allSatisfy { $0 == nil })
        #expect(try cache.olderDeepSlice() == nil)
        let prevDeepC = try #require(try cache.previousDeepSlice())
        let expectedChunk0LastK = Self.makeTensor(startPos: 0, count: 4, layer: last, isValue: false)
        let expectedChunk0LastV = Self.makeTensor(startPos: 0, count: 4, layer: last, isValue: true)
        #expect(Self.equalArrays(cache.deepKeys, expectedChunk0LastK))
        #expect(Self.equalArrays(cache.deepValues, expectedChunk0LastV))
        #expect(Self.equalArrays(prevDeepC.keys, expectedChunk0LastK))
        #expect(Self.equalArrays(prevDeepC.values, expectedChunk0LastV))
        #expect(!Self.equalArrays(cache.deepKeys, Self.makeTensor(startPos: 0, count: 4, layer: 0, isValue: false)))

        #expect(try Self.stepAllLayers(cache, count: 1) == false)
        #expect(cache.seenTokens == 5)
        #expect(cache.deepKeys?.dim(2) == 4 && cache.currentKeys.allSatisfy { $0?.dim(2) == 1 })
        #expect(try cache.olderDeepSlice() == nil)

        #expect(try Self.stepAllLayers(cache, count: 3) == true)
        #expect(cache.seenTokens == 8)
        let older2C = try #require(try cache.olderDeepSlice())
        let prevDeep2C = try #require(try cache.previousDeepSlice())
        #expect(Self.equalArrays(older2C.keys, expectedChunk0LastK))
        #expect(Self.equalArrays(older2C.values, expectedChunk0LastV))
        #expect(Self.equalArrays(prevDeep2C.keys, Self.makeTensor(startPos: 4, count: 4, layer: last, isValue: false)))
        #expect(Self.equalArrays(prevDeep2C.values, Self.makeTensor(startPos: 4, count: 4, layer: last, isValue: true)))
        for layer in 0 ..< cache.numLayers {
            #expect(Self.equalArrays(cache.previousKeys[layer], Self.makeTensor(startPos: 4, count: 4, layer: layer, isValue: false)))
            #expect(Self.equalArrays(cache.previousValues[layer], Self.makeTensor(startPos: 4, count: 4, layer: layer, isValue: true)))
        }

        #expect(try Self.stepAllLayers(cache, count: 3) == false)
        #expect(cache.seenTokens == 11)
        #expect(cache.deepKeys?.dim(2) == 8 && cache.currentKeys.allSatisfy { $0?.dim(2) == 3 })

        #expect(try Self.stepAllLayers(cache, count: 1) == true)
        #expect(cache.seenTokens == 12)
        let older3C = try #require(try cache.olderDeepSlice())
        let prevDeep3C = try #require(try cache.previousDeepSlice())
        #expect(Self.equalArrays(cache.deepKeys, Self.makeTensor(startPos: 0, count: 12, layer: last, isValue: false)))
        #expect(Self.equalArrays(cache.deepValues, Self.makeTensor(startPos: 0, count: 12, layer: last, isValue: true)))
        #expect(Self.equalArrays(older3C.keys, Self.makeTensor(startPos: 0, count: 8, layer: last, isValue: false)))
        #expect(Self.equalArrays(prevDeep3C.keys, Self.makeTensor(startPos: 8, count: 4, layer: last, isValue: false)))
    }

    @Test(
        "Physical row count matches LastKVChunkPlanCore footprint across all offsets and aliasing modes",
        arguments: [(1, 1), (1, 4), (3, 4), (4, 6)]
    )
    func physicalRowCountMatchesFootprint(layers: Int, chunkSize: Int) throws {
        let config = try Self.makeConfig(layers: layers, chunkSize: chunkSize)
        let plan = LastKVChunkPlanCore(config)
        let cache = LastKVSequenceCache(configuration: config)
        let totalSteps = min(3 * chunkSize + 2, 18)
        for step in 0 ... totalSteps {
            let footprint = try plan.footprint(seenTokens: cache.seenTokens)
            let unaliasedBytes = ByteCount(Int64(cache.physicalRowCount(aliasedLastPrevious: false)) * plan.bytesPerRow)
            let aliasedBytes = ByteCount(Int64(cache.physicalRowCount(aliasedLastPrevious: true)) * plan.bytesPerRow)
            #expect(unaliasedBytes == footprint.noAliasBytes)
            #expect(aliasedBytes == footprint.aliasedBytes)
            #expect((cache.deepKeys?.dim(2) ?? 0) == footprint.deepTokens)
            #expect((cache.previousKeys[0]?.dim(2) ?? 0) == footprint.previousTokens)
            #expect((cache.currentKeys[0]?.dim(2) ?? 0) == footprint.currentTokens)
            if step < totalSteps {
                _ = try Self.stepAllLayers(cache, count: 1)
            }
        }
    }

    @Test("Within-chunk trim slices active tensors cleanly while cross-boundary trim declines with zero mutation")
    func trimWithinActiveChunkVsCrossBoundaryDecline() throws {
        let cache = try LastKVSequenceCache(numLayers: 3, chunkSize: 4)
        #expect(try Self.stepAllLayers(cache, count: 4) == true)
        #expect(try Self.stepAllLayers(cache, count: 3) == false)
        #expect(cache.seenTokens == 7)

        let deepSnapshotK = cache.deepKeys
        let deepSnapshotV = cache.deepValues
        let prevSnapshotK = cache.previousKeys
        let curSnapshotK = cache.currentKeys

        #expect(cache.trimWithinActiveChunk(4) == 0)
        #expect(cache.trimWithinActiveChunk(0) == 0)
        #expect(cache.trimWithinActiveChunk(-1) == 0)
        #expect(cache.trimWithinActiveChunk(Int.max) == 0)
        #expect(cache.seenTokens == 7)
        #expect(Self.equalArrays(cache.deepKeys, deepSnapshotK))
        #expect(Self.equalArrays(cache.deepValues, deepSnapshotV))
        for layer in 0 ..< cache.numLayers {
            #expect(Self.equalArrays(cache.previousKeys[layer], prevSnapshotK[layer]))
            #expect(Self.equalArrays(cache.currentKeys[layer], curSnapshotK[layer]))
        }

        #expect(cache.trimWithinActiveChunk(1) == 1)
        #expect(cache.seenTokens == 6)
        #expect(cache.trimWithinActiveChunk(3) == 0)
        #expect(cache.seenTokens == 6)
        for layer in 0 ..< cache.numLayers {
            #expect(Self.equalArrays(cache.currentKeys[layer], Self.makeTensor(startPos: 4, count: 2, layer: layer, isValue: false)))
            #expect(Self.equalArrays(cache.currentValues[layer], Self.makeTensor(startPos: 4, count: 2, layer: layer, isValue: true)))
        }

        #expect(cache.trimWithinActiveChunk(2) == 2)
        #expect(cache.seenTokens == 4)
        #expect(cache.currentKeys.allSatisfy { $0 == nil } && cache.currentValues.allSatisfy { $0 == nil })
        #expect(cache.trimWithinActiveChunk(1) == 0)
        #expect(cache.seenTokens == 4)
        #expect(Self.equalArrays(cache.deepKeys, deepSnapshotK))
        #expect(try Self.stepAllLayers(cache, count: 4) == true)
        #expect(cache.seenTokens == 8 && cache.deepKeys?.dim(2) == 8)
    }
}

extension LastKVCacheTests {
    @Test("Beam reorder permutes and duplicates batch axis 0 across deep, previous, and current tiers")
    func beamReorderAcrossAllTiers() throws {
        let cache = try LastKVSequenceCache(numLayers: 3, chunkSize: 4)
        try cache.reorder(beamIndices: MLXArray([Int32(0)]))
        #expect(cache.seenTokens == 0)

        #expect(try Self.stepAllLayers(cache, count: 4, batch: 3) == true)
        #expect(try Self.stepAllLayers(cache, count: 4, batch: 3) == true)
        #expect(try Self.stepAllLayers(cache, count: 2, batch: 3) == false)
        #expect(cache.seenTokens == 10)

        let indices = MLXArray([Int32(2), Int32(0), Int32(2)])
        let expectedDeepK = try #require(cache.deepKeys).take(indices, axis: 0)
        let expectedDeepV = try #require(cache.deepValues).take(indices, axis: 0)
        let expectedPrevK = cache.previousKeys.map { $0?.take(indices, axis: 0) }
        let expectedPrevV = cache.previousValues.map { $0?.take(indices, axis: 0) }
        let expectedCurK = cache.currentKeys.map { $0?.take(indices, axis: 0) }
        let expectedCurV = cache.currentValues.map { $0?.take(indices, axis: 0) }

        try cache.reorder(beamIndices: indices)
        #expect(Self.equalArrays(cache.deepKeys, expectedDeepK))
        #expect(Self.equalArrays(cache.deepValues, expectedDeepV))
        let older = try #require(try cache.olderDeepSlice())
        let prevDeep = try #require(try cache.previousDeepSlice())
        #expect(Self.equalArrays(older.keys, expectedDeepK[0..., 0..., 0 ..< 4, 0...]))
        #expect(Self.equalArrays(prevDeep.keys, expectedDeepK[0..., 0..., 4 ..< 8, 0...]))
        for layer in 0 ..< cache.numLayers {
            #expect(Self.equalArrays(cache.previousKeys[layer], expectedPrevK[layer]))
            #expect(Self.equalArrays(cache.previousValues[layer], expectedPrevV[layer]))
            #expect(Self.equalArrays(cache.currentKeys[layer], expectedCurK[layer]))
            #expect(Self.equalArrays(cache.currentValues[layer], expectedCurV[layer]))
        }
    }

    @Test("Invalid beam rows leave LastKV history and the active chunk unchanged")
    func rejectInvalidBeams() throws {
        let cache = try LastKVSequenceCache(numLayers: 2, chunkSize: 4)
        _ = try Self.stepAllLayers(cache, count: 4, batch: 2)
        _ = try Self.stepAllLayers(cache, count: 1, batch: 2)
        let previous = cache.previousKeys
        let active = cache.currentValues
        let deep = cache.deepKeys
        let invalid = [
            MLXArray([Int32(-1)]), MLXArray([Int32(2)]), MLXArray([Float(0.5)]),
            MLXArray.zeros([0], dtype: .int32), MLXArray.zeros([1, 1], dtype: .int32)
        ]
        for indices in invalid {
            #expect(throws: BasaltError.self) { try cache.reorder(beamIndices: indices) }
            #expect(cache.seenTokens == 5)
            #expect(cache.deepKeys === deep)
            for i in 0 ..< cache.numLayers {
                #expect(cache.previousKeys[i] === previous[i])
                #expect(cache.currentValues[i] === active[i])
            }
        }
    }
}

extension LastKVCacheTests {
    @Test("Deep history requires compatible KV dimensions across layers even on the first chunk")
    func enforceSharedHistoryGeometry() throws {
        let cache = try LastKVSequenceCache(numLayers: 2, chunkSize: 4)
        let original = MLXArray.zeros([1, 2, 4, 8])
        _ = try cache.appendCurrent(layerIndex: 1, keys: original, values: original)
        for incompatible in [MLXArray.zeros([1, 3, 4, 8]), MLXArray.zeros([1, 2, 4, 16]), original.asType(.float16)] {
            #expect(throws: BasaltError.self) {
                _ = try cache.appendCurrent(layerIndex: 0, keys: incompatible, values: incompatible)
            }
            #expect(cache.physicalRowCount() == 4)
            #expect(cache.seenTokens == 0)
        }
        _ = try cache.appendCurrent(layerIndex: 0, keys: original, values: original)
        #expect(try cache.advanceAndCommitIfBoundary(tokens: 4))
        #expect(cache.seenTokens == 4)
    }

    @Test("Invalid dimensions, shapes, overflows, and desynced commits throw BasaltError atomically")
    func validationThrowsWithoutMutation() throws {
        #expect(throws: BasaltError.self) { _ = try LastKVSequenceCache(numLayers: 0, chunkSize: 4) }
        #expect(throws: BasaltError.self) { _ = try LastKVSequenceCache(numLayers: 2, chunkSize: 0) }
        #expect(throws: BasaltError.self) { _ = try LastKVSequenceCache(numLayers: -1, chunkSize: 4) }

        let cache = try LastKVSequenceCache(numLayers: 2, chunkSize: 4)
        let goodK = Self.makeTensor(startPos: 0, count: 2, layer: 0, isValue: false)
        let goodV = Self.makeTensor(startPos: 0, count: 2, layer: 0, isValue: true)
        let wrongRank = MLXArray.zeros([1, 2, 4], dtype: .float32)
        let emptySeq = MLXArray.zeros([1, 2, 0, 4], dtype: .float32)
        let mismatchedV = Self.makeTensor(startPos: 0, count: 3, layer: 0, isValue: true)
        let overflowK = Self.makeTensor(startPos: 2, count: 3, layer: 0, isValue: false)
        let overflowV = Self.makeTensor(startPos: 2, count: 3, layer: 0, isValue: true)

        #expect(throws: BasaltError.self) { _ = try cache.appendCurrent(layerIndex: -1, keys: goodK, values: goodV) }
        #expect(throws: BasaltError.self) { _ = try cache.appendCurrent(layerIndex: 2, keys: goodK, values: goodV) }
        #expect(throws: BasaltError.self) { _ = try cache.appendCurrent(layerIndex: 0, keys: wrongRank, values: goodV) }
        #expect(throws: BasaltError.self) { _ = try cache.appendCurrent(layerIndex: 0, keys: emptySeq, values: emptySeq) }
        #expect(throws: BasaltError.self) { _ = try cache.appendCurrent(layerIndex: 0, keys: goodK, values: mismatchedV) }

        _ = try cache.appendCurrent(layerIndex: 0, keys: goodK, values: goodV)
        #expect(throws: BasaltError.self) { _ = try cache.appendCurrent(layerIndex: 0, keys: overflowK, values: overflowV) }
        #expect(throws: BasaltError.self) { _ = try cache.advanceAndCommitIfBoundary(tokens: 2) }
        #expect(cache.seenTokens == 0)

        let layer1K = Self.makeTensor(startPos: 0, count: 2, layer: 1, isValue: false)
        let layer1V = Self.makeTensor(startPos: 0, count: 2, layer: 1, isValue: true)
        _ = try cache.appendCurrent(layerIndex: 1, keys: layer1K, values: layer1V)
        #expect(throws: BasaltError.self) { _ = try cache.advanceAndCommitIfBoundary(tokens: 0) }
        #expect(throws: BasaltError.self) { _ = try cache.advanceAndCommitIfBoundary(tokens: -1) }
        #expect(throws: BasaltError.self) { _ = try cache.advanceAndCommitIfBoundary(tokens: 5) }
        #expect(throws: BasaltError.self) { _ = try cache.advanceAndCommitIfBoundary(tokens: Int.max) }
        #expect(cache.seenTokens == 0)
        #expect(try cache.advanceAndCommitIfBoundary(tokens: 2) == false)
        #expect(cache.seenTokens == 2)
    }

    @Test("LastKVLayerCacheAdapter conforms to KVCache with deduplicated innerState, safe trim, and isolated copy")
    func layerAdapterKVCacheConformance() throws {
        let cache = try LastKVSequenceCache(numLayers: 3, chunkSize: 4)
        let adapters: [any KVCache] = cache.makeLayerAdapters()
        #expect(adapters.count == 3)
        #expect(adapters.allSatisfy { $0.offset == 0 && $0.maxSize == nil && !$0.isTrimmable })
        #expect(adapters[0].isTrimmable(after: 1) && adapters[0].isTrimmable(after: 3))
        #expect(!adapters[0].isTrimmable(after: 4) && !adapters[0].isTrimmable(after: -1))
        #expect(adapters.flatMap { $0.innerState() }.isEmpty)

        #expect(try Self.stepAllLayers(cache, count: 3) == false)
        #expect(adapters.allSatisfy { $0.offset == 3 && $0.isTrimmable && !$0.isTrimmable(after: 1) })
        if case .none = adapters[0].makeMask(n: 1, windowSize: nil, returnArray: false) {
        } else {
            Issue.record("Expected .none mask for single-token decode")
        }
        if case .causal = adapters[0].makeMask(n: 2, windowSize: nil, returnArray: false) {
        } else {
            Issue.record("Expected .causal mask for multi-token prefill without array request")
        }
        if case .array(let mask) = adapters[0].makeMask(n: 2, windowSize: nil, returnArray: true) {
            #expect(mask.dim(-1) == 5)
        } else {
            Issue.record("Expected .array mask when returnArray is true")
        }

        #expect(try Self.stepAllLayers(cache, count: 1) == true)
        #expect(adapters.allSatisfy { $0.offset == 4 && !$0.isTrimmable })
        #expect(adapters.flatMap { $0.innerState() }.count == 8)
        #expect(adapters[0].metaState == ["lastkv-v1", "0", "3", "4", "4"])

        #expect(try Self.stepAllLayers(cache, count: 3) == false)
        #expect(adapters.flatMap { $0.innerState() }.count == 14)
        for layer in adapters {
            #expect(layer.trim(4) == 0)
        }
        #expect(cache.seenTokens == 7)
        for layer in adapters {
            #expect(layer.trim(2) == 2)
        }
        #expect(cache.seenTokens == 5 && adapters.allSatisfy { $0.offset == 5 })
        #expect(adapters[0].trim(1) == 1)
        #expect(cache.seenTokens == 4 && adapters.allSatisfy { !$0.isTrimmable })

        let cloned = adapters.map { $0.copy() }
        let clonedAdapters = cloned.compactMap { $0 as? LastKVLayerCacheAdapter }
        try #require(clonedAdapters.count == 3)
        #expect(clonedAdapters[0].sequence === clonedAdapters[1].sequence)
        #expect(clonedAdapters[0].sequence === clonedAdapters[2].sequence)
        #expect(clonedAdapters[0].sequence !== cache)

        let probeK = Self.makeTensor(startPos: 4, count: 1, layer: 0, isValue: false)
        let probeV = Self.makeTensor(startPos: 4, count: 1, layer: 0, isValue: true)
        let updated = adapters[0].update(keys: probeK, values: probeV)
        #expect(updated.0.dim(2) == 1 && cache.seenTokens == 4)
        #expect(clonedAdapters[0].sequence.currentKeys[0] == nil)
    }
}

extension LastKVCacheTests {
    @Test("An individual layer copy cannot capture a later sequence fork", arguments: [0, 1, 2])
    func independentLayerCopy(index: Int) throws {
        let cache = try LastKVSequenceCache(numLayers: 3, chunkSize: 4)
        let layers = cache.makeLayerAdapters()
        let probe = try #require(layers[index].copy() as? LastKVLayerCacheAdapter)
        let fork = try layers.map { layer in
            try #require(layer.copy() as? LastKVLayerCacheAdapter)
        }
        let owner = try #require(fork.first?.sequence)
        #expect(owner !== cache)
        #expect(fork.allSatisfy { $0.sequence === owner && $0.sequence !== probe.sequence })
        #expect(fork.map(\.layerIndex) == [0, 1, 2])
    }

    @Test("An individual trim cannot report a stale success on the next sequence rewind", arguments: [1, 2])
    func independentLayerTrim(index: Int) throws {
        let cache = try LastKVSequenceCache(numLayers: 3, chunkSize: 4)
        let layers = cache.makeLayerAdapters()
        _ = try Self.stepAllLayers(cache, count: 3)
        #expect(layers[index].trim(2) == 2)
        #expect(layers.map { $0.trim(2) } == [0, 0, 0])
        #expect(cache.seenTokens == 1)
        #expect(layers.map { $0.trim(1) } == [1, 1, 1])
        #expect(cache.seenTokens == 0)
    }

    @Test("The MLX prompt trim order rewinds all LastKV layers exactly once", arguments: [1, 2, 3, 5])
    func trimsPromptOnce(layerCount: Int) throws {
        let cache = try LastKVSequenceCache(numLayers: layerCount, chunkSize: 4)
        let layers = cache.makeLayerAdapters()
        _ = try Self.stepAllLayers(cache, count: 3)
        for expected in [2, 1, 0] {
            #expect(trimPromptCache(layers, numTokens: 1) == 1)
            #expect(layers.allSatisfy { $0.offset == expected })
        }
        #expect(trimPromptCache(layers, numTokens: 1) == 0)
    }
}
