import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXNN
import Testing

private enum W45HYV4FlashEngramFixtures {
    static let tinyHeadPrimes: [Int] = [
        11, 13, 17, 19, 23, 29, 31, 37,
        41, 43, 47, 53, 59, 61, 67, 71,
    ]

    static func makeTinyEngramConfig(
        hcMult: Int = 4,
        nEmbedPerNgram: Int = 64
    ) -> HYV4FlashEngramConfig {
        HYV4FlashEngramConfig {
            $0.rawLayerIDs = [2, 12, 22, 32]
            $0.maxNgramSize = 3
            $0.nHeadPerNgram = 8
            $0.nEmbedPerNgram = nEmbedPerNgram
            $0.hcMult = hcMult
            $0.vocabSizesPerHead = tinyHeadPrimes
            $0.oneBasedLayerIDs = true
        }
    }

    static func populateDeterministicWeights(
        _ layer: HYV4FlashEngramLayer,
        dtype: DType,
        seed: UInt64
    ) throws {
        var updates: [(String, MLXArray)] = []
        var offset: UInt64 = 0
        for (key, param) in layer.parameters().flattened().sorted(by: { $0.0 < $1.0 }) {
            let keyRNG = MLXRandom.key(seed &+ offset)
            offset &+= 1
            let values: MLXArray
            if key == "unified_pre_gamma" {
                values = MLXRandom.uniform(low: 0.5, high: 1.5, param.shape, key: keyRNG).asType(dtype)
            } else if key == "unified_per_hc_scales" {
                values = MLXRandom.normal(param.shape, scale: 0.05, key: keyRNG).asType(dtype)
            } else if key.hasSuffix(".weight") && param.ndim == 1 {
                values = MLXRandom.uniform(low: 0.75, high: 1.25, param.shape, key: keyRNG).asType(dtype)
            } else {
                values = MLXRandom.normal(param.shape, scale: 0.1, key: keyRNG).asType(dtype)
            }
            updates.append((key, values))
        }
        try layer.update(parameters: ModuleParameters.unflattened(updates), verify: .all)
        eval(layer)
    }

    static func saveEngramRowStore(
        embeddingWeight: MLXArray,
        prefix: String,
        layerID: Int
    ) throws -> (dir: URL, store: NGramRowStore) {
        let dir = FileManager.default.temporaryDirectory
            .appending(path: "w45-hy41-engram-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let shardURL = dir.appending(component: "model.safetensors")
        eval(embeddingWeight)
        try MLX.save(arrays: ["\(prefix).weight": embeddingWeight], url: shardURL)
        let store = try NGramRowStore(
            shards: [shardURL],
            config: NGramRowStoreConfig(tablePrefix: prefix, layerID: layerID)
        )
        return (dir, store)
    }

    static func cloneNonEmbeddingParameters(
        from source: HYV4FlashEngramLayer,
        into target: HYV4FlashEngramLayer
    ) throws {
        let pairs = source.parameters().flattened().compactMap { key, array -> (String, MLXArray)? in
            if key.hasPrefix("multi_head_embedding.") { return nil }
            return (key, array + MLXArray(0, dtype: array.dtype))
        }
        try target.update(parameters: ModuleParameters.unflattened(pairs), verify: .all)
        eval(target)
    }
}

@Suite("W45HYV4FlashEngramTests", .serialized)
struct W45HYV4FlashEngramTests {
    @Test("One-based engram layer IDs [2, 12, 22, 32] map to zero-based {1, 11, 21, 31} while zero-based mode preserves indices")
    func oneBasedLayerIDsMapToZeroBasedIndices() {
        let defaultConfig = HYV4FlashEngramConfig()
        #expect(defaultConfig.rawLayerIDs == [2, 12, 22, 32])
        #expect(defaultConfig.oneBasedLayerIDs)
        #expect(defaultConfig.zeroBasedLayerIDs == Set([1, 11, 21, 31]))

        let explicitOneBased = HYV4FlashEngramConfig {
            $0.rawLayerIDs = [2, 12, 22, 32]
            $0.oneBasedLayerIDs = true
        }
        #expect(explicitOneBased.zeroBasedLayerIDs == Set([1, 11, 21, 31]))

        let zeroBased = HYV4FlashEngramConfig {
            $0.rawLayerIDs = [1, 11, 21, 31]
            $0.oneBasedLayerIDs = false
        }
        #expect(zeroBased.zeroBasedLayerIDs == Set([1, 11, 21, 31]))
    }

    @Test("HYV4FlashEngramHashSpec produces deterministic in-bounds 16-head flat indices immune to signed overflow")
    func hashSpecDeterministicInBoundsAndOverflowSafe() {
        let config = W45HYV4FlashEngramFixtures.makeTinyEngramConfig()
        let spec = HYV4FlashEngramHashSpec(engram: config, layerZeroBasedIndex: 1)

        #expect(spec.maxNgramSize == 3)
        #expect(spec.nHeadPerNgram == 8)
        #expect(spec.totalHeads == 16)
        #expect(spec.headVocabSizes == W45HYV4FlashEngramFixtures.tinyHeadPrimes)
        #expect(spec.totalRows == W45HYV4FlashEngramFixtures.tinyHeadPrimes.reduce(0, +))
        #expect(spec.lookupOffsets.count == 16)
        #expect(spec.lookupOffsets.first == 0)
        for head in 1 ..< 16 {
            #expect(spec.lookupOffsets[head] == spec.lookupOffsets[head - 1] + spec.headVocabSizes[head - 1])
        }

        let extremeTokens: [Int32] = [Int32.min, -1, 0, 42, 120_831, Int32.max]
        let first = spec.computeFlatIndices(tokenIds: extremeTokens, layerZeroBasedIndex: 1)
        let second = spec.computeFlatIndices(tokenIds: extremeTokens, layerZeroBasedIndex: 1)
        let otherLayer = spec.computeFlatIndices(tokenIds: extremeTokens, layerZeroBasedIndex: 11)

        #expect(first == second)
        #expect(first.count == extremeTokens.count * 16)
        #expect(first != otherLayer)

        for tokenIdx in 0 ..< extremeTokens.count {
            for head in 0 ..< 16 {
                let value = Int(first[tokenIdx * 16 + head])
                let low = spec.lookupOffsets[head]
                let high = low + spec.headVocabSizes[head]
                #expect(value >= low && value < high)
                #expect(value >= 0 && value < spec.totalRows)
            }
        }

        let ctxA = spec.computeFlatIndices(tokenIds: [10, 99], layerZeroBasedIndex: 1)
        let ctxB = spec.computeFlatIndices(tokenIds: [20, 99], layerZeroBasedIndex: 1)
        #expect(Array(ctxA.suffix(16)) != Array(ctxB.suffix(16)))
        #expect(spec.computeFlatIndices(tokenIds: [], layerZeroBasedIndex: 1).isEmpty)

        let autoConfig = HYV4FlashEngramConfig {
            $0.rawLayerIDs = [2]
            $0.vocabSizesPerHead = []
        }
        let autoLayer1 = HYV4FlashEngramHashSpec(engram: autoConfig, layerZeroBasedIndex: 1)
        let autoLayer11 = HYV4FlashEngramHashSpec(engram: autoConfig, layerZeroBasedIndex: 11)
        #expect(autoLayer1.totalHeads == 16)
        #expect(autoLayer1.headVocabSizes.allSatisfy { HYV4FlashEngramHashSpec.isPrime($0) })
        #expect(Set(autoLayer1.headVocabSizes).isDisjoint(with: Set(autoLayer11.headVocabSizes)))
    }

    @Test("HYV4FlashEngramLayer exposes exact Hy4.1-Flash checkpoint keys and live tensor shapes")
    func checkpointParameterKeysAndShapesMatchLiveLayout() {
        let config = W45HYV4FlashEngramFixtures.makeTinyEngramConfig(hcMult: 4, nEmbedPerNgram: 64)
        let layer = HYV4FlashEngramLayer(
            hiddenSize: 32,
            engram: config,
            layerZeroBasedIndex: 1,
            rmsNormEps: 1e-5
        )
        let params = Dictionary(uniqueKeysWithValues: layer.parameters().flattened())
        let expectedTotalRows = W45HYV4FlashEngramFixtures.tinyHeadPrimes.reduce(0, +)

        #expect(layer.multiHeadEmbedding != nil)
        #expect(layer.lookupTable == nil)
        #expect(params["multi_head_embedding.weight"]?.shape == [expectedTotalRows, 8])
        #expect(params["value_proj.weight"]?.shape == [32, 128])
        #expect(params["value_proj.bias"]?.shape == [32])
        #expect(params["unified_pre_gamma"]?.shape == [32])
        #expect(params["unified_per_hc_scales"]?.shape == [4, 32])
        #expect(params["lookup_table"] == nil)
        for head in 0 ..< 16 {
            #expect(params["lookup_per_head_norms.\(head).weight"]?.shape == [8])
        }
        for hc in 0 ..< 4 {
            #expect(params["key_projs.\(hc).weight"]?.shape == [32, 128])
            #expect(params["key_projs.\(hc).bias"]?.shape == [32])
            #expect(params["norm_key.\(hc).weight"]?.shape == [32])
            #expect(params["norm_query.\(hc).weight"]?.shape == [32])
        }
    }
}

extension W45HYV4FlashEngramTests {
    @Test("NGramRowStore MMap fetch matches resident Embedding bit-for-bit and attachRowStore drops GPU table memory")
    func rowStoreMatchesResidentBitForBitAndDropsResidentTable() throws {
        let config = W45HYV4FlashEngramFixtures.makeTinyEngramConfig(hcMult: 4, nEmbedPerNgram: 64)
        for (dtypeIndex, dtype) in [DType.float32, .bfloat16].enumerated() {
            try verifyRowStoreParity(
                config: config,
                dtype: dtype,
                seed: UInt64(45_100 + dtypeIndex * 100)
            )
        }
    }

    private func verifyRowStoreParity(
        config: HYV4FlashEngramConfig,
        dtype: DType,
        seed: UInt64
    ) throws {
        let layer = HYV4FlashEngramLayer(
            hiddenSize: 32,
            engram: config,
            layerZeroBasedIndex: 1,
            rmsNormEps: 1e-5
        )
        try W45HYV4FlashEngramFixtures.populateDeterministicWeights(layer, dtype: dtype, seed: seed)
        let embeddingWeight = try #require(layer.multiHeadEmbedding?.weight)
        let prefix = "model.layers.1.engram_layer.multi_head_embedding.embedding"
        let (dir, store) = try W45HYV4FlashEngramFixtures.saveEngramRowStore(
            embeddingWeight: embeddingWeight,
            prefix: prefix,
            layerID: 1
        )
        defer {
            store.close()
            try? FileManager.default.removeItem(at: dir)
        }

        let tokenIds = MLXArray([Int32(5), 17, 1024, 5, 99, 7, 13, 255, 7, 13]).reshaped(2, 5)
        let streams = MLXRandom.normal([2, 5, 4, 32], scale: 0.2, key: MLXRandom.key(seed &+ 800)).asType(dtype)
        let residentOut = layer(tokenIds: tokenIds, streams: streams)
        eval(residentOut)
        #expect(residentOut.shape == [2, 5, 4, 32])
        #expect(residentOut.dtype == dtype)
        #expect(abs(residentOut.asType(.float32) - streams.asType(.float32)).max().item(Float.self) > 1e-4)

        let streamedFromInit = HYV4FlashEngramLayer(
            hiddenSize: 32,
            engram: config,
            layerZeroBasedIndex: 1,
            rmsNormEps: 1e-5,
            rowStore: store
        )
        #expect(streamedFromInit.multiHeadEmbedding == nil)
        #expect(!streamedFromInit.parameters().flattened().contains { $0.0.hasPrefix("multi_head_embedding") })
        try W45HYV4FlashEngramFixtures.cloneNonEmbeddingParameters(from: layer, into: streamedFromInit)

        let initStreamedOut = streamedFromInit(tokenIds: tokenIds, streams: streams)
        eval(initStreamedOut)
        #expect(abs(initStreamedOut.asType(.float32) - residentOut.asType(.float32)).max().item(Float.self) == 0)

        layer.attachRowStore(store, dropResidentEmbedding: true)
        #expect(layer.multiHeadEmbedding == nil)
        #expect(!layer.parameters().flattened().contains { $0.0.hasPrefix("multi_head_embedding") })

        let attachedOut = layer(tokenIds: tokenIds, streams: streams)
        eval(attachedOut)
        #expect(abs(attachedOut.asType(.float32) - residentOut.asType(.float32)).max().item(Float.self) == 0)
        #expect(store.stats.misses > 0)

        layer.attachRowStore(store, dropResidentEmbedding: true)
        #expect(layer.multiHeadEmbedding == nil)
    }

    @Test("Optional lookup_table remapping, 1D unified_per_hc_scales, batch isolation, and empty sequence guard behave cleanly")
    func lookupTableOneDimensionalScalesAndBoundaryGuards() throws {
        let config = W45HYV4FlashEngramFixtures.makeTinyEngramConfig(hcMult: 4, nEmbedPerNgram: 64)
        let layer = HYV4FlashEngramLayer(hiddenSize: 32, engram: config, layerZeroBasedIndex: 21)
        try W45HYV4FlashEngramFixtures.populateDeterministicWeights(layer, dtype: .float32, seed: 45_700)

        var rawMap = (0 ..< 32).map(Int32.init)
        rawMap[7] = 3
        rawMap[19] = 3
        let table = MLXArray(rawMap)
        try layer.update(parameters: ModuleParameters.unflattened([("lookup_table", table)]), verify: .noUnusedKeys)
        #expect(layer.lookupTable != nil)

        let streams = MLXRandom.normal([1, 3, 4, 32], scale: 0.2, key: MLXRandom.key(45_701))
        let outA = layer(tokenIds: MLXArray([Int32(2), 7, 999]).reshaped(1, 3), streams: streams)
        let outB = layer(tokenIds: MLXArray([Int32(2), 19, -5]).reshaped(1, 3), streams: streams)
        eval(outA, outB)
        #expect(abs(outA - outB).max().item(Float.self) == 0)

        let oneDimTokens = layer(tokenIds: MLXArray([Int32(2), 7, 999]), streams: streams)
        eval(oneDimTokens)
        #expect(abs(oneDimTokens - outA).max().item(Float.self) == 0)

        let batchStreams = MLXRandom.normal([2, 3, 4, 32], scale: 0.2, key: MLXRandom.key(45_702))
        let batchTokens = MLXArray([Int32(1), 2, 3, 4, 5, 6]).reshaped(2, 3)
        let batched = layer(tokenIds: batchTokens, streams: batchStreams)
        let secondSolo = layer(
            tokenIds: batchTokens[1 ..< 2, 0...],
            streams: batchStreams[1 ..< 2, 0..., 0..., 0...]
        )
        eval(batched, secondSolo)
        #expect(abs(batched[1 ..< 2, 0..., 0..., 0...] - secondSolo).max().item(Float.self) == 0)

        let emptyStreams = MLXArray.zeros([1, 0, 4, 32], dtype: .float32)
        let emptyOut = layer(tokenIds: MLXArray.zeros([1, 0], dtype: .int32), streams: emptyStreams)
        #expect(emptyOut.shape == [1, 0, 4, 32])

        let scales1D = MLXArray([Float(0.25), -0.5, 0.75, 1.0])
        let scales2D = broadcast(scales1D.reshaped(4, 1), to: [4, 32])
        try layer.update(
            parameters: ModuleParameters.unflattened([("unified_per_hc_scales", scales2D)]),
            verify: .noUnusedKeys
        )
        let out2D = layer(tokenIds: MLXArray([Int32(2), 7, 999]).reshaped(1, 3), streams: streams)
        try layer.update(
            parameters: ModuleParameters.unflattened([("unified_per_hc_scales", scales1D)]),
            verify: .noUnusedKeys
        )
        let out1D = layer(tokenIds: MLXArray([Int32(2), 7, 999]).reshaped(1, 3), streams: streams)
        eval(out2D, out1D)
        #expect(abs(out2D - out1D).max().item(Float.self) == 0)
    }
}
