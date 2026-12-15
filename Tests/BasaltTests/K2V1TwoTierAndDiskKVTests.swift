import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltInference

@Suite("Two-tier K2V1, Q8_0 top-512 refinement, and token-major NVMe disk KV (#1385)", .serialized)
struct K2V1TwoTierAndDiskKVTests {
    @Test("KVPrecision registers k2v1 and k2v1_disk, rejects --kv-zones, and budgets RAM vs NVMe bytes")
    func precisionAndGeometryBudgeting() throws {
        #expect(KVPrecision(argument: "k2v1") == .k2v1)
        #expect(KVPrecision(argument: "k2v1_disk") == .k2v1Disk)
        #expect(KVPrecision.k2v1.description == "k2v1")
        #expect(KVPrecision.k2v1Disk.description == "k2v1_disk")
        #expect(KVPrecision.k2v1.isK2V1 && !KVPrecision.k2v1.spillsToDisk)
        #expect(KVPrecision.k2v1Disk.isK2V1 && KVPrecision.k2v1Disk.spillsToDisk)
        #expect(!KVPrecision.k2v1.isUniformAffine && !KVPrecision.k2v1Disk.isUniformAffine)
        #expect(KVPrecision.accepted.contains("k2v1") && KVPrecision.accepted.contains("k2v1_disk"))
        #expect(KVPrecision.flagConflict(kvBitsSet: true, fixed: .k2v1, zones: false) == nil)
        #expect(KVPrecision.flagConflict(kvBitsSet: true, fixed: .k2v1Disk, zones: false) == nil)
        #expect(KVPrecision.flagConflict(kvBitsSet: true, fixed: .k2v1, zones: true) != nil)
        #expect(KVPrecision.flagConflict(kvBitsSet: true, fixed: .k2v1Disk, zones: true) != nil)

        let geometry = try #require(KVCacheGeometry(config: [
            "num_hidden_layers": 8,
            "num_attention_heads": 24,
            "num_key_value_heads": 8,
            "head_dim": 128,
        ]))
        let fp16Bytes = geometry.bytes(tokens: TokenCount(4096)).rawValue
        let k2v1Bytes = geometry.bytes(tokens: TokenCount(4096), kvPrecision: .k2v1).rawValue
        let diskBytes = geometry.bytes(tokens: TokenCount(4096), kvPrecision: .k2v1Disk).rawValue
        #expect(diskBytes < k2v1Bytes && k2v1Bytes < fp16Bytes)

        let layout = K2V1TokenRecordLayout(kvHeads: 8, headDim: 128)
        #expect(layout.tokenRecordBytes == 2176)
        let ramDisk64k = K2V1ByteBudget.residentRAMBytes(tokens: 65536, fullLayers: 8, kvHeads: 8, headDim: 128, config: .defaultDisk)
        let ramUnified64k = K2V1ByteBudget.residentRAMBytes(tokens: 65536, fullLayers: 8, kvHeads: 8, headDim: 128, config: .defaultUnified)
        #expect(ramDisk64k < ramUnified64k)
        #expect(K2V1ByteBudget.diskSpillBytes(tokens: 65536, fullLayers: 8, kvHeads: 8, headDim: 128, mode: .diskSpill) == 65536 * 8 * 2176)

        _ = try K2V1Config.defaultUnified.validated()
        _ = try K2V1Config.defaultDisk.validated()
        #expect(throws: BasaltError.self) {
            _ = try K2V1Config(mode: .diskSpill, disk: K2V1DiskPolicy(lruSlots: 8)).validated()
        }
        #expect(K2V1LookaheadPlanner.targetLayer(after: 0, lookaheadLayers: 2, isFullAttention: [true, false, true, true]) == 2)
        #expect(K2V1LookaheadPlanner.targetLayer(after: 0, lookaheadLayers: 2, isFullAttention: [true, true, false, true]) == nil)
    }

    @Test("Q8_0 Metal quantize/dequantize roundtrip matches FP16/BF16/FP32 across odd shapes and CPU fallback", arguments: [1, 3, 7, 17, 33, 65, 129])
    func q8RoundtripAccuracy(tokens: Int) {
        for headDim in [32, 64, 128] {
            let x = (MLXRandom.normal([1, 2, tokens, headDim]) * 2.0).asType(.float16)
            let q = K2V1MetalKernels.q8Quantize(x)
            #expect(q.codes.dtype == .int8 && q.scales.dtype == .float16)
            #expect(q.codes.shape == [1, 2, tokens, headDim] && q.scales.shape == [1, 2, tokens, headDim / 32])
            let recon = K2V1MetalKernels.q8Dequantize(q, dtype: .float16)
            let maxErr = MLX.abs(x.asType(.float32) - recon.asType(.float32)).max().item(Float.self)
            #expect(maxErr < 0.08)

            let cpuRecon = Device.withDefaultDevice(.cpu) {
                K2V1MetalKernels.q8Dequantize(K2V1MetalKernels.q8Quantize(x), dtype: .float32)
            }
            #expect(MLX.abs(recon.asType(.float32) - cpuRecon).max().item(Float.self) < 1e-2)
        }
    }

    @Test("Q8_0 handles all-zero rows and BF16 inputs without NaN or Inf")
    func q8ZeroRowsAndBFloat16() {
        let zeros = MLXArray.zeros([1, 2, 5, 64], dtype: .bfloat16)
        let rz = K2V1MetalKernels.q8Dequantize(K2V1MetalKernels.q8Quantize(zeros), dtype: .bfloat16).asType(.float32)
        #expect(MLX.isNaN(rz).any().item(Bool.self) == false)
        #expect(MLX.isInf(rz).any().item(Bool.self) == false)
        #expect(MLX.abs(rz).max().item(Float.self) == 0)

        let bf = (MLXRandom.normal([1, 2, 7, 64]) * 1.5).asType(.bfloat16)
        let rbf = K2V1MetalKernels.q8Dequantize(K2V1MetalKernels.q8Quantize(bf), dtype: .bfloat16)
        #expect(MLX.abs(bf.asType(.float32) - rbf.asType(.float32)).max().item(Float.self) < 0.12)
    }

    @Test("Two-tier K2V1 with exact Q8_0 top-512 refinement matches FP32 reference attention on planted peaks")
    func twoTierTop512RefinementParity() {
        let (hQ, hKV, kvLen, headDim, scale) = (4, 2, 1536, 64, Float(1.0 / 8.0))
        let query = (MLXRandom.normal([1, hQ, 1, headDim]) * 0.5).asType(.float16)
        let (keys, values) = plantedPeakKV(query: query, hQ: hQ, hKV: hKV, kvLen: kvLen, headDim: headDim)
        let config = K2V1Config(mode: .unifiedMemory, policy: K2V1TwoTierPolicy(topKRefinement: 512, sinkTokens: 4, recentProtectTokens: 64, exactThresholdTokens: 256))
        let out = K2V1MetalKernels.twoTierAttend(
            K2V1TwoTierAttendRequest(
                queries: query, compressed: K2V1MetalKernels.quantizeK2V1(keys: keys, values: values),
                q8Keys: K2V1MetalKernels.q8Quantize(keys), q8Values: K2V1MetalKernels.q8Quantize(values),
                options: K2V1AttentionOptions(kvLength: kvLen, kvCapacity: kvLen, scale: scale, causal: false), config: config
            )
        ).asType(.float32)
        let ref = MLXFast.scaledDotProductAttention(queries: query.asType(.float32), keys: keys.asType(.float32), values: values.asType(.float32), scale: scale, mask: .none)
        #expect(MLX.abs(out - ref).max().item(Float.self) < 0.08 && MLX.abs(out - ref).mean().item(Float.self) < 0.02)
    }

    @Test("Two-tier K2V1 handles empty KV safely and matches causal multi-query verify against FP32 reference")
    func twoTierCausalAndEmptyParity() {
        let (hQ, hKV, kvLen, headDim) = (4, 2, 512, 64)
        let scale = 1.0 / Float(headDim).squareRoot()
        let keys = (MLXRandom.normal([1, hKV, kvLen, headDim]) * 0.4).asType(.float16)
        let values = (MLXRandom.normal([1, hKV, kvLen, headDim]) * 0.4).asType(.float16)
        let compressed = K2V1MetalKernels.quantizeK2V1(keys: keys, values: values)
        let (q8K, q8V) = (K2V1MetalKernels.q8Quantize(keys), K2V1MetalKernels.q8Quantize(values))
        let config = K2V1Config(mode: .unifiedMemory, policy: K2V1TwoTierPolicy(topKRefinement: 128, sinkTokens: 4, recentProtectTokens: 32, exactThresholdTokens: 128))

        let q4 = (MLXRandom.normal([1, hQ, 4, headDim]) * 0.4).asType(.float16)
        let emptyOut = K2V1MetalKernels.twoTierAttend(
            K2V1TwoTierAttendRequest(queries: q4, compressed: compressed, q8Keys: q8K, q8Values: q8V, options: K2V1AttentionOptions(kvLength: 0, kvCapacity: kvLen, scale: scale, causal: false), config: config)
        ).asType(.float32)
        #expect(MLX.abs(emptyOut).max().item(Float.self) == 0)

        let causalOut = K2V1MetalKernels.twoTierAttend(
            K2V1TwoTierAttendRequest(queries: q4, compressed: compressed, q8Keys: q8K, q8Values: q8V, options: K2V1AttentionOptions(kvLength: kvLen, kvCapacity: kvLen, scale: scale, causal: true), config: config)
        ).asType(.float32)
        let causalRef = MLXFast.scaledDotProductAttention(
            queries: q4.asType(.float32), keys: keys.asType(.float32), values: values.asType(.float32),
            scale: scale, mask: .array(createCausalMask(n: 4, offset: kvLen - 4, windowSize: nil))
        )
        #expect(MLX.abs(causalOut - causalRef).mean().item(Float.self) < 0.05)
    }

    @Test("K2V1DiskStore unlinked temp file, token-major pread, pinned sink retention, rollback, and async 2-layer lookahead prefetch")
    func diskStoreAndAsyncLookahead() async throws {
        let layout = K2V1TokenRecordLayout(kvHeads: 2, headDim: 64)
        let cfg = K2V1Config(
            mode: .diskSpill,
            policy: K2V1TwoTierPolicy(topKRefinement: 32, sinkTokens: 4, recentProtectTokens: 16, exactThresholdTokens: 64),
            disk: K2V1DiskPolicy(lruSlots: 96, lookaheadLayers: 2, prefetchTopK: 16)
        )
        let store = try K2V1DiskStore(layout: layout, config: cfg)
        #expect(await store.wasUnlinked)

        let totalTokens = 160
        let kAll = (MLXRandom.normal([1, 2, totalTokens, 64]) * 0.5).asType(.float16)
        let vAll = (MLXRandom.normal([1, 2, totalTokens, 64]) * 0.5).asType(.float16)
        try await store.appendChunk(startPos: 0, chunk: K2V1DiskSlot.hostChunk(q8Keys: K2V1MetalKernels.q8Quantize(kAll), q8Values: K2V1MetalKernels.q8Quantize(vAll)), commit: true)

        let stats = await store.stats()
        #expect(stats.diskLength == totalTokens && stats.diskBytes == Int64(totalTokens * layout.tokenRecordBytes) && stats.lruUsedSlots <= cfg.lruSlots)
        let residentBefore = Set(await store.residentPositions())
        #expect([Int32(0), 1, 2, 3].allSatisfy { residentBefore.contains($0) })
        #expect(try await store.readSlab(start: 10, length: 12).tokenCount == 12)

        try await store.startPrefetch(candidatePositions: [10, 11, 25, 42, 0, 1], currentLength: totalTokens)
        try await store.finishPrefetch()
        let postPrefetch = await store.stats()
        #expect(postPrefetch.prefetchMisses >= 4 && postPrefetch.prefetchHits >= 2)
        let residentAfter = Set(await store.residentPositions())
        #expect([Int32(0), 1, 2, 3, 10, 11, 25, 42].allSatisfy { residentAfter.contains($0) })

        let cloned = try await store.clone()
        #expect(await cloned.stats().diskLength == totalTokens)
        await cloned.rollback(newLength: 50)
        #expect(await cloned.stats().diskLength == 50)
        await cloned.close()
        #expect(await cloned.stats().isClosed)

        let (layer0, layer1, layer2) = (K2V1TwoTierKVCache(config: cfg), KVCacheSimple(), K2V1TwoTierKVCache(config: cfg))
        _ = layer0.update(keys: kAll, values: vAll)
        _ = layer1.update(keys: kAll, values: vAll)
        _ = layer2.update(keys: kAll, values: vAll)
        try await K2V1LookaheadCoordinator.scheduleLookaheadPrefetch(
            afterLayer: 0, caches: [layer0, layer1, layer2], approxQueries: MLXRandom.normal([1, 4, 1, 64]).asType(.float16),
            stores: [2: store], scale: 1.0 / 8.0, config: cfg
        )
        try await store.finishPrefetch()
        await store.close()
        layer0.close()
        layer2.close()
    }

    @Test("K2V1TwoTierKVCache decodes through KVCacheAttentionProtocol on TinyModel and preserves sliding-window FP16 layers")
    func tinyModelEndToEndParity() throws {
        let model = try TinyModel.make(.qwen3HeadDim32)
        model.train(false)
        #expect(try K2V1TwoTierKVCache.modelAttendsThroughCache(model, config: .defaultUnified))
        #expect(try K2V1TwoTierKVCache.modelAttendsThroughCache(model, config: .defaultDisk))

        let prompt = Array(repeating: [3, 5, 7, 11, 13, 17, 19, 23], count: 16).flatMap { $0 }
        let input = LMInput(tokens: MLXArray(prompt.map(Int32.init)))
        let params = GenerateParameters(maxTokens: 6, temperature: 0)
        let baseline = Array(try TokenIterator(input: input, model: model, parameters: params))

        let unifiedCfg = K2V1Config(mode: .unifiedMemory, policy: K2V1TwoTierPolicy(topKRefinement: 32, sinkTokens: 4, recentProtectTokens: 16, exactThresholdTokens: 32))
        let unifiedCaches = K2V1TwoTierKVCache.replacingFullAttention(try model.newCache(parameters: nil), config: unifiedCfg)
        let unifiedTokens = Array(try TokenIterator(input: input, model: model, cache: unifiedCaches, parameters: params))
        #expect(unifiedTokens.count == baseline.count)
        #expect(unifiedCaches.compactMap { $0 as? K2V1TwoTierKVCache }.allSatisfy { $0.twoTierSteps > 0 && !$0.materializedForCaller })

        let diskCfg = K2V1Config(mode: .diskSpill, policy: K2V1TwoTierPolicy(topKRefinement: 32, sinkTokens: 4, recentProtectTokens: 16, exactThresholdTokens: 32), disk: K2V1DiskPolicy(lruSlots: 64, prefetchTopK: 16))
        let diskCaches = K2V1TwoTierKVCache.replacingFullAttention(try model.newCache(parameters: nil), config: diskCfg)
        let diskTokens = Array(try TokenIterator(input: input, model: model, cache: diskCaches, parameters: params))
        #expect(diskTokens.count == baseline.count)
        let diskInstances = diskCaches.compactMap { $0 as? K2V1TwoTierKVCache }
        #expect(diskInstances.allSatisfy { $0.twoTierSteps > 0 && $0.diskBytes > 0 && $0.ramLRUBytes > 0 })
        for instance in diskInstances { instance.close() }

        let gemma = try TinyModel.make(.gemma4KEqV)
        gemma.train(false)
        let gemmaCaches = K2V1TwoTierKVCache.replacingFullAttention(try gemma.newCache(parameters: nil), config: .defaultUnified)
        #expect(!gemmaCaches.filter { type(of: $0) == RotatingKVCache.self }.isEmpty && !gemmaCaches.compactMap { $0 as? K2V1TwoTierKVCache }.isEmpty)
        let gemmaTokens = Array(try TokenIterator(input: LMInput(tokens: MLXArray([Int32](repeating: 4, count: 40))), model: gemma, cache: gemmaCaches, parameters: params))
        #expect(gemmaTokens.count == 6)
    }

    @Test("LRU tail+merge Metal kernel matches CPU reference, handles <8-token DJ-12 inputs, and cache trim/copy preserve state")
    func lruMetalParityAndCacheTrimCopy() throws {
        let (hQ, hKV, kvLen, headDim) = (4, 2, 192, 64)
        let scale = 1.0 / Float(headDim).squareRoot()
        let keys = (MLXRandom.normal([1, hKV, kvLen, headDim]) * 0.4).asType(.float16)
        let values = (MLXRandom.normal([1, hKV, kvLen, headDim]) * 0.4).asType(.float16)
        let query = (MLXRandom.normal([1, hQ, 1, headDim]) * 0.5).asType(.float16)

        let (cache, copied) = try makeCopyAndCheckLRU(query: query, keys: keys, values: values, scale: scale)
        #expect(copied.offset == kvLen && copied.trim(12) == 12 && copied.offset == kvLen - 12 && cache.offset == kvLen)
        copied.close()
        cache.close()
    }
}

extension K2V1TwoTierAndDiskKVTests {
    private func plantedPeakKV(query: MLXArray, hQ: Int, hKV: Int, kvLen: Int, headDim: Int) -> (MLXArray, MLXArray) {
        var kArr = (MLXRandom.normal([1, hKV, kvLen, headDim]) * 0.4).asType(.float32).asArray(Float.self)
        var vArr = (MLXRandom.normal([1, hKV, kvLen, headDim]) * 0.4).asType(.float32).asArray(Float.self)
        let qArr = query.asType(.float32).asArray(Float.self)
        for kvh in 0 ..< hKV {
            let qHeadBase = (kvh * (hQ / hKV)) * headDim
            for (pIdx, pos) in [12, 277, 641, 1103].enumerated() {
                let base = (kvh * kvLen + pos) * headDim
                for d in 0 ..< headDim {
                    kArr[base + d] = qArr[qHeadBase + d] * 6.0
                    vArr[base + d] = Float((pIdx + 1) * ((d & 1) == 0 ? 1 : -1)) * 1.5
                }
            }
        }
        return (MLXArray(kArr, [1, hKV, kvLen, headDim]).asType(.float16), MLXArray(vArr, [1, hKV, kvLen, headDim]).asType(.float16))
    }

    private func makeCopyAndCheckLRU(query: MLXArray, keys: MLXArray, values: MLXArray, scale: Float) throws -> (K2V1TwoTierKVCache, K2V1TwoTierKVCache) {
        let (hQ, hKV, kvLen, headDim) = (query.dim(1), keys.dim(1), keys.dim(2), keys.dim(3))
        let diskCfg = K2V1Config(mode: .diskSpill, policy: K2V1TwoTierPolicy(topKRefinement: 16, sinkTokens: 4, recentProtectTokens: 16, exactThresholdTokens: 32), disk: K2V1DiskPolicy(lruSlots: 64, prefetchTopK: 16))
        let slot = try K2V1DiskSlot(layout: K2V1TokenRecordLayout(kvHeads: hKV, headDim: headDim), config: diskCfg)
        try slot.appendChunk(startPos: 0, q8Keys: K2V1MetalKernels.q8Quantize(keys), q8Values: K2V1MetalKernels.q8Quantize(values), commit: true)
        let comp = K2V1MetalKernels.quantizeK2V1(keys: keys, values: values)
        let opts = K2V1AttentionOptions(kvLength: kvLen, kvCapacity: kvLen, scale: scale, causal: false)
        let req = K2V1LRUAttentionRequest(queries: query, compressed: comp, lru: slot.mlxLRUBuffers(), options: opts)
        let gpuOut = K2V1MetalKernels.attendWithLRU(req).asType(.float32)
        let cpuOut = Device.withDefaultDevice(.cpu) { K2V1MetalKernels.attendWithLRU(req).asType(.float32) }
        #expect(MLX.abs(gpuOut - cpuOut).max().item(Float.self) < 1e-2)
        slot.close()

        let smallComp = K2V1MetalKernels.quantizeK2V1(keys: keys[0..., 0..., 0 ..< 3, 0...], values: values[0..., 0..., 0 ..< 3, 0...])
        let smallScores = K2V1MetalKernels.k2LookaheadScores(queries: query, compressed: smallComp, options: K2V1AttentionOptions(kvLength: 3, kvCapacity: 3, scale: scale, causal: false))
        #expect(smallScores.shape == [hQ, 3] && MLX.isNaN(smallScores).any().item(Bool.self) == false)

        let cache = K2V1TwoTierKVCache(config: diskCfg)
        _ = cache.updateAndAttend(queries: query, keys: keys, values: values, scale: scale, mask: .none)
        #expect(cache.offset == kvLen)
        return (cache, try #require(cache.copy() as? K2V1TwoTierKVCache))
    }
}
