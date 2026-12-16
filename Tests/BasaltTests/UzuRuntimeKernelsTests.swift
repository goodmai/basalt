import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing

@Suite("Uzu runtime Metal kernels, speculator adapters, lazy grammar, and cold-pool telemetry (#1466)", .serialized)
struct UzuRuntimeKernelsTests {
    @Test("Unified sampling matches PhiloxGumbelSampler and CPU filters on TinyModel.qwen3 and TinyModel.qwen4 (#228)")
    func unifiedSamplingParityOnTinyModels() throws {
        for family in [TinyModel.Family.qwen3, .qwen4] {
            let model = try TinyModel.make(family)
            model.train(false)
            let cache = try model.newCache(parameters: nil)
            let prompt = MLXArray([Int32(1), Int32(7), Int32(19), Int32(42)]).reshaped(1, 4)
            let logits = model(prompt, cache: cache)[0..., -1, 0...]
            eval(logits)

            let greedyCfg = UzuUnifiedSamplingConfig(temperature: 0.0, requestSeed: 99, domain: .target)
            let greedyGPU = try UzuUnifiedSamplingKernel.sample(logits: logits, config: greedyCfg, useMetal: true)
            let greedyRef = ArgMaxSampler().sample(logits: logits)
            eval(greedyGPU, greedyRef)
            #expect(greedyGPU.item(Int.self) == greedyRef.item(Int.self))

            let sampler = PhiloxGumbelSampler(requestSeed: 12345, temperature: 0.85, topP: 0.9, topK: 16, minP: 0.02)
            let sampledViaSampler = try sampler.sampleUnified(logits: logits, position: 3, useMetal: true)
            let sampledCPU = try sampler.sampleUnified(logits: logits, position: 3, useMetal: false)
            eval(sampledViaSampler, sampledCPU)
            #expect(sampledViaSampler.item(Int.self) == sampledCPU.item(Int.self))
        }
    }

    @Test("Unified sampling enforces bitmask constraints across stochastic and greedy modes")
    func unifiedSamplingBitmaskParity() throws {
        let logits = MLXRandom.normal([3, 128], key: MLXRandom.key(146601)).asType(.bfloat16)
        let allowedTokens = [5, 17, 63, 99]
        var maskWords = [UInt32](repeating: 0, count: 3 * 4)
        for row in 0 ..< 3 {
            for tok in allowedTokens {
                maskWords[row * 4 + (tok >> 5)] |= 1 << UInt32(tok & 31)
            }
        }
        let bitmask = MLXArray(maskWords, [3, 4])
        let cfg = UzuUnifiedSamplingConfig(temperature: 0.75, topK: 3, topP: 0.92, minP: 0.01, requestSeed: 777)
        let inputs = UzuUnifiedSamplingInputs(bitmask: bitmask)
        let gpuOut = try UzuUnifiedSamplingKernel.sample(logits: logits, config: cfg, inputs: inputs, useMetal: true)
        let cpuOut = try UzuUnifiedSamplingKernel.sample(logits: logits, config: cfg, inputs: inputs, useMetal: false)
        eval(gpuOut, cpuOut)
        let gpuIDs = gpuOut.asArray(Int32.self)
        #expect(gpuIDs == cpuOut.asArray(Int32.self))
        for tok in gpuIDs {
            #expect(allowedTokens.contains(Int(tok)))
        }

        var noisyHost = logits.asType(.float32).asArray(Float.self)
        noisyHost[0] = .nan
        noisyHost[1] = .infinity
        let noisyLogits = MLXArray(noisyHost, [3, 128]).asType(.bfloat16)
        let noisyGPU = try UzuUnifiedSamplingKernel.sample(logits: noisyLogits, config: cfg, inputs: inputs, useMetal: true)
        let noisyCPU = try UzuUnifiedSamplingKernel.sample(logits: noisyLogits, config: cfg, inputs: inputs, useMetal: false)
        eval(noisyGPU, noisyCPU)
        #expect(noisyGPU.asArray(Int32.self) == noisyCPU.asArray(Int32.self))
    }

    @Test("RadixTopKSmall matches reference top-k across sorted, unsorted, dtypes, and large multi-slice vocabularies")
    func radixTopKSmallParity() throws {
        let model = try TinyModel.make(.qwen3)
        model.train(false)
        let cache = try model.newCache(parameters: nil)
        let logits = model(MLXArray([Int32(2), Int32(9), Int32(14)]).reshaped(1, 3), cache: cache)[0..., -1, 0...]
        for k in [1, 7, 32, 64] {
            let gpu = try UzuRadixTopKSmallKernel.topK(logits, k: k, sorted: true, useMetal: true)
            let ref = UzuRadixTopKSmallKernel.referenceTopK(logits, k: k, sorted: true)
            eval(gpu.indices, gpu.values, ref.indices, ref.values)
            #expect(gpu.indices.asArray(Int32.self) == ref.indices.asArray(Int32.self))
            let diff = abs(gpu.values.asType(.float32) - ref.values.asType(.float32)).max().item(Float.self)
            #expect(diff < 1e-4)
        }

        let large = MLXRandom.normal([2, 4096], key: MLXRandom.key(146602)).asType(.bfloat16)
        let largeGPU = try UzuRadixTopKSmallKernel.topK(large, k: 128, sorted: true, useMetal: true)
        let largeRef = UzuRadixTopKSmallKernel.referenceTopK(large, k: 128, sorted: true)
        eval(largeGPU.indices, largeGPU.values, largeRef.indices, largeRef.values)
        #expect(largeGPU.indices.asArray(Int32.self) == largeRef.indices.asArray(Int32.self))

        let maxKInput = MLXRandom.normal([1, 1024], key: MLXRandom.key(146603)).asType(.float16)
        let maxKOut = try UzuRadixTopKSmallKernel.topK(maxKInput, k: 512, sorted: false, useMetal: true)
        let maxKRef = UzuRadixTopKSmallKernel.referenceTopK(maxKInput, k: 512, sorted: false)
        eval(maxKOut.indices, maxKRef.indices)
        #expect(Set(maxKOut.indices.asArray(Int32.self)) == Set(maxKRef.indices.asArray(Int32.self)))
    }

    @Test("GPU context ring wraps circularly and applies flat and trie repetition penalties identically to CPU")
    func gpuContextRingAndPenaltyParity() {
        var gpuRing = UzuGPUContextRingState(capacity: 6)
        var cpuRing = UzuGPUContextRingState(capacity: 6)
        gpuRing.append(MLXArray([UInt32(10), 20, 30, 40]), useMetal: true)
        cpuRing.append(MLXArray([UInt32(10), 20, 30, 40]), useMetal: false)
        gpuRing.append(MLXArray([UInt32(50), 60, 70, 80]), useMetal: true)
        cpuRing.append(MLXArray([UInt32(50), 60, 70, 80]), useMetal: false)
        #expect(gpuRing.snapshotTokens() == [30, 40, 50, 60, 70, 80])
        #expect(gpuRing.snapshotTokens() == cpuRing.snapshotTokens())

        let logits = MLXRandom.normal([3, 128], key: MLXRandom.key(146604)).asType(.bfloat16)
        let treeTokens = MLXArray([UInt32(5), 11, 22])
        let trie = UzuTrieWindowContext(
            parents: MLXArray([Int32(-1), 0, 0]),
            heights: MLXArray([UInt32(0), 1, 1])
        )
        let req = UzuRepetitionWindowRequest(
            ring: gpuRing.packedRing,
            capacity: 6,
            tokenIDs: treeTokens,
            repetitionPenalty: 1.3,
            samplingStart: 0,
            trie: trie
        )
        let gpuOut = UzuGPUContextRingKernel.applyRepetitionPenalty(logits: logits, request: req, useMetal: true)
        let cpuOut = UzuGPUContextRingKernel.applyRepetitionPenalty(logits: logits, request: req, useMetal: false)
        eval(gpuOut, cpuOut)
        let diff = abs(gpuOut.asType(.float32) - cpuOut.asType(.float32)).max().item(Float.self)
        #expect(diff < 1e-3)

        var partialReq = UzuRepetitionWindowRequest(
            ring: gpuRing.packedRing, capacity: 6, tokenIDs: treeTokens,
            repetitionPenalty: 1.3, samplingStart: 0
        )
        partialReq.samplingLength = 1
        let partialGPU = UzuGPUContextRingKernel.applyRepetitionPenalty(logits: logits, request: partialReq, useMetal: true)
        let partialCPU = UzuGPUContextRingKernel.applyRepetitionPenalty(logits: logits, request: partialReq, useMetal: false)
        eval(partialGPU, partialCPU)
        #expect(abs(partialGPU.asType(.float32) - partialCPU.asType(.float32)).max().item(Float.self) < 1e-3)
    }

    @Test("Split-K small-batch quantized GEMM matches stock quantizedMM and fused epilogue for M=2..32")
    func splitKGemmParityAndEpilogue() throws {
        let model = try TinyModel.make(.qwen3)
        model.train(false)
        let params = Dictionary(model.parameters().flattened(), uniquingKeysWith: { first, _ in first })
        let embedW = try #require(params["model.embed_tokens.weight"])
        let k = max(64, ((embedW.dim(1) + 63) / 64) * 64)
        let n = 128
        let rawW = (MLXRandom.normal([n, k], key: MLXRandom.key(146605)) * Float(0.08)).asType(.bfloat16)
        let (wq4, sc4, bi4) = quantized(rawW, groupSize: 64, bits: 4)
        let (wq8, sc8, bi8) = quantized(rawW, groupSize: 32, bits: 8)
        let q4 = AffineQuantizedWeights(weight: wq4, scales: sc4, biases: bi4, groupSize: 64, bits: 4)
        let q8 = AffineQuantizedWeights(weight: wq8, scales: sc8, biases: bi8, groupSize: 32, bits: 8)
        let q8Biased = AffineQuantizedWeights(
            weight: wq8, scales: sc8, biases: bi8,
            bias: (MLXRandom.normal([n], key: MLXRandom.key(146619)) * Float(0.2)).asType(.bfloat16),
            groupSize: 32, bits: 8
        )
        let bias = (MLXRandom.normal([n], key: MLXRandom.key(146606)) * Float(0.05)).asType(.float32)
        let rht = MLXArray((0 ..< n).map { ($0 & 1) == 0 ? Int32(1) : Int32(-1) })
        let epilogue = UzuSplitKGemmEpilogue(scale: 0.5, bias: bias, softCap: 15.0, rhtFactors: rht)

        for m in [2, 7, 16, 29] {
            let x = MLXRandom.normal([m, k], key: MLXRandom.key(UInt64(146610 + m))).asType(.bfloat16)
            let packed = UzuPackedActivationLayout.pack(x, groupSize: 64)
            #expect(packed.groupSums.shape == [m, k / 64])
            let got4 = UzuSplitKGemmKernel.matmul(x, weights: q4, splitK: 2, epilogue: epilogue, useMetal: true)
            let ref4 = UzuSplitKGemmKernel.referenceMatmul(x, weights: q4, epilogue: epilogue)
            let got8 = UzuSplitKGemmKernel.matmul(x, weights: q8Biased, splitK: 4, epilogue: epilogue, useMetal: true)
            let ref8 = UzuSplitKGemmKernel.referenceMatmul(x, weights: q8Biased, epilogue: epilogue)
            eval(got4, ref4, got8, ref8)
            #expect(abs(got4.asType(.float32) - ref4.asType(.float32)).max().item(Float.self) < 3e-2)
            #expect(abs(got8.asType(.float32) - ref8.asType(.float32)).max().item(Float.self) < 3e-2)
            _ = q8
        }
    }

    @Test("MXU tiled GEMV weight packing round-trip and fused epilogue match stock quantized matmul")
    func mxuTiledGemvParity() throws {
        let k = 128
        let n = 64
        let rawW = (MLXRandom.normal([n, k], key: MLXRandom.key(146607)) * Float(0.08)).asType(.bfloat16)
        let (wq, sc, bi) = quantized(rawW, groupSize: 32, bits: 4)
        let affine = AffineQuantizedWeights(weight: wq, scales: sc, biases: bi, groupSize: 32, bits: 4)
        let tiled = try UzuMXUTiledLayout.pack(weights: affine, inFeatures: k, useMetal: true)
        let unpacked = UzuMXUTiledLayout.unpackToRowMajor(tiled)
        eval(wq, unpacked)
        #expect(wq.asArray(UInt32.self) == unpacked.asArray(UInt32.self))

        let bias = (MLXRandom.normal([n], key: MLXRandom.key(146608)) * Float(0.05)).asType(.float32)
        let rht = MLXArray((0 ..< n).map { ($0 % 3) == 0 ? Int32(-1) : Int32(1) })
        let epilogue = UzuSplitKGemmEpilogue(scale: 0.75, bias: bias, softCap: 20.0, rhtFactors: rht)
        let x = MLXRandom.normal([2, k], key: MLXRandom.key(146609)).asType(.bfloat16)
        let got = UzuMXUTiledGemvKernel.gemv(x, weights: tiled, epilogue: epilogue, useMetal: true)
        let ref = UzuSplitKGemmKernel.referenceMatmul(x, weights: affine, epilogue: epilogue)
        eval(got, ref)
        #expect(abs(got.asType(.float32) - ref.asType(.float32)).max().item(Float.self) < 3e-2)
    }
}

@Suite("Uzu memory, Int8 KV, speculator adapters, lazy grammar, and telemetry (#1466)", .serialized)
struct UzuRuntimeSubsystemsTests {
    @Test("Sparse heap allocator coalesces pages and reuses transient aliased heap offsets")
    func sparseHeapAllocatorAndDiskEmbedding() async throws {
        var core = UzuSparseHeapCore(pageSize: .kb64, pagesPerHeap: 4, transientHeapBytes: 4096)
        let buf1 = core.registerSparseBuffer(capacityBytes: 200_000)
        _ = core.planMapPages(bufferID: buf1, targetBytes: 130_000)
        #expect(core.mappedPages == 2)
        #expect(core.releaseSparseBuffer(id: buf1) == 2)
        #expect(core.mappedPages == 0)

        let rawT1 = core.allocateTransient(byteCount: 1024, alignment: 256)
        let rawT2 = core.allocateTransient(byteCount: 1024, alignment: 256)
        let t1 = try #require(rawT1)
        let t2 = try #require(rawT2)
        #expect(t1.range.upperBound <= t2.range.lowerBound)
        core.freeTransient(id: t1.id)
        let rawT3 = core.allocateTransient(byteCount: 512, alignment: 256)
        let t3 = try #require(rawT3)
        #expect(t3.range.lowerBound == 0)

        let allocator = UzuSparseHeapAllocator(pageSize: .kb64, pagesPerHeap: 4, transientHeapBytes: 65_536)
        let handle = await allocator.createSparseBuffer(capacityBytes: 131_072)
        let mapped = try await allocator.mapSparseBuffer(id: handle.id, upToBytes: 65_536)
        #expect(mapped.mappedBytes == 65_536 && mapped.virtualCapacityBytes == 131_072)
        let transient = try await allocator.allocateTransientBuffer(byteCount: 2048, alignment: 256)
        #expect(transient.sizeBytes == 2048)
        await allocator.releaseTransientBuffer(id: transient.id)
        await allocator.releaseSparseBuffer(id: handle.id)
        let stats = await allocator.currentStats()
        #expect(stats.activeSparseBuffers == 0)
        #expect(stats.activeTransientBuffers == 0)

        let ahead = UzuDiskEmbeddingDeltaPlan(requestedRowIDs: [1, 3, 5])
        #expect(ahead.deltaRowIDs == [1, 3, 5])
        let followup = UzuDiskEmbeddingDeltaPlan(requestedRowIDs: [3, 5, 7, 7], aheadPrefetched: ahead.prefetchedRowIDs)
        #expect(followup.deltaRowIDs == [7])
    }

    @Test("Disk embedding table streams rows from safetensors with ahead-prefetch deduplication")
    func diskEmbeddingTableSafetensorsLookup() async throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "uzu-disk-emb-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let shardURL = dir.appending(path: "model.safetensors")
        let tableWeight = MLXRandom.normal([8, 32], key: MLXRandom.key(146620)).asType(.bfloat16)
        let (wq, sc, bi) = quantized(tableWeight, groupSize: 32, bits: 4)
        try MLX.save(arrays: [
            "embed_tokens_per_layer.weight": wq,
            "embed_tokens_per_layer.scales": sc,
            "embed_tokens_per_layer.biases": try #require(bi),
        ], url: shardURL)

        let cfg = NGramRowStoreConfig(
            tablePrefix: "embed_tokens_per_layer",
            quantization: .affine4g32,
            maxCacheBytes: ByteCount(1 << 20),
            bypassOSPageCache: false
        )
        let table = try DiskEmbeddingLoader.openUzuTable(shards: [shardURL], config: cfg)
        let ahead = try await table.startLookup(rowIDs: [1, 4])
        #expect(ahead.deltaPrefetchCount == 2)
        let pending = try await table.startLookup(rowIDs: [4, 2, 1], ahead: ahead)
        #expect(pending.deltaPrefetchCount == 1)
        #expect(pending.reusedPrefetchCount == 2)
        let loaded = try await table.finishLookup(pending).toMLXArray()
        let expected = dequantized(wq, scales: sc, biases: bi, groupSize: 32, bits: 4).take(MLXArray([Int32(4), 2, 1]), axis: 0)
        eval(loaded, expected)
        #expect(abs(loaded.asType(.float32) - expected.asType(.float32)).max().item(Float.self) < 1e-3)
        await table.close()
    }

    @Test("Int8 KV quantization, draft block preparation, and ancestor attention match reference on TinyModel dims (#228)")
    func int8KVAndAncestorAttentionParity() throws {
        for headDim in [16, 32] {
            let prefixLen = 4
            let nodeCount = 3
            let numHeads = 4
            let kvHeads = 2
            let q = MLXRandom.normal([nodeCount, numHeads, headDim], key: MLXRandom.key(146630)).asType(.bfloat16)
            let pKRaw = MLXRandom.normal([prefixLen, kvHeads, headDim], key: MLXRandom.key(146631)).asType(.bfloat16)
            let pVRaw = MLXRandom.normal([prefixLen, kvHeads, headDim], key: MLXRandom.key(146632)).asType(.bfloat16)
            let nKRaw = MLXRandom.normal([nodeCount, kvHeads, headDim], key: MLXRandom.key(146633)).asType(.bfloat16)
            let nVRaw = MLXRandom.normal([nodeCount, kvHeads, headDim], key: MLXRandom.key(146634)).asType(.bfloat16)

            let pK = UzuInt8KVAttentionKernel.quantizeRow(pKRaw, offset128: false, scaleDType: .float32, useMetal: true)
            let pKRef = UzuInt8KVAttentionKernel.quantizeRow(pKRaw, offset128: false, scaleDType: .float32, useMetal: false)
            eval(pK.codes, pKRef.codes, pK.scales, pKRef.scales)
            #expect(pK.codes.asArray(Int8.self) == pKRef.codes.asArray(Int8.self))

            let pV = UzuInt8KVAttentionKernel.quantizeRow(pVRaw, offset128: true, scaleDType: .float32, useMetal: true)
            let nK = UzuInt8KVAttentionKernel.quantizeRow(nKRaw, offset128: false, scaleDType: .float32, useMetal: true)
            let nV = UzuInt8KVAttentionKernel.quantizeRow(nVRaw, offset128: true, scaleDType: .float32, useMetal: true)
            let ancIdx = MLXArray([UInt32(0), 0, 0, 0, 1, 0, 0, 2, 0], [nodeCount, 3])
            let ancCnt = MLXArray([UInt32(1), 2, 2])
            let inputs = UzuInt8KVTreeInputs(
                prefixK: pK, prefixV: pV, nodeK: nK, nodeV: nV,
                ancestorIndices: ancIdx, ancestorCounts: ancCnt
            )
            let scale = 1.0 / Float(Foundation.sqrt(Double(headDim)))
            let gpuAttn = UzuInt8KVAttentionKernel.ancestorAttention(queries: q, inputs: inputs, scale: scale, useMetal: true)
            let cpuAttn = UzuInt8KVAttentionKernel.ancestorAttention(queries: q, inputs: inputs, scale: scale, useMetal: false)
            eval(gpuAttn, cpuAttn)
            #expect(abs(gpuAttn.asType(.float32) - cpuAttn.asType(.float32)).max().item(Float.self) < 2e-2)
        }

        let trie = UzuTrieWindowContext(
            parents: MLXArray([Int32(-1), 0, 0, 1]),
            heights: MLXArray([UInt32(0), 1, 1, 2])
        )
        let blocksGPU = UzuInt8KVAttentionKernel.prepareDraftBlocks(nodeCount: 4, prefixTokens: 5, compressionRatio: 3, trie: trie, useMetal: true)
        let blocksCPU = UzuInt8KVAttentionKernel.prepareDraftBlocks(nodeCount: 4, prefixTokens: 5, compressionRatio: 3, trie: trie, useMetal: false)
        eval(blocksGPU, blocksCPU)
        #expect(blocksGPU.asArray(Int32.self) == blocksCPU.asArray(Int32.self))
        #expect(blocksGPU[3, 0...].asArray(Int32.self) == [5, 6, 8])
    }
}

@Suite("Uzu speculator adapters, lazy grammar engagement, and cold-pool telemetry (#1466)", .serialized)
struct UzuSpeculatorAndTelemetryTests {
    @Test("ConfidenceHead, Weaver linearize_tree, and DFlare/DSpark adapters match config schemas and CPU parity")
    func treeSpeculatorAdaptersAndLinearizeParity() throws {
        let dflareJSON = """
            {"model_dim":64,"hidden_dim":128,"block_size":4,"target_layer_ids":[1,3],"num_target_layers":2,"vocab_size":256,"rms_norm_eps":1e-5}
            """
        let dsparkJSON = """
            {"model_dim":64,"vocab_size":256,"num_context_taps":2,"markov_rank":16,"markov_head_type":"rnn_hidden","logit_soft_cap":12.0,"rms_norm_eps":1e-5}
            """
        let dflareCfg = try JSONDecoder().decode(UzuDFlareDraftConfig.self, from: Data(dflareJSON.utf8))
        let dsparkCfg = try JSONDecoder().decode(UzuDSparkConfig.self, from: Data(dsparkJSON.utf8))

        let dflare = UzuDFlareDraftAdapter(config: dflareCfg, targetHiddenDim: 64)
        let taps = [
            MLXRandom.normal([1, 4, 64], key: MLXRandom.key(146640)),
            MLXRandom.normal([1, 4, 64], key: MLXRandom.key(146641)),
        ]
        let draftEmb = MLXRandom.normal([1, 4, 64], key: MLXRandom.key(146642))
        let dflareLogits = dflare.draftLogits(targetHiddenTaps: taps, draftTokenEmbeddings: draftEmb)
        eval(dflareLogits)
        #expect(dflareLogits.shape == [1, 4, 256])

        let dspark = UzuDSparkMarkovAdapter(config: dsparkCfg)
        let (dsparkLogits, nextState) = dspark.step(contextTaps: taps, previousRNNState: nil)
        eval(dsparkLogits, nextState)
        #expect(dsparkLogits.shape == [1, 4, 256])
        #expect(abs(dsparkLogits).max().item(Float.self) <= 12.001)

        let confHead = UzuConfidenceHead.makeRandom(config: UzuConfidenceHeadConfig())
        let candLogits = MLXRandom.normal([2, 8], key: MLXRandom.key(146643))
        let candIDs = MLXArray([UInt32](0 ..< 16), [2, 8])
        let poolFeats = confHead.poolFeatures(candidateLogits: candLogits, candidateIDs: candIDs, depthSeeds: [11, 22], noiseScale: 0.8)
        let edgeScores = confHead.scoreEdges(poolFeatures: poolFeats)
        eval(edgeScores)
        #expect(edgeScores.shape == [2, 8])
        #expect(edgeScores.max().item(Float.self) <= 0.0)

        let slots = [
            UzuWeaverSlot(tokenID: 100, parentSlot: -1, depth: 0, edgeLogprob: 0.0),
            UzuWeaverSlot(tokenID: 101, parentSlot: 0, depth: 1, edgeLogprob: -0.2),
            UzuWeaverSlot(tokenID: 102, parentSlot: 0, depth: 1, edgeLogprob: -0.9),
            UzuWeaverSlot(tokenID: 103, parentSlot: 1, depth: 2, edgeLogprob: -0.3),
            UzuWeaverSlot(tokenID: 104, parentSlot: 1, depth: 2, edgeLogprob: -1.4),
        ]
        let gpuNodes = try UzuWeaverTreeLinearizer.linearize(slots: slots, budget: 4, rootPosition: 10, prngSeed: 42, useMetal: true)
        let cpuNodes = try UzuWeaverTreeLinearizer.linearize(slots: slots, budget: 4, rootPosition: 10, prngSeed: 42, useMetal: false)
        #expect(gpuNodes == cpuNodes)
        let topology = try UzuWeaverTreeLinearizer.compileTopology(from: gpuNodes)
        #expect(topology.nodeCount == 4)
        #expect(topology.tokens.first == 100)
    }

    @Test("Lazy grammar engagement skips bitmasks during reasoning and tracks exact trigger overlap and rollbacks")
    func lazyGrammarEngagementStateMachine() {
        var driver = UzuLazyGrammarDriver(triggerSequence: [10, 10, 20])
        #expect(!driver.shouldApplyBitmask)
        #expect(!driver.step { true })
        #expect(driver.commitToken(10) == false)
        #expect(driver.commitToken(10) == false)
        #expect(driver.commitToken(10) == false)
        #expect(driver.state.matchedPrefixLength == 2)
        #expect(!driver.shouldApplyBitmask)
        #expect(driver.commitToken(20) == false)
        #expect(driver.shouldApplyBitmask)
        #expect(driver.step { true })
        #expect(driver.commitToken(55) == true)
        #expect(driver.commitToken(56) == true)

        let rolledGrammar = driver.rollback(tokens: 3)
        #expect(rolledGrammar == 2)
        #expect(!driver.shouldApplyBitmask)
        #expect(driver.metrics.unconstrainedSteps == 1)
        #expect(driver.metrics.constrainedSteps == 1)
        #expect(driver.metrics.rolledBackGrammarTokens == 2)

        var always = UzuLazyGrammarDriver(triggerSequence: nil)
        #expect(always.shouldApplyBitmask)
        #expect(always.rollback(tokens: 4) == 4)
    }

    @Test("Cold-pool LLC sizing, GPU timestamp recorder, energy accounting, and backward-compatible SLO encoding")
    func coldPoolAndHardwareEnergyTelemetry() async throws {
        var pool = UzuColdPool(bytesPerCopy: 64 * 1024 * 1024) {
            MLXArray.zeros([1024], type: Float.self)
        }
        #expect(pool.plan.copyCount == 4)
        #expect(pool.plan.asColdL2Plan.defeatsL2Cache)
        _ = pool.next()
        #expect(pool.allocatedCount == 4)

        let recorder = UzuGPUTimestampRecorder()
        await recorder.recordSpan(name: "prefill", startSeconds: 1.0, endSeconds: 1.05)
        await recorder.recordSpan(name: "decode", startSeconds: 1.05, endSeconds: 1.25)
        let gpuTotal = await recorder.totalGPUSeconds()
        #expect(abs(gpuTotal - 0.25) < 1e-9)

        let summary = UzuEnergyRunSummary(
            gpuActiveSeconds: gpuTotal,
            prefillTokens: 100,
            decodeTokens: 50,
            startJoules: 10.0,
            endJoules: 15.0
        )
        #expect(summary.totalJoules == 5.0)
        #expect(abs((summary.meanWatts ?? 0) - 20.0) < 1e-9)
        #expect(abs((summary.outputJoulesPerToken ?? 0) - 0.1) < 1e-9)

        var reducer = ServingSLOReducer()
        let record = ServingSLORecord(prefillTokens: 100, prefillSeconds: 0.05, decodeTokens: 50, decodeSeconds: 0.20)
            .withUzuHardwareRun(summary)
        reducer.record(record)
        let snap = reducer.snapshot(peakBandwidthGBps: 273.0)
        let encoded = try JSONEncoder().encode(snap)
        let decoded = try JSONDecoder().decode(ServingSLOSnapshot.self, from: encoded)
        #expect(decoded == snap)
        let prom = TelemetryExport.renderServingSLO(snap)
        #expect(prom.contains("basalt_gpu_energy_joules 5"))

        let legacyJSON = #"{"sample_count":1,"regime":"idle"}"#
        let legacyDecoded = try JSONDecoder().decode(ServingSLOSnapshot.self, from: Data(legacyJSON.utf8))
        #expect(legacyDecoded.hardwareTelemetry == nil)
    }
}
