import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Synchronization
import Testing
@testable import BasaltCore
@testable import BasaltInference

private func makeDeterministicTensor(shape: [Int], seedOffset: Int) -> MLXArray {
    let count = shape.reduce(1, *)
    let values: [Float] = (0 ..< count).map { idx in
        let phase = Float((idx + seedOffset * 17) % 97) - 48.0
        return sinf(phase * 0.13) * 0.75 + cosf(Float(idx) * 0.07) * 0.25
    }
    return MLXArray(values).reshaped(shape)
}

private func maxAbsDiff(_ a: MLXArray, _ b: MLXArray) -> Float {
    let diff = abs(a.asType(.float32) - b.asType(.float32)).max()
    eval(diff)
    return diff.item(Float.self)
}

@Suite("Wave E3 #1334 Part B: Affine4/8 TensorOps KV Cache, Sinks, kv_roll & Batch-Join", .serialized)
struct KVDFlashBoundary1334BAffineKVTests {
    @Test("Affine4 and Affine8 TensorOps decode and multi-query verification up to 24 rows match dequantized stock SDPA with sinks",
          arguments: [
            (AffineKVBits.affine4, 1),
            (AffineKVBits.affine4, 8),
            (AffineKVBits.affine4, 24),
            (AffineKVBits.affine8, 1),
            (AffineKVBits.affine8, 8),
            (AffineKVBits.affine8, 24),
          ])
    func affineMetalAttendMatchesReference(bits: AffineKVBits, queryRows: Int) {
        let headDim = 64
        let qHeads = 4
        let kvHeads = 2
        let sinkLen = 4
        let quantLen = 32
        let tailLen = max(queryRows, 4)

        let sinkK = makeDeterministicTensor(shape: [1, kvHeads, sinkLen, headDim], seedOffset: 1)
        let sinkV = makeDeterministicTensor(shape: [1, kvHeads, sinkLen, headDim], seedOffset: 2)
        let bodyK = makeDeterministicTensor(shape: [1, kvHeads, quantLen, headDim], seedOffset: 3)
        let bodyV = makeDeterministicTensor(shape: [1, kvHeads, quantLen, headDim], seedOffset: 4)
        let tailK = makeDeterministicTensor(shape: [1, kvHeads, tailLen, headDim], seedOffset: 5)
        let tailV = makeDeterministicTensor(shape: [1, kvHeads, tailLen, headDim], seedOffset: 6)
        let q = makeDeterministicTensor(shape: [1, qHeads, queryRows, headDim], seedOffset: 7)

        let qk = AffineTensorOpsKVMetal.quantize(bodyK, bits: bits, groupSize: 64)
        let qv = AffineTensorOpsKVMetal.quantize(bodyV, bits: bits, groupSize: 64)
        var inputs = AffineTensorOpsKVMetal.AttendInputs(
            queries: q,
            quantKeys: qk,
            quantValues: qv,
            scale: 1.0 / Float(headDim).squareRoot(),
            causal: queryRows > 1
        )
        inputs.sinkKeys = sinkK
        inputs.sinkValues = sinkV
        inputs.tailKeys = tailK
        inputs.tailValues = tailV

        let actual = AffineTensorOpsKVMetal.attend(inputs)
        let expected = AffineTensorOpsKVMetal.referenceAttend(inputs)
        eval(actual, expected)

        #expect(actual.shape == expected.shape)
        #expect(maxAbsDiff(actual, expected) < 1e-3)
    }

    @Test("AffineTensorOpsKVCache automatically skips recurrent and SWA layers while replacing full-attention layers")
    func skipsRecurrentAndSWALayers() throws {
        let hybridModel = try TinyModel.make(.qwen35)
        let hybridCaches = AffineTensorOpsKVCache.replacingFullAttention(
            try hybridModel.newCache(parameters: nil),
            config: .affine4Default
        )
        #expect(hybridCaches.contains { $0 is AffineTensorOpsKVCache })
        #expect(hybridCaches.contains { $0 is ArraysCache })

        let swaModel = try TinyModel.make(.gemma3)
        let swaCaches = AffineTensorOpsKVCache.replacingFullAttention(
            try swaModel.newCache(parameters: nil),
            config: .affine8Default
        )
        #expect(swaCaches.contains { $0 is AffineTensorOpsKVCache })
        #expect(swaCaches.contains { type(of: $0) == RotatingKVCache.self })
    }

    @Test("AffineTensorOpsKVCache supports kvRoll preserving attention sinks, speculative trim, and BatchQuantizedKVCache join")
    func kvRollTrimAndBatchJoin() {
        let config = AffineTensorOpsKVConfig(bits: .affine4, groupSize: 32, sinkTokens: 4, quantizeChunkSize: 8)
        let cacheA = AffineTensorOpsKVCache(config: config)
        let cacheB = AffineTensorOpsKVCache(config: config)
        let kA = makeDeterministicTensor(shape: [1, 2, 24, 32], seedOffset: 11)
        let vA = makeDeterministicTensor(shape: [1, 2, 24, 32], seedOffset: 12)
        let kB = makeDeterministicTensor(shape: [1, 2, 20, 32], seedOffset: 13)
        let vB = makeDeterministicTensor(shape: [1, 2, 20, 32], seedOffset: 14)

        _ = cacheA.update(keys: kA, values: vA)
        _ = cacheB.update(keys: kB, values: vB)
        #expect(cacheA.sinkCount == 4)
        #expect(cacheA.quantizedCount == 16)
        #expect(cacheA.tailCount == 4)

        let trimmed = cacheA.trim(2)
        #expect(trimmed == 2)
        #expect(cacheA.offset == 22)

        let rolled = cacheA.kvRoll(keepPrefix: 4, dropCount: 6)
        #expect(rolled == 6)
        #expect(cacheA.sinkCount == 4)
        #expect(cacheA.storedCount == 16)
        #expect(cacheA.offset == 22)

        let batched = BatchQuantizedKVCache(groupSize: 32, bits: 4, mode: .affine)
        batched.append([cacheA as any KVCache, cacheB as any KVCache])
        #expect(batched.offset == 20)
        #expect(batched.leftPadding == [4, 0])
    }
}

@Suite("Wave E3 #1334 Part B: VisionFeatureCache, BoundarySnapshotStore, Adapter-SHA & Programmatic KV Pin/Evict", .serialized)
struct KVDFlashBoundary1334BCacheBoundaryTests {
    @Test("VisionFeatureCache reuses content-hashed image embeddings, evicts LRU, and enforces X-Cache-Store: off")
    func visionFeatureCacheHitEvictionAndNoStore() async throws {
        let imgA = Data("image-bytes-alpha".utf8)
        let imgB = Data("image-bytes-beta".utf8)
        let keyA = VisionFeatureCacheKey(imageData: imgA, modelFingerprint: "model-v1", imageTokenBudget: 256)
        let keyB = VisionFeatureCacheKey(imageData: imgB, modelFingerprint: "model-v1", imageTokenBudget: 256)
        let entryA = VisionFeatureEntry(features: makeDeterministicTensor(shape: [1, 16, 32], seedOffset: 21), gridShape: [4, 4])
        let entryB = VisionFeatureEntry(features: makeDeterministicTensor(shape: [1, 16, 32], seedOffset: 22), gridShape: [4, 4])

        let cache = VisionFeatureCache(byteBudget: entryA.byteCount)
        let noStore = CacheStorePolicy.fromHeader("off")
        #expect(!noStore.allowStore)

        let blocked = await cache.store(entryA, for: keyA, policy: noStore)
        #expect(!blocked)
        #expect(await cache.lookup(keyA) == nil)
        #expect(await cache.stats().skippedNoStore == 1)

        let encodeCalls = Synchronization::Atomic<Int>(0)
        let first = try await cache.getOrEncode(key: keyA, policy: .allow) {
            encodeCalls.wrappingAdd(1, ordering: .relaxed)
            return entryA
        }
        #expect(!first.hit)
        #expect(encodeCalls.load(ordering: .relaxed) == 1)

        let second = try await cache.getOrEncode(key: keyA, policy: .allow) {
            encodeCalls.wrappingAdd(1, ordering: .relaxed)
            return entryA
        }
        #expect(second.hit)
        #expect(encodeCalls.load(ordering: .relaxed) == 1)
        #expect(maxAbsDiff(second.entry.features[.ellipsis], entryA.features[.ellipsis]) == 0)

        let storedB = await cache.store(entryB, for: keyB, policy: .allow)
        #expect(storedB)
        #expect(await cache.lookup(keyA) == nil)
        #expect(await cache.stats().evictions == 1)
    }

    @Test("BoundarySnapshotStore captures hybrid SSM/GDN block-boundary + Delta-KV snapshots, rolls back identically, and honors X-Cache-Store: off")
    func boundarySnapshotHybridParityDeltaAndNoStore() throws {
        let model = try TinyModel.make(.qwen35)
        let prefix1 = [3, 9, 17, 24, 31, 42, 55, 63]
        let prefix2 = prefix1 + [71, 82, 93, 104, 115, 126, 137, 148]
        let suffix = [159, 170, 181]

        let store = BoundarySnapshotStore(policy: BoundarySnapshotPolicy(blockSize: 8, byteBudget: ByteCount(64 * 1024 * 1024), enableDeltaKV: true))
        let warmCache = try model.newCache(parameters: nil)
        _ = model(LMInput.Text(tokens: MLXArray(prefix1.map(Int32.init))[.newAxis, 0...]), cache: warmCache, state: nil)
        eval(warmCache.flatMap { $0.innerState() })

        let denied = store.capture(namespace: "ns", adapterSHA: "sha-a", tokens: prefix1, cache: warmCache, overridePolicy: .noStore)
        #expect(denied == nil)
        #expect(store.stats.snapshotCount == 0)
        #expect(store.stats.skippedNoStore == 1)

        let key1 = try #require(store.capture(namespace: "ns", adapterSHA: "sha-a", tokens: prefix1, cache: warmCache))
        let midTokens = Array(prefix2.dropFirst(prefix1.count))
        _ = model(LMInput.Text(tokens: MLXArray(midTokens.map(Int32.init))[.newAxis, 0...]), cache: warmCache, state: nil)
        eval(warmCache.flatMap { $0.innerState() })
        let key2 = try #require(store.capture(namespace: "ns", adapterSHA: "sha-a", tokens: prefix2, cache: warmCache))
        #expect(store.stats.deltaSnapshotCount == 1)

        #expect(store.restoreLongestPrefix(namespace: "ns", adapterSHA: "sha-other", tokens: prefix2 + suffix) == nil)

        let restored = try #require(store.restoreLongestPrefix(namespace: "ns", adapterSHA: "sha-a", tokens: prefix2 + suffix))
        #expect(restored.restoredTokens == prefix2.count)
        #expect(restored.key == key2)
        let restoredOut = model(LMInput.Text(tokens: MLXArray(suffix.map(Int32.init))[.newAxis, 0...]), cache: restored.layers, state: restored.state)

        let fullCache = try model.newCache(parameters: nil)
        let fullOut = model(LMInput.Text(tokens: MLXArray((prefix2 + suffix).map(Int32.init))[.newAxis, 0...]), cache: fullCache, state: nil)
        eval(restoredOut.logits, fullOut.logits)
        #expect(maxAbsDiff(restoredOut.logits[0, -1, 0...], fullOut.logits[0, -1, 0...]) < 1e-4)

        let rolled = try #require(store.rollBack(namespace: "ns", adapterSHA: "sha-a", tokens: prefix2, toOffset: prefix1.count))
        #expect(rolled.key == key1)
        #expect(rolled.restoredTokens == prefix1.count)
    }

    @Test("Adapter-SHA prefix-cache keying changes digest and cacheNamespace when a single byte in the adapter changes")
    func adapterSHAContentDigestIsolatesPrefixCache() throws {
        let tempDir = FileManager.default.temporaryDirectory.appending(component: "basalt-adapter-sha-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let weightFile = tempDir.appending(component: "adapters.safetensors")
        var payload = Data(repeating: 0x2A, count: (3 << 20))
        try payload.write(to: weightFile)
        let sha1 = AdapterContentDigest.directorySHA256(at: tempDir)

        payload[payload.count / 2] = 0x7F
        try payload.write(to: weightFile)
        let sha2 = AdapterContentDigest.directorySHA256(at: tempDir)

        #expect(sha1 != sha2)

        let req = GenerationRequest(prompt: "hello", maxTokens: 16).withCacheKey("session-1")
        var s1 = GenerationPlan.Settings()
        s1.adapter = "domain-lora"
        s1.adapterSHA = sha1
        var s2 = s1
        s2.adapterSHA = sha2

        let ns1 = GenerationPlan.cacheNamespace(req, s1, cacheEnabled: true, media: .text, sameEpoch: true)
        let ns2 = GenerationPlan.cacheNamespace(req, s2, cacheEnabled: true, media: .text, sameEpoch: true)
        #expect(ns1 != nil)
        #expect(ns2 != nil)
        #expect(ns1 != ns2)

        var sNoStore = s1
        sNoStore.cacheStorePolicy = .noStore
        #expect(GenerationPlan.cacheNamespace(req, sNoStore, cacheEnabled: true, media: .text, sameEpoch: true) == nil)
    }

    @Test("Programmatic KV pin/evict API pins specific token prefixes, evicts unpinned prefixes and namespaces, and keeps invariants")
    func programmaticKVPinAndEvictAPI() throws {
        let model = try TinyModel.make(.qwen3Small)
        let tokensA = [1, 2, 3, 4, 5, 6, 7, 8]
        let tokensB = [1, 2, 3, 4, 9, 10, 11, 12]
        let tokensC = [21, 22, 23, 24, 25, 26]

        let cacheA = try model.newCache(parameters: nil)
        _ = model(LMInput.Text(tokens: MLXArray(tokensA.map(Int32.init))[.newAxis, 0...]), cache: cacheA, state: nil)
        let cacheB = try model.newCache(parameters: nil)
        _ = model(LMInput.Text(tokens: MLXArray(tokensB.map(Int32.init))[.newAxis, 0...]), cache: cacheB, state: nil)
        let cacheC = try model.newCache(parameters: nil)
        _ = model(LMInput.Text(tokens: MLXArray(tokensC.map(Int32.init))[.newAxis, 0...]), cache: cacheC, state: nil)
        eval((cacheA + cacheB + cacheC).flatMap { $0.innerState() })

        var tree = PromptCacheTree(byteBudget: ByteCount(64 * 1024 * 1024), prefixPinPolicy: .standard)
        tree.store("blocked", tokens: tokensC, cache: PromptCache(cacheC), policy: .noStore)
        #expect(tree.storedPrefix(of: tokensC, in: "blocked") == 0)

        tree.store("agent-1", tokens: tokensA, cache: PromptCache(cacheA), policy: .allow)
        tree.store("agent-1", tokens: tokensB, cache: PromptCache(cacheB), policy: .allow)
        tree.store("agent-2", tokens: tokensC, cache: PromptCache(cacheC), policy: .allow)

        let pinRequest = ProgrammaticPinRequest(namespace: "agent-1", tokens: [1, 2, 3, 4], ttlSeconds: 120, priority: .systemPrompt)
        guard let pin = tree.pinTokenPrefix(pinRequest, now: 100) else {
            Issue.record("Expected token prefix pin to succeed")
            return
        }
        #expect(pin.pinnedTokens == 4)

        let freedPrefix = tree.evictPrefix(tokensB, in: "agent-1")
        #expect(freedPrefix > .zero)
        #expect(tree.storedPrefix(of: tokensB, in: "agent-1") == 4)
        #expect(tree.storedPrefix(of: tokensA, in: "agent-1") == 8)

        let freedUnpinned = tree.evictUnpinned(toTargetBytes: .zero)
        #expect(freedUnpinned > .zero)
        #expect(tree.storedPrefix(of: [1, 2, 3, 4], in: "agent-1") == 4)
        #expect(tree.storedPrefix(of: tokensC, in: "agent-2") == 0)
        #expect(tree.checkInvariants(leases: 0).isEmpty)

        let releasedPin = tree.releasePrefixPin(pin)
        #expect(releasedPin)
        let freedAll = tree.evictNamespace("agent-1")
        #expect(freedAll > .zero)
        #expect(tree.byteCount == .zero)
        #expect(tree.checkInvariants(leases: 0).isEmpty)
    }
}

@Suite("Wave E3 #1334 Part B: RotatingKVCache & BatchRotatingKVCache Multi-Token SWA Eviction (mlx-lm#1914)", .serialized)
struct KVDFlashBoundary1334BRotatingSWATests {
    @Test("RotatingKVCache handles multi-token eviction across wrapped, kept-prefix, and trimmed states")
    func rotatingKVCacheMultiTokenEviction() {
        let cache = RotatingKVCache(maxSize: 8, keep: 2, step: 4)
        let headDim = 16
        for stepIdx in 0 ..< 10 {
            let k = makeDeterministicTensor(shape: [1, 2, 1, headDim], seedOffset: 100 + stepIdx)
            let v = makeDeterministicTensor(shape: [1, 2, 1, headDim], seedOffset: 200 + stepIdx)
            _ = cache.update(keys: k, values: v)
        }
        #expect(cache.offset == 10)

        let multiK = makeDeterministicTensor(shape: [1, 2, 4, headDim], seedOffset: 300)
        let multiV = makeDeterministicTensor(shape: [1, 2, 4, headDim], seedOffset: 301)
        let (outK, outV) = cache.update(keys: multiK, values: multiV)
        eval(outK, outV)
        #expect(outK.dim(2) == 11)
        #expect(outV.dim(2) == 11)
        #expect(cache.offset == 14)

        let trimmed = cache.trim(2)
        #expect(trimmed == 2)
        #expect(cache.offset == 12)

        let singleK = makeDeterministicTensor(shape: [1, 2, 1, headDim], seedOffset: 302)
        let singleV = makeDeterministicTensor(shape: [1, 2, 1, headDim], seedOffset: 303)
        let (afterK, _) = cache.update(keys: singleK, values: singleV)
        eval(afterK)
        #expect(afterK.dim(2) == 8)
        #expect(cache.offset == 13)
    }

    @Test("BatchRotatingKVCache multi-token eviction and mask match single-row RotatingKVCache attention exactly")
    func batchRotatingMultiTokenEvictionParity() {
        let window = 6
        let headDim = 16
        let rowA = RotatingKVCache(maxSize: window, keep: 0)
        let rowB = RotatingKVCache(maxSize: window, keep: 0)
        let preA = makeDeterministicTensor(shape: [1, 2, 5, headDim], seedOffset: 400)
        let preAV = makeDeterministicTensor(shape: [1, 2, 5, headDim], seedOffset: 401)
        let preB = makeDeterministicTensor(shape: [1, 2, 3, headDim], seedOffset: 402)
        let preBV = makeDeterministicTensor(shape: [1, 2, 3, headDim], seedOffset: 403)
        _ = rowA.update(keys: preA, values: preAV)
        _ = rowB.update(keys: preB, values: preBV)

        let batch = BatchRotatingKVCache(window: window)
        batch.append([rowA, rowB])

        let stepKA = makeDeterministicTensor(shape: [1, 2, 3, headDim], seedOffset: 410)
        let stepVA = makeDeterministicTensor(shape: [1, 2, 3, headDim], seedOffset: 411)
        let stepKB = makeDeterministicTensor(shape: [1, 2, 3, headDim], seedOffset: 412)
        let stepVB = makeDeterministicTensor(shape: [1, 2, 3, headDim], seedOffset: 413)
        let qA = makeDeterministicTensor(shape: [1, 4, 3, headDim], seedOffset: 414)
        let qB = makeDeterministicTensor(shape: [1, 4, 3, headDim], seedOffset: 415)

        let batchMask = batch.makeMask(n: 3, windowSize: window, returnArray: true)
        let (bK, bV) = batch.update(keys: concatenated([stepKA, stepKB], axis: 0), values: concatenated([stepVA, stepVB], axis: 0))
        let batchOut = MLXFast.scaledDotProductAttention(
            queries: concatenated([qA, qB], axis: 0), keys: bK, values: bV, scale: 0.25, mask: batchMask
        )

        let maskA = rowA.makeMask(n: 3, windowSize: window, returnArray: true)
        let (kA, vA) = rowA.update(keys: stepKA, values: stepVA)
        let outA = MLXFast.scaledDotProductAttention(queries: qA, keys: kA, values: vA, scale: 0.25, mask: maskA)

        let maskB = rowB.makeMask(n: 3, windowSize: window, returnArray: true)
        let (kB, vB) = rowB.update(keys: stepKB, values: stepVB)
        let outB = MLXFast.scaledDotProductAttention(queries: qB, keys: kB, values: vB, scale: 0.25, mask: maskB)

        eval(batchOut, outA, outB)
        #expect(maxAbsDiff(batchOut[0 ..< 1], outA) < 1e-4)
        #expect(maxAbsDiff(batchOut[1 ..< 2], outB) < 1e-4)

        let oneK = makeDeterministicTensor(shape: [2, 2, 1, headDim], seedOffset: 420)
        let oneV = makeDeterministicTensor(shape: [2, 2, 1, headDim], seedOffset: 421)
        let (afterOneK, _) = batch.update(keys: oneK, values: oneV)
        eval(afterOneK)
        #expect(afterOneK.dim(2) == window)
        #expect(batch.positions == [9, 7])
    }

    @Test("Gemma 3 SWA multi-token speculative chunk decode matches solo single-token greedy decode identically")
    func swaGemma3MultiTokenSpeculativeParity() throws {
        let model = try TinyModel.make(.gemma3)
        let prompt = [4, 11, 19, 27, 35, 43, 51, 59, 67, 75, 83, 91]

        let soloCache = try model.newCache(parameters: nil)
        let soloPrefill = model(LMInput.Text(tokens: MLXArray(prompt.map(Int32.init))[.newAxis, 0...]), cache: soloCache, state: nil)
        var nextTok = Int(MLX.argMax(soloPrefill.logits[0, -1, 0...], axis: -1).item(Int32.self))
        var soloTokens = [nextTok]
        for _ in 0 ..< 6 {
            let step = model(LMInput.Text(tokens: MLXArray([Int32(nextTok)]).reshaped(1, 1)), cache: soloCache, state: nil)
            nextTok = Int(MLX.argMax(step.logits[0, -1, 0...], axis: -1).item(Int32.self))
            soloTokens.append(nextTok)
        }

        let specCache = try model.newCache(parameters: nil)
        let specPrefill = model(LMInput.Text(tokens: MLXArray(prompt.map(Int32.init))[.newAxis, 0...]), cache: specCache, state: nil)
        let first = Int(MLX.argMax(specPrefill.logits[0, -1, 0...], axis: -1).item(Int32.self))
        let multiInput = Array(soloTokens.prefix(4))
        let multiOut = model(LMInput.Text(tokens: MLXArray(multiInput.map(Int32.init))[.newAxis, 0...]), cache: specCache, state: nil)
        let multiGreedy = MLX.argMax(multiOut.logits[0], axis: -1)
        eval(multiGreedy)
        let verified = [first] + multiGreedy.asArray(Int32.self).map(Int.init)
        #expect(verified == Array(soloTokens.prefix(5)))
    }
}

@Suite("Wave E3 #1334 Part B: DFlash2 Qwen4 Shared-IO, LoopCD & Combined Parity / Concurrency Stress", .serialized)
struct KVDFlashBoundary1334BDFlash2AndCombinedTests {
    @Test("DFlash2 shares target embed_tokens/lm_head with zero duplication, quantizes draft layers at load, and matches solo Qwen4Exp greedy decode")
    func dflash2Qwen4SharedIOAuxHiddenAndGreedyParity() throws {
        let model = try TinyModel.make(.qwen4Exp)
        let qwen4 = try #require(model as? Qwen4ExpModel)
        let hidden = qwen4.configuration.base.hiddenSize
        var cfg = DFlash2Config(
            hiddenSize: hidden,
            numHiddenLayers: 1,
            numAttentionHeads: 4,
            blockSize: 3,
            maskTokenId: 0,
            targetLayerIds: [0, 1]
        )
        cfg.loadTimeQuantBits = 4
        cfg.loadTimeQuantGroupSize = 32
        let drafter = DFlash2DraftModel(cfg)

        let moduleNames = Set(drafter.namedModules().map(\.0))
        #expect(!moduleNames.contains("embed_tokens"))
        #expect(!moduleNames.contains("lm_head"))

        let quantizedCount = drafter.quantizeDraftLayersAtLoad(bits: 4, groupSize: 32)
        #expect(quantizedCount > 0)

        let targetIO = Qwen4SharedTargetIO(qwen4)
        let target = DFlash2TargetAdapter(qwen4, hiddenSize: hidden, targetLayerIds: cfg.targetLayerIds)
        let prompt = [2, 11, 25, 39, 53, 67]

        let req = DFlash2SpeculativeRunner.Request(promptTokens: prompt, maxNewTokens: 8)
        let solo = try DFlash2SpeculativeRunner.soloGreedy(target: target, request: req)
        let dflash = try DFlash2SpeculativeRunner.generateGreedy(target: target, drafter: drafter, targetIO: targetIO, request: req)

        #expect(dflash.tokens == solo)
        #expect(dflash.generatedTokens.count == 8)
        #expect(dflash.poolReleaseCount > 0)
        #expect(DFlash2Config.qwen4_35B_A3B.targetLayerIds.count == 5)
    }

    @Test("LoopCD skips contrastive shift inside thinking blocks when excludeThinkingBlocks is true and enforces greedy parity at alpha=0")
    func loopCDExcludeThinkingBlocksAndGreedyParity() {
        let strong = MLXArray([Float(1.0), 4.0, 3.8, 0.1]).reshaped(1, 4)
        let weak = MLXArray([Float(1.0), 4.5, 2.0, 0.1]).reshaped(1, 4)
        let cfg = LoopCDConfig(alpha: 1.5, plausibilityBeta: 0.1, excludeThinkingBlocks: true)

        let inside = LoopCDContrastiveDecoder.contrastLogits(strong: strong, weak: weak, config: cfg, isInsideThinking: true)
        let outside = LoopCDContrastiveDecoder.contrastLogits(strong: strong, weak: weak, config: cfg, isInsideThinking: false)
        eval(inside, outside)
        #expect(maxAbsDiff(inside, strong) == 0)
        #expect(Int(MLX.argMax(inside[0], axis: -1).item(Int32.self)) == 1)
        #expect(Int(MLX.argMax(outside[0], axis: -1).item(Int32.self)) == 2)

        var tracker = LoopCDThinkingState(startsInsideThinking: true)
        let tokenMap = [0: "<think>", 1: "step", 2: "</think>", 3: "answer"]
        let blockStrong = stacked([strong[0], strong[0], strong[0]], axis: 0)
        let blockWeak = stacked([weak[0], weak[0], weak[0]], axis: 0)
        let resInside = LoopCDContrastiveDecoder.verifyGreedyBlock(
            draftTokens: [1, 1],
            strongLogits: blockStrong,
            weakLogits: blockWeak,
            config: cfg,
            thinkingState: &tracker,
            decodeToken: { tokenMap[$0] ?? "" }
        )
        #expect(resInside.emittedTokens == [1, 1, 1])
        #expect(tracker.isInsideThinking)

        tracker.observe(tokenText: "</think>")
        #expect(!tracker.isInsideThinking)
        let resOutside = LoopCDContrastiveDecoder.verifyGreedyBlock(
            draftTokens: [2, 2],
            strongLogits: blockStrong,
            weakLogits: blockWeak,
            config: cfg,
            thinkingState: &tracker,
            decodeToken: { tokenMap[$0] ?? "" }
        )
        #expect(resOutside.emittedTokens == [2, 2, 2])
    }

    @Test("Combined PrefixCache Hit + DFlash2 Speculative + ThinkingBudget matches cold solo greedy decode bit-for-bit (vllm#60174, vllm#54906)")
    func combinedPrefixCacheDFlash2AndThinkingBudgetParity() throws {
        let model = try TinyModel.make(.qwen3Small)
        let tokenizer = ThinkTokenizer()
        let targetIO = try #require(Qwen4SharedTargetIO.from(model: model))
        let cfg = DFlash2Config(hiddenSize: 64, numHiddenLayers: 1, numAttentionHeads: 4, blockSize: 3, maskTokenId: 0, targetLayerIds: [0, 1])
        let drafter = DFlash2DraftModel(cfg)
        let target = DFlash2TargetAdapter(model, hiddenSize: 64, targetLayerIds: cfg.targetLayerIds)

        let prefix = [10, 20, 30, 40, 50, 60]
        let fullPrompt = prefix + [70, 80, ThinkTokenizer.open]

        var tree = PromptCacheTree(byteBudget: ByteCount(32 * 1024 * 1024))
        let warmCache = try model.newCache(parameters: nil)
        _ = model(LMInput.Text(tokens: MLXArray(prefix.map(Int32.init))[.newAxis, 0...]), cache: warmCache, state: nil)
        eval(warmCache.flatMap { $0.innerState() })
        tree.store("combined", tokens: prefix, cache: PromptCache(warmCache))

        let reasoning = QwenReasoningProtocol.tagged
        let budgetConfig = try ThinkingBudgetConfiguration(
            maximumTokenCount: 3,
            minimumAnswerTokenCount: 4,
            transitionOverride: ReasoningBudgetTransition(beforeEndDelimiter: "\n")
        )
        let baseParams = GenerateParameters(maxTokens: 20, temperature: 0)
        let components = try GenerationComponents()
            .applyingThinkingBudget(budgetConfig, reasoning: reasoning, tokenizer: tokenizer)
        let soloProcessor = components.logitProcessor(parameters: baseParams)
        let specProcessor = components.logitProcessor(parameters: baseParams)

        let soloReq = DFlash2SpeculativeRunner.Request(
            promptTokens: fullPrompt,
            maxNewTokens: 16,
            logitProcessor: soloProcessor
        )
        let soloTokens = try DFlash2SpeculativeRunner.soloGreedy(target: target, request: soloReq)

        guard let lease = tree.lease("combined", for: fullPrompt) else {
            Issue.record("Expected prefix cache hit for combined parity test")
            return
        }
        #expect(lease.reusedTokens == prefix.count)
        let specReq = DFlash2SpeculativeRunner.Request(
            promptTokens: fullPrompt,
            maxNewTokens: 16,
            initialCache: lease.cache.layers,
            reusedPrefixTokens: lease.reusedTokens,
            logitProcessor: specProcessor
        )
        let specResult = try DFlash2SpeculativeRunner.generateGreedy(
            target: target,
            drafter: drafter,
            targetIO: targetIO,
            request: specReq
        )

        #expect(specResult.tokens == soloTokens)
        #expect(specResult.generatedTokens.contains(ThinkTokenizer.close))
        let closeIdx = try #require(specResult.generatedTokens.firstIndex(of: ThinkTokenizer.close))
        #expect(closeIdx <= 12)
    }

    @Test("Combined PrefixCache + Affine4/8 Quantized KV + High Concurrency enforces 2-secret isolation with zero bleed (lmdeploy#1744)")
    func combinedPrefixCacheQuantizedKVHighConcurrencyIsolation() async throws {
        let visionCache = VisionFeatureCache(byteBudget: ByteCount(16 * 1024 * 1024))
        let entry0 = VisionFeatureEntry(features: MLXArray.full([1, 4, 16], values: MLXArray(Float(1.25))))
        let entry1 = VisionFeatureEntry(features: MLXArray.full([1, 4, 16], values: MLXArray(Float(-2.75))))
        let workers = 8
        let results = try await withThrowingTaskGroup(of: (Int, Bool).self) { group in
            for worker in 0 ..< workers {
                let tenant = worker % 2
                let entry = tenant == 0 ? entry0 : entry1
                let expectedGrid = [1, 4, 16]
                group.addTask {
                    let secretDigest = "secret-tenant-\(tenant)"
                    let key = VisionFeatureCacheKey(imageDigest: secretDigest, modelFingerprint: "qwen-vlm")
                    let fetched = try await visionCache.getOrEncode(key: key, policy: .allow) {
                        VisionFeatureEntry(materialized: entry.features, gridShape: expectedGrid, byteCount: entry.byteCount)
                    }
                    return (tenant, fetched.entry.byteCount == entry.byteCount && fetched.entry.gridShape == expectedGrid)
                }
            }
            var collected: [(Int, Bool)] = []
            for try await item in group { collected.append(item) }
            return collected
        }
        #expect(results.count == workers)
        #expect(results.allSatisfy { $0.1 })

        let key0 = VisionFeatureCacheKey(imageDigest: "secret-tenant-0", modelFingerprint: "qwen-vlm")
        let key1 = VisionFeatureCacheKey(imageDigest: "secret-tenant-1", modelFingerprint: "qwen-vlm")
        let fetched0 = try #require(await visionCache.lookup(key0))
        let fetched1 = try #require(await visionCache.lookup(key1))
        #expect(abs(fetched0.features[.ellipsis][0, 0, 0].item(Float.self) - 1.25) < 1e-5)
        #expect(abs(fetched1.features[.ellipsis][0, 0, 0].item(Float.self) - (-2.75)) < 1e-5)

        let model = try TinyModel.make(.qwen3Small)
        var tree = PromptCacheTree(byteBudget: ByteCount(32 * 1024 * 1024))
        let promptA = [1, 2, 3, 4, 100, 101]
        let promptB = [1, 2, 3, 4, 200, 201]
        let secretOnlyA = [100, 101, 102, 103]
        let secretOnlyB = [200, 201, 202, 203]

        let cacheA = try model.newCache(parameters: nil)
        _ = model(LMInput.Text(tokens: MLXArray(promptA.map(Int32.init))[.newAxis, 0...]), cache: cacheA, state: nil)
        let cacheB = try model.newCache(parameters: nil)
        _ = model(LMInput.Text(tokens: MLXArray(promptB.map(Int32.init))[.newAxis, 0...]), cache: cacheB, state: nil)
        eval((cacheA + cacheB).flatMap { $0.innerState() })

        tree.store("tenant-secret-A", tokens: promptA, cache: PromptCache(cacheA))
        tree.store("tenant-secret-B", tokens: promptB, cache: PromptCache(cacheB))
        #expect(tree.storedPrefix(of: promptA, in: "tenant-secret-A") == 6)
        #expect(tree.storedPrefix(of: promptB, in: "tenant-secret-B") == 6)
        #expect(tree.storedPrefix(of: promptA, in: "tenant-secret-B") == 4)
        #expect(tree.storedPrefix(of: promptB, in: "tenant-secret-A") == 4)
        #expect(tree.storedPrefix(of: secretOnlyA, in: "tenant-secret-B") == 0)
        #expect(tree.storedPrefix(of: secretOnlyB, in: "tenant-secret-A") == 0)

        let quantA = AffineTensorOpsKVCache.replacingFullAttention(try model.newCache(parameters: nil), config: .affine4Default)
        let quantB = AffineTensorOpsKVCache.replacingFullAttention(try model.newCache(parameters: nil), config: .affine8Default)
        let outA = model(LMInput.Text(tokens: MLXArray(promptA.map(Int32.init))[.newAxis, 0...]), cache: quantA, state: nil)
        let outB = model(LMInput.Text(tokens: MLXArray(promptB.map(Int32.init))[.newAxis, 0...]), cache: quantB, state: nil)
        eval(outA.logits, outB.logits)
        #expect(maxAbsDiff(outA.logits, outB.logits) > 1e-4)
        #expect(tree.checkInvariants(leases: 0).isEmpty)
    }
}

@Suite("Wave E3 #1334 Part B: Pure-CPU Value-Core Concurrency & Policy Invariants")
struct KVDFlashBoundary1334BCPUConcurrencyTests {
    @Test("VisionFeatureCacheCore, BoundarySnapshotKey, CacheStorePolicy, and LoopCDThinkingState are race-free under concurrent CPU tasks")
    func pureCPUConcurrentPolicyAndKeyInvariants() async {
        let count = 16
        let outcomes = await withTaskGroup(of: Bool.self) { group in
            for idx in 0 ..< count {
                group.addTask {
                    var core = VisionFeatureCacheCore(byteBudget: ByteCount(1024))
                    let key = VisionFeatureCacheKey(imageDigest: "img-\(idx)", modelFingerprint: "m1")
                    let noStore = CacheStorePolicy.fromHeader("off")
                    let denied = core.planInsert(key: key, bytes: ByteCount(256), policy: noStore)
                    let allowed = core.planInsert(key: key, bytes: ByteCount(256), policy: .allow)
                    let hit = core.recordLookup(key)

                    let bKey1 = BoundarySnapshotKey(namespace: "ns", adapterSHA: "sha-\(idx)", tokens: [1, 2, 3, idx])
                    let bKey2 = BoundarySnapshotKey(namespace: "ns", adapterSHA: "sha-\(idx + 1)", tokens: [1, 2, 3, idx])
                    var tracker = LoopCDThinkingState(startsInsideThinking: true)
                    tracker.observe(tokenText: "reasoning")
                    let stayedInside = tracker.isInsideThinking
                    tracker.observe(tokenText: "</think>answer")
                    let exited = !tracker.isInsideThinking
                    return !denied.admitted && allowed.admitted && hit && bKey1 != bKey2 && stayedInside && exited
                }
            }
            var ok = true
            for await item in group { ok = ok && item }
            return ok
        }
        #expect(outcomes)
    }
}
