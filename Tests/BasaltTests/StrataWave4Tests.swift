import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

private enum Wave4TestFixtures {
    struct Wave4LoopBridgeSpec {
        var coreStart: Int = 3
        var coreEnd: Int = 4
        var numPasses: Int = 3
        var shareQSAMode: Int = 0
        var shareQSAIds: Bool = false
        var prefillTailTokens: Int = 0
        var adaptiveThinkDepth: Bool = false
    }

    static func makeLoopBridge(_ spec: Wave4LoopBridgeSpec = Wave4LoopBridgeSpec()) -> Qwen4LoopBridge {
        var cfg = Qwen4LoopBridgeConfig(
            coreStart: spec.coreStart,
            coreEnd: spec.coreEnd,
            numPasses: spec.numPasses,
            hiddenSize: 64,
            mixerLayers: [spec.coreStart]
        )
        cfg.shareQSAMode = spec.shareQSAMode
        cfg.shareQSAIds = spec.shareQSAIds
        cfg.prefillTailTokens = spec.prefillTailTokens
        cfg.adaptiveThinkDepth = spec.adaptiveThinkDepth
        cfg.thinkStartTokenId = 10
        cfg.thinkEndTokenId = 11
        let flat = 4 * 64
        let rank = 8
        let normS = MLX.materialize(MLXRandom.normal([64], scale: 0.05, key: MLXRandom.key(9101)).asType(.float32))
        let normA = MLX.materialize(MLXRandom.normal([64], scale: 0.05, key: MLXRandom.key(9102)).asType(.float32))
        let entryAT = MLX.materialize(MLXRandom.normal([2 * flat, rank], scale: 0.04, key: MLXRandom.key(9103)).asType(.float32))
        let entryBT = MLX.materialize(MLXRandom.normal([rank, flat], scale: 0.04, key: MLXRandom.key(9104)).asType(.float32))
        var wsPasses: [Int: Qwen4LoopBridge.WorkspacePass] = [:]
        var mixPasses: [Int: Qwen4LoopBridge.MixerPass] = [:]
        for pass in 1 ..< spec.numPasses {
            wsPasses[pass] = Qwen4LoopBridge.WorkspacePass(
                gsTanh: MLX.materialize(MLXArray.full([4, 1], values: MLXArray(Float(0.2)))),
                gmEff: MLX.materialize(MLXArray.full([4, 1], values: MLXArray(Float(0.15))))
            )
            mixPasses[pass] = Qwen4LoopBridge.MixerPass(
                onePlusDKappa: MLX.materialize(MLXArray.full([4, 1], values: MLXArray(Float(1.05)))),
                gammaEff: MLX.materialize(MLXArray.full([4, 1], values: MLXArray(Float(0.1))))
            )
        }
        let mixer = Qwen4LoopBridge.MixerLayer(
            normWeight: MLX.materialize(MLXRandom.normal([64], scale: 0.05, key: MLXRandom.key(9105)).asType(.float32)),
            mixAT: MLX.materialize(MLXRandom.normal([flat, rank], scale: 0.04, key: MLXRandom.key(9106)).asType(.float32)),
            mixBT: MLX.materialize(MLXRandom.normal([rank, flat], scale: 0.04, key: MLXRandom.key(9107)).asType(.float32)),
            passes: mixPasses
        )
        return Qwen4LoopBridge(
            config: cfg,
            normSWeight: normS,
            normAWeight: normA,
            entryAT: entryAT,
            entryBT: entryBT,
            workspacePasses: wsPasses,
            mixers: [spec.coreStart: mixer]
        )
    }
}

@Suite("Strata-Metal Wave 4 (F29-F40)", .serialized)
struct StrataWave4Tests {
    @Test("F29: Qwen4MFlashKVStore unlinks F_NOCACHE fd, evicts via CLOCK-LRU, coalesces reads, and rewrites qids bit-exactly")
    func mflashKVBitExactRoundTrip() async throws {
        let kvHeads = 2
        let headDim = 8
        let rowBytes = kvHeads * headDim * 4
        let totalTokens = 48
        var cfg = MFlashKVConfig(
            layerCount: 2,
            maxCells: totalTokens,
            hotCellsRequested: 24,
            layout: MFlashKVLayout(blockCells: 4, kRowBytes: rowBytes, vRowBytes: rowBytes)
        )
        cfg.sinkBlocks = 2
        cfg.minimumHotBlocks = 4
        let store = try Qwen4MFlashKVStore(config: cfg)
        defer { store.close() }
        #expect(store.isUnlinked)
        #expect(store.noCacheEnabled)
        #expect(store.readAheadDisabled)
        #expect(cfg.diskBlockBytes % 4096 == 0)

        let refK = MLXRandom.normal([1, kvHeads, totalTokens, headDim], key: MLXRandom.key(2901)).asType(.float32)
        let refV = MLXRandom.normal([1, kvHeads, totalTokens, headDim], key: MLXRandom.key(2902)).asType(.float32)
        eval(refK, refV)
        for chunkStart in stride(from: 0, to: totalTokens, by: 8) {
            let len = min(8, totalTokens - chunkStart)
            let wmap = try store.prepareWrite(layer: 0, pos0: chunkStart, count: len)
            store.writeHotCells(
                layer: 0,
                wmap: wmap,
                keys: refK[0..., 0..., chunkStart ..< (chunkStart + len), 0...],
                values: refV[0..., 0..., chunkStart ..< (chunkStart + len), 0...]
            )
        }
        #expect(store.hasEvicted(layer: 0))
        try store.flushLayer(0)

        let logicalQuery: [Int32] = [0, 1, 2, 3, 8, 9, 12, 13, 24, 25, 40, 41]
        var qids = logicalQuery
        try await store.resolveQidsParallel(
            MFlashResolveOptions(
                layer: 0,
                tokenCount: 1,
                pos0: totalTokens - 1,
                budget: logicalQuery.count,
                initIdentityIfSmall: false,
                newEpoch: true
            ),
            qids: &qids
        )
        let gathered = store.gatherPhysicalKV(layer: 0, physicalIds: qids, kvHeads: kvHeads, headDim: headDim, dtype: .float32)
        let idxArr = MLXArray(logicalQuery)
        let expectedK = refK[0..., 0..., idxArr, 0...]
        let expectedV = refV[0..., 0..., idxArr, 0...]
        eval(gathered.keys, gathered.values, expectedK, expectedV)
        #expect(abs(gathered.keys - expectedK).max().item(Float.self) == 0)
        #expect(abs(gathered.values - expectedV).max().item(Float.self) == 0)
        #expect(store.stats.readBytes > 0 && store.stats.writeBytes > 0)
    }

    @Test("F30: MFlashPrefillSlicePlanner bounds unique cold blocks per attention slice")
    func prefillSlicePlannerBoundsUniqueBlocks() {
        let budget = 4
        let total = 6
        var qids: [Int32] = []
        for t in 0 ..< total {
            let base = Int32(t * 4)
            qids.append(contentsOf: [base, base + 1, base + 4, base + 5])
        }
        let req = MFlashPrefillSliceRequest(
            pos0: 100,
            totalTokens: total,
            selectedIds: qids,
            budget: budget,
            geometry: MFlashPrefillGeometry(blockCells: 4, maxBatchBlocks: 3, logicalBlockCount: 64)
        )
        let slices = MFlashPrefillSlicePlanner.partitionSlices(request: req)
        #expect(slices.count >= 2)
        #expect(slices.first?.lowerBound == 0 && slices.last?.upperBound == total)
        for slice in slices {
            var blocks: Set<Int> = []
            for t in slice {
                for c in 0 ..< budget {
                    blocks.insert(Int(qids[t * budget + c]) / 4)
                }
            }
            #expect(blocks.count <= 3)
        }
    }

    @Test("F31: Cross-loop QSA sharing aliases KV caches and runs queryOnly passes without extra KV writes")
    func crossLoopQSASharing() throws {
        let model = try TinyModel.make(.qwen4Exp) as! Qwen4ExpModel
        let bridge1 = Wave4TestFixtures.makeLoopBridge(.init(shareQSAMode: 1))
        try model.setLoopBridge(bridge1)
        let caches1 = model.model.loopedLayerCaches(bridge: bridge1)
        let qsaSlots1 = caches1.enumerated().filter { $0.element is Qwen4QSACache }.map { ObjectIdentifier($0.element as AnyObject) }
        #expect(Set(qsaSlots1).count == 1)

        let bridge2 = Wave4TestFixtures.makeLoopBridge(.init(shareQSAMode: 2))
        try model.setLoopBridge(bridge2)
        let caches2 = model.model.loopedLayerCaches(bridge: bridge2)
        let qsaSlots2 = caches2.enumerated().filter { $0.element is Qwen4QSACache }.map { ObjectIdentifier($0.element as AnyObject) }
        #expect(Set(qsaSlots2).count == 2)

        try model.setLoopBridge(bridge1)
        let prompt = MLXArray([Int32(2), 5, 8, 12, 19, 24, 31, 40]).reshaped(1, 8)
        let prefillOut = model(prompt, cache: caches1)
        let nextToken = argMax(prefillOut[0..., -1, 0...], axis: -1).reshaped(1, 1)
        let decodeOut = model(nextToken, cache: caches1)
        eval(prefillOut, decodeOut)
        #expect(all(isFinite(prefillOut)).item(Bool.self))
        #expect(all(isFinite(decodeOut)).item(Bool.self))
    }

    @Test("F32: Cross-loop QSA ID reuse, T=1 prefill with pass-0 state cloning, and adaptive think depth")
    func crossLoopQSAIdsAndT1CloneAndAdaptiveThink() throws {
        let model = try TinyModel.make(.qwen4Exp) as! Qwen4ExpModel
        let bridge = Wave4TestFixtures.makeLoopBridge(.init(
            shareQSAMode: 0,
            shareQSAIds: true,
            prefillTailTokens: 4,
            adaptiveThinkDepth: true
        ))
        try model.setLoopBridge(bridge)
        let caches = model.model.loopedLayerCaches(bridge: bridge)
        let tokens = MLXArray((0 ..< 12).map { Int32($0 + 3) }).reshaped(1, 12)
        let out = model(tokens, cache: caches)
        eval(out)
        #expect(all(isFinite(out)).item(Bool.self))
        let gdnOffsets = caches.compactMap { ($0 as? Qwen4GDNCache)?.offset }
        #expect(Set(gdnOffsets) == [12])
        let qsaOffsets = caches.compactMap { ($0 as? Qwen4QSACache)?.offset }
        #expect(Set(qsaOffsets) == [12])

        let inThinkPasses = model.model.effectiveDecodePasses(bridge: bridge, tokenIds: MLXArray([Int32(10)]).reshaped(1, 1), insideThink: false)
        let outThinkPasses = model.model.effectiveDecodePasses(bridge: bridge, tokenIds: MLXArray([Int32(11)]).reshaped(1, 1), insideThink: true)
        #expect(inThinkPasses == 3)
        #expect(outThinkPasses == 1)
    }

    @Test("F33: FP16 GDN checkpoint compresses safely, falls back on >65504, scrubs NaN/Inf, and compacts 3-row QSA tail")
    func fp16GDNCkptNaNScrubAndCompactQSATail() throws {
        let gdn = Qwen4GDNCache()
        let conv = MLXArray([Float(1.0), Float.nan, Float(2.0), Float.infinity]).reshaped(1, 2, 2)
        let recSmall = MLXArray([Float(1.5), -Float.infinity, Float(12.25), Float.nan]).reshaped(1, 1, 2, 2)
        gdn[0] = conv
        gdn[1] = recSmall
        gdn.offset = 7
        let ckptSmall = try #require(gdn.compressedCheckpointPayload(fp16Enabled: true))
        #expect(ckptSmall.compressedToFloat16)
        #expect(ckptSmall.convState.dtype == .float32)
        #expect(ckptSmall.recState.dtype == .float16)
        #expect(!Qwen4StateScrubber.hasNonFinite(ckptSmall.convState))
        #expect(!Qwen4StateScrubber.hasNonFinite(ckptSmall.recState))

        gdn[1] = MLXArray([Float(70000.0), Float(1.0)]).reshaped(1, 1, 1, 2)
        let ckptOverflow = try #require(gdn.compressedCheckpointPayload(fp16Enabled: true))
        #expect(!ckptOverflow.compressedToFloat16)
        #expect(ckptOverflow.recState.dtype == .float32)

        let poisoned = Qwen4GDNCheckpointPayload(
            convState: MLXArray([Float.nan, 3.0]).reshaped(1, 1, 2),
            recState: MLXArray([Float.infinity, -4.0]).reshaped(1, 1, 1, 2).asType(.float16),
            offset: 9,
            compressedToFloat16: true
        )
        let restoredGDN = Qwen4GDNCache()
        restoredGDN.restoreCompressedCheckpoint(poisoned)
        #expect(restoredGDN.offset == 9)
        #expect(!Qwen4StateScrubber.hasNonFinite(try #require(restoredGDN[0])))
        #expect(!Qwen4StateScrubber.hasNonFinite(try #require(restoredGDN[1])))

        let cfg = try JSONDecoder.json5().decode(Qwen4Configuration.self, from: Data(TinyModel.Family.qwen4Exp.config.utf8))
        let rope = Qwen4RotaryEmbedding(cfg)
        let qsa = Qwen4QSACache(compressRatio: 4)
        let kvK = MLXRandom.normal([1, 2, 7, 32], key: MLXRandom.key(3301)).asType(.float16)
        let kvV = MLXRandom.normal([1, 2, 7, 32], key: MLXRandom.key(3302)).asType(.float16)
        _ = qsa.update(keys: kvK, values: kvV)
        let posAll = MLXArray(Int32(0) ..< Int32(7)).reshaped(1, 7)
        let (allCos, allSin) = rope.cosSin(positions: posAll, dtype: .float16)
        let idxKeys = MLXRandom.normal([1, 7, 32], key: MLXRandom.key(3303)).asType(.float16)
        _ = qsa.appendIndexerStates(keys: idxKeys, cos: allCos, sin: allSin) { blocks, _, _ in
            blocks.mean(axis: 2)
        }
        let compact = qsa.compactTailSnapshot()
        #expect(compact.tailKeys?.dim(1) == 3)
        let restoredQSA = Qwen4QSACache(compressRatio: 4)
        restoredQSA.restoreCompactTailSnapshot(compact, rotaryEmb: rope, kvArrays: [kvK, kvV], dtype: .float16)
        #expect(restoredQSA.offset == 7)
        let rc = try #require(restoredQSA.tailCos)
        let qc = try #require(qsa.tailCos)
        let rs = try #require(restoredQSA.tailSin)
        let qs = try #require(qsa.tailSin)
        #expect(abs(rc - qc).max().item(Float.self) == 0)
        #expect(abs(rs - qs).max().item(Float.self) == 0)
    }
}

extension StrataWave4Tests {
    @Test("F34: PrefillHeadAliasController skips <=512 tokens, unloads/reloads lmHead >512 tokens, and matches logits")
    func prefillHeadAliasParity() throws {
        let model = try TinyModel.make(.qwen4Exp) as! Qwen4ExpModel
        let prompt = MLXArray((0 ..< 10).map { Int32($0 + 4) }).reshaped(1, 10)
        let baseline = model(prompt, cache: nil)
        eval(baseline)

        let controller = PrefillHeadAliasController(policy: PrefillHeadAliasPolicy(enabled: true, minFreshTokens: 512))
        let shortOut = try controller.runAliasedPrefill(target: model, freshTokens: 256) {
            #expect(model.isLMHeadLoaded)
            return model.model(prompt, cache: nil)
        }
        #expect(controller.skippedShortCount == 1)
        #expect(controller.unloadCount == 0)
        eval(shortOut)

        let aliasedOut = try controller.runAliasedPrefill(target: model, freshTokens: 600, availableHeadroomBytes: 1024) {
            #expect(!model.isLMHeadLoaded)
            return model.model(prompt, cache: nil)
        }
        #expect(model.isLMHeadLoaded)
        #expect(controller.unloadCount == 1 && controller.reloadCount == 1 && controller.reclaimedBytes > 0)
        let logits = model.projectLogits(aliasedOut)
        eval(logits)
        #expect(abs(logits - baseline).max().item(Float.self) == 0)
    }

    @Test("F35: Near-tail checkpoint planner, geometric spread eviction, tail-first eviction, and rewindKeep")
    func promptCacheTailSpreadAndRewindKeep() throws {
        #expect(PromptCacheTailPlanner.nearTailBoundary(totalTokens: 32769, doneTokens: 30720, chunkSize: 6144) == 30720)
        #expect(PromptCacheTailPlanner.nearTailBoundary(totalTokens: 32769, doneTokens: 18432, chunkSize: 6144) == nil)
        #expect(PromptCacheTailPlanner.nearTailBoundary(totalTokens: 30721, doneTokens: 30720, chunkSize: 6144, shortReadTokens: 1) == nil)

        let spreadIdx = PromptCacheSpreadPolicy.spreadVictim(
            lengths: [1000, 1200, 5000, 9000],
            stamps: [1, 2, 3, 4],
            capacity: 4
        )
        #expect(spreadIdx == 1)

        let tailFirstIdx = PromptCacheSpreadPolicy.spreadVictim(
            lengths: [1000, 4000, 8000, 9000],
            stamps: [1, 2, 3, 4],
            capacity: 4,
            isTail: [false, false, true, false]
        )
        #expect(tailFirstIdx == 2)

        #expect(PromptCacheRewindKeep.shouldSkipPark(liveTokens: [1, 2, 3, 4, 5, 6], promptTokens: [1, 2, 3, 4], resume: 4, maxSuffix: 4))
        #expect(!PromptCacheRewindKeep.shouldSkipPark(liveTokens: [1, 2, 3, 4, 5, 6], promptTokens: [1, 2, 9, 4], resume: 4, maxSuffix: 4))
        #expect(!PromptCacheRewindKeep.shouldSkipPark(liveTokens: [1, 2, 3, 4, 5, 6], promptTokens: [1, 2], resume: 2, maxSuffix: 4))

        var tree = PromptCacheTree(byteBudget: 500, leafLimit: 8)
        tree.tailEvictFirst = true
        let kv1 = KVCacheSimple()
        let arr1 = MLXArray.ones([1, 1, 4, 8], dtype: .float16)
        _ = kv1.update(keys: arr1, values: arr1)
        tree.store("ns", tokens: [1, 2, 3, 4], cache: PromptCache([kv1]))

        let kv2 = KVCacheSimple()
        let arr2 = MLXArray.ones([1, 1, 6, 8], dtype: .float16)
        _ = kv2.update(keys: arr2, values: arr2)
        tree.store("ns", tokens: [10, 20, 30, 40, 50, 60], cache: PromptCache([kv2]))
        tree.roots["ns"]?.children[10]?.isTailCheckpoint = true

        let kv3 = KVCacheSimple()
        let arr3 = MLXArray.ones([1, 1, 4, 8], dtype: .float16)
        _ = kv3.update(keys: arr3, values: arr3)
        tree.store("ns", tokens: [100, 101, 102, 103], cache: PromptCache([kv3]))

        let kv2Bytes = try #require(tree.roots["ns"]?.children[10]?.bytes.rawValue)
        _ = tree.makeRoom(ByteCount(tree.byteBudget.rawValue - (tree.byteCount.rawValue - kv2Bytes)))
        #expect(tree.roots["ns"]?.children[10] == nil)
        #expect(tree.roots["ns"]?.children[1] != nil)
        #expect(tree.roots["ns"]?.children[100] != nil)
    }

    @Test("F36: MessageBoundarySelector finds preceding turn token within maxTail=1024 above minPrefix=8192")
    func messageBoundarySelectorWindow() {
        let turnTok = 99999
        var ids = Array(repeating: 1, count: 10_000)
        ids[8500] = turnTok
        ids[9100] = turnTok
        let found = MessageBoundarySelector.boundary(tokens: ids, resume: 0, turnAt: 9100, turnToken: turnTok)
        #expect(found == 8500)
        let tooFar = MessageBoundarySelector.boundary(
            tokens: ids, resume: 0, turnAt: 9100, turnToken: turnTok,
            policy: MessageBoundaryPolicy(minPrefix: 8192, maxTail: 500)
        )
        #expect(tooFar == nil)
        let tooEarly = MessageBoundarySelector.boundary(
            tokens: ids, resume: 0, turnAt: 9100, turnToken: turnTok,
            policy: MessageBoundaryPolicy(minPrefix: 8600, maxTail: 1024)
        )
        #expect(tooEarly == nil)
        let cuts = MessageBoundarySelector.insertIntoCuts([], tokens: ids, resume: 0, boundaryLimit: 9200, turnToken: turnTok)
        #expect(cuts == [8500])
    }

    @Test("F37: KVPrefetchCoordinator reuses one staging buffer across layers and drains cleanly on cancel")
    func kvPrefetchCoordinatorReuseAndDrain() async throws {
        let coordinator = KVPrefetchCoordinator(initialCapacity: 64)
        await coordinator.schedulePrefetch(layer: 1) { buf in
            for i in 0 ..< 16 { buf[i] = UInt8(i + 1) }
            return 16
        }
        let data = try #require(await coordinator.awaitReady(forLayer: 1))
        #expect(data == Array(1 ... 16).map(UInt8.init))
        await coordinator.releaseStaging()
        await coordinator.schedulePrefetch(layer: 2) { buf in
            for i in 0 ..< 8 { buf[i] = UInt8(100 + i) }
            return 8
        }
        let data2 = try #require(await coordinator.awaitReady(forLayer: 2))
        #expect(data2 == Array(100 ..< 108).map(UInt8.init))
        await coordinator.releaseStaging()
        await coordinator.drain()
        let stats = await coordinator.stats
        #expect(stats.bufferAllocations == 1)
        #expect(stats.completedCount == 2)
        #expect(stats.drainedCount == 1)
    }
}

extension StrataWave4Tests {
    @Test("F38: KVA late-layer stateOnly and moeOnly prefill plan and forward produce finite states")
    func kvaLateLayerPrefillParity() throws {
        let defaultCfg = KVAPrefillConfig(enabled: true)
        let rejected = KVAPrefillPlan.evaluate(KVAPrefillEvalInput(
            promptTokens: 2048, pastOffset: 0, numLayers: 48, numExperts: 512, config: defaultCfg
        ))
        #expect(rejected == .exact(reason: "prompt 2048 below minPrompt 4096 or suffix+64"))
        let accepted = KVAPrefillPlan.evaluate(KVAPrefillEvalInput(
            promptTokens: 8192, pastOffset: 0, numLayers: 48, numExperts: 512, config: defaultCfg
        ))
        #expect(accepted == .approximate(prefixLength: 6144, suffixLength: 2048, splitLayer: 36, mode: .stateOnly))

        let model = try TinyModel.make(.qwen4Exp) as! Qwen4ExpModel
        let prompt = MLXArray((0 ..< 80).map { Int32(($0 * 7) % 200 + 1) }).reshaped(1, 80)
        for mode in [KVAPrefillConfig.Mode.stateOnly, .moeOnly] {
            let kvaCfg = KVAPrefillConfig(enabled: true, splitLayer: 2, exactSuffix: 8, minPrompt: 16, mode: mode, anyModel: true)
            let caches = model.model.newLayerCaches()
            let hidden = model.model.forwardKVA(prompt, cache: caches, config: kvaCfg)
            let logits = model.projectLogits(hidden)
            eval(logits)
            #expect(logits.shape == [1, 8, 256])
            #expect(all(isFinite(logits)).item(Bool.self))
            #expect(caches.allSatisfy { $0.offset == 80 })
        }
        model.kvaConfig = KVAPrefillConfig(enabled: true, splitLayer: 2, exactSuffix: 8, minPrompt: 16, mode: .stateOnly, anyModel: true)
        let prepCache = model.model.newLayerCaches()
        let prep = try model.prepare(
            LMInput(text: LMInput.Text(tokens: prompt)),
            cache: prepCache,
            state: nil,
            prefill: PrefillParameters(stepSize: 16, progress: nil)
        )
        guard case .tokens(let tail) = prep else {
            Issue.record("expected trailing single token when lastRowLogitsOnly is false")
            return
        }
        #expect(tail.tokens.dim(-1) == 1 && prepCache.allSatisfy { $0.offset == 79 })
    }

    @Test("F39: Inkling2 FP8 E4M3 KV cache, zero-wrap SWA ring commit, and fused register-RelPos flash prefill parity (#228)")
    func inkling2FP8ZeroWrapAndRelPosFlash() throws {
        let rule = Inkling2KVAutoRule.resolve(.metalDefault)
        #expect(rule.kind == .fp16)

        let sample = MLXRandom.normal([1, 2, 16, 16], key: MLXRandom.key(3901)).asType(.float16)
        let codes = Inkling2FP8Codec.encode(sample)
        #expect(codes.dtype == .uint8)
        let decoded = Inkling2FP8Codec.decode(codes, dtype: .float16)
        eval(sample, codes, decoded)
        #expect(codes.nbytes * 2 == sample.nbytes)
        let scalarRoundTrip = Inkling2FP8Codec.decodeScalar(Inkling2FP8Codec.encodeScalar(1.25))
        #expect(abs(scalarRoundTrip - 1.25) < 0.05)

        let odd = MLXRandom.normal([37], key: MLXRandom.key(3909)).asType(.float16)
        let oddRT = Inkling2FP8Codec.roundTrip(odd)
        eval(odd, oddRT)
        #expect(oddRT.shape == [37] && all(isFinite(oddRT)).item(Bool.self))

        let fp8Cache = Inkling2FP8KVCache()
        let (kOut, vOut) = fp8Cache.update(keys: sample, values: sample)
        eval(kOut, vOut)
        #expect(fp8Cache.offset == 16 && fp8Cache.innerState()[0].dtype == .uint8)

        let swaZero = Inkling2ZeroWrapSWACache(window: 8, useFP8: false)
        let swaStock = Inkling2WindowKVCache(window: 8)
        let kBig = MLXRandom.normal([1, 2, 20, 16], key: MLXRandom.key(3902)).asType(.float16)
        let vBig = MLXRandom.normal([1, 2, 20, 16], key: MLXRandom.key(3903)).asType(.float16)
        let (zk, zv) = swaZero.update(keys: kBig, values: vBig)
        let (sk, sv) = swaStock.update(keys: kBig, values: vBig)
        eval(zk, zv, sk, sv)
        #expect(swaZero.offset == 20 && swaZero.firstPosition == 12 && swaZero.innerState()[0].dim(2) == 8)
        #expect(abs(zk - sk).max().item(Float.self) == 0 && abs(zv - sv).max().item(Float.self) == 0)

        let model = try TinyModel.make(.inkling2Loop) as! Inkling2Model
        let attn = model.model.languageModel.layers[0].attention
        let q = MLXRandom.normal([1, 4, 6, 16], key: MLXRandom.key(3904)).asType(.float32)
        let k = MLXRandom.normal([1, 2, 12, 16], key: MLXRandom.key(3905)).asType(.float32)
        let v = MLXRandom.normal([1, 2, 12, 16], key: MLXRandom.key(3906)).asType(.float32)
        let rel = MLXRandom.normal([1, 6, 4, 4], key: MLXRandom.key(3907)).asType(.float32)
        let bias = matmul(rel, attn.relativeLogits.proj.asType(.float32))
        let sinks = MLXRandom.normal([1, 6, 4], key: MLXRandom.key(3908)).asType(.float32)
        let pos = Inkling2Positions(query: 6, key: 0)
        let fused = try #require(attn.attendFusedRelPos(queries: q, keys: k, values: v, relative: rel, sinks: sinks, positions: pos))
        let reference = attn.attendReference(q, k, v, bias: bias, sinks: sinks, positions: pos)
        eval(fused, reference)
        #expect(abs(fused - reference).max().item(Float.self) <= 1e-4)
    }

    @Test("F40: Inkling2 turbo/turbo-max tail-skip parser, sentinel -1 skip, and KL verifier")
    func inkling2TailSkipAndKLVerifier() throws {
        let turbo = try Inkling2TailSkipConfig.parse("turbo")
        #expect(turbo.applies(toVisit: 30) && turbo.applies(toVisit: 41) && !turbo.applies(toVisit: 18) && !turbo.renorm)
        let turboMax = try Inkling2TailSkipConfig.parse("turbo-max")
        #expect(turboMax.applies(toVisit: 0) && turboMax.applies(toVisit: 47) && turboMax.firstRank == 6 && turboMax.renorm)

        var tailCfg = Inkling2TailSkipConfig(
            enabled: true, threshold: 0.05, firstRank: 4,
            visitMask: Inkling2TailSkipConfig.allVisitsMask, renorm: true
        )
        tailCfg.coldOnly = true
        let filtered = Inkling2TailSkipRouter.filterRows(
            selectedScores: [0.6, 0.3, 0.08, 0.02],
            selectedIndices: [0, 1, 2, 3],
            topK: 4,
            routeScale: 1.0,
            config: tailCfg,
            residentMask: [true, true, true, false]
        )
        #expect(filtered.indices == [0, 1, 2, -1])
        #expect(filtered.weights[3] == 0 && abs(filtered.weights.reduce(0, +) - 1.0) <= 1e-5)
        #expect(filtered.stats.coldSkippedSlots == 1)

        let model = try TinyModel.make(.inkling2Loop) as! Inkling2Model
        let cfg = Inkling2TailSkipConfig(
            enabled: true,
            threshold: 0.5,
            firstRank: 2,
            visitMask: Inkling2TailSkipConfig.allVisitsMask,
            renorm: true
        )
        let tokens: [Int32] = [5, 19, 42, 7, 88, 13, 64, 21, 9, 31, 100, 3, 150, 77, 12, 44]
        let metrics = Inkling2TailKLVerifier.evaluate(
            model: model,
            tokens: tokens,
            scoredPositions: [4, 8, 12],
            config: cfg
        )
        #expect(metrics.rowCount == 3)
        #expect(metrics.meanKL.isFinite && metrics.meanKL >= 0)
        #expect(metrics.stats.droppedSlots > 0)
        #expect(metrics.top1Agreement >= 0 && metrics.top1Agreement <= 1)
    }
}
