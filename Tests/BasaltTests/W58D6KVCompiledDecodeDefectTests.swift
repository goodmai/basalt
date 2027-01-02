import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

private final class CountingTraceHandle: CompiledTraceInvalidating {
    var invalidateCalls = 0

    func invalidate() {
        invalidateCalls += 1
    }
}

private final class CountingInvalidatingModule: Module {
    @ParameterInfo(key: "scale") var scale: MLXArray
    let trace = CountingTraceHandle()

    var invalidateCalls: Int { trace.invalidateCalls }

    init(scale: Float = 1.0) {
        self._scale.wrappedValue = MLXArray([scale])
        super.init()
        train(false)
    }
}

@Suite("W58D6KVCompiledDecodeDefectTests", .serialized)
struct W58D6KVCompiledDecodeDefectTests {
    static func maxAbsDiff(_ lhs: MLXArray, _ rhs: MLXArray) -> Float {
        let diff = MLX.abs(lhs.asType(.float32) - rhs.asType(.float32)).max()
        eval(diff)
        return diff.item(Float.self)
    }

    static func greedyToken(_ logits: MLXArray) -> Int32 {
        let last = logits.ndim == 3 ? logits[0, -1, 0...] : logits
        let token = argMax(last, axis: -1).asType(.int32)
        eval(token)
        return token.item(Int32.self)
    }

    static func makePositionalKV(startPos: Int, count: Int, heads: Int = 2, headDim: Int = 8, bias: Float = 0) -> (keys: MLXArray, values: MLXArray) {
        var kVals: [Float] = []
        var vVals: [Float] = []
        kVals.reserveCapacity(heads * count * headDim)
        vVals.reserveCapacity(heads * count * headDim)
        for h in 0 ..< heads {
            for t in 0 ..< count {
                let pos = startPos + t
                for d in 0 ..< headDim {
                    let val = bias + Float(h * 100 + pos * 10 + d) * 0.25
                    kVals.append(val)
                    vVals.append(-val - 0.5)
                }
            }
        }
        let shape = [1, heads, count, headDim]
        return (MLXArray(kVals, shape), MLXArray(vVals, shape))
    }

    @Test("CompiledStatefulDecode rejects external LMOutput.State and unsupported/checkpoint-armed caches")
    func compiledDecodeRejectsExternalStateAndUnsupportedCaches() throws {
        let desc = [CompiledStateTensorDescriptor(shape: [1, 4, 8], dtypeTag: "float32")]
        let shape = CompiledStatefulDecodeShapeState(batchSize: 1, tokenCount: 1, stateDescriptors: desc)
        var stateGuards = CompiledStatefulDecodeRuntimeGuards()
        stateGuards.hasExternalModelState = true
        #expect(
            CompiledStatefulDecodeEligibility.evaluate(
                CompiledStatefulDecodeRequest(family: .rwkv7, shape: shape, guards: stateGuards)
            ).rejection == .externalModelStateActive
        )
        var cacheGuards = CompiledStatefulDecodeRuntimeGuards()
        cacheGuards.hasUnsupportedCacheState = true
        #expect(
            CompiledStatefulDecodeEligibility.evaluate(
                CompiledStatefulDecodeRequest(family: .qwen35Hybrid, shape: shape, guards: cacheGuards)
            ).rejection == .unsupportedCacheState
        )

        let model = try TinyModel.make(.rwkv7)
        model.train(false)
        let cache = try model.newCache(parameters: nil)
        let prompt = MLXArray([Int32(1), 2, 3]).reshaped(1, 3)
        eval(model(LMInput.Text(tokens: prompt), cache: cache, state: nil).logits)
        let harness = CompiledStatefulDecodeStep(initialEpoch: 1)
        let stepRes = harness.decodeModelStep(
            model: model,
            tokens: MLXArray([Int32(4)]).reshaped(1, 1),
            cache: cache,
            state: LMOutput.State(),
            options: CompiledStatefulStepOptions(family: .rwkv7, epoch: 1)
        )
        #expect(!stepRes.executedCompiled)
        #expect(stepRes.rejectionReason == .externalModelStateActive)
    }

    @Test("CompiledStatefulDecode advances XLSTMLayerCache offsets on replay and fails closed on armed/custom caches")
    func compiledDecodeAdvancesXLSTMAndRejectsArmedCaches() throws {
        let compiled = try TinyModel.make(.xlstm)
        let eager = try TinyModel.make(.xlstm)
        compiled.train(false)
        eager.train(false)
        eval(compiled, eager)
        let (cCache, eCache) = (try compiled.newCache(parameters: nil), try eager.newCache(parameters: nil))
        let prompt = MLXArray([Int32(2), 5, 9, 14]).reshaped(1, 4)
        let harness = CompiledStatefulDecodeStep(initialEpoch: 1, returnUpdatedState: true)
        let opts = CompiledStatefulStepOptions(family: .aldersonState, epoch: 1)
        let cPre = harness.decodeModelStep(model: compiled, tokens: prompt, cache: cCache, state: nil, options: opts)
        let ePre = eager(LMInput.Text(tokens: prompt), cache: eCache, state: nil)
        eval(cPre.output.logits, ePre.logits)
        var tok = Self.greedyToken(ePre.logits)
        for _ in 0 ..< 4 {
            let input = MLXArray([tok]).reshaped(1, 1)
            let cOut = harness.decodeModelStep(model: compiled, tokens: input, cache: cCache, state: nil, options: opts)
            let eOut = eager(LMInput.Text(tokens: input), cache: eCache, state: nil)
            eval(cOut.output.logits, eOut.logits)
            #expect(cOut.executedCompiled)
            #expect(cCache.map(\.offset) == eCache.map(\.offset))
            #expect(Self.maxAbsDiff(cOut.output.logits, eOut.logits) < 1e-4)
            tok = Self.greedyToken(eOut.logits)
        }

        let armedNemotron = NemotronMambaCache()
        armedNemotron.armRewind()
        let armedGDN = Qwen4GDNCache()
        armedGDN.pushCheckpoint()
        let armedKDA = AliceAIKDACache()
        armedKDA.pushCheckpoint()
        let armedLinear = GigaChat4LinearCache()
        armedLinear.recordCheckpoint(convState: nil, recurrentState: nil, offset: 1)
        #expect(CompiledRecurrentStateBox.hasUnsupportedCacheState(in: [armedNemotron]))
        #expect(CompiledRecurrentStateBox.hasUnsupportedCacheState(in: [armedGDN]))
        #expect(CompiledRecurrentStateBox.hasUnsupportedCacheState(in: [armedKDA]))
        #expect(CompiledRecurrentStateBox.hasUnsupportedCacheState(in: [armedLinear]))
        #expect(CompiledRecurrentStateBox.hasUnsupportedCacheState(in: [FastWeightLayerCache(chunkSize: 4, slotCount: 2)]))
        #expect(!CompiledRecurrentStateBox.hasUnsupportedCacheState(in: [XLSTMLayerCache(), GigaChat4LinearCache(), AliceAIKDACache()]))
        #expect(CompiledRecurrentStateBox.classifyCache(GigaChat4LinearCache()) == .recurrent)
        #expect(CompiledRecurrentStateBox.classifyCache(Inkling2FP8KVCache()) == .attentionKV)
        #expect(CompiledRecurrentStateBox.classifyCache(MuseGlimmerSWACache(window: 16)) == .attentionKV)
    }

    @Test("CompiledStatefulDecode epoch bump still invalidates module traces when compiledFn is nil")
    func compiledDecodeEpochBumpInvalidatesWhenTraceCleared() throws {
        Device.withDefaultDevice(.cpu) {
            let tracked = CountingInvalidatingModule(scale: 2.0)
            let box = CompiledRecurrentStateBox(states: [MLXArray([Float(1.0)])])
            let harness = CompiledStatefulDecodeStep(stateBox: box, initialEpoch: 1)
            let prog = PureStatefulProgram(trackedModules: [tracked]) { args, states in
                let next = states[0] + args[0] * tracked.scale
                return ([next], [next])
            }
            let first = harness.executePureStep(
                inputs: [MLXArray([Float(3.0)])],
                options: CompiledStatefulStepOptions(family: .aldersonState, epoch: 1),
                program: prog
            )
            #expect(first.executedCompiled)
            harness.invalidate()
            #expect(!harness.hasCompiledTrace)
            #expect(tracked.invalidateCalls == 0)

            let second = harness.executePureStep(
                inputs: [MLXArray([Float(3.0)])],
                options: CompiledStatefulStepOptions(family: .aldersonState, epoch: 2),
                program: prog
            )
            #expect(second.executedCompiled)
            #expect(harness.compiledEpoch == 2)
            #expect(tracked.invalidateCalls == 1)
        }
    }
}

extension W58D6KVCompiledDecodeDefectTests {
    @Test("LastKVSelectiveRetentionCache restores (metaState, state) onto non-empty caches of same or different length")
    func lastKVRetentionNonEmptyMetaStateRestoreAndZeroDimGuard() throws {
        let config = try LastKVSelectiveRetentionConfig(sinkCount: 2, recentWindow: 3, maxBudget: 8)
        let source = LastKVSelectiveRetentionCache(config: config)
        let kv14 = Self.makePositionalKV(startPos: 0, count: 14)
        _ = source.update(keys: kv14.keys, values: kv14.values)
        #expect(source.storedCount == 8 && source.evictedCount == 6 && source.compactionCount == 1)

        let diffTarget = LastKVSelectiveRetentionCache(config: config)
        let kv4 = Self.makePositionalKV(startPos: 0, count: 4)
        _ = diffTarget.update(keys: kv4.keys, values: kv4.values)
        diffTarget.metaState = source.metaState
        #expect(diffTarget.storedCount == 4 && diffTarget.offset == 4)
        diffTarget.state = source.state
        #expect(diffTarget.offset == source.offset && diffTarget.evictedCount == source.evictedCount)
        #expect(diffTarget.compactionCount == source.compactionCount && diffTarget.retainedPositions == source.retainedPositions)

        let sameTarget = LastKVSelectiveRetentionCache(config: config)
        let kv8 = Self.makePositionalKV(startPos: 0, count: 8)
        _ = sameTarget.update(keys: kv8.keys, values: kv8.values)
        sameTarget.metaState = source.metaState
        sameTarget.state = source.state
        #expect(sameTarget.offset == source.offset && sameTarget.evictedCount == source.evictedCount)
        #expect(sameTarget.compactionCount == source.compactionCount && sameTarget.retainedPositions == source.retainedPositions)

        let trimTarget = LastKVSelectiveRetentionCache(config: config)
        _ = trimTarget.update(keys: kv4.keys, values: kv4.values)
        trimTarget.metaState = source.metaState
        #expect(trimTarget.trim(1) == 1)
        trimTarget.state = source.state
        #expect(trimTarget.evictedCount == 0 && trimTarget.compactionCount == 0)

        let beforeOffset = trimTarget.offset
        let zeroHeads = MLXArray.zeros([1, 0, 2, 8], type: Float.self)
        _ = trimTarget.update(keys: zeroHeads, values: zeroHeads)
        #expect(trimTarget.offset == beforeOffset)
    }

    @Test("Custom KVCache wrappers classify consistently across HybridPrefixSnapshot, DiskStore, RecurrentStateInspector, and cacheIsHybrid")
    func customKVCacheClassificationAcrossAllFourSites() async throws {
        let gigaLinear = GigaChat4LinearCache()
        gigaLinear[0] = MLXArray.ones([1, 4, 8], type: Float.self)
        let snap = PromptCache([gigaLinear, KVCacheSimple()]).snapshot(at: 12, state: nil)
        #expect(snap.layers[0].offset == 12)

        let diskDir = FileManager.default.temporaryDirectory.appendingPathComponent("basalt-w58d6-disk-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: diskDir) }
        var diskStore = PromptCacheDiskStore(directory: diskDir, byteQuota: 16 << 20, retentionDays: 1)
        let sashPolicy = try LumineSASHPolicy(
            timescales: try LumineSASHTimescales(anchorTokenLimit: 8),
            highWatermarkTokens: 64,
            targetResidentTokens: 32,
            maxBudgetBytes: ByteCount(1 << 20),
            bytesPerTokenEstimate: 1024
        )
        let unpersistable: [any KVCache] = [
            GigaChat4LinearCache(),
            Inkling2FP8KVCache(),
            Inkling2ZeroWrapSWACache(window: 16),
            MuseGlimmerSWACache(window: 16),
            LumineSASHKVCache(policy: sashPolicy),
            K2V1TwoTierKVCache(),
            NestedBitPlaneKVCache(),
        ]
        for layer in unpersistable {
            #expect(diskStore.store(fingerprint: "fp", model: "m", namespace: "ns", tokens: [1, 2, 3], cache: PromptCache([layer])) == nil)
        }

        let fp8 = Inkling2FP8KVCache()
        let zeroWrap = Inkling2ZeroWrapSWACache(window: 16)
        let qsa = Qwen4QSACache()
        let mirage = MirageKVCache()
        let sash = LumineSASHKVCache(policy: sashPolicy)
        let dflash = DFlashRingKVCache(layers: 1, ringSize: 16, kvHeads: 2, headDim: 16, hiddenSize: 32, window: 8)
        let kv = Self.makePositionalKV(startPos: 0, count: 4, heads: 2, headDim: 16)
        _ = fp8.update(keys: kv.keys, values: kv.values)
        _ = zeroWrap.update(keys: kv.keys, values: kv.values)
        _ = qsa.update(keys: kv.keys, values: kv.values)
        _ = mirage.update(keys: kv.keys, values: kv.values)
        _ = sash.update(keys: kv.keys, values: kv.values)
        let attnHealth = RecurrentStateInspector.inspect([fp8, zeroWrap, qsa, mirage, sash, dflash])
        #expect(attnHealth.layers.isEmpty)

        let linearHealth = RecurrentStateInspector.inspect([gigaLinear])
        try #require(linearHealth.layers.count == 1)
        #expect(linearHealth.layers[0].cacheKind == "linear")

        let qwenEngine = try await TinyModel.engine(.qwen35, promptCacheBytes: 1 << 22)
        let qwenContainer = try #require(await qwenEngine.container)
        let qwenEpoch = await qwenEngine.modelEpoch
        _ = await qwenEngine.cacheIsHybrid(qwenContainer, epoch: qwenEpoch)
        #expect(await qwenEngine.modelHasRecurrentState == true)
    }
}

extension W58D6KVCompiledDecodeDefectTests {
    @Test("Forked K2V1TwoTierKVCache, NestedBitPlaneKVCache, AliceAIKDACache, and GigaChat4LinearCache isolate SECRET_A and SECRET_B")
    func forkedCustomCachesPreventCrossBranchAliasing() throws {
        let prefix32 = Self.makePositionalKV(startPos: 0, count: 4, heads: 2, headDim: 32, bias: 0)
        let k2v1Base = K2V1TwoTierKVCache(config: .defaultUnified)
        _ = k2v1Base.update(keys: prefix32.keys, values: prefix32.values)
        let baseSnapK = contiguous(k2v1Base.state[0])
        eval(baseSnapK)
        let k2v1A = try #require(k2v1Base.copy() as? K2V1TwoTierKVCache)
        let k2v1B = try #require(k2v1Base.copy() as? K2V1TwoTierKVCache)
        let secA32 = Self.makePositionalKV(startPos: 4, count: 4, heads: 2, headDim: 32, bias: 200)
        let secB32 = Self.makePositionalKV(startPos: 4, count: 4, heads: 2, headDim: 32, bias: -200)
        _ = k2v1A.update(keys: secA32.keys, values: secA32.values)
        _ = k2v1B.update(keys: secB32.keys, values: secB32.values)
        #expect(k2v1Base.offset == 4 && Self.maxAbsDiff(k2v1Base.state[0], baseSnapK) == 0)
        let k2v1ATail = k2v1A.state[0][0..., 0..., 4 ..< 8, 0...].mean()
        let k2v1BTail = k2v1B.state[0][0..., 0..., 4 ..< 8, 0...].mean()
        eval(k2v1ATail, k2v1BTail)
        #expect(k2v1ATail.item(Float.self) > 50 && k2v1BTail.item(Float.self) < -50)

        let prefix128 = Self.makePositionalKV(startPos: 0, count: 4, heads: 2, headDim: 128, bias: 0)
        let nestedBase = NestedBitPlaneKVCache(initialBits: .bit4)
        _ = nestedBase.update(keys: prefix128.keys, values: prefix128.values)
        let nestedSnapK = contiguous(nestedBase.state[0])
        eval(nestedSnapK)
        let nestedA = try #require(nestedBase.copy() as? NestedBitPlaneKVCache)
        let nestedB = try #require(nestedBase.copy() as? NestedBitPlaneKVCache)
        let secA128 = Self.makePositionalKV(startPos: 4, count: 4, heads: 2, headDim: 128, bias: 200)
        let secB128 = Self.makePositionalKV(startPos: 4, count: 4, heads: 2, headDim: 128, bias: -200)
        _ = nestedA.update(keys: secA128.keys, values: secA128.values)
        _ = nestedB.update(keys: secB128.keys, values: secB128.values)
        #expect(nestedBase.offset == 4 && Self.maxAbsDiff(nestedBase.state[0], nestedSnapK) < 1e-5)
        let nestedATail = nestedA.state[0][0..., 0..., 4 ..< 8, 0...].mean()
        let nestedBTail = nestedB.state[0][0..., 0..., 4 ..< 8, 0...].mean()
        eval(nestedATail, nestedBTail)
        #expect(nestedATail.item(Float.self) > 50 && nestedBTail.item(Float.self) < -50)

        let kda = AliceAIKDACache()
        kda[0] = MLXArray.ones([1, 2, 4], type: Float.self)
        let kdaCopy = try #require(kda.copy() as? AliceAIKDACache)
        #expect(kdaCopy[0] !== kda[0])

        let linear = GigaChat4LinearCache()
        linear[0] = MLXArray.ones([1, 2, 4], type: Float.self)
        let linearCopy = try #require(linear.copy() as? GigaChat4LinearCache)
        #expect(linearCopy[0] !== linear[0])
    }

    @Test("KVPrefetchCoordinator invalidates drained generations and handles cancelled staging waiters without deadlock")
    func kvPrefetchCoordinatorDrainAndCancellationSafety() async throws {
        let coordinator = KVPrefetchCoordinator(initialCapacity: 32)
        await coordinator.schedulePrefetch(layer: 0) { buf in
            for i in 0 ..< 8 { buf[i] = UInt8(i + 10) }
            return 8
        }
        await coordinator.drain()
        #expect(try await coordinator.awaitReady(forLayer: 0) == nil)

        await coordinator.schedulePrefetch(layer: 1) { buf in
            for i in 0 ..< 4 { buf[i] = UInt8(42 + i) }
            return 4
        }
        let first = try #require(await coordinator.awaitReady(forLayer: 1))
        #expect(first == [42, 43, 44, 45])

        let cancelledWaiter = Task {
            await coordinator.schedulePrefetch(layer: 2) { buf in
                if buf.isEmpty { buf = [9] } else { buf[0] = 9 }
                return 1
            }
        }
        cancelledWaiter.cancel()
        await cancelledWaiter.value
        await coordinator.releaseStaging()
        await coordinator.drain()
        let stats = await coordinator.stats
        #expect(stats.drainedCount == 2)
    }

    @Test("K2V1DiskStore clone isolates pre-append length and preserves independent files")
    func k2v1DiskStoreCloneIsolatesAppends() async throws {
        let layout = K2V1TokenRecordLayout(kvHeads: 2, headDim: 32)
        let store = try K2V1DiskStore(layout: layout, config: .defaultDisk)
        let makeChunk = { (val: Int8, tokens: Int) -> K2V1DiskHostChunk in
            K2V1DiskHostChunk(
                kCodes: [Int8](repeating: val, count: layout.kvHeads * tokens * layout.headDim),
                kScales: [UInt16](repeating: 0x3C00, count: layout.kvHeads * tokens * layout.groupsPerHead),
                vCodes: [Int8](repeating: -val, count: layout.kvHeads * tokens * layout.headDim),
                vScales: [UInt16](repeating: 0x3C00, count: layout.kvHeads * tokens * layout.groupsPerHead),
                tokenCount: tokens
            )
        }
        try await store.appendChunk(startPos: 0, chunk: makeChunk(7, 4), commit: true)
        let cloned = try await store.clone()
        try await store.appendChunk(startPos: 4, chunk: makeChunk(21, 4), commit: true)
        let origStats = await store.stats()
        let cloneStats = await cloned.stats()
        #expect(origStats.diskLength == 8 && cloneStats.diskLength == 4)
        let cloneSlab = try await cloned.readSlab(start: 0, length: 4)
        #expect(cloneSlab.kCodes.allSatisfy { $0 == 7 })
        await cloned.close()
        await store.close()
    }
}

extension W58D6KVCompiledDecodeDefectTests {
    @Test("Qwen4MFlashKVStore validates prepareWrite bounds and clears -2 miss sentinels after hot-pool overflow")
    func mflashKVBoundsAndSentinelRecovery() throws {
        var cfg = MFlashKVConfig(
            layerCount: 1,
            maxCells: 32,
            hotCellsRequested: 8,
            layout: MFlashKVLayout(blockCells: 4, kRowBytes: 16, vRowBytes: 16)
        )
        cfg.sinkBlocks = 0
        cfg.minimumHotBlocks = 2
        let store = try Qwen4MFlashKVStore(config: cfg)
        defer { store.close() }

        #expect(throws: BasaltError.self) { _ = try store.prepareWrite(layer: 0, pos0: -1, count: 4) }
        #expect(throws: BasaltError.self) { _ = try store.prepareWrite(layer: 0, pos0: 30, count: 4) }
        #expect(throws: BasaltError.self) { _ = try store.prepareWrite(layer: 0, pos0: Int.max, count: 4) }
        #expect(throws: BasaltError.self) { _ = try store.prepareWrite(layer: 0, pos0: 0, count: 12) }

        let k = MLXArray.ones([1, 1, 8, 4], type: Float.self)
        let v = MLXArray.ones([1, 1, 8, 4], type: Float.self)
        for start in [0, 8] {
            let wmap = try store.prepareWrite(layer: 0, pos0: start, count: 8)
            store.writeHotCells(layer: 0, wmap: wmap, keys: k, values: v)
        }
        try store.flushLayer(0)
        store.resetLayer(0, clearDiskFlags: false)

        var tooMany: [Int32] = [0, 4, 8]
        #expect(throws: BasaltError.self) {
            try store.resolveQids(
                MFlashResolveOptions(layer: 0, tokenCount: 1, pos0: 15, budget: 3, initIdentityIfSmall: false, newEpoch: true),
                qids: &tooMany
            )
        }
        #expect(store.layers[0].blkToSlot.allSatisfy { $0 != -2 })

        var validQids: [Int32] = [0, 4, 9999]
        try store.resolveQids(
            MFlashResolveOptions(layer: 0, tokenCount: 1, pos0: 15, budget: 3, initIdentityIfSmall: false, newEpoch: true),
            qids: &validQids
        )
        #expect(validQids[0] >= 0 && validQids[1] >= 0 && validQids[2] == -1)
    }

    @Test("PromptCacheDeltaChainDiskStore rejects corrupt slot metadata without trapping and purges tampered .meta.json chains")
    func deltaChainCorruptSlotValidationAndTamperedMetaPurge() async throws {
        let dummy = materialize(MLXArray.zeros([1, 2, 2, 4], type: Float.self))
        let corruptSlots: [DeltaChainSlotSnapshot] = [
            DeltaChainSlotSnapshot(kind: "ArraysCache", isGrowing: false, isSnapshotOnly: true, offset: 2, metaState: ["-3", "0"], arrays: [dummy]),
            DeltaChainSlotSnapshot(kind: "ArraysCache", isGrowing: false, isSnapshotOnly: true, offset: 2, metaState: ["2", "-1"], arrays: [dummy]),
            DeltaChainSlotSnapshot(kind: "MambaCache", isGrowing: false, isSnapshotOnly: true, offset: 2, metaState: ["4", "3"], arrays: [dummy]),
            DeltaChainSlotSnapshot(kind: "QuantizedKVCache", isGrowing: true, isSnapshotOnly: false, offset: 2, metaState: ["0", "2", "0", "4"], arrays: []),
            DeltaChainSlotSnapshot(kind: "RotatingKVCache", isGrowing: false, isSnapshotOnly: true, offset: 2, metaState: ["0", "0", "0", "2", "0"], arrays: []),
        ]
        for slot in corruptSlots {
            let snap = PromptCacheDeltaSnapshot(slots: [slot], drafter: nil)
            #expect(throws: PromptCacheDeltaChainError.self) { _ = try snap.instantiateCache() }
        }

        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("basalt-w58d6-dc-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = PromptCacheDeltaChainDiskStore(directory: dir, byteQuota: 32 << 20, maxDeltaChain: 4)
        let model = try TinyModel.make(.qwen3Small)
        let layers = try model.newCache(parameters: nil)
        eval(model(MLXArray([Int32(1), 2, 3, 4])[.newAxis], cache: layers))
        _ = try await store.save(tokens: [1, 2, 3, 4], fingerprint: "fp", namespace: "ns", snapshot: try PromptCacheDeltaSnapshot.capture(cache: layers))
        eval(model(MLXArray([Int32(5), 6])[.newAxis], cache: layers))
        let delta = try #require(try await store.save(tokens: [1, 2, 3, 4, 5, 6], fingerprint: "fp", namespace: "ns", snapshot: try PromptCacheDeltaSnapshot.capture(cache: layers)))
        #expect(delta.isDelta)
        let metaURL = dir.appendingPathComponent("\(delta.entryId).meta.json")
        try Data("{broken-json".utf8).write(to: metaURL)

        let restored = try #require(try await store.restore(for: [1, 2, 3, 4, 5, 6], fingerprint: "fp", namespace: "ns"))
        #expect(restored.usableTokens == 4)
        #expect(try await store.stats().entryCount == 1)
    }

    @Test("GenerationPlan.baseCacheNamespace honors X-Cache-Store: off and BoundarySnapshotStore validates lengths and parent topology")
    func baseNamespaceNoStoreAndBoundarySnapshotValidation() throws {
        let req = GenerationRequest(prompt: "hello", maxTokens: 8).withCacheKey("session-k")
        var settings = GenerationPlan.Settings()
        settings.sharedALoRAKV = true
        settings.cacheStorePolicy = .allow
        #expect(GenerationPlan.baseCacheNamespace(req, settings, cacheEnabled: true, media: .text, sameEpoch: true) != nil)
        settings.cacheStorePolicy = .noStore
        #expect(GenerationPlan.baseCacheNamespace(req, settings, cacheEnabled: true, media: .text, sameEpoch: true) == nil)

        let store = BoundarySnapshotStore(policy: BoundarySnapshotPolicy(blockSize: 4, enableDeltaKV: true))
        let shortLayer = KVCacheSimple()
        let kv4 = Self.makePositionalKV(startPos: 0, count: 4)
        _ = shortLayer.update(keys: kv4.keys, values: kv4.values)
        #expect(store.capture(namespace: "ns", tokens: [1, 2, 3, 4, 5, 6, 7, 8], cache: [shortLayer]) == nil)
        #expect(store.stats.snapshotCount == 0)

        let gigaLayer = GigaChat4LinearCache()
        gigaLayer[0] = MLXArray.ones([1, 2, 4], type: Float.self)
        let gigaKey = try #require(store.capture(namespace: "giga", tokens: [1, 2, 3, 4], cache: [gigaLayer]))
        let restoredGiga = try #require(store.restoreLongestPrefix(namespace: "giga", tokens: [1, 2, 3, 4]))
        #expect(restoredGiga.key == gigaKey && restoredGiga.layers.first?.offset == 4)

        let k1 = try #require(store.capture(namespace: "topo", tokens: [1, 2, 3, 4], cache: [shortLayer]))
        #expect(k1.boundaryOffset == 4)
        let full8A = KVCacheSimple()
        let full8B = KVCacheSimple()
        let kv8 = Self.makePositionalKV(startPos: 0, count: 8)
        _ = full8A.update(keys: kv8.keys, values: kv8.values)
        _ = full8B.update(keys: kv8.keys, values: kv8.values)
        let k2 = try #require(store.capture(namespace: "topo", tokens: [1, 2, 3, 4, 5, 6, 7, 8], cache: [full8A, full8B]))
        let restored2 = try #require(store.restoreLongestPrefix(namespace: "topo", tokens: [1, 2, 3, 4, 5, 6, 7, 8]))
        #expect(restored2.key == k2 && restored2.layers.count == 2 && restored2.layers[0].offset == 8 && restored2.layers[1].offset == 8)
    }
}
