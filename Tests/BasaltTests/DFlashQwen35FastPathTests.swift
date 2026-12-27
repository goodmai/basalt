@testable import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@Suite("DFlash Qwen3.5 Fast Path: Zero-Copy Ring KV, GPU Mask, Sliding/Full Layer Types, and Compiled Draft Parity (#228)", .serialized)
struct DFlashQwen35FastPathTests {
    @Test("DFlash config loader parses sliding_window, use_sliding_window, and mixed sliding/full layer_types matching z-lab/Qwen3.5-4B-DFlash")
    func parsesSlidingWindowAndMixedLayerTypes() throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "dflash-cfg-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let target = try TinyModel.make(.qwen35)
        let hidden = Self.inferredHidden(target)
        var refCfg = DFlash2Config(
            hiddenSize: hidden, numHiddenLayers: 2, numAttentionHeads: 4,
            blockSize: 16, maskTokenId: 1, targetLayerIds: [0, 1]
        )
        refCfg.numKeyValueHeads = 2
        refCfg.intermediateSize = hidden * 2
        refCfg.headDimOverride = 32
        refCfg.targetHiddenSize = hidden
        let refDraft = DFlash2DraftModel(refCfg)
        let flat = Dictionary(uniqueKeysWithValues: refDraft.parameters().flattened().map { ($0.0, $0.1.asType(.bfloat16)) })
        try save(arrays: flat, url: dir.appending(component: "model.safetensors"))

        let json: [String: Any] = [
            "hidden_size": hidden,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "intermediate_size": hidden * 2,
            "head_dim": 32,
            "sliding_window": 4096,
            "use_sliding_window": true,
            "layer_types": ["sliding_attention", "full_attention"],
            "dflash_config": [
                "block_size": 16,
                "mask_token_id": 1,
                "target_layer_ids": [0, 1],
            ],
        ]
        try JSONSerialization.data(withJSONObject: json).write(to: dir.appending(component: "config.json"))

        let loaded = try #require(
            try DFlashSidecarAdapter.loadFromDirectory(dir, rootDir: dir, target: target, useSmallM: false)
        )
        let adapter = try #require(DFlashAuxTargetModel.extractAdapter(from: loaded.drafter))
        #expect(adapter.draftModel.config.attentionWindow == 4096)
        #expect(adapter.draftModel.config.ringSize == 4112)
        #expect(adapter.draftModel.config.layerTypes == ["sliding_attention", "full_attention"])
        #expect(!adapter.draftModel.layers[0].attention.isFullAttention)
        #expect(adapter.draftModel.layers[1].attention.isFullAttention)

        let ring = adapter.draftModel.makeRingCache()
        #expect(ring.window == 4096)
        #expect(ring.ringSize == 4112)
        #expect(ring.fullAttentionLayers == [1])
    }

    @Test("Vectorized GPU DFlashAttention.blockAttentionMask matches scalar reference across sliding, floor, causal, and full-attention cases")
    func vectorizedBlockAttentionMaskMatchesReference() {
        let cases: [(block: Int, ctx: Int, offset: Int, floor: Int, window: Int, causal: Bool, full: Bool)] = [
            (8, 12, 12, 0, 32, false, false),
            (8, 31, 40, 0, 32, false, false),
            (8, 31, 40, 12, 32, true, false),
            (8, 40, 40, 0, 32, false, true),
            (8, 40, 40, 5, 32, true, true),
            (4, 0, 0, 0, 16, true, false),
        ]
        for tc in cases {
            let spec = DFlashAttention.BlockMaskSpec(
                blockLen: tc.block, ctxLen: tc.ctx, queryOffset: tc.offset,
                floorPos: tc.floor, window: tc.window,
                causalWithinBlock: tc.causal, isFullAttention: tc.full, dtype: .float32
            )
            let mode = DFlashAttention.blockAttentionMask(spec)
            let expected = Self.scalarReferenceMask(spec)
            if expected.allSatisfy({ $0 }) {
                if case .none = mode { continue }
                Issue.record("Expected .none mask for all-allowed case \(tc)")
            } else if case .array(let maskArr) = mode {
                eval(maskArr)
                let vals = maskArr.asArray(Float.self)
                #expect(vals.count == expected.count)
                for idx in expected.indices {
                    let ok = expected[idx] ? (vals[idx] == 0) : (vals[idx] == -Float.infinity)
                    #expect(ok, "case=\(tc) idx=\(idx) val=\(vals[idx])")
                }
            } else {
                Issue.record("Expected .array mask for constrained case \(tc)")
            }
        }
    }
}

extension DFlashQwen35FastPathTests {
    @Test("DFlashRingKVCache zero-copy scratch tail, >272 linear compaction, >64 rowLog coalescing, and full-attention retention preserve K, V, and rowLog")
    func ringCacheScratchTailCompactionAndRowLogParity() throws {
        var ringCfg = DFlashRingKVCache.Configuration(
            layers: 2, ringSize: 32, kvHeads: 2, headDim: 8, hiddenSize: 16, window: 24
        )
        ringCfg.fullAttentionLayers = [1]
        let ring = DFlashRingKVCache(ringCfg)
        var expectedK: [[MLXArray]] = [[], []]
        var expectedV: [[MLXArray]] = [[], []]
        var expectedRows: [MLXArray] = []

        var pos = 0
        for round in 0 ..< 160 {
            let chunk = (round % 3) + 1
            let rows = MLXRandom.normal([chunk, 16], key: MLXRandom.key(UInt64(29500 + round))).asType(.float16)
            ring.writeRowLog(hiddenNormRows: rows, startPos: pos)
            expectedRows.append(rows)
            for layer in 0 ..< 2 {
                let k = MLXRandom.normal([1, 2, chunk, 8], key: MLXRandom.key(UInt64(29600 + round * 4 + layer))).asType(.bfloat16)
                let v = MLXRandom.normal([1, 2, chunk, 8], key: MLXRandom.key(UInt64(29700 + round * 4 + layer))).asType(.bfloat16)
                ring.writeLinearRows(layer: layer, keys: k, values: v, startPos: pos)
                expectedK[layer].append(k)
                expectedV[layer].append(v)
            }
            pos += chunk
            ring.advancePosition(to: pos)

            let kBlk = MLXRandom.normal([1, 2, 4, 8], key: MLXRandom.key(UInt64(29800 + round))).asType(.bfloat16)
            let vBlk = MLXRandom.normal([1, 2, 4, 8], key: MLXRandom.key(UInt64(29900 + round))).asType(.bfloat16)
            let slid = ring.readWindowedKVWithBlock(layer: 0, anchorPos: pos, kBlk: kBlk, vBlk: vBlk)
            let full = ring.readWindowedKVWithBlock(layer: 1, anchorPos: pos, kBlk: kBlk, vBlk: vBlk)
            #expect(slid.ctxLen == min(pos, 23))
            #expect(full.ctxLen == pos)
            #expect(slid.keys.dim(2) == slid.ctxLen + 4)
            #expect(full.keys.dim(2) == pos + 4)
        }
        #expect(pos > 300)

        let allK0 = concatenated(expectedK[0], axis: 2)
        let allV0 = concatenated(expectedV[0], axis: 2)
        let allK1 = concatenated(expectedK[1], axis: 2)
        let allV1 = concatenated(expectedV[1], axis: 2)
        let (gotK0, gotV0) = ring.readWindowedKV(layer: 0, anchorPos: pos)
        let (gotK1, gotV1) = ring.readWindowedKV(layer: 1, anchorPos: pos)
        eval(allK0, allV0, allK1, allV1, gotK0, gotV0, gotK1, gotV1)
        let refK0 = allK0[0..., 0..., (pos - 23) ..< pos, 0...]
        let refV0 = allV0[0..., 0..., (pos - 23) ..< pos, 0...]
        #expect(abs(gotK0.asType(.float32) - refK0.asType(.float32)).max().item(Float.self) == 0)
        #expect(abs(gotV0.asType(.float32) - refV0.asType(.float32)).max().item(Float.self) == 0)
        #expect(abs(gotK1.asType(.float32) - allK1.asType(.float32)).max().item(Float.self) == 0)
        #expect(abs(gotV1.asType(.float32) - allV1.asType(.float32)).max().item(Float.self) == 0)

        let allLog = concatenated(expectedRows, axis: 0)
        let tailCount = 24
        let gatheredLog = ring.gatherRowLog(startPos: pos - tailCount, count: tailCount)
        let refLog = allLog[(pos - tailCount) ..< pos, 0...]
        eval(gatheredLog, refLog)
        #expect(abs(gatheredLog.asType(.float32) - refLog.asType(.float32)).max().item(Float.self) == 0)
    }

    @Test("DFlashRingKVCache copy, state/metaState roundtrip, and DFlash2LineageStash preserve full-attention buffers and decline incomplete stashes (H1)")
    func fullAttentionCopyStateRoundtripAndStashGuard() throws {
        var ringCfg = DFlashRingKVCache.Configuration(
            layers: 2, ringSize: 16, kvHeads: 2, headDim: 8, hiddenSize: 16, window: 12
        )
        ringCfg.fullAttentionLayers = [1]
        let ring = DFlashRingKVCache(ringCfg)
        let k0 = MLXRandom.normal([1, 2, 40, 8], key: MLXRandom.key(29101)).asType(.bfloat16)
        let v0 = MLXRandom.normal([1, 2, 40, 8], key: MLXRandom.key(29102)).asType(.bfloat16)
        let k1 = MLXRandom.normal([1, 2, 40, 8], key: MLXRandom.key(29103)).asType(.bfloat16)
        let v1 = MLXRandom.normal([1, 2, 40, 8], key: MLXRandom.key(29104)).asType(.bfloat16)
        ring.writeLinearRows(layer: 0, keys: k0, values: v0, startPos: 0)
        ring.writeLinearRows(layer: 1, keys: k1, values: v1, startPos: 0)
        ring.advancePosition(to: 40)

        let copied = try #require(ring.copy() as? DFlashRingKVCache)
        let extraK = MLXRandom.normal([1, 2, 4, 8], key: MLXRandom.key(29105)).asType(.bfloat16)
        let extraV = MLXRandom.normal([1, 2, 4, 8], key: MLXRandom.key(29106)).asType(.bfloat16)
        ring.writeLinearRows(layer: 1, keys: extraK, values: extraV, startPos: 40)
        ring.advancePosition(to: 44)
        let srcFull = ring.readWindowedKV(layer: 1, anchorPos: 44)
        let cpyFull = copied.readWindowedKV(layer: 1, anchorPos: 40)
        eval(srcFull.keys, cpyFull.keys, k1, extraK)
        #expect(srcFull.keys.dim(2) == 44)
        #expect(cpyFull.keys.dim(2) == 40)
        #expect(abs(cpyFull.keys.asType(.float32) - k1.asType(.float32)).max().item(Float.self) == 0)

        let savedMeta = copied.metaState
        let savedState = copied.state
        #expect(copied.readWindowedKV(layer: 1, anchorPos: 40).keys.dim(2) == 40)
        let restoredA = DFlashRingKVCache(ringCfg)
        restoredA.metaState = savedMeta
        restoredA.state = savedState
        let restoredB = DFlashRingKVCache(ringCfg)
        restoredB.state = savedState
        restoredB.metaState = savedMeta
        #expect(restoredA.readWindowedKV(layer: 1, anchorPos: 40).keys.dim(2) == 40)
        #expect(restoredB.readWindowedKV(layer: 1, anchorPos: 40).keys.dim(2) == 40)

        let stash = DFlash2LineageStash(stashMax: 4)
        let longTokens = Array(0 ..< 40)
        let logRows = MLXRandom.normal([40, 16], key: MLXRandom.key(29107)).asType(.float16)
        copied.writeRowLog(hiddenNormRows: logRows, startPos: 0)
        stash.noteTokens(longTokens, startPos: 0)
        stash.noteContextUpdated(throughPos: 40)
        _ = stash.beginRequest(tokenIDs: Array(100 ..< 120), resume: 10, ringCache: copied) { _, _ in }
        let declined = stash.beginRequest(tokenIDs: longTokens, resume: 40, ringCache: copied) { _, _ in
            Issue.record("Must decline incomplete full-attention stash restore")
        }
        #expect(!declined.restoredFromStash)
        #expect(declined.activeFloor == 40)
    }
}

extension DFlashQwen35FastPathTests {
    @Test("DFlash2LineageStash declines missing-suffix full-attention restore and succeeds when full suffix is logged (R2-M1)")
    func fullAttentionStashRequiresCoverageThroughResume() {
        var ringCfg = DFlashRingKVCache.Configuration(
            layers: 2, ringSize: 16, kvHeads: 2, headDim: 8, hiddenSize: 16, window: 12
        )
        ringCfg.fullAttentionLayers = [1]
        let ring = DFlashRingKVCache(ringCfg)
        let stash = DFlash2LineageStash(stashMax: 4)
        let tokensA = Array(0 ..< 12)
        let partialRows = MLXRandom.normal([8, 16], key: MLXRandom.key(29150)).asType(.float16)
        ring.writeRowLog(hiddenNormRows: partialRows, startPos: 0)
        stash.noteTokens(tokensA, startPos: 0)
        stash.noteContextUpdated(throughPos: 8)
        _ = stash.beginRequest(tokenIDs: Array(100 ..< 110), resume: 6, ringCache: ring) { _, _ in }

        var replayed = false
        let declined = stash.beginRequest(tokenIDs: tokensA, resume: 12, ringCache: ring) { _, _ in
            replayed = true
        }
        #expect(!declined.restoredFromStash)
        #expect(!replayed)
        #expect(declined.activeFloor == 12)
        #expect(ring.offset == 12 && ring.floor == 12)

        let fullRing = DFlashRingKVCache(ringCfg)
        let fullStash = DFlash2LineageStash(stashMax: 4)
        let fullRows = MLXRandom.normal([12, 16], key: MLXRandom.key(29151)).asType(.float16)
        fullRing.writeRowLog(hiddenNormRows: fullRows, startPos: 0)
        fullStash.noteTokens(tokensA, startPos: 0)
        fullStash.noteContextUpdated(throughPos: 12)
        _ = fullStash.beginRequest(tokenIDs: Array(100 ..< 110), resume: 6, ringCache: fullRing) { _, _ in }

        var replayedCount = 0
        let restored = fullStash.beginRequest(tokenIDs: tokensA, resume: 12, ringCache: fullRing) { rows, from in
            replayedCount = rows.dim(0)
            #expect(from == 0)
        }
        #expect(restored.restoredFromStash)
        #expect(replayedCount == 12)
        #expect(restored.activeFloor == 0)
    }

    @Test("DFlashRingKVCache normalizes negative and out-of-bounds fullAttentionLayers indices before state/metaState (R2-M2)")
    func ringCacheNormalizesOutOfBoundsFullAttentionLayerIndices() {
        var mixedCfg = DFlashRingKVCache.Configuration(
            layers: 1, ringSize: 16, kvHeads: 2, headDim: 8, hiddenSize: 16, window: 12
        )
        mixedCfg.fullAttentionLayers = [-1, 0, 1, 99]
        let mixed = DFlashRingKVCache(mixedCfg)
        #expect(mixed.fullAttentionLayers == [0])

        var oobCfg = DFlashRingKVCache.Configuration(
            layers: 1, ringSize: 16, kvHeads: 2, headDim: 8, hiddenSize: 16, window: 12
        )
        oobCfg.fullAttentionLayers = [-5, 1, 7]
        let oob = DFlashRingKVCache(oobCfg)
        #expect(oob.fullAttentionLayers.isEmpty)
        let meta = oob.metaState
        let st = oob.state
        let roundtrip = DFlashRingKVCache(oobCfg)
        roundtrip.metaState = meta
        roundtrip.state = st
        #expect(roundtrip.fullAttentionLayers.isEmpty)
    }

    @Test("DFlashRingKVCache writeRowLog bounds memory to ringSize on 4096 consecutive and 500 fragmented writes (M1)")
    func writeRowLogBoundsConsecutiveAndFragmentedWrites() {
        let ring = DFlashRingKVCache(layers: 1, ringSize: 128, kvHeads: 1, headDim: 4, hiddenSize: 8, window: 120)
        for pos in 0 ..< 4096 {
            let row = MLXArray.full([1, 8], values: MLXArray(Float16(Float(pos % 1024))))
            ring.writeRowLog(hiddenNormRows: row, startPos: pos)
            let pendingTotal = ring.pendingRowLog.reduce(0) { $0 + $1.rows.dim(0) }
            #expect(pendingTotal <= ring.ringSize)
        }
        let gathered = ring.gatherRowLog(startPos: 4096 - 16, count: 16)
        eval(gathered)
        #expect(gathered[15, 0].asType(.float32).item(Float.self) == Float(4095 % 1024))

        let frag = DFlashRingKVCache(layers: 1, ringSize: 64, kvHeads: 1, headDim: 4, hiddenSize: 8, window: 60)
        for step in 0 ..< 500 {
            let pos = (step * 7) % 64
            frag.writeRowLog(hiddenNormRows: MLXArray.full([1, 8], values: MLXArray(Float16(Float(step)))), startPos: pos)
            #expect(frag.pendingRowLog.count <= 64)
            #expect(frag.pendingRowLog.reduce(0) { $0 + $1.rows.dim(0) } <= frag.ringSize)
        }
    }
}

extension DFlashQwen35FastPathTests {
    @Test("DFlash config loader rejects Int.max overflow, explicit ring/window mismatch, invalid block_size, and bad layer_types (H2, R2-H2)")
    func rejectsMalformedRingConfigFields() throws {
        let target = try TinyModel.make(.qwen35)
        let hidden = Self.inferredHidden(target)
        let baseDict: [String: Any] = [
            "hidden_size": hidden, "num_hidden_layers": 2, "num_attention_heads": 4,
            "num_key_value_heads": 2, "intermediate_size": hidden * 2, "head_dim": 32,
            "dflash_config": ["block_size": 16, "mask_token_id": 1, "target_layer_ids": [0, 1]],
        ]
        let badCases: [(rawBlockSize: Any?, overrides: [String: Any])] = [
            (nil, ["attention_window": Int.max]),
            (nil, ["ring_size": Int.max]),
            (nil, ["ring_size": 1]),
            (nil, ["attention_window": true]),
            (nil, ["attention_window": 64, "ring_size": 16]),
            (nil, ["attention_window": 64, "ring_size": 64]),
            (Int.max, ["ring_size": 2064]),
            (0, ["ring_size": 2064]),
            (true, ["ring_size": 2064]),
            (1.5, ["ring_size": 2064]),
            (nil, ["layer_types": ["full_attention"]]),
            (nil, ["layer_types": ["sliding_attention", "invalid_mode"]]),
            (nil, ["layer_types": ["sliding_attention", 42]]),
        ]
        for tc in badCases {
            var merged = baseDict
            var dflash = (baseDict["dflash_config"] as? [String: Any]) ?? [:]
            if let rawBlock = tc.rawBlockSize { dflash["block_size"] = rawBlock }
            merged["dflash_config"] = dflash
            for (k, v) in tc.overrides { merged[k] = v }
            var cfg = DFlash2Config(
                hiddenSize: hidden, numHiddenLayers: 2, numAttentionHeads: 4,
                blockSize: 16, maskTokenId: 1, targetLayerIds: [0, 1]
            )
            cfg.numKeyValueHeads = 2
            cfg.headDimOverride = 32
            #expect(throws: MTPSidecarError.self) {
                try DFlashSidecarAdapter.applyWave7DFlashConfigFields(&cfg, dflashDict: dflash, root: merged)
            }
        }
    }

    @Test("DFlash2PackLoader honors spec.smallMKernel for both false and true (M2)")
    func packLoaderHonorsSmallMKernelFlag() throws {
        let target = try TinyModel.make(.qwen35)
        let hidden = Self.inferredHidden(target)
        let dir = FileManager.default.temporaryDirectory.appending(path: "dflash-smallm-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        var refCfg = DFlash2Config(hiddenSize: hidden, numHiddenLayers: 1, numAttentionHeads: 4, blockSize: 8, maskTokenId: 1, targetLayerIds: [0, 1])
        refCfg.numKeyValueHeads = 2
        refCfg.intermediateSize = hidden * 2
        refCfg.targetHiddenSize = hidden
        let refDraft = DFlash2DraftModel(refCfg)
        let flat = Dictionary(uniqueKeysWithValues: refDraft.parameters().flattened().map { ($0.0, $0.1.asType(.bfloat16)) })
        try save(arrays: flat, url: dir.appending(component: "model.safetensors"))
        let cfgJSON: [String: Any] = [
            "hidden_size": hidden, "num_hidden_layers": 1, "num_attention_heads": 4,
            "num_key_value_heads": 2, "intermediate_size": hidden * 2,
            "dflash_config": ["block_size": 8, "mask_token_id": 1, "target_layer_ids": [0, 1]],
        ]
        try JSONSerialization.data(withJSONObject: cfgJSON).write(to: dir.appending(component: "config.json"))

        let logger = BasaltLogger(module: "DFlashTest")
        var specOff = EngineConfiguration()
        specOff.dflashPackPath = dir.path
        specOff.smallMKernel = false
        let targetOff = try TinyModel.make(.qwen35)
        guard case .loaded(let drafterOff) = DFlash2PackLoader.resolveAndLoadPackDrafter(spec: specOff, target: targetOff, logger: logger) else {
            Issue.record("Expected DFlash2PackLoader to load with smallMKernel=false")
            return
        }
        let adapterOff = try #require(DFlashAuxTargetModel.extractAdapter(from: drafterOff))
        #expect(!adapterOff.draftModel.leafModules().flattened().contains { $0.1 is SmallMQuantizedLinear })

        var specOn = EngineConfiguration()
        specOn.dflashPackPath = dir.path
        specOn.smallMKernel = true
        let targetOn = try TinyModel.make(.qwen35)
        guard case .loaded(let drafterOn) = DFlash2PackLoader.resolveAndLoadPackDrafter(spec: specOn, target: targetOn, logger: logger) else {
            Issue.record("Expected DFlash2PackLoader to load with smallMKernel=true")
            return
        }
        let adapterOn = try #require(DFlashAuxTargetModel.extractAdapter(from: drafterOn))
        #expect(adapterOn.draftModel.leafModules().flattened().contains { $0.1 is SmallMQuantizedLinear })
    }
}

extension DFlashQwen35FastPathTests {
    @Test("Compiled DFlash2DraftModel matches uncompiled encodeDraftHidden across BF16, headDimOverride, mixed sliding/full layers, and DJ-13 trace invalidation (#228)")
    func compiledDraftMatchesUncompiledAndInvalidatesTraces() throws {
        let target = try TinyModel.make(.qwen35)
        let io = try #require(Qwen4SharedTargetIO.from(model: target))
        let hidden = Self.inferredHidden(target)
        let draft = Self.makeMixedLayerDraft(hidden: hidden)

        Self.assertMultiStepIncrementalParity(draft: draft, io: io, hidden: hidden, steps: 5)
        #expect(draft.compiledDraft.compiledIngestCount >= 2)
        #expect(draft.compiledDraft.compiledDraftBlockCount >= 1)

        let quantized = draft.quantizeDraftLayersAtLoad(bits: 4, groupSize: 64)
        #expect(quantized > 0)
        #expect(draft.compiledDraft.compiledIngestCount == 0)
        #expect(draft.compiledDraft.compiledDraftBlockCount == 0)

        try Self.assertSingleChunkDraftParity(draft: draft, io: io, hidden: hidden, seed: 29999)
    }

    @Test("DFlashAuxTargetModel + compiled DFlashSidecarAdapter produce exact greedy parity with solo TinyModel .qwen35 (#228)")
    func qwen35EndToEndDFlashGreedyParity() throws {
        let target = try TinyModel.make(.qwen35)
        target.train(false)
        let hidden = Self.inferredHidden(target)
        var cfg = DFlash2Config(
            hiddenSize: hidden, numHiddenLayers: 2, numAttentionHeads: 4,
            blockSize: 8, maskTokenId: 1, targetLayerIds: [0, 2]
        )
        cfg.numKeyValueHeads = 2
        cfg.intermediateSize = hidden * 2
        cfg.targetHiddenSize = hidden
        cfg.layerTypes = ["sliding_attention", "full_attention"]

        let draft = DFlash2DraftModel(cfg)
        draft.train(false)
        eval(draft)

        let wrapped = DFlashAuxTargetModel(inner: target, config: cfg)
        let adapter = DFlashSidecarAdapter(draftModel: draft, targetHiddenSize: hidden)
        let drafter = GreedyDraftingMTPDrafter(adapter, maximumBlockSize: 8)
        let promptTokens = [3, 14, 27, 45, 61]
        let input = LMInput(tokens: MLXArray(promptTokens.map(Int32.init)))
        let params = GenerateParameters(maxTokens: 12, temperature: 0)

        let soloCache = try target.newCache(parameters: params)
        var soloIter = try TokenIterator(input: input, model: target, cache: soloCache, parameters: params)
        var soloOut: [Int] = []
        while let tok = soloIter.next() { soloOut.append(tok) }

        let specCache = try wrapped.newCache(parameters: params)
        var specIter = try MTPSpeculativeTokenIterator(
            input: input, mainModel: wrapped, drafter: drafter,
            mainCache: specCache, parameters: params, blockSize: 8
        )
        var specOut: [Int] = []
        while let tok = specIter.next() { specOut.append(tok) }

        #expect(specOut == soloOut)
        #expect(specIter.passthroughReason == nil)
        #expect(specIter.proposedCount > 0)
    }
}

private extension DFlashQwen35FastPathTests {
    static func makeMixedLayerDraft(hidden: Int) -> DFlash2DraftModel {
        var cfg = DFlash2Config(
            hiddenSize: hidden, numHiddenLayers: 3, numAttentionHeads: 4,
            blockSize: 8, maskTokenId: 1, targetLayerIds: [0, 1]
        )
        cfg.numKeyValueHeads = 2
        cfg.intermediateSize = hidden * 2
        cfg.headDimOverride = 32
        cfg.targetHiddenSize = hidden
        cfg.attentionWindow = 10
        cfg.ringSize = 14
        cfg.layerTypes = ["sliding_attention", "sliding_attention", "full_attention"]
        let draft = DFlash2DraftModel(cfg)
        draft.update(parameters: draft.parameters().mapValues { $0.asType(.bfloat16) })
        draft.train(false)
        eval(draft)
        return draft
    }

    static func assertMultiStepIncrementalParity(
        draft: DFlash2DraftModel,
        io: Qwen4SharedTargetIO,
        hidden: Int,
        steps: Int
    ) {
        let ring = draft.makeRingCache()
        var allAuxParts: [MLXArray] = []
        var offset = 0
        for step in 0 ..< steps {
            let chunkLen = step == 0 ? 6 : 3
            let aux = MLXRandom.normal([1, chunkLen, hidden * 2], key: MLXRandom.key(UInt64(29910 + step))).asType(.bfloat16)
            draft.ingestContext(auxHidden: aux, startPos: offset, ringCache: ring)
            allAuxParts.append(aux)
            offset += chunkLen

            let anchor = MLXArray([Int32(5 + step)]).reshaped(1, 1)
            let fast = draft.encodeDraftHiddenIncremental(
                anchorTokens: anchor, ringCache: ring, targetIO: io,
                queryOffset: ring.offset, draftCount: 7, useMetalAttention: false
            )
            let ref = draft.encodeDraftHidden(
                anchorTokens: anchor, auxHidden: concatenated(allAuxParts, axis: 1), targetIO: io,
                queryOffset: offset, draftCount: 7
            )
            eval(fast, ref)
            let maxDiff = abs(fast.asType(.float32) - ref.asType(.float32)).max().item(Float.self)
            #expect(maxDiff <= 5e-2, "step=\(step) offset=\(offset) maxDiff=\(maxDiff)")
        }
    }

    static func assertSingleChunkDraftParity(
        draft: DFlash2DraftModel,
        io: Qwen4SharedTargetIO,
        hidden: Int,
        seed: UInt64
    ) throws {
        let ring = draft.makeRingCache()
        let aux = MLXRandom.normal([1, 4, hidden * 2], key: MLXRandom.key(seed)).asType(.bfloat16)
        draft.ingestContext(auxHidden: aux, startPos: 0, ringCache: ring)
        let anchor = MLXArray([Int32(9)]).reshaped(1, 1)
        let fast = draft.encodeDraftHiddenIncremental(
            anchorTokens: anchor, ringCache: ring, targetIO: io,
            queryOffset: ring.offset, draftCount: 7, useMetalAttention: false
        )
        let ref = draft.encodeDraftHidden(
            anchorTokens: anchor, auxHidden: aux, targetIO: io,
            queryOffset: 4, draftCount: 7
        )
        eval(fast, ref)
        let diff = abs(fast.asType(.float32) - ref.asType(.float32)).max().item(Float.self)
        #expect(diff <= 5e-2, "post-quant diff=\(diff)")

        #expect(draft.compiledDraft.compiledIngestCount > 0 && draft.compiledDraft.compiledDraftBlockCount > 0)
        let normW = draft.norm.weight + MLXArray(Float(0.1), dtype: draft.norm.weight.dtype)
        try draft.update(parameters: ModuleParameters.unflattened([("norm.weight", normW)]), verify: .noUnusedKeys)
        #expect(draft.compiledDraft.compiledIngestCount == 0 && draft.compiledDraft.compiledDraftBlockCount == 0)
    }

    static func inferredHidden(_ model: any LanguageModel) -> Int {
        for (name, module) in model.namedModules() where name.hasSuffix("embed_tokens") {
            if let emb = module as? Embedding { return emb.weight.dim(-1) }
        }
        return 64
    }

    static func scalarReferenceMask(_ spec: DFlashAttention.BlockMaskSpec) -> [Bool] {
        let totalLen = spec.ctxLen + spec.blockLen
        let s = max(0, spec.queryOffset)
        let lo = max(0, s - spec.ctxLen)
        var allowed = [Bool](repeating: true, count: spec.blockLen * totalLen)
        for row in 0 ..< spec.blockLen {
            for k in 0 ..< totalLen {
                let ok: Bool
                if k < spec.ctxLen {
                    let absPos = lo + k
                    ok = absPos >= spec.floorPos && (spec.isFullAttention || absPos > (s + row - spec.window))
                } else if spec.causalWithinBlock {
                    ok = (k - spec.ctxLen) <= row
                } else {
                    ok = true
                }
                allowed[row * totalLen + k] = ok
            }
        }
        return allowed
    }
}
