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

    @Test("DFlashRingKVCache zero-copy scratch tail, chunk compaction past ringSize, full-attention retention, and coalesced rowLog preserve exact values")
    func ringCacheScratchTailCompactionAndRowLogParity() throws {
        var ringCfg = DFlashRingKVCache.Configuration(
            layers: 2, ringSize: 16, kvHeads: 2, headDim: 8, hiddenSize: 16, window: 12
        )
        ringCfg.fullAttentionLayers = [1]
        let ring = DFlashRingKVCache(ringCfg)
        var expectedK: [[MLXArray]] = [[], []]
        var expectedV: [[MLXArray]] = [[], []]
        var expectedRows: [MLXArray] = []

        var pos = 0
        for round in 0 ..< 45 {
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
            #expect(slid.ctxLen == min(pos, 11))
            #expect(full.ctxLen == pos)
            #expect(slid.keys.dim(2) == slid.ctxLen + 4)
            #expect(full.keys.dim(2) == pos + 4)
        }

        let allK0 = concatenated(expectedK[0], axis: 2)
        let allK1 = concatenated(expectedK[1], axis: 2)
        let (gotK0, _) = ring.readWindowedKV(layer: 0, anchorPos: pos)
        let (gotK1, _) = ring.readWindowedKV(layer: 1, anchorPos: pos)
        eval(allK0, allK1, gotK0, gotK1)
        let refK0 = allK0[0..., 0..., (pos - 11) ..< pos, 0...]
        #expect(abs(gotK0.asType(.float32) - refK0.asType(.float32)).max().item(Float.self) == 0)
        #expect(abs(gotK1.asType(.float32) - allK1.asType(.float32)).max().item(Float.self) == 0)

        let allLog = concatenated(expectedRows, axis: 0)
        let tailCount = 12
        let gatheredLog = ring.gatherRowLog(startPos: pos - tailCount, count: tailCount)
        let refLog = allLog[(pos - tailCount) ..< pos, 0...]
        eval(gatheredLog, refLog)
        #expect(abs(gatheredLog.asType(.float32) - refLog.asType(.float32)).max().item(Float.self) == 0)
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
