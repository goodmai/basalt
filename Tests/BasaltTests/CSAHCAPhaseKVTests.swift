import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("CSA/HCA & Phase-Aware KV value-core reducers and concurrency (#1294)")
struct CSAHCAPhaseKVValueCoreTests {
    @Test("PhaseAwareKVAnalyzer detects Dirichlet weak spots and selects higher-coherence chunk sizes")
    func phaseAnalyzerWeakSpotsAndChunkSelection() {
        let weakBandCoherence = PhaseAwareKVAnalyzer.dirichletCoherence(frequency: 1.0, chunkSize: 6)
        #expect(weakBandCoherence < 0.06)

        let alignedCoherence = PhaseAwareKVAnalyzer.dirichletCoherence(frequency: 1.0, chunkSize: 3)
        #expect(alignedCoherence > 0.65)

        let cfg = PhaseAlignmentConfig(
            ropeHeadDim: 16, ropeTheta: 10_000.0, chunkSize: 6, boundaryOffset: 0, weakSpotThreshold: 0.5, searchRadius: 4)
        let diag = PhaseAwareKVAnalyzer.analyze(cfg, source: "zoned_kv")
        #expect(diag.bands.count == 8)
        #expect(diag.weakSpotBandCount >= 1)
        #expect(diag.alignedMeanCoherence >= diag.meanCoherence)
        #expect(diag.recommendedChunkSize != 6 || diag.alignedMeanCoherence >= diag.meanCoherence)

        let zones = KVZones(sinkTokens: 16, windowTokens: 64, migrationStep: 6)
        let alignedZones = PhaseAwareKVAnalyzer.alignedMigrationStep(
            for: zones, ropeHeadDim: 16, ropeTheta: 10_000.0, searchRadius: 4)
        #expect(alignedZones.sinkTokens == 16 && alignedZones.windowTokens == 64)
        #expect(alignedZones.migrationStep == diag.recommendedChunkSize)
    }

    @Test("PhaseAlignmentDiagnostics round-trips cleanly through JSON Codable")
    func phaseAlignmentDiagnosticsCodableRoundTrip() throws {
        let cfg = PhaseAlignmentConfig(ropeHeadDim: 32, ropeTheta: 10_000.0, chunkSize: 16, boundaryOffset: 8)
        let original = PhaseAwareKVAnalyzer.analyze(cfg, source: "kv_inspect")
        let encoded = try JSONEncoder().encode(original)
        let decoded = try JSONDecoder().decode(PhaseAlignmentDiagnostics.self, from: encoded)
        #expect(decoded == original)
        #expect(!decoded.bands.isEmpty)
        #expect(decoded.source == "kv_inspect")
    }

    @Test("CSAHCAConfiguration validates bounds and CSAHCAMemoryFootprint reflects compression hierarchy")
    func csaHCAConfigurationValidationAndFootprint() throws {
        var bad = CSAHCAConfiguration(
            hiddenSize: 64, numHeads: 4, kvCompressRank: 32, qkNopeHeadDim: 16, qkRopeHeadDim: 15, vHeadDim: 16)
        #expect(throws: BasaltError.self) { _ = try bad.validated() }

        bad.qkRopeHeadDim = 16
        bad.topK = 0
        #expect(throws: BasaltError.self) { _ = try bad.validated() }

        var cfg = CSAHCAConfiguration(
            hiddenSize: 256, numHeads: 8, kvCompressRank: 64, qkNopeHeadDim: 32, qkRopeHeadDim: 16, vHeadDim: 32)
        cfg.mode = .hca
        cfg.coarseRank = 16
        cfg.localWindow = 512
        cfg.chunkSize = 32
        _ = try cfg.validated()

        let footprint = CSAHCAMemoryFootprint.estimate(config: cfg, seqLen: 16_384, numKVHeads: 8, bytesPerElement: 2)
        #expect(footprint.csaBytes < footprint.uncompressedBytes)
        #expect(footprint.hcaBytes < footprint.csaBytes)
        #expect(footprint.hcaCompressionRatio < 0.05)
        #expect(footprint.coarseChunks == (16_384 - 512) / 32)
        #expect(footprint.localTokens == 512)
    }

    @Test("Value-core PhaseAlignmentState and CSAHCACacheState reducers are deterministic under concurrent TaskGroup execution")
    func concurrentValueCoreReducersUnderTSan() async {
        let cfg = CSAHCAConfiguration(
            hiddenSize: 128, numHeads: 4, kvCompressRank: 32, qkNopeHeadDim: 16, qkRopeHeadDim: 16, vHeadDim: 16)
        let results = await withTaskGroup(of: (Int, Int, Double).self) { group in
            for worker in 0 ..< 16 {
                group.addTask {
                    var pState = PhaseAlignmentState(chunkSize: 16)
                    var cState = CSAHCACacheState(mode: .hca, localWindow: 32, chunkSize: 16)
                    for step in 0 ..< 8 {
                        let diag = PhaseAwareKVAnalyzer.analyze(
                            PhaseAlignmentConfig(ropeHeadDim: 32, chunkSize: 16 + (worker % 4), boundaryOffset: step * 16),
                            source: "tsan")
                        pState = PhaseAwareKVAnalyzer.reduce(pState, event: .appendTokens(count: 16, coherence: diag.meanCoherence))
                        cState = CSAHCACacheState.reduce(cState, event: .append(tokens: 16))
                    }
                    pState = PhaseAwareKVAnalyzer.reduce(pState, event: .trimTokens(count: 16))
                    cState = CSAHCACacheState.reduce(cState, event: .trimLocal(tokens: 8))
                    let fp = CSAHCAMemoryFootprint.estimate(config: cfg, seqLen: 4096)
                    return (pState.compressedChunks, cState.coarseChunks, fp.hcaCompressionRatio)
                }
            }
            var collected: [(Int, Int, Double)] = []
            for await item in group { collected.append(item) }
            return collected
        }
        #expect(results.count == 16)
        #expect(results.allSatisfy { $0.0 == 7 && $0.1 == 6 && $0.2 > 0 && $0.2 < 1.0 })
    }
}

@Suite("CSA + HCA compressed attention, phase-aware chunked KV, and NSA/DSA long-context parity (#1294)", .serialized)
struct CSAHCAPhaseKVTests {
    @Test("CSA absorbed path matches expanded reference and TinyModel greedy tokens across RoPE, NoPE, sparse top-k, and cached decode (#228)")
    func csaAbsorbedVsExpandedAndTinyModelTokenParity() throws {
        let model = try #require(try TinyModel.make(.bailingHybrid) as? BailingHybridModel)
        let tokens = MLXArray([Int32(3), 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43]).reshaped(1, 12)
        let hidden = model.model.wordEmbeddings(tokens)
        eval(hidden)

        try withRandomState(MLXRandom.RandomState(seed: 12941)) {
            for (ropeDim, topK) in [(16, nil as Int?), (0, nil as Int?), (16, 16 as Int?), (16, 6 as Int?)] {
                var cfg = CSAHCAConfiguration(
                    hiddenSize: 64, numHeads: 4, kvCompressRank: 32,
                    qkNopeHeadDim: 16, qkRopeHeadDim: ropeDim, vHeadDim: 16)
                cfg.topK = topK
                let attn = try CSAHCAAttention(cfg)
                let absorbed = attn(hidden, mask: .causal, cache: nil)
                let expanded = attn.forwardExpandedReference(hidden, mask: .causal, cache: nil)
                let absIds = argMax(CSAHCATestHelpers.projectLogits(model, absorbed), axis: -1).asType(.int32)
                let expIds = argMax(CSAHCATestHelpers.projectLogits(model, expanded), axis: -1).asType(.int32)
                eval(absorbed, expanded, absIds, expIds)
                #expect(abs(absorbed - expanded).max().item(Float.self) < 1e-4)
                #expect(absIds.asArray(Int32.self) == expIds.asArray(Int32.self))

                let cache = CSAHCAKVCache(config: cfg)
                let p1 = attn(hidden[0..., 0 ..< 7, 0...], mask: .causal, cache: cache)
                var pieces = [p1]
                for pos in 7 ..< 12 {
                    pieces.append(attn(hidden[0..., pos ..< (pos + 1), 0...], mask: .none, cache: cache))
                }
                let streamed = concatenated(pieces, axis: 1)
                eval(streamed)
                #expect(cache.offset == 12)
                #expect(abs(absorbed - streamed).max().item(Float.self) < 1e-4)
            }
        }
    }

    @Test("CSA with compression rank equal to full KV dim and identity up-projection matches stock dense SDPA exactly (#228)")
    func csaFullRankIdentityMatchesStandardDenseAttention() throws {
        let model = try #require(try TinyModel.make(.bailingHybrid) as? BailingHybridModel)
        let tokens = MLXArray([Int32(5), 9, 14, 21, 28, 35, 42, 49]).reshaped(1, 8)
        let hidden = model.model.wordEmbeddings(tokens)
        eval(hidden)

        try withRandomState(MLXRandom.RandomState(seed: 12942)) {
            let (heads, dNope, dRope, dV) = (4, 16, 16, 16)
            let fullRank = heads * (dNope + dV)
            var cfg = CSAHCAConfiguration(
                hiddenSize: 64, numHeads: heads, kvCompressRank: fullRank,
                qkNopeHeadDim: dNope, qkRopeHeadDim: dRope, vHeadDim: dV)
            cfg.useLatentNorm = false
            let csa = try CSAHCAAttention(cfg)
            csa.kvUpProj.update(parameters: ModuleParameters.unflattened(["weight": MLXArray.eye(fullRank, dtype: .float32)]))

            let csaOut = csa(hidden, mask: .causal, cache: nil)
            let rope = try #require(csa.rope)
            let qRaw = csa.qProj(hidden).reshaped(1, 8, heads, dNope + dRope).transposed(0, 2, 1, 3)
            let qParts = split(qRaw, indices: [dNope], axis: -1)
            let qPe = applyRotaryPosition(rope, to: qParts[1], offset: nil)
            let down = csa.kvDownProj(hidden)
            let downParts = split(down, indices: [fullRank], axis: -1)
            let kv = downParts[0].reshaped(1, 8, heads, dNope + dV).transposed(0, 2, 1, 3)
            let kvParts = split(kv, indices: [dNope], axis: -1)
            let kPe = broadcast(
                applyRotaryPosition(rope, to: downParts[1].reshaped(1, 8, 1, dRope).transposed(0, 2, 1, 3), offset: nil),
                to: [1, heads, 8, dRope])
            let qDense = concatenated([qParts[0], qPe], axis: -1)
            let kDense = concatenated([kvParts[0], kPe], axis: -1)
            let sdpa = MLXFast.scaledDotProductAttention(
                queries: qDense, keys: kDense, values: kvParts[1], scale: csa.scale, mask: .causal)
            let denseOut = csa.oProj(sdpa.transposed(0, 2, 1, 3).reshaped(1, 8, heads * dV))
            let csaIds = argMax(CSAHCATestHelpers.projectLogits(model, csaOut), axis: -1).asType(.int32)
            let denseIds = argMax(CSAHCATestHelpers.projectLogits(model, denseOut), axis: -1).asType(.int32)
            eval(csaOut, denseOut, csaIds, denseIds)

            #expect(abs(csaOut - denseOut).max().item(Float.self) < 1e-4)
            #expect(csaIds.asArray(Int32.self) == denseIds.asArray(Int32.self))
        }
    }

    @Test("HCA reduces live KV memory below CSA, matches expanded reference, and preserves causality and trim/copy (#228)")
    func hcaHierarchicalCompressionParityCausalityAndMemoryFootprint() throws {
        try withRandomState(MLXRandom.RandomState(seed: 12943)) {
            let hidden = MLXArray(CSAHCATestHelpers.pattern(1 * 24 * 64, mul: 17, mod: 31, scale: 0.08), [1, 24, 64])
            let hcaCfg = CSAHCATestHelpers.makeHCAConfig(coarseRank: 8, localWindow: 8, chunkSize: 4)
            let hca = try CSAHCAAttention(hcaCfg)
            let hcaCache = CSAHCAKVCache(config: hcaCfg)
            let refCache = CSAHCAKVCache(config: hcaCfg)
            let outAbs = hca(hidden, mask: .causal, cache: hcaCache)
            let outRef = hca.forwardExpandedReference(hidden, mask: .causal, cache: refCache)
            eval(outAbs, outRef)
            #expect(abs(outAbs - outRef).max().item(Float.self) < 1e-4)
            #expect(hcaCache.stateMachine.coarseChunks == 4)
            #expect(hcaCache.stateMachine.localTokens == 8)

            var csaCfg = hcaCfg
            csaCfg.mode = .csa
            let csaCache = CSAHCAKVCache(config: csaCfg)
            let csa = try CSAHCAAttention(csaCfg)
            _ = csa(hidden, mask: .causal, cache: csaCache)
            eval(hcaCache.innerState() + csaCache.innerState())
            #expect(hcaCache.memoryBytes < csaCache.memoryBytes)

            let perturbed = concatenated([hidden[0..., 0 ..< 12, 0...], hidden[0..., 12 ..< 24, 0...] + Float(20.0)], axis: 1)
            let outPerturbed = hca(perturbed, mask: .causal, cache: nil)
            eval(outPerturbed)
            #expect(abs(outAbs[0..., 0 ..< 12, 0...] - outPerturbed[0..., 0 ..< 12, 0...]).max().item(Float.self) < 1e-5)

            let copied = try #require(hcaCache.copy() as? CSAHCAKVCache)
            let trimmed = copied.trim(4)
            #expect(trimmed == 4 && copied.stateMachine.localTokens == 4 && hcaCache.stateMachine.localTokens == 8)
        }
    }

    @Test("HCA reduces identically to CSA when chunkSize == 1, coarseRank == kvCompressRank, and coarse projections are identity (#228)")
    func hcaIdentityReductionToCSA() throws {
        try withRandomState(MLXRandom.RandomState(seed: 12944)) {
            let hidden = MLXArray(CSAHCATestHelpers.pattern(1 * 10 * 64, mul: 17, mod: 31, scale: 0.08), [1, 10, 64])
            let idCfg = CSAHCATestHelpers.makeHCAConfig(coarseRank: 32, localWindow: 4, chunkSize: 1)
            let idHca = try CSAHCAAttention(idCfg)
            let eye = MLXArray.eye(32, dtype: .float32)
            idHca.coarseDownProj?.update(parameters: ModuleParameters.unflattened(["weight": eye]))
            idHca.coarseUpProj?.update(parameters: ModuleParameters.unflattened(["weight": eye]))
            var flatCfg = idCfg
            flatCfg.mode = .csa
            let flatCsa = try CSAHCAAttention(flatCfg)
            flatCsa.qProj.update(parameters: idHca.qProj.parameters())
            flatCsa.kvDownProj.update(parameters: idHca.kvDownProj.parameters())
            if let norm = idHca.kvNorm { flatCsa.kvNorm?.update(parameters: norm.parameters()) }
            flatCsa.kvUpProj.update(parameters: idHca.kvUpProj.parameters())
            flatCsa.oProj.update(parameters: idHca.oProj.parameters())
            let idOut = idHca(hidden, mask: .causal, cache: nil)
            let flatOut = flatCsa(hidden, mask: .causal, cache: nil)
            eval(idOut, flatOut)
            #expect(abs(idOut - flatOut).max().item(Float.self) < 1e-4)
        }
    }
}

extension CSAHCAPhaseKVTests {
    @Test("Phase-aware chunk compression preserves RoPE phase and cuts key and attention error vs naive misaligned chunking")
    func phaseAwareChunkCompressionReducesErrorVsNaive() throws {
        let (batch, heads, seqLen, headDim) = (1, 2, 24, 16)
        let baseKeys = MLXArray(CSAHCATestHelpers.pattern(batch * heads * 1 * headDim, mul: 13, mod: 29, scale: 0.35), [batch, heads, 1, headDim])
        let noise = MLXArray(CSAHCATestHelpers.pattern(batch * heads * seqLen * headDim, mul: 7, mod: 19, scale: 0.02), [batch, heads, seqLen, headDim])
        let contentKeys = broadcast(baseKeys, to: [batch, heads, seqLen, headDim]) + noise
        let positions = MLXArray((0 ..< seqLen).map(Float.init))
        let rotatedKeys = PhaseAwareKVCompression.rotatePairs(
            contentKeys, deltaPositions: positions, ropeHeadDim: headDim, ropeTheta: 10_000.0, traditional: false)
        let roundTrip = PhaseAwareKVCompression.rotatePairs(
            rotatedKeys, deltaPositions: -positions, ropeHeadDim: headDim, ropeTheta: 10_000.0, traditional: false)
        eval(rotatedKeys, roundTrip)
        #expect(abs(roundTrip - contentKeys).max().item(Float.self) < 1e-4)

        let values = MLXArray(CSAHCATestHelpers.pattern(batch * heads * seqLen * headDim, mul: 11, mod: 23, scale: 0.25), [batch, heads, seqLen, headDim])
        let queries = PhaseAwareKVCompression.rotatePairs(
            broadcast(baseKeys, to: [batch, heads, 4, headDim]),
            deltaPositions: MLXArray([Float(20), 21, 22, 23]),
            ropeHeadDim: headDim,
            ropeTheta: 10_000.0,
            traditional: false)
        let chunkSize = 6
        let phaseOpts = PhaseAwareKVCompression.Options(
            chunkSize: chunkSize, startPosition: 0, ropeHeadDim: headDim, ropeTheta: 10_000.0)
        let phaseCompressed = PhaseAwareKVCompression.compressChunks(
            keys: rotatedKeys, values: values, options: phaseOpts)
        let phaseRecon = PhaseAwareKVCompression.decompressChunkKeys(phaseCompressed)
        let naivePooled = PhaseAwareKVCompression.naiveCompressChunks(keys: rotatedKeys, values: values, chunkSize: chunkSize)
        let naiveRecon = PhaseAwareKVCompression.expandNaiveChunks(naivePooled.keys, chunkSize: chunkSize, totalTokens: seqLen)
        let scale = 1.0 / sqrt(Float(headDim))
        let exactAttn = MLXFast.scaledDotProductAttention(queries: queries, keys: rotatedKeys, values: values, scale: scale, mask: .none)
        let phaseAttn = MLXFast.scaledDotProductAttention(queries: queries, keys: phaseRecon, values: values, scale: scale, mask: .none)
        let naiveAttn = MLXFast.scaledDotProductAttention(queries: queries, keys: naiveRecon, values: values, scale: scale, mask: .none)
        let phaseKeyMSE = mean((phaseRecon - rotatedKeys) * (phaseRecon - rotatedKeys))
        let naiveKeyMSE = mean((naiveRecon - rotatedKeys) * (naiveRecon - rotatedKeys))
        let phaseAttnErr = abs(phaseAttn - exactAttn).max()
        let naiveAttnErr = abs(naiveAttn - exactAttn).max()
        eval(phaseKeyMSE, naiveKeyMSE, phaseAttnErr, naiveAttnErr)

        #expect(phaseKeyMSE.item(Float.self) < naiveKeyMSE.item(Float.self) * 0.25)
        #expect(phaseAttnErr.item(Float.self) < naiveAttnErr.item(Float.self))
        #expect(phaseCompressed.diagnostics.weakSpotBandCount >= 1)

        let model = try TinyModel.make(.qwen3)
        let zones = ZonedKVCache.phaseAlignedZones(
            KVZones(sinkTokens: 4, windowTokens: 16, migrationStep: 6), ropeHeadDim: 16)
        let zonedCaches = ZonedKVCache.replacingFullAttention(
            try model.newCache(parameters: nil), zones: zones, precision: .q8)
        let prompt = MLXArray((0 ..< 24).map { Int32(1 + $0 % 32) }).reshaped(1, 24)
        _ = model(LMInput.Text(tokens: prompt), cache: zonedCaches, state: nil)
        let firstZoned = try #require(zonedCaches.compactMap { $0 as? ZonedKVCache }.first)
        let zonedDiag = try #require(firstZoned.phaseAlignmentDiagnostics())
        #expect(zonedDiag.source == "zoned_kv" && zonedDiag.ropeHeadDim == 16 && !zonedDiag.bands.isEmpty)
    }

    @Test("kv_inspect PromptCacheReport exposes non-empty Codable phaseAlignment diagnostics for cached turns and live launches")
    func kvInspectExposesPhaseAlignmentDiagnostics() async throws {
        let engine = try await TinyModel.engine(.qwen3)
        _ = try await engine.generate(request: greedy(Conversation.firstTurn, key: "phase-ns", maxTokens: 2))
        let report = await engine.promptCacheReport(namespace: "phase-ns")
        let phase = try #require(report.phaseAlignment)
        #expect(!phase.bands.isEmpty)
        #expect(phase.meanCoherence >= 0 && phase.meanCoherence <= 1)
        #expect(phase.recommendedChunkSize > 0)

        let encoded = try JSONEncoder().encode(report)
        let decoded = try JSONDecoder().decode(PromptCacheReport.self, from: encoded)
        #expect(decoded.phaseAlignment == phase)

        let csaCfg = CSAHCAConfiguration(
            hiddenSize: 64, numHeads: 4, kvCompressRank: 32, qkNopeHeadDim: 16, qkRopeHeadDim: 16, vHeadDim: 16)
        let stream = AsyncStream<Generation> { $0.finish() }
        let launch = MLXInferenceEngine.GenerationLaunch(
            stream: stream, task: nil, cache: PromptCache([CSAHCAKVCache(config: csaCfg)]), reusedTokens: 12)
        let livePhase = try #require(launch.phaseAlignment)
        #expect(livePhase.source == "csa_hca" && livePhase.ropeHeadDim == 16 && !livePhase.bands.isEmpty)
    }
}

extension CSAHCAPhaseKVTests {
    @Test("DSA Lightning Indexer maintains exact top-k index parity and needle recovery across 16K and 64K contexts (#228)")
    func dsaLongContext16KAnd64KExactTopKAndNeedleParity() {
        let (hI, dI, topK) = (2, 16, 8)
        let q = MLXArray.ones([1, 1, hI, dI], dtype: .float32)
        let w = MLXArray.ones([1, 1, hI], dtype: .float32)

        for (seqLen, needles) in [(16_384, [137, 8_192, 16_300]), (65_536, [409, 32_768, 65_500])] {
            var kHost = [Float](repeating: 0.05, count: seqLen * dI)
            for (rank, pos) in needles.enumerated() {
                let val = Float(10.0 - Float(rank))
                for d in 0 ..< dI { kHost[pos * dI + d] = val }
            }
            let k = MLXArray(kHost, [1, seqLen, dI])
            let metalOpts = DSALightningIndexerMetal.ScoreOptions(causal: true, qOffset: seqLen - 1, useMetal: true)
            let mlxOpts = DSALightningIndexerMetal.ScoreOptions(causal: true, qOffset: seqLen - 1, useMetal: false)
            let metalScores = DSALightningIndexerMetal.score(q: q, k: k, weights: w, options: metalOpts)
            let mlxScores = DSALightningIndexerMetal.score(q: q, k: k, weights: w, options: mlxOpts)
            let metalIdx = DSALightningIndexerMetal.selectTopK(scores: metalScores, topK: topK, causal: true, qOffset: seqLen - 1)
            let mlxIdx = DSALightningIndexerMetal.selectTopK(scores: mlxScores, topK: topK, causal: true, qOffset: seqLen - 1)
            eval(metalScores, mlxScores, metalIdx, mlxIdx)

            let gotMetal = metalIdx.asArray(Int32.self)
            #expect(gotMetal == mlxIdx.asArray(Int32.self))
            #expect(Array(gotMetal.prefix(3)) == needles.map(Int32.init))
            #expect(abs(metalScores - mlxScores).max().item(Float.self) < 1e-4)
        }
    }

    @Test("DSA chunked prefill indexer matches full-sequence top-k indices exactly at 16K context (#228)")
    func dsaLongContextChunkedPrefillExactTopKParity() {
        let (hI, dI, topK, prefillLQ, prefillLK) = (2, 16, 8, 12, 16_384)
        let qPrefill = MLXArray(CSAHCATestHelpers.pattern(1 * prefillLQ * hI * dI, mul: 13, mod: 29, scale: 0.15), [1, prefillLQ, hI, dI])
        let wPrefill = MLXArray.ones([1, prefillLQ, hI], dtype: .float32) * Float(0.5)
        let kPrefill = MLXArray(CSAHCATestHelpers.pattern(1 * prefillLK * dI, mul: 17, mod: 31, scale: 0.15), [1, prefillLK, dI])
        let opts = DSALightningIndexerMetal.ScoreOptions(causal: true, qOffset: prefillLK - prefillLQ, useMetal: true)
        let directScores = DSALightningIndexerMetal.score(q: qPrefill, k: kPrefill, weights: wPrefill, options: opts)
        let directIdx = DSALightningIndexerMetal.selectTopK(
            scores: directScores, topK: topK, causal: true, qOffset: prefillLK - prefillLQ)
        let chunked = DSALongContextIndexer.selectTopKChunked(
            q: qPrefill, k: kPrefill, weights: wPrefill, topK: topK, options: opts,
            chunkConfig: NSADSALongContextConfig(queryChunkSize: 4, scoreElementBudget: 65_536))
        eval(directIdx, chunked.indices)
        #expect(chunked.indices.asArray(Int32.self) == directIdx.asArray(Int32.self))
    }

    @Test("NSA long-context 16K three-branch routing matches chunked prefill bit-for-bit and preserves branch invariants (#228)")
    func nsaLongContext16KBranchParityAndChunkedPrefill() {
        let (batch, qHeads, kvHeads, lQ, lK, d) = (1, 4, 2, 8, 16_384, 32)
        let scale = 1.0 / sqrt(Float(d))
        let q = MLXArray(CSAHCATestHelpers.pattern(batch * qHeads * lQ * d, mul: 17, mod: 31, scale: 0.1), [batch, qHeads, lQ, d])
        let k = MLXArray(CSAHCATestHelpers.pattern(batch * kvHeads * lK * d, mul: 13, mod: 29, scale: 0.1), [batch, kvHeads, lK, d])
        let v = MLXArray(CSAHCATestHelpers.pattern(batch * kvHeads * lK * d, mul: 11, mod: 23, scale: 0.1), [batch, kvHeads, lK, d])
        let cfg = BlockSparseRoutingMetal.Config(
            blockSize: 64, topBlocks: 4, slidingWindow: 256, scale: scale, causal: true)

        let direct = BlockSparseRoutingMetal.nsaThreeBranchAttention(
            q: q, k: k, v: v, config: cfg, qOffset: lK - lQ)
        let chunked = NSALongContextRouter.threeBranchAttentionChunked(
            q: q, k: k, v: v, config: cfg,
            chunkConfig: NSADSALongContextConfig(queryChunkSize: 3, scoreElementBudget: 1, qOffset: lK - lQ))
        let branches = NSALongContextRouter.branchOutputs(
            q: q, k: k, v: v, config: cfg, qOffset: lK - lQ)
        let manualMix = branches.compressed * Float(0.2) + branches.selected * Float(0.5) + branches.window * Float(0.3)
        eval(direct, chunked, branches.combined, manualMix)

        #expect(direct.shape == [batch, qHeads, lQ, d])
        #expect(direct.asArray(Float.self).allSatisfy { $0.isFinite })
        #expect(abs(direct - chunked).max().item(Float.self) < 1e-5)
        #expect(abs(branches.combined - manualMix).max().item(Float.self) < 1e-5)

        let shortLK = 1024
        let qShort = q[0..., 0..., 0 ..< 4, 0...]
        let kShort = k[0..., 0..., 0 ..< shortLK, 0...]
        let vShort = v[0..., 0..., 0 ..< shortLK, 0...]
        let denseCfg = BlockSparseRoutingMetal.Config(
            blockSize: 64, topBlocks: shortLK / 64, slidingWindow: 64,
            scale: scale, gates: [0.0, 1.0, 0.0], causal: true)
        let nsaAll = NSALongContextRouter.threeBranchAttentionChunked(
            q: qShort, k: kShort, v: vShort, config: denseCfg,
            chunkConfig: NSADSALongContextConfig(queryChunkSize: 2, scoreElementBudget: 1))
        let denseRef = MLXFast.scaledDotProductAttention(
            queries: qShort, keys: kShort, values: vShort, scale: scale, mask: .causal)
        eval(nsaAll, denseRef)
        #expect(abs(nsaAll - denseRef).max().item(Float.self) < 1e-4)
    }
}

private enum CSAHCATestHelpers {
    static func pattern(_ count: Int, mul: Int, mod: Int, scale: Float) -> [Float] {
        let half = mod / 2
        return (0 ..< count).map { Float(($0 * mul) % mod - half) * scale }
    }

    static func makeHCAConfig(coarseRank: Int, localWindow: Int, chunkSize: Int) -> CSAHCAConfiguration {
        var cfg = CSAHCAConfiguration(
            hiddenSize: 64, numHeads: 4, kvCompressRank: 32, qkNopeHeadDim: 16, qkRopeHeadDim: 16, vHeadDim: 16)
        cfg.mode = .hca
        cfg.coarseRank = coarseRank
        cfg.localWindow = localWindow
        cfg.chunkSize = chunkSize
        cfg.phaseAlignedCoarse = true
        return cfg
    }

    static func projectLogits(_ model: BailingHybridModel, _ hidden: MLXArray) -> MLXArray {
        if let lmHead = model.lmHead {
            return lmHead(hidden)
        }
        return model.model.wordEmbeddings.asLinear(hidden)
    }
}
