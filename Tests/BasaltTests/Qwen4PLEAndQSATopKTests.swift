import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing

private enum Qwen4PhaseA4Fixtures {
    static func makeGDNConfig(geometry g: Qwen4GDNGeometry, useSigmoid: Bool = true) throws -> Qwen4Configuration {
        let gate = useSigmoid ? "sigmoid" : "silu"
        let json = """
            {"model_type": "qwen4_text", "vocab_size": 64, "hidden_size": 64, "num_hidden_layers": 1,
             "intermediate_size": 128, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 32,
             "rms_norm_eps": 1e-6, "output_gate_type": "\(gate)", "layer_types": ["linear_attention"],
             "linear_num_key_heads": \(g.numKHeads), "linear_num_value_heads": \(g.numVHeads),
             "linear_key_head_dim": \(g.headKDim), "linear_value_head_dim": \(g.headVDim),
             "linear_conv_kernel_dim": \(g.convKernelSize), "hc_count": 2, "hc_lowrank": 32}
            """
        return try JSONDecoder.json5().decode(Qwen4Configuration.self, from: Data(json.utf8)).validated()
    }

    static func makeGDNInputs(
        geometry g: Qwen4GDNGeometry,
        batch: Int,
        steps: Int,
        dtype: DType,
        seed: UInt64
    ) -> Qwen4GDNDecodeInputs {
        let qkv = MLXRandom.normal([batch, steps, g.convDim], scale: 0.3, key: MLXRandom.key(seed)).asType(dtype)
        let z = MLXRandom.normal([batch, steps, g.numVHeads, g.headVDim], scale: 0.3, key: MLXRandom.key(seed + 1)).asType(dtype)
        let a = MLXRandom.normal([batch, steps, g.numVHeads], scale: 0.3, key: MLXRandom.key(seed + 2)).asType(dtype)
        let b = MLXRandom.normal([batch, steps, g.numVHeads], scale: 0.3, key: MLXRandom.key(seed + 3)).asType(dtype)
        let cw = MLXRandom.normal([g.convDim, g.convKernelSize, 1], scale: 0.25, key: MLXRandom.key(seed + 4)).asType(dtype)
        let aLog = MLXRandom.uniform(low: -1.5, high: 0.5, [g.numVHeads], key: MLXRandom.key(seed + 5)).asType(dtype)
        let dtBias = MLXRandom.uniform(low: -0.5, high: 0.5, [g.numVHeads], key: MLXRandom.key(seed + 6)).asType(dtype)
        let normW = MLXRandom.uniform(low: 0.5, high: 1.5, [g.headVDim], key: MLXRandom.key(seed + 7)).asType(dtype)
        let prior = MLXRandom.normal([batch, g.stateLen, g.convDim], scale: 0.2, key: MLXRandom.key(seed + 8)).asType(dtype)
        let state = MLXRandom.normal([batch, g.numVHeads, g.headVDim, g.headKDim], scale: 0.1, key: MLXRandom.key(seed + 9))
        return Qwen4GDNDecodeInputs(
            qkv: qkv, z: z, a: a, b: b, convWeight: cw, aLog: aLog, dtBias: dtBias, normWeight: normW,
            priorConv: prior, recState: state, eps: 1e-6, useSigmoid: true
        )
    }

    static func makePLERowStore(
        from resident: Qwen4ExpModel,
        layerIdx: Int = 1
    ) throws -> (dir: URL, store: NGramRowStore) {
        let pleResident = try #require(resident.model.layers[layerIdx].ple as? Qwen4MoePLEBlock)
        var shardTensors: [String: MLXArray] = [:]
        let baseKey = "model.layers.\(layerIdx).ple.ple_embedding.ngram_embedding"
        for (h, emb) in pleResident.pleEmbedding.ngramEmbedding.enumerated() {
            shardTensors["\(baseKey).\(h).weight"] = emb.weight
        }
        eval(Array(shardTensors.values))
        let dir = FileManager.default.temporaryDirectory.appending(path: "qwen4-ple-mirror-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let shardURL = dir.appending(component: "model.safetensors")
        try MLX.save(arrays: shardTensors, url: shardURL)
        let store = try NGramRowStore(shards: [shardURL], config: NGramRowStoreConfig(layerID: layerIdx))
        return (dir, store)
    }

    static func referenceTopKCells(
        scores: [Float],
        batch: Int,
        seqLen: Int,
        gTotal: Int,
        pastOffset: Int,
        geometry g: Qwen4QSASparseGeometry
    ) -> [[Int32]] {
        var out: [[Int32]] = []
        out.reserveCapacity(batch * seqLen)
        let maxBudget = min(pastOffset + seqLen, g.maxSelectedCells)
        for b in 0 ..< batch {
            for t in 0 ..< seqLen {
                let nkv = pastOffset + t + 1
                let rawBid = nkv / g.compressRatio
                let nBid = min(rawBid, gTotal)
                let tailStart = rawBid * g.compressRatio
                if nBid <= g.groupBudget {
                    out.append((0 ..< min(nkv, maxBudget)).map(Int32.init))
                    continue
                }
                let rowStart = (b * seqLen + t) * gTotal
                let pairs: [(Int, Float)] = (0 ..< nBid).map { ($0, scores[rowStart + $0]) }
                let ranked = pairs.sorted { lhs, rhs in lhs.1 == rhs.1 ? (lhs.0 < rhs.0) : (lhs.1 > rhs.1) }
                let ordered: [Int] = ranked.prefix(g.groupBudget).map(\.0).sorted()
                var cells: [Int32] = []
                cells.reserveCapacity(maxBudget)
                for blk in ordered {
                    for c in 0 ..< g.compressRatio where cells.count < maxBudget {
                        cells.append(Int32(blk * g.compressRatio + c))
                    }
                }
                for cell in tailStart ..< nkv where cells.count < maxBudget {
                    cells.append(Int32(cell))
                }
                out.append(cells)
            }
        }
        return out
    }

    static func assertTopKMatches(
        scores: MLXArray,
        pastOffset: Int,
        geometry g: Qwen4QSASparseGeometry
    ) throws {
        let sel = try #require(Qwen4QSAMetalKernel.topK(scores: scores, pastOffset: pastOffset, geometry: g))
        eval(scores, sel.ids, sel.counts)
        let expected = referenceTopKCells(
            scores: scores.asArray(Float.self),
            batch: scores.dim(0),
            seqLen: scores.dim(1),
            gTotal: scores.dim(2),
            pastOffset: pastOffset,
            geometry: g
        )
        let rawIDs = sel.ids.asArray(Int32.self)
        let rawCounts = sel.counts.asArray(Int32.self)
        #expect(rawCounts.count == expected.count)
        for row in 0 ..< expected.count {
            let cnt = Int(rawCounts[row])
            #expect(cnt == expected[row].count)
            let got = Array(rawIDs[(row * sel.maxBudget) ..< (row * sel.maxBudget + cnt)])
            #expect(got == expected[row])
        }
    }

    static func assertPLEStepParity(
        resident: Qwen4MoePLEEmbedding,
        ssd: Qwen4MoePLEEmbedding,
        tokens: [Int32],
        refCache: KVCache,
        fastCache: KVCache
    ) {
        for tok in tokens {
            let ids = MLXArray([tok]).reshaped(1, 1)
            let refStep = resident(tokenIds: ids, cache: refCache)
            let fastStep = ssd(tokenIds: ids, cache: fastCache)
            eval(refStep, fastStep)
            #expect(abs(refStep.asType(.float32) - fastStep.asType(.float32)).max().item(Float.self) == 0)
        }
    }
}

@Suite("Qwen4 QSA KV Quantization, Host-Mirrored PLE, Truncated GDN Rollback, and 2-Stage QSA Top-K (#1777, #228)", .serialized)
struct Qwen4PLEAndQSATopKTests {
    @Test("Qwen4Model.newCache and Qwen4ExpModel.newLayerCaches honor kvBits and kvScheme with fp16 default")
    func qsaCacheSelectionHonorsKVBitsAndScheme() throws {
        let cases: [(GenerateParameters?, Qwen4QSAKVQuantMode)] = [
            (nil, .fp16),
            (GenerateParameters(), .fp16),
            (GenerateParameters(kvBits: 8), .k8v8),
            (GenerateParameters(kvBits: 4), .fwhtK4V4),
            (GenerateParameters(kvBits: 6), .k8v4),
            (GenerateParameters(kvScheme: "k8v4"), .k8v4),
            (GenerateParameters(kvScheme: "k8v8"), .k8v8),
            (GenerateParameters(kvScheme: "fwhtK4V4"), .fwhtK4V4),
            (GenerateParameters(kvScheme: "fp16"), .fp16),
            (GenerateParameters(kvBits: 8, kvScheme: "k8v4"), .k8v4),
        ]
        let dense = try #require(try TinyModel.make(.qwen4) as? Qwen4Model)
        let exp = try #require(try TinyModel.make(.qwen4Moe) as? Qwen4ExpModel)
        #expect(exp.model.newLayerCaches().compactMap { $0 as? Qwen4QSACache }.allSatisfy { $0.kvQuantMode == .fp16 })
        for (params, expected) in cases {
            #expect(Qwen4Model.resolvedQSAKVQuantMode(for: params) == expected)
            let denseQSA = try dense.newCache(parameters: params).compactMap { $0 as? Qwen4QSACache }
            let expQSA = try exp.newCache(parameters: params).compactMap { $0 as? Qwen4QSACache }
            let layerQSA = exp.model.newLayerCaches(parameters: params).compactMap { $0 as? Qwen4QSACache }
            #expect(!denseQSA.isEmpty && !expQSA.isEmpty && !layerQSA.isEmpty)
            #expect(denseQSA.allSatisfy { $0.kvQuantMode == expected })
            #expect(expQSA.allSatisfy { $0.kvQuantMode == expected })
            #expect(layerQSA.allSatisfy { $0.kvQuantMode == expected })
        }
    }

    @Test("Qwen4ExpModel quantized QSA caches from newCache(parameters:) match fp16 decode and preserve looped sharing")
    func qsaQuantizedCachesDecodeParityAndLoopedSharing() throws {
        let exp = try #require(try TinyModel.make(.qwen4Moe) as? Qwen4ExpModel)
        exp.train(false)
        let tokens = MLXArray((0 ..< 16).map { Int32(($0 * 7 + 1) % 200) }).reshaped(1, 16)
        let fp16Cache = try exp.newCache(parameters: nil)
        _ = exp(tokens[0..., ..<14], cache: fp16Cache)
        let fp16Step = exp(tokens[0..., 14 ..< 15], cache: fp16Cache)
        eval(fp16Step)

        for params in [GenerateParameters(kvBits: 8), GenerateParameters(kvBits: 4), GenerateParameters(kvScheme: "k8v4")] {
            let qCache = try exp.newCache(parameters: params)
            _ = exp(tokens[0..., ..<14], cache: qCache)
            let qStep = exp(tokens[0..., 14 ..< 15], cache: qCache)
            eval(qStep)
            let qsa = try #require(qCache.compactMap { $0 as? Qwen4QSACache }.first)
            #expect(qsa.quantKV != nil)
            #expect(abs(qStep.asType(.float32) - fp16Step.asType(.float32)).max().item(Float.self) <= 0.25)
        }

        var loopCfg = Qwen4LoopBridgeConfig(
            coreStart: 2, coreEnd: 4, numPasses: 2,
            hiddenSize: exp.configuration.base.hiddenSize, mixerLayers: [2],
            hcCount: exp.configuration.base.hcCount
        )
        loopCfg.shareQSAMode = 1
        try exp.setLoopBridge(Qwen4LoopBridge(config: loopCfg, dualMixers: [:], loraHooks: [:]))
        let loopedQSA = try exp.newCache(parameters: GenerateParameters(kvBits: 8)).compactMap { $0 as? Qwen4QSACache }
        #expect(loopedQSA.count == 2)
        #expect(loopedQSA.allSatisfy { $0.kvQuantMode == .k8v8 })
        #expect(ObjectIdentifier(loopedQSA[0]) == ObjectIdentifier(loopedQSA[1]))
    }

    @Test("Qwen4MoePLEEmbedding host-mirrored single-token lookup matches resident bit-for-bit across prefill, decode, reset, and external slot mutation with zero per-token GPU eval")
    func pleHostMirrorParityAcrossArraysCacheAndGDNCache() throws {
        let resident = try #require(try TinyModel.make(.qwen4Moe) as? Qwen4ExpModel)
        let ssd = try #require(try TinyModel.make(.qwen4Moe) as? Qwen4ExpModel)
        let residentEmb = try #require((resident.model.layers[1].ple as? Qwen4MoePLEBlock)?.pleEmbedding)
        let ssdEmb = try #require((ssd.model.layers[1].ple as? Qwen4MoePLEBlock)?.pleEmbedding)

        let (dir, store) = try Qwen4PhaseA4Fixtures.makePLERowStore(from: resident, layerIdx: 1)
        defer {
            store.close()
            try? FileManager.default.removeItem(at: dir)
        }
        for emb in ssdEmb.ngramEmbedding {
            emb.update(parameters: ModuleParameters.unflattened([("weight", MLXArray.zeros(like: emb.weight))]))
        }
        ssdEmb.attachRowStore(store)

        let eos = Int32(resident.configuration.base.eosTokenId ?? 0)
        try verifyPLEMirrorCycle(resident: residentEmb, ssd: ssdEmb, eos: eos, useArraysCache: true)
        try verifyPLEMirrorCycle(resident: residentEmb, ssd: ssdEmb, eos: eos, useArraysCache: false)
    }

    private func verifyPLEMirrorCycle(
        resident: Qwen4MoePLEEmbedding,
        ssd: Qwen4MoePLEEmbedding,
        eos: Int32,
        useArraysCache: Bool
    ) throws {
        let prompt: [Int32] = [3, 19, eos, 41, 7, 128]
        let decodeSeq: [Int32] = [12, 88, eos, 5, 17, 99, 42]
        let refCache: KVCache = useArraysCache ? ArraysCache(size: 4) : Qwen4GDNCache()
        let fastCache: KVCache = useArraysCache ? ArraysCache(size: 4) : Qwen4GDNCache()
        let fallbacksBefore = ssd.gpuHistorySyncFallbacks
        let hitsBefore = ssd.hostHistoryMirrorHits

        let refPrefill = resident(tokenIds: MLXArray(prompt).reshaped(1, prompt.count), cache: refCache)
        let fastPrefill = ssd(tokenIds: MLXArray(prompt).reshaped(1, prompt.count), cache: fastCache)
        eval(refPrefill, fastPrefill)
        #expect(abs(refPrefill.asType(.float32) - fastPrefill.asType(.float32)).max().item(Float.self) == 0)

        Qwen4PhaseA4Fixtures.assertPLEStepParity(
            resident: resident, ssd: ssd, tokens: decodeSeq, refCache: refCache, fastCache: fastCache
        )
        #expect(ssd.hostHistoryMirrorHits - hitsBefore == decodeSeq.count)
        #expect(ssd.gpuHistorySyncFallbacks == fallbacksBefore)

        clearEngramSlot(refCache)
        clearEngramSlot(fastCache)
        Qwen4PhaseA4Fixtures.assertPLEStepParity(
            resident: resident, ssd: ssd, tokens: [55, 66, 77], refCache: refCache, fastCache: fastCache
        )
        #expect(ssd.gpuHistorySyncFallbacks == fallbacksBefore)

        guard let arraysRef = refCache as? ArraysCache, let arraysFast = fastCache as? ArraysCache else { return }
        let external = MLXArray([Int64(9) ^ Int64(eos), Int64(21) ^ Int64(eos)], [1, ssd.contextLen])
        arraysRef[3] = external
        arraysFast[3] = external
        Qwen4PhaseA4Fixtures.assertPLEStepParity(
            resident: resident, ssd: ssd, tokens: [33, 44], refCache: arraysRef, fastCache: arraysFast
        )
        #expect(ssd.gpuHistorySyncFallbacks == fallbacksBefore + 1)
    }

    private func clearEngramSlot(_ cache: KVCache) {
        if let arrays = cache as? ArraysCache {
            arrays[3] = nil
        } else if let gdn = cache as? Qwen4GDNCache {
            gdn[3] = nil
        }
    }
}

extension Qwen4PLEAndQSATopKTests {
    @Test("Qwen4GDNMetalKernel.multiStepStateOnly matches exact prefix commit and returns nil on CPU")
    func gdnStateOnlyKernelMatchesPrefixCommit() throws {
        let g = Qwen4GDNGeometry(numKHeads: 2, numVHeads: 4, headKDim: 32, headVDim: 16, convKernelSize: 4)
        for dtype in [DType.float32, .bfloat16] {
            let fullInputs = Qwen4PhaseA4Fixtures.makeGDNInputs(geometry: g, batch: 1, steps: 6, dtype: dtype, seed: 31401)
            for keep in [1, 2, 4, 5] {
                let sliced = fullInputs.slicedPrefix(keep)
                let stateOnly = try #require(Qwen4GDNMetalKernel.multiStepStateOnly(sliced, geometry: g))
                let fullPrefix = try #require(Qwen4GDNMetalKernel.multiStep(fullInputs, geometry: g, commitMode: .commitPrefix(keep)))
                let slicedFull = try #require(Qwen4GDNMetalKernel.multiStep(sliced, geometry: g, commitMode: .commitAll))
                eval(
                    stateOnly.nextConvState, stateOnly.nextRecState,
                    fullPrefix.nextConvState, fullPrefix.nextRecState,
                    slicedFull.nextConvState, slicedFull.nextRecState
                )
                #expect(abs(stateOnly.nextConvState.asType(.float32) - fullPrefix.nextConvState.asType(.float32)).max().item(Float.self) == 0)
                #expect(abs(stateOnly.nextRecState - fullPrefix.nextRecState).max().item(Float.self) == 0)
                #expect(abs(stateOnly.nextConvState.asType(.float32) - slicedFull.nextConvState.asType(.float32)).max().item(Float.self) == 0)
                #expect(abs(stateOnly.nextRecState - slicedFull.nextRecState).max().item(Float.self) == 0)
            }
        }
        Device.withDefaultDevice(.cpu) {
            let cpuIn = Qwen4PhaseA4Fixtures.makeGDNInputs(geometry: g, batch: 1, steps: 2, dtype: .float32, seed: 31410)
            #expect(Qwen4GDNMetalKernel.multiStepStateOnly(cpuIn, geometry: g) == nil)
        }
    }

    @Test("Qwen4GDNCache.trimVerifyWindow slices discarded suffix tokens and preserves exact GDN state across repeated trims")
    func trimVerifyWindowSlicesSuffixAndMatchesPrefixReplay() throws {
        let g = Qwen4GDNGeometry(numKHeads: 2, numVHeads: 4, headKDim: 32, headVDim: 16, convKernelSize: 4)
        let cfg = try Qwen4PhaseA4Fixtures.makeGDNConfig(geometry: g)
        let layer = Qwen4GatedDeltaNet(cfg)
        layer.train(false)
        eval(layer)

        let prompt = MLXRandom.normal([1, 4, cfg.hiddenSize], scale: 0.3, key: MLXRandom.key(31420))
        let verify = MLXRandom.normal([1, 6, cfg.hiddenSize], scale: 0.3, key: MLXRandom.key(31421))
        let probe = MLXRandom.normal([1, 1, cfg.hiddenSize], scale: 0.3, key: MLXRandom.key(31422))

        let fastCache = Qwen4GDNCache()
        _ = layer(prompt, cache: fastCache, useKernel: true)
        _ = layer(verify, cache: fastCache, useKernel: true)
        func verifyPrefix(steps: Int) throws {
            #expect(fastCache.offset == prompt.dim(1) + steps)
            if Device.defaultDevice() == .gpu {
                let window = try #require(fastCache.verifyWindow)
                #expect(window.steps == steps)
                #expect(window.inputs.qkv.dim(1) == steps)
            } else {
                #expect(fastCache.verifyWindow == nil)
            }
        }
        try verifyPrefix(steps: 6)
        #expect(fastCache.trim(2) == 2)
        try verifyPrefix(steps: 4)

        let ref4Cache = Qwen4GDNCache()
        _ = layer(prompt, cache: ref4Cache, useKernel: false)
        _ = layer(verify[0..., ..<4, 0...], cache: ref4Cache, useKernel: false)
        eval(fastCache[0]!, fastCache[1]!, ref4Cache[0]!, ref4Cache[1]!)
        #expect(fastCache.offset == ref4Cache.offset)
        #expect(abs(fastCache[0]! - ref4Cache[0]!).max().item(Float.self) <= 1e-4)
        #expect(abs(fastCache[1]! - ref4Cache[1]!).max().item(Float.self) <= 1e-4)

        #expect(fastCache.trim(2) == 2)
        try verifyPrefix(steps: 2)
        let fastNext = layer(probe, cache: fastCache, useKernel: true)

        let ref2Cache = Qwen4GDNCache()
        _ = layer(prompt, cache: ref2Cache, useKernel: false)
        _ = layer(verify[0..., ..<2, 0...], cache: ref2Cache, useKernel: false)
        let refNext = layer(probe, cache: ref2Cache, useKernel: false)
        eval(fastNext, refNext)
        #expect(abs(fastNext - refNext).max().item(Float.self) <= 1e-4)
    }

    @Test("2-stage TG-staged split radix QSA topK matches exact reference across seqLen 17, 65, 513, 2049, 4097, and 8193")
    func twoStageQSATopKParityAcrossLengths() throws {
        let lengths: [(seqLen: Int, budget: Int)] = [
            (17, 8), (65, 16), (513, 64), (2049, 64), (4097, 64), (8193, 64),
        ]
        for (idx, item) in lengths.enumerated() {
            let geom = Qwen4QSASparseGeometry(
                numHeads: 8, numKVHeads: 2, headDim: 64,
                indexerHeads: 4, indexerHeadDim: 32, tokenBudget: item.budget, compressRatio: 1
            )
            let scores = MLXRandom.normal([1, 1, item.seqLen], scale: 2.0, key: MLXRandom.key(UInt64(31500 + idx)))
            try Qwen4PhaseA4Fixtures.assertTopKMatches(scores: scores, pastOffset: item.seqLen - 1, geometry: geom)
        }

        let compressedGeom = Qwen4QSASparseGeometry(
            numHeads: 8, numKVHeads: 2, headDim: 64,
            indexerHeads: 4, indexerHeadDim: 32, tokenBudget: 256, compressRatio: 4
        )
        for (idx, groups) in [513, 2049, 8193].enumerated() {
            let scores = MLXRandom.normal([2, 3, groups + 2], scale: 1.5, key: MLXRandom.key(UInt64(31600 + idx)))
            try Qwen4PhaseA4Fixtures.assertTopKMatches(scores: scores, pastOffset: groups * 4 + 2, geometry: compressedGeom)
        }

        let largeBudgetGeom = Qwen4QSASparseGeometry(
            numHeads: 8, numKVHeads: 2, headDim: 64,
            indexerHeads: 4, indexerHeadDim: 32, tokenBudget: 600, compressRatio: 1
        )
        let largeScores = MLXRandom.normal([1, 1, 4205], scale: 1.5, key: MLXRandom.key(31650))
        try Qwen4PhaseA4Fixtures.assertTopKMatches(scores: largeScores, pastOffset: 4204, geometry: largeBudgetGeom)
    }

    @Test("2-stage QSA topK handles cross-tile ties, all-negative-infinity masks, small constant buffers (DJ-12), and CPU fallback")
    func twoStageQSATopKAdversarialEdgeCases() throws {
        let tieGeom = Qwen4QSASparseGeometry(
            numHeads: 8, numKVHeads: 2, headDim: 64,
            indexerHeads: 4, indexerHeadDim: 32, tokenBudget: 8, compressRatio: 1
        )
        for n in [17, 513, 2049, 8193] {
            var crossTile = [Float](repeating: 0.0, count: n)
            crossTile[n - 1] = 10.0
            crossTile[min(100, n - 2)] = 10.0
            if n > 5000 { crossTile[5000] = 10.0 }
            for idx in stride(from: 3, to: n, by: max(1, n / 12)) where crossTile[idx] == 0.0 {
                crossTile[idx] = 5.0
            }
            crossTile[1] = -0.0
            try Qwen4PhaseA4Fixtures.assertTopKMatches(
                scores: MLXArray(crossTile).reshaped(1, 1, n), pastOffset: n - 1, geometry: tieGeom
            )
            let allNegInf = MLXArray([Float](repeating: -.infinity, count: n)).reshaped(1, 1, n)
            try Qwen4PhaseA4Fixtures.assertTopKMatches(scores: allNegInf, pastOffset: n - 1, geometry: tieGeom)
            var sparseFinite = [Float](repeating: -.infinity, count: n)
            (sparseFinite[n - 1], sparseFinite[0], sparseFinite[n / 2]) = (-123.5, 0.0, 42.25)
            try Qwen4PhaseA4Fixtures.assertTopKMatches(
                scores: MLXArray(sparseFinite).reshaped(1, 1, n), pastOffset: n - 1, geometry: tieGeom
            )
        }

        let dj12Geom = Qwen4QSASparseGeometry(
            numHeads: 4, numKVHeads: 2, headDim: 32,
            indexerHeads: 2, indexerHeadDim: 32, tokenBudget: 2, compressRatio: 1
        )
        let smallScores = MLXArray([Float(1.0), 5.0, 5.0, -Float.infinity, 3.0]).reshaped(1, 1, 5)
        try Qwen4PhaseA4Fixtures.assertTopKMatches(scores: smallScores, pastOffset: 4, geometry: dj12Geom)

        Device.withDefaultDevice(.cpu) {
            let cpuScores = MLXArray([Float](repeating: 1.0, count: 65)).reshaped(1, 1, 65)
            #expect(Qwen4QSAMetalKernel.topK(scores: cpuScores, pastOffset: 64, geometry: tieGeom) == nil)
        }
    }
}
