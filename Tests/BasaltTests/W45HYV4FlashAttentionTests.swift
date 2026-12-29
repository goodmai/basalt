@testable import BasaltInference
import BasaltCore
import MLX
import MLXLMCommon
import MLXNN
import Testing

private enum HYV4FlashAttentionTestHelpers {
    static func makeTinyConfig(
        dsaHeads: Int = 4,
        swaHeads: Int = 8,
        slidingWindow: Int = 4,
        gatedMLA: Bool = true,
        sandwichNorm: Bool = true,
        learnableSink: Bool = true
    ) -> HYV4FlashConfiguration {
        HYV4FlashConfiguration { cfg in
            cfg.hiddenSize = 32
            cfg.numHiddenLayers = 2
            cfg.swaPattern = [0, 1]
            cfg.numAttentionHeads = dsaHeads
            cfg.swaNumAttentionHeads = swaHeads
            cfg.qLoraRank = 16
            cfg.kvLoraRank = 16
            cfg.qkNopeHeadDim = 4
            cfg.qkRopeHeadDim = 8
            cfg.vHeadDim = 4
            cfg.rmsNormEps = 1e-5
            cfg.ropeTheta = 10_000_000
            cfg.swaRopeTheta = 10_000
            cfg.slidingWindow = slidingWindow
            cfg.mropeSection = [2, 1, 1]
            cfg.gatedMLA = gatedMLA
            cfg.sandwichNorm = sandwichNorm
            cfg.learnableSink = learnableSink
            cfg.qkNorm = true
            cfg.compressedIndexer = nil
        }
    }

    static func maxAbsDiff(_ lhs: MLXArray, _ rhs: MLXArray) -> Float {
        let diff = MLX.abs(lhs.asType(.float32) - rhs.asType(.float32)).max()
        eval(diff)
        return diff.item(Float.self)
    }

    static func l2Norm(_ x: MLXArray) -> Float {
        let f = x.asType(.float32)
        let norm = MLX.sqrt((f * f).sum())
        eval(norm)
        return norm.item(Float.self)
    }

    static func updateParam(_ attention: HYV4FlashAttention, key: String, value: MLXArray) throws {
        try attention.update(
            parameters: ModuleParameters.unflattened([(key, value)]),
            verify: [.noUnusedKeys, .shapeMismatch]
        )
    }

    static func copyParameters(
        from source: HYV4FlashAttention,
        into target: HYV4FlashAttention,
        excluding excludedPrefixes: [String] = []
    ) throws {
        let pairs: [(String, MLXArray)] = source.parameters().flattened().compactMap { key, value in
            if excludedPrefixes.contains(where: { key == $0 || key.hasPrefix("\($0).") }) {
                return nil
            }
            return (key, stopGradient(value + MLXArray(Float(0)).asType(value.dtype)))
        }
        try target.update(parameters: ModuleParameters.unflattened(pairs), verify: [.noUnusedKeys, .shapeMismatch])
    }

    static func decodeStepByStep(
        _ attention: HYV4FlashAttention,
        x: MLXArray,
        cache: any KVCache
    ) -> MLXArray {
        let total = x.dim(1)
        var outputs: [MLXArray] = []
        outputs.reserveCapacity(total)
        for step in 0 ..< total {
            let token = x[0..., step ..< (step + 1), 0...]
            outputs.append(attention(token, mask: .none, cache: cache))
        }
        return concatenated(outputs, axis: 1)
    }

    static func expectProjectionShapes(_ attn: HYV4FlashAttention, heads: Int) {
        #expect(attn.numHeads == heads)
        #expect(attn.qAProj.weight.shape == [16, 32])
        #expect(attn.qBProj.weight.shape == [heads * 12, 16])
        #expect(attn.kvAProjWithMqa.weight.shape == [24, 32])
        #expect(attn.kvBProj.weight.shape == [heads * 8, 16])
        #expect(attn.oProj.weight.shape == [32, heads * 4])
        #expect(attn.linearGate?.weight.shape == [heads * 4, 32])
        #expect(attn.learnableSinkParam?.shape == [heads])
        #expect(attn.postProjNorm != nil)
    }
}

@Suite("W45HYV4FlashAttentionTests", .serialized)
struct W45HYV4FlashAttentionTests {
    @Test("Asymmetric 32-head DSA and 64-head SWA layers build exact checkpoint projections, caches, and output shapes")
    func asymmetricDSAVsSWAProjectionAndOutputShapes() {
        withRandomState(MLXRandom.RandomState(seed: 45301)) {
            let cfg = HYV4FlashAttentionTestHelpers.makeTinyConfig(
                dsaHeads: 32,
                swaHeads: 64,
                slidingWindow: 4
            )
            let dsa = HYV4FlashAttention(config: cfg, layerIndex: 0)
            let swa = HYV4FlashAttention(config: cfg, layerIndex: 1)

            #expect(dsa.tier == .deepseekSparseAttention)
            #expect(swa.tier == .slidingWindowAttention)
            #expect(dsa.ropeTheta == 10_000_000)
            #expect(swa.ropeTheta == 10_000)
            #expect(dsa.slidingWindow == nil)
            #expect(swa.slidingWindow == 4)
            HYV4FlashAttentionTestHelpers.expectProjectionShapes(dsa, heads: 32)
            HYV4FlashAttentionTestHelpers.expectProjectionShapes(swa, heads: 64)
            #expect(dsa.makeCache() is KVCacheSimple)
            #expect((swa.makeCache() as? RotatingKVCache)?.maxSize == 4)

            let dsaKeys = Set(dsa.parameters().flattened().map(\.0))
            let expectedKeys: Set<String> = [
                "q_a_proj.weight", "q_a_layernorm.weight", "q_b_proj.weight",
                "kv_a_proj_with_mqa.weight", "kv_a_layernorm.weight", "kv_b_proj.weight",
                "o_proj.weight", "linear_gate.weight", "post_proj_norm.weight",
                "learnable_sink_param",
            ]
            #expect(expectedKeys.isSubset(of: dsaKeys))

            let x = MLXRandom.normal([2, 5, 32], dtype: .float32)
            let dsaOut = dsa(x, mask: .causal, cache: nil)
            let swaOut = swa(x, mask: .causal, cache: nil)
            eval(dsaOut, swaOut)
            #expect(dsaOut.shape == [2, 5, 32])
            #expect(swaOut.shape == [2, 5, 32])
            #expect(MLX.all(MLX.isFinite(dsaOut)).item(Bool.self))
            #expect(MLX.all(MLX.isFinite(swaOut)).item(Bool.self))
        }
    }

    @Test("Increasing learnable_sink_param strictly shrinks attention output norm without and with sandwich norm")
    func learnableSinkStrictlyShrinksOutputNorm() throws {
        try withRandomState(MLXRandom.RandomState(seed: 45302)) {
            let cfg = HYV4FlashAttentionTestHelpers.makeTinyConfig(
                gatedMLA: false,
                sandwichNorm: false,
                learnableSink: true
            )
            let attn = HYV4FlashAttention(config: cfg, layerIndex: 0)
            let x = MLXRandom.normal([1, 6, 32], dtype: .float32)

            let sinkLevels: [Float] = [-8.0, 0.0, 4.0, 12.0]
            var norms: [Float] = []
            for level in sinkLevels {
                let sink = MLXArray(Array(repeating: level, count: 4))
                try HYV4FlashAttentionTestHelpers.updateParam(attn, key: "learnable_sink_param", value: sink)
                norms.append(HYV4FlashAttentionTestHelpers.l2Norm(attn(x, mask: .causal, cache: nil)))
            }
            #expect(norms[0] > norms[1])
            #expect(norms[1] > norms[2])
            #expect(norms[2] > norms[3])
            #expect(norms[3] < norms[0] * 0.01)

            let normCfg = HYV4FlashAttentionTestHelpers.makeTinyConfig(
                gatedMLA: false,
                sandwichNorm: true,
                learnableSink: true
            )
            let normedAttn = HYV4FlashAttention(config: normCfg, layerIndex: 0)
            try HYV4FlashAttentionTestHelpers.updateParam(
                normedAttn,
                key: "learnable_sink_param",
                value: MLXArray(Array(repeating: Float(-8.0), count: 4))
            )
            let lowSinkNorm = HYV4FlashAttentionTestHelpers.l2Norm(normedAttn(x, mask: .causal, cache: nil))
            try HYV4FlashAttentionTestHelpers.updateParam(
                normedAttn,
                key: "learnable_sink_param",
                value: MLXArray(Array(repeating: Float(15.0), count: 4))
            )
            let highSinkNorm = HYV4FlashAttentionTestHelpers.l2Norm(normedAttn(x, mask: .causal, cache: nil))
            #expect(highSinkNorm < lowSinkNorm)
        }
    }
}

extension W45HYV4FlashAttentionTests {
    @Test("Elementwise linear_gate modulates output at 0.5x for zero weights, zeroes output for negative logits, and matches ungated at saturation")
    func elementwiseLinearGateModulatesAndZeroesOutput() throws {
        try withRandomState(MLXRandom.RandomState(seed: 45303)) {
            let gatedCfg = HYV4FlashAttentionTestHelpers.makeTinyConfig(
                gatedMLA: true,
                sandwichNorm: false,
                learnableSink: false
            )
            let ungatedCfg = HYV4FlashAttentionTestHelpers.makeTinyConfig(
                gatedMLA: false,
                sandwichNorm: false,
                learnableSink: false
            )
            let gated = HYV4FlashAttention(config: gatedCfg, layerIndex: 0)
            let ungated = HYV4FlashAttention(config: ungatedCfg, layerIndex: 0)
            try HYV4FlashAttentionTestHelpers.copyParameters(from: gated, into: ungated, excluding: ["linear_gate"])

            let x = MLX.abs(MLXRandom.normal([1, 4, 32], dtype: .float32)) + Float(1.0)
            let baseOut = ungated(x, mask: .causal, cache: nil)
            let gateShape = try #require(gated.linearGate?.weight.shape)

            try HYV4FlashAttentionTestHelpers.updateParam(gated, key: "linear_gate.weight", value: MLXArray.zeros(gateShape, dtype: .float32))
            #expect(HYV4FlashAttentionTestHelpers.maxAbsDiff(gated(x, mask: .causal, cache: nil), baseOut * Float(0.5)) < 1e-5)

            try HYV4FlashAttentionTestHelpers.updateParam(gated, key: "linear_gate.weight", value: MLXArray.ones(gateShape, dtype: .float32) * Float(-50.0))
            let maxZeroed = MLX.abs(gated(x, mask: .causal, cache: nil).asType(.float32)).max()
            eval(maxZeroed)
            #expect(maxZeroed.item(Float.self) < 1e-6)

            try HYV4FlashAttentionTestHelpers.updateParam(gated, key: "linear_gate.weight", value: MLXArray.ones(gateShape, dtype: .float32) * Float(50.0))
            #expect(HYV4FlashAttentionTestHelpers.maxAbsDiff(gated(x, mask: .causal, cache: nil), baseOut) < 1e-5)

            let halfRows = gateShape[0] / 2
            let splitWeight = concatenated([
                MLXArray.ones([halfRows, gateShape[1]], dtype: .float32) * Float(50.0),
                MLXArray.ones([gateShape[0] - halfRows, gateShape[1]], dtype: .float32) * Float(-50.0),
            ], axis: 0)
            try HYV4FlashAttentionTestHelpers.updateParam(gated, key: "linear_gate.weight", value: splitWeight)
            let partialOut = gated(x, mask: .causal, cache: nil)
            #expect(HYV4FlashAttentionTestHelpers.l2Norm(partialOut) > 1e-4)
            #expect(HYV4FlashAttentionTestHelpers.maxAbsDiff(partialOut, baseOut) > 1e-4)
        }
    }

    @Test("DSA prefill matches token-by-token and multi-chunk cached decode within 1e-4")
    func dsaPrefillVsCachedDecodeParity() throws {
        try withRandomState(MLXRandom.RandomState(seed: 45304)) {
            let cfg = HYV4FlashAttentionTestHelpers.makeTinyConfig()
            let attn = HYV4FlashAttention(config: cfg, layerIndex: 0)
            try HYV4FlashAttentionTestHelpers.updateParam(
                attn,
                key: "learnable_sink_param",
                value: MLXArray([Float(-1.0), Float(0.25), Float(1.5), Float(-0.5)])
            )
            let x = MLXRandom.normal([1, 10, 32], dtype: .float32)
            let prefillOut = attn(x, mask: .causal, cache: nil)

            let stepCache = attn.makeCache()
            #expect(stepCache is KVCacheSimple)
            let stepOut = HYV4FlashAttentionTestHelpers.decodeStepByStep(attn, x: x, cache: stepCache)
            #expect(stepCache.offset == 10)
            #expect(HYV4FlashAttentionTestHelpers.maxAbsDiff(prefillOut, stepOut) < 1e-4)

            let chunkCache = attn.makeCache()
            let chunk1 = attn(x[0..., 0 ..< 4, 0...], mask: .causal, cache: chunkCache)
            let chunk2 = attn(x[0..., 4 ..< 7, 0...], mask: .causal, cache: chunkCache)
            let tail = HYV4FlashAttentionTestHelpers.decodeStepByStep(attn, x: x[0..., 7 ..< 10, 0...], cache: chunkCache)
            let chunkedOut = concatenated([chunk1, chunk2, tail], axis: 1)
            #expect(chunkCache.offset == 10)
            #expect(HYV4FlashAttentionTestHelpers.maxAbsDiff(prefillOut, chunkedOut) < 1e-4)
        }
    }
}

extension W45HYV4FlashAttentionTests {
    @Test("SWA prefill matches token-by-token decode and multi-token RotatingKVCache eviction beyond slidingWindow within 1e-4")
    func swaPrefillVsCachedDecodeAndMultiTokenEvictionParity() throws {
        try withRandomState(MLXRandom.RandomState(seed: 45305)) {
            let window = 4
            let cfg = HYV4FlashAttentionTestHelpers.makeTinyConfig(slidingWindow: window)
            let attn = HYV4FlashAttention(config: cfg, layerIndex: 1)
            try HYV4FlashAttentionTestHelpers.updateParam(
                attn,
                key: "learnable_sink_param",
                value: MLXArray([Float(-0.8), Float(0.1), Float(0.6), Float(-0.2), Float(1.1), Float(0.0), Float(-1.2), Float(0.4)])
            )
            let x = MLXRandom.normal([1, 11, 32], dtype: .float32)
            let prefillOut = attn(x, mask: .causal, cache: nil)

            let stepCache = attn.makeCache()
            #expect((stepCache as? RotatingKVCache)?.maxSize == window)
            let stepOut = HYV4FlashAttentionTestHelpers.decodeStepByStep(attn, x: x, cache: stepCache)
            #expect(stepCache.offset == 11)
            #expect(HYV4FlashAttentionTestHelpers.maxAbsDiff(prefillOut, stepOut) < 1e-4)

            let chunkCache = attn.makeCache()
            let mask1 = chunkCache.makeMask(n: 6, windowSize: window, returnArray: false)
            let chunk1 = attn(x[0..., 0 ..< 6, 0...], mask: mask1, cache: chunkCache)
            let mask2 = chunkCache.makeMask(n: 3, windowSize: window, returnArray: false)
            let chunk2 = attn(x[0..., 6 ..< 9, 0...], mask: mask2, cache: chunkCache)
            let tok9 = attn(x[0..., 9 ..< 10, 0...], mask: .none, cache: chunkCache)
            let tok10 = attn(x[0..., 10 ..< 11, 0...], mask: .none, cache: chunkCache)
            let chunkedOut = concatenated([chunk1, chunk2, tok9, tok10], axis: 1)
            #expect(chunkCache.offset == 11)
            #expect(HYV4FlashAttentionTestHelpers.maxAbsDiff(prefillOut, chunkedOut) < 1e-4)

            let deltaFirst = concatenated([x[0..., 0 ..< 1, 0...] + Float(5.0), x[0..., 1 ..< 11, 0...]], axis: 1)
            let perturbedOut = attn(deltaFirst, mask: .causal, cache: nil)
            #expect(HYV4FlashAttentionTestHelpers.maxAbsDiff(prefillOut[0..., 0 ..< 1, 0...], perturbedOut[0..., 0 ..< 1, 0...]) > 1e-4)
            #expect(HYV4FlashAttentionTestHelpers.maxAbsDiff(prefillOut[0..., window ..< 11, 0...], perturbedOut[0..., window ..< 11, 0...]) < 1e-5)
        }
    }

    @Test("DSA compressed_indexer attaches only on DSA layers, bypasses below candidateTopK, and activates above candidateTopK")
    func dsaCompressedIndexerPlacementAndActivation() throws {
        try withRandomState(MLXRandom.RandomState(seed: 45306)) {
            var indexedCfg = HYV4FlashAttentionTestHelpers.makeTinyConfig()
            indexedCfg.compressedIndexer = HYV4FlashCompressedIndexerConfig { idx in
                idx.numHeads = 4
                idx.headDim = 16
                idx.compressRatio = 4
                idx.groupTopK = 2
                idx.candidateTopK = 4
                idx.ropeHeadDim = 8
            }
            var plainCfg = indexedCfg
            plainCfg.compressedIndexer = nil

            let dsaIndexed = HYV4FlashAttention(config: indexedCfg, layerIndex: 0)
            let swaWithIndexerCfg = HYV4FlashAttention(config: indexedCfg, layerIndex: 1)
            let dsaPlain = HYV4FlashAttention(config: plainCfg, layerIndex: 0)
            try HYV4FlashAttentionTestHelpers.copyParameters(
                from: dsaIndexed,
                into: dsaPlain,
                excluding: ["compressed_indexer"]
            )

            #expect(dsaIndexed.compressedIndexer != nil)
            #expect(swaWithIndexerCfg.compressedIndexer == nil)

            let shortX = MLXRandom.normal([1, 4, 32], dtype: .float32)
            #expect(HYV4FlashAttentionTestHelpers.maxAbsDiff(
                dsaIndexed(shortX, mask: .causal, cache: nil),
                dsaPlain(shortX, mask: .causal, cache: nil)
            ) < 1e-5)

            let longX = MLXRandom.normal([1, 8, 32], dtype: .float32)
            let longIndexed = dsaIndexed(longX, mask: .causal, cache: nil)
            let longPlain = dsaPlain(longX, mask: .causal, cache: nil)
            eval(longIndexed, longPlain)
            #expect(longIndexed.shape == [1, 8, 32])
            #expect(MLX.all(MLX.isFinite(longIndexed)).item(Bool.self))
            #expect(HYV4FlashAttentionTestHelpers.maxAbsDiff(longIndexed, longPlain) > 1e-5)
        }
    }
}

extension W45HYV4FlashAttentionTests {
    @Test("Compressed DSA keeps the same causal groups across prefill, decode, copies and trimmed prefixes")
    func compressedPrefixParity() throws {
        try withRandomState(MLXRandom.RandomState(seed: 45219)) {
            var cfg = HYV4FlashAttentionTestHelpers.makeTinyConfig()
            cfg.compressedIndexer = HYV4FlashCompressedIndexerConfig {
                $0.numHeads = 4
                $0.headDim = 16
                $0.compressRatio = 2
                $0.groupTopK = 4
                $0.candidateTopK = 8
                $0.ropeHeadDim = 8
            }
            let attn = HYV4FlashAttention(config: cfg, layerIndex: 0)
            let indexer = try #require(attn.compressedIndexer)
            #expect(indexer.queryProjection.weight.shape == [64, cfg.qLoraRank])
            #expect(indexer.keyNorm.weight.shape == [16])
            let x = MLXRandom.normal([1, 17, 32], dtype: .float32)
            let full = attn(x, mask: .causal, cache: nil)
            let cache = try #require(attn.makeCache() as? HYV4FlashDSAKVCache)
            let steps = HYV4FlashAttentionTestHelpers.decodeStepByStep(attn, x: x, cache: cache)
            #expect(HYV4FlashAttentionTestHelpers.maxAbsDiff(full, steps) < 1e-4)
            let copy = try #require(cache.copy() as? HYV4FlashDSAKVCache)
            try #require(copy.trim(8) == 8)
            #expect(cache.offset == 17)
            let restored = HYV4FlashDSAKVCache()
            restored.state = copy.state
            try #require(restored.offset == 9)
            #expect(restored.isTrimmable)
            let tail = attn(x[0..., 9..., 0...], mask: .causal, cache: restored)
            #expect(HYV4FlashAttentionTestHelpers.maxAbsDiff(full[0..., 9..., 0...], tail) < 1e-4)
            #expect(copy.offset == 9)
        }
    }
}
