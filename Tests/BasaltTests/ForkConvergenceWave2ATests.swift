import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltInference

private enum Wave2AFixtures {
    static func maxAbsDiff(_ a: MLXArray, _ b: MLXArray) -> Float {
        let diff = abs(a.asType(.float32) - b.asType(.float32)).max()
        eval(diff)
        return diff.item(Float.self)
    }

    static func makeConfig(ropeScaling: [String: StringOrNumber]? = nil) -> (BasaltMLAConfig, MLAConfig) {
        let basalt = BasaltMLAConfig(
            heads: 4, kvLoraRank: 32, qkNopeHeadDim: 32, qkRopeHeadDim: 16, vHeadDim: 32, ropeScaling: ropeScaling
        )
        let stock = MLAConfig(
            heads: 4, kvLoraRank: 32, qkNopeHeadDim: 32, qkRopeHeadDim: 16, vHeadDim: 32, ropeScaling: ropeScaling
        )
        return (basalt, stock)
    }

    static func makePerHeadPair(
        quantized: Bool
    ) throws -> (BasaltMLAProjections, MLAProjections) {
        let bEmbed = BasaltMultiLinear(inputDims: 32, outputDims: 32, numHeads: 4)
        let sEmbed = MultiLinear(inputDims: 32, outputDims: 32, numHeads: 4)
        let bUnembed = BasaltMultiLinear(inputDims: 32, outputDims: 32, numHeads: 4)
        let sUnembed = MultiLinear(inputDims: 32, outputDims: 32, numHeads: 4)
        let wEmbed = MLXRandom.normal([4, 32, 32], dtype: .float32) * Float(0.2)
        let wUnembed = MLXRandom.normal([4, 32, 32], dtype: .float32) * Float(0.2)
        try bEmbed.update(parameters: ModuleParameters.unflattened(["weight": wEmbed]), verify: .all)
        try sEmbed.update(parameters: ModuleParameters.unflattened(["weight": wEmbed]), verify: .all)
        try bUnembed.update(parameters: ModuleParameters.unflattened(["weight": wUnembed]), verify: .all)
        try sUnembed.update(parameters: ModuleParameters.unflattened(["weight": wUnembed]), verify: .all)
        if quantized {
            let bQEmbed = bEmbed.toQuantized(groupSize: 32, bits: 4, mode: .affine)
            let sQEmbed = sEmbed.toQuantized(groupSize: 32, bits: 4, mode: .affine)
            let bQUnembed = bUnembed.toQuantized(groupSize: 32, bits: 4, mode: .affine)
            let sQUnembed = sUnembed.toQuantized(groupSize: 32, bits: 4, mode: .affine)
            return (try .checkedPerHead(embedQ: bQEmbed, unembedOut: bQUnembed), .perHead(embedQ: sQEmbed, unembedOut: sQUnembed))
        }
        return (.perHead(embedQ: bEmbed, unembedOut: bUnembed), .perHead(embedQ: sEmbed, unembedOut: sUnembed))
    }

    static func makeCombinedPair(quantized: Bool) -> (BasaltMLAProjections, MLAProjections) {
        let weight = MLXRandom.normal([4 * (32 + 32), 32], dtype: .float32) * Float(0.2)
        let kvB: Linear = quantized
            ? QuantizedLinear(weight: weight, bias: nil, groupSize: 32, bits: 4, mode: .affine)
            : Linear(weight: weight, bias: nil)
        return (.combined(kvB), .combined(kvB))
    }
}

@Suite("Wave 2A Fork Convergence: BasaltMLAShim and BasaltCacheRoundAdapter (#102)")
struct ForkConvergenceWave2ATests {
    @Test("BasaltMultiLinear and BasaltQuantizedMultiLinear match MLXLMCommon MultiLinear and QuantizedMultiLinear within 1e-5")
    func multiLinearAndQuantizedParity() throws {
        try withRandomState(MLXRandom.RandomState(seed: 10201)) {
            let weight = MLXRandom.normal([4, 32, 64], dtype: .float32) * Float(0.2)
            let xForward = MLXRandom.normal([2, 4, 5, 64], dtype: .float32) * Float(0.3)
            let xBroadcast = MLXRandom.normal([2, 1, 5, 32], dtype: .float32) * Float(0.3)

            let basalt = BasaltMultiLinear(inputDims: 64, outputDims: 32, numHeads: 4)
            let stock = MultiLinear(inputDims: 64, outputDims: 32, numHeads: 4)
            try basalt.update(parameters: ModuleParameters.unflattened(["weight": weight]), verify: .all)
            try stock.update(parameters: ModuleParameters.unflattened(["weight": weight]), verify: .all)

            #expect(Wave2AFixtures.maxAbsDiff(callBasaltMultiLinear(basalt, xForward), callMultiLinear(stock, xForward)) <= 1e-5)
            #expect(Wave2AFixtures.maxAbsDiff(callBasaltMultiLinear(basalt, xBroadcast, transpose: false), callMultiLinear(stock, xBroadcast, transpose: false)) <= 1e-5)

            let unquantizable = BasaltMultiLinear(inputDims: 24, outputDims: 16, numHeads: 4)
            #expect(unquantizable.toQuantized(groupSize: 32, bits: 4, mode: .affine) === unquantizable)

            let qBasalt = try #require(basalt.toQuantized(groupSize: 32, bits: 4, mode: .affine) as? BasaltQuantizedMultiLinear)
            let qStock = try #require(stock.toQuantized(groupSize: 32, bits: 4, mode: .affine) as? QuantizedMultiLinear)
            #expect(qBasalt.groupSize == qStock.groupSize && qBasalt.bits == qStock.bits && qBasalt.mode == qStock.mode)
            #expect(Set(qBasalt.parameters().flattened().map(\.0)) == Set(["weight", "scales", "biases"]))
            #expect(Wave2AFixtures.maxAbsDiff(callBasaltMultiLinear(qBasalt, xForward), callMultiLinear(qStock, xForward)) <= 1e-5)
            #expect(Wave2AFixtures.maxAbsDiff(callBasaltMultiLinear(qBasalt, xBroadcast, transpose: false), callMultiLinear(qStock, xBroadcast, transpose: false)) <= 1e-5)
        }
    }

    @Test("BasaltMLAConfig softmaxScale, dimensions, and validation match MLXLMCommon.MLAConfig")
    func mlaConfigParityAndValidation() throws {
        let ropeScaling: [String: StringOrNumber] = ["factor": .float(40), "mscale_all_dim": .float(1.0)]
        let (basalt, stock) = Wave2AFixtures.makeConfig(ropeScaling: ropeScaling)
        #expect(abs(basalt.scale - stock.scale) <= 1e-6)
        #expect(basalt.qkHeadDim == stock.qkHeadDim)
        #expect(basalt.latentElementsPerToken == stock.latentElementsPerToken)
        #expect(abs(BasaltMLAConfig.softmaxScale(qkHeadDim: 48, ropeScaling: nil) - MLAConfig.softmaxScale(qkHeadDim: 48, ropeScaling: nil)) <= 1e-6)
        try basalt.validate(context: "wave2a")

        let invalid = BasaltMLAConfig(heads: 4, kvLoraRank: 32, qkNopeHeadDim: 32, qkRopeHeadDim: 15, vHeadDim: 32, ropeScaling: nil)
        #expect(throws: (any Error).self) { try invalid.validate(context: "odd_rope") }
        let nonPositive = BasaltMLAConfig(heads: 0, kvLoraRank: 32, qkNopeHeadDim: 32, qkRopeHeadDim: 16, vHeadDim: 32, ropeScaling: nil)
        #expect(throws: (any Error).self) { try nonPositive.validate(context: "zero_heads") }
    }

    @Test("BasaltMLAProjections and BasaltMLAConfig match MLXLMCommon across perHead, combined, quantized, absorbed, and expanded paths",
          arguments: [false, true], [false, true])
    func mlaProjectionsAndAttentionParity(combined: Bool, quantized: Bool) throws {
        try withRandomState(MLXRandom.RandomState(seed: 10202)) {
            let (basalt, stock) = Wave2AFixtures.makeConfig(ropeScaling: ["factor": .float(16), "mscale_all_dim": .float(0.7)])
            let (bProj, sProj) = combined
                ? Wave2AFixtures.makeCombinedPair(quantized: quantized)
                : try Wave2AFixtures.makePerHeadPair(quantized: quantized)
            try bProj.validate(basalt, context: "wave2a")
            try sProj.validate(stock, context: "wave2a")

            let qNope = MLXRandom.normal([2, 4, 6, 32], dtype: .float32) * Float(0.2)
            let qPe = MLXRandom.normal([2, 4, 6, 16], dtype: .float32) * Float(0.2)
            let latent = MLXRandom.normal([2, 1, 10, 32], dtype: .float32) * Float(0.2)
            let pe = MLXRandom.normal([2, 1, 10, 16], dtype: .float32) * Float(0.2)

            #expect(Wave2AFixtures.maxAbsDiff(bProj.absorbQuery(qNope, basalt), sProj.absorbQuery(qNope, stock)) <= 1e-5)
            #expect(Wave2AFixtures.maxAbsDiff(bProj.keys(latent, basalt), sProj.keys(latent, stock)) <= 1e-5)
            #expect(Wave2AFixtures.maxAbsDiff(bProj.unembed(latent, basalt), sProj.unembed(latent, stock)) <= 1e-5)
            #expect(Wave2AFixtures.maxAbsDiff(basalt.expandedKeys(latent: latent, pe: pe, projections: bProj), stock.expandedKeys(latent: latent, pe: pe, projections: sProj)) <= 1e-5)

            let boolMask = MLXFast.ScaledDotProductAttentionMaskMode.array(createCausalMask(n: 6, offset: 4))
            let floatMask = MLXFast.ScaledDotProductAttentionMaskMode.array(MLXArray.zeros([1, 1, 6, 10], dtype: .float32))
            for mask in [MLXFast.ScaledDotProductAttentionMaskMode.causal, .none, boolMask, floatMask] {
                let bAbs = basalt.absorbedAttention(qNope: qNope, qPe: qPe, latent: latent, pe: pe, mask: mask, projections: bProj)
                let sAbs = stock.absorbedAttention(qNope: qNope, qPe: qPe, latent: latent, pe: pe, mask: mask, projections: sProj)
                #expect(Wave2AFixtures.maxAbsDiff(bAbs, sAbs) <= 1e-5)

                let bExp = basalt.expandedAttention(qNope: qNope, qPe: qPe, latent: latent, pe: pe, mask: mask, projections: bProj)
                let sExp = stock.expandedAttention(qNope: qNope, qPe: qPe, latent: latent, pe: pe, mask: mask, projections: sProj)
                #expect(Wave2AFixtures.maxAbsDiff(bExp, sExp) <= 1e-5)

                let bAuto = basalt.attention(qNope: qNope, qPe: qPe, latent: latent, pe: pe, mask: mask, projections: bProj)
                let sAuto = stock.attention(qNope: qNope, qPe: qPe, latent: latent, pe: pe, mask: mask, projections: sProj)
                #expect(Wave2AFixtures.maxAbsDiff(bAuto, sAuto) <= 1e-5)
            }

            let longQNope = MLXRandom.normal([1, 4, 65, 32], dtype: .float32) * Float(0.2)
            let longQPe = MLXRandom.normal([1, 4, 65, 16], dtype: .float32) * Float(0.2)
            let longLatent = MLXRandom.normal([1, 1, 65, 32], dtype: .float32) * Float(0.2)
            let longPe = MLXRandom.normal([1, 1, 65, 16], dtype: .float32) * Float(0.2)
            let bLong = basalt.attention(qNope: longQNope, qPe: longQPe, latent: longLatent, pe: longPe, mask: .causal, projections: bProj)
            let sLong = stock.attention(qNope: longQNope, qPe: longQPe, latent: longLatent, pe: longPe, mask: .causal, projections: sProj)
            #expect(Wave2AFixtures.maxAbsDiff(bLong, sLong) <= 1e-5)
        }
    }

    @Test("BasaltMLAProjections.validate rejects invalid module types, biases, shapes, and NVFP4 global scales")
    func mlaProjectionValidationRejections() {
        let (basalt, _) = Wave2AFixtures.makeConfig()
        #expect(throws: (any Error).self) {
            try BasaltMLAProjections.checkedPerHead(embedQ: Linear(32, 32), unembedOut: Linear(32, 32)).validate(basalt, context: "wrong_type")
        }
        #expect(throws: (any Error).self) {
            try BasaltMLAProjections.combined(Linear(32, 4 * 64, bias: true)).validate(basalt, context: "has_bias")
        }
        #expect(throws: (any Error).self) {
            try BasaltMLAProjections.combined(Linear(32, 4 * 32, bias: false)).validate(basalt, context: "wrong_rows")
        }
        let mismatchedGroup = QuantizedLinear(
            weight: MLXArray.zeros([4 * 64, 64], dtype: .float32), bias: nil, groupSize: 64, bits: 4, mode: .affine
        )
        #expect(throws: (any Error).self) {
            try BasaltMLAProjections.combined(mismatchedGroup).validate(basalt, context: "bad_group")
        }
        let nvfp4Weight = MLXArray.zeros([4 * 64, 32], dtype: .float32)
        let nvfp4 = QuantizedLinear(
            weight: nvfp4Weight, bias: nil, groupSize: 16, bits: 4, mode: .nvfp4, globalScale: MLXArray(Float(1))
        )
        #expect(throws: (any Error).self) {
            try BasaltMLAProjections.combined(nvfp4).validate(basalt, context: "nvfp4_global_scale")
        }
    }

    @Test("BasaltCacheRoundAdapter manages staged round lifecycle across wrapped rotating and simple caches")
    func cacheRoundAdapterLifecycle() throws {
        let rotating = RotatingKVCache(maxSize: 8, keep: 2)
        let simple = KVCacheSimple()
        let cache: [KVCache] = [rotating, simple]

        let prefillK = MLXArray.ones([1, 1, 10, 4], dtype: .float32)
        let prefillV = MLXArray.ones([1, 1, 10, 4], dtype: .float32)
        _ = rotating.update(keys: prefillK, values: prefillV)
        _ = simple.update(keys: prefillK, values: prefillV)
        #expect(rotating.offset == 10 && simple.offset == 10)

        #expect(BasaltCacheRoundAdapter.canStageRounds(cache, maximumPositions: 4))
        #expect(rotating.offset == 10 && simple.offset == 10)
        #expect(PromptLookupTokenIterator.stagesRounds(cache))

        let commitAdapter = try #require(BasaltCacheRoundAdapter(cache, maximumPositions: 4))
        #expect(commitAdapter.isRoundOpen)
        #expect(commitAdapter.processedTokenCount == 10)
        #expect(commitAdapter.caches.count == 2)

        let draftK = MLXArray.ones([1, 1, 3, 4], dtype: .float32)
        let draftV = MLXArray.ones([1, 1, 3, 4], dtype: .float32)
        _ = commitAdapter.caches[0].update(keys: draftK, values: draftV)
        _ = commitAdapter.caches[1].update(keys: draftK, values: draftV)
        #expect(rotating.offset == 10)

        let retained = commitAdapter.commit(retaining: 2)
        #expect(retained == 2)
        #expect(!commitAdapter.isRoundOpen)
        #expect(commitAdapter.processedTokenCount == 12)
        #expect(rotating.offset == 12 && simple.offset == 12)

        let rollbackAdapter = try #require(BasaltCacheRoundAdapter(cache, maximumPositions: 4))
        _ = rollbackAdapter.caches[0].update(keys: draftK, values: draftV)
        _ = rollbackAdapter.caches[1].update(keys: draftK, values: draftV)
        let discarded = rollbackAdapter.rollback()
        #expect(discarded == 3)
        #expect(!rollbackAdapter.isRoundOpen)
        #expect(rollbackAdapter.processedTokenCount == 12)
        #expect(rotating.offset == 12 && simple.offset == 12)

        let nested: [KVCache] = [CacheList(KVCacheSimple(), KVCacheSimple())]
        #expect(BasaltCacheRoundAdapter(nested, maximumPositions: 4) == nil)
        #expect(!BasaltCacheRoundAdapter.canStageRounds(nested, maximumPositions: 4))
    }
}
