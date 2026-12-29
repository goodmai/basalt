@testable import BasaltInference
import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXVLM
import Testing

private final class HYV4FlashResidualProbe: ForwardProbe {
    var recordedLayers: [Int] = []
    var recordedShapes: [Int: [Int]] = [:]

    func residual(layer: Int, _ hidden: MLXArray) -> MLXArray {
        recordedLayers.append(layer)
        recordedShapes[layer] = hidden.shape
        return hidden
    }

    func wantsAttention(layer: Int) -> Bool { false }
    func attentionWeights(layer: Int, _ probs: MLXArray) {}
    func headMask(layer: Int) -> MLXArray? { nil }
    func routerLogits(layer: Int, _ logits: MLXArray) {}
    func expertMask(layer: Int) -> MLXArray? { nil }
    func routerTopK(layer: Int, indices: MLXArray, gates: MLXArray) {}
}

private enum HYV4FlashModelTestFixtures {
    static func makeTinyConfig(
        includeEngram: Bool = true,
        includeVision: Bool = true,
        includeDFly: Bool = true,
        slidingWindow: Int = 12
    ) throws -> HYV4FlashConfiguration {
        try HYV4FlashConfiguration { cfg in
            configureBackbone(&cfg, slidingWindow: slidingWindow)
            cfg.compressedIndexer = makeIndexerConfig()
            cfg.engram = includeEngram ? makeEngramConfig() : nil
            cfg.visionConfig = includeVision ? makeVisionConfig() : nil
            cfg.dflyConfig = includeDFly ? makeDFlyConfig() : nil
        }.validated()
    }

    private static func configureBackbone(_ cfg: inout HYV4FlashConfiguration, slidingWindow: Int) {
        cfg.modelType = HYV4FlashModel.modelType
        cfg.hiddenSize = 32
        cfg.numHiddenLayers = 4
        cfg.vocabSize = 128
        cfg.maxPositionEmbeddings = 256
        cfg.rmsNormEps = 1e-5
        cfg.tieWordEmbeddings = false
        cfg.enableLMHeadFP32 = true
        cfg.sandwichNorm = true
        cfg.numAttentionHeads = 4
        cfg.swaNumAttentionHeads = 8
        cfg.qLoraRank = 16
        cfg.kvLoraRank = 16
        cfg.qkNopeHeadDim = 8
        cfg.qkRopeHeadDim = 8
        cfg.vHeadDim = 8
        cfg.slidingWindow = slidingWindow
        cfg.ropeTheta = 10_000_000
        cfg.swaRopeTheta = 10_000
        cfg.mropeSection = [2, 1, 1]
        cfg.gatedMLA = true
        cfg.learnableSink = true
        cfg.qkNorm = true
        cfg.swaPattern = [0, 1, 0, 1]
        cfg.enableIHC = true
        cfg.hcMult = 4
        cfg.hcMagnitude = 2.0
        cfg.hcEps = 1e-6
        cfg.firstKDenseReplace = 1
        cfg.intermediateSize = 64
        cfg.moeIntermediateSize = 16
        cfg.moeLatentSize = 16
        cfg.nRoutedExperts = 4
        cfg.nSharedExperts = 1
        cfg.numExpertsPerTok = 2
        cfg.routedScalingFactor = 2.0
        cfg.normTopkProb = true
        cfg.swigluLimit = 10.0
    }

    private static func makeIndexerConfig() -> HYV4FlashCompressedIndexerConfig {
        HYV4FlashCompressedIndexerConfig { idx in
            idx.numHeads = 2
            idx.headDim = 16
            idx.compressRatio = 2
            idx.keyPooling = "gated"
            idx.groupTopK = 4
            idx.candidateTopK = 16
            idx.ropeHeadDim = 8
            idx.intraGroupAPE = true
        }
    }

    private static func makeEngramConfig() -> HYV4FlashEngramConfig {
        HYV4FlashEngramConfig { eng in
            eng.rawLayerIDs = [2]
            eng.maxNgramSize = 3
            eng.nHeadPerNgram = 2
            eng.nEmbedPerNgram = 16
            eng.hcMult = 4
            eng.vocabSizesPerHead = [17, 19, 23, 29]
            eng.oneBasedLayerIDs = true
        }
    }

    private static func makeVisionConfig() -> HYV4FlashVisionConfig {
        HYV4FlashVisionConfig { vis in
            vis.hiddenSize = 16
            vis.intermediateSize = 32
            vis.numHiddenLayers = 1
            vis.numAttentionHeads = 4
            vis.patchSize = 4
            vis.spatialMergeSize = 2
            vis.ropeTheta = 10_000
            vis.layerNormEps = 1e-6
            vis.minResolution = 8
            vis.maxResolution = 16
            vis.imageStartTokenId = 118
            vis.imageEndTokenId = 119
            vis.imageTokenId = 120
            vis.imageNewlineTokenId = 121
        }
    }

    private static func makeDFlyConfig() -> HYV4FlashDFlyConfig {
        HYV4FlashDFlyConfig { dfly in
            dfly.blockSize = 4
            dfly.numLayers = 1
            dfly.targetKVLayers = [0, 2]
            dfly.intermediateSize = 32
            dfly.enableIHC = false
            dfly.attnCausal = true
            dfly.logitCorrectionRank = 8
            dfly.logitCorrectionNumSlots = 3
            dfly.hasOwnLMHead = false
        }
    }

    static func makeSeededModel(
        seed: UInt64,
        includeEngram: Bool = true,
        includeVision: Bool = true,
        includeDFly: Bool = true,
        slidingWindow: Int = 12
    ) throws -> HYV4FlashModel {
        let cfg = try makeTinyConfig(
            includeEngram: includeEngram,
            includeVision: includeVision,
            includeDFly: includeDFly,
            slidingWindow: slidingWindow
        )
        return withRandomState(MLXRandom.RandomState(seed: seed)) {
            let model = HYV4FlashModel(cfg)
            eval(model)
            return model
        }
    }

    static func makeSanitizeFixture(model: HYV4FlashModel, patchOIHW: MLXArray) -> [String: MLXArray] {
        let hidden = model.config.hiddenSize
        let moeInter = model.config.moeIntermediateSize
        let moeLatent = model.config.moeLatentSize
        let experts = model.config.nRoutedExperts
        var raw: [String: MLXArray] = [
            "language_model.model.embed_tokens.weight": MLXArray.zeros([128, hidden], dtype: .bfloat16),
            "language_model.lm_head.weight": MLXArray.ones([128, hidden], dtype: .bfloat16),
            "model.layers.0.self_attn.rotary_emb.inv_freq": MLXArray.ones([4], dtype: .float32),
            "vit.embeddings.position_ids": MLXArray(Int32(0) ..< Int32(4)),
            "model.layers.1.mlp.experts.gate_up_proj": MLXArray.zeros([experts, 2 * moeInter, moeLatent], dtype: .float32),
            "model.layers.1.mlp.experts.down_proj": MLXArray.zeros([experts, moeLatent, moeInter], dtype: .float32),
            "model.dfly_layers.0.self_attn.q_a_proj.weight": MLXArray.zeros([16, hidden], dtype: .float32),
            "model.mtp_fusion.eh_proj.weight": MLXArray.zeros([hidden, hidden * 2], dtype: .float32),
            "model.logit_correction.slot_scale": MLXArray.ones([3], dtype: .float32),
            "model.confidence_head.weight": MLXArray.zeros([1, hidden], dtype: .float32),
            "model.dfly_final_norm.weight": MLXArray.ones([hidden], dtype: .float32),
            "model.layers.1.engram_layer.multi_head_embedding.embedding.weight": MLXArray.zeros([88, 8], dtype: .float32),
            "vit.embeddings.patch_embedding.weight": patchOIHW,
            "vit.layers.0.self_attn.q_proj.weight": MLXArray.zeros([16, 16], dtype: .float32),
            "vit.perceive.proj.0.weight": MLXArray.zeros([hidden, 64], dtype: .float32),
        ]
        for slot in 0 ..< 4 {
            raw["model.layers.1.engram_layer.unified_per_hc_scales.\(slot)"] = MLXArray.full(
                [hidden], values: MLXArray(Float(slot + 1)), dtype: .float32
            )
        }
        return raw
    }

    static func maxAbsDiff(_ lhs: MLXArray, _ rhs: MLXArray) -> Float {
        let diff = MLX.abs(lhs.asType(.float32) - rhs.asType(.float32)).max()
        eval(diff)
        return diff.item(Float.self)
    }

    static func greedyTokens(_ logits: MLXArray) -> [Int32] {
        let ids = argMax(logits, axis: -1).asType(.int32).reshaped(-1)
        eval(ids)
        return ids.asArray(Int32.self)
    }
}

@Suite("W45HYV4FlashModelTests", .serialized)
struct W45HYV4FlashModelTests {
    @Test("Tiny 4-layer HYV4FlashModel wires all 6 subsystems, hybrid caches, FP32 logits, LMOutput.state, and probe")
    func fullSubsystemForwardDecodeAndProbe() throws {
        let model = try HYV4FlashModelTestFixtures.makeSeededModel(seed: 45901)
        #expect(model.kvHeads == [4, 8, 4, 8])
        #expect(model.model.layers[0].mlp is HYV4FlashDenseMLP)
        #expect(model.model.layers[1].mlp is HYV4FlashLatentMoE)
        #expect(model.model.layers[0].engramLayer == nil && model.model.layers[1].engramLayer != nil)
        #expect(model.model.layers[2].engramLayer == nil && model.model.layers[3].engramLayer == nil)
        #expect(model.model.hcHead != nil && model.vit != nil && model.dfly != nil)

        let cache = model.newCache(parameters: nil)
        try #require(cache.count == 4)
        let engram = try #require(cache[1] as? HYV4FlashEngramKVCache)
        #expect(cache[0] is HYV4FlashDSAKVCache && engram.base is RotatingKVCache)
        #expect(cache[2] is HYV4FlashDSAKVCache && cache[3] is RotatingKVCache)

        let stateKey = LMOutput.Key<Int>("hy_v4_flash_step_marker")
        var state = LMOutput.State()
        state[stateKey] = 459
        let prompt = MLXArray([Int32(3), 11, 27, 42, 65], [1, 5])
        let probe = HYV4FlashResidualProbe()
        let prefillOut = withBasaltForwardProbe(probe) {
            model(LMInput.Text(tokens: prompt), cache: cache, state: state)
        }
        eval(prefillOut.logits)
        #expect(prefillOut.logits.shape == [1, 5, 128] && prefillOut.logits.dtype == .float32)
        #expect(all(isFinite(prefillOut.logits)).item(Bool.self))
        #expect(prefillOut.state?[stateKey] == 459 && probe.recordedLayers == [0, 1, 2, 3])
        #expect(probe.recordedShapes[1] == [1, 5, 32] && cache[0].offset == 5 && cache[1].offset == 5)

        var currentState = prefillOut.state
        var nextToken = HYV4FlashModelTestFixtures.greedyTokens(prefillOut.logits[0..., 4..., 0...])[0]
        for step in 1 ... 3 {
            let stepOut = model(LMInput.Text(tokens: MLXArray([nextToken], [1, 1])), cache: cache, state: currentState)
            eval(stepOut.logits)
            #expect(stepOut.logits.shape == [1, 1, 128] && stepOut.logits.dtype == .float32)
            #expect(all(isFinite(stepOut.logits)).item(Bool.self))
            #expect(stepOut.state?[stateKey] == 459 && cache[0].offset == 5 + step && cache[1].offset == 5 + step)
            currentState = stepOut.state
            nextToken = HYV4FlashModelTestFixtures.greedyTokens(stepOut.logits)[0]
        }
    }

    @Test("registerAliases registers hy_v4_flash aliases on both LLMTypeRegistry and VLMTypeRegistry")
    func registerAliasesCreatesModelsFromRegistries() async throws {
        await HYV4FlashModel.registerAliases()
        let config = try HYV4FlashModelTestFixtures.makeTinyConfig()
        let encoded = try JSONEncoder().encode(config)
        for alias in ["hy_v4_flash", "hy-v4-flash", "hunyuan_v4_flash"] {
            #expect(await LLMTypeRegistry.shared.contains(alias))
            #expect(await VLMTypeRegistry.shared.contains(alias))
        }
        let llm = try await LLMTypeRegistry.shared.createModel(configuration: encoded, modelType: "hy_v4_flash")
        let vlm = try await VLMTypeRegistry.shared.createModel(configuration: encoded, modelType: "hy-v4-flash")
        #expect(llm is HYV4FlashModel && vlm is HYV4FlashModel)
    }

    @Test("Prefill plus multi-step cached decode matches full-sequence uncached forward within 1e-4")
    func prefillAndCachedDecodeExactParity() throws {
        let model = try HYV4FlashModelTestFixtures.makeSeededModel(
            seed: 45902, includeEngram: false, includeVision: false, includeDFly: false, slidingWindow: 12
        )
        let fullTokens = MLXArray([Int32(4), 19, 31, 7, 52, 83, 14, 61], [1, 8])
        let uncachedLogits = model(fullTokens, cache: nil)
        eval(uncachedLogits)

        let cache = model.newCache(parameters: nil)
        let prefillLogits = model(fullTokens[0..., 0 ..< 5], cache: cache)
        eval(prefillLogits)
        #expect(HYV4FlashModelTestFixtures.maxAbsDiff(prefillLogits, uncachedLogits[0..., 0 ..< 5, 0...]) < 1e-4)

        var decodedSteps: [MLXArray] = []
        for pos in 5 ..< 8 {
            let stepLogits = model(fullTokens[0..., pos ..< (pos + 1)], cache: cache)
            eval(stepLogits)
            let reference = uncachedLogits[0..., pos ..< (pos + 1), 0...]
            #expect(HYV4FlashModelTestFixtures.maxAbsDiff(stepLogits, reference) < 1e-4)
            #expect(
                HYV4FlashModelTestFixtures.greedyTokens(stepLogits)
                    == HYV4FlashModelTestFixtures.greedyTokens(reference)
            )
            decodedSteps.append(stepLogits)
        }
        let retained = cache.map { $0.state.map(\.nbytes).reduce(0, +) }
        let footprint = HYV4FlashGeometryCore.kvCacheFootprint(for: model.config, contextTokens: 8, bytesPerElement: 4)
        #expect(Int64(retained.reduce(0, +)) == footprint.totalGPURAMBytes)
        #expect(Int64(retained[0] + retained[2]) == footprint.dsaKVBytes + footprint.indexerKeyBytes)
        #expect(Int64(retained[1] + retained[3]) == footprint.swaKVBytes)
        let stitched = concatenated([prefillLogits] + decodedSteps, axis: 1)
        eval(stitched)
        #expect(HYV4FlashModelTestFixtures.maxAbsDiff(stitched, uncachedLogits) < 1e-4)
    }

    @Test("Cross-prompt two-secret KV isolation prevents token bleed across fresh caches")
    func crossPromptTwoSecretKVIsolation() throws {
        let model = try HYV4FlashModelTestFixtures.makeSeededModel(
            seed: 45903, includeEngram: false, includeVision: false, includeDFly: false, slidingWindow: 12
        )
        let promptA = MLXArray([Int32(11), 22, 33, 44, 5, 6], [1, 6])
        let promptB = MLXArray([Int32(91), 92, 93, 94, 5, 6], [1, 6])
        let followUp = MLXArray([Int32(7)], [1, 1])

        let cacheA1 = model.newCache(parameters: nil)
        let logitsA1 = model(promptA, cache: cacheA1)
        let nextA1 = model(followUp, cache: cacheA1)

        let cacheB = model.newCache(parameters: nil)
        let logitsB = model(promptB, cache: cacheB)
        let nextB = model(followUp, cache: cacheB)

        let cacheA2 = model.newCache(parameters: nil)
        let logitsA2 = model(promptA, cache: cacheA2)
        let nextA2 = model(followUp, cache: cacheA2)

        let refFullA = model(concatenated([promptA, followUp], axis: 1), cache: nil)
        eval(logitsA1, nextA1, logitsB, nextB, logitsA2, nextA2, refFullA)

        #expect(HYV4FlashModelTestFixtures.maxAbsDiff(logitsA1, logitsA2) < 1e-5)
        #expect(HYV4FlashModelTestFixtures.maxAbsDiff(nextA1, nextA2) < 1e-5)
        #expect(HYV4FlashModelTestFixtures.maxAbsDiff(nextA1, refFullA[0..., 6..., 0...]) < 1e-4)
        #expect(HYV4FlashModelTestFixtures.maxAbsDiff(logitsA1[0..., 5..., 0...], logitsB[0..., 5..., 0...]) > 1e-3)
        #expect(HYV4FlashModelTestFixtures.maxAbsDiff(nextA1, nextB) > 1e-3)
    }

    @Test("callWithVision replaces imageTokenId positions and distinct images yield distinct logits")
    func visionImageSensitivityAltersLogits() throws {
        let model = try HYV4FlashModelTestFixtures.makeSeededModel(
            seed: 45904, includeEngram: false, includeVision: true, includeDFly: false, slidingWindow: 12
        )
        let imgTok = Int32(try #require(model.config.visionConfig?.imageTokenId))
        let tokens = MLXArray([Int32(2), imgTok, imgTok, 9, 15], [1, 5])
        let imageA = withRandomState(MLXRandom.RandomState(seed: 45910)) {
            MLXRandom.normal([1, 8, 8, 3], dtype: .float32) * Float(0.5)
        }
        let imageB = withRandomState(MLXRandom.RandomState(seed: 45920)) {
            MLXRandom.normal([1, 8, 8, 3], dtype: .float32) * Float(0.5) + Float(1.5)
        }

        let logitsA = model.callWithVision(tokens, pixelValues: imageA, cache: model.newCache(parameters: nil))
        let logitsB = model.callWithVision(tokens, pixelValues: imageB, cache: model.newCache(parameters: nil))
        let logitsTextOnly = model.callWithVision(tokens, pixelValues: nil, cache: model.newCache(parameters: nil))
        eval(logitsA, logitsB, logitsTextOnly)

        #expect(logitsA.shape == [1, 5, 128] && logitsB.shape == [1, 5, 128])
        #expect(all(isFinite(logitsA)).item(Bool.self) && all(isFinite(logitsB)).item(Bool.self))
        #expect(HYV4FlashModelTestFixtures.maxAbsDiff(logitsA, logitsB) > 1e-3)
        #expect(HYV4FlashModelTestFixtures.maxAbsDiff(logitsA, logitsTextOnly) > 1e-3)

        let lmInput = LMInput(text: LMInput.Text(tokens: tokens), image: LMInput.ProcessedImage(pixels: imageA))
        let prep = try model.prepare(lmInput, cache: model.newCache(parameters: nil), windowSize: 64)
        guard case .logits(let prepOut) = prep else {
            Issue.record("Expected .logits from multimodal prepare")
            return
        }
        eval(prepOut.logits)
        #expect(HYV4FlashModelTestFixtures.maxAbsDiff(prepOut.logits, logitsA[0..., 4..., 0...]) < 1e-4)
    }

    @Test("sanitize remaps language_model, bare stacked MoE experts, DFly, Engram, OIHW vision patch, and FP32 lm_head")
    func sanitizeCheckpointRemappingAndPreservation() throws {
        let model = try HYV4FlashModelTestFixtures.makeSeededModel(seed: 45905)
        let patchOIHW = MLXRandom.normal([16, 3, 4, 4], dtype: .float32)
        let raw = HYV4FlashModelTestFixtures.makeSanitizeFixture(model: model, patchOIHW: patchOIHW)
        let sanitized = model.sanitize(weights: raw)

        #expect(sanitized["model.embed_tokens.weight"] != nil)
        #expect(sanitized["language_model.model.embed_tokens.weight"] == nil)
        #expect(sanitized["model.layers.0.self_attn.rotary_emb.inv_freq"] == nil)
        #expect(sanitized["vit.embeddings.position_ids"] == nil)
        #expect(try #require(sanitized["lm_head.weight"]).dtype == .float32)

        #expect(sanitized["model.layers.1.mlp.experts.gate_up_proj"] == nil)
        #expect(try #require(sanitized["model.layers.1.mlp.experts_gate_proj.weight"]).shape == [4, 16, 16])
        #expect(try #require(sanitized["model.layers.1.mlp.experts_up_proj.weight"]).shape == [4, 16, 16])
        #expect(try #require(sanitized["model.layers.1.mlp.experts_down_proj.weight"]).shape == [4, 16, 16])

        #expect(sanitized["dfly.dfly_layers.0.self_attn.q_a_proj.weight"] != nil)
        #expect(sanitized["dfly.mtp_fusion.eh_proj.weight"] != nil)
        #expect(sanitized["dfly.logit_correction.slot_scale"] != nil)
        #expect(sanitized["dfly.confidence_head.weight"] != nil)
        #expect(sanitized["dfly.final_norm.weight"] != nil)
        #expect(sanitized["model.dfly_layers.0.self_attn.q_a_proj.weight"] == nil)

        #expect(sanitized["model.layers.1.engram_layer.multi_head_embedding.weight"] != nil)
        #expect(sanitized["model.layers.1.engram_layer.multi_head_embedding.embedding.weight"] == nil)
        #expect(try #require(sanitized["model.layers.1.engram_layer.unified_per_hc_scales"]).shape == [4, 32])
        #expect(sanitized["model.layers.1.engram_layer.unified_per_hc_scales.0"] == nil)

        let patchOHWI = try #require(sanitized["vit.patch_embedding.weight"])
        #expect(patchOHWI.shape == [16, 4, 4, 3])
        #expect(HYV4FlashModelTestFixtures.maxAbsDiff(patchOHWI, patchOIHW.transposed(0, 2, 3, 1)) < 1e-6)
        #expect(sanitized["vit.blocks.0.self_attn.q_proj.weight"] != nil)
        #expect(sanitized["vit.perceive.proj_0.weight"] != nil)
    }
}
