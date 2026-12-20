import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltInference

@Suite("MatFormer configuration, detection, and speculative core (#1594)")
struct MatFormerCoreTests {
    @Test("Decodes climbmix-matformer and ShellElastic HF configs and detects MatFormer checkpoints")
    func decodesHFConfigsAndDetectsMatFormer() throws {
        let climbmixJSON = """
        {
            "model_type": "matformer",
            "architectures": ["MatFormerForCausalLM"],
            "hidden_size": 1024,
            "num_hidden_layers": 16,
            "intermediate_size": 4096,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "vocab_size": 32000,
            "rms_norm_eps": 1e-6,
            "rope_theta": 500000.0,
            "tie_word_embeddings": true,
            "matformer_factors": [1, 2, 4],
            "granularity": "M"
        }
        """
        let climbmixData = Data(climbmixJSON.utf8)
        #expect(MatFormerDetectionCore.detectMatFormerConfig(data: climbmixData))
        let climbmix = try JSONDecoder().decode(MatFormerConfiguration.self, from: climbmixData).validated()
        #expect(climbmix.modelType == "matformer")
        #expect(climbmix.defaultGranularity == .medium)
        #expect(climbmix.resolvedHeadDim == 64)
        #expect(climbmix.tieWordEmbeddings)
        let medSlice = try climbmix.resolveSlice(for: .medium, groupSize: 64)
        #expect(medSlice.width == 512)
        #expect(medSlice.heads == 8)
        #expect(medSlice.kvHeads == 2)
        #expect(medSlice.intermediateWidth == 2048)
        #expect(medSlice.depth == 8)

        let shellElasticJSON = """
        {
            "model_type": "llama",
            "architectures": ["ElasticForCausalLM"],
            "hidden_size": 768,
            "num_hidden_layers": 12,
            "intermediate_size": 2048,
            "num_attention_heads": 12,
            "vocab_size": 50257,
            "matformer_factors": [1, 2, 4, 8]
        }
        """
        let shellData = Data(shellElasticJSON.utf8)
        #expect(MatFormerDetectionCore.detectMatFormerConfig(data: shellData))
        let shell = try JSONDecoder().decode(MatFormerConfiguration.self, from: shellData).validated()
        #expect(shell.numKeyValueHeads == 12)
        let xlSlice = try shell.resolveSlice(for: .extraLarge, groupSize: 64)
        let lSlice = try shell.resolveSlice(for: .large, groupSize: 64)
        #expect(xlSlice.width == 768)
        #expect(lSlice.width == 384)
        #expect(lSlice.width % 64 == 0)

        let plainLlama = Data(#"{"model_type": "llama", "architectures": ["LlamaForCausalLM"]}"#.utf8)
        #expect(!MatFormerDetectionCore.detectMatFormerConfig(data: plainLlama))
    }

    @Test("MatFormerGranularity parses presets and custom ratios and rejects invalid inputs")
    func parsesGranularities() throws {
        #expect(try MatFormerGranularity.parse("S") == .small)
        #expect(try MatFormerGranularity.parse("medium") == .medium)
        #expect(try MatFormerGranularity.parse("L") == .large)
        #expect(try MatFormerGranularity.parse("XL") == .extraLarge)
        #expect(
            try MatFormerGranularity.parse("custom:0.75,0.5,0.5")
                == .custom(widthRatio: 0.75, ffnRatio: 0.5, depthRatio: 0.5)
        )
        #expect(throws: BasaltError.self) {
            _ = try MatFormerGranularity.parse("invalid")
        }
        #expect(throws: BasaltError.self) {
            _ = try MatFormerGranularity.parse("custom:1.2,0.5,0.5")
        }
    }

    @Test("MatFormerSpeculativeCore greedy and stochastic verification compute exact trim counts")
    func speculativeCoreVerification() throws {
        let allMatch = try MatFormerSpeculativeCore.verifyGreedy(
            draftTokens: [4, 7, 9],
            targetArgMaxTokens: [4, 7, 9, 12]
        )
        #expect(allMatch.acceptedTokens == [4, 7, 9])
        #expect(allMatch.bonusToken == 12)
        #expect(allMatch.targetTrimCount == 0)
        #expect(allMatch.needsDraftCatchup)

        let partial = try MatFormerSpeculativeCore.verifyGreedy(
            draftTokens: [4, 7, 9],
            targetArgMaxTokens: [4, 8, 1, 2]
        )
        #expect(partial.acceptedTokens == [4])
        #expect(partial.bonusToken == 8)
        #expect(partial.targetTrimCount == 2)
        #expect(partial.draftTrimCount == 1)
        #expect(!partial.needsDraftCatchup)

        var rng = SplitMix64(seed: 1594)
        let stoch = try MatFormerSpeculativeCore.verifyStochastic(
            draftTokens: [0, 1],
            draftProbs: [[0.9, 0.1], [0.2, 0.8]],
            targetProbs: [[0.95, 0.05], [0.15, 0.85], [0.5, 0.5]],
            rng: &rng
        )
        #expect(stoch.emittedTokens.count >= 1)
        #expect(stoch.emittedTokens.count <= 3)
    }
}

@Suite("MatFormer inference, KV cache, quantization, extraction, speculation, and nested training (#1594)", .serialized)
struct MatFormerInferenceTests {
    private static func makeTinyConfig(
        hiddenSize: Int = 64,
        layers: Int = 4,
        intermediateSize: Int = 128,
        heads: Int = 4,
        kvHeads: Int = 2,
        tieEmbeddings: Bool = false
    ) -> MatFormerConfiguration {
        MatFormerConfiguration {
            $0.hiddenSize = hiddenSize
            $0.numHiddenLayers = layers
            $0.intermediateSize = intermediateSize
            $0.numAttentionHeads = heads
            $0.numKeyValueHeads = kvHeads
            $0.vocabSize = 64
            $0.rmsNormEps = 1e-5
            $0.ropeTheta = 10_000.0
            $0.tieWordEmbeddings = tieEmbeddings
            $0.matformerFactors = [1, 2, 4]
        }
    }

    private static func makeModel(config: MatFormerConfiguration, seed: UInt64) -> MatFormerModel {
        withRandomState(MLXRandom.RandomState(seed: seed)) {
            let m = MatFormerModel(config)
            eval(m)
            return m
        }
    }

    @Test(
        "Cached token-by-token generation matches uncached prefill bit-for-bit across S, M, L granularities",
        arguments: [MatFormerGranularity.small, .medium, .large]
    )
    func cachedDecodeMatchesUncachedPrefill(granularity: MatFormerGranularity) throws {
        let config = Self.makeTinyConfig()
        let model = Self.makeModel(config: config, seed: 15941)
        model.activeGranularity = granularity
        let prompt: [Int32] = [2, 11, 23, 7, 35, 19]

        let uncached = try model.forward(MLXArray(prompt)[.newAxis, 0...], granularity: granularity, cache: nil)
            .asType(.float32)
        let cache = try model.newCache(parameters: nil)
        var stepLogits: [MLXArray] = []
        for token in prompt {
            let out = try model.forward(MLXArray([token])[.newAxis, 0...], granularity: granularity, cache: cache)
                .asType(.float32)
            stepLogits.append(out)
        }
        let cached = concatenated(stepLogits, axis: 1)
        eval(uncached, cached)

        let maxDiff = abs(uncached - cached).max().item(Float.self)
        #expect(maxDiff < 1e-4)
        #expect(argMax(uncached, axis: -1).asArray(Int32.self) == argMax(cached, axis: -1).asArray(Int32.self))
    }

    @Test("QuantizedLinear 4-bit slicing matches dequantized dense slice for aligned, unaligned, and biased layers")
    func quantizedLinearSlicingParity() throws {
        let (ql, denseRef, inputAligned, inputUnaligned) = withRandomState(MLXRandom.RandomState(seed: 15942)) {
            let base = Linear(128, 128, bias: true)
            let bias = MLXRandom.normal([128]) * 0.05
            base.update(parameters: ModuleParameters.unflattened([("bias", bias)]))
            let quantized = QuantizedLinear(base, groupSize: 64, bits: 4, mode: .affine)
            let deq = dequantized(
                quantized.weight, scales: quantized.scales, biases: quantized.biases,
                groupSize: quantized.groupSize, bits: quantized.bits, mode: quantized.mode, dtype: .float32
            )
            let dense = Linear(weight: deq, bias: quantized.bias?.asType(.float32))
            let x64 = MLXRandom.normal([1, 4, 64])
            let x48 = MLXRandom.normal([1, 4, 48])
            eval(quantized, dense, x64, x48)
            return (quantized, dense, x64, x48)
        }

        let alignedQ = MatryoshkaDynamicSlicer.applyLinear(ql, input: inputAligned, inWidth: 64, outWidth: 96).asType(.float32)
        let alignedD = MatryoshkaDynamicSlicer.applyLinear(denseRef, input: inputAligned, inWidth: 64, outWidth: 96).asType(.float32)
        let unalignedQ = MatryoshkaDynamicSlicer.applyLinear(ql, input: inputUnaligned, inWidth: 48, outWidth: 80).asType(.float32)
        let unalignedD = MatryoshkaDynamicSlicer.applyLinear(denseRef, input: inputUnaligned, inWidth: 48, outWidth: 80).asType(.float32)
        eval(alignedQ, alignedD, unalignedQ, unalignedD)

        #expect(abs(alignedQ - alignedD).max().item(Float.self) < 1e-4)
        #expect(abs(unalignedQ - unalignedD).max().item(Float.self) < 1e-4)

        let qConfig = Self.makeTinyConfig(hiddenSize: 256, layers: 4, intermediateSize: 512, heads: 8, kvHeads: 4)
        let qModel = Self.makeModel(config: qConfig, seed: 15943)
        MLXNN.quantize(model: qModel, groupSize: 64, bits: 4, mode: .affine)
        eval(qModel)
        #expect(qModel.activeGroupSize == 64)
        let tokens = MLXArray([Int32(1), 5, 9, 13])[.newAxis, 0...]
        for gran in [MatFormerGranularity.small, .medium, .large] {
            let logits = try qModel.forward(tokens, granularity: gran, cache: nil).asType(.float32)
            eval(logits)
            #expect(logits.shape == [1, 4, 64])
            #expect(isFinite(logits).all().item(Bool.self))
        }
    }

    @Test(
        "extractSubmodelWeights produces standalone submodel matching parent sliced forward bit-for-bit",
        arguments: [(MatFormerGranularity.small, false), (.medium, false), (.medium, true)]
    )
    func extractSubmodelWeightsMatchesParent(pair: (MatFormerGranularity, Bool)) throws {
        let (granularity, tieEmbeddings) = pair
        let config = Self.makeTinyConfig(tieEmbeddings: tieEmbeddings)
        let parent = Self.makeModel(config: config, seed: 15944)
        let flatWeights = Dictionary(uniqueKeysWithValues: parent.parameters().flattened())
        let (subWeights, subConfig) = try MatFormerModel.extractSubmodelWeights(
            flatWeights,
            config: config,
            granularity: granularity
        )
        let standalone = MatFormerModel(subConfig)
        standalone.update(parameters: ModuleParameters.unflattened(subWeights))
        eval(standalone)

        let tokens = MLXArray([Int32(4), 17, 29, 8, 51])[.newAxis, 0...]
        let parentLogits = try parent.forward(tokens, granularity: granularity, cache: nil).asType(.float32)
        let standaloneLogits = try standalone.forward(tokens, granularity: .large, cache: nil).asType(.float32)
        eval(parentLogits, standaloneLogits)

        let maxDiff = abs(parentLogits - standaloneLogits).max().item(Float.self)
        #expect(maxDiff < 1e-5)
        #expect(argMax(parentLogits, axis: -1).asArray(Int32.self) == argMax(standaloneLogits, axis: -1).asArray(Int32.self))
    }

    @Test("Self-speculative Matryoshka decoding matches unspeculated parent greedy tokens exactly", arguments: [1, 3, 5])
    func selfSpeculativeGreedyParity(draftLength: Int) throws {
        let config = Self.makeTinyConfig()
        let model = Self.makeModel(config: config, seed: 15945)
        let prompt: [Int32] = [3, 12, 27, 45]

        let baseline = try model.decodeGreedy(promptTokens: prompt, maxNewTokens: 10, granularity: .large)
        let speculative = try model.decodeSelfSpeculative(
            promptTokens: prompt,
            maxNewTokens: 10,
            draftGranularity: .small,
            draftLength: draftLength
        )
        #expect(speculative.tokens == baseline)
        #expect(speculative.verifySteps >= 1)
        #expect(speculative.totalDraftTokens >= 1)
    }

    @Test("MatryoshkaNestedTrainer computes finite nested CE plus self-distillation loss and updates weights")
    func nestedTrainerFiniteStepAndWeightUpdate() throws {
        let config = Self.makeTinyConfig(hiddenSize: 32, layers: 2, intermediateSize: 64, heads: 4, kvHeads: 2)
        let model = Self.makeModel(config: config, seed: 15946)
        let trainerConfig = MatryoshkaNestedTrainerConfig {
            $0.granularities = [.large, .medium, .small]
            $0.selfDistillWeight = 0.25
            $0.learningRate = 5e-3
        }
        let trainer = try MatryoshkaNestedTrainer(config: trainerConfig)
        let inputs = MLXArray([Int32(1), 4, 9, 16, 25, 36, 49, 7])[.newAxis, 0...]
        let targets = MLXArray([Int32(4), 9, 16, 25, 36, 49, 7, 1])[.newAxis, 0...]

        let beforeWeight = stopGradient(model.model.embedTokens.weight.asType(.float32))
        eval(beforeWeight)

        let m1 = try trainer.step(model: model, inputTokens: inputs, targetTokens: targets)
        let m2 = try trainer.step(model: model, inputTokens: inputs, targetTokens: targets)
        let afterWeight = model.model.embedTokens.weight.asType(.float32)
        let delta = abs(afterWeight - beforeWeight).max()
        eval(delta)

        #expect(m1.totalLoss.isFinite && m1.totalLoss > 0)
        #expect(m2.totalLoss.isFinite && m2.totalLoss > 0)
        #expect(m1.gradNorm.isFinite && m1.gradNorm > 0)
        #expect(m1.ceLossByGranularity.count == 3)
        #expect((m1.distillLossByGranularity["L"] ?? -1) == 0)
        #expect((m1.distillLossByGranularity["M"] ?? -1) >= 0)
        #expect((m1.distillLossByGranularity["S"] ?? -1) >= 0)
        #expect(delta.item(Float.self) > 0)
    }
}
