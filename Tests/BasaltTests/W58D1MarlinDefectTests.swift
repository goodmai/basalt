import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

private let w58StateKey = LMOutput.Key<MLXArray>("w58_marlin_state")

private final class W58ScaledEmbedding: Embedding {
    let scale: Float

    init(weight: MLXArray, scale: Float) {
        self.scale = scale
        super.init(weight: weight)
    }

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        super.callAsFunction(x) * MLXArray(scale, dtype: .float32)
    }
}

private final class W58DummyLinearWrapper: Linear {
    init(weight: MLXArray) {
        super.init(weight: weight, bias: nil)
    }
}

private final class W58ResidualCaptureProbe: ForwardProbe {
    private(set) var capturedLayers: [Int] = []

    func residual(layer: Int, _ hidden: MLXArray) -> MLXArray {
        capturedLayers.append(layer)
        return hidden
    }

    func attentionWeights(layer: Int, _ weights: MLXArray) {}
    func wantsAttention(layer: Int) -> Bool { false }
    func headMask(layer: Int) -> MLXArray? { nil }
    func routerLogits(layer: Int, _ logits: MLXArray) {}
    func expertMask(layer: Int) -> MLXArray? { nil }
}

private final class W58StatefulMarlinModel: Module, LanguageModel {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    @ModuleInfo(key: "norm_f") var normF: RMSNorm
    @ModuleInfo(key: "lm_head") var lmHead: Linear
    private var passCounter: Int = 0

    init(vocab: Int = 32, dim: Int = 16) {
        self._embedTokens.wrappedValue = Embedding(
            weight: MLXRandom.normal([vocab, dim], key: MLXRandom.key(5801)).asType(.float32) * Float(0.2)
        )
        self._normF.wrappedValue = RMSNorm(dimensions: dim, eps: 1e-5)
        self._lmHead.wrappedValue = Linear(
            weight: MLXRandom.normal([vocab, dim], key: MLXRandom.key(5802)).asType(.float32) * Float(0.2),
            bias: nil
        )
        super.init()
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        let ids = inputs.ndim == 1 ? inputs[.newAxis] : inputs
        return lmHead(normF(embedTokens(ids)))
    }

    func callAsFunction(_ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?) -> LMOutput {
        passCounter += 1
        let logits = callAsFunction(input.tokens, cache: cache)
        var outState = state ?? LMOutput.State()
        outState[w58StateKey] = MLXArray([Int32(passCounter)])
        return LMOutput(logits: logits, state: outState)
    }

    func prepare(_ input: LMInput, cache: [any KVCache], state: LMOutput.State?, prefill: PrefillParameters) throws -> PrepareResult {
        .tokens(input.text)
    }

    func newCache(parameters: GenerateParameters?) throws -> [KVCache] { [KVCacheSimple()] }
    func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] { weights }
}

@Suite("W58D1MarlinDefectTests", .serialized)
struct W58D1MarlinDefectTests {
    @Test("Dory2LoopConditioner resolves floating parameterDType on bias-less affine and MXFP4 QuantizedLinear without uint32 or uint8 corruption")
    func dory2LoopConditionerQuantizedDType() throws {
        let model = try #require(try TinyModel.make(.dory2) as? Dory2Model)
        let dense0 = try #require(model.model.loopConditioner.mlp.first as? Linear)
        let denseNoBias = Linear(weight: dense0.weight.asType(.bfloat16), bias: nil)
        let qAffine = QuantizedLinear(denseNoBias, groupSize: 32, bits: 4, mode: .affine)
        model.update(modules: ModuleChildren.unflattened(["model.loop_conditioner.mlp.0": qAffine]))
        let tokens = MLXArray([Int32(3), 7, 11])[.newAxis]
        let affineOut = model(tokens, cache: nil).asType(.float32)
        eval(affineOut)
        #expect(affineOut.shape == [1, 3, 256])
        #expect(MLX.all(MLX.isFinite(affineOut)).item(Bool.self))

        let qMXFP4 = QuantizedLinear(denseNoBias, groupSize: 32, bits: 4, mode: .mxfp4)
        model.update(modules: ModuleChildren.unflattened(["model.loop_conditioner.mlp.0": qMXFP4]))
        let mxfp4Out = model(tokens, cache: nil).asType(.float32)
        eval(mxfp4Out)
        #expect(mxfp4Out.shape == [1, 3, 256])
        #expect(MLX.all(MLX.isFinite(mxfp4Out)).item(Bool.self))
    }

    @Test("Dory2 last_loop mode preserves exact cache offsets and finite logits with RotatingKVCache past maxKVSize")
    func dory2LastLoopRotatingCacheOffsetParity() throws {
        let json = TinyModel.Family.dory2Config.replacingOccurrences(
            of: "\"recurrent_kv_cache_mode\":\"per_loop\"",
            with: "\"recurrent_kv_cache_mode\":\"last_loop\""
        )
        let model = try withRandomState(MLXRandom.RandomState(seed: 5810)) {
            try Dory2Model(configurationData: Data(json.utf8))
        }
        eval(model)
        let params = GenerateParameters(maxKVSize: 4)
        let cache = try model.newCache(parameters: params)
        #expect(cache.contains { $0 is RotatingKVCache })

        let prefill = model(MLXArray([Int32(5), 17, 42, 9])[.newAxis], cache: cache).asType(.float32)
        eval(prefill)
        #expect(MLX.all(MLX.isFinite(prefill)).item(Bool.self))
        #expect(cache.allSatisfy { $0.offset == 4 })

        for (stepIdx, token) in [Int32(88), 13, 61].enumerated() {
            let step = model(MLXArray([token])[.newAxis], cache: cache).asType(.float32)
            eval(step)
            #expect(MLX.all(MLX.isFinite(step)).item(Bool.self))
            #expect(cache.allSatisfy { $0.offset == 5 + stepIdx })
        }
    }

    @Test("Dory2 forward validates cache count, cache slot types, and input rank before mutating cache, handles empty batches, and emits forward probe residuals")
    func dory2ForwardValidationEmptyBatchAndProbe() throws {
        let model = try #require(try TinyModel.make(.dory2) as? Dory2Model)
        let tokens = MLXArray([Int32(4), 9, 12])[.newAxis]

        let k1Cache = try model.newCache(parameters: nil, numLoops: 1)
        #expect(throws: BasaltError.self) {
            _ = try model.forward(tokens, cache: k1Cache, numLoops: 2)
        }
        #expect(k1Cache.allSatisfy { $0.offset == 0 })

        var wrongTypeCache = try model.newCache(parameters: nil, numLoops: 2)
        wrongTypeCache[0] = KVCacheSimple()
        #expect(throws: BasaltError.self) {
            _ = try model.forward(tokens, cache: wrongTypeCache, numLoops: 2)
        }
        #expect(wrongTypeCache.allSatisfy { $0.offset == 0 })

        #expect(throws: BasaltError.self) {
            _ = try model.forward(MLXArray(Int32(5)), cache: nil, numLoops: 2)
        }
        #expect(throws: BasaltError.self) {
            _ = try model.forward(MLXArray.zeros([1, 1, 2], dtype: .int32), cache: nil, numLoops: 2)
        }

        let emptyBatch = model(MLXArray.zeros([0, 3], dtype: .int32), cache: nil)
        let emptySteps = model(MLXArray.zeros([1, 0], dtype: .int32), cache: nil)
        eval(emptyBatch, emptySteps)
        #expect(emptyBatch.shape == [0, 3, 256])
        #expect(emptySteps.shape == [1, 0, 256])

        let probe = W58ResidualCaptureProbe()
        let probed = withBasaltForwardProbe(probe) { model(tokens, cache: nil) }
        eval(probed)
        #expect(!probe.capturedLayers.isEmpty)
        #expect(probe.capturedLayers.last == model.configuration.numHiddenLayers - 1)
    }

    @Test("MarlinLoopedPrefillRunner preserves LMOutput.state across k=1 and k=2 and resolves Dory2 model.norm_f")
    func marlinPrefillThreadsStateAndRunsDory2() throws {
        let stateful = W58StatefulMarlinModel()
        let tokens = MLXArray([Int32(1), 4, 7, 10], [1, 4])

        let k1 = try MarlinLoopedPrefillRunner.prefill(
            model: stateful,
            tokens: tokens,
            config: MarlinLoopedMemoryConfig(loops: 1, virtualSlots: 2, topK: 8)
        )
        let state1 = try #require(k1.state?[w58StateKey])
        eval(state1)
        #expect(state1.item(Int32.self) == 1)

        let k2 = try MarlinLoopedPrefillRunner.prefill(
            model: stateful,
            tokens: tokens,
            config: MarlinLoopedMemoryConfig(loops: 2, virtualSlots: 2, topK: 8)
        )
        let state2 = try #require(k2.state?[w58StateKey])
        eval(state2)
        #expect(state2.item(Int32.self) == 3)

        let dory2 = try #require(try TinyModel.make(.dory2) as? Dory2Model)
        let doryLooped = try MarlinLoopedPrefillRunner.prefill(
            model: dory2,
            tokens: MLXArray([Int32(5), 17, 42, 9], [1, 4]),
            config: MarlinLoopedMemoryConfig(loops: 2, virtualSlots: 3, topK: 16)
        )
        #expect(doryLooped.telemetry.loopsExecuted == 2)
        #expect(doryLooped.logits.shape == [1, 7, 256])
        #expect(MLX.all(MLX.isFinite(doryLooped.logits.asType(.float32))).item(Bool.self))
    }
}

extension W58D1MarlinDefectTests {
    @Test("Marlin9BProjectionBridge matches dense reference on biased MXFP4, MXFP8, and NVFP4 with globalScale and rejects invalid globalScale or non-real dtypes")
    func untiedQuantizedModesAndGlobalScaleValidation() throws {
        let (vocab, dim) = (32, 64)
        let rawHead = (MLXRandom.normal([vocab, dim], key: MLXRandom.key(5820)) * Float(0.25)).asType(.bfloat16)
        let rawEmbed = (MLXRandom.normal([vocab, dim], key: MLXRandom.key(5821)) * Float(0.25)).asType(.bfloat16)
        let rawBias = (MLXRandom.normal([vocab], key: MLXRandom.key(5822)) * Float(0.1)).asType(.bfloat16)
        let hidden = (MLXRandom.normal([1, 2, dim], key: MLXRandom.key(5823)) * Float(0.3)).asType(.bfloat16)
        let softOpts = MarlinSoftDecodeOptions(topK: 6, temperature: 1.0, matchEmbeddingRMS: true)

        let modes: [(group: Int, bits: Int, mode: QuantizationMode, gs: MLXArray?)] = [
            (32, 4, .mxfp4, nil),
            (32, 8, .mxfp8, nil),
            (16, 4, .nvfp4, MLXArray([Float(2.25)], [1])),
        ]
        for entry in modes {
            let (hwq, hsc, hbi) = MLX.quantized(rawHead, groupSize: entry.group, bits: entry.bits, mode: entry.mode, globalScale: entry.gs?.reshaped([]))
            let (ewq, esc, ebi) = MLX.quantized(rawEmbed, groupSize: entry.group, bits: entry.bits, mode: entry.mode, globalScale: entry.gs?.reshaped([]))
            let qHead = QuantizedLinear(weight: hwq, bias: rawBias, scales: hsc, biases: hbi, groupSize: entry.group, bits: entry.bits, mode: entry.mode, globalScale: entry.gs)
            let qEmb = QuantizedEmbedding(weight: ewq, scales: esc, biases: ebi, groupSize: entry.group, bits: entry.bits, mode: entry.mode, globalScale: entry.gs)
            let got = try Marlin9BProjectionBridge.softDecodeTopK(
                hidden: hidden, lmHead: qHead, embedding: qEmb,
                options: Marlin9BProjectionOptions(softDecode: softOpts, targetDType: .float32, vocabChunkRows: 11)
            )
            let deqHead = TokenRowSurgery.dequantizedRows(of: qHead)
            let deqEmb = TokenRowSurgery.dequantizedRows(of: qEmb)
            let refLogits = MLX.matmul(hidden.asType(.float32), deqHead.T) + rawBias.asType(.float32)
            let ref = try MarlinManifoldProjection.softDecodeTopK(
                logits: refLogits, inputEmbeddings: deqEmb, targetDType: .float32, options: softOpts
            )
            eval(got, ref)
            #expect(MLX.abs(got - ref).max().item(Float.self) < 1e-3)
        }

        let (nwq, nsc, _) = MLX.quantized(rawHead, groupSize: 16, bits: 4, mode: .nvfp4)
        let badGSHead = QuantizedLinear(
            weight: nwq, bias: nil, scales: nsc, biases: nil,
            groupSize: 16, bits: 4, mode: .nvfp4, globalScale: MLXArray([Float(1), Float(2)], [2])
        )
        let denseEmb = Embedding(weight: rawEmbed)
        #expect(throws: BasaltError.self) {
            _ = try Marlin9BProjectionBridge.softDecodeTopK(hidden: hidden, lmHead: badGSHead, embedding: denseEmb)
        }
        let validHead = Linear(weight: rawHead, bias: nil)
        #expect(throws: BasaltError.self) {
            _ = try Marlin9BProjectionBridge.softDecodeTopK(
                hidden: hidden, lmHead: validHead, embedding: denseEmb,
                options: Marlin9BProjectionOptions(targetDType: .int32)
            )
        }
    }

    @Test("MarlinManifoldProjection honors Embedding subclasses, handles 1D nvfp4 globalScale, and fails closed on empty vocab or non-real dtypes")
    func manifoldProjectionSubclassGlobalScaleAndEmptyGuards() throws {
        let baseWeight = MLXArray([Float(1), 0, 0, 1, 1, 1, 0, 0], [2, 4])
        let scaledEmb = W58ScaledEmbedding(weight: baseWeight, scale: 3.0)
        let scaledRMS = MarlinManifoldProjection.referenceEmbeddingRMS(embedding: scaledEmb)
        let baseRMS = MarlinManifoldProjection.referenceEmbeddingRMS(baseWeight)
        eval(scaledRMS, baseRMS)
        #expect(abs(scaledRMS.item(Float.self) - baseRMS.item(Float.self) * 3.0) < 1e-5)

        let rawEmb = (MLXRandom.normal([16, 32], key: MLXRandom.key(5830)) * Float(0.3)).asType(.bfloat16)
        let scalarGS = MLXArray(Float(2.0))
        let (ewq, esc, _) = MLX.quantized(rawEmb, groupSize: 16, bits: 4, mode: .nvfp4, globalScale: scalarGS)
        let qEmb1D = QuantizedEmbedding(weight: ewq, scales: esc, biases: nil, groupSize: 16, bits: 4, mode: .nvfp4, globalScale: scalarGS.reshaped([1]))
        let logits = MLXRandom.normal([1, 2, 16], key: MLXRandom.key(5831)).asType(.float32)
        let out = try MarlinManifoldProjection.softDecodeTopK(logits: logits, embedding: qEmb1D, targetDType: .float32)
        eval(out)
        #expect(out.shape == [1, 2, 32] && MLX.all(MLX.isFinite(out)).item(Bool.self))

        let zeroRows = try MarlinManifoldProjection.softDecodeTopK(
            logits: MLXArray.zeros([1, 0, 16], dtype: .float32), embedding: qEmb1D, targetDType: .float32
        )
        eval(zeroRows)
        #expect(zeroRows.shape == [1, 0, 32])

        #expect(throws: BasaltError.self) {
            _ = try MarlinManifoldProjection.softDecodeTopK(
                logits: MLXArray.zeros([1, 0], dtype: .float32),
                inputEmbeddings: MLXArray.zeros([0, 4], dtype: .float32)
            )
        }
        #expect(throws: BasaltError.self) {
            _ = try MarlinManifoldProjection.softDecodeTopK(
                logits: MLXArray.zeros([1, 2], dtype: .float32),
                inputEmbeddings: MLXArray.zeros([2, 0], dtype: .float32)
            )
        }
        #expect(throws: BasaltError.self) {
            _ = try MarlinManifoldProjection.softDecodeTopK(
                logits: MLXArray.zeros([1, 16], dtype: .int32), embedding: qEmb1D, targetDType: .float32
            )
        }
    }

    @Test("MarlinMACaQConversionRecipe freezes quantized vocabulary modules and rejects non-base Linear wrappers")
    func recipeFreezesAndRejectsWrappers() throws {
        let model = try TinyModel.make(.qwen35)
        let recipe = try MarlinMACaQConversionRecipe.marlin9B(bodyBits: 4, groupSize: 32, embeddingBits: 4, lmHeadBits: 6)
        _ = try recipe.quantizeVocabularyModules(in: model as Module)
        let slots = try Marlin9BProjectionBridge.resolveUntiedSlots(in: model as Module)
        #expect(slots.lmHead.trainableParameters().flattened().isEmpty)
        #expect(slots.embedding.trainableParameters().flattened().isEmpty)

        let wrappedModel = try TinyModel.make(.qwen35)
        let origSlots = try Marlin9BProjectionBridge.resolveUntiedSlots(in: wrappedModel as Module)
        let wrappedHead = W58DummyLinearWrapper(weight: origSlots.lmHead.weight)
        (wrappedModel as Module).update(modules: ModuleChildren.unflattened([(origSlots.lmHeadPath, wrappedHead)]))
        #expect(throws: BasaltError.self) {
            _ = try recipe.quantizeVocabularyModules(in: wrappedModel as Module)
        }
    }
}

extension W58D1MarlinDefectTests {
    @Test("CPU softDecodeTopK rejects NaN and Inf logits without strict-weak-order sort failure and rejects ragged rows")
    func cpuSoftDecodeNonFiniteAndRaggedGuards() throws {
        var nanLogits = (0 ..< 24).map { Float($0) * 0.1 }
        nanLogits[11] = .nan
        let embs = (0 ..< 24).map { idx in [Float(idx), Float(idx) * 0.5, 1.0, -1.0] }
        #expect(throws: BasaltError.self) {
            _ = try MarlinModelPreset.cpuSoftDecodeTopK(logits: nanLogits, inputEmbeddings: embs)
        }
        var infLogits = (0 ..< 24).map { Float($0) * 0.1 }
        infLogits[3] = .infinity
        #expect(throws: BasaltError.self) {
            _ = try MarlinModelPreset.cpuSoftDecodeTopK(logits: infLogits, inputEmbeddings: embs)
        }
        var ragged = embs
        ragged[0] = [1.0, 2.0]
        #expect(throws: BasaltError.self) {
            _ = try MarlinModelPreset.cpuSoftDecodeTopK(
                logits: (0 ..< 24).map { Float($0) },
                inputEmbeddings: ragged,
                options: MarlinSoftDecodeOptions(topK: 2, temperature: 1.0, matchEmbeddingRMS: false)
            )
        }
    }

    @Test("Left-padded virtual prefix offset matches CPU on negative and fractional masks and MarlinModelPreset matches 9B and Dory2 metadata")
    func leftPadMaskSemanticsAndPresetMetadata() throws {
        let prompt = MLXArray((0 ..< 16).map(Float.init), [1, 4, 4])
        let slots = MLXArray([Float(99), 98, 97, 96], [1, 1, 4])
        let negMask = MLXArray([Int32(0), 1, -1, 1], [1, 4])
        let injectedNeg = try MarlinVirtualPrefixMemory.injectVirtualPrefix(
            promptEmbeds: prompt, memorySlots: slots, bosCount: 1, attentionMask: negMask, leftPadding: true
        )
        let cpuNeg = try MarlinModelPreset.cpuInjectVirtualPrefix(
            promptEmbeds: [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15]],
            memorySlots: [[99, 98, 97, 96]],
            bosCount: 1,
            attentionMask: [0, 1, -1, 1],
            leftPadding: true
        )
        eval(injectedNeg.embeddings)
        #expect(injectedNeg.embeddings.reshaped(-1).asArray(Float.self) == cpuNeg.embeddings.flatMap { $0 })

        let fracMask = MLXArray([Float(0.0), 0.5, 1.0, 1.0], [1, 4])
        let injectedFrac = try MarlinVirtualPrefixMemory.injectVirtualPrefix(
            promptEmbeds: prompt, memorySlots: slots, bosCount: 1, attentionMask: fracMask, leftPadding: true
        )
        eval(injectedFrac.embeddings)
        #expect(injectedFrac.embeddings.reshaped(-1).asArray(Float.self) == cpuNeg.embeddings.flatMap { $0 })

        #expect(!MarlinModelPreset.marlin9B.tieWordEmbeddings)
        #expect(MarlinModelPreset.marlin9B.usesUntiedLMHead)
        #expect(MarlinModelPreset.marlin4BDory.modelType == "dory2")
        #expect(MarlinModelPreset.marlin4BDory.architecture == "Dory2ForCausalLM")
        #expect(MarlinModelPreset.marlin4BDory.hiddenSize == 3072)
        #expect(MarlinModelPreset.marlin4BDory.numHiddenLayers == 52)
        #expect(MarlinModelPreset.marlin4BDory.vocabSize == 131_072)
        #expect(!MarlinModelPreset.marlin4BDory.tieWordEmbeddings)
        #expect(MarlinModelPreset.marlin4BDory.usesUntiedLMHead)
        #expect(MarlinModelPreset.marlin4BDory.eosTokenID == 11)
    }

    @Test("MarlinLoopCacheMLX rejects NaN slot tensors and latency overflow while config and compose reject Int32 bosCount overflow")
    func loopCacheNaNLatencyAndBosOverflowGuards() throws {
        let nanSlot = MLXArray([Float.nan, Float.nan, Float.nan, Float.nan], [1, 4])
        #expect(throws: BasaltError.self) {
            _ = try MarlinLoopCacheMLX.computeRMSScalingRatio(slotTensor: nanSlot, referenceRMS: 1.0)
        }
        let intSlot = MLXArray([Int32(1), 2, 3, 4], [1, 4])
        #expect(throws: BasaltError.self) {
            _ = try MarlinLoopCacheMLX.computeRMSScalingRatio(slotTensor: intSlot, referenceRMS: 1.0)
        }

        var state = try MarlinLoopCacheState(numLayers: 1, bosCount: 1, virtualSlots: 4)
        try state.recordLoop(prefillLatencyMs: Double.greatestFiniteMagnitude)
        #expect(throws: BasaltError.self) {
            try state.recordLoop(prefillLatencyMs: Double.greatestFiniteMagnitude)
        }

        #expect(throws: BasaltError.self) {
            _ = try MarlinLoopedMemoryConfig(loops: 2, virtualSlots: 8, bosCount: Int(Int32.max)).validated()
        }
        let badStage = MarlinComposeStageSpec(model: "m", loops: 2, virtualSlots: 8).withBosCount(Int(Int32.max))
        #expect(!badStage.issues.isEmpty)
        #expect(throws: BasaltError.self) {
            _ = try badStage.validated()
        }
    }

    @Test("Marlin unshuffle config, geometry, and importer reject boolean/float integers, overflow shapes, bad scale dtypes, and overflowing int64 indices")
    func marlinUnshuffleStrictParsingOverflowAndIndexGuards() throws {
        for badJSON in [
            #"{"quantization_config":{"quant_method":"gptq","checkpoint_format":"marlin","bits":4.9,"group_size":128}}"#,
            #"{"quantization_config":{"quant_method":"gptq","checkpoint_format":"marlin","bits":true,"group_size":128}}"#,
            #"{"quantization_config":{"quant_method":"gptq","checkpoint_format":"marlin","bits":"four","group_size":128}}"#,
            #"{"quantization_config":{"quant_method":"gptq","checkpoint_format":"marlin","bits":4,"group_size":128.5}}"#,
            #"{"quantization_config":{"quant_method":"gptq","checkpoint_format":"marlin","bits":4,"group_size":true}}"#,
            #"{"quantization_config":{"quant_method":"gptq","checkpoint_format":"marlin","bits":4,"group_size":"bad"}}"#,
        ] {
            #expect(throws: BasaltError.self) {
                _ = try MarlinConfig.parse(configData: Data(badJSON.utf8))
            }
        }

        #expect(throws: BasaltError.self) {
            _ = try MarlinGeometry.infer(qweightShape: [Int.max, 64], bits: .int4, groupSize: 128)
        }
        #expect(throws: BasaltError.self) {
            _ = try MarlinGeometry.infer(qweightShape: [1, Int.max / 2], bits: .int4, groupSize: -1)
        }
        #expect(throws: BasaltError.self) {
            _ = try MarlinGeometry.resolve(inFeatures: 16, outFeatures: Int(Int32.max) & ~63, bits: .int4, groupSize: -1)
        }

        let geom = try MarlinGeometry.resolve(inFeatures: 128, outFeatures: 64, bits: .int4, groupSize: 128)
        let cfg = MarlinConfig(method: .gptq, bits: .int4, groupSize: 128, symmetric: true)
        let qweight = MLXArray.zeros(geom.qweightShape, dtype: .int32)
        let goodScales = MLXArray.ones(geom.scalesShape, dtype: .float32)

        #expect(throws: BasaltError.self) {
            _ = try HFExternalQuantImporter.dequantizeMarlin(
                qweight: qweight,
                scales: MLXArray.ones(geom.scalesShape, dtype: .int32),
                config: cfg,
                dtype: .float32
            )
        }

        var wrappedGIdx = [Int64](repeating: 0, count: 128)
        wrappedGIdx[0] = Int64(1) << 32
        #expect(throws: BasaltError.self) {
            _ = try HFExternalQuantImporter.dequantizeMarlin(
                qweight: qweight,
                scales: goodScales,
                indices: MarlinMLXIndices(gIdx: MLXArray(wrappedGIdx, [128])),
                config: cfg,
                dtype: .float32
            )
        }
    }
}

extension W58D1MarlinDefectTests {
    @Test("Dory2 forward rejects short ArraysCache, partial MambaCache, and non-attention caches at later slots before mutating earlier offsets")
    func dory2ValidateCacheRejectsMalformedLaterSlotsWithoutMutatingOffsets() throws {
        let model = try #require(try TinyModel.make(.dory2) as? Dory2Model)
        let plan = model.cachePlan
        let laterLinear = try #require(plan.slots.lastIndex(of: .linearAttention))
        let laterFull = try #require(plan.slots.lastIndex(of: .fullAttention))
        #expect(laterLinear > 0 && laterFull > 0)

        let baseCache = try model.newCache(parameters: nil)
        let seedOut = try model.forward(MLXArray([Int32(4), 9])[.newAxis], cache: baseCache, numLoops: nil)
        eval(seedOut)
        let expectedOffsets = baseCache.map(\.offset)
        #expect(expectedOffsets.allSatisfy { $0 == 2 })

        let nextToken = MLXArray([Int32(12)])[.newAxis]
        let partialMamba = MambaCache()
        partialMamba[0] = MLXArray.zeros([1, 3, 128], dtype: .float32)
        let shrunkMamba = MambaCache()
        shrunkMamba.state = []

        for badLinear: any KVCache in [ArraysCache(size: 1), partialMamba, shrunkMamba] {
            var candidate = baseCache
            candidate[laterLinear] = badLinear
            #expect(throws: BasaltError.self) {
                _ = try model.forward(nextToken, cache: candidate, numLoops: nil)
            }
            #expect(baseCache.map(\.offset) == expectedOffsets)
        }

        for badFull: any KVCache in [MambaCache(), ArraysCache(size: 2), CacheList(KVCacheSimple(), KVCacheSimple())] {
            var candidate = baseCache
            candidate[laterFull] = badFull
            #expect(throws: BasaltError.self) {
                _ = try model.forward(nextToken, cache: candidate, numLoops: nil)
            }
            #expect(baseCache.map(\.offset) == expectedOffsets)
        }
    }
}
