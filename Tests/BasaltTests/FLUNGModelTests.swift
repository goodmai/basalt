import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

private final class StubFlowPredictor: FLUNGBlockFlowPredictor {
    let vocabularySize: Int
    let blockSize: Int
    private let stepTokens: [[Int]]
    private var callIndex = 0
    private(set) var committedBlocks: [[Int]] = []
    private(set) var recordedTimesteps: [Float] = []

    init(vocabularySize: Int = 64, blockSize: Int = 4, stepTokens: [[Int]]) {
        self.vocabularySize = vocabularySize
        self.blockSize = blockSize
        self.stepTokens = stepTokens
    }

    func newFlowCache() throws -> [any KVCache] {
        [KVCacheSimple()]
    }

    func prefillPrefix(tokens: MLXArray, cache: [any KVCache]) {
        let len = tokens.dim(1)
        let dummyK = MLXArray.zeros([1, 1, len, 4], dtype: .float32)
        let dummyV = MLXArray.zeros([1, 1, len, 4], dtype: .float32)
        _ = cache.first?.update(keys: dummyK, values: dummyV)
    }

    func commitBlock(tokens: MLXArray, cache: [any KVCache]) {
        let committed = tokens[0].asArray(Int32.self).map(Int.init)
        committedBlocks.append(committed)
        let dummyK = MLXArray.zeros([1, 1, committed.count, 4], dtype: .float32)
        let dummyV = MLXArray.zeros([1, 1, committed.count, 4], dtype: .float32)
        _ = cache.first?.update(keys: dummyK, values: dummyV)
    }

    func predictBlockLogits(probabilities: MLXArray, timestep: Float, cache _: [any KVCache]?) -> MLXArray {
        recordedTimesteps.append(timestep)
        let length = probabilities.dim(1)
        let target = stepTokens[min(callIndex, stepTokens.count - 1)]
        callIndex += 1
        var flat = [Float](repeating: -10.0, count: length * vocabularySize)
        for pos in 0 ..< length {
            let tok = target[pos % target.count]
            flat[pos * vocabularySize + tok] = 10.0
        }
        return MLXArray(flat, [1, length, vocabularySize])
    }
}

@Suite("FLUNG continuous block flow-matching LM, AdaLN timestep conditioning, and stable_stop (#1186)", .serialized)
struct FLUNGModelTests {
    struct DecoderVariant: Sendable {
        let method: FLUNGIntegrationMethod
        let space: FLUNGFlowSpace
    }

    static let allVariants: [DecoderVariant] = [
        DecoderVariant(method: .euler, space: .probability),
        DecoderVariant(method: .euler, space: .logit),
        DecoderVariant(method: .midpoint, space: .probability),
        DecoderVariant(method: .midpoint, space: .logit),
    ]

    static let tinyConfigJSON = """
        {"model_type": "flung", "vocab_size": 256, "hidden_size": 64, "num_hidden_layers": 2,
         "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "intermediate_size": 128,
         "block_size": 4, "flow_steps": 8, "stable_stop": 4, "rms_norm_eps": 1e-5, "rope_theta": 10000.0,
         "tie_word_embeddings": false}
        """

    static func makeTinyModel(seed: UInt64 = 1186, json: String? = nil) throws -> FLUNGModel {
        let payload = Data((json ?? tinyConfigJSON).utf8)
        let model = try withRandomState(MLXRandom.RandomState(seed: seed)) {
            try FLUNGModel(configurationData: payload)
        }
        try model.prepare()
        eval(model)
        return model
    }

    @Test("FLUNGConfiguration decodes 128-token block/32-step/stable_stop=4 defaults, aliases, and rejects invalid shapes")
    func configurationDefaultsAliasesAndValidation() throws {
        let minimalJSON = """
            {"model_type": "flung", "vocab_size": 32000, "hidden_size": 4096,
             "num_hidden_layers": 32, "num_attention_heads": 32, "num_key_value_heads": 8,
             "intermediate_size": 14336}
            """
        let minimal = try JSONDecoder.json5().decode(FLUNGConfiguration.self, from: Data(minimalJSON.utf8)).validated()
        #expect(minimal.modelType == "flung")
        #expect(minimal.blockSize == 128)
        #expect(minimal.flowSteps == 32)
        #expect(minimal.stableStop == 4)
        #expect(minimal.headDim == 128)
        #expect(minimal.timeEmbedDim == 256)
        #expect(minimal.rmsNormEps == 1e-5)
        #expect(minimal.ropeTheta == 500_000.0)
        #expect(!minimal.tieWordEmbeddings)

        let aliasJSON = """
            {"model_type": "flung_8b", "vocab_size": 256, "d_model": 64, "n_layers": 2,
             "n_heads": 4, "n_kv_heads": 2, "mlp_hidden_size": 128, "flow_block_size": 16,
             "num_flow_steps": 12, "stable_stop_steps": 3, "t_embed_dim": 32,
             "norm_eps": 1e-6, "rope_base": 10000.0, "tie_embeddings": true, "eos_token_id": [2, 9]}
            """
        let aliased = try JSONDecoder.json5().decode(FLUNGConfiguration.self, from: Data(aliasJSON.utf8)).validated()
        #expect(aliased.blockSize == 16 && aliased.flowSteps == 12 && aliased.stableStop == 3)
        #expect(aliased.timeEmbedDim == 32 && aliased.tieWordEmbeddings && aliased.eosTokenId == 2)

        let invalidPayloads = [
            minimalJSON.replacingOccurrences(of: "\"vocab_size\": 32000", with: "\"vocab_size\": 0"),
            minimalJSON.replacingOccurrences(of: "\"num_attention_heads\": 32", with: "\"num_attention_heads\": 0"),
            minimalJSON.replacingOccurrences(of: "\"num_key_value_heads\": 8", with: "\"num_key_value_heads\": 0"),
            minimalJSON.replacingOccurrences(of: "\"num_key_value_heads\": 8", with: "\"num_key_value_heads\": 5"),
            minimalJSON.replacingOccurrences(of: "\"hidden_size\": 4096", with: "\"hidden_size\": 4096, \"head_dim\": 15"),
            minimalJSON.replacingOccurrences(of: "\"hidden_size\": 4096", with: "\"hidden_size\": 4096, \"block_size\": 0"),
            minimalJSON.replacingOccurrences(of: "\"hidden_size\": 4096", with: "\"hidden_size\": 4096, \"flow_steps\": 0"),
            minimalJSON.replacingOccurrences(of: "\"hidden_size\": 4096", with: "\"hidden_size\": 4096, \"stable_stop\": -1"),
            minimalJSON.replacingOccurrences(of: "\"hidden_size\": 4096", with: "\"hidden_size\": 4096, \"rms_norm_eps\": 0"),
            minimalJSON.replacingOccurrences(of: "\"hidden_size\": 4096", with: "\"hidden_size\": 4096, \"rope_theta\": -10"),
        ]
        for bad in invalidPayloads {
            #expect(throws: (any Error).self) {
                _ = try FLUNGModel(configurationData: Data(bad.utf8))
            }
        }
    }

    @Test("Block-bidirectional attention mask is causal on prefix, bidirectional inside active blocks, and isolated from future blocks")
    func blockBidirectionalMaskAndCausalIsolation() throws {
        let mask = FLUNGModel.makeBlockBidirectionalMask(promptLength: 3, blockSize: 4, totalLength: 9)
        eval(mask)
        #expect(mask.shape == [9, 9])
        let expected: [[Bool]] = [
            [true,  false, false, false, false, false, false, false, false],
            [true,  true,  false, false, false, false, false, false, false],
            [true,  true,  true,  false, false, false, false, false, false],
            [true,  true,  true,  true,  true,  true,  true,  false, false],
            [true,  true,  true,  true,  true,  true,  true,  false, false],
            [true,  true,  true,  true,  true,  true,  true,  false, false],
            [true,  true,  true,  true,  true,  true,  true,  false, false],
            [true,  true,  true,  true,  true,  true,  true,  true,  true],
            [true,  true,  true,  true,  true,  true,  true,  true,  true],
        ]
        let flat = mask.asArray(Bool.self)
        for row in 0 ..< 9 {
            for col in 0 ..< 9 {
                #expect(flat[row * 9 + col] == expected[row][col])
            }
        }

        let model = try Self.makeTinyModel()
        let baseTokens: [Int32] = [5, 19, 42, 7, 88, 13, 64, 21, 9]
        var mutatedInBlock0 = baseTokens
        mutatedInBlock0[6] = 123
        var mutatedInBlock1 = baseTokens
        mutatedInBlock1[8] = 200

        let baseLogits = model.forwardFullSequence(tokens: MLXArray(baseTokens)[.newAxis], promptLength: 3, timestep: 1.0, blockSize: 4)
        let block0Logits = model.forwardFullSequence(tokens: MLXArray(mutatedInBlock0)[.newAxis], promptLength: 3, timestep: 1.0, blockSize: 4)
        let block1Logits = model.forwardFullSequence(tokens: MLXArray(mutatedInBlock1)[.newAxis], promptLength: 3, timestep: 1.0, blockSize: 4)
        eval(baseLogits, block0Logits, block1Logits)

        let firstOfBlock0Diff = abs(baseLogits[0, 3] - block0Logits[0, 3]).max().item(Float.self)
        #expect(firstOfBlock0Diff > 1e-4)

        let promptDiffFromBlock0 = abs(baseLogits[0, 0 ..< 3] - block0Logits[0, 0 ..< 3]).max().item(Float.self)
        #expect(promptDiffFromBlock0 == 0)

        let block0DiffFromBlock1 = abs(baseLogits[0, 0 ..< 7] - block1Logits[0, 0 ..< 7]).max().item(Float.self)
        #expect(block0DiffFromBlock1 == 0)
    }

    @Test("Prefix KV cache prefill plus committed block matches uncached block-bidirectional forward and varies with flow timestep t")
    func prefixCacheParityAndTimestepConditioning() throws {
        let model = try Self.makeTinyModel()
        let prompt: [Int32] = [5, 19, 42]
        let block0: [Int32] = [7, 88, 13, 64]
        let block1: [Int32] = [21, 9, 31, 77]
        let fullTokens = MLXArray(prompt + block0 + block1)[.newAxis]

        let reference = model.forwardFullSequence(tokens: fullTokens, promptLength: prompt.count, timestep: 1.0, blockSize: 4)
        let cache = try model.newFlowCache()
        model.prefillPrefix(tokens: MLXArray(prompt)[.newAxis], cache: cache)
        #expect(cache.first?.offset == prompt.count)
        model.commitBlock(tokens: MLXArray(block0)[.newAxis], cache: cache)
        #expect(cache.first?.offset == prompt.count + block0.count)

        let probs = Self.oneHot(tokens: block1, vocabSize: model.vocabularySize)
        let cachedLowT = model.predictBlockLogits(probabilities: probs, timestep: 0.1, cache: cache)
        let cachedOneT = model.predictBlockLogits(probabilities: probs, timestep: 1.0, cache: cache)
        eval(reference, cachedLowT, cachedOneT)

        #expect(cache.first?.offset == prompt.count + block0.count)
        let block1Start = prompt.count + block0.count
        let parityGap = abs(cachedOneT.asType(.float32) - reference[0..., block1Start..., 0...].asType(.float32)).max().item(Float.self)
        #expect(parityGap < 1e-4)
        let timestepGap = abs(cachedOneT.asType(.float32) - cachedLowT.asType(.float32)).max().item(Float.self)
        #expect(timestepGap > 1e-4)
    }

    static func oneHot(tokens: [Int32], vocabSize: Int) -> MLXArray {
        var flat = [Float](repeating: 0, count: tokens.count * vocabSize)
        for (idx, tok) in tokens.enumerated() {
            flat[idx * vocabSize + Int(tok)] = 1.0
        }
        return MLXArray(flat, [1, tokens.count, vocabSize])
    }
}

extension FLUNGModelTests {
    @Test("Flow-matching schedule is deterministic over [0, 1] and sums exactly to unit integration time")
    func flowScheduleDeterminism() {
        let first = FLUNGFlowStep.schedule(steps: 32)
        let second = FLUNGFlowStep.schedule(steps: 32)
        #expect(first == second)
        #expect(first.count == 32)
        #expect(first.first?.t == 0.0)
        #expect(first.last?.nextT == 1.0)
        for idx in 1 ..< first.count {
            #expect(first[idx].t == first[idx - 1].nextT)
            #expect(first[idx].dt > 0)
            #expect(first[idx].midpointT > first[idx].t && first[idx].midpointT < first[idx].nextT)
        }
        let sumDt = first.reduce(Float(0)) { $0 + $1.dt }
        #expect(abs(sumDt - 1.0) < 1e-6)
    }

    @Test("FLUNGFlowDecoder decodes deterministically across Euler/Midpoint and probability/logit spaces with prefix cache commits",
          arguments: allVariants)
    func decoderDeterminismAcrossMethodsAndSpaces(variant: DecoderVariant) throws {
        let model = try Self.makeTinyModel(seed: 1188)
        let cfg = FLUNGFlowDecoderConfig(
            blockSize: 4,
            flowSteps: 6,
            stableStop: 0,
            method: variant.method,
            space: variant.space
        )
        let prompt = [5, 19, 42, 7]
        let req = FLUNGFlowRequest(promptTokens: prompt, maxNewTokens: 10)
        let run1 = try FLUNGFlowDecoder.generate(predictor: model, request: req, config: cfg)
        let run2 = try FLUNGFlowDecoder.generate(predictor: model, request: req, config: cfg)

        #expect(run1 == run2)
        #expect(run1.generatedTokens.count == 10)
        #expect(run1.tokens == prompt + run1.generatedTokens)
        #expect(run1.blocks.map(\.tokens.count) == [4, 4, 2])
        #expect(run1.earlyStoppedBlocks == 0)

        var session = try FLUNGFlowSession(predictor: model, request: req, config: cfg)
        var streamed: [Int] = []
        while let block = session.nextBlock() {
            streamed.append(contentsOf: block.tokens)
        }
        #expect(streamed == run1.generatedTokens)
        #expect(session.currentCacheOffset == prompt.count + 8)
    }

    @Test("FLUNGStableStopTracker counts consecutive unchanged predictions and resets on any token change")
    func stableStopTrackerBehavior() {
        var tracker = FLUNGStableStopTracker(patience: 4)
        let obs1 = tracker.observe([1, 2, 3, 4])
        #expect(!obs1)
        #expect(tracker.consecutiveUnchanged == 0)
        let obs2 = tracker.observe([1, 2, 3, 4])
        let obs3 = tracker.observe([1, 2, 3, 4])
        let obs4 = tracker.observe([5, 2, 3, 4])
        #expect(!obs2)
        #expect(!obs3)
        #expect(!obs4)
        #expect(tracker.consecutiveUnchanged == 0)
        let obs5 = tracker.observe([5, 2, 3, 4])
        let obs6 = tracker.observe([5, 2, 3, 4])
        let obs7 = tracker.observe([5, 2, 3, 4])
        let obs8 = tracker.observe([5, 2, 3, 4])
        #expect(!obs5)
        #expect(!obs6)
        #expect(!obs7)
        #expect(obs8)
        #expect(tracker.consecutiveUnchanged == 4)

        var disabled = FLUNGStableStopTracker(patience: 0)
        for _ in 0 ..< 8 {
            let halted = disabled.observe([1, 2, 3, 4])
            #expect(!halted)
        }
    }

    @Test("stable_stop exits early after consecutive unchanged blocks and truncates cleanly at stop tokens")
    func stableStopEarlyExitAndStopTokens() throws {
        let predictions: [[Int]] = [
            [1, 2, 3, 4],
            [5, 6, 7, 8],
            [9, 10, 11, 12],
        ]
        let earlyStub = StubFlowPredictor(stepTokens: predictions)
        let earlyCfg = FLUNGFlowDecoderConfig(blockSize: 4, flowSteps: 16, stableStop: 4, method: .euler, space: .probability)
        let earlyRes = try FLUNGFlowDecoder.generate(
            predictor: earlyStub,
            request: FLUNGFlowRequest(promptTokens: [1, 2], maxNewTokens: 4),
            config: earlyCfg
        )
        #expect(earlyRes.generatedTokens == [9, 10, 11, 12])
        #expect(earlyRes.totalFlowSteps == 7)
        #expect(earlyRes.earlyStoppedBlocks == 1)
        #expect(earlyRes.blocks.first?.stoppedEarly == true)

        let fullStub = StubFlowPredictor(stepTokens: predictions)
        let fullCfg = FLUNGFlowDecoderConfig(blockSize: 4, flowSteps: 16, stableStop: 0, method: .euler, space: .probability)
        let fullRes = try FLUNGFlowDecoder.generate(
            predictor: fullStub,
            request: FLUNGFlowRequest(promptTokens: [1, 2], maxNewTokens: 4),
            config: fullCfg
        )
        #expect(fullRes.generatedTokens == [9, 10, 11, 12])
        #expect(fullRes.totalFlowSteps == 16)
        #expect(fullRes.earlyStoppedBlocks == 0)
        #expect(fullRes.blocks.first?.stoppedEarly == false)

        let stopStub = StubFlowPredictor(stepTokens: predictions)
        let stopRes = try FLUNGFlowDecoder.generate(
            predictor: stopStub,
            request: FLUNGFlowRequest(promptTokens: [1], maxNewTokens: 8, stopTokenIds: [11]),
            config: earlyCfg
        )
        #expect(stopRes.generatedTokens == [9, 10, 11])
        #expect(stopRes.blocks.count == 1)
        #expect(stopRes.blocks[0].hitStopToken)
        #expect(stopStub.committedBlocks.isEmpty)
    }
}

extension FLUNGModelTests {
    @Test("Weight sanitization maps upstream/DiT aliases, strips language_model prefix, drops rotary buffers and tied lm_head")
    func weightSanitization() throws {
        let untied = try Self.makeTinyModel()
        let dummy = MLXArray.zeros([1], dtype: .float32)
        let rawWeights: [String: MLXArray] = [
            "language_model.transformer.wte.weight": dummy,
            "language_model.t_embed.linear_1.weight": dummy,
            "language_model.model.time_embed.mlp.2.bias": dummy,
            "language_model.blocks.0.attn_norm.weight": dummy,
            "language_model.blocks.0.attn.q_proj.weight": dummy,
            "language_model.blocks.0.attn.attn_out.weight": dummy,
            "language_model.blocks.0.ff_norm.weight": dummy,
            "language_model.blocks.0.mlp.ff_proj.weight": dummy,
            "language_model.blocks.0.mlp.ff_out.weight": dummy,
            "language_model.blocks.0.adaLN_modulation.1.weight": dummy,
            "language_model.blocks.99.attn.q_proj.weight": dummy,
            "language_model.model.layers.0.self_attn.rotary_emb.inv_freq": dummy,
            "language_model.transformer.ln_f.weight": dummy,
            "language_model.model.lm_head.weight": dummy,
        ]
        let sanitized = untied.sanitize(weights: rawWeights)
        #expect(sanitized["model.embed_tokens.weight"] != nil)
        #expect(sanitized["model.t_embed.fc1.weight"] != nil)
        #expect(sanitized["model.t_embed.fc2.bias"] != nil)
        #expect(sanitized["model.layers.0.input_layernorm.weight"] != nil)
        #expect(sanitized["model.layers.0.self_attn.q_proj.weight"] != nil)
        #expect(sanitized["model.layers.0.self_attn.o_proj.weight"] != nil)
        #expect(sanitized["model.layers.0.post_attention_layernorm.weight"] != nil)
        #expect(sanitized["model.layers.0.mlp.gate_proj.weight"] != nil)
        #expect(sanitized["model.layers.0.mlp.down_proj.weight"] != nil)
        #expect(sanitized["model.layers.0.adaln_proj.weight"] != nil)
        #expect(sanitized["model.norm.weight"] != nil)
        #expect(sanitized["lm_head.weight"] != nil)
        #expect(sanitized["model.layers.99.self_attn.q_proj.weight"] == nil)
        #expect(sanitized["model.layers.0.self_attn.rotary_emb.inv_freq"] == nil)

        let tiedJSON = Self.tinyConfigJSON.replacingOccurrences(of: "\"tie_word_embeddings\": false", with: "\"tie_word_embeddings\": true")
        let tied = try Self.makeTinyModel(json: tiedJSON)
        let tiedSanitized = tied.sanitize(weights: rawWeights)
        #expect(tiedSanitized["lm_head.weight"] == nil)
        #expect(tiedSanitized["model.embed_tokens.weight"] != nil)
    }

    @Test("FLUNGModel supports MACaQ 4-bit affine quantization, MACaQNativeLoader.install, and QuantizedEmbedding soft embeddings")
    func macaqAndQuantizedWeightCompatibility() throws {
        let model = try Self.makeTinyModel(seed: 1189)
        var macaqCfg = MACaQConfig()
        macaqCfg.hadamardBlock = 32
        macaqCfg.maxFlipIterations = 4
        let batches: [[Int32]] = [[1, 7, 15, 31, 63, 127, 42, 99]]
        let (summary, manifest) = try MACaQRefiner.quantizeModel(
            model,
            targetMode: .affine(bits: 4, groupSize: 32),
            calibrationTokenBatches: batches,
            config: macaqCfg
        )
        #expect(summary.refinedLayers == 16)
        #expect(model.namedModules().contains { $0.1 is MACaQQuantizedLinear })

        let fresh = try Self.makeTinyModel(seed: 1189)
        try MACaQNativeLoader.install(manifest, in: fresh)
        #expect(fresh.namedModules().contains { $0.1 is MACaQQuantizedLinear })

        let flowCfg = FLUNGFlowDecoderConfig(blockSize: 4, flowSteps: 6, stableStop: 4, method: .midpoint, space: .probability)
        let res1 = try FLUNGFlowDecoder.generate(model: model, promptTokens: [1, 7, 15, 31], maxNewTokens: 8, config: flowCfg)
        let res2 = try FLUNGFlowDecoder.generate(model: model, promptTokens: [1, 7, 15, 31], maxNewTokens: 8, config: flowCfg)
        #expect(res1.generatedTokens.count == 8)
        #expect(res1 == res2)

        let qSource = try Self.makeTinyModel(seed: 1190)
        quantize(model: qSource, groupSize: 32, bits: 4, mode: .affine)
        eval(qSource)
        let packed = Dictionary(uniqueKeysWithValues: qSource.parameters().flattened())
        let qTarget = try Self.makeTinyModel(seed: 1190)
        let sanitized = qTarget.sanitize(weights: packed)
        qTarget.update(parameters: ModuleParameters.unflattened(sanitized))
        eval(qTarget)

        #expect(qTarget.model.embedTokens is QuantizedEmbedding)
        #expect(qTarget.model.layers[0].selfAttn.wq is QuantizedLinear)
        let srcOut = try FLUNGFlowDecoder.generate(model: qSource, promptTokens: [2, 4, 6], maxNewTokens: 6, config: flowCfg)
        let dstOut = try FLUNGFlowDecoder.generate(model: qTarget, promptTokens: [2, 4, 6], maxNewTokens: 6, config: flowCfg)
        #expect(srcOut.generatedTokens == dstOut.generatedTokens)
    }
}
