import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

private enum Frontier2027Fixtures {
    static let sampleTokens: [Int32] = [3, 17, 42, 8, 91, 14, 63, 25]

    static let llada2TinyConfigJSON = """
    {"model_type": "llada2_moe", "architectures": ["LLaDA2MoeModelLM"],
     "hidden_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
     "intermediate_size": 128, "moe_intermediate_size": 32, "num_experts": 4, "num_experts_per_tok": 2,
     "num_shared_experts": 1, "first_k_dense_replace": 1, "vocab_size": 128, "rms_norm_eps": 1e-6,
     "rope_theta": 600000.0, "mask_token_id": 120, "block_length": 4, "tie_word_embeddings": false}
    """

    static let gdnPureConfigJSON = """
    {"model_type": "gated_deltanet", "architectures": ["GatedDeltaNetForCausalLM"],
     "vocab_size": 128, "hidden_size": 64, "num_hidden_layers": 2, "num_heads": 2, "head_dim": 32,
     "expand_v": 2.0, "hidden_ratio": 4, "intermediate_size": null, "use_short_conv": true,
     "conv_size": 4, "use_gate": true, "norm_eps": 1e-6, "attn_layers": [], "tie_word_embeddings": false}
    """

    static let gdnHybrid31ConfigJSON = """
    {"model_type": "gated_deltanet", "architectures": ["GatedDeltaNetForCausalLM"],
     "vocab_size": 128, "hidden_size": 64, "num_hidden_layers": 4, "num_heads": 2, "head_dim": 32,
     "expand_v": 2.0, "intermediate_size": 128, "use_short_conv": true, "conv_size": 4,
     "use_gate": true, "norm_eps": 1e-6, "tie_word_embeddings": false,
     "attn": {"layers": [3], "num_heads": 4, "num_kv_heads": 2, "rope_theta": 10000.0}}
    """

    static let titansWrapperConfigJSON = """
    {"architectures": ["InferenceMemoryWrapper"], "model_type": "llama",
     "vocab_size": 128, "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2,
     "num_attention_heads": 4, "num_key_value_heads": 2, "rms_norm_eps": 1e-6,
     "rope_theta": 500000.0, "tie_word_embeddings": false,
     "memory_config": {"memory_depth": 2, "memory_hidden_multiplier": 2, "persistent_memory_len": 4,
                       "segment_len": 4, "window_size": 16, "conv_kernel": 4, "memory_lr": 0.1}}
    """
}

@Suite("LLaDA 2.0 MoE model, expert stacking, block diffusion, and causal parity (#1594)", .serialized)
struct LLaDA2MoEModelTests {
    @Test("LLaDA2MoE decodes HF config fields and rejects invalid head geometry")
    func configDecoding() throws {
        let config = try JSONDecoder().decode(LLaDA2MoEConfiguration.self, from: Data(Frontier2027Fixtures.llada2TinyConfigJSON.utf8))
        #expect(config.hiddenSize == 64 && config.numHiddenLayers == 2)
        #expect(config.numExperts == 4 && config.numExpertsPerTok == 2 && config.numSharedExperts == 1)
        #expect(config.firstKDenseReplace == 1 && config.maskTokenId == 120 && config.blockLength == 4)
        #expect(!config.isMoELayer(0) && config.isMoELayer(1))
        #expect(LLaDA2MoEModel.modelTypes.contains("llada2_moe"))

        let badJSON = Frontier2027Fixtures.llada2TinyConfigJSON.replacingOccurrences(of: "\"num_key_value_heads\": 2", with: "\"num_key_value_heads\": 3")
        #expect(throws: (any Error).self) {
            _ = try JSONDecoder().decode(LLaDA2MoEConfiguration.self, from: Data(badJSON.utf8))
        }
    }

    @Test("LLaDA2MoE sanitize stacks per-expert weights and splits fused QKV cleanly")
    func sanitizeStacksExperts() throws {
        let model = try LLaDA2MoEModel(configurationData: Data(Frontier2027Fixtures.llada2TinyConfigJSON.utf8))
        var raw = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        for proj in ["gate_proj", "up_proj", "down_proj"] {
            let removed = raw.removeValue(forKey: "model.layers.1.mlp.switch_mlp.\(proj).weight")
            let stacked = try #require(removed)
            for expertIdx in 0 ..< 4 {
                raw["model.layers.1.mlp.experts.\(expertIdx).\(proj).weight"] = stacked[expertIdx]
            }
        }
        let qWRemoved = raw.removeValue(forKey: "model.layers.0.self_attn.q_proj.weight")
        let kWRemoved = raw.removeValue(forKey: "model.layers.0.self_attn.k_proj.weight")
        let vWRemoved = raw.removeValue(forKey: "model.layers.0.self_attn.v_proj.weight")
        let qW = try #require(qWRemoved)
        let kW = try #require(kWRemoved)
        let vW = try #require(vWRemoved)
        raw["model.layers.0.attention.query_key_value.weight"] = concatenated([qW, kW, vW], axis: 0)
        raw["model.layers.0.self_attn.rotary_emb.inv_freq"] = MLXArray.ones([8])

        let sanitized = model.sanitize(weights: raw)
        #expect(sanitized["model.layers.1.mlp.experts.0.gate_proj.weight"] == nil)
        #expect(sanitized["model.layers.0.self_attn.rotary_emb.inv_freq"] == nil)
        #expect(sanitized["model.layers.1.mlp.switch_mlp.gate_proj.weight"]?.shape == [4, 32, 64])
        #expect(sanitized["model.layers.1.mlp.switch_mlp.down_proj.weight"]?.shape == [4, 64, 32])
        #expect(sanitized["model.layers.0.self_attn.q_proj.weight"]?.shape == qW.shape)
        try model.update(parameters: ModuleParameters.unflattened(sanitized), verify: .noUnusedKeys)
    }

    @Test("LLaDA2MoE forward is finite, supports block-diffusion mask, and matches causal KV cache")
    func forwardAndCausalCacheParity() throws {
        MLXRandom.seed(7)
        let model = try LLaDA2MoEModel(configurationData: Data(Frontier2027Fixtures.llada2TinyConfigJSON.utf8))
        let tokens = Frontier2027Fixtures.sampleTokens
        let input = MLXArray(tokens)[.newAxis]
        let uncached = model(input, cache: nil).asType(.float32)
        eval(uncached)
        #expect(uncached.shape == [1, tokens.count, 128])
        #expect(all(isFinite(uncached)).item(Bool.self))

        let cache = try model.newCache(parameters: nil)
        let cached = concatenated(tokens.map { model(MLXArray([$0])[.newAxis], cache: cache).asType(.float32) }, axis: 1)
        eval(cached)
        #expect(MLX.abs(uncached - cached).max().item(Float.self) < 1e-4)
        #expect(argMax(uncached, axis: -1).asArray(Int32.self) == argMax(cached, axis: -1).asArray(Int32.self))

        let blockMask = LLaDA2MoEModel.makeBlockDiffusionMask(seqLen: 8, blockSize: 4, dtype: .float32)
        var modifiedSame = tokens
        modifiedSame[3] = 99
        var modifiedFuture = tokens
        modifiedFuture[7] = 99
        let baseOut = model.forward(input, cache: nil, attentionMask: .array(blockMask)).asType(.float32)
        let sameOut = model.forward(MLXArray(modifiedSame)[.newAxis], cache: nil, attentionMask: .array(blockMask)).asType(.float32)
        let futureOut = model.forward(MLXArray(modifiedFuture)[.newAxis], cache: nil, attentionMask: .array(blockMask)).asType(.float32)
        eval(baseOut, sameOut, futureOut)
        #expect(MLX.abs(baseOut[0, 0] - sameOut[0, 0]).max().item(Float.self) > 1e-5)
        #expect(MLX.abs(baseOut[0, 0] - futureOut[0, 0]).max().item(Float.self) < 1e-5)
    }

    @Test("LLaDA2MoE blockDiffusionStep unmasks tokens while preserving prefix and never emitting mask id")
    func blockDiffusionStep() throws {
        MLXRandom.seed(11)
        let model = try LLaDA2MoEModel(configurationData: Data(Frontier2027Fixtures.llada2TinyConfigJSON.utf8))
        let maskId = Int32(model.maskTokenId)
        var seq = MLXArray([Int32(5), Int32(19), Int32(42), Int32(7), maskId, maskId, maskId, maskId])
        let firstStep = model.blockDiffusionStep(tokens: seq, maskTokenId: model.maskTokenId, blockSize: 4, temperature: 0.0)
        eval(firstStep)
        let firstArr = firstStep.asArray(Int32.self)
        #expect(firstArr.count == 8 && Array(firstArr.prefix(4)) == [5, 19, 42, 7])
        #expect(firstArr.filter { $0 == maskId }.count < 4)

        seq = firstStep
        for _ in 0 ..< 4 {
            seq = model.blockDiffusionStep(tokens: seq, maskTokenId: model.maskTokenId, blockSize: 4, temperature: 0.0)
        }
        eval(seq)
        let finalArr = seq.asArray(Int32.self)
        #expect(Array(finalArr.prefix(4)) == [5, 19, 42, 7] && !finalArr.contains(maskId))
    }
}

@Suite("Standalone GatedDeltaNet pure and hybrid-3-1 configs, sanitization, and streaming parity (#1594)", .serialized)
struct GatedDeltaNetStandaloneModelTests {
    @Test("GatedDeltaNetStandalone decodes pure and hybrid-3-1 configs and sanitizes HF weights")
    func configAndSanitize() throws {
        let pureModel = try GatedDeltaNetStandaloneModel(configurationData: Data(Frontier2027Fixtures.gdnPureConfigJSON.utf8))
        #expect(pureModel.configuration.attentionLayerIndices.isEmpty && pureModel.configuration.headVDim == 64)
        #expect(GatedDeltaNetStandaloneModel.modelTypes == ["gated_deltanet", "gated_delta_net"])

        let hybridModel = try GatedDeltaNetStandaloneModel(configurationData: Data(Frontier2027Fixtures.gdnHybrid31ConfigJSON.utf8))
        #expect(hybridModel.configuration.attentionLayerIndices == [3])
        #expect(hybridModel.configuration.numAttentionHeads == 4 && hybridModel.configuration.numKeyValueHeads == 2)

        var raw = Dictionary(uniqueKeysWithValues: pureModel.parameters().flattened())
        raw["model.embeddings.weight"] = raw.removeValue(forKey: "model.embed_tokens.weight")
        raw["model.layers.0.attn_norm.weight"] = raw.removeValue(forKey: "model.layers.0.input_layernorm.weight")
        raw["model.layers.0.mlp_norm.weight"] = raw.removeValue(forKey: "model.layers.0.post_attention_layernorm.weight")
        raw["model.layers.0.attn.beta_proj.weight"] = raw.removeValue(forKey: "model.layers.0.attn.b_proj.weight")
        raw["model.layers.0.attn.decay_proj.weight"] = raw.removeValue(forKey: "model.layers.0.attn.a_proj.weight")
        if let qConv = raw.removeValue(forKey: "model.layers.0.attn.q_conv1d.conv.weight") {
            raw["model.layers.0.attn.q_conv1d.weight"] = qConv.swappedAxes(1, 2)
        }
        raw["model.layers.0.attn.rotary_emb.inv_freq"] = MLXArray.ones([16])

        let sanitized = pureModel.sanitize(weights: raw)
        #expect(sanitized["model.embed_tokens.weight"] != nil && sanitized["model.layers.0.attn.b_proj.weight"] != nil)
        #expect(sanitized["model.layers.0.attn.q_conv1d.conv.weight"]?.shape == [64, 4, 1])
        #expect(sanitized["model.layers.0.attn.rotary_emb.inv_freq"] == nil)
        try pureModel.update(parameters: ModuleParameters.unflattened(sanitized), verify: .noUnusedKeys)
    }

    @Test("GatedDeltaNetStandalone streaming token-by-token matches full prefill for pure and hybrid-3-1", arguments: [false, true])
    func streamingMatchesPrefill(isHybrid: Bool) throws {
        MLXRandom.seed(isHybrid ? 23 : 19)
        let json = isHybrid ? Frontier2027Fixtures.gdnHybrid31ConfigJSON : Frontier2027Fixtures.gdnPureConfigJSON
        let model = try GatedDeltaNetStandaloneModel(configurationData: Data(json.utf8))
        let tokens = Frontier2027Fixtures.sampleTokens
        let prefill = model(MLXArray(tokens)[.newAxis], cache: nil).asType(.float32)

        let cache = try model.newCache(parameters: nil)
        let streamed = concatenated(tokens.map { model(MLXArray([$0])[.newAxis], cache: cache).asType(.float32) }, axis: 1)
        eval(prefill, streamed)
        #expect(all(isFinite(prefill)).item(Bool.self))
        #expect(MLX.abs(prefill - streamed).max().item(Float.self) < 1e-3)
        #expect(argMax(prefill, axis: -1).asArray(Int32.self) == argMax(streamed, axis: -1).asArray(Int32.self))
    }
}

@Suite("Titans InferenceMemoryWrapper detection and weight remapping onto TitansModel (#1594)", .serialized)
struct TitansInferenceMemoryWrapperTests {
    private static let memoryTailMap: [String: String] = [
        "q_proj.weight": "to_q.weight", "k_proj.weight": "to_k.weight",
        "v_proj.weight": "to_v.weight", "o_proj.weight": "to_out.weight",
        "alpha_proj.weight": "to_decay.weight", "alpha_proj.bias": "to_decay.bias",
        "eta_proj.weight": "to_momentum.weight", "eta_proj.bias": "to_momentum.bias",
        "theta_proj.weight": "to_lr.weight", "theta_proj.bias": "to_lr.bias",
        "mem_norm.weight": "memory_norm.weight",
        "q_conv.conv.weight": "conv_q.weight", "q_conv.conv.bias": "conv_q.bias",
        "k_conv.conv.weight": "conv_k.weight", "k_conv.conv.bias": "conv_k.bias",
        "v_conv.conv.weight": "conv_v.weight", "v_conv.conv.bias": "conv_v.bias",
        "w1_init": "memory_mlp.0.weight", "b1_init": "memory_mlp.0.bias",
        "w2_init": "memory_mlp.2.weight", "b2_init": "memory_mlp.2.bias",
    ]

    @Test("TitansInferenceMemoryWrapper detects wrapper config and rejects plain Llama-3")
    func wrapperDetection() throws {
        let wrapperObj = try #require(
            JSONSerialization.jsonObject(with: Data(Frontier2027Fixtures.titansWrapperConfigJSON.utf8)) as? [String: Any]
        )
        #expect(TitansInferenceMemoryWrapper.isWrapperConfig(wrapperObj))

        let minimalWrapper: [String: Any] = ["architectures": ["InferenceMemoryWrapper"], "model_type": "llama", "hidden_size": 4096]
        #expect(TitansInferenceMemoryWrapper.isWrapperConfig(minimalWrapper))

        let plainLlama: [String: Any] = ["architectures": ["LlamaForCausalLM"], "model_type": "llama", "hidden_size": 4096, "num_hidden_layers": 32]
        #expect(!TitansInferenceMemoryWrapper.isWrapperConfig(plainLlama))
        #expect(!TitansInferenceMemoryWrapper.isWrapperConfig(plainLlama, tensorKeys: ["model.layers.0.self_attn.q_proj.weight"]))
        #expect(TitansInferenceMemoryWrapper.isWrapperConfig(plainLlama, tensorKeys: ["base_model.model.layers.0.self_attn.q_proj.weight"]))
    }

    @Test("TitansInferenceMemoryWrapper remaps wrapper weights cleanly onto TitansModel MAC")
    func remapWeightsOntoTitansModel() throws {
        MLXRandom.seed(31)
        let model = try TitansModel(wrapperConfigurationData: Data(Frontier2027Fixtures.titansWrapperConfigJSON.utf8))
        #expect(model.configuration.variant == .mac && model.configuration.chunkSize == 4 && model.configuration.numPersistentTokens == 4)

        var wrapperWeights: [String: MLXArray] = [:]
        for (key, value) in model.parameters().flattened() {
            wrapperWeights[Self.synthesizeWrapperKey(from: key)] = value
        }
        wrapperWeights["base_model.model.layers.0.self_attn.rotary_emb.inv_freq"] = MLXArray.ones([8])

        let remapped = TitansInferenceMemoryWrapper.remapWeights(wrapperWeights)
        #expect(remapped["base_model.model.embed_tokens.weight"] == nil && remapped["model.embed_tokens.weight"] != nil)
        #expect(remapped["lm_head.weight"] != nil && remapped["model.layers.0.memory.q_proj.weight"] != nil)
        #expect(remapped["model.layers.0.memory.alpha_proj.weight"] != nil && remapped["model.layers.0.memory.w1_init"] != nil)
        #expect(remapped["model.layers.0.mac_ctx_proj.weight"] != nil && remapped["model.layers.0.self_attn.persistent_tokens"] != nil)

        let sanitized = model.sanitizeInferenceMemoryWrapper(weights: wrapperWeights)
        try model.update(parameters: ModuleParameters.unflattened(sanitized), verify: .noUnusedKeys)
        let logits = model(MLXArray(Frontier2027Fixtures.sampleTokens)[.newAxis], cache: nil).asType(.float32)
        eval(logits)
        #expect(logits.shape == [1, Frontier2027Fixtures.sampleTokens.count, 128] && all(isFinite(logits)).item(Bool.self))
    }

    private static func synthesizeWrapperKey(from key: String) -> String {
        if key == "model.embed_tokens.weight" || key == "model.norm.weight" || key == "lm_head.weight" {
            return "base_model." + key
        }
        if key.contains(".self_attn.persistent_tokens") {
            return "persistent_memory.\(key.split(separator: ".")[2])"
        }
        if key.contains(".mac_ctx_proj.") {
            let parts = key.split(separator: ".")
            return "memory_projs.\(parts[2]).\(parts[4])"
        }
        if key.contains(".memory.") {
            let parts = key.split(separator: ".", maxSplits: 4)
            let mapped = Self.memoryTailMap[String(parts[4])] ?? String(parts[4])
            return "memory_modules.\(parts[2]).\(mapped)"
        }
        return "base_model." + key
    }
}
