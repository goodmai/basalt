import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltInference

private enum RealCheckpointFixtures {
    static let climbmixConfigJSON = """
    {
        "architectures": ["MatFormerForCausalLM"],
        "model_type": "llama",
        "head_dim": 16,
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_attention_heads": 8,
        "num_key_value_heads": 4,
        "num_hidden_layers": 2,
        "vocab_size": 128,
        "rms_norm_eps": 1e-5,
        "tie_word_embeddings": false,
        "rope_parameters": {"rope_theta": 50000.0, "rope_type": "default"},
        "matformer_specs": {
            "s": {"intermediate_size": 64, "num_attention_heads": 2, "num_key_value_heads": 1},
            "m": {"intermediate_size": 128, "num_attention_heads": 4, "num_key_value_heads": 2},
            "l": {"intermediate_size": 192, "num_attention_heads": 6, "num_key_value_heads": 2},
            "xl": {"intermediate_size": 256, "num_attention_heads": 8, "num_key_value_heads": 4}
        }
    }
    """

    static let llada2Mini4BitConfigJSON = """
    {
        "architectures": ["LLaDA2MoeModelLM"],
        "model_type": "llada2_moe",
        "hidden_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "intermediate_size": 128,
        "moe_intermediate_size": 64,
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "num_shared_experts": 1,
        "first_k_dense_replace": 1,
        "n_group": 4,
        "topk_group": 2,
        "routed_scaling_factor": 2.5,
        "score_function": "sigmoid",
        "moe_router_enable_expert_bias": true,
        "norm_topk_prob": true,
        "partial_rotary_factor": 0.5,
        "rotary_dim": 8,
        "vocab_size": 128,
        "rms_norm_eps": 1e-6,
        "rope_theta": 600000.0,
        "mask_token_id": 120,
        "tie_word_embeddings": false,
        "quantization": {"group_size": 32, "bits": 4, "mode": "affine"}
    }
    """

    static let gdn340MStyleConfigJSON = """
    {
        "architectures": ["GatedDeltaNetForCausalLM"],
        "model_type": "gated_deltanet",
        "vocab_size": 128,
        "hidden_size": 64,
        "num_hidden_layers": 2,
        "num_heads": 4,
        "head_dim": 16,
        "expand_k": 1,
        "expand_v": 1,
        "hidden_ratio": 4,
        "intermediate_size": null,
        "use_short_conv": true,
        "conv_size": 4,
        "use_gate": true,
        "use_output_norm": true,
        "norm_eps": 1e-6,
        "tie_word_embeddings": false
    }
    """

    static let titansBotverseConfigJSON = """
    {
        "architectures": ["InferenceMemoryWrapper"],
        "model_type": "llama",
        "vocab_size": 128,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "rms_norm_eps": 1e-5,
        "rope_theta": 500000.0,
        "tie_word_embeddings": false,
        "memory_size": 128,
        "num_retrieved": 1,
        "update_alpha": 0.1,
        "surprise_momentum": 0.9,
        "surprise_lr": 0.01
    }
    """

    static func flattenToClimbmixKeys(_ weights: [String: MLXArray]) -> [String: MLXArray] {
        var flat: [String: MLXArray] = [:]
        flat.reserveCapacity(weights.count)
        for (key, value) in weights {
            var rewritten = key
            if rewritten.hasPrefix("model.") {
                rewritten = String(rewritten.dropFirst("model.".count))
            }
            rewritten = rewritten.replacingOccurrences(of: ".self_attn.", with: ".")
            rewritten = rewritten.replacingOccurrences(of: ".mlp.", with: ".")
            flat[rewritten] = value
        }
        return flat
    }

    static func rewriteToLLaDA2Mini4BitKeys(
        from model: LLaDA2MoEModel,
        headDim: Int
    ) throws -> [String: MLXArray] {
        var raw = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        for part in ["weight", "scales", "biases"] {
            if let emb = raw.removeValue(forKey: "model.embed_tokens.\(part)") {
                raw["model.word_embeddings.\(part)"] = emb
            }
        }
        for idx in 0 ..< model.configuration.numHiddenLayers {
            let attn = "model.layers.\(idx).self_attn"
            let rawAttn = "model.layers.\(idx).attention"
            for part in ["weight", "scales", "biases"] {
                let qVal = raw.removeValue(forKey: "\(attn).q_proj.\(part)")
                let kVal = raw.removeValue(forKey: "\(attn).k_proj.\(part)")
                let vVal = raw.removeValue(forKey: "\(attn).v_proj.\(part)")
                let q = try #require(qVal)
                let k = try #require(kVal)
                let v = try #require(vVal)
                raw["\(rawAttn).query_key_value.\(part)"] = concatenated([q, k, v], axis: 0)
                if let o = raw.removeValue(forKey: "\(attn).o_proj.\(part)") {
                    raw["\(rawAttn).dense.\(part)"] = o
                }
            }
            raw["\(rawAttn).query_layernorm.weight"] = MLXArray.ones([headDim], dtype: .float32)
            raw["\(rawAttn).key_layernorm.weight"] = MLXArray.ones([headDim], dtype: .float32)
        }
        if let bias = raw.removeValue(forKey: "model.layers.1.mlp.expert_bias") {
            raw["model.layers.1.mlp.gate.expert_bias"] = bias
        }
        return raw
    }
}

@Suite("Frontier 2027 real-checkpoint auto-detection, override loading, and weight sanitization (#1594)", .serialized)
struct Frontier2027CheckpointLoadingTests {
    @Test("Climbmix MatFormer decodes matformer_specs and rope_parameters and detects specs-only checkpoints")
    func climbmixMatFormerConfigAndSpecs() throws {
        let data = Data(RealCheckpointFixtures.climbmixConfigJSON.utf8)
        #expect(MatFormerDetectionCore.detectMatFormerConfig(data: data))
        let specsOnlyJSON = Data(
            #"{"model_type": "llama", "architectures": ["LlamaForCausalLM"], "matformer_specs": {"s": {"num_attention_heads": 2, "num_key_value_heads": 1, "intermediate_size": 64}}}"#.utf8
        )
        #expect(MatFormerDetectionCore.detectMatFormerConfig(data: specsOnlyJSON))

        let config = try JSONDecoder().decode(MatFormerConfiguration.self, from: data).validated()
        #expect(config.ropeTheta == 50_000.0)
        #expect(config.resolvedHeadDim == 16)
        #expect(config.defaultGranularity == .extraLarge)
        #expect(try config.resolveSlice(for: .small, groupSize: 64) == MatryoshkaSliceSpec(width: 128, heads: 2, kvHeads: 1, intermediateWidth: 64, depth: 2))
        #expect(try config.resolveSlice(for: .medium, groupSize: 64) == MatryoshkaSliceSpec(width: 128, heads: 4, kvHeads: 2, intermediateWidth: 128, depth: 2))
        #expect(try config.resolveSlice(for: .extraLarge, groupSize: 64) == MatryoshkaSliceSpec(width: 128, heads: 8, kvHeads: 4, intermediateWidth: 256, depth: 2))
    }

    @Test("Climbmix MatFormer sanitizes flat q/k/v/o/gate/up/down keys strictly and slices flat submodels")
    func climbmixMatFormerFlatSanitizeAndSubmodelExtract() throws {
        let config = try JSONDecoder().decode(
            MatFormerConfiguration.self, from: Data(RealCheckpointFixtures.climbmixConfigJSON.utf8)
        ).validated()
        let source = withRandomState(MLXRandom.RandomState(seed: 159401)) {
            let m = MatFormerModel(config)
            eval(m)
            return m
        }
        let flatWeights = RealCheckpointFixtures.flattenToClimbmixKeys(
            Dictionary(uniqueKeysWithValues: source.parameters().flattened())
        )
        #expect(flatWeights["layers.0.q_proj.weight"] != nil && flatWeights["embed_tokens.weight"] != nil)

        let reloaded = MatFormerModel(config)
        let sanitized = reloaded.sanitize(weights: flatWeights)
        #expect(sanitized["model.layers.0.self_attn.q_proj.weight"] != nil)
        #expect(sanitized["model.layers.0.self_attn.o_proj.weight"] != nil)
        #expect(sanitized["model.layers.0.mlp.gate_proj.weight"] != nil)
        try reloaded.update(parameters: ModuleParameters.unflattened(sanitized), verify: [.all])

        let tokens = MLXArray([Int32(2), 9, 17, 31])[.newAxis, 0...]
        for gran in [MatFormerGranularity.small, .medium, .large, .extraLarge] {
            let expected = try source.forward(tokens, granularity: gran, cache: nil).asType(.float32)
            let actual = try reloaded.forward(tokens, granularity: gran, cache: nil).asType(.float32)
            eval(expected, actual)
            #expect(MLX.abs(expected - actual).max().item(Float.self) < 1e-5)
        }

        let (subWeights, subConfig) = try MatFormerModel.extractSubmodelWeights(
            flatWeights, config: config, granularity: .small
        )
        #expect(subWeights["layers.0.q_proj.weight"]?.shape == [32, 128])
        #expect(subWeights["layers.0.k_proj.weight"]?.shape == [16, 128])
        #expect(subWeights["layers.0.o_proj.weight"]?.shape == [128, 32])
        let child = MatFormerModel(subConfig)
        try child.update(parameters: ModuleParameters.unflattened(child.sanitize(weights: subWeights)), verify: [.all])
        let parentSmall = try source.forward(tokens, granularity: .small, cache: nil).asType(.float32)
        let childOut = try child.forward(tokens, granularity: .extraLarge, cache: nil).asType(.float32)
        eval(parentSmall, childOut)
        #expect(MLX.abs(parentSmall - childOut).max().item(Float.self) < 1e-5)
    }

    @Test("resolveCheckpointLayout and loadFrontier2027OverrideContainer load climbmix MatFormer and skip plain Llama")
    func overrideContainerLoadsMatFormerAndSkipsPlainLlama() async throws {
        let fm = FileManager.default
        let tmp = fm.temporaryDirectory.appending(component: "frontier2027-mat-override-\(UUID().uuidString)")
        let matDir = tmp.appending(component: "climbmix")
        let plainDir = tmp.appending(component: "plain_llama")
        let hnetDir = tmp.appending(component: "hnet_raw")
        try fm.createDirectory(at: matDir, withIntermediateDirectories: true)
        try fm.createDirectory(at: plainDir, withIntermediateDirectories: true)
        try fm.createDirectory(at: hnetDir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tmp) }

        let matData = Data(RealCheckpointFixtures.climbmixConfigJSON.utf8)
        try matData.write(to: matDir.appending(component: "config.json"))
        let matSource = try MatFormerModel(configurationData: matData)
        eval(matSource)
        let flatMat = RealCheckpointFixtures.flattenToClimbmixKeys(
            Dictionary(uniqueKeysWithValues: matSource.parameters().flattened())
        )
        try MLX.save(arrays: flatMat, url: matDir.appending(component: "model.safetensors"))

        let matLayout = MLXInferenceEngine.resolveCheckpointLayout(at: matDir)
        #expect(matLayout.hasConfig && matLayout.modelType == "matformer")
        let matContainer = try #require(
            try await MLXInferenceEngine.loadFrontier2027OverrideContainer(from: matDir, tokenizerLoader: ByteTokenizerLoader())
        )
        let matCheck = await matContainer.perform { ctx -> (Bool, [Int], Bool) in
            let out = ctx.model(LMInput.Text(tokens: MLXArray([Int32(1), 5, 9]).reshaped(1, 3)), cache: nil, state: nil)
            eval(out.logits)
            return (ctx.model is MatFormerModel, out.logits.shape, all(isFinite(out.logits)).item(Bool.self))
        }
        #expect(matCheck.0 && matCheck.1 == [1, 3, 128] && matCheck.2)

        try Data(#"{"model_type": "llama", "architectures": ["LlamaForCausalLM"]}"#.utf8)
            .write(to: plainDir.appending(component: "config.json"))
        #expect(MLXInferenceEngine.resolveCheckpointLayout(at: plainDir).modelType == "llama")
        let noOverride = try await MLXInferenceEngine.loadFrontier2027OverrideContainer(
            from: plainDir, tokenizerLoader: ByteTokenizerLoader()
        )
        #expect(noOverride == nil)

        try Data([0x50, 0x4B, 0x03, 0x04]).write(to: hnetDir.appending(component: "hnet_2stage_L.pt"))
        let hnetLayout = MLXInferenceEngine.resolveCheckpointLayout(at: hnetDir)
        #expect(!hnetLayout.hasConfig && hnetLayout.modelType == nil)
        #expect(MLXInferenceEngine.detectRawHNetConversionDirectory(at: hnetDir))
    }

    @Test("loadFrontier2027OverrideContainer loads Titans-MAC InferenceMemoryWrapper backbone checkpoints onto TitansModel")
    func overrideContainerLoadsTitansWrapperBackbone() async throws {
        let fm = FileManager.default
        let tmp = fm.temporaryDirectory.appending(component: "frontier2027-titans-override-\(UUID().uuidString)")
        try fm.createDirectory(at: tmp, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tmp) }

        let titansData = Data(RealCheckpointFixtures.titansBotverseConfigJSON.utf8)
        try titansData.write(to: tmp.appending(component: "config.json"))
        let template = try TitansModel(wrapperConfigurationData: titansData)
        eval(template)
        let backboneOnly = Dictionary(uniqueKeysWithValues: template.parameters().flattened().filter { key, _ in
            !key.contains(".memory.") && !key.contains(".mac_ctx_proj.") && !key.hasSuffix(".self_attn.persistent_tokens")
        })
        try MLX.save(arrays: backboneOnly, url: tmp.appending(component: "model.safetensors"))

        let layout = MLXInferenceEngine.resolveCheckpointLayout(at: tmp)
        #expect(layout.hasConfig && layout.modelType == "titans_mac")
        let container = try #require(
            try await MLXInferenceEngine.loadFrontier2027OverrideContainer(from: tmp, tokenizerLoader: ByteTokenizerLoader())
        )
        let check = await container.perform { ctx -> (Bool, Float, Bool) in
            let titans = ctx.model as? TitansModel
            let out = ctx.model(LMInput.Text(tokens: MLXArray([Int32(2), 6, 10]).reshaped(1, 3)), cache: nil, state: nil)
            eval(out.logits)
            return (
                titans?.configuration.variant == .mac,
                titans?.configuration.baseLR ?? -1,
                all(isFinite(out.logits)).item(Bool.self)
            )
        }
        #expect(check.0 && Swift.abs(check.1 - 0.01) < 1e-6 && check.2)
    }
}

extension Frontier2027CheckpointLoadingTests {
    @Test("LLaDA2MoE 4-bit sanitize splits fused QKV scales and biases and auto-installs QK-norm modules")
    func llada2MoE4BitSanitizeAndAutoQKNorm() throws {
        let data = Data(RealCheckpointFixtures.llada2Mini4BitConfigJSON.utf8)
        let config = try JSONDecoder().decode(LLaDA2MoEConfiguration.self, from: data)
        #expect(config.nGroup == 4 && config.topkGroup == 2 && config.rotaryDims == 8)
        #expect(config.usesExpertBias && !config.useQKNorm)

        let reference = withRandomState(MLXRandom.RandomState(seed: 159402)) {
            let m = LLaDA2MoEModel(config)
            MLXNN.quantize(model: m) { path, module in
                if path.hasSuffix(".mlp.gate") { return nil }
                guard module is Linear || module is Embedding || module is SwitchLinear else { return nil }
                return (groupSize: 32, bits: 4, mode: .affine)
            }
            eval(m)
            return m
        }
        let raw = try RealCheckpointFixtures.rewriteToLLaDA2Mini4BitKeys(from: reference, headDim: config.headDim)

        let fresh = LLaDA2MoEModel(config)
        #expect(fresh.model.layers[0].selfAttn.qNorm == nil)
        let sanitized = fresh.sanitize(weights: raw)
        #expect(sanitized["model.word_embeddings.weight"] == nil && sanitized["model.embed_tokens.scales"] != nil)
        #expect(sanitized["model.layers.0.self_attn.query_key_value.scales"] == nil)
        #expect(sanitized["model.layers.0.self_attn.q_proj.scales"]?.shape == [64, 2])
        #expect(sanitized["model.layers.0.self_attn.k_proj.biases"]?.shape == [32, 2])
        #expect(sanitized["model.layers.0.self_attn.v_proj.weight"]?.shape == [32, 8])
        #expect(fresh.model.layers[0].selfAttn.qNorm != nil && fresh.model.layers[0].selfAttn.kNorm != nil)
        try fresh.update(parameters: ModuleParameters.unflattened(sanitized), verify: [.all])

        let tokens = MLXArray([Int32(3), 11, 27, 45])[.newAxis]
        let baseLogits = fresh(tokens, cache: nil).asType(.float32)
        eval(baseLogits)
        #expect(baseLogits.shape == [1, 4, 128] && all(isFinite(baseLogits)).item(Bool.self))

        try fresh.update(
            parameters: ModuleParameters.unflattened([
                ("model.layers.0.self_attn.q_norm.weight", MLXArray.ones([16], dtype: .float32) * Float(3.0)),
            ]),
            verify: .noUnusedKeys
        )
        let scaledLogits = fresh(tokens, cache: nil).asType(.float32)
        eval(scaledLogits)
        #expect(MLX.abs(scaledLogits - baseLogits).max().item(Float.self) > 1e-4)
    }

    @Test("LLaDA2SparseMoE group-limited top-k routing drops inactive expert groups")
    func llada2SparseMoEGroupLimitedRouting() throws {
        var config = try JSONDecoder().decode(
            LLaDA2MoEConfiguration.self, from: Data(RealCheckpointFixtures.llada2Mini4BitConfigJSON.utf8)
        )
        config.numSharedExperts = 0
        config.topkGroup = 1
        let moe = LLaDA2SparseMoE(config, layerIdx: 1)
        var gateRows = Array(repeating: Array(repeating: Float(-5.0), count: 64), count: 8)
        gateRows[0][0] = 10.0
        gateRows[1][0] = -10.0
        gateRows[2][0] = 2.0
        gateRows[3][0] = 2.0
        let downSlices = [MLXArray.ones([64, 64], dtype: .float32)]
            + Array(repeating: MLXArray.zeros([64, 64], dtype: .float32), count: 7)
        try moe.update(
            parameters: ModuleParameters.unflattened([
                ("gate.weight", MLXArray(gateRows.flatMap { $0 }, [8, 64])),
                ("expert_bias", MLXArray.zeros([8], dtype: .float32)),
                ("switch_mlp.gate_proj.weight", MLXArray.ones([8, 64, 64], dtype: .float32)),
                ("switch_mlp.up_proj.weight", MLXArray.ones([8, 64, 64], dtype: .float32)),
                ("switch_mlp.down_proj.weight", MLX.stacked(downSlices)),
            ]),
            verify: [.all]
        )
        var xVals = Array(repeating: Float(0), count: 64)
        xVals[0] = 1.0
        let out = moe(MLXArray(xVals, [1, 1, 64]))
        eval(out)
        #expect(MLX.abs(out).max().item(Float.self) < 1e-6)
    }

    @Test("GatedDeltaNetStandalone drops unused attn.D buffer and loads full 340M key schema strictly")
    func gatedDeltaNet340MKeySchemaAndDropsAttnD() throws {
        let model = try GatedDeltaNetStandaloneModel(
            configurationData: Data(RealCheckpointFixtures.gdn340MStyleConfigJSON.utf8)
        )
        #expect(model.configuration.headVDim == 16)
        var raw: [String: MLXArray] = [:]
        for (key, value) in model.parameters().flattened() {
            if key == "model.embed_tokens.weight" {
                raw["model.embeddings.weight"] = value
            } else if key.hasSuffix(".input_layernorm.weight") {
                raw[key.replacingOccurrences(of: ".input_layernorm.", with: ".attn_norm.")] = value
            } else if key.hasSuffix(".post_attention_layernorm.weight") {
                raw[key.replacingOccurrences(of: ".post_attention_layernorm.", with: ".mlp_norm.")] = value
            } else if key.hasSuffix("_conv1d.conv.weight") {
                raw[key.replacingOccurrences(of: ".conv.weight", with: ".weight")] = value.swappedAxes(1, 2)
            } else {
                raw[key] = value
            }
        }
        for idx in 0 ..< model.configuration.numHiddenLayers {
            raw["model.layers.\(idx).attn.D"] = MLXArray.zeros([4], dtype: .float32)
        }

        let sanitized = model.sanitize(weights: raw)
        #expect(sanitized["model.layers.0.attn.D"] == nil && sanitized["model.layers.1.attn.D"] == nil)
        try model.update(parameters: ModuleParameters.unflattened(sanitized), verify: [.all])

        let logits = model(MLXArray([Int32(4), 12, 29, 55])[.newAxis], cache: nil).asType(.float32)
        eval(logits)
        #expect(logits.shape == [1, 4, 128] && all(isFinite(logits)).item(Bool.self))
    }
}
