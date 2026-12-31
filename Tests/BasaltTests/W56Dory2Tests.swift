import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

private enum W56Dory2Fixtures {
    static let sampleTokens: [Int32] = [5, 17, 42, 9, 88, 13, 61, 27]

    static let marlin4BConfigJSON = """
    {
      "architectures": ["Dory2ForCausalLM"],
      "bos_token_id": 1,
      "dtype": "bfloat16",
      "eos_token_id": 11,
      "head_dim": 128,
      "hidden_act": "relu2",
      "hidden_size": 3072,
      "initializer_range": 0.0162,
      "intermediate_size": 12288,
      "layer_types": [
        "linear_attention", "mlp", "linear_attention", "mlp", "linear_attention", "full_attention", "mlp",
        "linear_attention", "mlp", "linear_attention", "mlp", "linear_attention", "full_attention", "mlp",
        "linear_attention", "mlp", "linear_attention", "mlp", "linear_attention", "full_attention", "mlp",
        "linear_attention", "mlp", "linear_attention", "mlp", "linear_attention", "full_attention", "mlp",
        "linear_attention", "mlp", "linear_attention", "mlp", "linear_attention", "full_attention", "mlp",
        "linear_attention", "mlp", "linear_attention", "mlp", "linear_attention", "mlp",
        "linear_attention", "full_attention", "mlp", "linear_attention", "mlp", "linear_attention", "mlp",
        "linear_attention", "mlp", "linear_attention", "mlp"
      ],
      "linear_conv_kernel_dim": 4,
      "linear_key_head_dim": 64,
      "linear_num_householder": 3,
      "linear_num_key_heads": 8,
      "linear_num_value_heads": 96,
      "linear_value_head_dim": 32,
      "loop_adapter_rank": 256,
      "loop_conditioning_hidden_size": 256,
      "loop_conditioning_max_loops": 4,
      "loop_input_mixing": true,
      "max_position_embeddings": 262144,
      "model_type": "dory2",
      "n_input_layers": 14,
      "n_output_layers": 14,
      "n_recurrent_layers": 24,
      "n_recurrent_loops": 4,
      "num_attention_heads": 24,
      "num_hidden_layers": 52,
      "num_key_value_heads": 8,
      "pad_token_id": 11,
      "recurrent_kv_cache_mode": "per_loop",
      "rms_norm_eps": 1e-05,
      "tie_word_embeddings": false,
      "vocab_size": 131072
    }
    """

    static func tinyConfig(loops: Int, cacheMode: String = "per_loop") -> String {
        TinyModel.Family.dory2Config
            .replacingOccurrences(of: "\"n_recurrent_loops\":2", with: "\"n_recurrent_loops\":\(loops)")
            .replacingOccurrences(of: "\"recurrent_kv_cache_mode\":\"per_loop\"", with: "\"recurrent_kv_cache_mode\":\"\(cacheMode)\"")
    }
}

@Suite("W56Dory2Tests", .serialized)
struct W56Dory2Tests {
    @Test("Marlin-4B-Dory 52-layer config decodes, validates, and builds exact per-loop and last-loop cache plans")
    func marlin4BConfigDecodeAndCachePlans() throws {
        let cfg = try Dory2Configuration.decodeFlexible(from: Data(W56Dory2Fixtures.marlin4BConfigJSON.utf8))
        #expect(cfg.modelType == "dory2")
        #expect(cfg.hiddenSize == 3072 && cfg.intermediateSize == 12_288 && cfg.vocabSize == 131_072)
        #expect(cfg.numHiddenLayers == 52 && cfg.nInputLayers == 14 && cfg.nRecurrentLayers == 24 && cfg.nOutputLayers == 14)
        #expect(cfg.nRecurrentLoops == 4 && cfg.linearNumHouseholder == 3 && cfg.linearConvKernelDim == 4)
        #expect(cfg.linearKeyDim == 512 && cfg.linearValueDim == 3072 && cfg.linearConvDim == 11_264)
        #expect(cfg.normGroupSize == 384 && cfg.loopAdapterRank == 256 && cfg.loopConditioningHiddenSize == 256)
        #expect(cfg.layerTypes == Dory2Configuration.releasedLayerTypes)
        #expect(cfg.layerTypes.filter { $0 == .linearAttention }.count == 23)
        #expect(cfg.layerTypes.filter { $0 == .fullAttention }.count == 6)
        #expect(cfg.layerTypes.filter { $0 == .mlp }.count == 23)
        #expect(!cfg.hasLoopConditioning(at: 0) && !cfg.hasLoopConditioning(at: 13))
        #expect(cfg.hasLoopConditioning(at: 14) && cfg.hasLoopConditioning(at: 37) && cfg.hasLoopConditioning(at: 51))

        let perLoopPlan = try cfg.cachePlan()
        #expect(perLoopPlan.slots.count == 71)
        #expect(perLoopPlan.kvHeads.count == 71)
        #expect(perLoopPlan.slots.filter { $0 == .linearAttention }.count == 56)
        #expect(perLoopPlan.slots.filter { $0 == .fullAttention }.count == 15)

        var lastLoopCfg = cfg
        lastLoopCfg.recurrentKvCacheMode = .lastLoop
        let lastLoopPlan = try lastLoopCfg.cachePlan()
        #expect(lastLoopPlan.slots.count == 62)
        #expect(lastLoopPlan.slots.filter { $0 == .fullAttention }.count == 6)
    }

    @Test("Dory2Configuration fails closed on invalid partitions, layer lengths, zero loops/Householder, bad activation, and overflow")
    func failClosedInvalidConfigurations() throws {
        let base = try Dory2Configuration.decodeFlexible(from: Data(W56Dory2Fixtures.marlin4BConfigJSON.utf8))
        let invalidMutations: [(inout Dory2Configuration) -> Void] = [
            { $0.nOutputLayers = 13 },
            { $0.layerTypes = Array($0.layerTypes.dropLast()) },
            { $0.nRecurrentLoops = 0 },
            { $0.linearNumHouseholder = 0 },
            { $0.nRecurrentLayers = 0 },
            { $0.hiddenAct = "silu" },
            { $0.loopConditioningHiddenSize = 255 },
            { $0.numKeyValueHeads = 5 },
            { $0.linearNumKeyHeads = 5 },
            { $0.rmsNormEps = 0 },
            { $0.rmsNormEps = .nan },
            { $0.hiddenSize = 0 },
            { $0.linearNumHouseholder = Int.max / 2 },
            { $0.nRecurrentLoops = Int.max / 2 },
            { $0.modelType = "llama" },
        ]
        for mutate in invalidMutations {
            var bad = base
            mutate(&bad)
            #expect(throws: BasaltError.self) {
                _ = try bad.validated()
            }
        }
        let badLayerKind = TinyModel.Family.dory2Config.replacingOccurrences(of: "\"mlp\"", with: "\"unknown_mixer\"")
        #expect(throws: (any Error).self) {
            _ = try Dory2Configuration.decodeFlexible(from: Data(badLayerKind.utf8))
        }
        let badCacheMode = TinyModel.Family.dory2Config.replacingOccurrences(of: "\"per_loop\"", with: "\"shared_bad\"")
        #expect(throws: (any Error).self) {
            _ = try Dory2Configuration.decodeFlexible(from: Data(badCacheMode.utf8))
        }
    }

    @Test("Dory2 sanitize transposes HF conv1d [C, 1, K] to [C, K, 1] and reloads strictly with verify: .all")
    func sanitizeAndStrictReloadParity() throws {
        let model = try #require(try TinyModel.make(.dory2) as? Dory2Model)
        let flat = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        #expect(flat["model.embed_tokens.weight"]?.shape == [256, 64])
        #expect(flat["model.norm_f.weight"]?.shape == [64])
        #expect(flat["lm_head.weight"]?.shape == [256, 64])
        #expect(flat["model.loop_conditioner.mlp.0.weight"]?.shape == [16, 32])
        #expect(flat["model.loop_conditioner.mlp.2.weight"]?.shape == [16, 16])
        #expect(flat["model.loop_seam.entry_norm.weight"]?.shape == [64])
        #expect(flat["model.loop_seam.input_mix.weight"]?.shape == [64, 16])
        #expect(flat["model.state_update.base_alpha_raw"]?.shape == [64])
        #expect(flat["model.layers.0.loop_conditioning.gamma_head.weight"] == nil)
        #expect(flat["model.layers.3.loop_conditioning.gamma_head.weight"]?.shape == [64, 16])
        #expect(flat["model.layers.3.loop_conditioning.down_proj.weight"]?.shape == [16, 64])
        #expect(flat["model.layers.6.loop_conditioning.up_proj.weight"]?.shape == [64, 16])
        #expect(flat["model.layers.0.mixer.conv1d.weight"]?.shape == [320, 4, 1])

        var hfWeights: [String: MLXArray] = [:]
        for (key, value) in flat {
            if key.hasSuffix(".mixer.conv1d.weight") {
                hfWeights[key] = value.swappedAxes(1, 2)
                #expect(hfWeights[key]?.shape == [320, 1, 4])
            } else {
                hfWeights[key] = value
            }
        }
        hfWeights["model.layers.1.mixer.rotary_emb.inv_freq"] = MLXArray.ones([8])
        hfWeights["model.layers.99.norm.weight"] = MLXArray.ones([64])

        let reloaded = try Dory2Model(configurationData: Data(TinyModel.Family.dory2Config.utf8))
        let sanitized = reloaded.sanitize(weights: hfWeights)
        #expect(sanitized["model.layers.1.mixer.rotary_emb.inv_freq"] == nil)
        #expect(sanitized["model.layers.99.norm.weight"] == nil)
        #expect(sanitized["model.layers.0.mixer.conv1d.weight"]?.shape == [320, 4, 1])
        try reloaded.update(parameters: ModuleParameters.unflattened(sanitized), verify: .all)

        let input = MLXArray(W56Dory2Fixtures.sampleTokens)[.newAxis]
        let expected = model(input, cache: nil).asType(.float32)
        let actual = reloaded(input, cache: nil).asType(.float32)
        eval(expected, actual)
        #expect(MLX.abs(expected - actual).max().item(Float.self) < 1e-5)
        #expect(argMax(expected, axis: -1).asArray(Int32.self) == argMax(actual, axis: -1).asArray(Int32.self))
    }

    @Test("TinyModel(.dory2) prefill matches token-by-token cached decode across nRecurrentLoops = 1 and 2 (#228)", arguments: [1, 2])
    func prefillMatchesCachedDecodeAcrossLoops(loopCount: Int) throws {
        let model: Dory2Model
        if loopCount == 2 {
            model = try #require(try TinyModel.make(.dory2) as? Dory2Model)
        } else {
            let json = W56Dory2Fixtures.tinyConfig(loops: loopCount)
            model = try withRandomState(MLXRandom.RandomState(seed: 1863)) {
                try Dory2Model(configurationData: Data(json.utf8))
            }
            eval(model)
        }
        let tokens = W56Dory2Fixtures.sampleTokens
        let input = MLXArray(tokens)[.newAxis]
        let prefill = model(input, cache: nil).asType(.float32)
        let cache = try model.newCache(parameters: nil)
        #expect(cache.count == model.kvHeads.count)
        let decodedSteps = tokens.map { tok in
            model(MLXArray([tok])[.newAxis], cache: cache).asType(.float32)
        }
        let cached = concatenated(decodedSteps, axis: 1)
        eval(prefill, cached)
        #expect(prefill.shape == [1, tokens.count, 256])
        #expect(all(isFinite(prefill)).item(Bool.self))
        #expect(all(isFinite(cached)).item(Bool.self))
        #expect(MLX.abs(prefill - cached).max().item(Float.self) < 1e-3)
        #expect(argMax(prefill, axis: -1).asArray(Int32.self) == argMax(cached, axis: -1).asArray(Int32.self))
    }

    @Test("Elastic numLoops override changes logits between K=1 and K=2 and last_loop cache runs finitely")
    func elasticLoopsAndLastLoopCache() throws {
        let model = try #require(try TinyModel.make(.dory2) as? Dory2Model)
        let input = MLXArray(W56Dory2Fixtures.sampleTokens)[.newAxis]
        let k1 = try model.forward(input, cache: nil, numLoops: 1).asType(.float32)
        let k2 = try model.forward(input, cache: nil, numLoops: 2).asType(.float32)
        let k1Cache = try model.newCache(parameters: nil, numLoops: 1)
        let k1Cached = try concatenated(
            W56Dory2Fixtures.sampleTokens.map { try model.forward(MLXArray([$0])[.newAxis], cache: k1Cache, numLoops: 1).asType(.float32) },
            axis: 1
        )
        eval(k1, k2, k1Cached)
        #expect(MLX.abs(k1 - k2).max().item(Float.self) > 1e-4)
        #expect(MLX.abs(k1 - k1Cached).max().item(Float.self) < 1e-3)

        let lastLoopJSON = W56Dory2Fixtures.tinyConfig(loops: 2, cacheMode: "last_loop")
        let lastLoopModel = try Dory2Model(configurationData: Data(lastLoopJSON.utf8))
        let lastLoopCache = try lastLoopModel.newCache(parameters: nil)
        #expect(lastLoopCache.count == 7)
        let step0 = lastLoopModel(MLXArray([Int32(5), 17, 42])[.newAxis], cache: lastLoopCache).asType(.float32)
        let step1 = lastLoopModel(MLXArray([Int32(9)])[.newAxis], cache: lastLoopCache).asType(.float32)
        eval(step0, step1)
        #expect(all(isFinite(step0)).item(Bool.self) && all(isFinite(step1)).item(Bool.self))
        #expect(lastLoopCache.allSatisfy { $0.offset == 4 })
    }

    @Test("dory2 registers in LLMTypeRegistry, auto-detects config, and declares safe ModelCapabilities")
    func registryDetectionAndCapabilities() async throws {
        let loadable = await MLXInferenceEngine.loadableModelTypes(among: ["dory2"])
        #expect(loadable == ["dory2"])

        let tmp = FileManager.default.temporaryDirectory
        let byType: [String: Any] = ["model_type": "dory2"]
        let byArch: [String: Any] = ["architectures": ["Dory2ForCausalLM"]]
        #expect(MLXInferenceEngine.detectFrontier2027ModelType(at: tmp, configJSON: byType) == "dory2")
        #expect(MLXInferenceEngine.detectFrontier2027ModelType(at: tmp, configJSON: byArch) == "dory2")

        let caps = try #require(ModelCapabilities.of(modelType: "dory2"))
        #expect(caps.allows(.promptCacheReuse) && caps.allows(.grammarJumpForward))
        #expect(!caps.allows(.kvQuantization))
        #expect(throws: BasaltError.self) {
            try ModelCapabilities.refuseUnverifiedKVBits(.q4, modelType: "dory2", path: "dory2")
        }
    }
}
