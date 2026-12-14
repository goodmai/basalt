import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

private enum FrontierUnifiedHelpers {
    static let tokens: [Int32] = [3, 19, 42, 7, 88, 13, 64, 21, 9, 31, 105, 5]

    static let hy4Config = """
        {"model_type": "hy4", "vocab_size": 256, "hidden_size": 64, "intermediate_size": 128,
         "moe_intermediate_size": 32, "num_hidden_layers": 3, "num_attention_heads": 4,
         "q_lora_rank": 24, "kv_lora_rank": 32, "qk_nope_head_dim": 16, "qk_rope_head_dim": 8, "v_head_dim": 16,
         "output_gate": "head_wise", "value_gate": "latent_gate", "use_output_norm": true,
         "index_topk": 4, "index_n_heads": 2, "index_head_dim": 16, "no_rope_layer_indices": [2],
         "hc_variant": "ihc", "hc_expansion_rate": 4, "hc_sinkhorn_iterations": 12, "hc_sinkhorn_eps": 1e-6,
         "n_routed_experts": 8, "num_experts_per_tok": 2, "n_shared_experts": 1,
         "first_k_dense_replace": 1, "moe_layer_freq": 1, "n_group": 2, "topk_group": 1,
         "scoring_func": "sigmoid", "norm_topk_prob": true, "routed_scaling_factor": 2.5,
         "rms_norm_eps": 1e-6, "rope_theta": 1000000.0, "max_position_embeddings": 1024, "tie_word_embeddings": false}
        """

    static let glm5Config = """
        {"model_type": "glm5", "vocab_size": 256, "hidden_size": 64, "intermediate_size": 128,
         "moe_intermediate_size": 32, "num_hidden_layers": 3, "num_attention_heads": 4,
         "q_lora_rank": 24, "kv_lora_rank": 32, "qk_nope_head_dim": 16, "qk_rope_head_dim": 8, "v_head_dim": 16,
         "output_gate": "none", "value_gate": "none", "use_output_norm": false,
         "index_top_k": 4, "index_n_heads": 2, "index_head_dim": 16,
         "hyper_connection_variant": "mhc", "hc_mult": 4, "hc_sinkhorn_iters": 16, "hc_eps": 1e-6,
         "n_routed_experts": 8, "num_experts_per_tok": 2, "n_shared_experts": 1,
         "first_k_dense_replace": 1, "moe_layer_freq": 1, "n_group": 2, "topk_group": 1,
         "scoring_func": "sigmoid", "norm_topk_prob": true, "routed_scaling_factor": 2.5,
         "rms_norm_eps": 1e-6, "rope_theta": 1000000.0, "max_position_embeddings": 1024, "tie_word_embeddings": false}
        """

    static let kimiK3Config = """
        {"model_type": "kimi_k3", "vocab_size": 256, "hidden_size": 64, "intermediate_size": 128,
         "moe_intermediate_size": 32, "num_hidden_layers": 3, "num_attention_heads": 4,
         "q_lora_rank": 24, "kv_lora_rank": 32, "qk_nope_head_dim": 16, "qk_rope_head_dim": 8, "v_head_dim": 16,
         "output_gate": "head_wise", "value_gate": "value_head_wise", "use_output_norm": false,
         "index_topk": 4, "index_n_heads": 2, "index_head_dim": 16, "no_rope_layer_indices": [1, 2],
         "hc_variant": "none",
         "n_routed_experts": 8, "num_experts_per_tok": 2, "n_shared_experts": 1,
         "first_k_dense_replace": 1, "moe_layer_freq": 1, "n_group": 2, "topk_group": 1,
         "scoring_func": "sigmoid", "norm_topk_prob": true, "routed_scaling_factor": 2.5,
         "rms_norm_eps": 1e-6, "rope_theta": 1000000.0, "max_position_embeddings": 1024, "tie_word_embeddings": false}
        """

    static let deepseekV32Config = """
        {"model_type": "deepseek_v32", "vocab_size": 256, "hidden_size": 64, "intermediate_size": 128,
         "moe_intermediate_size": 32, "num_hidden_layers": 3, "num_attention_heads": 4,
         "q_lora_rank": 24, "kv_lora_rank": 32, "qk_nope_head_dim": 16, "qk_rope_head_dim": 8, "v_head_dim": 16,
         "output_gate": "none", "value_gate": "none", "use_output_norm": false,
         "index_topk": 4, "index_n_heads": 2, "index_head_dim": 16,
         "n_routed_experts": 8, "num_experts_per_tok": 2, "n_shared_experts": 1,
         "first_k_dense_replace": 1, "moe_layer_freq": 1, "n_group": 2, "topk_group": 1,
         "scoring_func": "sigmoid", "norm_topk_prob": true, "routed_scaling_factor": 2.5,
         "rms_norm_eps": 1e-6, "rope_theta": 1000000.0, "max_position_embeddings": 1024, "tie_word_embeddings": false}
        """

    static func maxAbsDiff(_ lhs: MLXArray, _ rhs: MLXArray) -> Float {
        let diff = abs(lhs.asType(.float32) - rhs.asType(.float32)).max()
        eval(diff)
        return diff.item(Float.self)
    }

    static func greedyTokens(_ logits: MLXArray) -> [Int32] {
        let ids = argMax(logits, axis: -1).asType(.int32).reshaped(-1)
        eval(ids)
        return ids.asArray(Int32.self)
    }

    static func makeSeededModel(configJSON: String, seed: UInt64) throws -> FrontierSparseMoEModel {
        let model = try withRandomState(MLXRandom.RandomState(seed: seed)) {
            try FrontierSparseMoEModel(configurationData: Data(configJSON.utf8))
        }
        let updates: [(String, MLXArray)] = withRandomState(MLXRandom.RandomState(seed: seed + 100)) {
            model.parameters().flattened().compactMap { key, arr in
                let isGateOrHC = key.hasSuffix(".mlp.gate.weight")
                    || key.hasSuffix(".mlp.gate.e_score_correction_bias")
                    || key.hasSuffix(".phi_weight")
                guard isGateOrHC else { return nil }
                return (key, MLXRandom.normal(arr.shape, dtype: arr.dtype) * Float(0.25))
            }
        }
        try model.update(parameters: ModuleParameters.unflattened(updates), verify: .noUnusedKeys)
        eval(model)
        return model
    }

    static func assertFullSteppedChunkedParity(_ model: any LanguageModel, tol: Float = 1e-3) throws {
        let input = MLXArray(tokens)[.newAxis]
        let full = model(input, cache: nil).asType(.float32)
        let stepCache = try model.newCache(parameters: nil)
        let stepped = concatenated((0 ..< tokens.count).map { i in
            model(MLXArray([tokens[i]])[.newAxis], cache: stepCache).asType(.float32)
        }, axis: 1)
        let chunkCache = try model.newCache(parameters: nil)
        let bounds = [0, 4, 8, tokens.count]
        let chunked = concatenated(zip(bounds, bounds.dropFirst()).map { s, e in
            model(MLXArray(Array(tokens[s ..< e]))[.newAxis], cache: chunkCache).asType(.float32)
        }, axis: 1)
        eval(full, stepped, chunked)
        #expect(full.shape == [1, tokens.count, 256])
        #expect(isFinite(full).all().item(Bool.self))
        #expect(greedyTokens(full) == greedyTokens(stepped))
        #expect(greedyTokens(stepped) == greedyTokens(chunked))
        #expect(maxAbsDiff(full, stepped) <= tol)
        #expect(maxAbsDiff(stepped, chunked) <= tol)
    }

    static func saveModelDirectory(configJSON: String, weights: [String: MLXArray], prefix: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("\(prefix)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try Data(configJSON.utf8).write(to: dir.appendingPathComponent("config.json"))
        try save(arrays: weights, url: dir.appendingPathComponent("model.safetensors"))
        return dir
    }

    static func unfuseSwitchWeights(_ weights: [String: MLXArray]) -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        out.reserveCapacity(weights.count * 2)
        for (key, value) in weights {
            guard let range = key.range(of: ".switch_mlp."), key.hasSuffix(".weight") else {
                out[key] = value
                continue
            }
            let mlpPrefix = String(key[..<range.lowerBound])
            let proj = String(key[range.upperBound...].dropLast(".weight".count))
            for idx in 0 ..< value.dim(0) {
                out["\(mlpPrefix).experts.\(idx).\(proj).weight"] = value[idx]
            }
        }
        return out
    }

    static func makeFP8ExpertFixture(
        block: (Int, Int)
    ) throws -> (raw: [String: MLXArray], expectedStacked: MLXArray, expectedFused: MLXArray) {
        var raw: [String: MLXArray] = ["model.embed_tokens.weight": MLXArray.zeros([256, 64], dtype: .bfloat16)]
        var expectedUnfused: [MLXArray] = []
        for idx in 0 ..< 4 {
            let bytes = MLXArray((0 ..< 32 * 64).map { UInt8((($0 + idx * 7) % 63) + 1) }, [32, 64])
            let scale = MLXArray([UInt8](repeating: UInt8(124 + idx), count: 2), [1, 2])
            raw["model.layers.1.mlp.experts.\(idx).gate_proj.weight"] = bytes
            raw["model.layers.1.mlp.experts.\(idx).gate_proj.weight_scale_inv"] = scale
            expectedUnfused.append(try UniversalSourceReader.dequantizeHFMXFP8(bytes, scaleInv: scale, blockSize: block, dtype: .bfloat16))
        }
        let fusedBytes = MLXArray((0 ..< 4 * 64 * 64).map { UInt8(($0 % 61) + 1) }, [4, 64, 64])
        let fusedScale = MLXArray((0 ..< 4 * 2 * 2).map { Float(0.25 + Float($0 % 4) * 0.1) }, [4, 2, 2])
        raw["model.layers.2.mlp.experts.gate_up_proj"] = fusedBytes
        raw["model.layers.2.mlp.experts.gate_up_proj_scale_inv"] = fusedScale
        let expectedFused = try UniversalSourceReader.dequantizeHFMXFP8(fusedBytes, scaleInv: fusedScale, blockSize: block, dtype: .bfloat16)
        return (raw, MLX.stacked(expectedUnfused, axis: 0), expectedFused)
    }

    static func assertStreamedParity(directory: URL, tolerance: Float = 1e-4) async throws {
        let resident = try await ExpertStreamingParityTests.outputs(
            try await loadModelContainer(from: directory, using: ByteTokenizerLoader())
        )
        let full = try await ExpertStreamingParityTests.streamed(directory, cache: ByteCount(1 << 30))
        let total = try #require(await full.perform { ExpertStreamingLoader.store(in: $0.model)?.expertBytes })
        for budget in [ByteCount(1 << 30), max(ByteCount(1), total / 2), ByteCount(1)] {
            let container = budget == ByteCount(1 << 30) ? full : try await ExpertStreamingParityTests.streamed(directory, cache: budget)
            let isStreamed = await container.perform { ExpertStreamingLoader.isStreamingModel($0.model) }
            #expect(isStreamed)
            let streamed = try await ExpertStreamingParityTests.outputs(container)
            let gap = zip(streamed.logits, resident.logits).map { abs($0 - $1) }.max() ?? 1
            let stats = try #require(await container.perform { ExpertStreamingLoader.store(in: $0.model)?.stats })
            #expect(gap <= tolerance)
            #expect(streamed.tokens == resident.tokens)
            #expect(stats.misses > 0)
        }
    }
}

@Suite("Frontier Sparse MoE Variants, FP8/Streaming Parity & Gemma 4 Unified Encoder-Free (#1297)", .serialized)
struct FrontierSparseMoEAndUnifiedTests {
    @Test("All 4 frontier sparse MoE variants (Hy4 iHC, GLM-5 mHC, Kimi K3 NoPE+DSA, DeepSeek-V3.2 DSA+MLA) pass full vs cached parity")
    func allFourFrontierVariantsForwardAndCacheParity() throws {
        let cases: [(name: String, json: String, seed: UInt64, nopeLayers: Set<Int>, expectHC: HyperConnectionVariant?)] = [
            ("hy4", FrontierUnifiedHelpers.hy4Config, 129701, [2], .ihc),
            ("glm5", FrontierUnifiedHelpers.glm5Config, 129702, [], .mhc),
            ("kimi_k3", FrontierUnifiedHelpers.kimiK3Config, 129703, [1, 2], nil),
            ("deepseek_v32", FrontierUnifiedHelpers.deepseekV32Config, 129704, [], nil),
        ]
        for entry in cases {
            let model = try FrontierUnifiedHelpers.makeSeededModel(configJSON: entry.json, seed: entry.seed)
            let caches = try model.newCache(parameters: nil)
            #expect(caches.count == 3)
            _ = model(MLXArray(FrontierUnifiedHelpers.tokens)[.newAxis], cache: caches)
            for idx in 0 ..< 3 {
                let dsa = try #require(caches[idx] as? DSALatentKVCache)
                let expectKPe = !entry.nopeLayers.contains(idx)
                #expect((dsa.cachedKPe != nil) == expectKPe, "\(entry.name) layer \(idx)")
                let hc = model.model.layers[idx].hcAttn
                #expect(hc?.spec.variant == entry.expectHC, "\(entry.name) layer \(idx)")
                if entry.expectHC == .ihc { #expect(hc?.alphaRes == nil && hc?.biasRes == nil) }
                if entry.expectHC == .mhc { #expect(hc?.alphaRes != nil && hc?.biasRes != nil) }
            }
            try FrontierUnifiedHelpers.assertFullSteppedChunkedParity(model)
        }
    }

    @Test("GLM-5 mHC Metal Sinkhorn kernel matches pure-MLX reference and config validation rejects invalid gates and HC variants")
    func glm5MHCPureMLXParityAndConfigValidation() throws {
        let model = try FrontierUnifiedHelpers.makeSeededModel(configJSON: FrontierUnifiedHelpers.glm5Config, seed: 129705)
        let ids = MLXArray(FrontierUnifiedHelpers.tokens)[.newAxis]
        model.setForcePureMLX(false)
        let metalOut = model(ids, cache: nil)
        model.setForcePureMLX(true)
        let pureOut = model(ids, cache: nil)
        eval(metalOut, pureOut)
        #expect(FrontierUnifiedHelpers.greedyTokens(metalOut) == FrontierUnifiedHelpers.greedyTokens(pureOut))
        #expect(FrontierUnifiedHelpers.maxAbsDiff(metalOut, pureOut) <= 1e-4)

        let base = try JSONDecoder.json5().decode(FrontierSparseMoEConfiguration.self, from: Data(FrontierUnifiedHelpers.glm5Config.utf8))
        var badHC = base
        badHC.hcVariant = "unknown_hc"
        #expect(throws: BasaltError.self) { _ = try badHC.validated() }
        var badOutGate = base
        badOutGate.outputGate = "bad_gate"
        #expect(throws: BasaltError.self) { _ = try badOutGate.validated() }
        var badValGate = base
        badValGate.valueGate = "bad_value_gate"
        #expect(throws: BasaltError.self) { _ = try badValGate.validated() }
    }
}

extension FrontierSparseMoEAndUnifiedTests {
    @Test("FrontierSparseMoECheckpoint canonicalizes DSA indexer, mHC/iHC hyper_conn, output/value gates, and o_proj keys")
    func checkpointKeyCanonicalizationAcrossAllFamilies() throws {
        let hy4Cfg = try JSONDecoder.json5().decode(FrontierSparseMoEConfiguration.self, from: Data(FrontierUnifiedHelpers.hy4Config.utf8)).validated()
        let hy4San = FrontierSparseMoECheckpoint.sanitize([
            "language_model.model.word_embeddings.weight": MLXArray.zeros([256, 64], dtype: .bfloat16),
            "model.layers.0.sparse_indexer.wq_b.weight": MLXArray.zeros([32, 24]),
            "model.layers.0.indexer.k_proj.weight": MLXArray.zeros([16, 64]),
            "model.layers.0.self_attn.output_gate.weight": MLXArray.zeros([4, 64]),
            "model.layers.0.self_attn.value_gate.weight": MLXArray.zeros([32, 64]),
            "model.layers.0.self_attn.o_proj.weight": MLXArray.zeros([64, 64]),
            "model.layers.0.hyper_conn.attn.phi.weight": MLXArray.zeros([256, 8]),
            "model.layers.0.hyper_conn.attn.alpha_res": MLXArray([Float(0.01)]),
            "model.layers.0.hyper_conn.attn.bias_res": MLXArray.eye(4),
            "model.layers.0.hyper_conn.mlp.h_pre_alpha": MLXArray([Float(0.01)]),
            "model.layers.1.mlp.router.weight": MLXArray.zeros([8, 64]),
        ], config: hy4Cfg)
        #expect(hy4San["model.embed_tokens.weight"] != nil)
        #expect(hy4San["model.layers.0.self_attn.indexer.wq_b.weight"] != nil)
        #expect(hy4San["model.layers.0.self_attn.indexer.wk.weight"] != nil)
        #expect(hy4San["model.layers.0.self_attn.g_proj.weight"] != nil)
        #expect(hy4San["model.layers.0.self_attn.latent_gate_proj.weight"] != nil)
        #expect(hy4San["model.layers.0.self_attn.dense.weight"] != nil)
        #expect(hy4San["model.layers.0.hc_attn.phi_weight"] != nil)
        #expect(hy4San["model.layers.0.hc_mlp.alpha_pre"] != nil)
        #expect(hy4San["model.layers.0.hc_attn.alpha_res"] == nil && hy4San["model.layers.0.hc_attn.bias_res"] == nil)
        #expect(hy4San["model.layers.1.mlp.gate.weight"] != nil)
        #expect(hy4San["model.layers.1.mlp.gate.e_score_correction_bias"]?.shape == [8])

        let glm5Cfg = try JSONDecoder.json5().decode(FrontierSparseMoEConfiguration.self, from: Data(FrontierUnifiedHelpers.glm5Config.utf8)).validated()
        let glm5San = FrontierSparseMoECheckpoint.sanitize([
            "model.layers.0.hyper_conn.attn.alpha_res": MLXArray([Float(0.01)]),
            "model.layers.0.hyper_conn.mlp.h_res_bias": MLXArray.eye(4),
        ], config: glm5Cfg)
        #expect(glm5San["model.layers.0.hc_attn.alpha_res"] != nil && glm5San["model.layers.0.hc_mlp.bias_res"] != nil)

        let kimi3Cfg = try JSONDecoder.json5().decode(FrontierSparseMoEConfiguration.self, from: Data(FrontierUnifiedHelpers.kimiK3Config.utf8)).validated()
        let kimi3San = FrontierSparseMoECheckpoint.sanitize([
            "model.layers.0.self_attn.value_gate.weight": MLXArray.zeros([4, 64]),
            "model.layers.0.hc_attn.phi_weight": MLXArray.zeros([256, 8]),
        ], config: kimi3Cfg)
        #expect(kimi3San["model.layers.0.self_attn.v_gate_proj.weight"] != nil)
        #expect(kimi3San["model.layers.0.hc_attn.phi_weight"] == nil)
    }

    @Test("Block-FP8 weight_scale_inv dequantizes before stacking unfused and fused MoE experts on FrontierSparseMoE")
    func frontierSparseMoEFP8BeforeExpertStackingParity() throws {
        let block = (32, 32)
        var frontierCfg = try JSONDecoder.json5().decode(
            FrontierSparseMoEConfiguration.self, from: Data(FrontierUnifiedHelpers.deepseekV32Config.utf8)
        ).validated()
        frontierCfg.nRoutedExperts = 4
        frontierCfg.quantization = DeepseekV4QuantizationConfig(bits: 8, groupSize: 32, mode: "fp8", weightBlockSize: [32, 32])
        let (raw, expectedStacked, expectedFused) = try FrontierUnifiedHelpers.makeFP8ExpertFixture(block: block)
        let frontierSan = FrontierSparseMoECheckpoint.sanitize(raw, config: frontierCfg)
        #expect(!frontierSan.keys.contains { $0.contains("_scale_inv") })
        let stackedGate = try #require(frontierSan["model.layers.1.mlp.switch_mlp.gate_proj.weight"])
        let splitGate = try #require(frontierSan["model.layers.2.mlp.switch_mlp.gate_proj.weight"])
        let splitUp = try #require(frontierSan["model.layers.2.mlp.switch_mlp.up_proj.weight"])
        eval(stackedGate, expectedStacked, splitGate, splitUp, expectedFused)
        #expect(stackedGate.dtype == .bfloat16 && splitGate.dtype == .bfloat16)
        #expect(FrontierUnifiedHelpers.maxAbsDiff(stackedGate, expectedStacked) <= 1e-4)
        #expect(FrontierUnifiedHelpers.maxAbsDiff(splitGate, expectedFused[0..., ..<32, 0...]) <= 1e-4)
        #expect(FrontierUnifiedHelpers.maxAbsDiff(splitUp, expectedFused[0..., 32..., 0...]) <= 1e-4)
    }

    @Test("Kimi K2 and kimi_k2_thinking handle FP8 weight_scale_inv before stacking and bias/global_scale splits")
    func kimiK2FP8AndThinkingAliasParity() async throws {
        let block = (32, 32)
        var kimiCfg = try JSONDecoder.json5().decode(KimiK2Configuration.self, from: Data(KimiK2Model.tinyConfigJSON.utf8)).validated()
        kimiCfg.nRoutedExperts = 4
        kimiCfg.quantization = DeepseekV4QuantizationConfig(bits: 8, groupSize: 32, mode: "fp8", weightBlockSize: [32, 32])
        let fixture = try FrontierUnifiedHelpers.makeFP8ExpertFixture(block: block)
        var raw = fixture.raw
        raw["model.layers.2.mlp.experts.gate_up_proj.bias"] = MLXArray((0 ..< 4 * 64).map(Float.init), [4, 64])
        raw["model.layers.2.mlp.experts.gate_up_proj.global_scale"] = MLXArray([Float(1), Float(2), Float(3), Float(4)], [4])
        let kimiSan = KimiK2Checkpoint.sanitize(raw, config: kimiCfg)
        #expect(!kimiSan.keys.contains { $0.contains("_scale_inv") })
        let kimiStacked = try #require(kimiSan["model.layers.1.mlp.switch_mlp.gate_proj.weight"])
        eval(kimiStacked, fixture.expectedStacked)
        #expect(FrontierUnifiedHelpers.maxAbsDiff(kimiStacked, fixture.expectedStacked) <= 1e-4)
        #expect(kimiSan["model.layers.2.mlp.switch_mlp.gate_proj.bias"]?.shape == [4, 32])
        #expect(kimiSan["model.layers.2.mlp.switch_mlp.up_proj.bias"]?.shape == [4, 32])
        #expect(kimiSan["model.layers.2.mlp.switch_mlp.gate_proj.global_scale"]?.shape == [4])

        await MLXInferenceEngine.registerAliases()
        let thinkingJSON = KimiK2Model.tinyConfigJSON.replacingOccurrences(of: "\"kimi_k2\"", with: "\"kimi_k2_thinking\"")
        let thinking = try await LLMTypeRegistry.shared.createModel(configuration: Data(thinkingJSON.utf8), modelType: "kimi_k2_thinking")
        #expect(thinking is KimiK2Model)
    }
}

extension FrontierSparseMoEAndUnifiedTests {
    @Test("Resident vs ExpertStreamingLoader streamed MoE greedy parity on FrontierSparseMoEModel (Hy4 iHC, GLM-5 mHC) and KimiK2Model")
    func residentVsStreamedMoEParityFrontierAndKimiK2() async throws {
        await MLXInferenceEngine.registerAliases()
        let hy4Model = try #require(try TinyModel.make(.frontierSparseMoE) as? FrontierSparseMoEModel)
        let glm5Model = try FrontierUnifiedHelpers.makeSeededModel(configJSON: FrontierUnifiedHelpers.glm5Config, seed: 129710)
        let kimiModel = try #require(try TinyModel.make(.kimiK2) as? KimiK2Model)

        let hy4Weights = Dictionary(uniqueKeysWithValues: hy4Model.parameters().flattened())
        let glm5Weights = Dictionary(uniqueKeysWithValues: glm5Model.parameters().flattened())
        let kimiWeights = Dictionary(uniqueKeysWithValues: kimiModel.parameters().flattened())
        let thinkingJSON = KimiK2Model.tinyConfigJSON.replacingOccurrences(of: "\"kimi_k2\"", with: "\"kimi_k2_thinking\"")

        let dirs = [
            try FrontierUnifiedHelpers.saveModelDirectory(configJSON: FrontierSparseMoEModel.tinyConfigJSON, weights: hy4Weights, prefix: "hy4-stream"),
            try FrontierUnifiedHelpers.saveModelDirectory(configJSON: FrontierUnifiedHelpers.glm5Config, weights: glm5Weights, prefix: "glm5-stream"),
            try FrontierUnifiedHelpers.saveModelDirectory(configJSON: KimiK2Model.tinyConfigJSON, weights: kimiWeights, prefix: "kimik2-stream"),
            try FrontierUnifiedHelpers.saveModelDirectory(configJSON: thinkingJSON, weights: kimiWeights, prefix: "kimik2-thinking-stream"),
            try FrontierUnifiedHelpers.saveModelDirectory(
                configJSON: KimiK2Model.tinyConfigJSON,
                weights: FrontierUnifiedHelpers.unfuseSwitchWeights(kimiWeights),
                prefix: "kimik2-unfused-stream"
            ),
        ]
        defer { for dir in dirs { try? FileManager.default.removeItem(at: dir) } }
        for dir in dirs {
            try await FrontierUnifiedHelpers.assertStreamedParity(directory: dir, tolerance: 1e-4)
        }
    }
}

extension FrontierSparseMoEAndUnifiedTests {
    @Test("Gemma4UnifiedPatchProjector patchifies [B, H, W, C] and [N, patchDim] directly without a ViT tower")
    func gemma4UnifiedPatchProjectorRawPixelAndFlatPatchParity() throws {
        for (merge, act) in [(1, "swiglu"), (2, "geglu"), (2, "gelu")] {
            let cfg = Gemma4UnifiedPatchConfig(
                patchSize: 4, inChannels: 3, hiddenSize: 64, spatialMergeSize: merge, intermediateSize: 96, activation: act
            )
            let projector = try withRandomState(MLXRandom.RandomState(seed: 129720 + UInt64(merge))) {
                try Gemma4UnifiedPatchProjector(cfg)
            }
            let pixels = withRandomState(MLXRandom.RandomState(seed: 129730)) {
                MLXRandom.normal([2, 16, 16, 3], dtype: .float32)
            }
            let (patches, gh, gw) = try projector.patchify(pixels)
            let expectedGrid = 16 / (4 * merge)
            #expect(gh == expectedGrid && gw == expectedGrid)
            #expect(patches.shape == [2, expectedGrid * expectedGrid, cfg.patchDim])

            let fromImage = try projector(pixels)
            let fromBatchedPatches = try projector(patches, gridShape: (gh, gw))
            let fromSingleFlat = try projector(patches[0], gridShape: (gh, gw))
            eval(fromImage, fromBatchedPatches, fromSingleFlat)
            #expect(fromImage.shape == [2, expectedGrid * expectedGrid, 64])
            #expect(isFinite(fromImage).all().item(Bool.self))
            #expect(FrontierUnifiedHelpers.maxAbsDiff(fromImage, fromBatchedPatches) <= 1e-5)
            #expect(FrontierUnifiedHelpers.maxAbsDiff(fromImage[0], fromSingleFlat) <= 1e-5)
        }

        let strictProj = try Gemma4UnifiedPatchProjector(Gemma4UnifiedPatchConfig(patchSize: 4, inChannels: 3, hiddenSize: 32, spatialMergeSize: 2))
        #expect(throws: BasaltError.self) { _ = try strictProj(MLXArray.zeros([1, 12, 16, 3])) }
        #expect(throws: BasaltError.self) { _ = try strictProj(MLXArray.zeros([1, 16, 16, 4])) }
        #expect(throws: BasaltError.self) { _ = try strictProj(MLXArray.zeros([4, 10])) }
    }

    @Test("Gemma4UnifiedPatchProjector 2D coordinates are deterministic across batch replicas and sensitive to 2D spatial layout")
    func gemma4UnifiedPatchProjector2DCoordinateInvarianceAndSensitivity() throws {
        for useLearned in [false, true] {
            var cfg = Gemma4UnifiedPatchConfig(patchSize: 4, inChannels: 3, hiddenSize: 64, spatialMergeSize: 1)
            cfg.useLearnedPositionBias = useLearned
            let projector = try withRandomState(MLXRandom.RandomState(seed: 129740)) {
                try Gemma4UnifiedPatchProjector(cfg)
            }
            let single = withRandomState(MLXRandom.RandomState(seed: 129741)) {
                MLXRandom.normal([1, 8, 8, 3], dtype: .float32)
            }
            let batchTwin = concatenated([single, single], axis: 0)
            let outTwin = try projector(batchTwin)
            let outRepeat = try projector(single)
            eval(outTwin, outRepeat)
            #expect(FrontierUnifiedHelpers.maxAbsDiff(outTwin[0], outTwin[1]) <= 1e-6)
            #expect(FrontierUnifiedHelpers.maxAbsDiff(outTwin[0], outRepeat[0]) <= 1e-6)

            let uniform = MLXArray.full([1, 8, 8, 3], values: MLXArray(Float(0.5)))
            let uniformOut = try projector(uniform)
            eval(uniformOut)
            #expect(FrontierUnifiedHelpers.maxAbsDiff(uniformOut[0, 0], uniformOut[0, 1]) > 1e-3)
            #expect(FrontierUnifiedHelpers.maxAbsDiff(uniformOut[0, 1], uniformOut[0, 2]) > 1e-3)

            let flatIdentical = MLXArray.full([8, cfg.patchDim], values: MLXArray(Float(0.25)))
            let grid2x4 = try projector(flatIdentical, gridShape: (2, 4))
            let grid4x2 = try projector(flatIdentical, gridShape: (4, 2))
            eval(grid2x4, grid4x2)
            #expect(FrontierUnifiedHelpers.maxAbsDiff(grid2x4, grid4x2) > 1e-3)
        }
    }

    @Test("splicePatchEmbeddings replaces exact imageTokenId slots without corrupting text embeddings and rejects count mismatches")
    func gemma4UnifiedMultimodalTokenSpliceParity() throws {
        let model = try FrontierUnifiedHelpers.makeSeededModel(configJSON: FrontierUnifiedHelpers.hy4Config, seed: 129750)
        let cfg = Gemma4UnifiedPatchConfig(patchSize: 4, inChannels: 3, hiddenSize: 64, spatialMergeSize: 2)
        let projector = try withRandomState(MLXRandom.RandomState(seed: 129751)) {
            try Gemma4UnifiedPatchProjector(cfg)
        }
        let pixels = withRandomState(MLXRandom.RandomState(seed: 129752)) {
            MLXRandom.normal([2, 16, 16, 3], dtype: .float32)
        }
        let patchEmbeds = try projector(pixels)
        #expect(patchEmbeds.shape == [2, 4, 64])

        let img: Int32 = 255
        let textIds = MLXArray([
            Int32(5), img, img, Int32(12), Int32(19), img, img, Int32(27), Int32(33),
            img, Int32(7), Int32(14), img, img, Int32(21), Int32(28), Int32(35), img,
        ], [2, 9])
        let baseEmbeds = model.model.embedTokens(textIds)
        let spliced = try projector.splicePatchEmbeddings(
            textIds: textIds, embedTokens: model.model.embedTokens, patchEmbeddings: patchEmbeds, imageTokenId: Int(img)
        )
        eval(baseEmbeds, patchEmbeds, spliced)
        #expect(spliced.shape == [2, 9, 64])

        let expectedSlots: [(batch: Int, imageSlots: [Int], textSlots: [Int])] = [
            (0, [1, 2, 5, 6], [0, 3, 4, 7, 8]),
            (1, [0, 3, 4, 8], [1, 2, 5, 6, 7]),
        ]
        for row in expectedSlots {
            for (patchIdx, pos) in row.imageSlots.enumerated() {
                #expect(FrontierUnifiedHelpers.maxAbsDiff(spliced[row.batch, pos], patchEmbeds[row.batch, patchIdx]) == 0)
            }
            for pos in row.textSlots {
                #expect(FrontierUnifiedHelpers.maxAbsDiff(spliced[row.batch, pos], baseEmbeds[row.batch, pos]) == 0)
            }
        }

        let spliced1D = try Gemma4UnifiedPatchProjector.splicePatchEmbeddings(
            textIds: textIds[0], embedTokens: model.model.embedTokens, patchEmbeddings: patchEmbeds[0], imageTokenId: Int(img)
        )
        eval(spliced1D)
        #expect(spliced1D.shape == [9, 64] && FrontierUnifiedHelpers.maxAbsDiff(spliced1D, spliced[0]) == 0)

        let textLogits = model(textIds, cache: nil)
        let mmLogits = model(textIds, cache: nil, inputEmbeddings: spliced)
        eval(textLogits, mmLogits)
        #expect(mmLogits.shape == [2, 9, 256] && isFinite(mmLogits).all().item(Bool.self))
        #expect(FrontierUnifiedHelpers.maxAbsDiff(textLogits, mmLogits) > 1e-4)

        #expect(throws: BasaltError.self) {
            _ = try Gemma4UnifiedPatchProjector.splicePatchEmbeddings(
                textIds: textIds, embedTokens: model.model.embedTokens, patchEmbeddings: patchEmbeds[0..., 0 ..< 3, 0...], imageTokenId: Int(img)
            )
        }
        #expect(throws: BasaltError.self) {
            _ = try Gemma4UnifiedPatchProjector.splicePatchEmbeddings(
                textIds: textIds[0], embedTokens: model.model.embedTokens, patchEmbeddings: MLXArray.zeros([4, 32]), imageTokenId: Int(img)
            )
        }
    }
}
