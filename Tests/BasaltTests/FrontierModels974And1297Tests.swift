import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXVLM
import Testing
@testable import BasaltCore
@testable import BasaltInference

private enum FrontierTestHelpers {
    static let tokens: [Int32] = [3, 19, 42, 7, 88, 13, 64, 21, 9, 31, 105, 5]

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

    static func saveTinyDirectory(family: TinyModel.Family, prefix: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("\(prefix)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try Data(family.config.utf8).write(to: dir.appendingPathComponent("config.json"))
        let model = try TinyModel.make(family)
        try save(arrays: Dictionary(uniqueKeysWithValues: model.parameters().flattened()), url: dir.appendingPathComponent("model.safetensors"))
        return dir
    }

    static func assertStreamedMatchesResident(directory: URL, tolerance: Float = 1e-4) async throws {
        let resident = try await ExpertStreamingParityTests.outputs(try await loadModelContainer(from: directory, using: ByteTokenizerLoader()))
        let full = try await ExpertStreamingParityTests.streamed(directory, cache: ByteCount(1 << 30))
        let total = try #require(await full.perform { ExpertStreamingLoader.store(in: $0.model)?.expertBytes })
        for budget in [ByteCount(1 << 30), max(ByteCount(1), total / 2)] {
            let container = budget == ByteCount(1 << 30) ? full : try await ExpertStreamingParityTests.streamed(directory, cache: budget)
            let streamed = try await ExpertStreamingParityTests.outputs(container)
            let gap = zip(streamed.logits, resident.logits).map { abs($0 - $1) }.max() ?? 1
            let stats = try #require(await container.perform { ExpertStreamingLoader.store(in: $0.model)?.stats })
            #expect(gap <= tolerance, "gap=\(gap) hits=\(stats.hits) misses=\(stats.misses) evict=\(stats.evictions)")
            #expect(streamed.tokens == resident.tokens, "budget=\(budget) gap=\(gap) hits=\(stats.hits) misses=\(stats.misses)")
            #expect(stats.misses > 0)
        }
    }

    static func assertSteppedAndChunkedParity(_ model: any LanguageModel, cuts: [Int] = [5, 9], tol: Float = 1e-3) throws {
        let input = MLXArray(tokens)[.newAxis]
        let full = model(input, cache: nil).asType(.float32)
        let stepCache = try model.newCache(parameters: nil)
        let stepped = concatenated((0 ..< tokens.count).map { i in
            model(MLXArray([tokens[i]])[.newAxis], cache: stepCache).asType(.float32)
        }, axis: 1)
        let chunkCache = try model.newCache(parameters: nil)
        let bounds = [0] + cuts + [tokens.count]
        let chunked = concatenated(zip(bounds, bounds.dropFirst()).map { s, e in
            model(MLXArray(Array(tokens[s ..< e]))[.newAxis], cache: chunkCache).asType(.float32)
        }, axis: 1)
        eval(full, stepped, chunked)
        #expect(greedyTokens(full) == greedyTokens(stepped))
        #expect(greedyTokens(stepped) == greedyTokens(chunked))
        #expect(maxAbsDiff(full, stepped) <= tol)
        #expect(maxAbsDiff(stepped, chunked) <= tol)
    }
}

private final class FrontierTestProbe: ForwardProbe {
    var residuals: [Int: [Int]] = [:]
    var routerTopK: [Int: [Int]] = [:]
    var headOutputs: [Int: [Int]] = [:]

    func residual(layer: Int, _ hidden: MLXArray) -> MLXArray {
        residuals[layer] = hidden.shape
        return hidden
    }

    func wantsAttention(layer: Int) -> Bool { false }
    func attentionWeights(layer: Int, _ probs: MLXArray) {}
    func headMask(layer: Int) -> MLXArray? { nil }
    func headOutputs(layer: Int, _ output: MLXArray) { headOutputs[layer] = output.shape }
    func routerLogits(layer: Int, _ logits: MLXArray) {}
    func routerTopK(layer: Int, indices: MLXArray, gates: MLXArray) { routerTopK[layer] = indices.shape }
    func expertMask(layer: Int) -> MLXArray? { nil }
}

@Suite("DeepSeek V4 / V4.1 Block-FP8, VLM Registry, Streaming & Converter (#974)", .serialized)
struct DeepseekV4Frontier974Tests {
    @Test
    func quantizationBlockSizeAndFP8UE8M0Sanitize() throws {
        let raw = """
        {"model_type":"deepseek_v41","vocab_size":256,"hidden_size":64,"num_hidden_layers":2,"intermediate_size":128,
         "num_attention_heads":4,"num_key_value_heads":1,"head_dim":32,"o_groups":2,"n_routed_experts":2,"n_group":1,"topk_group":1,"num_experts_per_tok":1,
         "first_k_dense_replace":1,"quantization_config":{"bits":8,"group_size":32,"quant_method":"fp8","weight_block_size":[32,32]}}
        """
        let cfg = try JSONDecoder.json5().decode(DeepseekV4Configuration.self, from: Data(raw.utf8)).validated()
        let block = try #require(cfg.quantization?.resolvedBlockSize)
        #expect(block == (32, 32))
        #expect(DeepseekV4QuantizationConfig().resolvedBlockSize == (128, 128))

        let fp8Bytes = MLXArray((0 ..< 64 * 64).map { UInt8(($0 % 63) + 1) }, [64, 64])
        let ue8m0Scales = MLXArray([UInt8](repeating: 125, count: 4), [2, 2])
        let expected = try UniversalSourceReader.dequantizeHFMXFP8(
            fp8Bytes, scaleInv: ue8m0Scales, blockSize: (32, 32), dtype: .bfloat16
        )
        let sanitized = DeepseekV4Checkpoint.sanitize([
            "model.embed_tokens.weight": MLXArray.zeros([256, 64], dtype: .bfloat16),
            "model.layers.0.mlp.gate_proj.weight": fp8Bytes,
            "model.layers.0.mlp.gate_proj.weight_scale_inv": ue8m0Scales,
        ], config: cfg)
        #expect(sanitized["model.layers.0.mlp.gate_proj.weight_scale_inv"] == nil)
        let actual = try #require(sanitized["model.layers.0.mlp.gate_proj.weight"])
        eval(actual, expected)
        #expect(actual.dtype == .bfloat16)
        #expect(FrontierTestHelpers.maxAbsDiff(actual, expected) <= 1e-4)
    }

    @Test
    func vlmRegistryStreamingAndUniversalConverterParity() async throws {
        await MLXInferenceEngine.registerAliases()
        let v4Data = Data(DeepseekV4Model.tinyConfigJSON.utf8)
        for alias in DeepseekV4Model.supportedModelTypes {
            let vlmModel = try await VLMTypeRegistry.shared.createModel(configuration: v4Data, modelType: alias)
            #expect(vlmModel is DeepseekV4Model)
        }

        let dir = try FrontierTestHelpers.saveTinyDirectory(family: .deepseekV4, prefix: "dsv4-974")
        let affineDir = FileManager.default.temporaryDirectory.appendingPathComponent("dsv4-affine-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir); try? FileManager.default.removeItem(at: affineDir) }

        try await FrontierTestHelpers.assertStreamedMatchesResident(directory: dir, tolerance: 1e-4)

        let req = ModelConversionRequest(source: dir.path, outputId: "local/dsv4-q4", target: .affine(bits: 4, groupSize: 32), stream: false)
        let res = try await UniversalModelConverter.convertToDirectory(request: req, sourceURL: dir, outputURL: affineDir) { _ in }
        #expect(res.shards >= 1 && res.bytesAfter > 0)
        let detected = try UniversalSourceReader.detect(at: affineDir)
        #expect(detected.format == "affine:4:32")
    }
}

@Suite("Llama 4 iRoPE Chunked+NoPE, MoE, Sanitize & Streaming (#1297)", .serialized)
struct Llama4Frontier1297Tests {
    @Test
    func configDecodeValidationAndIRoPESchedules() throws {
        let wrapped = try JSONDecoder.json5().decode(Llama4Configuration.self, from: Data(Llama4Model.tinyConfigJSON.utf8)).validated()
        #expect(wrapped.visionConfig?.imageSize == 28)
        #expect(wrapped.isRoPEChunkedLayer(0) && wrapped.isRoPEChunkedLayer(1) && wrapped.isRoPEChunkedLayer(2))
        #expect(!wrapped.isRoPEChunkedLayer(3))
        #expect(!wrapped.isMoELayer(0) && wrapped.isMoELayer(1) && !wrapped.isMoELayer(2) && wrapped.isMoELayer(3))

        var invalid = wrapped
        invalid.noRopeLayers = [1, 0]
        #expect(throws: BasaltError.self) { _ = try invalid.validated() }
        var badTopK = wrapped
        badTopK.numExpertsPerTok = 99
        #expect(throws: BasaltError.self) { _ = try badTopK.validated() }
    }

    @Test
    func chunkedRoPEIsolatesChunksWhileNoPEAttendsGlobally() throws {
        let cfg = try JSONDecoder.json5().decode(Llama4Configuration.self, from: Data(Llama4Model.tinyConfigJSON.utf8)).validated()
        withRandomState(MLXRandom.RandomState(seed: 12971)) {
            let chunkAttn = Llama4Attention(cfg, layerIdx: 0)
            let globalAttn = Llama4Attention(cfg, layerIdx: 3)
            let baseX = MLXRandom.normal([1, 8, 64], dtype: .float32)
            let delta = MLXRandom.normal([1, 2, 64], dtype: .float32) * Float(4.0)
            let perturbed = concatenated([baseX[0..., 0 ..< 2, 0...] + delta, baseX[0..., 2..., 0...]], axis: 1)

            let cA = chunkAttn(baseX, mask: .causal, cache: nil)
            let cB = chunkAttn(perturbed, mask: .causal, cache: nil)
            let gA = globalAttn(baseX, mask: .causal, cache: nil)
            let gB = globalAttn(perturbed, mask: .causal, cache: nil)
            eval(cA, cB, gA, gB)

            #expect(FrontierTestHelpers.maxAbsDiff(cA[0..., 4 ..< 8, 0...], cB[0..., 4 ..< 8, 0...]) <= 1e-5)
            #expect(FrontierTestHelpers.maxAbsDiff(gA[0..., 4 ..< 8, 0...], gB[0..., 4 ..< 8, 0...]) > 1e-4)
        }
    }

    @Test
    func decodeParitySanitizeStreamingAndRegistries() async throws {
        await MLXInferenceEngine.registerAliases()
        let model = try #require(try TinyModel.make(.llama4) as? Llama4Model)
        try FrontierTestHelpers.assertSteppedAndChunkedParity(model)

        let probe = FrontierTestProbe()
        let probed = model.forwardWithProbe(MLXArray(Array(FrontierTestHelpers.tokens.prefix(4)))[.newAxis], cache: nil, probe: probe)
        eval(probed)
        #expect(probe.residuals[0] == [1, 4, 64])
        #expect(probe.headOutputs[3] == [1, 4, 4, 16])
        #expect(probe.routerTopK[1] == [1, 4, 1])

        let sanitized = Llama4Checkpoint.sanitize([
            "language_model.model.embed_tokens.weight": MLXArray.zeros([256, 64]),
            "language_model.model.layers.1.feed_forward.experts.gate_up_proj": MLXArray.zeros([4, 64, 64]),
            "language_model.model.layers.1.feed_forward.experts.down_proj": MLXArray.zeros([4, 32, 64]),
            "language_model.model.layers.1.feed_forward.router.weight": MLXArray.zeros([4, 64]),
            "language_model.model.layers.1.feed_forward.shared_expert.gate_proj.weight": MLXArray.zeros([32, 64]),
            "vision_model.encoder.weight": MLXArray.ones([4]),
        ], config: model.configuration)
        #expect(sanitized["model.layers.1.mlp.switch_mlp.gate_proj.weight"]?.shape == [4, 32, 64])
        #expect(sanitized["model.layers.1.mlp.switch_mlp.up_proj.weight"]?.shape == [4, 32, 64])
        #expect(sanitized["model.layers.1.mlp.switch_mlp.down_proj.weight"]?.shape == [4, 64, 32])
        #expect(sanitized["model.layers.1.mlp.gate.weight"] != nil)
        #expect(sanitized["model.layers.1.mlp.shared_experts.gate_proj.weight"] != nil)
        #expect(sanitized["vision_model.encoder.weight"] == nil)

        for alias in Llama4Configuration.supportedModelTypes {
            let llm = try await LLMTypeRegistry.shared.createModel(configuration: Data(Llama4Model.tinyConfigJSON.utf8), modelType: alias)
            let vlm = try await VLMTypeRegistry.shared.createModel(configuration: Data(Llama4Model.tinyConfigJSON.utf8), modelType: alias)
            #expect(llm is Llama4Model && vlm is Llama4Model)
        }

        let dir = try FrontierTestHelpers.saveTinyDirectory(family: .llama4, prefix: "llama4-1297")
        defer { try? FileManager.default.removeItem(at: dir) }
        try await FrontierTestHelpers.assertStreamedMatchesResident(directory: dir)
    }
}

@Suite("Kimi K2 & Frontier Sparse MoE (DeepSeek-V3.2, GLM-5, Kimi K3, Hy4) (#1297)", .serialized)
struct FrontierSparseMoE1297Tests {
    @Test
    func kimiK2ConfigSanitizeStreamingAndParity() async throws {
        await MLXInferenceEngine.registerAliases()
        let minimal = #"{"model_type":"kimi_k2","vocab_size":256,"hidden_size":64,"intermediate_size":128,"moe_intermediate_size":32,"num_hidden_layers":3,"num_attention_heads":4,"kv_lora_rank":32,"qk_rope_head_dim":8,"v_head_dim":16,"qk_nope_head_dim":16,"n_routed_experts":8,"num_experts_per_tok":2}"#
        let decoded = try JSONDecoder.json5().decode(KimiK2Configuration.self, from: Data(minimal.utf8)).validated()
        #expect(decoded.numKeyValueHeads == 4 && decoded.nGroup == 1)

        let model = try #require(try TinyModel.make(.kimiK2) as? KimiK2Model)
        try FrontierTestHelpers.assertSteppedAndChunkedParity(model)

        let fp8 = MLXArray([UInt8](repeating: 4, count: 64 * 64), [64, 64])
        let scale = MLXArray([Float](repeating: 0.5, count: 1), [1, 1])
        let sanitized = KimiK2Checkpoint.sanitize([
            "model.embed_tokens.weight": MLXArray.zeros([256, 64], dtype: .bfloat16),
            "model.layers.0.mlp.gate_proj.weight": fp8,
            "model.layers.0.mlp.gate_proj.weight_scale_inv": scale,
            "model.layers.1.mlp.shared_expert.gate_proj.weight": MLXArray.zeros([32, 64]),
        ], config: model.configuration)
        #expect(sanitized["model.layers.0.mlp.gate_proj.weight_scale_inv"] == nil)
        #expect(sanitized["model.layers.1.mlp.shared_experts.gate_proj.weight"] != nil)

        for alias in KimiK2Model.supportedModelTypes {
            let created = try await LLMTypeRegistry.shared.createModel(configuration: Data(KimiK2Model.tinyConfigJSON.utf8), modelType: alias)
            #expect(created is KimiK2Model)
        }

        let dir = try FrontierTestHelpers.saveTinyDirectory(family: .kimiK2, prefix: "kimik2-1297")
        defer { try? FileManager.default.removeItem(at: dir) }
        try await FrontierTestHelpers.assertStreamedMatchesResident(directory: dir)
    }

    @Test
    func frontierSparseMoEAllAliasesNoPEAndStreamingParity() async throws {
        await MLXInferenceEngine.registerAliases()
        let model = try #require(try TinyModel.make(.frontierSparseMoE) as? FrontierSparseMoEModel)
        let caches = try model.newCache(parameters: nil)
        #expect(caches.count == 3 && caches.allSatisfy { $0 is DSALatentKVCache })
        _ = model(MLXArray(FrontierTestHelpers.tokens)[.newAxis], cache: caches)
        #expect((caches[0] as? DSALatentKVCache)?.cachedKPe != nil)
        #expect((caches[2] as? DSALatentKVCache)?.cachedKPe == nil)

        try FrontierTestHelpers.assertSteppedAndChunkedParity(model)

        let probe = FrontierTestProbe()
        let out = model.forwardWithProbe(MLXArray(Array(FrontierTestHelpers.tokens.prefix(4)))[.newAxis], cache: nil, probe: probe)
        eval(out)
        #expect(probe.residuals[0] == [1, 4, 64] && probe.routerTopK[1] == [1, 4, 2])

        for alias in FrontierSparseMoEConfiguration.supportedModelTypes {
            let json = FrontierSparseMoEModel.tinyConfigJSON.replacingOccurrences(of: "\"hy4\"", with: "\"\(alias)\"")
            let created = try await LLMTypeRegistry.shared.createModel(configuration: Data(json.utf8), modelType: alias)
            #expect(created is FrontierSparseMoEModel)
        }

        let dir = try FrontierTestHelpers.saveTinyDirectory(family: .frontierSparseMoE, prefix: "frontier-1297")
        let affineDir = FileManager.default.temporaryDirectory.appendingPathComponent("frontier-affine-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir); try? FileManager.default.removeItem(at: affineDir) }
        try await FrontierTestHelpers.assertStreamedMatchesResident(directory: dir)

        let req = ModelConversionRequest(source: dir.path, outputId: "local/hy4-q4", target: .affine(bits: 4, groupSize: 32), stream: false)
        let res = try await UniversalModelConverter.convertToDirectory(request: req, sourceURL: dir, outputURL: affineDir) { _ in }
        let detected = try UniversalSourceReader.detect(at: affineDir)
        #expect(res.shards >= 1 && detected.format == "affine:4:32")
    }

    @Test
    func tinyFamilyPromptCacheReuseKVRefusalAndCatalogAudit() async throws {
        for family in [TinyModel.Family.llama4, .kimiK2, .frontierSparseMoE, .deepseekV4, .gemma4Unified, .mhc] {
            let engine = try await TinyModel.engine(family, promptCacheBytes: 1 << 30)
            let first = try await engine.generate(request: greedy(Conversation.firstTurn, key: "ns"))
            let reused = try await engine.generate(request: greedy(Conversation.afterToolCall, key: "ns"))
            let full = try await engine.generate(request: greedy(Conversation.afterToolCall, key: nil))
            #expect(first.cachedPromptTokens == 0)
            #expect(reused.cachedPromptTokens == TinyModel.tokens(Conversation.firstTurn).count - 1)
            #expect(reused.generatedText == full.generatedText)
        }

        for type in KimiK2Model.supportedModelTypes + FrontierSparseMoEConfiguration.supportedModelTypes {
            #expect(throws: BasaltError.self) {
                try ModelCapabilities.refuseUnverifiedKVBits(.q4, modelType: type, path: type)
            }
            #expect(HFReadinessClassifier.knownGoTypes.contains(type))
        }
        for type in Llama4Configuration.supportedModelTypes {
            #expect(throws: Never.self) {
                try ModelCapabilities.refuseUnverifiedKVBits(.q4, modelType: type, path: type)
            }
            #expect(HFReadinessClassifier.knownGoTypes.contains(type))
        }

        #expect(ControlTokenFamily.detect(modelType: "deepseek_v4") == .deepseek)
        #expect(ControlTokenFamily.detect(modelType: "kimi_k2") == .deepseek)
        #expect(ControlTokenFamily.detect(modelType: "kimi_k3") == .deepseek)
        #expect(ControlTokenFamily.detect(modelType: "glm5") == .glm)
        #expect(ControlTokenFamily.detect(modelType: "llama4") == .llama)

        let capMap = ModelCapabilities.families.mapValues { Set($0.verified.map(\.rawValue)) }
        let report = ModelCapabilitiesAuditCore.audit(
            implementedModelTypes: ModelCapabilitiesRemediationTests.allCandidateModelTypes(),
            capabilitiesByType: capMap
        )
        #expect(report.passesAllInvariants)
    }
}
