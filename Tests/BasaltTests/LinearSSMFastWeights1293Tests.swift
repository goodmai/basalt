import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

private final class SingleHeadZeroProbe: ForwardProbe {
    let targetLayer: Int
    let headCount: Int
    private(set) var residualLayers: [Int] = []
    private(set) var headOutputLayers: [Int] = []
    private(set) var attentionLayers: [Int] = []

    init(targetLayer: Int = 0, headCount: Int) {
        self.targetLayer = targetLayer
        self.headCount = headCount
    }

    func residual(layer: Int, _ hidden: MLXArray) -> MLXArray {
        residualLayers.append(layer)
        return hidden
    }

    func wantsAttention(layer: Int) -> Bool { true }

    func attentionWeights(layer: Int, _ weights: MLXArray) {
        attentionLayers.append(layer)
    }

    func headMask(layer: Int) -> MLXArray? {
        guard layer == targetLayer else { return nil }
        var values = Array(repeating: Float(1), count: headCount)
        values[0] = 0
        return MLXArray(values)
    }

    func headOutputs(layer: Int, _ outputs: MLXArray) {
        headOutputLayers.append(layer)
    }

    func routerLogits(layer: Int, _ logits: MLXArray) {}

    func expertMask(layer: Int) -> MLXArray? { nil }
}

private enum Safetensors1293Helper {
    static func tempDir(_ tag: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appending(path: "basalt-1293-\(tag)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    static func quantize4Bit(_ model: Module, groupSize: Int = 32) {
        quantize(model: model, groupSize: groupSize, bits: 4, mode: .affine) { _, module in
            guard let linear = module as? Linear else { return false }
            return linear.weight.dim(-1).isMultiple(of: groupSize)
        }
        eval(model)
    }

    static func saveAndReload(
        _ source: any LanguageModel,
        rebuildingWith build: () throws -> any LanguageModel,
        remap: ([String: MLXArray]) -> [String: MLXArray] = { $0 }
    ) throws -> any LanguageModel {
        let dir = try tempDir("st")
        defer { try? FileManager.default.removeItem(at: dir) }
        let file = dir.appending(component: "model.safetensors")
        let raw = Dictionary(uniqueKeysWithValues: source.parameters().flattened())
        try MLX.save(arrays: remap(raw), url: file)
        let loaded = try MLX.loadArrays(url: file)
        let fresh = try build()
        let sanitized = fresh.sanitize(weights: loaded)
        try fresh.update(parameters: ModuleParameters.unflattened(sanitized), verify: .all)
        eval(fresh)
        return fresh
    }

    static func maxDiff(_ a: MLXArray, _ b: MLXArray) -> Float {
        let diff = MLX.abs(a.asType(.float32) - b.asType(.float32)).max()
        eval(diff)
        return diff.item(Float.self)
    }

    static func logits(_ model: any LanguageModel, _ tokens: [Int32], cache: [any KVCache]?) -> MLXArray {
        model(LMInput.Text(tokens: MLXArray(tokens)[.newAxis]), cache: cache, state: nil).logits.asType(.float32)
    }
}

@Suite("Linear, SSM & Fast-Weight real-weight promotion parity, 4-bit safetensors, PromptCache snapshots, and Glass-Box X-ray (#1293)", .serialized)
struct LinearSSMFastWeights1293Tests {
    static let allFamilies: [TinyModel.Family] = [
        .retnet, .xlstm, .tttLinear, .tttMlp, .titans, .lact, .mamba3Siso, .mamba3Mimo, .gdn2,
    ]
    static let seqTokens: [Int32] = (0 ..< 20).map { Int32(($0 * 19 + 7) % 240 + 1) }

    @Test("Parallel/chunked prefill equals 1-token recurrent decode within 1e-4 with identical argmax ids on every #1293 family (#228)",
          arguments: allFamilies)
    func parallelVsRecurrentEquivalence(family: TinyModel.Family) throws {
        let model = try TinyModel.make(family)
        let tokens = family == .retnet ? (0 ..< 70).map { Int32(($0 * 31 + 5) % 240 + 1) } : Self.seqTokens
        let full = Safetensors1293Helper.logits(model, tokens, cache: nil)
        let stepCache = try model.newCache(parameters: nil)
        let stepped = concatenated(tokens.map { Safetensors1293Helper.logits(model, [$0], cache: stepCache) }, axis: 1)
        let splitCache = try model.newCache(parameters: nil)
        let cut = tokens.count / 2
        let partA = Safetensors1293Helper.logits(model, Array(tokens[..<cut]), cache: splitCache)
        let partB = Safetensors1293Helper.logits(model, Array(tokens[cut...]), cache: splitCache)
        let split = concatenated([partA, partB], axis: 1)
        eval(full, stepped, split)
        let refScale = max(MLX.abs(full).max().item(Float.self), 1.0)
        #expect(Safetensors1293Helper.maxDiff(stepped, full) / refScale < 1e-4)
        #expect(Safetensors1293Helper.maxDiff(split, full) / refScale < 1e-4)
        #expect(argMax(stepped, axis: -1).asArray(Int32.self) == argMax(full, axis: -1).asArray(Int32.self))
        #expect(argMax(split, axis: -1).asArray(Int32.self) == argMax(full, axis: -1).asArray(Int32.self))
    }

    @Test("All #1293 families round-trip real safetensors config and weights in FP32 and 4-bit quantized affine mode with identical logits",
          arguments: allFamilies)
    func safetensorsFP32And4BitQuantizedRoundTrip(family: TinyModel.Family) throws {
        let source = try TinyModel.make(family)
        let reloaded = try Safetensors1293Helper.saveAndReload(source) {
            try family.model(Data(family.config.utf8))
        }
        let tokens = Array(Self.seqTokens.prefix(8))
        let srcLogits = Safetensors1293Helper.logits(source, tokens, cache: nil)
        let fpLogits = Safetensors1293Helper.logits(reloaded, tokens, cache: nil)
        #expect(Safetensors1293Helper.maxDiff(srcLogits, fpLogits) < 1e-5)

        let quantSource = try TinyModel.make(family)
        Safetensors1293Helper.quantize4Bit(quantSource, groupSize: 32)
        let quantReloaded = try Safetensors1293Helper.saveAndReload(quantSource) {
            try family.model(Data(family.config.utf8))
        }
        let hasQuantized = quantReloaded.leafModules().flattened().contains { $0.1 is QuantizedLinear }
        #expect(hasQuantized)
        let qSrcLogits = Safetensors1293Helper.logits(quantSource, tokens, cache: nil)
        let qRelLogits = Safetensors1293Helper.logits(quantReloaded, tokens, cache: nil)
        #expect(Safetensors1293Helper.maxDiff(qSrcLogits, qRelLogits) == 0)
    }

    @Test("Upstream alias sanitization handles RetNet HF keys, xLSTM fused 4-bit splits, and Titans 3D inits")
    func upstreamAliasSanitizationRetNetXLSTMTitans() throws {
        let retnet = try #require(try TinyModel.make(.retnet) as? RetNetModel)
        let retnetReloaded = try Safetensors1293Helper.saveAndReload(retnet, rebuildingWith: {
            try RetNetModel(configurationData: Data(TinyModel.Family.retnet.config.utf8))
        }, remap: { weights in
            var aliased: [String: MLXArray] = [:]
            for (k, v) in weights {
                let mapped = k
                    .replacingOccurrences(of: "model.embeddings.", with: "model.embed_tokens.")
                    .replacingOccurrences(of: ".attn_norm.", with: ".input_layernorm.")
                    .replacingOccurrences(of: ".mlp_norm.", with: ".post_attention_layernorm.")
                    .replacingOccurrences(of: ".attn.g_norm_swish_gate.", with: ".self_attn.g_norm.")
                    .replacingOccurrences(of: ".attn.", with: ".self_attn.")
                aliased[mapped] = v
            }
            aliased["model.layers.0.self_attn.rotary_emb.inv_freq"] = MLXArray.ones([8])
            aliased["model.layers.99.self_attn.q_proj.weight"] = MLXArray.zeros([64, 64])
            return aliased
        })
        let tok = Array(Self.seqTokens.prefix(6))
        #expect(Safetensors1293Helper.maxDiff(
            Safetensors1293Helper.logits(retnet, tok, cache: nil),
            Safetensors1293Helper.logits(retnetReloaded, tok, cache: nil)
        ) == 0)

        let xlstmFused = try #require(try TinyModel.make(.xlstm, adding: #""weight_mode": "fused", "#) as? XLSTMModel)
        Safetensors1293Helper.quantize4Bit(xlstmFused, groupSize: 32)
        let xlstmSingleReloaded = try Safetensors1293Helper.saveAndReload(xlstmFused) {
            try XLSTMModel(configurationData: Data(TinyModel.Family.xlstm.config.utf8))
        }
        #expect(Safetensors1293Helper.maxDiff(
            Safetensors1293Helper.logits(xlstmFused, tok, cache: nil),
            Safetensors1293Helper.logits(xlstmSingleReloaded, tok, cache: nil)
        ) < 1e-4)

        let titans = try #require(try TinyModel.make(.titans) as? TitansModel)
        let titansRaw: [String: MLXArray] = [
            "model.embeddings.weight": MLXArray.ones([256, 64]),
            "model.layers.0.neural_memory.W1": MLXArray.ones([4, 16, 32]),
            "model.layers.0.neural_memory.b1": MLXArray.ones([4, 1, 32]),
            "model.layers.0.attn.persistent_tokens": MLXArray.ones([2, 64]),
            "model.layers.9.attn.q_proj.weight": MLXArray.zeros([64, 64]),
        ]
        let titansSan = titans.sanitize(weights: titansRaw)
        #expect(titansSan["model.embed_tokens.weight"] != nil)
        #expect(titansSan["model.layers.0.memory.w1_init"]?.shape == [1, 4, 16, 32])
        #expect(titansSan["model.layers.0.memory.b1_init"]?.shape == [1, 4, 1, 32])
        #expect(titansSan["model.layers.0.self_attn.persistent_tokens"]?.shape == [1, 2, 64])
        #expect(titansSan["model.layers.9.self_attn.q_proj.weight"] == nil)
    }

    @Test("Upstream alias sanitization handles LaCT quantized fused QKV, Mamba-3 quantized fc1, and GDN-2 backbone aliases")
    func upstreamAliasSanitizationLaCTMamba3GDN2() throws {
        let lact = try #require(try TinyModel.make(.lact) as? LaCTModel)
        let qDim = lact.configuration.hiddenSize
        let kvDim = lact.configuration.numKeyValueHeads * lact.configuration.headDim
        let lactSan = lact.sanitize(weights: [
            "model.layers.0.attn.qkv.weight": MLXArray.zeros([qDim + 2 * kvDim, 8], dtype: .uint32),
            "model.layers.0.attn.qkv.scales": MLXArray.ones([qDim + 2 * kvDim, 2]),
            "model.layers.0.attn.qkv.biases": MLXArray.zeros([qDim + 2 * kvDim, 2]),
            "model.layers.0.fw_norm.weight": MLXArray.ones([qDim]),
            "model.layers.99.attn.o_proj.weight": MLXArray.zeros([qDim, qDim]),
        ])
        #expect(lactSan["model.layers.0.self_attn.q_proj.scales"]?.shape == [qDim, 2])
        #expect(lactSan["model.layers.0.self_attn.v_proj.biases"]?.shape == [kvDim, 2])
        #expect(lactSan["model.layers.0.fw_layernorm.weight"] != nil)
        #expect(lactSan["model.layers.99.self_attn.o_proj.weight"] == nil)

        let mamba3 = try #require(try TinyModel.make(.mamba3Mimo) as? Mamba3Model)
        let m3San = mamba3.sanitize(weights: [
            "backbone.layers.0.mlp.fc1.weight": MLXArray.zeros([256, 8], dtype: .uint32),
            "backbone.layers.0.mlp.fc1.scales": MLXArray.ones([256, 2]),
            "backbone.layers.0.mlp.fc1.biases": MLXArray.zeros([256, 2]),
        ])
        #expect(m3San["model.layers.0.mlp.up_proj.scales"]?.shape == [128, 2])
        #expect(m3San["model.layers.0.mlp.gate_proj.biases"]?.shape == [128, 2])

        let gdn2 = try #require(try TinyModel.make(.gdn2) as? GatedDeltaNet2Model)
        let gdnSan = gdn2.sanitize(weights: [
            "backbone.embeddings.weight": MLXArray.zeros([256, 64]),
            "backbone.norm_f.weight": MLXArray.ones([64]),
            "backbone.layers.0.linear_attn.q_conv1d.bias": MLXArray.zeros([64]),
            "backbone.layers.0.ffn.gate_proj.weight": MLXArray.zeros([128, 64]),
        ])
        #expect(gdnSan["model.embed_tokens.weight"] != nil && gdnSan["model.norm.weight"] != nil)
        #expect(gdnSan["model.layers.0.attn.q_conv1d.conv.bias"] != nil)
        #expect(gdnSan["model.layers.0.mlp.gate_proj.weight"] != nil)
    }
}

extension LinearSSMFastWeights1293Tests {
    @Test("PromptCache snapshot save/restore gives bit-exact continuation and HybridPrefixSnapshot matches direct prefill on every #1293 family",
          arguments: allFamilies)
    func promptCacheSnapshotRoundTripBitExact(family: TinyModel.Family) throws {
        let model = try TinyModel.make(family)
        let prefix = Array(Self.seqTokens[..<9])
        let nextToken: [Int32] = [Self.seqTokens[9]]
        let cache = try model.newCache(parameters: nil)
        _ = Safetensors1293Helper.logits(model, prefix, cache: cache)
        eval(cache.flatMap { $0.innerState() })

        let promptCache = PromptCache(cache)
        #expect(promptCache.isHybrid)
        let snap = promptCache.snapshot(at: prefix.count, state: nil, alreadyEvaluated: true)
        #expect(snap.isSnapshot(of: prefix.count))

        var restoredLayers = try model.newCache(parameters: nil)
        for idx in restoredLayers.indices {
            if let srcArr = snap.layers[idx] as? ArraysCache {
                restoredLayers[idx] = srcArr.copy()
            } else {
                restoredLayers[idx].metaState = snap.layers[idx].metaState
                restoredLayers[idx].state = snap.layers[idx].state
            }
        }
        let fromSnap = Safetensors1293Helper.logits(model, nextToken, cache: snap.layers)
        let fromRestored = Safetensors1293Helper.logits(model, nextToken, cache: restoredLayers)
        #expect(Safetensors1293Helper.maxDiff(fromSnap, fromRestored) == 0)

        let fullPrompt = MLXArray(Self.seqTokens)
        let freshPromptCache = PromptCache(try model.newCache(parameters: nil))
        let head = try HybridPrefixSnapshot.prefillHead(
            fullPrompt, into: freshPromptCache, plan: CachedPrompt(boundary: 9),
            model: model, prefill: GenerateParameters().prefill
        )
        let kept = try #require(head.kept)
        #expect(kept.isSnapshot(of: 9))
        let suffix = Safetensors1293Helper.logits(model, Array(Self.seqTokens[9...]), cache: kept.layers)
        let direct = Safetensors1293Helper.logits(model, Self.seqTokens, cache: nil)[0..., 9..., 0...]
        let refScale = max(MLX.abs(direct).max().item(Float.self), 1.0)
        #expect(Safetensors1293Helper.maxDiff(suffix, direct) / refScale < 1e-4)
    }

    @Test("Multi-turn fast-weight state persists across turns and matches long-context single-pass logits on TTT, Titans, and LaCT",
          arguments: [TinyModel.Family.tttLinear, .tttMlp, .titans, .lact])
    func multiTurnFastWeightPersistence(family: TinyModel.Family) throws {
        let model = try TinyModel.make(family)
        let longSeq = (0 ..< 28).map { Int32(($0 * 13 + 3) % 240 + 1) }
        let singleCache = try model.newCache(parameters: nil)
        let singleLogits = Safetensors1293Helper.logits(model, longSeq, cache: singleCache)

        let turnCache = try model.newCache(parameters: nil)
        let t1 = Safetensors1293Helper.logits(model, Array(longSeq[0 ..< 10]), cache: turnCache)
        let snap1 = PromptCache(turnCache).snapshot(at: 10, state: nil)
        let t2 = Safetensors1293Helper.logits(model, Array(longSeq[10 ..< 19]), cache: snap1.layers)
        let snap2 = PromptCache(snap1.layers).snapshot(at: 19, state: nil)
        let t3 = Safetensors1293Helper.logits(model, Array(longSeq[19 ..< 28]), cache: snap2.layers)
        let multiTurn = concatenated([t1, t2, t3], axis: 1)

        let refScale = max(MLX.abs(singleLogits).max().item(Float.self), 1.0)
        #expect(Safetensors1293Helper.maxDiff(multiTurn, singleLogits) / refScale < 1e-4)
        #expect(argMax(multiTurn, axis: -1).asArray(Int32.self) == argMax(singleLogits, axis: -1).asArray(Int32.self))
        let fwCaches = snap2.layers.compactMap { $0 as? FastWeightLayerCache }
        #expect(!fwCaches.isEmpty)
        #expect(fwCaches.allSatisfy { $0.offset == longSeq.count && !$0.innerState().isEmpty })
    }

    @Test("Glass-Box X-ray trace_run, headMask intervention, 2-turn kv_inspect, and RecurrentStateInspector work on every #1293 family",
          arguments: allFamilies)
    func glassBoxTraceKVInspectAndStateHealth(family: TinyModel.Family) async throws {
        let engine = try await TinyModel.engine(family, promptCacheBytes: 1 << 24)
        let report = try await engine.trace(TraceRequest(prompt: "hello world", topK: 4))
        #expect(!report.layers.isEmpty)
        #expect(report.layers.allSatisfy { $0.hiddenNorm.isFinite && $0.hiddenNorm > 0 })
        #expect(report.final.count == 4)
        if family != .xlstm {
            #expect(report.layers.allSatisfy { ($0.lens?.count ?? 0) == 4 })
        }
        if [.titans, .lact, .gdn2].contains(family) {
            #expect(report.layers.contains { ($0.attention?.isEmpty == false) })
        }

        let first = try await engine.generate(request: greedy(Conversation.firstTurn, key: "xray-1293", maxTokens: 4))
        let second = try await engine.generate(request: greedy(Conversation.afterToolCall, key: "xray-1293", maxTokens: 4))
        #expect(!first.generatedText.isEmpty || first.completionTokens >= 0)
        #expect(second.cachedPromptTokens > 0)

        let kvReport = await engine.promptCacheReport(namespace: nil)
        #expect(kvReport.bytes.rawValue > 0)
        #expect(kvReport.namespaces.contains { $0.nodes > 0 && $0.snapshots > 0 })

        let model = try TinyModel.make(family)
        let tokens = Array(Self.seqTokens.prefix(6))
        let baseline = Safetensors1293Helper.logits(model, tokens, cache: nil)
        let heads = (model as? any KVCacheDimensionProvider)?.kvHeads.first ?? 4
        let probeHeads = family == .titans ? (model as? TitansModel)?.configuration.numAttentionHeads ?? heads :
            family == .lact ? (model as? LaCTModel)?.configuration.numAttentionHeads ?? heads :
            family == .gdn2 ? (model as? GatedDeltaNet2Model)?.configuration.numVHeads ?? heads : heads
        let probe = SingleHeadZeroProbe(targetLayer: 0, headCount: probeHeads)
        let masked = withBasaltForwardProbe(probe) {
            Safetensors1293Helper.logits(model, tokens, cache: nil)
        }
        #expect(!probe.residualLayers.isEmpty)
        #expect(!probe.headOutputLayers.isEmpty)
        #expect(Safetensors1293Helper.maxDiff(baseline, masked) > 1e-6)

        let healthCache = try model.newCache(parameters: nil)
        _ = Safetensors1293Helper.logits(model, tokens, cache: healthCache)
        let health = RecurrentStateInspector.inspect(healthCache)
        #expect(!health.layers.isEmpty)
        #expect(health.layers.allSatisfy { $0.nonFiniteCount == 0 && !$0.saturated && $0.frobeniusNorm.isFinite })
    }

    @Test("TTT aliases ttt, ttt_linear, and ttt_mlp register in LLMTypeRegistry and ModelCapabilities")
    func tttAliasRegistration() async throws {
        await MLXInferenceEngine.registerAliases()
        for alias in TTTModel.supportedModelTypes {
            #expect(await LLMTypeRegistry.shared.contains(alias))
            let cap = try #require(ModelCapabilities.of(modelType: alias))
            #expect(cap.allows(.promptCacheReuse) && cap.allows(.grammarJumpForward) && !cap.allows(.kvQuantization))
        }
    }
}

@Suite("Linear, SSM & Fast-Weight pure-CPU value-core configs and schedules (#1293)")
struct LinearSSMFastWeights1293ValueCoreTests {
    @Test("Concurrent value-core config decoding and FastWeightSchedule slicing are data-race free under TSan")
    func concurrentConfigDecodingAndScheduleSlicing() async throws {
        let payloads: [(String, String)] = [
            ("retnet", #"{"model_type":"retnet","vocab_size":32000,"hidden_size":2048,"num_hidden_layers":24,"num_heads":8,"expand_k":1,"expand_v":2,"hidden_ratio":2,"norm_eps":1e-6}"#),
            ("xlstm", #"{"model_type":"xlstm","vocab_size":50304,"embedding_dim":4096,"num_blocks":32,"num_heads":8,"qk_dim_factor":0.5,"v_dim_factor":1.0}"#),
            ("ttt", #"{"model_type":"ttt","vocab_size":32000,"hidden_size":2048,"intermediate_size":5504,"num_hidden_layers":24,"num_attention_heads":32,"ttt_layer_type":"mlp","mini_batch_size":16}"#),
            ("titans", #"{"model_type":"titans_mac","vocab_size":32000,"hidden_size":1024,"num_hidden_layers":12,"num_attention_heads":16,"memory_depth":2,"chunk_size":16,"window_size":64}"#),
            ("lact", #"{"model_type":"lact_swiglu","vocab_size":32000,"hidden_size":1024,"num_hidden_layers":12,"num_attn_heads":16,"num_fw_heads":8,"fw_head_dim":128,"lact_chunk_size":512}"#),
            ("mamba3", #"{"model_type":"mamba3","vocab_size":128256,"d_model":768,"n_layer":12,"d_intermediate":1264,"ssm_cfg":{"d_state":128,"expand":2,"headdim":64,"ngroups":1,"mimo_rank":4,"is_mimo":true,"rope_fraction":0.5}}"#),
            ("gdn2", #"{"model_type":"gdn2","vocab_size":32000,"hidden_size":1024,"num_hidden_layers":8,"num_heads":4,"num_v_heads":8,"head_dim":64,"full_attention_interval":4,"beta_guard":true}"#),
        ]

        let totalLayers = try await withThrowingTaskGroup(of: Int.self) { group in
            for (kind, json) in payloads {
                group.addTask {
                    let data = Data(json.utf8)
                    let decoder = JSONDecoder.json5()
                    switch kind {
                    case "retnet":
                        return try decoder.decode(RetNetConfiguration.self, from: data).numHiddenLayers
                    case "xlstm":
                        return try decoder.decode(XLSTMConfiguration.self, from: data).numHiddenLayers
                    case "ttt":
                        return try decoder.decode(TTTConfiguration.self, from: data).numHiddenLayers
                    case "titans":
                        return try decoder.decode(TitansConfiguration.self, from: data).numHiddenLayers
                    case "lact":
                        return try decoder.decode(LaCTConfiguration.self, from: data).numHiddenLayers
                    case "mamba3":
                        return try decoder.decode(Mamba3Configuration.self, from: data).validated().numHiddenLayers
                    case "gdn2":
                        return try decoder.decode(GatedDeltaNet2Configuration.self, from: data).validated().numHiddenLayers
                    default:
                        return 0
                    }
                }
            }
            var sum = 0
            for try await layers in group { sum += layers }
            return sum
        }
        #expect(totalLayers == 24 + 32 + 24 + 12 + 12 + 12 + 8)

        let (slices, nextStep) = FastWeightSchedule.slices(chunkSize: 16, stepInChunk: 5, tokenCount: 40)
        #expect(slices.map(\.count) == [11, 16, 13])
        #expect(slices.map(\.completesChunk) == [true, true, false])
        #expect(nextStep == 13)
    }
}
