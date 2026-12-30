import ArgumentParser
import Foundation
import Hummingbird
import HummingbirdTesting
import MLX
import MLXLMCommon
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

private enum W50LastKVTestSupport {
    static func makeContainer(
        model: any LanguageModel,
        id: String = "tiny-lastkv"
    ) -> ModelContainer {
        ModelContainer(context: ModelContext(
            configuration: ModelConfiguration(id: id),
            model: model,
            processor: ByteInputProcessor(),
            tokenizer: ByteTokenizer()
        ))
    }

    static func attachLastKV(
        model: LastKVModel,
        configuration: EngineConfiguration,
        telemetry: TelemetryTracker
    ) async throws -> MLXInferenceEngine {
        try LastKVRetentionCacheFactory.configureLoadedModel(model, options: configuration.lastKVRetention)
        let engine = MLXInferenceEngine(configuration, telemetry: telemetry)
        let container = makeContainer(model: model)
        let capabilities = ModelCapabilities.of(modelType: LastKVModel.modelType) ?? .conservative
        await engine.record(.loadStarted(path: "tiny-lastkv"))
        var facts = ModelFacts()
        facts.description = "tiny-lastkv"
        facts.capabilities = capabilities
        let attached = await engine.attach(
            container,
            facts: facts,
            epoch: engine.modelEpoch
        )
        #expect(attached)
        return engine
    }

    static func makeQuantizableLastKVModel(headDim: Int = 64, chunkSize: Int = 4) throws -> LastKVModel {
        let hidden = 2 * headDim
        let raw: [String: Any] = [
            "model_type": LastKVConfiguration.modelType,
            "architectures": [LastKVConfiguration.architecture],
            "akv254_kv_mode": "reusekv",
            "hidden_size": hidden,
            "intermediate_size": hidden,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": headDim,
            "num_hidden_layers": 2,
            "max_position_embeddings": 1024,
            "chunk_size": chunkSize,
            "v_gap": 95,
            "vocab_size": 256,
            "rms_norm_eps": 1e-5,
            "use_qk_norm": true,
            "use_nope": false,
            "deep_kv_rescale": true,
            "deep_rescale_mode": "v",
            "deep_scale_frozen": false,
            "rope_theta": 500000,
            "deep_v_scale_init": [[0.75], [1.15]],
        ]
        let model = try LastKVModel(configurationData: try JSONSerialization.data(withJSONObject: raw))
        model.train(false)
        eval(model)
        return model
    }

    static func greedyRequest(
        prompt: String,
        messages: [ChatMessageInput]? = nil,
        maxTokens: Int = 4,
        cacheKey: String? = nil
    ) -> GenerationRequest {
        var req = GenerationRequest(
            prompt: prompt,
            maxTokens: maxTokens,
            temperature: 0,
            topP: 1,
            messages: messages
        )
        req.cacheKey = cacheKey
        return req
    }
}

@Suite("W50LastKVEndToEndTests", .serialized)
struct W50LastKVEndToEndTests {
    @Test("ServeCommand parses LastKV retention and deep KV quantization flags and rejects invalid combinations")
    func cliParsingAndConflictMatrix() async throws {
        let retentionCmd = try ServeCommand.parse([
            "--lastkv-retention-budget", "12",
            "--lastkv-sink-tokens", "2",
            "--lastkv-recent-window", "4",
            "--lastkv-observation-window", "2",
        ])
        #expect(throws: Never.self) { try retentionCmd.validate() }
        let retentionEngine = try retentionCmd.makeEngine()
        let retentionCfg = await retentionEngine.configuration
        #expect(retentionCfg.lastKVRetention == LastKVRetentionRuntimeOptions(
            budget: 12, sinkTokens: 2, recentWindow: 4, observationWindow: 2
        ))
        #expect(!retentionCfg.allowsAutoSpeculative)

        let kv4Cmd = try ServeCommand.parse(["--kv-bits", "4"])
        #expect(throws: Never.self) { try kv4Cmd.validate() }
        let kv4Engine = try kv4Cmd.makeEngine()
        let kv4Cfg = await kv4Engine.configuration
        #expect(kv4Cfg.kvPrecision == .q4 && !kv4Cfg.lastKVRetention.isEnabled)

        let kv8Cmd = try ServeCommand.parse(["--kv-bits", "8"])
        #expect(throws: Never.self) { try kv8Cmd.validate() }
        let kv8Engine = try kv8Cmd.makeEngine()
        let kv8Cfg = await kv8Engine.configuration
        #expect(kv8Cfg.kvPrecision == .q8 && !kv8Cfg.lastKVRetention.isEnabled)

        for invalid in [
            ["--lastkv-retention-budget", "12", "--kv-bits", "4"],
            ["--lastkv-retention-budget", "12", "--kv-bits", "auto"],
            ["--lastkv-retention-budget", "12", "--kv-zones"],
            ["--lastkv-retention-budget", "12", "--experimental-paged-kv"],
            ["--lastkv-retention-budget", "12", "--experimental-ring-attention", "2"],
            ["--lastkv-retention-budget", "6", "--lastkv-sink-tokens", "4", "--lastkv-recent-window", "4"],
            ["--lastkv-recent-window", "4"],
        ] {
            #expect(throws: (any Error).self) {
                let parsed = try ServeCommand.parse(invalid)
                try parsed.validate()
            }
        }
    }

    @Test("ModelCapabilities and LastKVModel admit 4/8-bit affine deep KV and fail closed on unsupported KV schemes")
    func deepQuantCapabilityAdmissionAndFailClosedRejection() throws {
        let caps = try #require(ModelCapabilities.of(modelType: LastKVModel.modelType))
        #expect(caps.allows(.promptCacheReuse))
        #expect(caps.allows(.kvQuantization))
        #expect(caps.kvBits(.q4) == 4 && caps.kvBits(.q8) == 8)

        for allowed in [KVPrecision?.none, .q4, .q8] {
            #expect(throws: Never.self) {
                try ModelCapabilities.refuseUnverifiedKVBits(allowed, modelType: LastKVModel.modelType, path: "lastkv")
            }
        }
        let unsupported: [KVPrecision] = [
            KVPrecision(bits: 2), KVPrecision(bits: 3), KVPrecision(bits: 5), KVPrecision(bits: 6),
            .k8v4, .turbo4, .kvarn, .kivi2, .fp8E4M3, .gaugeRoPE, .k2v1, .polar4,
        ]
        for rejected in unsupported {
            #expect(throws: BasaltError.self) {
                try ModelCapabilities.refuseUnverifiedKVBits(rejected, modelType: LastKVModel.modelType, path: "lastkv")
            }
        }

        let quantModel = try W50LastKVTestSupport.makeQuantizableLastKVModel(headDim: 64)
        let q4Seq = try #require(try quantModel.sequenceCache(try quantModel.newCache(parameters: GenerateParameters(kvBits: 4))))
        let q8Seq = try #require(try quantModel.sequenceCache(try quantModel.newCache(parameters: GenerateParameters(kvBits: 8))))
        #expect(q4Seq.deepQuantSpec == (try LastKVDeepQuantSpec(bits: 4, groupSize: 64)))
        #expect(q8Seq.deepQuantSpec == (try LastKVDeepQuantSpec(bits: 8, groupSize: 64)))
        #expect(throws: BasaltError.self) { _ = try quantModel.newCache(parameters: GenerateParameters(kvBits: 3)) }
        #expect(throws: BasaltError.self) { _ = try quantModel.newCache(parameters: GenerateParameters(kvScheme: "turbo4")) }
    }
}

extension W50LastKVEndToEndTests {
    @Test("Stock LastKV multi-turn continuation reuses prompt cache and reports lastkv state health")
    func stockLastKVMultiTurnContinuationAndTelemetry() async throws {
        let model = try TinyModel.make(.lastKV, useLlama3Scaling: true, seed: 501788)
        model.train(false)
        let tracker = TelemetryTracker()
        var cfg = EngineConfiguration.standard
        cfg.promptCacheBytes = 1 << 24
        let engine = try await W50LastKVTestSupport.attachLastKV(model: model, configuration: cfg, telemetry: tracker)
        let orchestrator = ModelOrchestratorActor(engine: engine, telemetry: tracker)
        defer { await engine.unload() }

        let kernel = LastKVChunkBlendMetalKernel.qkNormKernelName
        let before = NativeKernelStatusRegistry.shared.snapshot().kernels.first { $0.name == kernel }
        let useMetal = Device.defaultDevice() == .gpu
        let turn1Messages = [ChatMessageInput(role: .user, text: "abcdefghijkl")]
        let turn1 = try await orchestrator.generate(
            request: W50LastKVTestSupport.greedyRequest(prompt: "", messages: turn1Messages, maxTokens: 3, cacheKey: "w50-lastkv")
        )
        #expect(turn1.completionTokens == 3 && turn1.cachedPromptTokens == 0)

        let turn2Messages = turn1Messages + [
            ChatMessageInput(role: .assistant, text: turn1.generatedText),
            ChatMessageInput(role: .user, text: "mnopqr"),
        ]
        let turn2 = try await orchestrator.generate(
            request: W50LastKVTestSupport.greedyRequest(prompt: "", messages: turn2Messages, maxTokens: 3, cacheKey: "w50-lastkv")
        )
        let coldTurn2 = try await orchestrator.generate(
            request: W50LastKVTestSupport.greedyRequest(prompt: "", messages: turn2Messages, maxTokens: 3, cacheKey: nil)
        )
        #expect(turn2.cachedPromptTokens > 0 && turn2.generatedText == coldTurn2.generatedText)

        let expectedLayers = model.config.numHiddenLayers
        let app = Application(router: RESTServer(orchestrator: orchestrator, config: try ServerConfig(modelPath: "tiny-lastkv")).makeRouter())
        try await app.test(.router) { client in
            try await client.execute(uri: "/api/v1/stats", method: .get) { res in
                #expect(res.status == .ok)
                let stats = try JSONDecoder().decode(ServerTelemetrySnapshot.self, from: Data(res.body.readableBytesView))
                let health = try #require(stats.stateHealth)
                #expect(health.layers.count == expectedLayers)
                #expect(health.layers.allSatisfy { $0.cacheKind == "lastkv" && $0.nonFiniteCount == 0 })
                #expect(stats.lastKVRetention == nil)
                let current = try #require(stats.nativeKernelStatus?.kernels.first { $0.name == kernel })
                if useMetal {
                    #expect(current.hitCount > (before?.hitCount ?? 0))
                } else {
                    #expect(current.fallbackCount > (before?.fallbackCount ?? 0))
                    #expect(current.lastError == "cpu_device")
                }
            }
            try await client.execute(uri: "/v1/telemetry/frontier", method: .get) { res in
                #expect(res.status == .ok)
                let frontier = try JSONDecoder().decode(FrontierTelemetryResponse.self, from: Data(res.body.readableBytesView))
                #expect(frontier.loaded && frontier.lastKVRetention == nil)
                #expect(frontier.stateHealth?.layers.allSatisfy { $0.cacheKind == "lastkv" } == true)
            }
        }
    }

    @Test("PromptCacheDiskStore skips unpersistable LastKV stock and retention caches and GenerationPlan disables namespaces under retention")
    func diskPersistenceGuardAndRetentionNamespaceDisabling() throws {
        let model = try TinyModel.make(.lastKV, useLlama3Scaling: true, seed: 501787)
        let diskDir = FileManager.default.temporaryDirectory.appending(component: "w50-lastkv-disk-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: diskDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: diskDir) }
        var diskStore = PromptCacheDiskStore(directory: diskDir, byteQuota: 16 << 20, retentionDays: 7)

        let stockAdapters = try model.newCache(parameters: nil)
        #expect(diskStore.store(fingerprint: "fp", model: "lastkv", namespace: "ns", tokens: [1, 2, 3, 4], cache: PromptCache(stockAdapters)) == nil)
        let retentionCaches = try LastKVRetentionCacheFactory.makeCaches(
            for: model, options: LastKVRetentionRuntimeOptions(budget: 10, sinkTokens: 2, recentWindow: 4, observationWindow: 2)
        )
        #expect(diskStore.store(fingerprint: "fp", model: "lastkv", namespace: "ns", tokens: [1, 2, 3, 4], cache: PromptCache(retentionCaches)) == nil)

        var planSettings = GenerationPlan.Settings()
        planSettings.usesLastKVRetention = true
        let sampleReq = W50LastKVTestSupport.greedyRequest(prompt: "hello", cacheKey: "ns")
        #expect(GenerationPlan.cacheNamespace(sampleReq, planSettings, cacheEnabled: true, media: .text, sameEpoch: true) == nil)
        #expect(GenerationPlan.baseCacheNamespace(sampleReq, planSettings, cacheEnabled: true, media: .text, sameEpoch: true) == nil)
    }

    @Test("LastKV selective retention wires end-to-end through MLXInferenceEngine, /api/v1/stats, /v1/telemetry/frontier, and OpenMetrics across multi-turn requests")
    func selectiveRetentionEndToEndTelemetryAndMultiTurn() async throws {
        let model = try TinyModel.make(.lastKV, useLlama3Scaling: true, seed: 501789)
        model.train(false)
        let tracker = TelemetryTracker()
        var cfg = EngineConfiguration.standard
        cfg.promptCacheBytes = 1 << 24
        cfg.lastKVRetention = LastKVRetentionRuntimeOptions(budget: 10, sinkTokens: 2, recentWindow: 4, observationWindow: 2)
        let engine = try await W50LastKVTestSupport.attachLastKV(model: model, configuration: cfg, telemetry: tracker)
        let orchestrator = ModelOrchestratorActor(engine: engine, telemetry: tracker)
        defer { await engine.unload() }

        let turn1Messages = [ChatMessageInput(role: .user, text: "0123456789abcd")]
        let turn1 = try await orchestrator.generate(
            request: W50LastKVTestSupport.greedyRequest(prompt: "", messages: turn1Messages, maxTokens: 4, cacheKey: "w50-ret")
        )
        #expect(turn1.completionTokens == 4 && turn1.cachedPromptTokens == 0)

        let turn2Messages = turn1Messages + [
            ChatMessageInput(role: .assistant, text: turn1.generatedText),
            ChatMessageInput(role: .user, text: "efghij"),
        ]
        let turn2 = try await orchestrator.generate(
            request: W50LastKVTestSupport.greedyRequest(prompt: "", messages: turn2Messages, maxTokens: 4, cacheKey: "w50-ret")
        )
        #expect(turn2.completionTokens == 4 && turn2.cachedPromptTokens == 0)

        let app = Application(router: RESTServer(orchestrator: orchestrator, config: try ServerConfig(modelPath: "tiny-lastkv")).makeRouter())
        try await app.test(.router) { client in
            var statsRetention: LastKVRetentionTelemetry?
            try await client.execute(uri: "/api/v1/stats", method: .get) { res in
                #expect(res.status == .ok)
                let stats = try JSONDecoder().decode(ServerTelemetrySnapshot.self, from: Data(res.body.readableBytesView))
                let ret = try #require(stats.lastKVRetention)
                #expect(ret.isActive && ret.requestsObserved == 2 && ret.maxBudget == 10 && ret.lastResidentTokens == 10)
                #expect(ret.totalCompactions >= 2 && ret.totalEvictedTokens > ret.lastEvictedTokens)
                #expect(ret.lastLogicalTokens == ret.lastResidentTokens + ret.lastEvictedTokens)
                statsRetention = ret
                let metrics = TelemetryExport.openMetrics(stats)
                #expect(metrics.contains("basalt_lastkv_retention_requests_total 2"))
                #expect(metrics.contains("basalt_lastkv_retention_max_budget_tokens 10"))
            }
            try await client.execute(uri: "/v1/telemetry/frontier", method: .get) { res in
                #expect(res.status == .ok)
                let frontier = try JSONDecoder().decode(FrontierTelemetryResponse.self, from: Data(res.body.readableBytesView))
                #expect(frontier.loaded && frontier.lastKVRetention == statsRetention)
            }
        }
    }
}

extension W50LastKVEndToEndTests {
    @Test("Quantized --kv-bits 4 deep KV bank runs end-to-end through MLXInferenceEngine with finite logits")
    func quantizedDeepBankRunsThroughEngine() async throws {
        let model = try W50LastKVTestSupport.makeQuantizableLastKVModel(headDim: 64, chunkSize: 4)
        let tracker = TelemetryTracker()
        var cfg = EngineConfiguration.standard
        cfg.kvPrecision = .q4
        let engine = try await W50LastKVTestSupport.attachLastKV(model: model, configuration: cfg, telemetry: tracker)
        let orchestrator = ModelOrchestratorActor(engine: engine, telemetry: tracker)
        defer { await engine.unload() }

        let response = try await orchestrator.generate(
            request: W50LastKVTestSupport.greedyRequest(prompt: "abcdefghijklm", maxTokens: 4)
        )
        #expect(response.completionTokens == 4)
        let snap = await orchestrator.telemetrySnapshot()
        let health = try #require(snap.stateHealth)
        #expect(health.layers.allSatisfy { $0.cacheKind == "lastkv" && $0.nonFiniteCount == 0 && !$0.saturated })
    }

    @Test(
        "MLXInferenceEngine.load refuses --lastkv-retention-budget fail-closed on unsupported architectures",
        arguments: ["gemma4", "gemma4_text", "gemma4_unified", "qwen3_5", "qwen3_5_moe", "lfm2", "qwen3", "llama"]
    )
    func engineLoadRefusesUnsupportedArchitectures(modelType: String) async throws {
        let dir = FileManager.default.temporaryDirectory
            .appending(component: "w50-lastkv-refuse-\(modelType)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        try Data("{\"model_type\":\"\(modelType)\"}".utf8).write(to: dir.appending(component: "config.json"))

        var cfg = EngineConfiguration.standard
        cfg.lastKVRetention = LastKVRetentionRuntimeOptions(budget: 16, sinkTokens: 4, recentWindow: 8, observationWindow: 1)
        let engine = MLXInferenceEngine(cfg)
        await #expect(throws: BasaltError.self) {
            try await engine.load(modelPath: dir.path)
        }
        #expect(await engine.isLoaded == false)
    }

    @Test("LastKVRetentionCacheFactory rejects live hybrid, SWA, and standard TinyModel instances fail-closed")
    func retentionConfigurationRejectsLiveUnsupportedTinyModels() throws {
        let active = LastKVRetentionRuntimeOptions(budget: 16, sinkTokens: 2, recentWindow: 4, observationWindow: 1)
        for family in [TinyModel.Family.gemma4, .qwen35, .lfm2, .qwen3Small] {
            let unsupported = try TinyModel.make(family)
            #expect(throws: BasaltError.self) {
                try LastKVRetentionCacheFactory.configureLoadedModel(unsupported, options: active)
            }
        }
        #expect(throws: BasaltError.self) {
            try LastKVRetentionCacheFactory.validateModelType(nil, options: active)
        }
    }

    @Test("Selective retention multi-turn decode enforces maxBudget, sink/recent retention, and monotonic RoPE offsets")
    func selectiveRetentionBudgetInvariantsAcrossMultiTurnDecode() throws {
        let model = try TinyModel.make(.lastKV, useLlama3Scaling: true, seed: 501790)
        model.train(false)
        let options = LastKVRetentionRuntimeOptions(budget: 10, sinkTokens: 2, recentWindow: 4, observationWindow: 2)
        let caches = try LastKVRetentionCacheFactory.makeCaches(for: model, options: options)
        let typed = caches.compactMap { $0 as? LastKVSelectiveRetentionCache }
        try #require(typed.count == model.config.numHiddenLayers)

        let turn1Prompt = MLXArray((0 ..< 8).map { Int32(2 + ($0 * 7) % 240) }, [1, 8])
        var logits = try LastKVRetentionCacheFactory.forward(model: model, inputIds: turn1Prompt, caches: caches)
        eval(logits)
        var seen = 8
        for _ in 0 ..< 4 {
            let tok = argMax(logits[0, -1], axis: -1).item(Int.self)
            logits = try LastKVRetentionCacheFactory.forward(model: model, inputIds: MLXArray([Int32(tok)], [1, 1]), caches: caches)
            eval(logits)
            seen += 1
        }
        let turn2Followup = MLXArray((0 ..< 6).map { Int32(5 + ($0 * 11) % 240) }, [1, 6])
        logits = try LastKVRetentionCacheFactory.forward(model: model, inputIds: turn2Followup, caches: caches)
        eval(logits)
        seen += 6
        for _ in 0 ..< 3 {
            let tok = argMax(logits[0, -1], axis: -1).item(Int.self)
            logits = try LastKVRetentionCacheFactory.forward(model: model, inputIds: MLXArray([Int32(tok)], [1, 1]), caches: caches)
            eval(logits)
            seen += 1
        }

        let snap = LastKVRetentionCacheFactory.telemetry(for: caches)
        #expect(snap.isActive && snap.maxBudget == 10 && snap.residentTokens == 10)
        #expect(snap.evictedTokens == seen - 10 && snap.logicalTokens == seen && snap.compactionCount > 0)
        for layer in typed {
            #expect(layer.offset == seen && layer.storedCount == 10 && !layer.isTrimmable)
            #expect(Array(layer.retainedPositions.prefix(2)) == [0, 1])
            #expect(Array(layer.retainedPositions.suffix(4)) == Array((seen - 4) ..< seen))
            #expect(zip(layer.retainedPositions, layer.retainedPositions.dropFirst()).allSatisfy { $0 < $1 })
        }
    }
}
