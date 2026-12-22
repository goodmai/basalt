import Foundation
import Testing
import MLX
import MLXLMCommon
import MLXNN
@testable import BasaltCore
@testable import BasaltInference

@Suite("Per-request LoRA adapters on real models: exactness across switches, switch latency, decode speed, resident memory (#179)", .serialized, TrainingScratch())
struct AdapterServingRealModelTests {
    static let environment = ProcessInfo.processInfo.environment
    static var modelPath: String? { environment["BASALT_E2E"] == "1" ? environment["BASALT_E2E_LORA_MODEL_PATH"] : nil }
    static var refusedModelPath: String? { environment["BASALT_E2E"] == "1" ? environment["BASALT_E2E_LORA_REFUSED_MODEL_PATH"] : nil }
    static let prompt = "What is 17 * 23? Answer with the number only, then one sentence on how you got it."
    static let switches = 50

    static func supplied(_ env: [String: String], includeB: Bool) throws(BasaltError) -> [String: URL]? {
        let prefix = "BASALT_E2E_LORA_ADAPTER_"
        guard env[prefix + "A"] != nil || env[prefix + "B"] != nil else { return nil }
        var result: [String: URL] = [:]
        for name in (includeB ? ["A", "B"] : ["A"]) {
            guard let path = env[prefix + name], !path.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                throw .invalidRequestStructure(details: "Set \(prefix + name) or unset both adapter paths to train locally")
            }
            result[name.lowercased()] = URL(fileURLWithPath: path)
        }
        return result
    }

    static func trained(
        _ engine: MLXInferenceEngine, container: ModelContainer, includeB: Bool = true
    ) async throws -> [String: URL] {
        if let paths = try supplied(environment, includeB: includeB) { return paths }
        return try await trainFixtures(engine, container: container, includeB: includeB)
    }

    private static func trainFixtures(
        _ engine: MLXInferenceEngine, container: ModelContainer, includeB: Bool,
        sampler: @escaping UMAOracleTrainingHook.Sampler = UMAOracleTrainingHook.systemSampler
    ) async throws -> [String: URL] {
        let blocks = await container.perform { ($0.model as? LoRAModel)?.loraLayers.count ?? 0 }
        var directories: [String: URL] = [:]
        for (name, seed) in [("a", UInt64(1)), ("b", UInt64(2))] {
            let directory = try TrainingScratch.make().appending(path: name)
            let rows = TrainingTask.arithmetic(count: 18, seed: seed).enumerated().map { index, pair in
                SpecializerRecord(
                    rowIndex: index, prompt: pair.prompt, target: pair.answer,
                    label: "arithmetic", groupKey: "row-\(index)")
            }
            var request = CorpusTrainRequest(corpus: CorpusSourceSpec(source: "local", maxRows: rows.count))
            request.corpus.seed = seed
            request.layers = Array(max(0, blocks - 4) ..< blocks)
            request.rank = 8
            request.method = .lora(rank: 8, scale: 10)
            request.iterations = 30
            request.batchSize = 4
            request.learningRate = 1e-4
            request.checkpointEvery = 0
            request.output = directory.path
            _ = try await engine.trainPreSplitSpecializer(
                request, train: Array(rows.prefix(16)), validation: Array(rows.suffix(2)), systemPromptOverride: nil,
                sampler: sampler)
            directories[name] = directory
            if !includeB { break }
        }
        return directories
    }
}

extension AdapterServingRealModelTests {
    struct Replay: Equatable, Sendable {
        let sampled: [Int]
        let reasoning: [UInt8]?
        let answer: [UInt8]
        let finish: GenerationResponse.FinishReason
        let factors: String?
    }

    static func factorDigest(_ model: any LanguageModel) throws -> String? {
        var tensors: [String: MLXArray] = [:]
        for (path, module) in model.namedModules() {
            try #require(!module.training)
            guard let layer = module as? LoRALayer else { continue }
            try #require(layer.loraEnabled)
            let parameters = module.parameters().flattened()
            for key in ["lora_a", "lora_b"] {
                tensors["\(path).\(key)"] = try #require(parameters.first { $0.0 == key }?.1)
            }
        }
        return tensors.isEmpty ? nil : AdapterContentDigest.tensorDictionarySHA256(tensors)
    }

    static func replay(
        _ orchestrator: some ModelOrchestrating, _ container: ModelContainer, _ adapter: String?
    ) async throws -> Replay {
        var request = greedy(prompt, key: nil, maxTokens: 48).withAdapter(adapter)
        let probe = LogitProbe(topK: 0)
        request.logitProbe = probe
        let response = try await orchestrator.generate(request: request)
        try #require(response.finishReason != .error && response.completionTokens > 0)
        try #require(!response.generatedText.isEmpty || response.reasoningText?.isEmpty == false)
        let sampled = probe.steps.prefix(response.completionTokens).map(\.token)
        try #require(sampled.count == response.completionTokens && sampled.allSatisfy { $0 >= 0 })
        let factors = try await container.performEvaluating(nonSendable: ()) { context, _ in
            try factorDigest(context.model)
        }
        try #require((adapter == nil) == (factors == nil))
        return Replay(
            sampled: sampled, reasoning: response.reasoningText.map { Array($0.utf8) },
            answer: Array(response.generatedText.utf8), finish: response.finishReason, factors: factors)
    }

    static func checkResponses(
        _ orchestrator: some ModelOrchestrating, _ container: ModelContainer, _ cases: [(String?, Replay)]
    ) async throws {
        for (adapter, expected) in cases {
            let actual = try await replay(orchestrator, container, adapter)
            try #require(actual == expected)
        }
    }
}

extension AdapterServingRealModelTests {
    static func fixedWorkload(_ container: ModelContainer) async throws -> GenerationRequest {
        let stops = await container.perform { MLXInferenceEngine.stopTokenIds($0).sorted() }
        let entries = try stops.map { token in
            LogitBiasEntry(tokenId: try #require(Int32(exactly: token)), bias: Float(ValidatedLogitBias.minBias))
        }
        try #require(!entries.isEmpty)
        let workload = "List each integer from 1 through 2000, one per line, in ascending order. Do not abbreviate the list."
        var request = greedy(workload, key: nil, maxTokens: 256)
        request.logitBias = ValidatedLogitBias(entries: entries)
        return request
    }

    static func measure(
        _ orchestrator: some ModelOrchestrating, workload: GenerationRequest, adapter: String?, arm: String, log: ModelRunLog
    ) async throws -> (median: Double, promptTokens: Int) {
        let count = try #require(workload.maxTokens)
        let request = workload.withAdapter(adapter)
        var promptTokens = 0
        var rates: [Double] = []
        for iteration in 0...3 {
            let response = try await orchestrator.generate(request: request)
            let afterFirstChunk = response.generationTime - response.timeToFirstToken
            log.record(
                arm,
                "pass \(iteration) warmup \(iteration == 0) tokens \(response.promptTokens)/\(response.completionTokens)"
                    + " cached \(response.cachedPromptTokens) end \(response.finishReason.rawValue)"
                    + " ttft \(response.timeToFirstToken) s post_first_chunk \(afterFirstChunk) s generator_tps \(response.tokensPerSecond)"
            )
            if iteration == 0 { promptTokens = response.promptTokens }
            try #require(promptTokens > 0 && response.promptTokens == promptTokens)
            try #require(response.cachedPromptTokens == 0 && response.completionTokens == count)
            try #require(response.finishReason == .length)
            try #require(response.tokensPerSecond.isFinite && response.tokensPerSecond > 0)
            try #require(afterFirstChunk.isFinite && afterFirstChunk > 0)
            if iteration > 0 { rates.append(response.tokensPerSecond) }
        }
        let sorted = rates.sorted()
        return (sorted[sorted.count / 2], promptTokens)
    }

    static func percentile(_ values: [Duration], _ share: Double) -> Duration {
        let sorted = values.sorted()
        return sorted[min(sorted.count - 1, Int(Double(sorted.count) * share))]
    }

    @Test("Exact A, B and base before and after 50 switches, fixed 256-token unfused decode ≥ 0.9× fused",
          .enabled(if: modelPath != nil, "set BASALT_E2E=1 and BASALT_E2E_LORA_MODEL_PATH"))
    func servesAdapters() async throws {
        try await runServing(controlOnly: false)
    }

    @Test("Check adapter switches and report unfused and base rates without fusion",
          .enabled(if: modelPath != nil && environment["BASALT_E2E_LORA_CONTROL"] == "1"))
    func unfusedControl() async throws {
        try #require(Device.defaultDevice() == .gpu)
        try await runServing(controlOnly: true)
    }

    private func runServing(controlOnly: Bool) async throws {
        let path = try #require(Self.modelPath)
        let log = try await ModelRunLog(controlOnly ? "adapter-unfused-control" : "adapter-serving", modelPath: path)
        defer { log.releaseGPU() }
        let engine = MLXInferenceEngine(EngineConfiguration(promptCacheBytes: 0))
        defer { await withTaskCancellationShield { await engine.unload() } }
        try await log.step("load") { try await engine.load(modelPath: path) }
        let container = try #require(await engine.container)
        let directories = try await Self.trained(engine, container: container)
        let orchestrator = ModelOrchestratorActor(engine: engine, telemetry: TelemetryTracker())
        let base = try await Self.replay(orchestrator, container, nil)
        let before = Memory.activeMemory
        try await orchestrator.loadAdapters(directories)
        let firstA = try await Self.replay(orchestrator, container, "a")
        let firstB = try await Self.replay(orchestrator, container, "b")
        let resident = Memory.activeMemory - before
        let digestA = try #require(firstA.factors)
        let digestB = try #require(firstB.factors)
        log.record("replay", "factor_sha256 a \(digestA) b \(digestB)")
        log.record("replay", "distinct sampled prefixes \(Set([base.sampled, firstA.sampled, firstB.sampled]).count)/3")
        try #require(firstA != firstB, "Use a distinguishable adapter pair for switch replay")
        try await Self.checkResponses(orchestrator, container, [(nil, base), ("b", firstB), ("a", firstA)])

        var latencies: [Duration] = []
        for index in 0 ..< Self.switches {
            let expected = index.isMultiple(of: 2) ? "b" : "a"
            let started = ContinuousClock.now
            try await engine.useAdapter(expected)
            latencies.append(ContinuousClock.now - started)
            try #require(await engine.activeAdapter == expected)
        }
        try await Self.checkResponses(orchestrator, container, [("a", firstA), ("b", firstB), (nil, base), ("a", firstA)])
        log.record("replay", "base, A and B verified after \(Self.switches) switches")
        let workload = try await Self.fixedWorkload(container)
        log.record("decode", "fixed 256 tokens, no cache, stop-token bias -100 in every arm")
        let unfused = try await Self.measure(orchestrator, workload: workload, adapter: "a", arm: "unfused", log: log)
        let plain = try await Self.measure(orchestrator, workload: workload, adapter: nil, arm: "base", log: log)
        try #require(await engine.activeAdapter == nil)
        if controlOnly {
            try #require(unfused.promptTokens == plain.promptTokens)
            log.record("control", "median tok/s base \(plain.median) unfused \(unfused.median) fused SLO unmeasured")
            return
        }
        let weights = try LoRAContainer.from(directory: try #require(directories["a"]))
        try await container.perform { context in
            try weights.fuse(with: context.model)
            MLXInferenceEngine.settle(context.model)
            eval(context.model)
            Memory.clearCache()
        }
        let fused = try await Self.measure(orchestrator, workload: workload, adapter: nil, arm: "fused", log: log)
        try #require(unfused.promptTokens == plain.promptTokens && plain.promptTokens == fused.promptTokens)
        let ratio = unfused.median / fused.median
        log.record(
            "switch",
            "median \(Self.percentile(latencies, 0.5)), p90 \(Self.percentile(latencies, 0.9)) over \(Self.switches)"
                + ", decode tok/s base \(plain.median), unfused \(unfused.median), fused \(fused.median)"
                + " (\(ratio)×), adapters resident \(resident >> 20) MiB"
        )
        #expect(ratio >= 0.9)
    }

    @Test("An adapter whose tensors fit no layer of the base (an LLM-named adapter on Gemma 4 through MLXVLM) is refused at startup, naming the tensor",
          .enabled(if: refusedModelPath != nil, "set BASALT_E2E=1 and BASALT_E2E_LORA_REFUSED_MODEL_PATH"))
    func refusesMismatchedAdapter() async throws {
        let path = try #require(Self.refusedModelPath)
        let log = try await ModelRunLog("adapter-serving", modelPath: path)
        defer { log.releaseGPU() }
        let engine = MLXInferenceEngine(EngineConfiguration(promptCacheBytes: 0))
        defer { await withTaskCancellationShield { await engine.unload() } }
        try await log.step("load") { try await engine.load(modelPath: path) }
        let directory = try LabGateTests.adapterDirectory(rank: 2, storedRank: 2)
        let refusal = await #expect(throws: BasaltError.self) { try await engine.loadAdapters(["a": directory]) }
        log.record("refused", "\(refusal?.localizedDescription ?? "nothing")")
        #expect(refusal?.localizedDescription.contains("belongs to no linear layer of this model") == true)
        #expect(await engine.adapterNames.isEmpty)
    }
}

extension AdapterServingRealModelTests {
    @Test("The adapter pair is distinct and the isolated forward arm trains the same A")
    func reproduciblePair() async throws {
        let engine = try await TinyModel.engine(.qwen3)
        let container = try #require(await engine.container)
        let pair = try await Self.trainFixtures(
            engine, container: container, includeB: true, sampler: CorpusTrainingFixture.stableSample)
        let single = try await Self.trainFixtures(
            engine, container: container, includeB: false, sampler: CorpusTrainingFixture.stableSample)
        func digest(_ directories: [String: URL], name: String) throws -> String {
            let directory = try #require(directories[name])
            let tensors = try MLX.loadArrays(url: directory.appending(component: "adapters.safetensors"))
            try #require(!tensors.isEmpty)
            return AdapterContentDigest.tensorDictionarySHA256(tensors)
        }
        let a = try digest(pair, name: "a")
        #expect(try digest(pair, name: "b") != a)
        #expect(try digest(single, name: "a") == a)
        #expect(single["b"] == nil)
    }

    @Test("The timed request masks only stop IDs and leaves ordinary replay requests alone")
    func fixedBudget() async throws {
        var config = ModelConfiguration(id: "tiny")
        config.eosTokenIds = [71, 23]
        let container = ModelContainer(context: ModelContext(
            configuration: config, model: try TinyModel.make(.qwen3),
            processor: ByteInputProcessor(), tokenizer: ByteTokenizer()))
        let request = try await Self.fixedWorkload(container)
        let bias = try #require(request.logitBias)
        #expect(bias.entries.map(\.tokenId) == [23, 71])
        #expect(bias.entries.allSatisfy { $0.bias == -100 })
        #expect(request.maxTokens == 256 && request.cacheKey == nil)
        #expect(request.withAdapter("a").logitBias == bias)
        #expect(greedy(Self.prompt, key: nil, maxTokens: 48).logitBias == nil)
    }

    @Test("An explicit adapter never silently falls back to training")
    func suppliedDirectories() throws {
        let a = "BASALT_E2E_LORA_ADAPTER_A"
        let b = "BASALT_E2E_LORA_ADAPTER_B"
        #expect(try Self.supplied([:], includeB: true) == nil)
        #expect(throws: BasaltError.self) { try Self.supplied([a: "/a"], includeB: true) }
        #expect(throws: BasaltError.self) { try Self.supplied([b: "/b"], includeB: false) }
        #expect(throws: BasaltError.self) { try Self.supplied([a: "/a", b: " "], includeB: true) }
        #expect(try Self.supplied([a: "/a"], includeB: false)?["a"]?.path == "/a")
        #expect(try Self.supplied([a: "/a", b: "/b"], includeB: true)?["b"]?.path == "/b")
    }
}
