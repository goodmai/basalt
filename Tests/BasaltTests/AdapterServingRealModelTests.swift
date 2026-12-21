import Foundation
import Testing
import MLX
import MLXLMCommon
@testable import BasaltCore
@testable import BasaltInference

@Suite("Per-request LoRA adapters on real models: exactness across switches, switch latency, decode speed, resident memory (#179)", .serialized, TrainingScratch())
struct AdapterServingRealModelTests {
    static let environment = ProcessInfo.processInfo.environment
    static var modelPath: String? { environment["BASALT_E2E"] == "1" ? environment["BASALT_E2E_LORA_MODEL_PATH"] : nil }
    static var refusedModelPath: String? { environment["BASALT_E2E"] == "1" ? environment["BASALT_E2E_LORA_REFUSED_MODEL_PATH"] : nil }
    static let prompt = "What is 17 * 23? Answer with the number only, then one sentence on how you got it."
    static let switches = 50

    static func trained(_ container: ModelContainer) async throws -> [String: URL] {
        if let a = environment["BASALT_E2E_LORA_ADAPTER_A"], let b = environment["BASALT_E2E_LORA_ADAPTER_B"] {
            return ["a": URL(fileURLWithPath: a), "b": URL(fileURLWithPath: b)]
        }
        let blocks = await container.perform { ($0.model as? LoRAModel)?.loraLayers.count ?? 0 }
        var directories: [String: URL] = [:]
        for (name, seed) in [("a", UInt64(1)), ("b", UInt64(2))] {
            let directory = try TrainingScratch.make().appending(path: name)
            var request = TrainRequest(tasks: .arithmetic(count: 16, seed: seed), gate: GateRequest(heldOut: ["x"]))
            (request.layers, request.rank, request.iterations, request.learningRate) = (Array(max(0, blocks - 4) ..< blocks), 8, 30, 1e-4)
            let pairs = TrainingTask.arithmetic(count: 16, seed: seed)
            _ = try await container.performEvaluating(nonSendable: ()) { [request] context, _ in
                try MLXInferenceEngine.trainAdapter(pairs, heldOut: Array(pairs.prefix(2)), request: request, directory: directory, context: context)
            }
            directories[name] = directory
        }
        return directories
    }

    static func text(_ orchestrator: some ModelOrchestrating, _ adapter: String?) async throws -> String {
        let response = try await orchestrator.generate(request: greedy(prompt, key: nil, maxTokens: 48).withAdapter(adapter))
        try #require(response.finishReason != .error)
        return (response.reasoningText ?? "") + response.generatedText
    }

    static func checkResponses(
        _ orchestrator: some ModelOrchestrating, base: String, a: String, b: String
    ) async throws {
        for (adapter, expected) in [(nil as String?, base), ("b", b), ("a", a)] {
            let matches = try await text(orchestrator, adapter) == expected
            try #require(matches)
        }
    }

    static func measure(
        _ orchestrator: some ModelOrchestrating, adapter: String?, arm: String, log: ModelRunLog
    ) async throws -> (median: Double, promptTokens: Int) {
        let workload = "List each integer from 1 through 2000, one per line, in ascending order. Do not abbreviate the list."
        let count = 256
        let request = greedy(workload, key: nil, maxTokens: count).withAdapter(adapter)
        var promptTokens = 0
        var rates: [Double] = []
        for iteration in 0...3 {
            let response = try await orchestrator.generate(request: request)
            let decodeSeconds = response.generationTime - response.timeToFirstToken
            log.record(
                arm,
                "pass \(iteration) warmup \(iteration == 0) tokens \(response.promptTokens)/\(response.completionTokens)"
                    + " cached \(response.cachedPromptTokens) end \(response.finishReason.rawValue)"
                    + " ttft \(response.timeToFirstToken) s decode \(decodeSeconds) s tps \(response.tokensPerSecond)"
            )
            if iteration == 0 { promptTokens = response.promptTokens }
            try #require(promptTokens > 0 && response.promptTokens == promptTokens)
            try #require(response.cachedPromptTokens == 0 && response.completionTokens == count)
            try #require(response.finishReason == .length)
            try #require(response.tokensPerSecond.isFinite && response.tokensPerSecond > 0)
            try #require(decodeSeconds.isFinite && decodeSeconds > 0)
            if iteration > 0 { rates.append(response.tokensPerSecond) }
        }
        let sorted = rates.sorted()
        return (sorted[sorted.count / 2], promptTokens)
    }

    static func percentile(_ values: [Duration], _ share: Double) -> Duration {
        let sorted = values.sorted()
        return sorted[min(sorted.count - 1, Int(Double(sorted.count) * share))]
    }

    @Test("Exact A, B and base before and after 50 switches, 256-token unfused decode ≥ 0.9× fused",
          .enabled(if: modelPath != nil, "set BASALT_E2E=1 and BASALT_E2E_LORA_MODEL_PATH"))
    func servesAdapters() async throws {
        let path = try #require(Self.modelPath)
        let log = try await ModelRunLog("adapter-serving", modelPath: path)
        defer { log.releaseGPU() }
        let engine = MLXInferenceEngine(EngineConfiguration(promptCacheBytes: 0))
        defer { await withTaskCancellationShield { await engine.unload() } }
        try await log.step("load") { try await engine.load(modelPath: path) }
        let container = try #require(await engine.container)
        let directories = try await Self.trained(container)
        let orchestrator = ModelOrchestratorActor(engine: engine, telemetry: TelemetryTracker())
        let base = try await Self.text(orchestrator, nil)
        try #require(!base.isEmpty)
        let before = Memory.activeMemory
        try await orchestrator.loadAdapters(directories)
        let firstA = try await Self.text(orchestrator, "a")
        let firstB = try await Self.text(orchestrator, "b")
        let resident = Memory.activeMemory - before
        try #require(!firstA.isEmpty && !firstB.isEmpty)
        log.record("replay", "distinct baseline responses \(Set([base, firstA, firstB]).count)/3")
        try await Self.checkResponses(orchestrator, base: base, a: firstA, b: firstB)

        var latencies: [Duration] = []
        for index in 0 ..< Self.switches {
            let expected = index.isMultiple(of: 2) ? "b" : "a"
            let started = ContinuousClock.now
            try await engine.useAdapter(expected)
            latencies.append(ContinuousClock.now - started)
            try #require(await engine.activeAdapter == expected)
        }
        try await Self.checkResponses(orchestrator, base: base, a: firstA, b: firstB)
        log.record("replay", "base, A and B verified after \(Self.switches) switches")
        let unfused = try await Self.measure(orchestrator, adapter: "a", arm: "unfused", log: log)
        let plain = try await Self.measure(orchestrator, adapter: nil, arm: "base", log: log)
        try #require(await engine.activeAdapter == nil)
        let weights = try LoRAContainer.from(directory: try #require(directories["a"]))
        try await container.perform { context in
            try weights.fuse(with: context.model)
            MLXInferenceEngine.settle(context.model)
            eval(context.model)
            Memory.clearCache()
        }
        let fused = try await Self.measure(orchestrator, adapter: nil, arm: "fused", log: log)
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
