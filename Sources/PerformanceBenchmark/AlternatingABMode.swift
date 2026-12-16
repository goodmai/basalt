import ArgumentParser
import BasaltCore
import BasaltInference
import Foundation

extension Benchmark {
    func runAlternatingAB(_ orchestrator: ModelOrchestratorActor<MLXInferenceEngine>, rounds: Int) async throws {
        let runner = AlternatingABRunner()
        let config = AlternatingABConfig(
            rounds: rounds,
            flipOrderPerRound: true,
            thermalGate: ABThermalGateConfig(maxThermalLevel: .fair),
            baselineLabel: "baseline",
            candidateLabel: "candidate"
        )
        let report = try await runner.run(
            config: config,
            runBaseline: { _ in
                try await measureArm(orchestrator, label: "A")
            },
            runCandidate: { _ in
                try await measureArm(orchestrator, label: "B")
            }
        )
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try encoder.encode(report)
        print(String(decoding: data, as: UTF8.self))
    }

    private func measureArm(
        _ orchestrator: ModelOrchestratorActor<MLXInferenceEngine>,
        label: String
    ) async throws -> ABArmMetrics {
        let baselineStats = await orchestrator.telemetrySnapshot().experts?.cache ?? ExpertCacheStats()
        let response = try await orchestrator.generate(request: makeArmRequest(label: label))
        let afterStats = await orchestrator.telemetrySnapshot().experts?.cache ?? ExpertCacheStats()
        let delta = afterStats.attributionDelta(since: baselineStats)
        return ABArmMetrics(
            tps: response.tokensPerSecond,
            ttftMs: response.timeToFirstToken * 1000.0,
            bytesHidden: delta.reqBytesHidden.rawValue,
            bytesExposed: delta.reqBytesExposed.rawValue,
            carryoverWasted: delta.reqCarryoverWasted.rawValue,
            thermalLevel: ThermalLevel.current()
        )
    }

    private func makeArmRequest(label: String) -> GenerationRequest {
        var req = GenerationRequest(prompt: "[\(label)] \(prompt)", maxTokens: tokens, temperature: temperature)
        req.dryMultiplier = dryMultiplier
        return req.withGrammarJumpForward(grammarJumpForward)
            .withOrigin(RequestOrigin(source: "benchmark-ab", endpoint: "PerformanceBenchmark", stream: false))
    }
}
