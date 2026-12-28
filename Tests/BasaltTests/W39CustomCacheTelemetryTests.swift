import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Recurrent telemetry with fresh attention caches (#1779)", .serialized)
struct W39CustomCacheTelemetryTests {
    @Test(arguments: [KVPrecision.fp8E5M2, .polar4])
    func freshCacheReportsOnlyRecurrentLayers(_ precision: KVPrecision) async throws {
        let tracker = TelemetryTracker()
        let config = EngineConfiguration(kvPrecision: precision, kvZones: precision == .polar4 ? .standard : nil)
        let engine = MLXInferenceEngine(config, telemetry: tracker)
        await engine.attach(try TinyModel.container(.qwen35))
        let response = try await engine.generate(request: GenerationRequest(prompt: "hello world", maxTokens: 3, temperature: 0))
        try #require(response.completionTokens > 0)
        let snapshot = await tracker.snapshot()
        let health = try #require(snapshot.stateHealth)
        #expect(health.layerCount == 4)
        #expect(health.layers.map(\.layerIndex) == [0, 2])
        #expect(health.layers.allSatisfy { $0.frobeniusNorm.isFinite && $0.frobeniusNorm > 0 })
        #expect(health.totalNonFiniteCount == 0)
    }

    @Test
    func pureAttentionHasNoRecurrentMeasurement() async throws {
        let tracker = TelemetryTracker()
        let engine = MLXInferenceEngine(EngineConfiguration(kvPrecision: .fp8E5M2), telemetry: tracker)
        await engine.attach(try TinyModel.container(.qwen3Small))
        let response = try await engine.generate(request: GenerationRequest(prompt: "hello world", maxTokens: 3, temperature: 0))
        try #require(response.completionTokens > 0)
        let snapshot = await tracker.snapshot()
        #expect(snapshot.stateHealth == nil)
    }
}
