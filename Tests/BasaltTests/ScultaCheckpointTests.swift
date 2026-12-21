import Foundation
import HTTPTypes
import Hummingbird
import HummingbirdTesting
import NIOCore
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

@Suite("Sculta local model acceptance", .serialized)
struct ScultaCheckpointTests {
    private static let environment = ProcessInfo.processInfo.environment
    private static let enabled = environment["BASALT_E2E"] == "1" && environment["BASALT_SCULTA_MODEL"] != nil

    @Test(.enabled(if: enabled, "Requires BASALT_E2E=1 and BASALT_SCULTA_MODEL"))
    func localCheckpoint() async throws {
        let path = try #require(Self.environment["BASALT_SCULTA_MODEL"])
        let image = Self.environment["BASALT_SCULTA_IMAGE"]
        let images = try image.map { [try ScultaOptions.readImage($0)] } ?? []
        let log = try await ModelRunLog(images.isEmpty ? "sculta-text" : "sculta-vision", modelPath: path)
        defer { log.releaseGPU() }
        let engine = MLXInferenceEngine()
        let orchestrator = ModelOrchestratorActor(engine: engine, telemetry: TelemetryTracker())
        try await log.step("load") { try await orchestrator.loadModel(path: path) }
        defer { await withTaskCancellationShield { await orchestrator.shutdown() } }
        if let tensor = Self.environment["BASALT_SCULTA_TENSOR"] {
            let relief = try await engine.scultaRelief(tensor: tensor, row: 1, column: 3, grid: 8)
            #expect(relief.cells.count == 64)
            #expect(relief.cells.contains { $0.rms > 0 })
            let scene = relief.render()
            log.record("weights", "\(tensor) \(relief.cells.count) cells")
            try scene.write(to: log.url.appendingPathExtension("weights.sculta"), atomically: true, encoding: .utf8)
        }
        let prompt = images.isEmpty
            ? "Build exactly one box. Width 60, depth 30, height 4 mm. Centre at x=0 y=0 z=2. No other parts."
            : "Recreate the shapes in the reference image as an assembly. Treat the base as 24 mm wide. Use integer mm."
        let request = ScultaGeneration.request(prompt: prompt, images: images)
        let result = try await log.step("generate") { try await orchestrator.generate(request: request) }
        log.record("output", "stop \(result.finishReason) tokens \(result.completionTokens) reasoning \(result.reasoningTokens ?? 0)")
        try await Self.snapshot(orchestrator, log: log)
        try #require(!result.finishReason.isTruncated)
        let scene = try ScultaScene.render(Data(result.generatedText.utf8))
        try scene.write(to: log.url.appendingPathExtension("sculta"), atomically: true, encoding: .utf8)
        #expect(scene.contains("part0 = "))
        if images.isEmpty {
            #expect(scene.contains("box(1,1,1) | scale(60,30,4) | move(0,0,2)"))
            #expect(!scene.contains("part1 = "))
        }
    }

    private static func snapshot(_ orchestrator: some ModelOrchestrating, log: ModelRunLog) async throws {
        let token = UUID().uuidString
        let config = try ServerConfig(modelPath: log.model, restPort: 8080, host: "127.0.0.1", apiKey: token)
        let server = RESTServer(orchestrator: orchestrator, config: config)
        let app = Application(router: server.makeRouter())
        let headers: HTTPFields = [.authorization: "Bearer " + token]
        try await app.test(.router) { client in
            for (name, uri) in [("stats", "/api/v1/stats"), ("frontier", "/v1/telemetry/frontier")] {
                try await client.execute(uri: uri, method: .get, headers: headers) { res in
                    try #require(res.status == .ok)
                    try Data(buffer: res.body).write(to: log.url.appendingPathExtension(name + ".json"), options: .atomic)
                }
            }
        }
    }
}
