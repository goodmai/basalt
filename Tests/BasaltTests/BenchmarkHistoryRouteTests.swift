import Foundation
import HTTPTypes
import Hummingbird
import HummingbirdTesting
import NIOCore
import Testing
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

@Suite("Benchmark history through authenticated REST", .serialized)
struct BenchmarkHistoryRouteTests {
    private static let path = ProcessInfo.processInfo.environment["BASALT_E2E_HISTORY_MODEL_PATH"]
    private static let enabled = ProcessInfo.processInfo.environment["BASALT_E2E"] == "1" && path != nil

    @Test
    func compareAndRestart() async throws {
        let engine = MockInferenceEngine()
        let orchestrator = ModelOrchestratorActor(engine: engine, telemetry: TelemetryTracker())
        try await orchestrator.loadModel(path: "org/mock")
        try await Self.check(orchestrator, model: "org/mock", log: nil)
    }

    @Test(.enabled(if: enabled, "Requires BASALT_E2E=1 and BASALT_E2E_HISTORY_MODEL_PATH"))
    func localCheckpoint() async throws {
        let path = try #require(Self.path)
        let log = try await ModelRunLog("benchmark-history", modelPath: path)
        defer { log.releaseGPU() }
        let orchestrator = ModelOrchestratorActor(engine: MLXInferenceEngine(), telemetry: TelemetryTracker())
        try await log.step("load") { try await orchestrator.loadModel(path: path) }
        defer { await withTaskCancellationShield { await orchestrator.unloadModel() } }
        try await log.step("compare") { try await Self.check(orchestrator, model: log.model, log: log) }
    }

    private static func check(_ orchestrator: some ModelOrchestrating, model: String, log: ModelRunLog?) async throws {
        await orchestrator.setModelId(model)
        let token = UUID().uuidString
        var config = try ServerConfig(modelPath: model, restPort: 8080, host: "127.0.0.1", apiKey: token)
        config.modelId = model
        let server = RESTServer(orchestrator: orchestrator, config: config)
        let app = Application(router: server.makeRouter())
        let endpoint = "/admin/api/benchmarks"
        let headers: HTTPFields = [.authorization: "Bearer " + token, .contentType: "application/json"]
        try await app.test(.router) { client in
            try await client.execute(uri: endpoint, method: .get) { res in
                #expect(res.status == .unauthorized)
            }
            for _ in 0..<2 {
                try await client.execute(
                    uri: endpoint + "/run", method: .post, headers: headers,
                    body: ByteBuffer(string: #"{"suite":"throughput","max_tokens":16,"iterations":1}"#)
                ) { res in
                    try #require(res.status == .ok)
                    let row = try JSONDecoder().decode(WebAdminBenchmarkReport.self, from: Data(buffer: res.body))
                    #expect(row.execution?.runtimeModel == model)
                    #expect(row.execution?.maxTokens == 16)
                    log?.record("run", "\(row.id) throughput context=4096 iterations=1 limit=16 samples=\(row.samples.count)")
                }
            }
            let history = try await client.execute(uri: endpoint, method: .get, headers: headers) { res in
                try #require(res.status == .ok)
                #expect(res.headers[.cacheControl] == "no-store")
                return try JSONDecoder().decode(BenchmarkHistory.self, from: Data(buffer: res.body))
            }
            let session = try #require(history.session)
            #expect(history.runs.map(\.id) == ["bench-2", "bench-1"])
            let pair = endpoint + "?baseline=bench-1&candidate=bench-2&session="
            for key in [session, "expired"] {
                try await client.execute(uri: pair + key, method: .get, headers: headers) { res in
                    let snapshot = try JSONDecoder().decode(BenchmarkHistory.self, from: Data(buffer: res.body))
                    #expect(snapshot.runs == history.runs)
                    if key != session { #expect(snapshot.comparison == nil) }
                    #expect(snapshot.comparison?.reason == nil)
                    #expect((snapshot.comparison?.metrics.first?.delta != nil) == (key == session))
                }
            }
            guard let log else { return }
            for (name, uri) in [("stats", "/api/v1/stats"), ("frontier", "/v1/telemetry/frontier")] {
                try await client.execute(uri: uri, method: .get, headers: headers) { res in
                    try #require(res.status == .ok)
                    let data = Data(buffer: res.body)
                    try data.write(to: log.url.appendingPathExtension(name + ".json"), options: .atomic)
                }
            }
        }
    }
}
