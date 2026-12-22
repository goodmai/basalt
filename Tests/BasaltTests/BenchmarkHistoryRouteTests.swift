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

    private static let adapterPath = ProcessInfo.processInfo.environment["BASALT_E2E_HISTORY_ADAPTER_PATH"]

    @Test("A nonempty wrong answer cannot earn quality and mock process peaks are ignored")
    func wrongAnswer() async throws {
        let engine = MockInferenceEngine()
        let orchestrator = ModelOrchestratorActor(engine: engine, telemetry: TelemetryTracker())
        try await orchestrator.loadModel(path: "org/mock")
        try await Self.check(orchestrator, model: "org/mock", log: nil, scored: true)
        #expect(await engine.loadCount == 1)
        let requests = await engine.getRequests()
        #expect(requests.count == 4)
        #expect(requests.allSatisfy { $0.isServiceRequest == true && $0.enableThinking == false })
    }

    @Test(.enabled(if: enabled && adapterPath != nil, "Requires the history checkpoint and a compatible BASALT_E2E_HISTORY_ADAPTER_PATH"))
    func localAdapterFrontier() async throws {
        let path = try #require(Self.path)
        let adapter = try #require(Self.adapterPath)
        let log = try await ModelRunLog("benchmark-frontier", modelPath: path)
        defer { withTaskCancellationShield { log.releaseGPU() } }
        let orchestrator = ModelOrchestratorActor(engine: MLXInferenceEngine(), telemetry: TelemetryTracker())
        defer {
            await withTaskCancellationShield {
                await orchestrator.unloadModel()
                await orchestrator.shutdown()
            }
        }
        try await log.step("load") { try await orchestrator.loadModel(path: path) }
        try await log.step("adapter") {
            try await orchestrator.loadAdapters(["history": URL(fileURLWithPath: adapter)])
        }
        try await log.step("frontier") {
            try await Self.check(orchestrator, model: log.model, log: log, scored: true)
        }
    }

    private static func checkScored(_ history: BenchmarkHistory, log: ModelRunLog?) throws {
        let points = try #require(history.comparison?.frontier)
        #expect(points.map(\.id) == ["bench-1", "bench-2"])
        guard let log else {
            #expect(points.allSatisfy { $0.quality == 0 && $0.peakBytes == nil && $0.status == .incomplete })
            return
        }
        let measurements = history.runs.compactMap(\.measurement)
        try #require(measurements.count == 2)
        log.record("measurements", String(decoding: try JSONEncoder().encode(measurements), as: UTF8.self))
        log.record("frontier", String(decoding: try JSONEncoder().encode(points), as: UTF8.self))
        #expect(measurements.first?.adapter?.hasPrefix("history@sha256:") == true)
        #expect(measurements.last?.adapter == nil)
        try #require(measurements.first?.checkpoint != nil)
        #expect(measurements.first?.checkpoint == measurements.last?.checkpoint)
        #expect(measurements.first?.parameterFingerprint == measurements.last?.parameterFingerprint)
        #expect(measurements.first?.corpusFingerprint == measurements.last?.corpusFingerprint)
        #expect(points.allSatisfy { $0.quality != nil && $0.tokensPerSecond != nil && $0.peakBytes != nil })
        #expect(points.allSatisfy { $0.status == .frontier || $0.status == .dominated })
    }

    private static func check(
        _ orchestrator: some ModelOrchestrating, model: String, log: ModelRunLog?, scored: Bool = false
    ) async throws {
        await orchestrator.setModelId(model)
        let token = UUID().uuidString
        var config = try ServerConfig(modelPath: model, restPort: 8080, host: "127.0.0.1", apiKey: token)
        config.modelId = model
        let server = RESTServer(orchestrator: orchestrator, config: config, handleSignals: false)
        let app = Application(router: server.makeRouter(), server: BasaltHTTPServer.http1())
        if scored, log != nil {
            try await app.test(.live) { client in
                try await exercise(client, token: token, model: model, log: log, scored: true)
            }
        } else {
            try await app.test(.router) { client in
                try await exercise(client, token: token, model: model, log: log, scored: scored)
            }
        }
    }

    private static func exercise(
        _ client: some TestClientProtocol, token: String, model: String, log: ModelRunLog?, scored: Bool
    ) async throws {
        let endpoint = "/admin/api/benchmarks"
        let headers: HTTPFields = [.authorization: "Bearer " + token, .contentType: "application/json"]
        try await client.execute(uri: endpoint, method: .get) { res in
            #expect(res.status == .unauthorized)
        }
        for index in 0..<2 {
            let suite = scored ? "accuracy" : "throughput"
            let adapter = scored && log != nil && index == 1 ? #","adapter":"history""# : ""
            let request = #"{"suite":"\#(suite)","max_tokens":16,"iterations":1\#(adapter)}"#
            try await client.execute(
                uri: endpoint + "/run", method: .post, headers: headers, body: ByteBuffer(string: request)
            ) { res in
                try #require(res.status == .ok)
                let row = try JSONDecoder().decode(WebAdminBenchmarkReport.self, from: Data(buffer: res.body))
                #expect(row.execution?.runtimeModel == model)
                #expect(row.execution?.maxTokens == 16)
                if scored && log == nil { #expect(row.accuracyScore == 1 && row.measurement?.correct == 0) }
                log?.record("run", "\(row.id) \(suite) context=4096 iterations=1 limit=16 samples=\(row.samples.count)")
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
                if scored, key == session {
                    try Self.checkScored(snapshot, log: log)
                } else {
                    #expect(snapshot.comparison?.reason == nil)
                    #expect(snapshot.comparison?.frontier == nil)
                    #expect((snapshot.comparison?.metrics.first?.delta != nil) == (key == session))
                }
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
