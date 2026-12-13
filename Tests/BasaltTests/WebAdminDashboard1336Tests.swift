import Foundation
import HTTPTypes
import Hummingbird
import HummingbirdTesting
import NIOCore
import Testing
@testable import BasaltCore
@testable import BasaltServer

@Suite("Web Admin Dashboard #1336 (Offline UI, Auth/Origin, Atomic Settings, Heatmap, Benchmarks)")
struct WebAdminDashboard1336Tests {
    private struct Harness {
        let app: Application<RouterResponder<BasicRequestContext>>
        let engine: MockInferenceEngine
        let orchestrator: ModelOrchestratorActor<MockInferenceEngine>
        let state: WebAdminStateActor
    }

    private func makeFullServer(
        apiKey: String? = nil,
        virtualKeys: [VirtualKey] = [],
        allowedOrigins: [String] = [],
        port: Int = 8080
    ) async throws -> Harness {
        let engine = MockInferenceEngine()
        let orch = ModelOrchestratorActor(engine: engine, maxTokens: 65536, telemetry: TelemetryTracker())
        try await orch.loadModel(path: "org/mock-model")
        let access = ServerConfig.Access(allowedOrigins: allowedOrigins, virtualKeys: virtualKeys)
        var config = try ServerConfig(modelPath: "org/mock-model", restPort: port, host: "127.0.0.1", apiKey: apiKey, access: access)
        config.modelId = "org/mock-model"
        let server = RESTServer(orchestrator: orch, config: config)
        return Harness(app: Application(router: server.makeRouter()), engine: engine, orchestrator: orch, state: WebAdminStateActor())
    }

    private func makeInjectedServer(
        hardware: WebAdminHardwareSnapshot,
        now: Date = Date(timeIntervalSince1970: 1_770_000_000),
        apiKey: String? = nil,
        virtualKeys: [VirtualKey] = []
    ) async throws -> Harness {
        let engine = MockInferenceEngine()
        let orch = ModelOrchestratorActor(engine: engine, maxTokens: 65536, telemetry: TelemetryTracker())
        try await orch.loadModel(path: "org/mock-model")
        let access = ServerConfig.Access(virtualKeys: virtualKeys)
        var config = try ServerConfig(modelPath: "org/mock-model", restPort: 8080, host: "127.0.0.1", apiKey: apiKey, access: access)
        config.modelId = "org/mock-model"
        let state = WebAdminStateActor()
        let server = RESTServer(orchestrator: orch, config: config)
        let router = server.makeWebAdminRouter(state: state, hardwareProbe: { hardware }, clock: { now })
        return Harness(app: Application(router: router), engine: engine, orchestrator: orch, state: state)
    }

    private func jsonObject(_ buffer: ByteBuffer) throws -> [String: Any] {
        try #require(try JSONSerialization.jsonObject(with: Data(String(buffer: buffer).utf8)) as? [String: Any])
    }

    @Test("All vendored offline admin routes and assets contain zero http:// or https:// CDN links and carry strict CSP headers")
    func offlineAssetsHaveZeroExternalURLsAndStrictCSP() async throws {
        let h = try await makeFullServer()
        let paths: [(String, String)] = [
            ("/admin", "text/html"),
            ("/admin/chat", "text/html"),
            ("/admin/assets/admin.css", "text/css"),
            ("/admin/assets/admin.js", "application/javascript"),
            ("/admin/assets/chat.js", "application/javascript"),
            ("/admin/assets/i18n.json", "application/json"),
        ]
        try await h.app.test(.router) { client in
            for (path, expectedType) in paths {
                try await client.execute(uri: path, method: .get) { res in
                    #expect(res.status == .ok, "\(path) should return 200")
                    let contentType = res.headers[.contentType] ?? ""
                    #expect(contentType.contains(expectedType), "\(path) content-type mismatch: \(contentType)")
                    let csp = res.headers[HTTPField.Name("Content-Security-Policy")!] ?? ""
                    #expect(csp.contains("default-src 'self'"))
                    #expect(csp.contains("script-src 'self'"))
                    #expect(!csp.contains("unsafe-inline"))
                    #expect(res.headers[HTTPField.Name("X-Content-Type-Options")!] == "nosniff")
                    #expect(res.headers[HTTPField.Name("X-Frame-Options")!] == "DENY")
                    let text = String(buffer: res.body)
                    #expect(!text.contains("http://"), "\(path) must not contain http:// references")
                    #expect(!text.contains("https://"), "\(path) must not contain https:// references")
                }
            }
        }
    }

    @Test("Dashboard and Chat HTML wire modular grid, UMA wired limit, heatmap, 5-tab settings, and reasoning effort toggle")
    func htmlContainsRequiredCockpitAndChatSurfaces() async throws {
        let h = try await makeFullServer()
        try await h.app.test(.router) { client in
            try await client.execute(uri: "/admin", method: .get) { res in
                let html = String(buffer: res.body)
                #expect(html.contains("gridstack-board"))
                #expect(html.contains("wired-limit-banner"))
                #expect(html.contains("kernel-badge"))
                #expect(html.contains("heatmap-grid"))
                #expect(html.contains("settings-tabs"))
                #expect(html.contains("scope-pills"))
                #expect(html.contains("benchmark-runner"))
            }
            try await client.execute(uri: "/admin/chat", method: .get) { res in
                let html = String(buffer: res.body)
                #expect(html.contains("reasoning-effort-toggle"))
                #expect(html.contains("media-upload"))
                #expect(html.contains("chat-stop"))
            }
        }
    }

    @Test("Auth protection enforces 401 without key, 403 for virtual keys, and 200 for master API key")
    func authProtectionEnforcesMasterKeyOnly() async throws {
        let vk = VirtualKey(key: "vk-secret-1", id: "team-a", maxBudget: 5.0)
        let h = try await makeFullServer(apiKey: "master-secret-key", virtualKeys: [vk])
        try await h.app.test(.router) { client in
            for path in ["/admin", "/admin/chat", "/admin/api/overview", "/admin/api/settings"] {
                try await client.execute(uri: path, method: .get) { res in
                    #expect(res.status == .unauthorized, "\(path) without auth must be 401")
                }
                try await client.execute(uri: path, method: .get, headers: [.authorization: "Bearer vk-secret-1"]) { res in
                    #expect(res.status == .forbidden, "\(path) with virtual key must be 403")
                }
                try await client.execute(uri: path, method: .get, headers: [.authorization: "Bearer master-secret-key"]) { res in
                    #expect(res.status == .ok, "\(path) with master key must be 200")
                }
            }
        }
    }

    @Test("Strict Origin, Sec-Fetch-Site, and mutating Referer checks block cross-origin attacks even without API key")
    func strictOriginAndCrossSiteRefusals() async throws {
        let h = try await makeFullServer(allowedOrigins: ["https://trusted.local:8443"], port: 8080)
        try await h.app.test(.router) { client in
            try await client.execute(uri: "/admin/api/overview", method: .get, headers: [.origin: "https://evil.example"]) { res in
                #expect(res.status == .forbidden)
            }
            try await client.execute(uri: "/admin/api/overview", method: .get, headers: [.origin: "http://localhost:9999"]) { res in
                #expect(res.status == .forbidden)
            }
            try await client.execute(uri: "/admin/api/overview", method: .get, headers: [.origin: "http://127.0.0.1:8080"]) { res in
                #expect(res.status == .ok)
            }
            try await client.execute(uri: "/admin/api/overview", method: .get, headers: [.origin: "https://trusted.local:8443"]) { res in
                #expect(res.status == .ok)
            }
            let fetchSite = HTTPField.Name("Sec-Fetch-Site")!
            try await client.execute(uri: "/admin/api/overview", method: .get, headers: [fetchSite: "cross-site"]) { res in
                #expect(res.status == .forbidden)
            }
            try await client.execute(
                uri: "/admin/api/settings",
                method: .put,
                headers: [.contentType: "application/json", .referer: "https://evil.example/attack"],
                body: ByteBuffer(string: "{}")
            ) { res in
                #expect(res.status == .forbidden)
            }
        }
    }
}

extension WebAdminDashboard1336Tests {
    private func sampleValidAndInvalidSettings() throws -> (valid: WebAdminSettings, validData: Data, invalidData: Data) {
        var valid = WebAdminSettings()
        valid.activeProfile = "fast-decode"
        valid.maxTokens = 4096
        valid.thinkingBudget = 1024
        valid.reasoningEffort = .high
        valid.hotRAMLimitMB = 8192
        valid.exposeAsModel = "basalt/fast"
        var invalid = valid
        invalid.activeProfile = "corrupted-attempt"
        invalid.maxTokens = 512
        invalid.thinkingBudget = 2048
        invalid.kvQuantBits = 3
        invalid.locale = "xx"
        let enc = JSONEncoder()
        return (valid, try enc.encode(valid), try enc.encode(invalid))
    }

    @Test("PUT /admin/api/settings validates atomically before mutating; 400 rollback leaves live revision and state unchanged")
    func atomicValidateBeforeMutateSettingsRollback() async throws {
        let h = try await makeFullServer()
        let pair = try sampleValidAndInvalidSettings()
        try await h.app.test(.router) { client in
            try await client.execute(uri: "/admin/api/settings", method: .put, headers: [.contentType: "application/json"], body: ByteBuffer(bytes: pair.validData)) { res in
                #expect(res.status == .ok)
                let snap = try JSONDecoder().decode(WebAdminStateActor.SettingsSnapshot.self, from: Data(buffer: res.body))
                #expect(snap.revision == 2)
                #expect(snap.settings.activeProfile == "fast-decode")
                #expect(snap.settings.reasoningEffort == .high)
            }
            try await client.execute(uri: "/admin/api/settings", method: .put, headers: [.contentType: "application/json"], body: ByteBuffer(bytes: pair.invalidData)) { res in
                #expect(res.status == .badRequest)
                let obj = try jsonObject(res.body)
                let fieldErrors = try #require(obj["field_errors"] as? [[String: Any]])
                #expect(fieldErrors.count >= 3)
            }
            try await client.execute(uri: "/admin/api/settings", method: .put, headers: [.contentType: "text/plain"], body: ByteBuffer(string: "{}")) { res in
                #expect(res.status == .unsupportedMediaType)
            }
            try await client.execute(uri: "/admin/api/settings", method: .get) { res in
                #expect(res.status == .ok)
                let snap = try JSONDecoder().decode(WebAdminStateActor.SettingsSnapshot.self, from: Data(buffer: res.body))
                #expect(snap.revision == 2)
                #expect(snap.settings == pair.valid)
            }
        }
    }

    @Test("Overview surfaces iogpu.wired_limit_mb diagnostic fix, native_kernel_status badge, and live prefill progress")
    func overviewUMADiagnosticsKernelBadgeAndPrefill() async throws {
        let gib: Int64 = 1024 * 1024 * 1024
        let cappedHW = WebAdminHardwareSnapshot(
            physicalMemoryBytes: 32 * gib,
            recommendedWorkingSetBytes: 24 * gib,
            availableMemoryBytes: 20 * gib,
            wiredLimitMB: 16_384,
            gpu: WebAdminGPUDescriptor(chipModel: "Apple M5 Max", gpuName: "Apple M5 Max GPU", gpuArchitecture: "apple10", neuralAccelerators: true)
        )
        let h = try await makeInjectedServer(hardware: cappedHW)
        await h.state.updatePrefill(WebAdminPrefillProgress(
            id: "req-42",
            model: "org/mock-model",
            phase: "prefill",
            promptTokens: 4000,
            processedTokens: 1000,
            tokensPerSecond: 500.0
        ))

        try await h.app.test(.router) { client in
            try await client.execute(uri: "/admin/api/overview", method: .get) { res in
                #expect(res.status == .ok)
                let overview = try JSONDecoder().decode(WebAdminOverviewResponse.self, from: Data(buffer: res.body))
                #expect(overview.uma.wiredLimitCapped == true)
                #expect(overview.uma.ceilingGiB == 16.0)
                #expect(overview.uma.physicalGiB == 32.0)
                #expect(overview.uma.wiredLimitFixCommand.hasPrefix("sudo sysctl iogpu.wired_limit_mb="))
                #expect(overview.nativeKernelStatus.statusBadge == "native-metal-nax")
                #expect(overview.nativeKernelStatus.neuralAccelerators == true)
                #expect(overview.activePrefills.count == 1)
                #expect(overview.activePrefills[0].id == "req-42")
                #expect(overview.activePrefills[0].percent == 25.0)
                #expect(overview.activePrefills[0].etaSeconds == 6.0)
            }
        }
    }
}

extension WebAdminDashboard1336Tests {
    @Test("Privacy-first 365-day & hourly Usage Heatmap aggregates metrics and rejects prompt/PII fields")
    func usageHeatmapAggregationAndPrivacyGuard() async throws {
        let now = Date(timeIntervalSince1970: 1_770_000_000)
        let hw = WebAdminHardwareSnapshot(
            physicalMemoryBytes: 24 * 1024 * 1024 * 1024,
            recommendedWorkingSetBytes: 20 * 1024 * 1024 * 1024,
            availableMemoryBytes: 18 * 1024 * 1024 * 1024,
            wiredLimitMB: 0,
            gpu: WebAdminGPUDescriptor(chipModel: "Apple M4 Pro", gpuName: "Apple M4 Pro")
        )
        let h = try await makeInjectedServer(hardware: hw, now: now)
        let eventPayload = #"{"timestamp": 1770000000, "prompt_tokens": 1000, "completion_tokens": 200, "cached_tokens": 600, "duration_seconds": 4.0}"#
        let piiPayload = #"{"timestamp": 1770000000, "prompt_tokens": 10, "completion_tokens": 5, "cached_tokens": 0, "duration_seconds": 1.0, "prompt": "secret"}"#

        try await h.app.test(.router) { client in
            try await client.execute(
                uri: "/admin/api/heatmap/record",
                method: .post,
                headers: [.contentType: "application/json"],
                body: ByteBuffer(string: piiPayload)
            ) { res in
                #expect(res.status == .badRequest)
            }
            try await client.execute(
                uri: "/admin/api/heatmap/record",
                method: .post,
                headers: [.contentType: "application/json"],
                body: ByteBuffer(string: eventPayload)
            ) { res in
                #expect(res.status == .ok)
            }
            try await client.execute(uri: "/admin/api/heatmap?range=invalid", method: .get) { res in
                #expect(res.status == .badRequest)
            }
            try await client.execute(uri: "/admin/api/heatmap?range=365d", method: .get) { res in
                #expect(res.status == .ok)
                let map = try JSONDecoder().decode(WebAdminHeatmapResponse.self, from: Data(buffer: res.body))
                #expect(map.days.count == 365)
                #expect(map.hourly.count == 168)
                #expect(map.summary.totalRequests == 1)
                #expect(map.summary.totalTokens == 1200)
                #expect(map.summary.cachedTokens == 600)
                #expect(map.summary.cacheEfficiencyPercent == 60.0)
                #expect(map.summary.weightedTPS == 50.0)
            }
        }
    }

    @Test("Cache tier clear and offline Benchmark Runner execute E2E suites and reject invalid inputs")
    func cacheClearAndBenchmarkRunnerE2E() async throws {
        let h = try await makeFullServer()
        try await h.app.test(.router) { client in
            try await client.execute(
                uri: "/admin/api/cache/clear",
                method: .post,
                headers: [.contentType: "application/json"],
                body: ByteBuffer(string: #"{"tier": "hot"}"#)
            ) { res in
                #expect(res.status == .ok)
            }
            try await client.execute(
                uri: "/admin/api/cache/clear",
                method: .post,
                headers: [.contentType: "application/json"],
                body: ByteBuffer(string: #"{"tier": "bogus"}"#)
            ) { res in
                #expect(res.status == .badRequest)
            }
            try await client.execute(
                uri: "/admin/api/benchmarks/run",
                method: .post,
                headers: [.contentType: "application/json"],
                body: ByteBuffer(string: #"{"suite": "throughput", "max_tokens": 99999}"#)
            ) { res in
                #expect(res.status == .badRequest)
            }
            for suite in ["throughput", "long_context", "accuracy"] {
                try await client.execute(
                    uri: "/admin/api/benchmarks/run",
                    method: .post,
                    headers: [.contentType: "application/json"],
                    body: ByteBuffer(string: #"{"suite": "\#(suite)", "max_tokens": 16, "iterations": 1}"#)
                ) { res in
                    #expect(res.status == .ok, "suite \(suite) should succeed")
                    let report = try JSONDecoder().decode(WebAdminBenchmarkReport.self, from: Data(buffer: res.body))
                    #expect(report.suite.rawValue == suite)
                    #expect(!report.samples.isEmpty)
                    if suite == "accuracy" {
                        #expect(report.accuracyScore == 1.0)
                    }
                }
            }
            try await client.execute(uri: "/admin/api/benchmarks", method: .get) { res in
                #expect(res.status == .ok)
                let obj = try jsonObject(res.body)
                let runs = try #require(obj["runs"] as? [[String: Any]])
                #expect(runs.count == 3)
            }
        }
    }

    @Test("Per-message reasoning_effort from /admin/chat forwards to engine; 12-lang i18n parity and WCAG 4.5:1 contrast pass")
    func reasoningEffortForwardingI18nParityAndWCAGContrast() async throws {
        #expect(WebAdminI18n.locales.count == 12)
        #expect(WebAdminI18n.verifyParity().isEmpty)
        for pair in WebAdminContrast.verifiedPairs {
            let ratio = WebAdminContrast.contrastRatio(hexA: pair.foreground, hexB: pair.background)
            #expect(ratio >= pair.minimumRatio, "\(pair.name) contrast \(ratio) < \(pair.minimumRatio)")
        }

        let h = try await makeFullServer()
        let chatReq = #"{"model": "local", "reasoning_effort": "high", "messages": [{"role": "user", "content": "Explain UMA"}]}"#
        try await h.app.test(.router) { client in
            try await client.execute(
                uri: "/v1/chat/completions",
                method: .post,
                headers: [.contentType: "application/json"],
                body: ByteBuffer(string: chatReq)
            ) { res in
                #expect(res.status == .ok)
            }
        }
        let sent = try #require(await h.engine.lastRequest)
        #expect(sent.reasoningEffort == "high")
    }
}
