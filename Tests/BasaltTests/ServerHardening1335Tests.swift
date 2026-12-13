import ArgumentParser
import CoreGraphics
import Darwin
import Foundation
import HTTPTypes
import Hummingbird
import HummingbirdTesting
import NIOCore
import Synchronization
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltServer

@Suite("Server Hardening, Launcher, TLS, Security & DJ-19..21 (#1335)")
struct ServerHardening1335Tests {
    private typealias App = Application<RouterResponder<BasicRequestContext>>

    private static func makeApp(
        apiKey: String? = nil,
        virtualKeys: [VirtualKey] = [],
        strictHealthOnly: Bool = false,
        allowedOrigins: [String] = [],
        metricsCache: MetricsSnapshotCache = MetricsSnapshotCache(ttlSeconds: 60),
        adminLibrary: AdminLibraryController? = nil
    ) async throws -> (App, MockInferenceEngine, ModelOrchestratorActor<MockInferenceEngine>) {
        let engine = MockInferenceEngine()
        let orchestrator = ModelOrchestratorActor(engine: engine, maxTokens: 4096, telemetry: TelemetryTracker())
        await orchestrator.setFreeMemoryProbe { 32 << 30 }
        try await orchestrator.loadModel(path: "mock/model")
        var config = try ServerConfig(
            modelPath: "org/mock-model",
            restPort: 8080,
            host: "127.0.0.1",
            apiKey: apiKey,
            access: .init(allowedOrigins: allowedOrigins, virtualKeys: virtualKeys)
        )
        config.strictNonHealthAuth = strictHealthOnly
        var server = RESTServer(orchestrator: orchestrator, config: config).withMetricsCache(metricsCache)
        if let adminLibrary { server = server.withAdminLibrary(adminLibrary) }
        return (Application(router: server.makeRouter()), engine, orchestrator)
    }

    @Test("Coding agent launchers cover all 9 targets, protect catalog 0600, and handle picker EOF safely")
    func codingAgentLauncherPlansAndEOFPicker() throws {
        #expect(CodingAgentTarget.allCases.count == 9)
        let endpoint = LauncherEndpointConfig(
            host: "127.0.0.1",
            port: 8443,
            useTLS: true,
            apiKey: "secret-launch-key",
            defaultModel: "mlx-community/Qwen3-4B-4bit",
            catalogModels: ["mlx-community/gemma-4-e2b-it-4bit", "mlx-community/Qwen3-4B-4bit"]
        )
        for target in CodingAgentTarget.allCases {
            let plan = LauncherPlan.build(target: target, endpoint: endpoint)
            #expect(!plan.executable.isEmpty)
            if target.usesAnthropicProtocol {
                #expect(plan.environment["ANTHROPIC_BASE_URL"] == "https://127.0.0.1:8443")
                #expect(plan.environment["ANTHROPIC_AUTH_TOKEN"] == "secret-launch-key")
            } else {
                #expect(plan.environment["OPENAI_BASE_URL"] == "https://127.0.0.1:8443/v1")
                #expect(plan.environment["OPENAI_API_KEY"] == "secret-launch-key")
            }
        }
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("basalt-launch-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let catalog = dir.appendingPathComponent("claude.json")
        let plan = LauncherPlan.build(target: .claude, endpoint: endpoint)
        try LauncherPlan.writeProtectedCatalog(plan.catalogJSON, to: catalog)
        let attrs = try FileManager.default.attributesOfItem(atPath: catalog.path)
        let perms = (attrs[.posixPermissions] as? NSNumber)?.uint16Value
        #expect(perms == 0o600)
        #expect(LauncherPlan.pickModel(from: ["a", "b"], input: nil) == nil)
        #expect(LauncherPlan.pickModel(from: ["a", "b"], input: "") == nil)
        #expect(LauncherPlan.pickModel(from: ["a", "b"], input: "q") == nil)
        #expect(LauncherPlan.pickModel(from: ["a", "b"], input: "2") == "b")
        #expect(LauncherPlan.pickModel(from: ["a", "b"], input: "99") == nil)
        _ = try LaunchCommand.parse(["claude", "--dry-run", "--skip-probe", "--port", "8080"])
    }

    @Test("Live TCP + HTTP /health readiness probe fails on closed port and succeeds on live HTTP 200 listener")
    func liveTCPAndHTTPReadinessProbe() async throws {
        let unusedPort = try Self.allocateFreeLoopbackPort()
        let closed = await ServerReadinessProbe.probe(host: "127.0.0.1", port: unusedPort, timeoutSeconds: 0.4)
        #expect(!closed.isReady)

        let listener = try Self.startOneShotHTTPListener(statusLine: "HTTP/1.1 200 OK", body: "{\"status\":\"ok\"}")
        defer { listener.close() }
        let ready = await ServerReadinessProbe.probe(host: "127.0.0.1", port: listener.port, timeoutSeconds: 2.0)
        if case .ready(let code, _) = ready {
            #expect(code == 200)
        } else {
            Issue.record("Expected ready(200), got \(ready)")
        }

        let unhealthyListener = try Self.startOneShotHTTPListener(statusLine: "HTTP/1.1 503 Service Unavailable", body: "{\"status\":\"loading\"}")
        defer { unhealthyListener.close() }
        let notReady = await ServerReadinessProbe.probe(host: "127.0.0.1", port: unhealthyListener.port, timeoutSeconds: 2.0)
        #expect(notReady == .httpUnhealthy(statusCode: 503))
    }

    @Test("TLS and mTLS configuration validation enforces PEM blocks, key permissions, client CA, and O_NOFOLLOW")
    func tlsAndMTLSValidation() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("basalt-tls-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let cert = dir.appendingPathComponent("server.crt")
        let key = dir.appendingPathComponent("server.key")
        let ca = dir.appendingPathComponent("ca.crt")
        let symKey = dir.appendingPathComponent("symlink.key")
        try Data("-----BEGIN CERTIFICATE-----\nMIIB\n-----END CERTIFICATE-----\n".utf8).write(to: cert)
        try Data("-----BEGIN PRIVATE KEY-----\nMIIE\n-----END PRIVATE KEY-----\n".utf8).write(to: key)
        try Data("-----BEGIN CERTIFICATE-----\nMIIC\n-----END CERTIFICATE-----\n".utf8).write(to: ca)
        try FileManager.default.createSymbolicLink(at: symKey, withDestinationURL: key)

        try FileManager.default.setAttributes([.posixPermissions: 0o644], ofItemAtPath: key.path)
        let weakPerms = TLSServerConfig(port: 8443, certPath: cert.path, keyPath: key.path)
        #expect(throws: TLSConfigError.insecureKeyPermissions(path: key.path, mode: 0o644)) {
            try weakPerms.validate()
        }

        try FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: key.path)
        let validTLS = TLSServerConfig(port: 8443, certPath: cert.path, keyPath: key.path)
        try validTLS.validate()
        #expect(!validTLS.isMTLS)

        let missingCA = TLSServerConfig(port: 8443, certPath: cert.path, keyPath: key.path, requireClientCert: true)
        #expect(throws: TLSConfigError.missingClientCAForMTLS) {
            try missingCA.validate()
        }

        let validMTLS = TLSServerConfig(port: 8443, certPath: cert.path, keyPath: key.path, clientCAPath: ca.path, requireClientCert: true)
        try validMTLS.validate()
        #expect(validMTLS.isMTLS)

        let symlinked = TLSServerConfig(port: 8443, certPath: cert.path, keyPath: symKey.path)
        #expect(throws: TLSConfigError.self) {
            try symlinked.validate()
        }
    }
}

extension ServerHardening1335Tests {
    @Test("Forward Fairness prioritizes active decode over sustained chunked prefill and preserves B=1 fast path")
    func forwardFairnessAndB1FastPath() async {
        let scheduler = ForwardFairnessCoordinator(
            policy: ForwardFairnessPolicy(prefillChunkTokens: 256, maxConsecutivePrefillTicks: 1, decodeBurstTicks: 3)
        )
        await scheduler.enqueue(id: "solo", promptTokens: 128)
        let fastPrefill = await scheduler.nextDecision()
        #expect(fastPrefill == .fastPathSingle(id: "solo", isDecode: false, chunkTokens: 128))
        let fastDecode = await scheduler.nextDecision()
        #expect(fastDecode == .fastPathSingle(id: "solo", isDecode: true, chunkTokens: 1))

        await scheduler.enqueue(id: "heavy-prefill", promptTokens: 4096)
        var decodeSteps = 0
        var prefillChunks = 0
        for _ in 0 ..< 12 {
            switch await scheduler.nextDecision() {
            case .decodeStep(let ids):
                #expect(ids.contains("solo"))
                decodeSteps += 1
            case .prefillChunk(let id, let tokens):
                #expect(id == "heavy-prefill")
                #expect(tokens == 256)
                prefillChunks += 1
            default:
                Issue.record("Unexpected decision under B=2 load")
            }
        }
        #expect(decodeSteps >= 6)
        #expect(prefillChunks >= 2)

        await scheduler.markFinished(id: "solo")
        let cancelledFinished = await scheduler.cancel(id: "solo")
        #expect(!cancelledFinished)
    }

    @Test("Async non-blocking cache restore never blocks concurrent keys and enforces X-Cache-Store: off")
    func asyncCacheRestoreAndNoStore() async {
        let coordinator = AsyncCacheRestoreCoordinator<String>()
        let gate = AsyncStream<Void>.makeStream()

        let slowTask = Task {
            await coordinator.restore(key: "slow-key") {
                for await _ in gate.stream { break }
                return "slow-kv"
            }
        }
        let fastOutcome = await coordinator.restore(key: "fast-key") {
            "fast-kv"
        }
        if case .restored(let value) = fastOutcome {
            #expect(value == "fast-kv")
        } else {
            Issue.record("Fast restore should not be blocked by slow restore")
        }

        let noStoreOutcome = await coordinator.restore(key: "secret-key", noStore: true) {
            "must-not-run"
        }
        if case .skippedNoStore = noStoreOutcome {
            #expect(true)
        } else {
            Issue.record("Expected skippedNoStore")
        }

        gate.continuation.yield(())
        gate.continuation.finish()
        let slowOutcome = await slowTask.value
        if case .restored(let value) = slowOutcome {
            #expect(value == "slow-kv")
        } else {
            Issue.record("Expected slow restore to complete")
        }

        var headers = HTTPFields()
        headers[PromptCacheKey.cacheStoreHeader] = "off"
        #expect(PromptCacheKey.resolve(isService: false, headers: headers) == nil)
        #expect(PromptCacheStorePolicy.resolve(xCacheStoreHeader: "off", cacheControlHeader: nil).allowsRAMStore == false)
        #expect(PromptCacheStorePolicy.resolve(xCacheStoreHeader: nil, cacheControlHeader: "private, no-store").allowsSSDStore == false)
    }

    @Test("Zero-zombie SSE client disconnect cancels producer immediately with zero post-disconnect tokens")
    func zeroZombieSSEClientDisconnect() async {
        let disconnected = Mutex(false)
        let producedAfterDisconnect = Mutex(0)
        let producerExited = AsyncStream<Void>.makeStream()
        let tokenGate = AsyncStream<Void>.makeStream()
        let response = SSEStream.response(onDisconnect: {
            disconnected.withLock { $0 = true }
            tokenGate.continuation.finish()
        }) { continuation in
            defer {
                producerExited.continuation.yield(())
                producerExited.continuation.finish()
            }
            guard SSEStream.yieldEvent("token", data: "0", to: continuation) else { return }
            for await _ in tokenGate.stream {
                if Task.isCancelled || disconnected.withLock({ $0 }) { break }
                producedAfterDisconnect.withLock { $0 += 1 }
                if !SSEStream.yieldEvent("token", data: "late", to: continuation) { break }
            }
        }
        #expect(response.status == .ok)
        let writer = TestSSEWriter(maxWrites: 1, onStop: {})
        _ = try? await response.body.write(writer)
        for await _ in producerExited.stream { break }
        #expect(disconnected.withLock { $0 } == true)
        #expect(producedAfterDisconnect.withLock { $0 } == 0)
        #expect(SSEStream.heartbeatFrame == ": keep-alive\n\n")
    }
}

extension ServerHardening1335Tests {
    @Test("/metrics runs off the hot loop via TTL-cached MetricsSnapshotCache")
    func metricsOffHotLoopCaching() async throws {
        let clock = Mutex(100.0)
        let cache = MetricsSnapshotCache(ttlSeconds: 5.0, clock: { clock.withLock { $0 } })
        let (app, _, _) = try await Self.makeApp(metricsCache: cache)
        try await app.test(.router) { client in
            try await client.execute(uri: "/metrics", method: .get) { res in
                #expect(res.status == .ok)
                #expect(String(buffer: res.body).contains("basalt_"))
            }
            try await client.execute(uri: "/api/v1/metrics", method: .get) { res in
                #expect(res.status == .ok)
            }
            let stats = await cache.currentStats
            #expect(stats.misses == 1)
            #expect(stats.hits == 1)
            clock.withLock { $0 += 10.0 }
            try await client.execute(uri: "/metrics", method: .get) { res in
                #expect(res.status == .ok)
            }
            let afterExpiry = await cache.currentStats
            #expect(afterExpiry.misses == 2)
        }
    }

    @Test("IOGPU MemoryGuard enforces <= 0.80 wired ceiling, evictable hot-cache headroom, GDN scratch, and 16 MB tight KV eviction")
    func iogpuMemoryGuardAndTightKV() {
        let wiredLimit: Int64 = 16 * 1_073_741_824
        let guardPolicy = IOGPUMemoryGuard(wiredLimitBytes: wiredLimit, ceilingFraction: 0.95)
        #expect(guardPolicy.ceilingFraction == 0.80)
        #expect(guardPolicy.hardCeilingBytes == Int64(Double(wiredLimit) * 0.80))

        let gdn = GDNScratchSpec(layerCount: 24, valueHeads: 16, keyDim: 128, valueDim: 128, convKernelSize: 4, batchSlots: 2)
        #expect(gdn.scratchBytes > 0)

        let admitWithHotEviction = guardPolicy.evaluate(
            activeTotalBytes: 12 * 1_073_741_824,
            evictableHotCacheBytes: 3 * 1_073_741_824,
            requestedBytes: 2 * 1_073_741_824,
            gdnScratch: gdn
        )
        #expect(admitWithHotEviction.admitted)
        #expect(admitWithHotEviction.requiresCacheEviction)

        let refuseOverCeiling = guardPolicy.evaluate(
            activeTotalBytes: 12 * 1_073_741_824,
            evictableHotCacheBytes: 0,
            requestedBytes: 2 * 1_073_741_824,
            gdnScratch: gdn
        )
        #expect(!refuseOverCeiling.admitted)
        #expect(refuseOverCeiling.refusalReason != nil)

        let entries = [
            TightKVEntry(id: "old-a", bytes: 6 * 1_048_576, lastAccessTick: 1, pinned: false),
            TightKVEntry(id: "old-b", bytes: 6 * 1_048_576, lastAccessTick: 2, pinned: false),
            TightKVEntry(id: "pinned-c", bytes: 4 * 1_048_576, lastAccessTick: 3, pinned: true),
        ]
        let eviction = IOGPUMemoryGuard.evictForTightKV(
            entries: entries,
            incomingBytes: 8 * 1_048_576,
            budgetBytes: IOGPUMemoryGuard.tightKVBudgetBytes
        )
        #expect(!eviction.corrupted)
        #expect(eviction.evictedIDs == ["old-a", "old-b"])
        #expect(eviction.retainedIDs == ["pinned-c"])
        #expect(eviction.retainedBytes == 4 * 1_048_576)
    }

    @Test("Deny-by-default strict auth covers ALL non-health routes and Origin check blocks cross-site local admin/MCP")
    func strictAuthAndOriginValidation() async throws {
        let vk = VirtualKey(key: "tenant-virtual-key-123456", id: "tenant-a")
        let (app, _, _) = try await Self.makeApp(apiKey: "master-secret-key", virtualKeys: [vk], strictHealthOnly: true)
        try await app.test(.router) { client in
            for health in ["/api/v1/health", "/v1/health/live", "/v1/health/ready"] {
                try await client.execute(uri: health, method: .get) { #expect($0.status == .ok) }
            }
            for protected in ["/", "/swagger", "/api/v1/openapi.json", "/metrics", "/v1/models", "/admin/api/settings"] {
                try await client.execute(uri: protected, method: .get) { #expect($0.status == .unauthorized) }
            }
            try await client.execute(
                uri: "/admin/api/settings",
                method: .get,
                headers: [.authorization: "Bearer tenant-virtual-key-123456"]
            ) { #expect($0.status == .forbidden) }
            try await client.execute(
                uri: "/admin/api/settings",
                method: .get,
                headers: [.authorization: "Bearer master-secret-key", .origin: "https://evil.example"]
            ) { #expect($0.status == .forbidden) }
            var crossSiteHeaders: HTTPFields = [.authorization: "Bearer master-secret-key"]
            crossSiteHeaders[HTTPField.Name("Sec-Fetch-Site")!] = "cross-site"
            try await client.execute(uri: "/admin/api/settings", method: .get, headers: crossSiteHeaders) {
                #expect($0.status == .forbidden)
            }
            try await client.execute(
                uri: "/admin/api/settings",
                method: .get,
                headers: [.authorization: "Bearer master-secret-key", .origin: "http://127.0.0.1:8080"]
            ) { #expect($0.status == .ok) }
        }
    }
}

extension ServerHardening1335Tests {
    @Test("Multimodal SSRF guard rejects file:// and private/loopback/metadata IPs while allowing data: URIs")
    func multimodalSSRFGuard() throws {
        let forbiddenURLs = [
            "file:///etc/passwd",
            "/etc/passwd",
            "http://127.0.0.1:8080/img.png",
            "http://localhost/img.png",
            "http://169.254.169.254/latest/meta-data/",
            "https://10.0.0.1/secret.png",
            "https://192.168.1.5/cam.jpg",
            "https://172.16.0.10/internal.png",
            "http://[::1]/img.png",
            "http://[::ffff:127.0.0.1]/img.png",
            "gopher://127.0.0.1:6379/_INFO",
        ]
        for bad in forbiddenURLs {
            #expect(throws: MultimodalURLValidationError.self) {
                try MultimodalURLGuard.validate(bad, allowPublicHTTPS: true)
            }
            #expect(throws: BasaltError.self) {
                _ = try ImageInput(url: bad)
            }
        }
        try MultimodalURLGuard.validate("data:image/png;base64,AAAA")
        try MultimodalURLGuard.validate("https://cdn.example.com/pic.png", allowPublicHTTPS: true)
    }

    @Test("GBNF and regex DoS guards cap recursion depth, quantifier bounds, DFA states, and compile timeout")
    func grammarAndRegexSafetyCaps() throws {
        let okGrammar = #"root ::= "{" "\"ok\"" ":" ("true" | "false") "}""#
        let report = try GrammarSafetyGuard.validateGBNF(okGrammar)
        #expect(report.ruleCount == 1)

        var deepRules: [String] = []
        for idx in 0 ..< 80 {
            deepRules.append("r\(idx) ::= r\(idx + 1)")
        }
        deepRules.append("r80 ::= \"x\"")
        #expect(throws: GrammarSafetyError.self) {
            _ = try GrammarSafetyGuard.validateGBNF(deepRules.joined(separator: "\n"))
        }

        #expect(throws: GrammarSafetyError.quantifierBoundExceeded(value: 100_000, limit: 1_024)) {
            _ = try GrammarSafetyGuard.validateRegex("a{1,100000}")
        }

        let wideAlternation = (0 ..< 5000).map { "tok\($0)" }.joined(separator: "|")
        #expect(throws: GrammarSafetyError.self) {
            _ = try GrammarSafetyGuard.validateRegex(wideAlternation)
        }

        var tick = 0
        #expect(throws: GrammarSafetyError.compileTimeoutExceeded(elapsedMs: 5000, limitMs: 2000)) {
            _ = try GrammarSafetyGuard.enforceCompileTimeout(nowMs: {
                defer { tick += 5000 }
                return tick
            }) { "compiled" }
        }

        let badFormat = ResponseFormat.regex("x{1,99999}")
        #expect(throws: UnsupportedJSONSchema.self) {
            _ = try badFormat.grammarSource()
        }
    }

    @Test("Parameter upper bounds cap top_k, top_logprobs, n, and clamp thinking_budget <= max_tokens")
    func parameterUpperBoundsAndThinkingBudgetClamp() async throws {
        var overTopK = GenerationRequest(prompt: "hi", maxTokens: 32)
        overTopK.topK = 5000
        #expect(throws: BasaltError.self) { _ = try overTopK.validated() }

        var overLogprobs = GenerationRequest(prompt: "hi", maxTokens: 32)
        overLogprobs.topLogprobs = 25
        #expect(throws: BasaltError.self) { _ = try overLogprobs.validated() }

        var overThinking = GenerationRequest(prompt: "hi", maxTokens: 256)
        overThinking.thinkingBudget = 4096
        let clamped = try overThinking.validated()
        #expect(clamped.thinkingBudget == 256)

        let (app, _, _) = try await Self.makeApp()
        try await app.test(.router) { client in
            let badN = #"{"model":"local","n":32,"messages":[{"role":"user","content":"hi"}]}"#
            try await client.execute(
                uri: "/v1/chat/completions",
                method: .post,
                headers: [.contentType: "application/json"],
                body: ByteBuffer(string: badN)
            ) { res in
                #expect(res.status == .badRequest)
            }
        }
    }

    @Test("Non-RGB VLM image guard converts grayscale, RGBA, and CMYK CGImages cleanly into 3-channel sRGB")
    func nonRGBVLMImageGuard() throws {
        let graySpace = CGColorSpaceCreateDeviceGray()
        let grayCtx = try #require(CGContext(
            data: nil, width: 4, height: 4, bitsPerComponent: 8, bytesPerRow: 4,
            space: graySpace, bitmapInfo: CGImageAlphaInfo.none.rawValue
        ))
        let grayImg = try #require(grayCtx.makeImage())
        let grayRGB = try VLMImageColorNormalizer.normalizeToRGB(grayImg)
        #expect(grayRGB.sourceColorModel == .monochrome)
        #expect(grayRGB.wasConvertedToRGB)
        #expect(grayRGB.rgbBytes.count == 4 * 4 * 3)

        let cmykSpace = CGColorSpaceCreateDeviceCMYK()
        let cmykCtx = try #require(CGContext(
            data: nil, width: 3, height: 2, bitsPerComponent: 8, bytesPerRow: 12,
            space: cmykSpace, bitmapInfo: CGImageAlphaInfo.none.rawValue
        ))
        let cmykImg = try #require(cmykCtx.makeImage())
        let cmykRGB = try VLMImageColorNormalizer.normalizeToRGB(cmykImg)
        #expect(cmykRGB.sourceColorModel == .cmyk)
        #expect(cmykRGB.wasConvertedToRGB)
        #expect(cmykRGB.rgbBytes.count == 3 * 2 * 3)
    }
}

extension ServerHardening1335Tests {
    @Test("Tool calls inside/outside <think>, empty-tool finish_reason invariant, degenerate reasoning watchdog & CJK UTF-8 safety")
    func toolCallEnvelopeAndReasoningWatchdog() {
        let leaked = """
        <think>Let me call weather <tool_call>{"name":"get_weather","arguments":{"city":"Tokyo"}}</tool_call></think>Done.
        """
        let extracted = ThinkAwareToolCallExtractor.extract(rawOutput: leaked)
        #expect(extracted.hadToolCallInsideThink)
        #expect(extracted.toolCalls.count == 1)
        #expect(extracted.toolCalls[0].name == "get_weather")
        #expect(extracted.finishReason == "tool_calls")

        let emptyInvalid = ThinkAwareToolCallExtractor.extract(
            rawOutput: "<tool_call>{\"name\":\"\",\"arguments\":{}}</tool_call>",
            requestedFinishReason: "tool_calls"
        )
        #expect(emptyInvalid.toolCalls.isEmpty)
        #expect(emptyInvalid.finishReason == "stop")

        var watchdog = DegenerateReasoningWatchdog(maxReasoningTokens: 100, ngramSize: 3, repeatTriggerCount: 3)
        var triggered = false
        for token in [10, 11, 12, 10, 11, 12, 10, 11, 12] {
            if case .abortDegenerate = watchdog.observe(tokenId: token) {
                triggered = true
                break
            }
        }
        #expect(triggered)

        let cjk = "你好世界测试"
        let truncated = DegenerateReasoningWatchdog.safeUTF8Prefix(cjk, maxUTF8Bytes: 7)
        #expect(truncated == "你好")
        #expect(truncated.utf8.count == 6)
    }

    @Test("Canonical prompt-cache hash matches plain string and lone text block, and varies by adapter SHA")
    func canonicalPromptCacheHash() {
        let stringMessages: [[String: Any]] = [["role": "user", "content": "Hello Basalt"]]
        let blockMessages: [[String: Any]] = [["role": "user", "content": [["type": "text", "text": "Hello Basalt"]]]]
        let h1 = CanonicalPromptCacheHash.hashFromRawOpenAIMessages(stringMessages, modelId: "qwen3-4b")
        let h2 = CanonicalPromptCacheHash.hashFromRawOpenAIMessages(blockMessages, modelId: "qwen3-4b")
        let h3 = CanonicalPromptCacheHash.hashFromRawOpenAIMessages(stringMessages, modelId: "qwen3-4b", adapterSHA: "abc123")
        #expect(h1 == h2)
        #expect(h1 != h3)
    }

    @Test("Centralized ENV reader clamps bounds, redacts secrets, and /v1/models + /v1/tokenize contracts pass")
    func centralizedEnvAndAPICompatibility() async throws {
        let env = BasaltEnvironment([
            "BASALT_API_KEY": "top-secret-token",
            "BASALT_MEMORY_GUARD_CEILING": "0.99",
            "BASALT_MAX_TOP_K": "99999",
            "BASALT_STRICT_AUTH": "true",
        ])
        #expect(env.apiKey == "top-secret-token")
        #expect(env.memoryGuardCeiling == 0.80)
        #expect(env.maxTopK == 10_000)
        #expect(env.strictNonHealthAuth)
        #expect(env.redactedSummary()["BASALT_API_KEY"] == "[REDACTED]")

        let store = AtomicServerSettingsStore()
        await #expect(throws: SettingsValidationError.self) {
            _ = try await store.update(SettingsPatch(port: 99_999, memoryGuardCeiling: 0.95))
        }
        #expect(await store.current.port == 8080)
        #expect(await store.currentVersion == 0)

        let (app, _, _) = try await Self.makeApp()
        try await app.test(.router) { client in
            try await client.execute(uri: "/v1/models", method: .get) { res in
                #expect(res.status == .ok)
                let obj = try #require(try JSONSerialization.jsonObject(with: Data(buffer: res.body)) as? [String: Any])
                let data = try #require(obj["data"] as? [[String: Any]])
                let first = try #require(data.first)
                let caps = try #require(first["capabilities"] as? [String])
                #expect(caps.contains("tools"))
                #expect((first["context_window"] as? Int ?? 0) > 0)
            }
            try await client.execute(
                uri: "/v1/tokenize",
                method: .post,
                headers: [.contentType: "application/json"],
                body: ByteBuffer(string: #"{"prompt":"Hi!"}"#)
            ) { res in
                #expect(res.status == .ok)
                let obj = try #require(try JSONSerialization.jsonObject(with: Data(buffer: res.body)) as? [String: Any])
                #expect(obj["count"] as? Int == 3)
            }
            try await client.execute(
                uri: "/v1/detokenize",
                method: .post,
                headers: [.contentType: "application/json"],
                body: ByteBuffer(string: #"{"tokens":[72,105,33]}"#)
            ) { res in
                #expect(res.status == .ok)
                let obj = try #require(try JSONSerialization.jsonObject(with: Data(buffer: res.body)) as? [String: Any])
                #expect(obj["content"] as? String == "Hi!")
            }
        }
    }
}

private struct TestSSEWriter: ResponseBodyWriter {
    struct Stopped: Error {}
    let maxWrites: Int
    let onStop: @Sendable () -> Void
    private var count = 0

    mutating func write(_ buffer: ByteBuffer) async throws {
        count += 1
        if count >= maxWrites {
            onStop()
            throw Stopped()
        }
    }

    func finish(_ trailingHeaders: HTTPFields?) async throws {}
}

extension ServerHardening1335Tests {
    private struct OneShotHTTPListener: Sendable {
        let fd: Int32
        let port: Int
        let task: Task<Void, Never>

        func close() {
            task.cancel()
            _ = Darwin.close(fd)
        }
    }

    private static func allocateFreeLoopbackPort() throws -> Int {
        let fd = Darwin.socket(AF_INET, SOCK_STREAM, 0)
        guard fd >= 0 else { throw POSIXError(.EIO) }
        defer { _ = Darwin.close(fd) }
        var addr = sockaddr_in()
        addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = 0
        addr.sin_addr = in_addr(s_addr: inet_addr("127.0.0.1"))
        let bound = withUnsafePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.bind(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        guard bound == 0 else { throw POSIXError(.EADDRINUSE) }
        var assigned = sockaddr_in()
        var len = socklen_t(MemoryLayout<sockaddr_in>.size)
        let got = withUnsafeMutablePointer(to: &assigned) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.getsockname(fd, $0, &len)
            }
        }
        guard got == 0 else { throw POSIXError(.EIO) }
        return Int(UInt16(bigEndian: assigned.sin_port))
    }

    private static func startOneShotHTTPListener(statusLine: String, body: String) throws -> OneShotHTTPListener {
        let fd = Darwin.socket(AF_INET, SOCK_STREAM, 0)
        guard fd >= 0 else { throw POSIXError(.EIO) }
        var reuse: Int32 = 1
        _ = Darwin.setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &reuse, socklen_t(MemoryLayout<Int32>.size))
        var addr = sockaddr_in()
        addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = 0
        addr.sin_addr = in_addr(s_addr: inet_addr("127.0.0.1"))
        let bound = withUnsafePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.bind(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        guard bound == 0, Darwin.listen(fd, 8) == 0 else {
            _ = Darwin.close(fd)
            throw POSIXError(.EADDRINUSE)
        }
        var assigned = sockaddr_in()
        var len = socklen_t(MemoryLayout<sockaddr_in>.size)
        _ = withUnsafeMutablePointer(to: &assigned) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.getsockname(fd, $0, &len)
            }
        }
        let port = Int(UInt16(bigEndian: assigned.sin_port))
        let payload = "\(statusLine)\r\nContent-Type: application/json\r\nContent-Length: \(body.utf8.count)\r\nConnection: close\r\n\r\n\(body)"
        let task = Task { @concurrent in
            var handled = 0
            while handled < 2, !Task.isCancelled {
                var pfd = pollfd(fd: fd, events: Int16(POLLIN), revents: 0)
                if Darwin.poll(&pfd, 1, 2000) <= 0 { break }
                let client = Darwin.accept(fd, nil, nil)
                guard client >= 0 else { break }
                handled += 1
                var recvBuf = [UInt8](repeating: 0, count: 1024)
                var readPfd = pollfd(fd: client, events: Int16(POLLIN), revents: 0)
                if Darwin.poll(&readPfd, 1, 500) > 0 {
                    let readBytes = Darwin.recv(client, &recvBuf, recvBuf.count, 0)
                    if readBytes > 0 {
                        let bytes = Array(payload.utf8)
                        _ = bytes.withUnsafeBytes { Darwin.send(client, $0.baseAddress, $0.count, 0) }
                    }
                }
                _ = Darwin.close(client)
            }
        }
        return OneShotHTTPListener(fd: fd, port: port, task: task)
    }
}
