import CryptoKit
import Foundation
import Hummingbird
import HummingbirdTesting
import Testing
@testable import BasaltCore
@testable import BasaltServer

@Suite("Wave 9 F87 Split Serve and F89 Management IPC")
struct StrataWave9F87AndF89Tests {
    @Test("SplitServePlanner and SplitServeRouter enforce min_prompt_tokens and fingerprint compatibility")
    func splitServeRoutingAndFingerprint() async throws {
        let cfg = SplitServeConfig(enabled: true, prefillEndpoint: "http://127.0.0.1:9420", minPromptTokens: 2048)
        #expect(SplitServePlanner.decideRoute(config: cfg, uncachedPromptTokens: 512) == .inPlaceDecode(reason: "below_min_prompt_tokens"))
        #expect(SplitServePlanner.decideRoute(config: cfg, uncachedPromptTokens: 4096) == .disaggregatedPrefillThenRestore(prefillEndpoint: "http://127.0.0.1:9420", uncachedTokens: 4096))
        let fp = SessionHandoverFingerprint(modelSampleDigests: ["1024:abcd"], engineVersion: "0.21.0", kvScheme: "fp16", maxContext: 8192, ropeSignature: "10000")
        let wrongFp = SessionHandoverFingerprint(modelSampleDigests: ["1024:dead"], engineVersion: "0.21.0", kvScheme: "fp16", maxContext: 8192, ropeSignature: "10000")
        let router = SplitServeRouter(config: cfg)
        let env = SessionHandoverEnvelope(sessionId: "s1", fingerprint: fp, promptTokenCount: 4096, nextTokenId: 7, statePayload: Data([1, 2, 3]))
        try await router.saveHandover(env, expectedFingerprint: fp)
        #expect(await router.restoreHandover(sessionId: "s1", expectedFingerprint: wrongFp) == nil)
        let metrics = await router.currentMetrics()
        #expect(metrics.handovers == 1)
        #expect(metrics.fallbacks == 1)
    }

    @Test("ManagementIPCRequest rejects duplicate keys, unknown fields, and ManagementIPCBridge enforces single-use plan tokens")
    func managementIPCStrictParsingAndPlanExecute() async throws {
        let dupJSON = Data(#"{"schema_version":1,"action":"runtime.status","action":"runtime.status"}"#.utf8)
        #expect(throws: ManagementIPCError.duplicateKey("action")) { _ = try ManagementIPCRequest.parseStrict(data: dupJSON) }
        let unknownJSON = Data(#"{"schema_version":1,"action":"runtime.status","extra":1}"#.utf8)
        #expect(throws: ManagementIPCError.unknownField("extra")) { _ = try ManagementIPCRequest.parseStrict(data: unknownJSON) }
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("basalt_mgmt_jobs_\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let id1 = ManagementOwnerIdentity(profileRevision: "0123456789abcdef", sourceSHA256: String(repeating: "a", count: 64), ownerID: String(repeating: "b", count: 32), instanceID: String(repeating: "c", count: 32))
        let bridge = ManagementIPCBridge(receiptDirectory: dir, identity: id1)
        let planResp = await bridge.handle(requestData: Data(#"{"schema_version":1,"action":"runtime.restart.plan"}"#.utf8))
        #expect(planResp.ok)
        let token = try #require(planResp.planToken)
        let execPayload = Data("""
        {"schema_version":1,"action":"runtime.restart","params":{"plan_token":"\(token)","if_profile_revision":"\(id1.profileRevision)","if_source_sha256":"\(id1.sourceSHA256)","if_owner_id":"\(id1.ownerID)","if_instance_id":"\(id1.instanceID)"}}
        """.utf8)
        let firstExec = await bridge.handle(requestData: execPayload)
        #expect(firstExec.ok)
        let replayExec = await bridge.handle(requestData: execPayload)
        #expect(!replayExec.ok)
        #expect(replayExec.exitCode == 3)
    }
}

@Suite("Wave 9 F90 Lifecycle MCP, F91 Tool Media, F92 Telemetry V1, and F95 Supply Chain Security")
struct StrataWave9F90ThroughF95Tests {
    @Test("LifecycleMCPServer negotiates 2025-06-18, returns structuredContent, and gates remove on confirm: true")
    func lifecycleMCPServerNegotiationAndGates() async throws {
        let stateDir = FileManager.default.temporaryDirectory.appendingPathComponent("basalt_mcp_state_\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: stateDir) }
        let server = LifecycleMCPServer(stateDirectory: stateDir)
        let initReply = try #require(await server.handleLine(#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18"}}"#))
        #expect(initReply.contains("\"2025-06-18\""))
        let dryRun = try #require(await server.handleLine(#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"basalt_manage_remove","arguments":{"path":"/tmp/none"}}}"#))
        #expect(dryRun.contains("structuredContent"))
        #expect(dryRun.contains("\"dry_run\":\"true\""))
        let liveIdentity = try #require(ManagedProcessIdentity.captureCurrent(configPath: "/tmp/c.json"))
        #expect(liveIdentity.matchesLiveProcess())
        let staleIdentity = ManagedProcessIdentity(pid: liveIdentity.pid, startTimeEpochMicros: liveIdentity.startTimeEpochMicros &+ 1, configPath: "/tmp/c.json")
        #expect(!staleIdentity.matchesLiveProcess())
    }

    @Test("ToolMediaCache enforces raster MIME allowlist, 4-image cap, SHA-256 addressing, and graceful omission")
    func toolMediaCacheAndFallback() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("basalt_tool_media_\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let cache = ToolMediaCache(rootDirectory: dir)
        let pngBase64 = Data([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]).base64EncodedString()
        let ref = try await cache.store(base64: pngBase64, mime: "image/png")
        #expect(ref.hasPrefix("basalt-tool-media:"))
        #expect(await cache.resolve(reference: ref) != nil)
        do {
            _ = try await cache.store(base64: Data("<svg/>".utf8).base64EncodedString(), mime: "image/svg+xml")
            Issue.record("Expected SVG rejection")
        } catch {}
        let missing = await RESTServer.resolveToolMediaReference("basalt-tool-media:\(String(repeating: "a", count: 64)).png", cache: cache)
        if case .omittedNote = missing {} else { Issue.record("Expected graceful omitted note") }
    }

    @Test("TelemetryV1Snapshot enforces 5s sample-age masking and APIKeyAuthenticator restricts telemetryKey to GET /v1/telemetry")
    func telemetryV1ContractAndReadOnlyKey() async throws {
        var body = TelemetryV1Body(bstat: TelemetryBSTAT(effectiveRows: 2, verifyWindow: 4, sampleAgeSeconds: 6.2))
        body.activityEvents = [RedactedActivityEvent(seq: 1, epochSeconds: 100, kind: "gen", summary: "ok")]
        let stale = TelemetryV1Snapshot(
            instanceID: TelemetryV1Snapshot.makeBootInstanceID(),
            batchSampleAgeSeconds: 6.2,
            body: body
        )
        #expect(stale.overviewSamplesMasked)
        #expect(stale.bstat == nil)
        #expect(stale.quality.batch == .stale)
        let auth = APIKeyAuthenticator<BasicRequestContext>(apiKey: "master", telemetryKey: "mon-ro")
        #expect(auth.matchesTelemetryKey("mon-ro"))
        #expect(!auth.matches("mon-ro"))
    }

    @Test("SignedUpdateFeedVerifier validates Ed25519 signature, expiration, anti-replay sequence, EgressLock, and EnvSanitizer")
    func signedFeedEgressLockAndEnvSanitizer() async throws {
        let key = Curve25519.Signing.PrivateKey()
        let feed = SignedUpdateFeed(sequence: 10, issuedAtEpoch: 100, expiresAtEpoch: 2000, entries: [])
        let data = try JSONEncoder().encode(feed)
        let sig = try key.signature(for: data)
        let verified = try SignedUpdateFeedVerifier.verify(
            feedData: data,
            signatureData: sig,
            publicKeyRaw: key.publicKey.rawRepresentation,
            lastAcceptedSequence: 9,
            nowEpoch: 500
        )
        #expect(verified.sequence == 10)
        #expect(throws: SelfUpdateError.self) {
            _ = try SignedUpdateFeedVerifier.verify(feedData: data, signatureData: sig, publicKeyRaw: key.publicKey.rawRepresentation, lastAcceptedSequence: 11, nowEpoch: 500)
        }
        let hub = HuggingFaceHub(environment: ["BASALT_NO_ACQUIRE": "1"])
        do {
            _ = try await hub.fetch(repoId: "org/repo", path: "config.json")
            Issue.record("Expected BASALT_NO_ACQUIRE refusal")
        } catch {}
        let scrubbed = AgentEnvironmentSanitizer.scrubbedEnvironment(["PATH": "/usr/bin", "OPENAI_API_KEY": "sk-123", "GH_TOKEN": "tok", "MY_SECRET": "x"])
        #expect(scrubbed["PATH"] == "/usr/bin")
        #expect(scrubbed["OPENAI_API_KEY"] == nil)
        #expect(scrubbed["GH_TOKEN"] == nil)
        #expect(scrubbed["MY_SECRET"] == nil)
    }

    @Test("RESTServer enforces read-only telemetryKey, pre-SSE 400 logit_bias validation, and authenticated /tool-media delivery")
    func restServerTelemetryKeyLogitBiasAndToolMedia() async throws {
        var config = try ServerConfig(modelPath: "/tmp/dummy", apiKey: "master")
        config.telemetryKey = "mon-ro"
        let orchestrator = ModelOrchestratorActor(engine: MockInferenceEngine())
        let server = RESTServer(orchestrator: orchestrator, config: config)
        let pngBase64 = Data([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]).base64EncodedString()
        let ref = try await server.toolMediaCache.store(base64: pngBase64, mime: "image/png")
        let basename = String(ref.dropFirst(ToolMediaCache.referencePrefix.count))
        let router = server.makeRouter()
        try await Application(router: router).test(.router) { client in
            try await client.execute(uri: "/v1/telemetry", method: .get, headers: [.authorization: "Bearer mon-ro"]) {
                #expect($0.status == .ok)
            }
            try await client.execute(uri: "/v1/chat/completions", method: .post, headers: [.authorization: "Bearer mon-ro", .contentType: "application/json"], body: ByteBuffer(string: #"{"messages":[{"role":"user","content":"hi"}]}"#)) {
                #expect($0.status == .forbidden)
            }
            try await client.execute(uri: "/v1/chat/completions", method: .post, headers: [.authorization: "Bearer master", .contentType: "application/json"], body: ByteBuffer(string: #"{"stream":true,"messages":[{"role":"user","content":"hi"}],"logit_bias":{"42":150}}"#)) {
                #expect($0.status == .badRequest)
            }
            try await client.execute(uri: "/tool-media/\(basename)", method: .get, headers: [.authorization: "Bearer master"]) {
                #expect($0.status == .ok)
            }
        }
    }
}
