@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltServer
import Foundation
import HTTPTypes
import Hummingbird
import HummingbirdTesting
import NIOCore
import Testing

private actor FakeObservabilityHost: ProObservabilityHost {
    let backend = HTTPTestSurgeryBackend()
    let owner: ProSurgeryOwnerActor
    private var observers: [UUID: AsyncStream<ProObservabilityStreamEvent>.Continuation] = [:]
    private var subscribeWaiters: [CheckedContinuation<Void, Never>] = []
    var subscribeCount = 0
    var releaseCount = 0
    var modelLoadCount = 0

    init() {
        owner = ProSurgeryOwnerActor(backend: backend, clockMs: { 10_000 })
    }

    var activeObserverCount: Int { observers.count }

    func waitForFirstSubscriber() async {
        if subscribeCount > 0 { return }
        await withCheckedContinuation { continuation in
            subscribeWaiters.append(continuation)
        }
    }

    func snapshot(sessionID: String) async throws(ProSurgeryError) -> ProObservabilitySnapshot {
        let state = try await backend.liveEngineState()
        let principalID = String(sessionID.split(separator: ":").first ?? "")
        let sample = RedactedRoutingSample(
            scope: RoutingSampleScope(
                sessionID: sessionID, intervalID: 1, modelGeneration: state.modelGeneration, timestampMs: 10_000
            ),
            location: RoutingSampleLocation(step: 0, layer: 0),
            activeExpertIDs: [1, 2]
        )
        let feed = TokenRoutingRibbonFeed(
            principalID: principalID,
            header: RibbonFeedHeader(
                sessionID: sessionID, intervalID: 1, modelID: state.modelID, modelGeneration: state.modelGeneration
            ),
            samples: [sample]
        )
        return ProObservabilitySnapshot(
            identity: ProObservabilityIdentity(
                principalID: principalID, sessionID: sessionID, intervalID: 1, intervalMs: 1000, timestampMs: 10_000
            ),
            model: ProObservabilityModelState(
                modelID: state.modelID, modelLoaded: state.modelLoaded, modelGeneration: state.modelGeneration,
                baseWeightRevision: state.baseWeightRevision, currentOverlayID: state.currentOverlayID,
                activeOverlays: state.activeOverlays
            ),
            counters: [
                ObservabilityCounter.measured(
                    id: "roofline.decode_tok_s", category: .roofline,
                    labelKey: "pro.counter.decode", value: 92.0, unit: "tok/s"
                ),
                ObservabilityCounter.unavailable(
                    id: "hardware.ane_util", category: .roofline,
                    labelKey: "pro.counter.ane", unit: "%", reason: "absent"
                ),
            ],
            routingFeed: feed,
            capabilities: ProObservabilityCapabilities(
                redactedCLIMirror: "Basalt serve --model /Users/local/model --api-key sk-secret",
                researchToolsEnabled: true, surgeryAvailable: true
            )
        )
    }

    func subscribe(sessionID: String) async throws(ProSurgeryError) -> ProObservabilitySubscription {
        subscribeCount += 1
        let id = UUID()
        let (stream, continuation) = AsyncStream<ProObservabilityStreamEvent>.makeStream(bufferingPolicy: .unbounded)
        observers[id] = continuation
        if let snap = try? await snapshot(sessionID: sessionID) {
            continuation.yield(.snapshot(snap))
        }
        let waiters = subscribeWaiters
        subscribeWaiters.removeAll()
        for waiter in waiters { waiter.resume() }
        return ProObservabilitySubscription(observerID: id, events: stream) { [self] in
            await self.releaseObserver(id)
        }
    }

    private func releaseObserver(_ id: UUID) {
        releaseCount += 1
        let removed = observers.removeValue(forKey: id)
        removed?.finish()
    }

    func planSurgery(_ request: SurgeryPlanRequest) async throws(ProSurgeryError) -> SurgeryPlanToken {
        try await owner.createPlan(request)
    }

    func plannedToolName(planID: String, sessionID: String) async -> String? {
        await owner.plannedToolName(planID: planID, sessionID: sessionID)
    }

    func applySurgery(_ request: SurgeryApplyRequest) async throws(ProSurgeryError) -> SurgeryReconciledStatus {
        try await owner.applyPlan(request)
    }

    func gateSurgery(_ request: SurgeryGateRequest) async throws(ProSurgeryError) -> SurgeryReconciledStatus {
        try await owner.runGate(request)
    }

    func undoSurgery(_ request: SurgeryUndoRequest) async throws(ProSurgeryError) -> SurgeryReconciledStatus {
        try await owner.undo(request)
    }

    func surgeryStatus(planID: String, sessionID: String) async throws(ProSurgeryError) -> SurgeryReconciledStatus {
        try await owner.status(planID: planID, sessionID: sessionID)
    }
}

private actor HTTPTestSurgeryBackend: ProSurgeryBackend {
    var modelID = "org/model-a"
    var modelGeneration: UInt64 = 1
    var baseWeightRevision = "rev-a-1"
    var ledger = SurgeryOverlayLedger()
    var overlayCommits: [UInt64: SurgeryOverlayCommit] = [:]
    var applyCount = 0
    var undoCount = 0
    var mutationCount = 0
    var failGate = false
    var loseAckOnce = false

    func liveEngineState() async throws(ProSurgeryError) -> ProObservabilityEngineState {
        ProObservabilityEngineState(
            modelID: modelID, modelLoaded: true, modelGeneration: modelGeneration,
            baseWeightRevision: baseWeightRevision, currentOverlayID: ledger.top?.id, activeOverlays: ledger.entries
        ).withOverlayCommits(overlayCommits)
    }

    func setFailGate(_ flag: Bool) { failGate = flag }
    func setLoseAckOnce(_ flag: Bool) { loseAckOnce = flag }

    func applyOverlay(
        plan: SurgeryPlanToken,
        draft: SurgeryDraft,
        precondition: SurgeryMutationPrecondition
    ) async throws(ProSurgeryError) -> SurgeryOverlayEntry {
        guard modelID == precondition.modelID, modelGeneration == precondition.modelGeneration else {
            throw .generationMismatch(expected: precondition.modelGeneration, actual: modelGeneration)
        }
        guard baseWeightRevision == precondition.baseWeightRevision else {
            throw .revisionMismatch(expected: precondition.baseWeightRevision, actual: baseWeightRevision)
        }
        guard ledger.top?.id == precondition.expectedOverlayID else {
            throw .overlayMismatch(expected: precondition.expectedOverlayID, actual: ledger.top?.id)
        }
        applyCount += 1
        mutationCount += 1
        let entry: SurgeryOverlayEntry
        do throws(SurgeryValidationError) {
            entry = try ledger.apply(draft)
        } catch {
            throw .invalidRequest(error.errorKey)
        }
        overlayCommits[entry.id] = SurgeryOverlayCommit(
            planID: precondition.planID,
            ownerSessionID: precondition.ownerSessionID
        )
        if loseAckOnce {
            loseAckOnce = false
            throw .uncertainReconcileRequired(planID: plan.planID)
        }
        return entry
    }

    func runGateCheck(
        precondition: SurgeryMutationPrecondition,
        thresholdKL: Double
    ) async throws(ProSurgeryError) -> SurgeryGateOutcome {
        guard let overlayID = precondition.expectedOverlayID,
              modelID == precondition.modelID,
              modelGeneration == precondition.modelGeneration,
              baseWeightRevision == precondition.baseWeightRevision,
              overlayCommits[overlayID]?.planID == precondition.planID,
              overlayCommits[overlayID]?.ownerSessionID == precondition.ownerSessionID else {
            throw .overlayMismatch(expected: ledger.top?.id, actual: precondition.expectedOverlayID)
        }
        let kl = failGate ? thresholdKL + 0.1 : thresholdKL * 0.2
        do {
            return try ledger.recordGateCheck(id: overlayID, maxKL: kl, threshold: thresholdKL, summary: "kl=\(kl)").gate
        } catch {
            throw .overlayMismatch(expected: ledger.top?.id, actual: overlayID)
        }
    }

    func undoOverlay(precondition: SurgeryMutationPrecondition) async throws(ProSurgeryError) -> ProObservabilityEngineState {
        guard let overlayID = precondition.expectedOverlayID,
              modelID == precondition.modelID,
              modelGeneration == precondition.modelGeneration,
              baseWeightRevision == precondition.baseWeightRevision,
              overlayCommits[overlayID]?.planID == precondition.planID,
              overlayCommits[overlayID]?.ownerSessionID == precondition.ownerSessionID else {
            throw .staleUndo(expected: ledger.top?.id, requested: precondition.expectedOverlayID ?? 0)
        }
        undoCount += 1
        mutationCount += 1
        do {
            _ = try ledger.undo(id: overlayID)
            overlayCommits.removeValue(forKey: overlayID)
            return try await liveEngineState()
        } catch {
            throw .staleUndo(expected: ledger.top?.id, requested: overlayID)
        }
    }
}

@Suite("Pro observability HTTP, SSE, principal and surgery matrix (#1675)", .timeLimit(.minutes(1)))
struct ProObservability1675HTTPTests {
    private let masterKey = "master-secret-1675"
    private let virtualKey = "vk-secret-1675"
    private let telemetryKey = "tele-secret-1675"

    private func makeRouter(
        host: any ProObservabilityHost,
        access: ProObservabilityAccessConfig,
        registry: ProPrincipalRegistry? = nil,
        principalResolver: (@Sendable (Request) async -> TrustedPrincipal?)? = nil
    ) -> Router<BasicRequestContext> {
        let router = Router(context: BasicRequestContext.self)
        router.add(middleware: RequestGuardMiddleware(bindHost: "127.0.0.1", bindPort: 8080, allowedOrigins: []))
        if access.configured {
            router.add(middleware: APIKeyAuthenticator(
                apiKey: masterKey,
                virtualKeys: [VirtualKey(key: virtualKey, id: "guest")],
                telemetryKey: telemetryKey
            ))
        }
        let admin = router.group("/admin")
        admin.add(middleware: WebAdminGuardMiddleware(bindPort: 8080, allowedOrigins: []))
        ProObservabilityController(
            host: host,
            access: access,
            principalRegistry: registry,
            principalResolver: principalResolver
        ).add(to: admin.group("/api"))
        return router
    }

    @Test("Unconfigured server and unavailable principal fail closed with no-store")
    func unconfiguredAndUnavailablePrincipalFailClosed() async throws {
        let host = FakeObservabilityHost()
        let unconfiguredRouter = makeRouter(
            host: host,
            access: ProObservabilityAccessConfig(configured: false, serverSessionID: "srv-1")
        )
        try await Application(router: unconfiguredRouter).test(.router) { client in
            try await client.execute(uri: "/admin/api/pro/observability/snapshot", method: .get) { res in
                #expect(res.status == .unauthorized)
                #expect(res.headers[.cacheControl] == "no-store")
            }
        }
        let missingPrincipalRouter = makeRouter(
            host: host,
            access: ProObservabilityAccessConfig(configured: true, researchTools: true, serverSessionID: "srv-1")
        ) { _ in nil }
        try await Application(router: missingPrincipalRouter).test(.router) { client in
            try await client.execute(
                uri: "/admin/api/pro/observability/snapshot", method: .get,
                headers: [.authorization: "Bearer \(masterKey)"]
            ) { res in
                #expect(res.status == .forbidden)
                #expect(res.headers[.cacheControl] == "no-store")
                #expect(String(buffer: res.body).contains("principal_unavailable"))
            }
        }
    }

    @Test("Auth, origin, research tools gate, and Cache-Control no-store matrix")
    func authOriginResearchGateAndNoStore() async throws {
        let host = FakeObservabilityHost()
        let noResearchRouter = makeRouter(
            host: host,
            access: ProObservabilityAccessConfig(configured: true, researchTools: false, serverSessionID: "srv-1")
        )
        let masterHeaders: HTTPFields = [.authorization: "Bearer \(masterKey)", .contentType: "application/json"]
        try await Application(router: noResearchRouter).test(.router) { client in
            try await expectGetStatus(client, uri: "/admin/api/pro/observability/snapshot", headers: [:], expected: .unauthorized)
            try await expectGetStatus(
                client, uri: "/admin/api/pro/observability/snapshot",
                headers: [.authorization: "Bearer \(virtualKey)"], expected: .forbidden
            )
            try await expectGetStatus(
                client, uri: "/admin/api/pro/observability/snapshot",
                headers: [.authorization: "Bearer \(telemetryKey)"], expected: .forbidden
            )
            if let fetchSite = HTTPField.Name("Sec-Fetch-Site") {
                try await expectGetStatus(
                    client, uri: "/admin/api/pro/observability/snapshot",
                    headers: [.authorization: "Bearer \(masterKey)", fetchSite: "cross-site"], expected: .forbidden
                )
            }
            try await expectGetStatus(
                client, uri: "/admin/api/pro/observability/snapshot",
                headers: [.authorization: "Bearer \(masterKey)", .origin: "https://evil.example"], expected: .forbidden
            )
            let planBody = try JSONEncoder().encode(
                SurgeryPlanRequest(sessionID: "client-ignored", kind: .weightsDelta, target: "layers.0.mlp", scale: 1.1)
            )
            try await client.execute(
                uri: "/admin/api/pro/surgery/plan", method: .post,
                headers: masterHeaders, body: ByteBuffer(bytes: planBody)
            ) { res in
                #expect(res.status == .forbidden)
                #expect(res.headers[.cacheControl] == "no-store")
                #expect(String(buffer: res.body).contains("research_tools_disabled"))
            }
            #expect(await host.backend.applyCount == 0)
        }
    }

    private func expectGetStatus(
        _ client: some TestClientProtocol,
        uri: String,
        headers: HTTPFields,
        expected: HTTPResponse.Status
    ) async throws {
        try await client.execute(uri: uri, method: .get, headers: headers) { res in
            #expect(res.status == expected)
            #expect(res.headers[.cacheControl] == "no-store")
        }
    }

    private func postEncoded<Req: Encodable, Res: Decodable>(
        _ client: some TestClientProtocol,
        uri: String,
        body: Req,
        headers: HTTPFields
    ) async throws -> Res {
        let data = try JSONEncoder().encode(body)
        return try await client.execute(uri: uri, method: .post, headers: headers, body: ByteBuffer(bytes: data)) { res in
            try #require(res.status == .ok)
            #expect(res.headers[.cacheControl] == "no-store")
            return try JSONDecoder().decode(Res.self, from: Data(buffer: res.body))
        }
    }

    @Test("Two active accounts cannot cross-apply or read each other's server-derived surgery plans")
    func twoActiveAccountsIsolatedByServerDerivedPrincipal() async throws {
        let host = FakeObservabilityHost()
        let acctHeader = try #require(HTTPField.Name("x-test-principal"))
        let alice = TrustedPrincipal(principalID: "alice", serverSessionID: "srv-a", isActive: true)
        let bob = TrustedPrincipal(principalID: "bob", serverSessionID: "srv-b", isActive: true)
        let router = makeRouter(
            host: host,
            access: ProObservabilityAccessConfig(configured: true, researchTools: true, serverSessionID: "srv-1")
        ) { req in
            req.headers[acctHeader] == "bob" ? bob : alice
        }

        try await Application(router: router).test(.router) { client in
            let aliceHeaders: HTTPFields = [
                .authorization: "Bearer \(masterKey)",
                .contentType: "application/json",
                acctHeader: "alice",
            ]
            let bobHeaders: HTTPFields = [
                .authorization: "Bearer \(masterKey)",
                .contentType: "application/json",
                acctHeader: "bob",
            ]
            let planBody = try JSONEncoder().encode(
                SurgeryPlanRequest(sessionID: "spoofed-bob", kind: .weightsDelta, target: "layers.0.mlp", scale: 1.2)
            )
            let token: SurgeryPlanToken = try await client.execute(
                uri: "/admin/api/pro/surgery/plan", method: .post,
                headers: aliceHeaders, body: ByteBuffer(bytes: planBody)
            ) { res in
                try #require(res.status == .ok)
                #expect(res.headers[.cacheControl] == "no-store")
                return try JSONDecoder().decode(SurgeryPlanToken.self, from: Data(buffer: res.body))
            }
            #expect(token.sessionID == alice.scopedSessionID)

            let bobApply = try JSONEncoder().encode(
                SurgeryApplyRequest(
                    planID: token.planID, sessionID: alice.scopedSessionID,
                    canonicalOperationDigest: token.canonicalOperationDigest, confirmApply: true
                )
            )
            try await client.execute(
                uri: "/admin/api/pro/surgery/apply", method: .post,
                headers: bobHeaders, body: ByteBuffer(bytes: bobApply)
            ) { res in
                #expect(res.status == .forbidden)
                #expect(res.headers[.cacheControl] == "no-store")
            }
            try await client.execute(
                uri: "/admin/api/pro/surgery/status/\(token.planID)", method: .get,
                headers: [.authorization: "Bearer \(masterKey)", acctHeader: "bob"]
            ) { res in
                #expect(res.status == .forbidden)
                #expect(res.headers[.cacheControl] == "no-store")
            }
            #expect(await host.backend.applyCount == 0)
        }
    }
}

extension ProObservability1675HTTPTests {
    @Test("HTTP surgery flow covers lost ack read-only reconcile, failed gate reversible state, and stale undo 409")
    func httpSurgeryLifecycleAndLostAck() async throws {
        let host = FakeObservabilityHost()
        let router = makeRouter(
            host: host,
            access: ProObservabilityAccessConfig(configured: true, researchTools: true, serverSessionID: "srv-1")
        )
        let headers: HTTPFields = [.authorization: "Bearer \(masterKey)", .contentType: "application/json"]

        try await Application(router: router).test(.router) { client in
            let token: SurgeryPlanToken = try await postEncoded(
                client, uri: "/admin/api/pro/surgery/plan",
                body: SurgeryPlanRequest(sessionID: "ignored", kind: .weightsDelta, target: "layers.0.mlp", scale: 1.25),
                headers: headers
            )
            await host.backend.setLoseAckOnce(true)
            let applyBody = try JSONEncoder().encode(
                SurgeryApplyRequest(
                    planID: token.planID, sessionID: "ignored",
                    canonicalOperationDigest: token.canonicalOperationDigest, confirmApply: true
                )
            )
            try await client.execute(
                uri: "/admin/api/pro/surgery/apply", method: .post, headers: headers, body: ByteBuffer(bytes: applyBody)
            ) { res in
                #expect(res.status == .conflict && res.headers[.cacheControl] == "no-store")
            }

            let status: SurgeryReconciledStatus = try await client.execute(
                uri: "/admin/api/pro/surgery/status/\(token.planID)", method: .get,
                headers: [.authorization: "Bearer \(masterKey)"]
            ) { res in
                try #require(res.status == .ok && res.headers[.cacheControl] == "no-store")
                return try JSONDecoder().decode(SurgeryReconciledStatus.self, from: Data(buffer: res.body))
            }
            #expect(status.state == .appliedPendingGate && status.reversible)
            #expect(await host.backend.applyCount == 1)

            await host.backend.setFailGate(true)
            let gateStatus: SurgeryReconciledStatus = try await postEncoded(
                client, uri: "/admin/api/pro/surgery/gate",
                body: SurgeryGateRequest(planID: token.planID, sessionID: "ignored", overlayID: 1, maxKLThreshold: 0.05),
                headers: headers
            )
            #expect(gateStatus.state == .gateFailedReversible && gateStatus.reversible)

            let undoReq = SurgeryUndoRequest(
                sessionID: "ignored", overlayID: 1, expectedModelGeneration: 1, expectedBaseWeightRevision: "rev-a-1"
            )
            let undoRes: SurgeryReconciledStatus = try await postEncoded(
                client, uri: "/admin/api/pro/surgery/undo", body: undoReq, headers: headers
            )
            #expect(undoRes.state == .undone)
            let undoBody = try JSONEncoder().encode(undoReq)
            try await client.execute(
                uri: "/admin/api/pro/surgery/undo", method: .post, headers: headers, body: ByteBuffer(bytes: undoBody)
            ) { res in
                #expect(res.status == .conflict && res.headers[.cacheControl] == "no-store")
            }
        }
    }

    @Test("SSE stream closes immediately on mid-stream revocation and releases observer without weight mutation")
    func sseRevocationAndDisconnectRelease() async throws {
        let host = FakeObservabilityHost()
        let principal = TrustedPrincipal(principalID: "alice", serverSessionID: "srv-1", isActive: true)
        let registry = ProPrincipalRegistry(principals: [principal])
        let router = makeRouter(
            host: host,
            access: ProObservabilityAccessConfig(configured: true, researchTools: true, serverSessionID: "srv-1"),
            registry: registry
        ) { _ in
            await registry.principal(for: "alice")
        }

        try await Application(router: router).test(.router) { client in
            let revokeTask = Task {
                await host.waitForFirstSubscriber()
                await registry.revoke("alice")
            }
            try await client.execute(
                uri: "/admin/api/pro/observability/stream", method: .get,
                headers: [.authorization: "Bearer \(masterKey)"]
            ) { res in
                #expect(res.status == .ok)
                #expect(res.headers[.contentType] == "text/event-stream")
                #expect(res.headers[.cacheControl] == "no-store")
            }
            await revokeTask.value
            #expect(await host.activeObserverCount == 0)
            #expect(await host.releaseCount == 1)
            #expect(await host.backend.mutationCount == 0)
            #expect(await host.modelLoadCount == 0)

            try await client.execute(
                uri: "/admin/api/pro/observability/snapshot", method: .get,
                headers: [.authorization: "Bearer \(masterKey)"]
            ) { res in
                #expect(res.status == .forbidden)
                #expect(res.headers[.cacheControl] == "no-store")
                #expect(String(buffer: res.body).contains("account_revoked"))
            }
        }
    }
}

extension ProObservability1675HTTPTests {
    @Test("ServeCommand.makeWave21Services unified master principal registry authorizes all 7 Wave 21 routes, closes SSE on revoke, and blocks all 7")
    func unifiedMasterRegistryRevokesAllSevenWave21Routes() async throws {
        let engine = MockInferenceEngine()
        let orchestrator = ModelOrchestratorActor(engine: engine)
        try await orchestrator.loadModel(path: "mock")
        let config = try ServerConfig(modelPath: "mock", apiKey: masterKey)
        let baseServer = RESTServer(orchestrator: orchestrator, config: config, handleSignals: false)
        let launch = ServerLaunch(config: config, startREST: true, mcpServer: nil, researchTools: true)
        let services = ServeCommand.makeWave21Services(
            orchestrator: orchestrator,
            launch: launch,
            serverSessionID: baseServer.serverSessionID
        )
        let digest = RESTServer.canonicalMasterDigest(for: masterKey)
        let registry = try #require(services.proPrincipalRegistry)
        let server = baseServer.withWave21Services(services).withResearchTools(true)
        let router = server.makeRouter()
        let headers: HTTPFields = [.authorization: "Bearer \(masterKey)"]
        let routes = [
            "/api/v1/datasets/catalog",
            "/api/v1/publish/postiz/status",
            "/api/v1/adapters/vikado/status",
            "/admin/api/pro/observability/snapshot",
            "/admin/api/pro/audit/capabilities",
            "/admin/api/studio/distillation/connectors",
            "/admin/api/labs/campaigns/state",
        ]
        try await Application(router: router).test(.router) { client in
            for route in routes {
                try await client.execute(uri: route, method: .get, headers: headers) { res in
                    #expect(res.status == .ok, "Expected 200 for active master on \(route), got \(res.status)")
                    #expect(res.headers[.cacheControl] == "no-store")
                }
            }
            let revokeTask = Task {
                await registry.waitForWatcher(principalID: digest)
                await registry.revoke(digest)
            }
            defer { revokeTask.cancel() }
            try await client.execute(uri: "/admin/api/pro/observability/stream", method: .get, headers: headers) { res in
                try #require(res.status == .ok)
                #expect(res.headers[.contentType] == "text/event-stream")
                #expect(res.headers[.cacheControl] == "no-store")
            }
            await revokeTask.value
            for route in routes + ["/admin/api/pro/observability/stream"] {
                try await client.execute(uri: route, method: .get, headers: headers) { res in
                    #expect(res.status == .forbidden, "Expected 403 for revoked master on \(route), got \(res.status)")
                    #expect(res.headers[.cacheControl] == "no-store")
                    #expect(String(buffer: res.body).contains("account_revoked"), "Expected account_revoked on \(route)")
                }
            }
        }
    }

    @Test("H48: principal B cannot undo principal A's overlay over HTTP and A can undo once")
    func h48TwoPrincipalHTTPUndoIsolation() async throws {
        let host = FakeObservabilityHost()
        let acctHeader = try #require(HTTPField.Name("x-test-principal"))
        let alice = TrustedPrincipal(principalID: "alice", serverSessionID: "srv-a", isActive: true)
        let bob = TrustedPrincipal(principalID: "bob", serverSessionID: "srv-b", isActive: true)
        let router = makeRouter(
            host: host,
            access: ProObservabilityAccessConfig(configured: true, researchTools: true, serverSessionID: "srv-1")
        ) { req in
            req.headers[acctHeader] == "bob" ? bob : alice
        }

        try await Application(router: router).test(.router) { client in
            let aliceHeaders: HTTPFields = [.authorization: "Bearer \(masterKey)", .contentType: "application/json", acctHeader: "alice"]
            let bobHeaders: HTTPFields = [.authorization: "Bearer \(masterKey)", .contentType: "application/json", acctHeader: "bob"]
            let token: SurgeryPlanToken = try await postEncoded(
                client, uri: "/admin/api/pro/surgery/plan",
                body: SurgeryPlanRequest(sessionID: "ignored", kind: .weightsDelta, target: "layers.0.mlp", scale: 1.2),
                headers: aliceHeaders
            )
            let applied: SurgeryReconciledStatus = try await postEncoded(
                client, uri: "/admin/api/pro/surgery/apply",
                body: SurgeryApplyRequest(
                    planID: token.planID, sessionID: "ignored",
                    canonicalOperationDigest: token.canonicalOperationDigest, confirmApply: true
                ),
                headers: aliceHeaders
            )
            #expect(applied.state == .appliedPendingGate && applied.appliedOverlayID == 1)

            let undoBody = try JSONEncoder().encode(
                SurgeryUndoRequest(
                    sessionID: "spoofed-alice", overlayID: 1,
                    expectedModelGeneration: 1, expectedBaseWeightRevision: "rev-a-1"
                )
            )
            try await client.execute(
                uri: "/admin/api/pro/surgery/undo", method: .post,
                headers: bobHeaders, body: ByteBuffer(bytes: undoBody)
            ) { res in
                #expect(res.status == .forbidden && res.headers[.cacheControl] == "no-store")
            }
            #expect(await host.backend.undoCount == 0)

            let aliceUndo: SurgeryReconciledStatus = try await postEncoded(
                client, uri: "/admin/api/pro/surgery/undo",
                body: SurgeryUndoRequest(
                    sessionID: "ignored", overlayID: 1,
                    expectedModelGeneration: 1, expectedBaseWeightRevision: "rev-a-1"
                ),
                headers: aliceHeaders
            )
            #expect(aliceUndo.state == .undone && !aliceUndo.reversible)
            #expect(await host.backend.undoCount == 1)
        }
    }
}

extension ProObservability1675HTTPTests {
    private actor NilToolHost: ProObservabilityHost {
        var applyCalls = 0
        func snapshot(sessionID: String) async throws(ProSurgeryError) -> ProObservabilitySnapshot { throw .hostUnavailable }
        func subscribe(sessionID: String) async throws(ProSurgeryError) -> ProObservabilitySubscription { throw .hostUnavailable }
        func planSurgery(_ request: SurgeryPlanRequest) async throws(ProSurgeryError) -> SurgeryPlanToken { throw .hostUnavailable }
        func plannedToolName(planID: String, sessionID: String) async -> String? { nil }
        func applySurgery(_ request: SurgeryApplyRequest) async throws(ProSurgeryError) -> SurgeryReconciledStatus {
            applyCalls += 1
            throw .hostUnavailable
        }
        func gateSurgery(_ request: SurgeryGateRequest) async throws(ProSurgeryError) -> SurgeryReconciledStatus { throw .hostUnavailable }
        func undoSurgery(_ request: SurgeryUndoRequest) async throws(ProSurgeryError) -> SurgeryReconciledStatus { throw .hostUnavailable }
        func surgeryStatus(planID: String, sessionID: String) async throws(ProSurgeryError) -> SurgeryReconciledStatus {
            SurgeryReconciledStatus(
                target: SurgeryStatusTarget(planID: planID, sessionID: sessionID, state: .planned, modelID: "m1", reconciledAtMs: 1),
                revisions: SurgeryRevisionPair(modelGeneration: 1, liveModelGeneration: 1, baseWeightRevision: "r1", liveBaseWeightRevision: "r1"),
                overlay: SurgeryOverlayStatus(appliedOverlayID: nil, liveCurrentOverlayID: nil, reversible: false)
            )
        }
    }

    @Test("H51: nil plannedToolName never dispatches applySurgery and preserves unavailable vs unknown vs denied")
    func h51NilPlannedToolNameFailsClosed() async throws {
        let headers: HTTPFields = [.authorization: "Bearer \(masterKey)", .contentType: "application/json"]
        let applyBody = try JSONEncoder().encode(
            SurgeryApplyRequest(planID: "missing-plan", sessionID: "ignored", canonicalOperationDigest: "abc", confirmApply: true)
        )
        let singleToolFilter = try MCPToolFilter(enable: ["adapter_apply"])
        let access = ProObservabilityAccessConfig(
            configured: true, researchTools: false, toolFilter: singleToolFilter, serverSessionID: "srv-1"
        )
        let nilHost = NilToolHost()
        let realHost = FakeObservabilityHost()
        let cases: [(host: any ProObservabilityHost, status: HTTPResponse.Status, code: String)] = [
            (nilHost, .forbidden, "research_tools_disabled"),
            (UnavailableProObservabilityHost(), .serviceUnavailable, "host_unavailable"),
            (realHost, .notFound, "plan_not_found"),
        ]
        for entry in cases {
            let router = makeRouter(host: entry.host, access: access)
            try await Application(router: router).test(.router) { client in
                try await client.execute(
                    uri: "/admin/api/pro/surgery/apply", method: .post,
                    headers: headers, body: ByteBuffer(bytes: applyBody)
                ) { res in
                    #expect(res.status == entry.status && res.headers[.cacheControl] == "no-store")
                    #expect(String(buffer: res.body).contains(entry.code))
                }
            }
        }
        #expect(await nilHost.applyCalls == 0)
        #expect(await realHost.backend.applyCount == 0)
    }

    private actor FiniteSnapshotHost: ProObservabilityHost {
        let base = FakeObservabilityHost()
        func snapshot(sessionID: String) async throws(ProSurgeryError) -> ProObservabilitySnapshot {
            try await base.snapshot(sessionID: sessionID)
        }
        func subscribe(sessionID: String) async throws(ProSurgeryError) -> ProObservabilitySubscription {
            let snap = try await snapshot(sessionID: sessionID)
            let (stream, continuation) = AsyncStream<ProObservabilityStreamEvent>.makeStream(bufferingPolicy: .unbounded)
            continuation.yield(.snapshot(snap))
            continuation.finish()
            return ProObservabilitySubscription(observerID: UUID(), events: stream) {}
        }
        func planSurgery(_ request: SurgeryPlanRequest) async throws(ProSurgeryError) -> SurgeryPlanToken { throw .hostUnavailable }
        func plannedToolName(planID: String, sessionID: String) async -> String? { nil }
        func applySurgery(_ request: SurgeryApplyRequest) async throws(ProSurgeryError) -> SurgeryReconciledStatus { throw .hostUnavailable }
        func gateSurgery(_ request: SurgeryGateRequest) async throws(ProSurgeryError) -> SurgeryReconciledStatus { throw .hostUnavailable }
        func undoSurgery(_ request: SurgeryUndoRequest) async throws(ProSurgeryError) -> SurgeryReconciledStatus { throw .hostUnavailable }
        func surgeryStatus(planID: String, sessionID: String) async throws(ProSurgeryError) -> SurgeryReconciledStatus { throw .hostUnavailable }
    }

    @Test("M38: active master SSE stream emits decodable event: snapshot matching exact partition")
    func m38ActiveMasterFiniteStreamEmitsDecodableSnapshot() async throws {
        let host = FiniteSnapshotHost()
        let principal = TrustedPrincipal(principalID: "alice", serverSessionID: "srv-1", isActive: true)
        let registry = ProPrincipalRegistry(principals: [principal])
        let router = makeRouter(
            host: host,
            access: ProObservabilityAccessConfig(configured: true, researchTools: true, serverSessionID: "srv-1"),
            registry: registry
        ) { _ in await registry.principal(for: "alice") }

        try await Application(router: router).test(.router) { client in
            try await client.execute(
                uri: "/admin/api/pro/observability/stream", method: .get,
                headers: [.authorization: "Bearer \(masterKey)"]
            ) { res in
                #expect(res.status == .ok)
                #expect(res.headers[.contentType] == "text/event-stream")
                #expect(res.headers[.cacheControl] == "no-store")
                let payload = String(buffer: res.body)
                let lines = payload.split(separator: "\n", omittingEmptySubsequences: false)
                #expect(lines.contains("event: snapshot"))
                let dataLine = try #require(lines.first { $0.hasPrefix("data: ") })
                let json = Data(dataLine.dropFirst("data: ".count).utf8)
                let event = try JSONDecoder().decode(ProObservabilityStreamEvent.self, from: json)
                guard case .snapshot(let snapshot) = event else {
                    Issue.record("Expected snapshot SSE event")
                    return
                }
                let expected = RibbonPartitionKey(
                    principalID: "alice", sessionID: "alice::srv-1", modelID: "org/model-a", modelGeneration: 1
                )
                #expect(snapshot.partitionKey == expected)
                #expect(snapshot.routingFeed.modelID == expected.modelID)
                #expect(snapshot.routingFeed.principalID == expected.principalID)
                #expect(snapshot.routingFeed.sessionID == expected.sessionID)
                #expect(snapshot.routingFeed.modelGeneration == expected.modelGeneration)
            }
        }
    }
}
