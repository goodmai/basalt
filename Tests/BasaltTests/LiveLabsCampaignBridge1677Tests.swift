@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltServer
import Foundation
import Testing

private actor RoutingTelemetryEngine: InferenceEngine {
    private var loaded = false
    private var telemetry: ExpertTelemetry?

    var isLoaded: Bool { loaded }
    var expertTelemetry: ExpertTelemetry? { telemetry }

    func setExpertTelemetry(_ value: ExpertTelemetry?) {
        telemetry = value
    }

    func load(modelPath: String) async throws(BasaltError) {
        loaded = true
    }

    func unload() async {
        loaded = false
    }

    func generate(request: GenerationRequest) async throws(BasaltError) -> GenerationResponse {
        GenerationResponse(
            generatedText: "ok",
            promptTokens: 1,
            completionTokens: 1,
            tokensPerSecond: 1,
            generationTime: 0,
            timeToFirstToken: 0,
            memory: .init(peakBytes: 0, activeBytes: 0, cacheBytes: 0),
            finishReason: .stop
        )
    }

    func generateStream(request: GenerationRequest) async throws(BasaltError) -> AsyncStream<StreamChunk> {
        throw .inferenceHardwareFailure(reason: "stream_unused")
    }
}

@Suite("Live Labs campaign receipt bridge, track availability & routing feed (#1677)")
struct LiveLabsCampaignBridge1677Tests {
    private static let testAPIKey = "labs-bridge-test-key"

    private static func makeLayerTelemetry(routed: Int, top: [(Int, Int)]) -> ExpertTelemetry {
        let layer = ExpertLayerRouting(
            layer: 2,
            routed: routed,
            distinct: top.count,
            top: top.map { ExpertLayerRouting.ExpertCount(expert: $0.0, count: $0.1) },
            topShare: routed > 0 ? Double(top.map(\.1).reduce(0, +)) / Double(routed) : 0
        )
        return ExpertTelemetry(cache: ExpertCacheStats(), capacityBytes: 1024, layers: [layer])
    }

    @Test("LiveProObservabilityHost fails closed without real routing stats and emits bounded redacted samples when active")
    func observabilityRoutingFeedFailClosedAndLive() async throws {
        let engine = RoutingTelemetryEngine()
        let orchestrator = ModelOrchestratorActor(engine: engine)
        let host = LiveProObservabilityHost(
            orchestrator: orchestrator,
            researchTools: false,
            masterKeyDigest: "principal-a"
        )

        let unloaded = try #require(await host.latestRoutingFeed(sessionID: "sess-1"))
        #expect(!unloaded.available)
        #expect(unloaded.unavailableReason == "routing_trace_not_active")
        #expect(unloaded.samples.isEmpty)

        try await orchestrator.loadModel(path: "org/dense-model")
        let dense = try #require(await host.latestRoutingFeed(sessionID: "sess-1"))
        #expect(!dense.available)
        #expect(dense.unavailableReason == "routing_trace_not_active")
        #expect(dense.samples.isEmpty)

        await engine.setExpertTelemetry(Self.makeLayerTelemetry(routed: 0, top: []))
        let zeroRouted = try #require(await host.latestRoutingFeed(sessionID: "sess-1"))
        #expect(!zeroRouted.available)
        #expect(zeroRouted.unavailableReason == "routing_trace_not_active")
        #expect(zeroRouted.samples.isEmpty)

        await engine.setExpertTelemetry(Self.makeLayerTelemetry(routed: 10, top: [(3, 6), (7, 4)]))
        let snapshot = try await host.snapshot(sessionID: "sess-1")
        let layerFeed = try #require(await host.latestRoutingFeed(sessionID: "sess-1"))
        #expect(snapshot.routingFeed.available)
        #expect(layerFeed.available)
        #expect(layerFeed.unavailableReason == nil)
        #expect(layerFeed.modelID == "dense-model")
        #expect(layerFeed.modelGeneration == snapshot.modelGeneration)
        #expect(layerFeed.samples.count == 1)
        #expect(layerFeed.samples[0].layer == 2)
        #expect(layerFeed.samples[0].step == 0)
        #expect(layerFeed.samples[0].activeExpertIDs == [3, 7])
        #expect(layerFeed.samples[0].expertLoadBuckets == [0.6, 0.4])

        var traces = (0 ..< (TokenRoutingRibbonFeed.maxSamples + 5)).map { idx in
            TokenExpertRoutingTrace(
                tokenIndex: idx,
                token: "SECRET_PROMPT_TOKEN_\(idx)",
                layer: 1,
                primaryExpert: idx % 8,
                affinities: [0.24, 0.76]
            )
        }
        traces.append(
            TokenExpertRoutingTrace(tokenIndex: 999, token: "INVALID", layer: 1, primaryExpert: -1, affinities: [0.5])
        )
        var traceTelemetry = Self.makeLayerTelemetry(routed: 10, top: [(3, 6)])
        traceTelemetry.tokenTraces = traces
        await engine.setExpertTelemetry(traceTelemetry)
        let traceFeed = try #require(await host.latestRoutingFeed(sessionID: "sess-1"))
        #expect(traceFeed.available)
        #expect(traceFeed.samples.count == TokenRoutingRibbonFeed.maxSamples)
        #expect(traceFeed.droppedOverflowCount == 5)
        let encoded = String(decoding: try JSONEncoder().encode(traceFeed), as: UTF8.self)
        #expect(!encoded.contains("SECRET_PROMPT_TOKEN"))
    }

    @Test("ServeCommand.makeWave21Bundle wires observability routing feed into labs and gates stale or foreign feeds")
    func wave21BundleWiresRoutingFeedAndGuardsScope() async throws {
        let engine = RoutingTelemetryEngine()
        let orchestrator = ModelOrchestratorActor(engine: engine)
        try await orchestrator.loadModel(path: "org/moe-model")
        let config = try ServerConfig(modelPath: "org/moe-model", apiKey: Self.testAPIKey)
        let launch = ServerLaunch(config: config, startREST: true, mcpServer: nil, researchTools: false)
        let digest = RESTServer.canonicalMasterDigest(for: Self.testAPIKey)
        let bundle = ServeCommand.makeWave21Bundle(orchestrator: orchestrator, launch: launch, serverSessionID: "sess-w21")

        let unloadedEngine = RoutingTelemetryEngine()
        let unloadedOrch = ModelOrchestratorActor(engine: unloadedEngine)
        let syncBundle = ServeCommand.makeWave21Bundle(orchestrator: unloadedOrch, launch: launch, serverSessionID: "sess-sync")
        _ = try await syncBundle.observability.snapshot(sessionID: "sess-sync")
        try await unloadedOrch.loadModel(path: "org/moe-model")
        await unloadedEngine.setExpertTelemetry(Self.makeLayerTelemetry(routed: 2, top: [(0, 2)]))
        let syncedFeed = try #require(await syncBundle.labs.latestRoutingFeed(principalID: digest))
        let syncedGen = await syncBundle.labs.activeModelGeneration()
        #expect(syncedFeed.available && syncedFeed.modelGeneration == syncedGen)

        let inactive = try #require(await bundle.labs.latestRoutingFeed(principalID: digest))
        #expect(!inactive.available)
        #expect(inactive.unavailableReason == "routing_trace_not_active")
        #expect(inactive.samples.isEmpty)

        await engine.setExpertTelemetry(Self.makeLayerTelemetry(routed: 4, top: [(1, 3), (2, 1)]))
        let live = try #require(await bundle.labs.latestRoutingFeed(principalID: digest))
        let expectedGen = await bundle.labs.activeModelGeneration()
        #expect(live.available)
        #expect(live.principalID == digest)
        #expect(live.sessionID == "sess-w21")
        #expect(live.modelID == "moe-model")
        #expect(live.modelGeneration == expectedGen)
        #expect(live.samples.count == 1)
        #expect(await bundle.labs.latestRoutingFeed(principalID: "other-principal") == nil)

        let staleFeed = TokenRoutingRibbonFeed(
            principalID: digest,
            header: RibbonFeedHeader(sessionID: "sess-w21", intervalID: 1, modelID: "moe-model", modelGeneration: expectedGen + 9),
            availability: RibbonFeedAvailability(available: true),
            samples: []
        )
        let guarded = LiveLabsCampaignHost(
            orchestrator: orchestrator,
            masterPrincipalID: digest,
            bridge: LiveLabsCampaignHost.BridgeConfig(routingFeedProvider: { staleFeed })
        )
        #expect(await guarded.latestRoutingFeed(principalID: digest) == nil)
        let wrongModelFeed = TokenRoutingRibbonFeed(
            principalID: digest,
            header: RibbonFeedHeader(sessionID: "sess-w21", intervalID: 1, modelID: "org/other-model", modelGeneration: 1),
            availability: RibbonFeedAvailability(available: true),
            samples: []
        )
        let wrongModelHost = LiveLabsCampaignHost(
            orchestrator: orchestrator,
            masterPrincipalID: digest,
            bridge: LiveLabsCampaignHost.BridgeConfig(routingFeedProvider: { wrongModelFeed })
        )
        #expect(await wrongModelHost.latestRoutingFeed(principalID: digest) == nil)
    }

    @Test("trackAvailability reports compressionAlchemy and surgeonAndShield only when model and host flags are active")
    func trackAvailabilityTransitions() async throws {
        let engine = RoutingTelemetryEngine()
        let orchestrator = ModelOrchestratorActor(engine: engine)
        let config = try ServerConfig(modelPath: "org/model", apiKey: Self.testAPIKey)
        let digest = RESTServer.canonicalMasterDigest(for: Self.testAPIKey)

        let noResearch = ServeCommand.makeWave21Bundle(
            orchestrator: orchestrator,
            launch: ServerLaunch(config: config, startREST: true, mcpServer: nil, researchTools: false),
            serverSessionID: "sess-nr"
        )
        let unloadedMap = Dictionary(uniqueKeysWithValues: (await noResearch.labs.trackAvailability(principalID: digest)).map { ($0.trackID, $0) })
        #expect(unloadedMap[.grandmastersForge]?.available == true)
        #expect(unloadedMap[.compressionAlchemy]?.available == false)
        #expect(unloadedMap[.compressionAlchemy]?.unavailableReason == "model_not_loaded")
        #expect(unloadedMap[.surgeonAndShield]?.available == false)
        #expect(unloadedMap[.surgeonAndShield]?.unavailableReason == "model_not_loaded")
        #expect(unloadedMap[.loraDoraBTX]?.unavailableReason == "model_not_loaded")

        try await orchestrator.loadModel(path: "org/model")
        let loadedNoResearch = Dictionary(uniqueKeysWithValues: (await noResearch.labs.trackAvailability(principalID: digest)).map { ($0.trackID, $0) })
        #expect(loadedNoResearch[.grandmastersForge]?.available == true)
        #expect(loadedNoResearch[.compressionAlchemy]?.available == false)
        #expect(loadedNoResearch[.compressionAlchemy]?.unavailableReason == "model_track_host_not_wired")
        #expect(loadedNoResearch[.surgeonAndShield]?.available == false)
        #expect(loadedNoResearch[.surgeonAndShield]?.unavailableReason == "model_track_host_not_wired")
        #expect(loadedNoResearch[.loraDoraBTX]?.available == false)
        #expect(loadedNoResearch[.loraDoraBTX]?.unavailableReason == "model_track_host_not_wired")

        let withResearch = ServeCommand.makeWave21Bundle(
            orchestrator: orchestrator,
            launch: ServerLaunch(config: config, startREST: true, mcpServer: nil, researchTools: true),
            serverSessionID: "sess-r"
        )
        let loadedWithResearch = Dictionary(uniqueKeysWithValues: (await withResearch.labs.trackAvailability(principalID: digest)).map { ($0.trackID, $0) })
        #expect(loadedWithResearch[.compressionAlchemy]?.available == false)
        #expect(loadedWithResearch[.surgeonAndShield]?.available == true)
        #expect(loadedWithResearch[.surgeonAndShield]?.unavailableReason == nil)
        #expect(loadedWithResearch[.loraDoraBTX]?.available == false)
        #expect(loadedWithResearch[.loraDoraBTX]?.unavailableReason == "model_track_host_not_wired")

        actor EvalCounter { var count = 0; func bump() { count += 1 } }
        let counter = EvalCounter()
        let guardedArena = LiveLabsCampaignHost(
            orchestrator: orchestrator,
            masterPrincipalID: digest,
            modelArenaEvaluator: { _, _, _, _ in await counter.bump(); return [] }
        )
        let req = LabsArenaRunRequest(
            boardKind: .chess, candidateModelID: "org/model", baselineModelID: "first-legal",
            positionIDs: ["pos-1"], limits: LabsArenaLimits(maxPlies: 8, moveTimeMs: 500)
        )
        await #expect(throws: LabsCampaignError.receiptRejected(.mismatched)) {
            _ = try await guardedArena.runLocalArena(request: req, principalID: "unauthorized-principal")
        }
        #expect(await counter.count == 0)
    }
}

extension LiveLabsCampaignBridge1677Tests {
    @Test("Completion receipt bridge verifies matching training and diagnostic receipts and rejects stale or invalid completions")
    func completionReceiptBridgeScopeAndStaleness() async throws {
        let engine = RoutingTelemetryEngine()
        let orchestrator = ModelOrchestratorActor(engine: engine)
        let host = LiveLabsCampaignHost(
            orchestrator: orchestrator,
            masterPrincipalID: "principal-a",
            bridge: LiveLabsCampaignHost.BridgeConfig(compressionHostAvailable: true, surgeonHostAvailable: true)
        )

        #expect(!(await host.recordCompletedTrainingJob(.init(
            jobID: "unloaded-job", artifactSHA256: "abc123", expectedModelID: "org/m1",
            expectedModelGeneration: 1, phase: .succeeded, principalID: "principal-a"
        ))))

        try await orchestrator.loadModel(path: "org/m1")
        let modelID = await host.activeModelID()
        let gen1 = await host.activeModelGeneration()

        #expect(!(await host.recordCompletedTrainingJob(.init(
            jobID: "running-job", artifactSHA256: "abc123", expectedModelID: modelID,
            expectedModelGeneration: gen1, phase: .running, principalID: "principal-a"
        ))))
        #expect(!(await host.recordCompletedTrainingJob(.init(
            jobID: "empty-sha", artifactSHA256: "   ", expectedModelID: modelID,
            expectedModelGeneration: gen1, phase: .succeeded, principalID: "principal-a"
        ))))
        #expect(!(await host.recordCompletedTrainingJob(.init(
            jobID: "wrong-owner", artifactSHA256: "abc123", expectedModelID: modelID,
            expectedModelGeneration: gen1, phase: .succeeded, principalID: "principal-b"
        ))))
        #expect(!(await host.recordCompletedTrainingJob(.init(
            jobID: "stale-gen", artifactSHA256: "abc123", expectedModelID: modelID,
            expectedModelGeneration: gen1 + 1, phase: .succeeded, principalID: "principal-a"
        ))))
        #expect(await host.recordCompletedTrainingJob(.init(
            jobID: "job-ok", artifactSHA256: "deadbeef", expectedModelID: modelID,
            expectedModelGeneration: gen1, phase: .succeeded, qualityMetricScore: 0.88, principalID: "principal-a"
        )))
        #expect(await host.recordCompletedTrainingJob(.init(
            jobID: "job-failed", artifactSHA256: "", expectedModelID: modelID,
            expectedModelGeneration: gen1, phase: .failed, principalID: "principal-a"
        )))
        #expect(await host.recordCompletedDiagnostic(.init(
            evidenceID: "diag-comp", expectedModelID: modelID, kind: .compressionMeasurement,
            expectedModelGeneration: gen1, phase: .succeeded, qualityMetricScore: 4.0, principalID: "principal-a"
        )))
        #expect(!(await host.recordCompletedDiagnostic(.init(
            evidenceID: "diag-spoof", expectedModelID: modelID, kind: .trainingJob,
            expectedModelGeneration: gen1, phase: .succeeded, principalID: "principal-a"
        ))))

        let trainReq = LabsStepRecordRequest(campaignID: .loraDoraBTX, stepID: "ldb-train-adapter", receiptKind: .trainingJob, receiptID: "job-ok")
        let trainEvidence = try await host.verifyTerminalReceipt(request: trainReq, principalID: "principal-a", modelID: modelID)
        #expect(trainEvidence.receiptID == "job-ok")

        let failedReq = LabsStepRecordRequest(campaignID: .loraDoraBTX, stepID: "ldb-train-adapter", receiptKind: .trainingJob, receiptID: "job-failed")
        await #expect(throws: LabsCampaignError.receiptRejected(.failed)) {
            _ = try await host.verifyTerminalReceipt(request: failedReq, principalID: "principal-a", modelID: modelID)
        }

        let compReq = LabsStepRecordRequest(campaignID: .compressionAlchemy, stepID: "ca-quant-compare", receiptKind: .compressionMeasurement, receiptID: "diag-comp")
        let compEvidence = try await host.verifyTerminalReceipt(request: compReq, principalID: "principal-a", modelID: modelID)
        #expect(compEvidence.receiptID == "diag-comp")

        try await orchestrator.loadModel(path: "org/m2")
        try await orchestrator.loadModel(path: "org/m1")
        #expect(!(await host.recordCompletedTrainingJob(.init(
            jobID: "late-job", artifactSHA256: "deadbeef", expectedModelID: modelID,
            expectedModelGeneration: gen1, phase: .succeeded, principalID: "principal-a"
        ))))
        await #expect(throws: LabsCampaignError.receiptRejected(.stale)) {
            _ = try await host.verifyTerminalReceipt(request: trainReq, principalID: "principal-a", modelID: modelID)
        }
    }
}
