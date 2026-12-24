@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltServer
import Foundation
import Testing

private struct BridgeModelState {
    let modelID: String
    let generation: UInt64
    let loaded: Bool
    var tuple: LiveLabsCompressionBridge.RawModelState { (modelID, generation, loaded) }
}

private actor MutableModelStateBox {
    private var state: LiveLabsCompressionBridge.RawModelState?

    init(_ initial: LiveLabsCompressionBridge.RawModelState?) { self.state = initial }
    func get() -> LiveLabsCompressionBridge.RawModelState? { state }
    func set(_ value: LiveLabsCompressionBridge.RawModelState?) { state = value }
}

private actor BridgeTestGate {
    private var entered = false
    private var released = false
    private var enterWaiters: [CheckedContinuation<Void, Never>] = []
    private var releaseWaiters: [CheckedContinuation<Void, Never>] = []

    func enterAndWait() async {
        entered = true
        let waiters = enterWaiters
        enterWaiters.removeAll()
        for waiter in waiters { waiter.resume() }
        if released { return }
        await withCheckedContinuation { releaseWaiters.append($0) }
    }

    func waitForEntry() async {
        if entered { return }
        await withCheckedContinuation { enterWaiters.append($0) }
    }

    func release() {
        released = true
        let waiters = releaseWaiters
        releaseWaiters.removeAll()
        for waiter in waiters { waiter.resume() }
    }
}

private actor StubDistillationRunHost: DistillationRunHost {
    var ackResult: Result<DistillationProviderAck, DistillationRunError>
    var verifyResult: Result<Bool, DistillationRunError>
    var pollGate: BridgeTestGate?
    var verifyGate: BridgeTestGate?
    var pollCalls = 0
    var verifyCalls = 0

    init(
        ack: Result<DistillationProviderAck, DistillationRunError>,
        verify: Result<Bool, DistillationRunError> = .success(true)
    ) {
        self.ackResult = ack
        self.verifyResult = verify
    }

    func configure(
        ack: Result<DistillationProviderAck, DistillationRunError>? = nil,
        verify: Result<Bool, DistillationRunError>? = nil,
        pollGate: BridgeTestGate? = nil,
        verifyGate: BridgeTestGate? = nil
    ) {
        if let ack { self.ackResult = ack }
        if let verify { self.verifyResult = verify }
        self.pollGate = pollGate
        self.verifyGate = verifyGate
    }

    func connectorStatuses() async -> [DistillationConnectorStatus] { [] }
    func validateCompatibility(for spec: DistillationRunSpec) async throws(DistillationRunError) -> DistillationHostCompatibility { throw .hostUnavailable }
    func verifyCorpusIntegrity(for spec: DistillationRunSpec) async throws(DistillationRunError) {}
    func submitRun(_ request: DistillationLaunchRequest, preview: DistillationValidationPreview) async throws(DistillationRunError) -> DistillationProviderAck { throw .hostUnavailable }
    func cancelRun(providerRunID: String, connectorID: String) async throws(DistillationRunError) -> DistillationProviderAck { throw .hostUnavailable }
    func pullArtifact(providerRunID: String, connectorID: String, stagingRoot: URL) async throws(DistillationRunError) -> DistillationPullSource { throw .hostUnavailable }

    func pollRun(providerRunID: String, connectorID: String) async throws(DistillationRunError) -> DistillationProviderAck {
        pollCalls += 1
        if let pollGate { await pollGate.enterAndWait() }
        return try ackResult.get()
    }

    func verifyLocalLoad(stagedFileURL: URL, expectedSHA256: String) async throws(DistillationRunError) -> Bool {
        verifyCalls += 1
        if let verifyGate { await verifyGate.enterAndWait() }
        return try verifyResult.get()
    }
}

private struct BridgeTempDirs {
    let root: URL
    let corpora: URL
    let staging: URL
    let artifacts: URL
    let configURL: URL

    init() throws {
        let base = FileManager.default.temporaryDirectory.appending(component: "labs-comp-bridge-\(UUID().uuidString)")
        let corpora = base.appending(component: "corpora")
        let staging = base.appending(component: "staging")
        let artifacts = base.appending(component: "artifacts")
        for dir in [corpora, staging, artifacts] {
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        }
        self.root = base
        self.corpora = corpora
        self.staging = staging
        self.artifacts = artifacts
        self.configURL = base.appending(component: "distillation_connectors.json")
    }

    func cleanup() { try? FileManager.default.removeItem(at: root) }

    func writeCorpus(name: String) throws -> String {
        let data = Data("{\"text\":\"alpha\"}\n".utf8)
        try data.write(to: corpora.appending(component: name))
        return CanonicalManifestDigest.sha256Hex(of: data)
    }

    func writeSafetensors(name: String) throws -> (url: URL, sha256: String, byteCount: Int64) {
        let header = Data("{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}".utf8)
        var length = UInt64(header.count).littleEndian
        var payload = Data(bytes: &length, count: 8)
        payload.append(header)
        payload.append(contentsOf: [0, 0, 128, 63])
        let url = artifacts.appending(component: name)
        try payload.write(to: url)
        return (url, CanonicalManifestDigest.sha256Hex(of: payload), Int64(payload.count))
    }
}

private func digestHex(_ text: String) -> String {
    CanonicalManifestDigest.sha256Hex(of: Data(text.utf8))
}

private func makeDistillRequest(corpusSHA: String) throws -> (DistillationLaunchRequest, DistillationValidationPreview) {
    let spec = DistillationRunSpec(
        models: DistillationModelBinding(teacherID: "org/teacher", teacherRevision: "rev-t1", studentID: "org/student", studentRevision: "rev-s1", tokenizerCompatibilityDigest: digestHex("tok-v1")),
        schedule: DistillationSchedule(steps: 2, batchSize: 1, learningRate: 1e-4),
        corpus: DistillationCorpusBinding(corpusMixID: "mix-a", corpusMixManifestSHA256: digestHex("mix-v1"), selectedRowsFingerprintSHA256: digestHex("rows-v1"), localCorpusContentSHA256: corpusSHA),
        resourceEnvelope: DistillationResourceEnvelope(estimatedVRAMGiB: 8.0, estimatedTransferBytes: 0, estimatedDurationSeconds: 30, accelerator: "m4-pro"),
        handoff: DistillationHandoffBinding(connectorID: LiveDistillationRunHost.localConnectorID, connectorKind: .local, transferManifestDigest: digestHex("transfer-v1"), destinationEndpoint: "local")
    )
    let preview = try DistillationValidationPreview.make(spec: spec)
    let request = DistillationLaunchRequest(requestID: "req-1677-001", spec: preview.spec, launchConfirmDigest: preview.launchConfirmDigest, confirmLaunch: true)
    return (request, preview)
}

private struct CompDraft {
    var id = "comp-fp16-vs-q4", baselineLabel = "fp16", variantLabel = "macaq-4bit", modelID = "org/model-a"
    var baselineBPW = 16.0, candidateBPW = 4.0, baselineQuality = 5.2, candidateQuality = 5.4
    var baselineBytes: Int64 = 4_000, candidateBytes: Int64 = 1_000
    var generation: UInt64 = 1

    func build() -> LabsCompressionComparisonInput {
        LabsCompressionComparisonInput(
            evidenceID: id, baselineLabel: baselineLabel, variantLabel: variantLabel,
            baselineBitsPerWeight: baselineBPW, candidateBitsPerWeight: candidateBPW,
            baselineBytes: baselineBytes, candidateBytes: candidateBytes,
            baselineQualityMetric: baselineQuality, candidateQualityMetric: candidateQuality,
            expectedModelID: modelID, expectedModelGeneration: generation
        )
    }
}

private func makeComparison(_ edit: (inout CompDraft) -> Void = { _ in }) -> LabsCompressionComparisonInput {
    var draft = CompDraft()
    edit(&draft)
    return draft.build()
}

private struct BridgeOptions {
    var initialState: BridgeModelState? = BridgeModelState(modelID: "org/model-a", generation: 1, loaded: true)
    var compressionHostAvailable = true
    var distillationHost: any DistillationRunHost = StubDistillationRunHost(ack: .failure(.hostUnavailable))
    var maxTrackedReceipts = LiveLabsCompressionBridgeCore.maxTrackedReceipts
}

private func makeBridgeContext(_ options: BridgeOptions = BridgeOptions()) -> (
    stateBox: MutableModelStateBox,
    campaignHost: LiveLabsCampaignHost,
    bridge: LiveLabsCompressionBridge
) {
    let stateBox = MutableModelStateBox(options.initialState?.tuple)
    let orchestrator = ModelOrchestratorActor(engine: MockInferenceEngine())
    let provider: LiveLabsCompressionBridge.ModelStateProvider = { await stateBox.get() }
    let campaignHost = LiveLabsCampaignHost(
        orchestrator: orchestrator,
        masterPrincipalID: "principal-a",
        modelArenaEvaluator: { req, _, _, _ in
            req.positionIDs.map { LabsArenaPositionOutcome(positionID: $0, result: .win, plies: 4) }
        },
        bridge: LiveLabsCampaignHost.BridgeConfig(
            modelStateProvider: provider,
            compressionHostAvailable: options.compressionHostAvailable
        )
    )
    let bridge = LiveLabsCompressionBridge(
        campaignHost: campaignHost,
        distillationHost: options.distillationHost,
        masterPrincipalID: "principal-a",
        modelStateProvider: provider,
        maxTrackedReceipts: options.maxTrackedReceipts
    )
    return (stateBox, campaignHost, bridge)
}

@Suite("LiveLabsCompressionBridge receipt verification, epoch guards & XP idempotency (#1677)")
struct LiveLabsCompressionBridge1677Tests {
    @Test("Track availability gates compressionAlchemy on loaded model, host wiring, and principal binding")
    func trackAvailabilityGating() async {
        let unloaded = makeBridgeContext(BridgeOptions(initialState: BridgeModelState(modelID: "org/model-a", generation: 1, loaded: false)))
        let unloadedStatus = await unloaded.bridge.compressionTrackAvailability(principalID: "principal-a")
        #expect(!unloadedStatus.available && unloadedStatus.unavailableReason == "model_not_loaded")

        let unwired = makeBridgeContext(BridgeOptions(compressionHostAvailable: false))
        let unwiredStatus = await unwired.bridge.compressionTrackAvailability(principalID: "principal-a")
        #expect(!unwiredStatus.available && unwiredStatus.unavailableReason == "model_track_host_not_wired")

        let wired = makeBridgeContext()
        let okStatus = await wired.bridge.compressionTrackAvailability(principalID: "principal-a")
        #expect(okStatus.available && okStatus.unavailableReason == nil)

        let emptyPrincipal = await wired.bridge.compressionTrackAvailability(principalID: "   ")
        #expect(!emptyPrincipal.available && emptyPrincipal.unavailableReason == "empty_principal_id")

        let wrongPrincipal = await wired.bridge.compressionTrackAvailability(principalID: "principal-b")
        #expect(!wrongPrincipal.available && wrongPrincipal.unavailableReason == "principal_mismatch")

        await wired.stateBox.set(nil)
        let incoherent = await wired.bridge.compressionTrackAvailability(principalID: "principal-a")
        #expect(!incoherent.available && incoherent.unavailableReason == "stale_model_state")

        await #expect(throws: LabsCompressionBridgeError.hostNotWired) {
            _ = try await unwired.bridge.recordCompressionComparison(makeComparison(), principalID: "principal-a")
        }
        await #expect(throws: LabsCompressionBridgeError.modelNotLoaded) {
            _ = try await unloaded.bridge.recordCompressionComparison(makeComparison(), principalID: "principal-a")
        }
    }

    @Test("Compression comparison accepts finite real measurements and rejects invalid, NaN, negative, or path-leaking inputs")
    func compressionComparisonValidation() async throws {
        let ctx = makeBridgeContext()
        let ok = try await ctx.bridge.recordCompressionComparison(makeComparison(), principalID: "principal-a")
        #expect(ok == .recorded(receiptID: "comp-fp16-vs-q4", kind: .compressionMeasurement, qualityMetricScore: 4.0))

        let req = LabsStepRecordRequest(
            campaignID: .compressionAlchemy,
            stepID: "ca-quant-compare",
            receiptKind: .compressionMeasurement,
            receiptID: "comp-fp16-vs-q4"
        )
        let evidence = try await ctx.campaignHost.verifyTerminalReceipt(request: req, principalID: "principal-a", modelID: "org/model-a")
        #expect(evidence.qualityMetricScore == 4.0)

        let invalidInputs: [LabsCompressionComparisonInput] = [
            makeComparison { $0.id = "   " },
            makeComparison { $0.id = "/Users/alice/secret" },
            makeComparison { $0.id = "same-labels"; $0.baselineLabel = "q4"; $0.variantLabel = "q4" },
            makeComparison { $0.id = "nan-bpw"; $0.candidateBPW = .nan },
            makeComparison { $0.id = "inf-bpw"; $0.baselineBPW = .infinity },
            makeComparison { $0.id = "neg-bpw"; $0.candidateBPW = -4.0 },
            makeComparison { $0.id = "zero-bytes"; $0.candidateBytes = 0 },
            makeComparison { $0.id = "neg-bytes"; $0.baselineBytes = -10 },
            makeComparison { $0.id = "nan-quality"; $0.candidateQuality = .nan },
            makeComparison { $0.id = "neg-quality"; $0.baselineQuality = -0.1 },
            makeComparison { $0.id = "bad-model"; $0.modelID = "/Users/alice/model" },
        ]
        for input in invalidInputs {
            await #expect(throws: LabsCompressionBridgeError.self) {
                _ = try await ctx.bridge.recordCompressionComparison(input, principalID: "principal-a")
            }
        }
    }
}

extension LiveLabsCompressionBridge1677Tests {
    @Test("Distillation verification rejects non-completed phases and invalid manifests")
    func distillationRejectsNonCompletedAndBadManifest() async {
        let validSHA = digestHex("artifact-v1")
        let dummyURL = URL(fileURLWithPath: "/nonexistent/staged.safetensors")
        let stub = StubDistillationRunHost(ack: .success(DistillationProviderAck(
            providerRunID: "local-1",
            phase: .completed,
            expectedByteCount: 128,
            expectedSHA256: validSHA
        )))
        let ctx = makeBridgeContext(BridgeOptions(distillationHost: stub))
        let request = LabsDistillationVerificationRequest(
            runID: "local-1", stagedFileURL: dummyURL, expectedModelID: "org/model-a", expectedModelGeneration: 1
        )
        let badPhases: [DistillationRunPhase] = [.queued, .running, .unavailable, .interrupted, .cancelled, .failed, .uncertain]
        for phase in badPhases {
            await stub.configure(ack: .success(DistillationProviderAck(
                providerRunID: "local-1", phase: phase, expectedByteCount: 128, expectedSHA256: validSHA
            )))
            await #expect(throws: LabsCompressionBridgeError.distillationNotCompleted(phase)) {
                _ = try await ctx.bridge.recordVerifiedDistillation(request, principalID: "principal-a")
            }
        }
        let badManifests: [DistillationProviderAck] = [
            DistillationProviderAck(providerRunID: "other-run", phase: .completed, expectedByteCount: 128, expectedSHA256: validSHA),
            DistillationProviderAck(providerRunID: "local-1", phase: .completed, expectedByteCount: 0, expectedSHA256: validSHA),
            DistillationProviderAck(providerRunID: "local-1", phase: .completed, expectedByteCount: 128, expectedSHA256: nil),
            DistillationProviderAck(providerRunID: "local-1", phase: .completed, expectedByteCount: 128, expectedSHA256: "ABCD"),
            DistillationProviderAck(providerRunID: "local-1", phase: .completed, expectedByteCount: 128, expectedSHA256: validSHA.uppercased()),
        ]
        for ack in badManifests {
            await stub.configure(ack: .success(ack))
            await #expect(throws: LabsCompressionBridgeError.self) {
                _ = try await ctx.bridge.recordVerifiedDistillation(request, principalID: "principal-a")
            }
        }
    }

    @Test("Distillation verification rejects invalid loss, failed local load, traversal URLs, and host path leaks")
    func distillationRejectsBadLossFailedLoadAndPaths() async {
        let validSHA = digestHex("artifact-v2")
        let dummyURL = URL(fileURLWithPath: "/nonexistent/staged.safetensors")
        let stub = StubDistillationRunHost(ack: .success(DistillationProviderAck(
            providerRunID: "local-2", phase: .completed, expectedByteCount: 128, expectedSHA256: validSHA
        )))
        let ctx = makeBridgeContext(BridgeOptions(distillationHost: stub))
        let request = LabsDistillationVerificationRequest(
            runID: "local-2", stagedFileURL: dummyURL, expectedModelID: "org/model-a", expectedModelGeneration: 1
        )
        for badLoss in [Double.nan, Double.infinity, -0.5] {
            var badProgress = DistillationProgressSummary(step: 2, totalSteps: 2)
            badProgress.loss = badLoss
            await stub.configure(ack: .success(DistillationProviderAck(
                providerRunID: "local-2",
                phase: .completed,
                progress: badProgress,
                expectedByteCount: 128,
                expectedSHA256: validSHA
            )))
            await #expect(throws: LabsCompressionBridgeError.invalidMeasurement("invalid_final_loss")) {
                _ = try await ctx.bridge.recordVerifiedDistillation(request, principalID: "principal-a")
            }
        }
        await stub.configure(
            ack: .success(DistillationProviderAck(providerRunID: "local-2", phase: .completed, expectedByteCount: 128, expectedSHA256: validSHA)),
            verify: .success(false)
        )
        await #expect(throws: LabsCompressionBridgeError.localLoadVerificationFailed) {
            _ = try await ctx.bridge.recordVerifiedDistillation(request, principalID: "principal-a")
        }
        let traversalURL = URL(fileURLWithPath: "/tmp/a/../b.safetensors")
        let traversalReq = LabsDistillationVerificationRequest(
            runID: "local-2", stagedFileURL: traversalURL, expectedModelID: "org/model-a", expectedModelGeneration: 1
        )
        await #expect(throws: LabsCompressionBridgeError.invalidArtifactManifest("invalid_staged_file_url")) {
            _ = try await ctx.bridge.recordVerifiedDistillation(traversalReq, principalID: "principal-a")
        }
        await stub.configure(ack: .failure(.pathViolation("/Users/alice/private/secret.safetensors")))
        do {
            _ = try await ctx.bridge.recordVerifiedDistillation(request, principalID: "principal-a")
            Issue.record("expected pathViolation error")
        } catch let error {
            #expect(error == .distillationHostError("path_violation"))
            #expect(!String(describing: error).contains("/Users/alice"))
        }
    }

    @Test("Mismatched principal, modelID, generation, and mid-await model switches fail closed")
    func scopeAndMidAwaitModelSwitchGuards() async {
        let validSHA = digestHex("artifact-switch")
        let dummyURL = URL(fileURLWithPath: "/nonexistent/staged.safetensors")
        let stub = StubDistillationRunHost(ack: .success(DistillationProviderAck(
            providerRunID: "local-switch", phase: .completed, expectedByteCount: 64, expectedSHA256: validSHA
        )))
        let ctx = makeBridgeContext(BridgeOptions(distillationHost: stub))

        await #expect(throws: LabsCompressionBridgeError.invalidPrincipal) {
            _ = try await ctx.bridge.recordCompressionComparison(makeComparison(), principalID: "principal-b")
        }
        await #expect(throws: LabsCompressionBridgeError.invalidPrincipal) {
            _ = try await ctx.bridge.recordCompressionComparison(makeComparison(), principalID: "   ")
        }
        await #expect(throws: LabsCompressionBridgeError.modelMismatch) {
            _ = try await ctx.bridge.recordCompressionComparison(makeComparison { $0.modelID = "org/other" }, principalID: "principal-a")
        }
        await #expect(throws: LabsCompressionBridgeError.staleModelState) {
            _ = try await ctx.bridge.recordCompressionComparison(makeComparison { $0.generation = 2 }, principalID: "principal-a")
        }

        let pollGate = BridgeTestGate()
        await stub.configure(pollGate: pollGate)
        let pollReq = LabsDistillationVerificationRequest(
            runID: "local-switch", stagedFileURL: dummyURL, expectedModelID: "org/model-a", expectedModelGeneration: 1
        )
        let pollTask = Task { try await ctx.bridge.recordVerifiedDistillation(pollReq, principalID: "principal-a") }
        await pollGate.waitForEntry()
        await ctx.stateBox.set(("org/model-a", 2, true))
        await pollGate.release()
        await #expect(throws: LabsCompressionBridgeError.staleModelState) {
            _ = try await pollTask.value
        }

        await ctx.stateBox.set(("org/model-a", 2, true))
        let verifyGate = BridgeTestGate()
        await stub.configure(pollGate: nil, verifyGate: verifyGate)
        let verifyReq = LabsDistillationVerificationRequest(
            runID: "local-switch", stagedFileURL: dummyURL, expectedModelID: "org/model-a", expectedModelGeneration: 2
        )
        let verifyTask = Task { try await ctx.bridge.recordVerifiedDistillation(verifyReq, principalID: "principal-a") }
        await verifyGate.waitForEntry()
        await ctx.stateBox.set(("org/model-b", 3, true))
        await verifyGate.release()
        await #expect(throws: LabsCompressionBridgeError.modelMismatch) {
            _ = try await verifyTask.value
        }
    }
}

private func runCompletedLocalDistillation(dirs: BridgeTempDirs) async throws -> (
    host: LiveDistillationRunHost,
    runID: String,
    stagedURL: URL
) {
    let corpusSHA = try dirs.writeCorpus(name: "mix-a.jsonl")
    let artifact = try dirs.writeSafetensors(name: "student.safetensors")
    let (launchReq, preview) = try makeDistillRequest(corpusSHA: corpusSHA)
    let orchestrator = ModelOrchestratorActor(engine: MockInferenceEngine())
    try await orchestrator.loadModel(path: "org/model-a")
    let distHost = LiveDistillationRunHost(
        orchestrator: orchestrator,
        corporaRoot: dirs.corpora,
        localExecutor: { _, _, _ in
            LocalDistillationRunResult(
                artifactFileURL: artifact.url,
                artifactFileName: "student.safetensors",
                finalLoss: 0.42,
                stepsCompleted: 2,
                totalSteps: 2
            )
        },
        connectorsConfigURL: dirs.configURL
    )
    let submitted = try await distHost.submitRun(launchReq, preview: preview)
    var ack = submitted
    for _ in 0 ..< 100_000 {
        ack = try await distHost.pollRun(providerRunID: submitted.providerRunID, connectorID: LiveDistillationRunHost.localConnectorID)
        if ack.phase.isTerminal { break }
        await Task.yield()
    }
    #expect(ack.phase == .completed)
    let pulled = try await distHost.pullArtifact(
        providerRunID: submitted.providerRunID,
        connectorID: LiveDistillationRunHost.localConnectorID,
        stagingRoot: dirs.staging
    )
    guard case .file(let relPath) = pulled else {
        throw DistillationRunError.integrityMismatch("expected_file_pull_source")
    }
    return (distHost, submitted.providerRunID, dirs.staging.appending(path: relPath))
}

private func completeCompressionPrerequisites(
    campaignHost: LiveLabsCampaignHost,
    campaignActor: LabsCampaignStateActor,
    principal: LabsServerPrincipal
) async throws {
    let mated = LabsBoardSnapshot(
        kind: .chess, sideToMove: .first,
        pieces: [LabsBoardPiece(row: 7, col: 7, side: .first, piece: "K"), LabsBoardPiece(row: 6, col: 6, side: .second, piece: "Q"), LabsBoardPiece(row: 5, col: 5, side: .second, piece: "K")],
        ply: 8
    )
    _ = try await campaignHost.computeSolverReply(session: LabsBoardSession(sessionID: "chess-mate", initial: mated))
    _ = try await campaignActor.recordVerifiedStep(
        LabsStepRecordRequest(campaignID: .grandmastersForge, stepID: "gf-chess-solver", receiptKind: .boardSession, receiptID: "chess-mate"),
        principal: principal
    )
    _ = await campaignHost.recordCompletedTrainingJob(LiveLabsCampaignHost.TrainingJobCompletion(
        jobID: "lora-1", artifactSHA256: digestHex("lora"), expectedModelID: "org/model-a", expectedModelGeneration: 1, phase: .succeeded, principalID: "principal-a"
    ))
    _ = try await campaignActor.recordVerifiedStep(
        LabsStepRecordRequest(campaignID: .loraDoraBTX, stepID: "ldb-train-adapter", receiptKind: .trainingJob, receiptID: "lora-1"),
        principal: principal
    )
    let arena = try await campaignActor.runArena(
        LabsArenaRunRequest(boardKind: .chess, candidateModelID: "org/model-a", baselineModelID: "org/base", positionIDs: ["p1"]),
        principal: principal
    )
    _ = try await campaignActor.recordVerifiedStep(
        LabsStepRecordRequest(campaignID: .loraDoraBTX, stepID: "ldb-btx-arena", receiptKind: .arenaRun, receiptID: arena.runID),
        principal: principal
    )
}

extension LiveLabsCompressionBridge1677Tests {
    @Test("Real LiveDistillationRunHost and duplicate replays never overwrite terminal state or double-award XP")
    func endToEndRealDistillationAndXPIdempotency() async throws {
        let dirs = try BridgeTempDirs()
        defer { dirs.cleanup() }
        let distilled = try await runCompletedLocalDistillation(dirs: dirs)
        let ctx = makeBridgeContext(BridgeOptions(distillationHost: distilled.host, maxTrackedReceipts: 2))
        let campaignActor = LabsCampaignStateActor(host: ctx.campaignHost)
        let principal = LabsServerPrincipal(principalID: "principal-a", serverSessionID: "sess-a")
        try await completeCompressionPrerequisites(campaignHost: ctx.campaignHost, campaignActor: campaignActor, principal: principal)

        let comp = makeComparison { $0.id = "comp-1" }
        #expect(try await ctx.bridge.recordCompressionComparison(comp, principalID: "principal-a") == .recorded(receiptID: "comp-1", kind: .compressionMeasurement, qualityMetricScore: 4.0))
        #expect(try await ctx.bridge.recordCompressionComparison(comp, principalID: "principal-a") == .duplicateNoOp(receiptID: "comp-1", kind: .compressionMeasurement))
        await #expect(throws: LabsCompressionBridgeError.receiptConflict) {
            _ = try await ctx.bridge.recordCompressionComparison(makeComparison { $0.id = "comp-1"; $0.candidateBytes = 2_000 }, principalID: "principal-a")
        }

        let quantReq = LabsStepRecordRequest(campaignID: .compressionAlchemy, stepID: "ca-quant-compare", receiptKind: .compressionMeasurement, receiptID: "comp-1")
        let quantFirst = try await campaignActor.recordVerifiedStep(quantReq, principal: principal)
        let quantDup = try await campaignActor.recordVerifiedStep(quantReq, principal: principal)
        #expect(quantFirst.awardedXP == 200 && !quantFirst.duplicateNoOp && quantFirst.totalXP == 700)
        #expect(quantDup.awardedXP == 0 && quantDup.duplicateNoOp && quantDup.totalXP == 700)

        let distillReq = LabsDistillationVerificationRequest(
            runID: distilled.runID, stagedFileURL: distilled.stagedURL, expectedModelID: "org/model-a", expectedModelGeneration: 1
        )
        #expect(try await ctx.bridge.recordVerifiedDistillation(distillReq, principalID: "principal-a") == .recorded(receiptID: distilled.runID, kind: .trainingJob, qualityMetricScore: 0.42))
        #expect(try await ctx.bridge.recordVerifiedDistillation(distillReq, principalID: "principal-a") == .duplicateNoOp(receiptID: distilled.runID, kind: .trainingJob))

        let verifyStep = LabsStepRecordRequest(campaignID: .compressionAlchemy, stepID: "ca-distill-verify", receiptKind: .trainingJob, receiptID: distilled.runID)
        let distStepFirst = try await campaignActor.recordVerifiedStep(verifyStep, principal: principal)
        let distStepDup = try await campaignActor.recordVerifiedStep(verifyStep, principal: principal)
        #expect(distStepFirst.awardedXP == 240 && !distStepFirst.duplicateNoOp && distStepFirst.totalXP == 940)
        #expect(distStepDup.awardedXP == 0 && distStepDup.duplicateNoOp && distStepDup.totalXP == 940)

        _ = try await ctx.bridge.recordCompressionComparison(makeComparison { $0.id = "comp-2" }, principalID: "principal-a")
        #expect(try await ctx.bridge.recordCompressionComparison(makeComparison { $0.id = "comp-2" }, principalID: "principal-a") == .duplicateNoOp(receiptID: "comp-2", kind: .compressionMeasurement))
    }

    @Test("Bridge throws hostRejectedReceipt when campaignHost rejects completion due to mismatched principal")
    func hostRejectionFailsClosed() async {
        let stateBox = MutableModelStateBox(("org/model-a", 1, true))
        let provider: LiveLabsCompressionBridge.ModelStateProvider = { await stateBox.get() }
        let mismatchedCampaign = LiveLabsCampaignHost(
            orchestrator: ModelOrchestratorActor(engine: MockInferenceEngine()),
            masterPrincipalID: "principal-other",
            bridge: LiveLabsCampaignHost.BridgeConfig(modelStateProvider: provider, compressionHostAvailable: true)
        )
        let bridge = LiveLabsCompressionBridge(
            campaignHost: mismatchedCampaign,
            distillationHost: StubDistillationRunHost(ack: .failure(.hostUnavailable)),
            masterPrincipalID: "principal-a",
            modelStateProvider: provider
        )
        await #expect(throws: LabsCompressionBridgeError.hostRejectedReceipt) {
            _ = try await bridge.recordCompressionComparison(makeComparison { $0.id = "comp-reject" }, principalID: "principal-a")
        }
    }
}
