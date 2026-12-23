import BasaltCore
@testable import BasaltCLI
@testable import BasaltServer
import Foundation
import Synchronization
import Testing

private actor ArenaSignalGate {
    private var arrived = false
    private var arrivalWaiter: CheckedContinuation<Void, Never>?
    private var releaseWaiter: CheckedContinuation<Void, any Error>?
    private var cancelled = false

    func signalArrival() {
        arrived = true
        arrivalWaiter?.resume()
        arrivalWaiter = nil
    }

    func waitForArrival() async {
        if arrived { return }
        await withCheckedContinuation { arrivalWaiter = $0 }
    }

    func waitForCancel() async throws {
        if cancelled || Task.isCancelled { throw CancellationError() }
        try await withCheckedThrowingContinuation { (cont: CheckedContinuation<Void, any Error>) in
            if cancelled || Task.isCancelled {
                cont.resume(throwing: CancellationError())
            } else {
                releaseWaiter = cont
            }
        }
    }

    func cancelWaiter() {
        cancelled = true
        releaseWaiter?.resume(throwing: CancellationError())
        releaseWaiter = nil
    }
}

private final class FixedArenaClock: Sendable {
    private let base = ContinuousClock.now
    func now() -> ContinuousClock.Instant { base }
}

private final class ScriptedArenaClock: Sendable {
    private let base = ContinuousClock.now
    private let expired = Mutex<Bool>(false)

    func expire(afterMs: Int64 = 60_000) {
        expired.withLock { $0 = true }
    }

    func now() -> ContinuousClock.Instant {
        expired.withLock { $0 } ? base + .milliseconds(60_000) : base
    }
}

private actor ScriptedMoveOrchestrator: ModelOrchestrating {
    let gate = GenerationGate()
    let sessionLog: SessionLogWriter? = nil
    let telemetry = TelemetryTracker()
    var currentModelId = "org/arena-model"
    var modelPath = "/tmp/org-arena-model"
    var modelEpoch = 1
    var modelInfo = "scripted"
    var loaded = true
    var adapters: [String] = []
    var replies: [String] = []
    var replyIndex = 0
    var seenAdapters: [String?] = []
    var seenPrompts: [String] = []
    var onGenerate: (@Sendable () async -> Void)?
    var suspendOnGenerate: ArenaSignalGate?
    var generateCancelled = false
    var shouldThrow = false

    func configure(loaded: Bool = true, adapters: [String] = [], replies: [String] = [], shouldThrow: Bool = false) {
        self.loaded = loaded
        self.adapters = adapters
        self.replies = replies
        self.replyIndex = 0
        self.shouldThrow = shouldThrow
    }

    func setSuspendOnGenerate(_ gate: ArenaSignalGate?) {
        self.suspendOnGenerate = gate
        self.generateCancelled = false
    }

    func setOnGenerate(_ hook: (@Sendable () async -> Void)?) {
        self.onGenerate = hook
    }

    func bumpEpoch(to epoch: Int) {
        self.modelEpoch = epoch
    }

    var isLoaded: Bool { loaded }
    var adapterNames: [String] { adapters }
    var dkeOverlayNames: [String] { [] }
    var transcribesAudio: Bool { false }
    var readsDocuments: Bool { false }

    func configureCloudFallback(_ fallback: (any CloudFallback)?, arbiter: HybridArbiter, freeMemory: @escaping @Sendable () -> Int64) {}
    func setFreeMemoryProbe(_ probe: @escaping @Sendable () -> Int64) {}
    func setModelId(_ id: String) { currentModelId = id }
    func setAdaptiveThinkingBudget(_ enabled: Bool) {}
    func setDocumentTranscriber(_ transcriber: (any DocumentTranscriber)?, imageFallback: Bool) {}
    func setSpeechFallback(_ fallback: (any AudioTranscriber)?) {}
    func loadModel(path: String) async throws(BasaltError) { loaded = true; modelPath = path; modelEpoch += 1 }
    func unloadModel() async { loaded = false }
    func switchModel(to modelId: String) async throws(BasaltError) { currentModelId = modelId; modelEpoch += 1 }
    func loadAdapters(_ directories: [String: URL]) async throws(BasaltError) { adapters = Array(directories.keys).sorted() }
    func loadDKEOverlays(calibrationURL: URL, overlays: [(name: String, url: URL)]) async throws(BasaltError) {}
    func shutdown(deadline: Duration) async {}
    func healthSnapshot(modelId: String?) async -> HealthResponse {
        HealthResponse(status: "ok", modelId: currentModelId, isReady: loaded, version: HealthResponse.version)
    }
    func telemetrySnapshot() async -> ServerTelemetrySnapshot {
        await telemetry.snapshot()
    }
    func cachedModels() -> [CachedModelInfo] { [] }
    func admissionRefusal(for request: GenerationRequest) async -> BasaltError? { nil }
    func effectiveMaxTokens(for request: GenerationRequest) async -> Int { request.maxTokens ?? 16 }
    func coordinateMemory(with coordinator: MemoryCoordinator) async {}
    func coordinateThermal(with source: @escaping @Sendable () -> ThermalLevel) async {}

    private func markCancelled() {
        generateCancelled = true
    }

    func generate(request: GenerationRequest, modelId: String?) async throws(BasaltError) -> GenerationResponse {
        seenAdapters.append(request.adapter)
        seenPrompts.append(request.prompt)
        if let onGenerate { await onGenerate() }
        if let gate = suspendOnGenerate {
            await gate.signalArrival()
            do {
                try await withTaskCancellationHandler {
                    try await gate.waitForCancel()
                } onCancel: {
                    Task {
                        await self.markCancelled()
                        await gate.cancelWaiter()
                    }
                }
            } catch {
                generateCancelled = true
                throw .cancelled
            }
        }
        if shouldThrow { throw .modelNotLoaded }
        let text = replyIndex < replies.count ? replies[replyIndex] : ""
        replyIndex += 1
        return GenerationResponse(
            generatedText: text,
            promptTokens: 8,
            completionTokens: 2,
            tokensPerSecond: 100,
            generationTime: 0.02,
            timeToFirstToken: 0.01,
            memory: .init(peakBytes: 0, activeBytes: 0, cacheBytes: 0),
            finishReason: .stop
        )
    }

    func generateStream(request: GenerationRequest, modelId: String?) async throws(BasaltError) -> AsyncStream<StreamChunk> {
        AsyncStream { $0.finish() }
    }

    @concurrent nonisolated func transcribingImages(in request: GenerationRequest, modelId: String?) async throws(BasaltError) -> (request: GenerationRequest, images: Int) {
        (request, 0)
    }
    @concurrent nonisolated func ocr(_ request: OCRRequest) async throws(BasaltError) -> OCRResult { throw .modelNotLoaded }
    func transcribe(_ request: TranscriptionRequest) async throws(BasaltError) -> Transcription { throw .modelNotLoaded }
    func research<T: Sendable>(_ body: @Sendable (any ModelResearch) async throws(BasaltError) -> T) async throws(BasaltError) -> T { throw .modelNotLoaded }
    func preemptibly<T: Sendable>(_ body: @Sendable (any ModelLab, StepLease) async throws(BasaltError) -> T) async throws(BasaltError) -> T { throw .modelNotLoaded }
    func exclusively<T: Sendable>(unloadingModel unloads: Bool, _ body: @escaping @Sendable () async throws(BasaltError) -> T) async throws(BasaltError) -> (value: T, swap: Duration) { throw .modelNotLoaded }
}

@Suite("Live model arena evaluator, parser and receipt integration (#1677)")
struct LiveLabsModelArenaTests {
    @Test("LabsModelMoveParser handles exact, think-stripped, prose-wrapped, case-insensitive and illegal outputs")
    func parserBehavior() {
        let session = LabsBoardSession(sessionID: "parse-chess", kind: .chess)
        let legal = session.legalMoves()
        #expect(LabsModelMoveParser.parseMove(from: "e2e4", legalMoves: legal)?.notation == "e2e4")
        #expect(LabsModelMoveParser.parseMove(from: "E2E4", legalMoves: legal)?.notation == "e2e4")
        #expect(LabsModelMoveParser.parseMove(from: "<think>consider e2e4 or d2d4</think>\n`e2e4`.", legalMoves: legal)?.notation == "e2e4")
        #expect(LabsModelMoveParser.parseMove(from: "I choose g1f3!", legalMoves: legal)?.notation == "g1f3")
        #expect(LabsModelMoveParser.parseMove(from: "Move: e2e4", legalMoves: legal)?.notation == "e2e4")
        #expect(LabsModelMoveParser.parseMove(from: "e2e5", legalMoves: legal) == nil)
        #expect(LabsModelMoveParser.parseMove(from: "   ", legalMoves: legal) == nil)
        #expect(LabsModelMoveParser.parseMove(from: "<think>e2e4", legalMoves: legal) == nil)
        let nimLegal = LabsBoardSession(sessionID: "parse-nim", kind: .nim).legalMoves()
        #expect(LabsModelMoveParser.parseMove(from: "Move: h4:0.", legalMoves: nimLegal)?.notation == "h4:0")
    }

    @Test("LabsModelArenaBaseline resolves supported baselines and rejects unknown model IDs")
    func baselineResolution() {
        #expect(LabsModelArenaBaseline.resolve(baselineID: "heuristic-solver", candidateModelID: "org/m", adapterNames: []) == .heuristicSolver)
        #expect(LabsModelArenaBaseline.resolve(baselineID: "heuristic-baseline", candidateModelID: "org/m", adapterNames: []) == .firstLegal)
        #expect(LabsModelArenaBaseline.resolve(baselineID: "first-legal", candidateModelID: "org/m", adapterNames: []) == .firstLegal)
        #expect(LabsModelArenaBaseline.resolve(baselineID: "org/m", candidateModelID: "org/m", adapterNames: []) == .selfPlay)
        #expect(LabsModelArenaBaseline.resolve(baselineID: "lora-v1", candidateModelID: "org/m", adapterNames: ["lora-v1"]) == .adapter("lora-v1"))
        #expect(LabsModelArenaBaseline.resolve(baselineID: "org/other", candidateModelID: "org/m", adapterNames: ["lora-v1"]) == nil)
        #expect(LabsModelArenaBaseline.resolve(baselineID: "   ", candidateModelID: "org/m", adapterNames: []) == nil)
    }

    @Test("Wired evaluator runs live arena, records verified receipt and handles illegal output honestly")
    func liveArenaReceiptAndIllegalMove() async throws {
        let orch = ScriptedMoveOrchestrator()
        let firstChess = LabsBoardSession(sessionID: "c", kind: .chess)
        let firstLegal = try #require(firstChess.legalMoves().first?.notation)
        await orch.configure(loaded: true, replies: ["h1h1", firstLegal, "nonsense-move"])
        let clock = FixedArenaClock()
        let host = LiveLabsCampaignHost(
            orchestrator: orch,
            masterPrincipalID: "principal-a",
            arenaNow: { clock.now() },
            modelArenaEvaluator: LiveLabsModelArenaEvaluator.make(orchestrator: orch, arenaNow: { clock.now() })
        )

        let req = LabsArenaRunRequest(
            campaignID: .loraDoraBTX,
            boardKind: .nim,
            candidateModelID: "org/arena-model",
            baselineModelID: "first-legal",
            positionIDs: ["p1"],
            limits: LabsArenaLimits(maxPlies: 4, moveTimeMs: 500)
        )
        let illegalBoard = try await host.runLocalArena(request: req, principalID: "principal-a")
        #expect(illegalBoard.matches(request: req))
        #expect(illegalBoard.unresolvedCount == 1)
        #expect(illegalBoard.positions[0].reason == "illegal_model_move")

        let stepReq = LabsStepRecordRequest(
            campaignID: .loraDoraBTX,
            stepID: "ldb-btx-arena",
            receiptKind: .arenaRun,
            receiptID: illegalBoard.runID
        )
        await #expect(throws: LabsCampaignError.receiptRejected(.failed)) {
            _ = try await host.verifyTerminalReceipt(request: stepReq, principalID: "principal-a", modelID: "org/arena-model")
        }

        let cancelledTask = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            return try await host.runLocalArena(request: req, principalID: "principal-a")
        }
        switch await cancelledTask.result {
        case .success:
            Issue.record("expected cancelled model arena run to throw")
        case .failure(let error):
            #expect(error as? LabsCampaignError == .receiptRejected(.cancelled))
        }
    }

    @Test("Wired evaluator plays complete Nim game to terminal win/loss and unlocks verified arena receipt")
    func completeGameUnlocksArenaReceipt() async throws {
        let orch = ScriptedMoveOrchestrator()
        var hash: UInt64 = 14_695_981_039_346_656_037
        for byte in "pos-a".utf8 { hash ^= UInt64(byte); hash &*= 1_099_511_628_211 }
        var sim = LabsBoardSession(sessionID: "sim", kind: .nim)
        let op = sim.legalMoves()
        _ = try sim.applyMove(op[Int(hash % UInt64(op.count))])
        var replies: [String] = []
        while !sim.current.outcome.isTerminal {
            if sim.current.sideToMove == .first {
                let move = try #require(LabsSolverMovePicker.pickMove(session: sim))
                replies.append(move.notation)
                _ = try sim.applyMove(move)
            } else {
                let opp = try #require(sim.legalMoves().first)
                _ = try sim.applyMove(opp)
            }
        }
        await orch.configure(loaded: true, replies: replies)
        let host = LiveLabsCampaignHost(
            orchestrator: orch,
            masterPrincipalID: "principal-a",
            modelArenaEvaluator: LiveLabsModelArenaEvaluator.make(orchestrator: orch)
        )
        let req = LabsArenaRunRequest(
            campaignID: .loraDoraBTX,
            boardKind: .nim,
            candidateModelID: "org/arena-model",
            baselineModelID: "first-legal",
            positionIDs: ["pos-a"],
            limits: LabsArenaLimits(maxPlies: 40, moveTimeMs: 500)
        )
        let board = try await host.runLocalArena(request: req, principalID: "principal-a")
        #expect(board.resolvedCount == 1)
        let stepReq = LabsStepRecordRequest(
            campaignID: .loraDoraBTX,
            stepID: "ldb-btx-arena",
            receiptKind: .arenaRun,
            receiptID: board.runID
        )
        let evidence = try await host.verifyTerminalReceipt(request: stepReq, principalID: "principal-a", modelID: "org/arena-model")
        let spec = try #require(LabsCampaignTrackCatalog.step(id: "ldb-btx-arena"))
        let gen = await host.activeModelGeneration()
        #expect(evidence.validate(spec: spec, request: stepReq, principalID: "principal-a", modelID: "org/arena-model", modelGeneration: gen) == .succeeded)
    }
}

extension LiveLabsModelArenaTests {
    @Test("Wired evaluator fails closed for unloaded model, unknown baseline, stale epoch, and adapter routing")
    func failClosedAndAdapterRouting() async throws {
        let orch = ScriptedMoveOrchestrator()
        let host = LiveLabsCampaignHost(
            orchestrator: orch,
            masterPrincipalID: "principal-a",
            modelArenaEvaluator: LiveLabsModelArenaEvaluator.make(orchestrator: orch)
        )
        let req = LabsArenaRunRequest(
            campaignID: .loraDoraBTX,
            boardKind: .nim,
            candidateModelID: "org/arena-model",
            baselineModelID: "first-legal",
            positionIDs: ["p1"],
            limits: LabsArenaLimits(maxPlies: 4, moveTimeMs: 500)
        )

        await orch.configure(loaded: false)
        await #expect(throws: LabsCampaignError.hostUnavailable("model_not_loaded")) {
            _ = try await host.runLocalArena(request: req, principalID: "principal-a")
        }

        await orch.configure(loaded: true, adapters: ["lora-a"], replies: ["h1:0"])
        let badBaseline = LabsArenaRunRequest(
            campaignID: .loraDoraBTX,
            boardKind: .nim,
            candidateModelID: "org/arena-model",
            baselineModelID: "org/missing-baseline",
            positionIDs: ["p1"],
            limits: LabsArenaLimits(maxPlies: 4, moveTimeMs: 500)
        )
        await #expect(throws: LabsCampaignError.hostUnavailable("baseline_model_not_loaded")) {
            _ = try await host.runLocalArena(request: badBaseline, principalID: "principal-a")
        }

        let adapterReq = LabsArenaRunRequest(
            campaignID: .loraDoraBTX,
            boardKind: .nim,
            candidateModelID: "org/arena-model",
            baselineModelID: "lora-a",
            positionIDs: ["p1"],
            limits: LabsArenaLimits(maxPlies: 3, moveTimeMs: 500)
        )
        let firstMove = try #require(LabsBoardSession(sessionID: "x", kind: .nim).legalMoves().first?.notation)
        await orch.configure(loaded: true, adapters: ["lora-a"], replies: [firstMove, firstMove, firstMove])
        _ = try await host.runLocalArena(request: adapterReq, principalID: "principal-a")
        let seen = await orch.seenAdapters
        #expect(seen.contains("lora-a"))

        await orch.setOnGenerate { await orch.bumpEpoch(to: 99) }
        await #expect(throws: LabsCampaignError.receiptRejected(.stale)) {
            _ = try await host.runLocalArena(request: req, principalID: "principal-a")
        }
    }

    @Test("H1: Cooperative move timeout cancels suspended generation and returns move_time_limit")
    func cooperativeMoveTimeoutCancelsAndDrains() async throws {
        let orch = ScriptedMoveOrchestrator()
        let gate = ArenaSignalGate()
        await orch.configure(loaded: true, replies: ["h1:0"])
        await orch.setSuspendOnGenerate(gate)
        let clock = FixedArenaClock()
        let host = LiveLabsCampaignHost(
            orchestrator: orch,
            masterPrincipalID: "principal-a",
            arenaNow: { clock.now() },
            modelArenaEvaluator: LiveLabsModelArenaEvaluator.make(
                orchestrator: orch,
                arenaNow: { clock.now() },
                sleepUntil: { _ in
                    await gate.waitForArrival()
                }
            )
        )
        let req = LabsArenaRunRequest(
            campaignID: .loraDoraBTX,
            boardKind: .nim,
            candidateModelID: "org/arena-model",
            baselineModelID: "first-legal",
            positionIDs: ["p1"],
            limits: LabsArenaLimits(maxPlies: 4, moveTimeMs: 250)
        )
        let board = try await host.runLocalArena(request: req, principalID: "principal-a")
        #expect(board.unresolvedCount == 1)
        #expect(board.positions[0].reason == "move_time_limit")
        #expect(await orch.generateCancelled)
    }

    @Test("H1: Series deadline cancels suspended generation, throws arena_deadline_exceeded, and records no receipt")
    func cooperativeSeriesDeadlineCancelsAndRejects() async throws {
        let orch = ScriptedMoveOrchestrator()
        let gate = ArenaSignalGate()
        await orch.configure(loaded: true, replies: ["h1:0"])
        await orch.setSuspendOnGenerate(gate)
        let clock = ScriptedArenaClock()
        let host = LiveLabsCampaignHost(
            orchestrator: orch,
            masterPrincipalID: "principal-a",
            arenaNow: { clock.now() },
            modelArenaEvaluator: LiveLabsModelArenaEvaluator.make(
                orchestrator: orch,
                arenaNow: { clock.now() },
                sleepUntil: { _ in
                    await gate.waitForArrival()
                    clock.expire()
                }
            )
        )
        let req = LabsArenaRunRequest(
            campaignID: .loraDoraBTX,
            boardKind: .nim,
            candidateModelID: "org/arena-model",
            baselineModelID: "first-legal",
            positionIDs: ["p1"],
            limits: LabsArenaLimits(maxPlies: 1, moveTimeMs: 250)
        )
        await #expect(throws: LabsCampaignError.invalidRequest("arena_deadline_exceeded")) {
            _ = try await host.runLocalArena(request: req, principalID: "principal-a")
        }
        #expect(await orch.generateCancelled)
    }
}

extension LiveLabsModelArenaTests {
    @Test("M1 & M2: maxPlies=2 still queries candidate and distinct boards sharing move suffix yield distinct prompts")
    func maxPliesTwoQueriesCandidateAndFullBoardPrompt() async throws {
        let orch = ScriptedMoveOrchestrator()
        let nimLegal = LabsBoardSession(sessionID: "n", kind: .nim).legalMoves()
        await orch.configure(loaded: true, replies: [try #require(nimLegal.first?.notation)])
        let host = LiveLabsCampaignHost(
            orchestrator: orch,
            masterPrincipalID: "principal-a",
            modelArenaEvaluator: LiveLabsModelArenaEvaluator.make(orchestrator: orch)
        )
        let req = LabsArenaRunRequest(
            campaignID: .loraDoraBTX,
            boardKind: .nim,
            candidateModelID: "org/arena-model",
            baselineModelID: "first-legal",
            positionIDs: ["p1"],
            limits: LabsArenaLimits(maxPlies: 2, moveTimeMs: 500)
        )
        _ = try await host.runLocalArena(request: req, principalID: "principal-a")
        #expect(await orch.seenPrompts.count >= 1)

        let snapA = LabsBoardSnapshot(kind: .chess, sideToMove: .first, pieces: [
            LabsBoardPiece(row: 7, col: 4, side: .first, piece: "K"),
            LabsBoardPiece(row: 0, col: 4, side: .second, piece: "K"),
            LabsBoardPiece(row: 6, col: 0, side: .first, piece: "P"),
        ], ply: 20)
        let snapB = LabsBoardSnapshot(kind: .chess, sideToMove: .first, pieces: [
            LabsBoardPiece(row: 7, col: 4, side: .first, piece: "K"),
            LabsBoardPiece(row: 0, col: 4, side: .second, piece: "K"),
            LabsBoardPiece(row: 5, col: 7, side: .first, piece: "Q"),
        ], ply: 20)
        let sessA = LabsBoardSession(sessionID: "a", initial: snapA)
        let sessB = LabsBoardSession(sessionID: "b", initial: snapB)
        let pA = LabsModelArenaPrompt.makeRequest(session: sessA, legalMoves: sessA.legalMoves()).prompt
        let pB = LabsModelArenaPrompt.makeRequest(session: sessB, legalMoves: sessB.legalMoves()).prompt
        #expect(pA != pB)
        #expect(pA.contains("P@a2") && pB.contains("Q@h3"))
    }

    @Test("H1 & M1 residuals: host series deadline survives preflight delay and maxPlies=1 calls candidate for every position")
    func hostDeadlineSurvivesPreflightAndOnePlyCallsAllPositions() async throws {
        let base = ContinuousClock.now
        let calls = Mutex<Int>(0)
        let capturedDeadline = Mutex<ContinuousClock.Instant?>(nil)
        let preflightClock: @Sendable () -> ContinuousClock.Instant = {
            let n = calls.withLock { s -> Int in s += 1; return s }
            return n == 1 ? base : base + .milliseconds(200)
        }
        let orch = ScriptedMoveOrchestrator()
        let firstNim = try #require(LabsBoardSession(sessionID: "n1", kind: .nim).legalMoves().first?.notation)
        await orch.configure(loaded: true, replies: [firstNim])
        let timerGate = ArenaSignalGate()
        let host = LiveLabsCampaignHost(
            orchestrator: orch,
            masterPrincipalID: "principal-a",
            arenaNow: preflightClock,
            modelArenaEvaluator: LiveLabsModelArenaEvaluator.make(
                orchestrator: orch,
                arenaNow: preflightClock,
                sleepUntil: { deadline in
                    capturedDeadline.withLock { $0 = deadline }
                    try await withTaskCancellationHandler {
                        try await timerGate.waitForCancel()
                    } onCancel: {
                        Task { await timerGate.cancelWaiter() }
                    }
                }
            )
        )
        let onePlyReq = LabsArenaRunRequest(
            campaignID: .loraDoraBTX,
            boardKind: .nim,
            candidateModelID: "org/arena-model",
            baselineModelID: "first-legal",
            positionIDs: ["p1"],
            limits: LabsArenaLimits(maxPlies: 1, moveTimeMs: 250)
        )
        _ = try await host.runLocalArena(request: onePlyReq, principalID: "principal-a")
        let seenDeadline = try #require(capturedDeadline.withLock { $0 })
        #expect(seenDeadline == base + .milliseconds(250))

        let twoPosOrch = ScriptedMoveOrchestrator()
        await twoPosOrch.configure(loaded: true, replies: [firstNim, firstNim])
        let twoPosHost = LiveLabsCampaignHost(
            orchestrator: twoPosOrch,
            masterPrincipalID: "principal-a",
            modelArenaEvaluator: LiveLabsModelArenaEvaluator.make(orchestrator: twoPosOrch)
        )
        let twoPosReq = LabsArenaRunRequest(
            campaignID: .loraDoraBTX,
            boardKind: .nim,
            candidateModelID: "org/arena-model",
            baselineModelID: "first-legal",
            positionIDs: ["p1", "p2"],
            limits: LabsArenaLimits(maxPlies: 1, moveTimeMs: 500)
        )
        _ = try await twoPosHost.runLocalArena(request: twoPosReq, principalID: "principal-a")
        #expect(await twoPosOrch.seenPrompts.count == 2)
    }
}
