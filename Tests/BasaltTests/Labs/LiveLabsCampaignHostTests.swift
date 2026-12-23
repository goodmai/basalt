@testable import BasaltCLI
@testable import BasaltCore
import BasaltEnvs
@testable import BasaltServer
import Foundation
import Synchronization
import Testing

private final class StepArenaClock: Sendable {
    private let base: ContinuousClock.Instant
    private let jumpAfterCalls: Int
    private let jumpDuration: Duration
    private let calls = Atomic<Int>(0)

    init(jumpAfterCalls: Int, jumpDuration: Duration) {
        self.base = ContinuousClock.now
        self.jumpAfterCalls = jumpAfterCalls
        self.jumpDuration = jumpDuration
    }

    func now() -> ContinuousClock.Instant {
        let count = calls.add(1, ordering: .relaxed).newValue
        return count > jumpAfterCalls ? base + jumpDuration : base
    }
}

private final class IncrementingArenaClock: Sendable {
    private let base: ContinuousClock.Instant
    private let stepMs: Int64
    private let calls = Atomic<Int64>(0)

    init(stepMs: Int64) {
        self.base = ContinuousClock.now
        self.stepMs = stepMs
    }

    func now() -> ContinuousClock.Instant {
        let count = calls.add(1, ordering: .relaxed).newValue
        return base + .milliseconds(stepMs * max(count - 1, 0))
    }
}

@Suite("LiveLabsCampaignHost native BasaltEnvs solver, arena & receipts (#1677)")
struct LiveLabsCampaignHostTests {
    @Test("trackAvailability keeps Grandmaster's Forge always available and gates model-backed tracks")
    func trackAvailabilityLoadedVsUnloaded() async throws {
        let engine = MockInferenceEngine()
        let orchestrator = ModelOrchestratorActor(engine: engine)
        let host = LiveLabsCampaignHost(orchestrator: orchestrator, masterPrincipalID: "principal-a")

        let unloaded = await host.trackAvailability(principalID: "principal-a")
        let unloadedByTrack = Dictionary(uniqueKeysWithValues: unloaded.map { ($0.trackID, $0) })
        #expect(unloadedByTrack[.grandmastersForge]?.available == true)
        #expect(unloadedByTrack[.grandmastersForge]?.unavailableReason == nil)
        #expect(unloadedByTrack[.loraDoraBTX]?.available == false)
        #expect(unloadedByTrack[.loraDoraBTX]?.unavailableReason == "model_not_loaded")
        #expect(unloadedByTrack[.compressionAlchemy]?.available == false)
        #expect(unloadedByTrack[.surgeonAndShield]?.available == false)
        #expect(await host.activeModelID() == "local")

        try await orchestrator.loadModel(path: "org/chess-lora")
        await orchestrator.setModelId("org/chess-lora")
        let loaded = await host.trackAvailability(principalID: "principal-a")
        let loadedByTrack = Dictionary(uniqueKeysWithValues: loaded.map { ($0.trackID, $0) })
        #expect(loadedByTrack[.grandmastersForge]?.available == true)
        #expect(loadedByTrack[.grandmastersForge]?.unavailableReason == nil)
        #expect(loadedByTrack[.loraDoraBTX]?.available == false)
        #expect(loadedByTrack[.loraDoraBTX]?.unavailableReason == "model_track_host_not_wired")
        #expect(loadedByTrack[.compressionAlchemy]?.available == false)
        #expect(loadedByTrack[.compressionAlchemy]?.unavailableReason == "model_track_host_not_wired")
        #expect(loadedByTrack[.surgeonAndShield]?.available == false)
        #expect(loadedByTrack[.surgeonAndShield]?.unavailableReason == "model_track_host_not_wired")
        #expect(await host.activeModelID() == "org/chess-lora")
    }

    @Test("activeModelID sanitizes local paths and bumps modelGeneration monotonically across A to B to A")
    func modelIdentityAndGenerationMonotonic() async throws {
        let engine = MockInferenceEngine()
        let orchestrator = ModelOrchestratorActor(engine: engine)
        let host = LiveLabsCampaignHost(orchestrator: orchestrator, masterPrincipalID: "principal-a")

        try await orchestrator.loadModel(path: "/Users/alice/models/model-A")
        let id1 = await host.activeModelID()
        let gen1 = await host.activeModelGeneration()

        try await orchestrator.loadModel(path: "/Users/alice/models/model-B")
        let id2 = await host.activeModelID()
        let gen2 = await host.activeModelGeneration()

        try await orchestrator.loadModel(path: "/Users/alice/models/model-A")
        let id3 = await host.activeModelID()
        let gen3 = await host.activeModelGeneration()

        #expect(id1 == "model-A")
        #expect(id2 == "model-B")
        #expect(id3 == "model-A")
        #expect(gen1 < gen2)
        #expect(gen2 < gen3)
        #expect(await host.latestRoutingFeed(principalID: "principal-a") == nil)
    }

    @Test("computeSolverReply returns legal moves and prefers captures in chess and draughts")
    func solverReplyChessAndDraughts() async throws {
        let host = LiveLabsCampaignHost(
            orchestrator: ModelOrchestratorActor(engine: MockInferenceEngine()),
            masterPrincipalID: "principal-a"
        )

        var chess = LabsBoardSession(sessionID: "chess-1", kind: .chess)
        try chess.applyMove(LabsBoardMove(from: LabsBoardCoord(row: 6, col: 4), to: LabsBoardCoord(row: 4, col: 4)))
        try chess.applyMove(LabsBoardMove(from: LabsBoardCoord(row: 1, col: 3), to: LabsBoardCoord(row: 3, col: 3)))
        let chessReply = try #require(await host.computeSolverReply(session: chess))
        #expect(chessReply.expectedRevision == chess.revision)
        #expect(chess.legalMoves().contains(chessReply.move))
        #expect(chessReply.move.from == LabsBoardCoord(row: 4, col: 4))
        #expect(chessReply.move.to == LabsBoardCoord(row: 3, col: 3))

        var draughts = LabsBoardSession(sessionID: "draughts-1", kind: .draughts)
        let firstWhite = try #require(draughts.legalMoves().first)
        try draughts.applyMove(firstWhite)
        let draughtsReply = try #require(await host.computeSolverReply(session: draughts))
        #expect(draughtsReply.expectedRevision == draughts.revision)
        #expect(draughts.legalMoves().contains(draughtsReply.move))
    }

    @Test("computeSolverReply selects exact Nim-sum winning move and center/corner preferences for other boards")
    func solverReplyNimConnect4OthelloHex() async throws {
        let host = LiveLabsCampaignHost(
            orchestrator: ModelOrchestratorActor(engine: MockInferenceEngine()),
            masterPrincipalID: "principal-a"
        )

        var nim = LabsBoardSession(sessionID: "nim-1", kind: .nim)
        try nim.applyMove(LabsBoardMove(from: nil, to: LabsBoardCoord(row: 3, col: 6)))
        let nimReply = try #require(await host.computeSolverReply(session: nim))
        #expect(nimReply.expectedRevision == nim.revision)
        try nim.applyMove(nimReply.move, expectedRevision: nimReply.expectedRevision)
        var heaps = [0, 0, 0, 0]
        for piece in nim.current.pieces { heaps[piece.row] += 1 }
        #expect(heaps.reduce(0, ^) == 0)

        let connect4 = LabsBoardSession(sessionID: "c4-1", kind: .connect4)
        let c4Reply = try #require(await host.computeSolverReply(session: connect4))
        #expect(c4Reply.move.to.col == 3)

        let hex = LabsBoardSession(sessionID: "hex-1", kind: .hex)
        let hexReply = try #require(await host.computeSolverReply(session: hex))
        #expect(hexReply.move.to == LabsBoardCoord(row: 3, col: 3))

        let othello = LabsBoardSession(sessionID: "oth-1", kind: .othello)
        let othReply = try #require(await host.computeSolverReply(session: othello))
        #expect(othello.legalMoves().contains(othReply.move))
    }

    @Test("runLocalArena produces valid matched scoreboard for explicit heuristic IDs and rejects invalid parameters")
    func runLocalArenaValidatesAndScores() async throws {
        let engine = MockInferenceEngine()
        let orchestrator = ModelOrchestratorActor(engine: engine)
        try await orchestrator.loadModel(path: "org/chess-lora")
        let host = LiveLabsCampaignHost(orchestrator: orchestrator, masterPrincipalID: "principal-a")

        let req = LabsArenaRunRequest(
            campaignID: .loraDoraBTX,
            boardKind: .nim,
            candidateModelID: "heuristic-solver",
            baselineModelID: "heuristic-baseline",
            positionIDs: ["p1", "p2", "p3", "p4"],
            limits: LabsArenaLimits(maxPlies: 20, moveTimeMs: 250)
        )
        let board = try await host.runLocalArena(request: req, principalID: "principal-a")
        #expect(board.matches(request: req))
        #expect(board.counts.isValid)
        #expect(board.wins + board.draws + board.losses + board.unresolvedCount == 4)
        #expect(board.resolvedCount == 4)
        #expect(board.aborted == false)

        let firstLegalReq = LabsArenaRunRequest(
            campaignID: .loraDoraBTX,
            boardKind: .nim,
            candidateModelID: "heuristic-solver",
            baselineModelID: "first-legal",
            positionIDs: ["p1"],
            limits: LabsArenaLimits(maxPlies: 20, moveTimeMs: Int.max)
        )
        let firstLegalBoard = try await host.runLocalArena(request: firstLegalReq, principalID: "principal-a")
        #expect(firstLegalBoard.matches(request: firstLegalReq))
        #expect(firstLegalBoard.resolvedCount == 1)

        let badDup = LabsArenaRunRequest(
            campaignID: .loraDoraBTX,
            boardKind: .nim,
            candidateModelID: "heuristic-solver",
            baselineModelID: "heuristic-baseline",
            positionIDs: ["p1", "p1"]
        )
        await #expect(throws: LabsCampaignError.invalidRequest("invalid_position_ids")) {
            _ = try await host.runLocalArena(request: badDup, principalID: "principal-a")
        }
        await #expect(throws: LabsCampaignError.invalidRequest("empty_principal_id")) {
            _ = try await host.runLocalArena(request: req, principalID: "   ")
        }
    }
}

extension LiveLabsCampaignHostTests {
    @Test("Heuristic arena returns a scoreboard but never issues model arena receipts (#1703 H5)")
    func verifyArenaReceiptIsolation() async throws {
        let engine = MockInferenceEngine()
        let orchestrator = ModelOrchestratorActor(engine: engine)
        try await orchestrator.loadModel(path: "org/chess-lora")
        let host = LiveLabsCampaignHost(orchestrator: orchestrator, masterPrincipalID: "principal-a")

        let req = LabsArenaRunRequest(
            campaignID: .loraDoraBTX,
            boardKind: .nim,
            candidateModelID: "heuristic-solver",
            baselineModelID: "heuristic-baseline",
            positionIDs: ["p1", "p2"]
        )
        let board = try await host.runLocalArena(request: req, principalID: "principal-a")
        #expect(board.resolvedCount == 2)
        let stepReq = LabsStepRecordRequest(
            campaignID: .loraDoraBTX,
            stepID: "ldb-btx-arena",
            receiptKind: .arenaRun,
            receiptID: board.runID
        )
        let modelID = await host.activeModelID()
        await #expect(throws: LabsCampaignError.receiptRejected(.mismatched)) {
            _ = try await host.verifyTerminalReceipt(request: stepReq, principalID: "principal-a", modelID: modelID)
        }
        await #expect(throws: LabsCampaignError.receiptRejected(.mismatched)) {
            _ = try await host.verifyTerminalReceipt(request: stepReq, principalID: "principal-b", modelID: modelID)
        }
        await #expect(throws: LabsCampaignError.receiptRejected(.mismatched)) {
            _ = try await host.verifyTerminalReceipt(request: stepReq, principalID: "principal-a", modelID: "org/other")
        }
        let forged = LabsStepRecordRequest(campaignID: .loraDoraBTX, stepID: "ldb-btx-arena", receiptKind: .arenaRun, receiptID: "forged-id")
        await #expect(throws: LabsCampaignError.receiptRejected(.mismatched)) {
            _ = try await host.verifyTerminalReceipt(request: forged, principalID: "principal-a", modelID: modelID)
        }
    }

    @Test("verifyTerminalReceipt validates terminal board receipts, rejects non-terminal/cross-principal/unbound, and fails closed on unsupported kinds")
    func verifyBoardAndUnsupportedReceipts() async throws {
        let orchestrator = ModelOrchestratorActor(engine: MockInferenceEngine())
        let boundHost = LiveLabsCampaignHost(orchestrator: orchestrator, masterPrincipalID: "principal-a")

        let mated = LabsBoardSnapshot(
            kind: .chess,
            sideToMove: .first,
            pieces: [
                LabsBoardPiece(row: 7, col: 7, side: .first, piece: "K"),
                LabsBoardPiece(row: 6, col: 6, side: .second, piece: "Q"),
                LabsBoardPiece(row: 5, col: 5, side: .second, piece: "K"),
            ],
            ply: 10
        )
        let terminalChess = LabsBoardSession(sessionID: "chess-mate", initial: mated)
        #expect(terminalChess.current.outcome == .secondWon)
        #expect(try await boundHost.computeSolverReply(session: terminalChess) == nil)

        let modelID = await boundHost.activeModelID()
        let generation = await boundHost.activeModelGeneration()
        let stepReq = LabsStepRecordRequest(
            campaignID: .grandmastersForge,
            stepID: "gf-chess-solver",
            receiptKind: .boardSession,
            receiptID: "chess-mate"
        )
        let evidence = try await boundHost.verifyTerminalReceipt(request: stepReq, principalID: "principal-a", modelID: modelID)
        let spec = try #require(LabsCampaignTrackCatalog.step(id: "gf-chess-solver"))
        #expect(evidence.validate(spec: spec, request: stepReq, principalID: "principal-a", modelID: modelID, modelGeneration: generation) == .succeeded)

        await #expect(throws: LabsCampaignError.receiptRejected(.mismatched)) {
            _ = try await boundHost.verifyTerminalReceipt(request: stepReq, principalID: "principal-b", modelID: modelID)
        }
        let wrongKind = LabsStepRecordRequest(
            campaignID: .grandmastersForge,
            stepID: "gf-draughts-solver",
            receiptKind: .boardSession,
            receiptID: "chess-mate"
        )
        await #expect(throws: LabsCampaignError.receiptRejected(.mismatched)) {
            _ = try await boundHost.verifyTerminalReceipt(request: wrongKind, principalID: "principal-a", modelID: modelID)
        }

        let ongoing = LabsBoardSession(sessionID: "chess-ongoing", kind: .chess)
        #expect(try await boundHost.computeSolverReply(session: ongoing) != nil)
        let ongoingReq = LabsStepRecordRequest(
            campaignID: .grandmastersForge,
            stepID: "gf-chess-solver",
            receiptKind: .boardSession,
            receiptID: "chess-ongoing"
        )
        await #expect(throws: LabsCampaignError.receiptRejected(.failed)) {
            _ = try await boundHost.verifyTerminalReceipt(request: ongoingReq, principalID: "principal-a", modelID: modelID)
        }

        let unboundHost = LiveLabsCampaignHost(orchestrator: orchestrator)
        #expect(try await unboundHost.computeSolverReply(session: terminalChess) == nil)
        await #expect(throws: LabsCampaignError.receiptRejected(.mismatched)) {
            _ = try await unboundHost.verifyTerminalReceipt(request: stepReq, principalID: "principal-a", modelID: modelID)
        }

        let trainingReq = LabsStepRecordRequest(
            campaignID: .loraDoraBTX,
            stepID: "ldb-train-adapter",
            receiptKind: .trainingJob,
            receiptID: "job-1"
        )
        await #expect(throws: LabsCampaignError.receiptRejected(.mismatched)) {
            _ = try await boundHost.verifyTerminalReceipt(request: trainingReq, principalID: "principal-a", modelID: modelID)
        }
    }
}

extension LiveLabsCampaignHostTests {
    @Test("runLocalArena rejects non-heuristic model identifiers and records zero receipts")
    func runLocalArenaRejectsSpoofedModelIDs() async throws {
        let orchestrator = ModelOrchestratorActor(engine: MockInferenceEngine())
        try await orchestrator.loadModel(path: "org/chess-lora")
        let host = LiveLabsCampaignHost(orchestrator: orchestrator, masterPrincipalID: "principal-a")

        let cases: [(String, String)] = [
            ("org/chess-lora", "org/base"),
            ("heuristic-solver", "org/base"),
            ("org/chess-lora", "first-legal"),
            ("heuristic-solver ", "heuristic-baseline"),
        ]
        for (candidate, baseline) in cases {
            let req = LabsArenaRunRequest(
                campaignID: .loraDoraBTX,
                boardKind: .nim,
                candidateModelID: candidate,
                baselineModelID: baseline,
                positionIDs: ["p1"]
            )
            await #expect(throws: LabsCampaignError.hostUnavailable("model_arena_not_wired")) {
                _ = try await host.runLocalArena(request: req, principalID: "principal-a")
            }
        }
    }

    @Test("runLocalArena stops cleanly on task cancellation")
    func runLocalArenaCancelledRecordsNoReceipt() async throws {
        let orchestrator = ModelOrchestratorActor(engine: MockInferenceEngine())
        try await orchestrator.loadModel(path: "org/chess-lora")
        let host = LiveLabsCampaignHost(orchestrator: orchestrator, masterPrincipalID: "principal-a")
        let req = LabsArenaRunRequest(
            campaignID: .loraDoraBTX,
            boardKind: .nim,
            candidateModelID: "heuristic-solver",
            baselineModelID: "first-legal",
            positionIDs: ["p1", "p2", "p3", "p4"],
            limits: LabsArenaLimits(maxPlies: 20, moveTimeMs: 250)
        )

        let task = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            return try await host.runLocalArena(request: req, principalID: "principal-a")
        }
        let result = await task.result
        switch result {
        case .success:
            Issue.record("expected cancelled arena run to throw")
        case .failure(let error):
            #expect(error as? LabsCampaignError == .receiptRejected(.cancelled))
        }
    }

    @Test("runLocalArena enforces series and per-move deadlines independently")
    func runLocalArenaEnforcesSeriesAndPerMoveDeadlines() async throws {
        let orchestrator = ModelOrchestratorActor(engine: MockInferenceEngine())
        try await orchestrator.loadModel(path: "org/chess-lora")
        let req = LabsArenaRunRequest(
            campaignID: .loraDoraBTX,
            boardKind: .chess,
            candidateModelID: "heuristic-solver",
            baselineModelID: "heuristic-baseline",
            positionIDs: ["p1", "p2"],
            limits: LabsArenaLimits(maxPlies: 20, moveTimeMs: 100)
        )

        let immediateClock = StepArenaClock(jumpAfterCalls: 1, jumpDuration: .seconds(40))
        let immediateHost = LiveLabsCampaignHost(
            orchestrator: orchestrator,
            masterPrincipalID: "principal-a",
            arenaNow: { immediateClock.now() }
        )
        await #expect(throws: LabsCampaignError.invalidRequest("arena_deadline_exceeded")) {
            _ = try await immediateHost.runLocalArena(request: req, principalID: "principal-a")
        }

        let perMoveClock = StepArenaClock(jumpAfterCalls: 5, jumpDuration: .milliseconds(150))
        let perMoveHost = LiveLabsCampaignHost(
            orchestrator: orchestrator,
            masterPrincipalID: "principal-a",
            arenaNow: { perMoveClock.now() }
        )
        await #expect(throws: LabsCampaignError.invalidRequest("arena_deadline_exceeded")) {
            _ = try await perMoveHost.runLocalArena(request: req, principalID: "principal-a")
        }
    }

    @Test("runLocalArena checks post-run deadline and allows multi-move series within overall limit")
    func runLocalArenaChecksPostRunDeadlineAndAllowsMultiMoveSeries() async throws {
        let orchestrator = ModelOrchestratorActor(engine: MockInferenceEngine())
        try await orchestrator.loadModel(path: "org/chess-lora")

        let lastMoveReq = LabsArenaRunRequest(
            campaignID: .loraDoraBTX,
            boardKind: .nim,
            candidateModelID: "heuristic-solver",
            baselineModelID: "heuristic-baseline",
            positionIDs: ["p1"],
            limits: LabsArenaLimits(maxPlies: 2, moveTimeMs: 100)
        )
        let lastMoveClock = StepArenaClock(jumpAfterCalls: 6, jumpDuration: .seconds(40))
        let lastMoveHost = LiveLabsCampaignHost(
            orchestrator: orchestrator,
            masterPrincipalID: "principal-a",
            arenaNow: { lastMoveClock.now() }
        )
        await #expect(throws: LabsCampaignError.invalidRequest("arena_deadline_exceeded")) {
            _ = try await lastMoveHost.runLocalArena(request: lastMoveReq, principalID: "principal-a")
        }

        let seriesReq = LabsArenaRunRequest(
            campaignID: .loraDoraBTX,
            boardKind: .nim,
            candidateModelID: "heuristic-solver",
            baselineModelID: "heuristic-baseline",
            positionIDs: ["p1", "p2"],
            limits: LabsArenaLimits(maxPlies: 2, moveTimeMs: 100)
        )
        let pacingClock = IncrementingArenaClock(stepMs: 25)
        let pacingHost = LiveLabsCampaignHost(
            orchestrator: orchestrator,
            masterPrincipalID: "principal-a",
            arenaNow: { pacingClock.now() }
        )
        let pacedBoard = try await pacingHost.runLocalArena(request: seriesReq, principalID: "principal-a")
        #expect(pacedBoard.positions.count == 2)
    }
}
