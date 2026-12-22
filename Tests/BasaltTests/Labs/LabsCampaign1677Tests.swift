@testable import BasaltApp
@testable import BasaltAppCore
@testable import BasaltCore
import BasaltEnvs
@testable import BasaltServer
import Foundation
import HTTPTypes
import Hummingbird
import HummingbirdTesting
import NIOCore
import Testing

private actor AsyncGate {
    private var arrived: CheckedContinuation<Void, Never>?
    private var release: CheckedContinuation<Void, Never>?
    private var isArrived = false
    private var isReleased = false

    func waitForArrival() async {
        if isArrived { return }
        await withCheckedContinuation { arrived = $0 }
    }

    func enterAndWaitForRelease() async {
        isArrived = true
        arrived?.resume()
        arrived = nil
        if isReleased { return }
        await withCheckedContinuation { release = $0 }
    }

    func open() {
        isReleased = true
        release?.resume()
        release = nil
    }
}

private actor MockLabsCampaignHost: LabsCampaignHost {
    var modelID = "org/chess-lora"
    var modelGeneration: UInt64 = 1
    var evidenceByReceiptID: [String: LabsVerifiedServerEvidence] = [:]
    var solverReplyProvider: (@Sendable (LabsBoardSession) async throws(LabsCampaignError) -> (expectedRevision: UInt64, move: LabsBoardMove)?)?
    var verifyHook: (@Sendable (LabsStepRecordRequest, String, String) async -> Void)?
    var arenaProvider: (@Sendable (LabsArenaRunRequest, String) async -> LabsArenaScoreboard)?
    var routingFeedByPrincipal: [String: TokenRoutingRibbonFeed] = [:]
    var availability: [LabsCampaignTrackAvailability] = LabsCampaignTrackID.allCases.map {
        LabsCampaignTrackAvailability(trackID: $0, available: true)
    }

    func setEvidence(_ evidence: LabsVerifiedServerEvidence) { evidenceByReceiptID[evidence.receiptID] = evidence }
    func setModel(id: String, generation: UInt64) { (modelID, modelGeneration) = (id, generation) }
    func setRoutingFeed(_ feed: TokenRoutingRibbonFeed?, for principalID: String) { routingFeedByPrincipal[principalID] = feed }
    func setSolverReply(_ provider: (@Sendable (LabsBoardSession) async throws(LabsCampaignError) -> (expectedRevision: UInt64, move: LabsBoardMove)?)?) { solverReplyProvider = provider }
    func setVerifyHook(_ hook: (@Sendable (LabsStepRecordRequest, String, String) async -> Void)?) { verifyHook = hook }
    func setArenaProvider(_ provider: (@Sendable (LabsArenaRunRequest, String) async -> LabsArenaScoreboard)?) { arenaProvider = provider }

    func trackAvailability(principalID: String) async -> [LabsCampaignTrackAvailability] { availability }
    func activeModelID() async -> String { modelID }
    func activeModelGeneration() async -> UInt64 { modelGeneration }

    func verifyTerminalReceipt(
        request: LabsStepRecordRequest, principalID: String, modelID: String
    ) async throws(LabsCampaignError) -> LabsVerifiedServerEvidence {
        await verifyHook?(request, principalID, modelID)
        guard let found = evidenceByReceiptID[request.receiptID] else { throw .receiptRejected(.mismatched) }
        return found
    }

    func computeSolverReply(session: LabsBoardSession) async throws(LabsCampaignError) -> (expectedRevision: UInt64, move: LabsBoardMove)? {
        try await solverReplyProvider?(session)
    }

    func runLocalArena(request: LabsArenaRunRequest, principalID: String) async throws(LabsCampaignError) -> LabsArenaScoreboard {
        if let provider = arenaProvider { return await provider(request, principalID) }
        return LabsArenaScoreboard(
            runID: "arena-default", boardKind: request.boardKind,
            candidateModelID: request.candidateModelID, baselineModelID: request.baselineModelID,
            positions: [
                LabsArenaPositionOutcome(positionID: "p1", result: .win, plies: 24),
                LabsArenaPositionOutcome(positionID: "p2", result: .draw, reason: "insufficient_material", plies: 40),
                LabsArenaPositionOutcome(positionID: "p3", result: .loss, plies: 32),
                LabsArenaPositionOutcome(positionID: "p4", result: .unresolved, reason: "move_time_limit", plies: 80),
            ]
        )
    }

    func latestRoutingFeed(principalID: String) async -> TokenRoutingRibbonFeed? { routingFeedByPrincipal[principalID] }
}

private enum LabsTestFixtures {
    static func makeFeed(
        principalID: String = "pA",
        sessionID: String, intervalID: UInt64, modelID: String, generation: UInt64
    ) throws -> TokenRoutingRibbonFeed {
        let json = """
        {"principalID":"\(principalID)","sessionID":"\(sessionID)","intervalID":\(intervalID),"modelID":"\(modelID)","modelGeneration":\(generation),"intervalMs":250,"available":true,"unavailableReason":null,"droppedOverflowCount":0,"samples":[{"sessionID":"\(sessionID)","intervalID":\(intervalID),"modelGeneration":\(generation),"step":1,"layer":2,"activeExpertIDs":[0,3],"expertLoadBuckets":[0.6,0.4],"counterAvailability":{"routed":true},"timestampMs":1700000001}]}
        """
        return try JSONDecoder().decode(TokenRoutingRibbonFeed.self, from: Data(json.utf8))
    }

    static func principalID(for key: String) -> String {
        CanonicalManifestDigest.sha256Hex(of: Data(key.utf8))
    }

    static func makeRouter(
        state: LabsCampaignStateActor,
        masterKey: String?,
        guestKey: String? = nil,
        telemetryKey: String? = nil,
        serverSessionID: String = "srv-session-1",
        isAccountActive: @escaping @Sendable (String) async -> Bool = { _ in true }
    ) -> Router<BasicRequestContext> {
        let router = Router(context: BasicRequestContext.self)
        router.add(middleware: RequestGuardMiddleware(bindHost: "127.0.0.1", bindPort: 8080))
        if let masterKey, !masterKey.isEmpty {
            let vks = guestKey.map { [VirtualKey(key: $0, id: "guest")] } ?? []
            router.add(middleware: APIKeyAuthenticator(apiKey: masterKey, virtualKeys: vks, telemetryKey: telemetryKey))
        }
        let admin = router.group("/admin")
        admin.add(middleware: WebAdminGuardMiddleware(bindPort: 8080))
        let resolver: (@Sendable (Request) -> String?)? = masterKey.flatMap { key in
            guard !key.isEmpty else { return nil }
            let expected = principalID(for: key)
            return { _ in expected }
        }
        LabsCampaignsController(
            state: state, configuredMasterKey: masterKey,
            serverSessionID: serverSessionID, isAccountActive: isAccountActive,
            principalIDResolver: resolver
        ).add(to: admin.group("/api"))
        return router
    }
}

@Suite("Labs Campaigns Boards, Replay & Journal (#1677)")
struct LabsBoard1677Tests {
    @Test("All six board kinds initialize with legal moves and valid dimensions")
    func allSixBoardKindsInitialize() {
        #expect(LabsBoardKind.allCases == [.chess, .draughts, .hex, .othello, .nim, .connect4])
        for kind in LabsBoardKind.allCases {
            let session = LabsBoardSession(sessionID: "s-\(kind.rawValue)", kind: kind)
            #expect(session.current.outcome == .ongoing)
            #expect(!session.legalMoves().isEmpty)
            #expect(session.history.count == 1)
            #expect(session.replayIndex == 0)
        }
    }

    @Test("Keyboard reducer handles arrows, WASD, Enter selection, illegal move, Escape and replay")
    func keyboardNavigationAndReplay() throws {
        var session = LabsBoardSession(sessionID: "kb-chess", kind: .chess)
        _ = try session.handleKey(.down)
        _ = try session.handleKey(.s)
        #expect(session.cursor == LabsBoardCoord(row: 6, col: 4))
        _ = try session.handleKey(.enter)
        #expect(session.selectedOrigin == LabsBoardCoord(row: 6, col: 4))
        _ = try session.handleKey(.up)
        _ = try session.handleKey(.w)
        let applied = try session.handleKey(.enter)
        #expect(applied?.notation == "e2e4")
        #expect(session.revision == 1)
        #expect(session.history.count == 2)
        _ = try session.handleKey(.stepBack)
        #expect(session.isReplaying && session.displayedSnapshot().ply == 0)
        _ = try session.handleKey(.escape)
        #expect(!session.isReplaying && session.displayedSnapshot().ply == 1)
        #expect(throws: LabsBoardError.illegalMove(reason: "illegal_chess_move")) {
            try session.applyMove(LabsBoardMove(from: LabsBoardCoord(row: 1, col: 0), to: LabsBoardCoord(row: 5, col: 0)))
        }
        #expect(session.revision == 1)
    }

    @Test("Forced stalemate in Chess and forced draws in Chess and Connect 4 are detected")
    func stalemateAndForcedDraws() throws {
        let stalemateBoard = LabsBoardSnapshot(kind: .chess, sideToMove: .second, pieces: [
            LabsBoardPiece(row: 0, col: 0, side: .second, piece: "K"),
            LabsBoardPiece(row: 2, col: 1, side: .first, piece: "Q"),
            LabsBoardPiece(row: 2, col: 2, side: .first, piece: "K"),
        ])
        let staleSession = LabsBoardSession(sessionID: "stale", initial: stalemateBoard)
        #expect(staleSession.current.outcome == .stalemate)
        #expect(staleSession.current.terminalReason == "stalemate")

        let bareKings = LabsBoardSnapshot(kind: .chess, sideToMove: .first, pieces: [
            LabsBoardPiece(row: 0, col: 0, side: .second, piece: "K"),
            LabsBoardPiece(row: 7, col: 7, side: .first, piece: "K"),
        ])
        #expect(LabsBoardSession(sessionID: "draw-k", initial: bareKings).current.outcome == .draw)

        let fiftyMove = LabsBoardSnapshot(kind: .chess, sideToMove: .first, pieces: [
            LabsBoardPiece(row: 0, col: 0, side: .second, piece: "K"),
            LabsBoardPiece(row: 7, col: 0, side: .first, piece: "R"),
            LabsBoardPiece(row: 7, col: 7, side: .first, piece: "K"),
        ], ply: 100, halfMoveClock: 100)
        #expect(LabsBoardSession(sessionID: "draw-50", initial: fiftyMove).current.outcome == .draw)

        var nim = LabsBoardSession(sessionID: "nim-win", initial: LabsBoardSnapshot(kind: .nim, sideToMove: .first, pieces: [
            LabsBoardPiece(row: 0, col: 0, side: .first, piece: "S"),
        ]))
        _ = try nim.applyMove(LabsBoardMove(to: LabsBoardCoord(row: 0, col: 0)))
        #expect(nim.current.outcome == .firstWon)
    }

    @Test("Hypothesis, run and takeaway journal validates non-empty fields and persists entries")
    func journalPersistence() throws {
        var session = LabsBoardSession(sessionID: "journal", kind: .draughts)
        #expect(throws: LabsBoardError.emptyJournalField("hypothesis")) {
            try session.recordJournalEntry(campaignID: "grandmastersForge", stepID: "gf-draughts-solver", hypothesis: "  ", runSummary: "ok", takeaway: "ok", timestampMs: 1)
        }
        let saved = try session.recordJournalEntry(
            campaignID: "grandmastersForge", stepID: "gf-draughts-solver",
            hypothesis: "Center control increases capture tempo", runSummary: "12-ply line verified", takeaway: "Tempo preserved", timestampMs: 42
        )
        #expect(session.journal == [saved])
        let updated = try session.recordJournalEntry(
            campaignID: "grandmastersForge", stepID: "gf-draughts-solver",
            hypothesis: "Revised hypothesis", runSummary: "14-ply line", takeaway: "Stronger endgame", timestampMs: 99
        )
        #expect(session.journal == [updated])
    }
}

@Suite("Labs Campaigns Server-Verified XP, Isolation & HTTP Matrix (#1677)")
struct LabsCampaign1677Tests {
    private let keyA = "master-key-alpha-1677"
    private let keyB = "master-key-beta-1677"
    private let guestKey = "vk-guest-1677"
    private let telemetryKey = "telemetry-key-1677"

    private func headers(_ key: String) -> HTTPFields {
        [.contentType: "application/json", .authorization: "Bearer " + key]
    }

    @Test("All four tracks exist and unavailable host marks every track explicitly unavailable")
    func tracksAndUnavailableHost() async {
        #expect(LabsCampaignTrackID.allCases == [.grandmastersForge, .loraDoraBTX, .compressionAlchemy, .surgeonAndShield])
        let actor = LabsCampaignStateActor(host: UnavailableLabsCampaignHost())
        let principal = LabsServerPrincipal(principalID: "p-unavail", serverSessionID: "s-1")
        let snap = await actor.snapshot(principal: principal)
        #expect(snap.trackAvailability.count == 4)
        #expect(snap.trackAvailability.allSatisfy { !$0.available && $0.unavailableReason == "labs_campaign_host_unavailable" })
        for spec in LabsCampaignTrackCatalog.allSteps {
            for prereq in spec.prerequisites {
                #expect(LabsCampaignTrackCatalog.step(id: prereq) != nil && prereq != spec.id)
            }
        }
    }

    @Test("Server-verified XP rejects cancelled, failed, mismatched, duplicate and tampered payloads")
    func serverVerifiedXPAndAntiTampering() async throws {
        let host = MockLabsCampaignHost()
        let actor = LabsCampaignStateActor(host: host)
        let pidA = LabsTestFixtures.principalID(for: keyA)
        let scopeChess = LabsEvidenceScope(principalID: pidA, campaignID: .grandmastersForge, stepID: "gf-chess-solver", modelID: "org/chess-lora", modelGeneration: 1, verifiedAtMs: 100)
        await host.setEvidence(.boardOutcome(VerifiedBoardOutcomeReceipt(boardSessionID: "b-ok", scope: scopeChess, boardKind: .chess, outcome: .firstWon, plyCount: 18)))
        let scopeTrain = LabsEvidenceScope(principalID: pidA, campaignID: .loraDoraBTX, stepID: "ldb-train-adapter", modelID: "org/chess-lora", modelGeneration: 1, verifiedAtMs: 200)
        await host.setEvidence(.training(VerifiedTrainingReceipt(jobID: "j-cancel", scope: scopeTrain, phase: .cancelled, artifactSHA256: "abc")))
        await host.setEvidence(.training(VerifiedTrainingReceipt(jobID: "j-ok", scope: scopeTrain, phase: .succeeded, artifactSHA256: "deadbeef", qualityMetricScore: 0.91)))

        let router = LabsTestFixtures.makeRouter(state: actor, masterKey: keyA)
        try await Application(router: router).test(.router) { client in
            let tampered = #"{"campaignID":"grandmastersForge","stepID":"gf-chess-solver","receiptKind":"boardSession","receiptID":"b-ok","passed":true,"xp":9999}"#
            try await client.execute(uri: "/admin/api/labs/campaigns/steps/record", method: .post, headers: headers(keyA), body: ByteBuffer(string: tampered)) { res in
                #expect(res.status == .badRequest)
                #expect(res.headers[.cacheControl] == "no-store")
            }

            let step1 = LabsStepRecordRequest(campaignID: .grandmastersForge, stepID: "gf-chess-solver", receiptKind: .boardSession, receiptID: "b-ok")
            let body1 = try ByteBuffer(bytes: JSONEncoder().encode(step1))
            let first: LabsStepRecordResponse = try await client.execute(uri: "/admin/api/labs/campaigns/steps/record", method: .post, headers: headers(keyA), body: body1) { res in
                #expect(res.status == .ok && res.headers[.cacheControl] == "no-store")
                return try JSONDecoder().decode(LabsStepRecordResponse.self, from: Data(buffer: res.body))
            }
            #expect(first.awardedXP == 100 && first.totalXP == 100 && !first.duplicateNoOp)

            let dup: LabsStepRecordResponse = try await client.execute(uri: "/admin/api/labs/campaigns/steps/record", method: .post, headers: headers(keyA), body: body1) { res in
                #expect(res.status == .ok && res.headers[.cacheControl] == "no-store")
                return try JSONDecoder().decode(LabsStepRecordResponse.self, from: Data(buffer: res.body))
            }
            #expect(dup.awardedXP == 0 && dup.totalXP == 100 && dup.duplicateNoOp)

            let cancelled = LabsStepRecordRequest(campaignID: .loraDoraBTX, stepID: "ldb-train-adapter", receiptKind: .trainingJob, receiptID: "j-cancel")
            try await client.execute(uri: "/admin/api/labs/campaigns/steps/record", method: .post, headers: headers(keyA), body: ByteBuffer(bytes: JSONEncoder().encode(cancelled))) { res in
                #expect(res.status == .unprocessableContent && res.headers[.cacheControl] == "no-store")
            }

            let trainOK = LabsStepRecordRequest(campaignID: .loraDoraBTX, stepID: "ldb-train-adapter", receiptKind: .trainingJob, receiptID: "j-ok")
            let trained: LabsStepRecordResponse = try await client.execute(uri: "/admin/api/labs/campaigns/steps/record", method: .post, headers: headers(keyA), body: ByteBuffer(bytes: JSONEncoder().encode(trainOK))) { res in
                #expect(res.status == .ok)
                return try JSONDecoder().decode(LabsStepRecordResponse.self, from: Data(buffer: res.body))
            }
            #expect(trained.awardedXP == 180 && trained.totalXP == 280)
        }
    }

    @Test("Two accounts stay strictly isolated across receipts, XP and board sessions")
    func twoAccountIsolation() async throws {
        let host = MockLabsCampaignHost()
        let actor = LabsCampaignStateActor(host: host)
        let pidA = LabsTestFixtures.principalID(for: keyA)
        let scopeA = LabsEvidenceScope(principalID: pidA, campaignID: .grandmastersForge, stepID: "gf-chess-solver", modelID: "org/chess-lora", modelGeneration: 1, verifiedAtMs: 100)
        await host.setEvidence(.boardOutcome(VerifiedBoardOutcomeReceipt(boardSessionID: "shared-board", scope: scopeA, boardKind: .chess, outcome: .firstWon, plyCount: 12)))

        let routerA = LabsTestFixtures.makeRouter(state: actor, masterKey: keyA, serverSessionID: "sess-a")
        let routerB = LabsTestFixtures.makeRouter(state: actor, masterKey: keyB, serverSessionID: "sess-b")

        let moveA = LabsBoardMoveRequest(sessionID: "shared-board", kind: .chess, move: LabsBoardMove(from: LabsBoardCoord(row: 6, col: 4), to: LabsBoardCoord(row: 4, col: 4)))
        try await Application(router: routerA).test(.router) { clientA in
            try await clientA.execute(uri: "/admin/api/labs/campaigns/board/move", method: .post, headers: headers(keyA), body: ByteBuffer(bytes: JSONEncoder().encode(moveA))) { res in
                #expect(res.status == .ok)
            }
        }

        try await Application(router: routerB).test(.router) { clientB in
            let stolenClaim = LabsStepRecordRequest(campaignID: .grandmastersForge, stepID: "gf-chess-solver", receiptKind: .boardSession, receiptID: "shared-board")
            try await clientB.execute(uri: "/admin/api/labs/campaigns/steps/record", method: .post, headers: headers(keyB), body: ByteBuffer(bytes: JSONEncoder().encode(stolenClaim))) { res in
                #expect(res.status == .unprocessableContent && res.headers[.cacheControl] == "no-store")
            }
            let moveB = LabsBoardMoveRequest(sessionID: "shared-board", kind: .chess, move: LabsBoardMove(from: LabsBoardCoord(row: 6, col: 3), to: LabsBoardCoord(row: 4, col: 3)))
            try await clientB.execute(uri: "/admin/api/labs/campaigns/board/move", method: .post, headers: headers(keyB), body: ByteBuffer(bytes: JSONEncoder().encode(moveB))) { res in
                #expect(res.status == .ok)
            }
            let snapB: LabsCampaignStateSnapshot = try await clientB.execute(uri: "/admin/api/labs/campaigns/state", method: .get, headers: headers(keyB)) { res in
                #expect(res.status == .ok)
                return try JSONDecoder().decode(LabsCampaignStateSnapshot.self, from: Data(buffer: res.body))
            }
            #expect(snapB.totalXP == 0 && snapB.activeBoard?.moves.map(\.notation) == ["d2d4"])
        }

        try await Application(router: routerA).test(.router) { clientA in
            let snapA: LabsCampaignStateSnapshot = try await clientA.execute(uri: "/admin/api/labs/campaigns/state", method: .get, headers: headers(keyA)) { res in
                try JSONDecoder().decode(LabsCampaignStateSnapshot.self, from: Data(buffer: res.body))
            }
            #expect(snapA.activeBoard?.moves.map(\.notation) == ["e2e4"] && snapA.activeBoard?.revision == 1)
        }
    }
}

extension LabsCampaign1677Tests {
    @Test("Arena keeps unresolved positions separate, rejects aborted XP and graduation targets #1672")
    func arenaUnresolvedStaleSolverAndGraduation() async throws {
        let host = MockLabsCampaignHost()
        let actor = LabsCampaignStateActor(host: host)
        let pidA = LabsTestFixtures.principalID(for: keyA)
        let principalA = LabsServerPrincipal(principalID: pidA, serverSessionID: "sess-a")

        await host.setSolverReply { _ in
            (expectedRevision: 999, move: LabsBoardMove(from: LabsBoardCoord(row: 1, col: 4), to: LabsBoardCoord(row: 3, col: 4)))
        }
        let moveRes = try await actor.applyBoardMove(
            LabsBoardMoveRequest(sessionID: "stale-solver", kind: .chess, move: LabsBoardMove(from: LabsBoardCoord(row: 6, col: 4), to: LabsBoardCoord(row: 4, col: 4)), requestSolverReply: true),
            principal: principalA
        )
        #expect(moveRes.staleSolverReplyDropped && moveRes.solverReply == nil && moveRes.session.revision == 1)

        let arena = try await actor.runArena(
            LabsArenaRunRequest(boardKind: .chess, candidateModelID: "org/chess-lora", baselineModelID: "org/base", positionIDs: ["p1", "p2", "p3", "p4"]),
            principal: principalA
        )
        #expect(arena.wins == 1 && arena.draws == 1 && arena.losses == 1 && arena.unresolvedCount == 1)
        #expect(arena.resolvedCount == 3 && arena.totalPositions == 4)
        let rate = try #require(arena.winRateOverResolved)
        #expect(abs(rate - 0.5) < 1e-9)

        let onlyUnresolved = LabsArenaScoreboard(runID: "u1", boardKind: .chess, candidateModelID: "c", baselineModelID: "b", positions: [
            LabsArenaPositionOutcome(positionID: "p1", result: .unresolved, reason: "timeout", plies: 80),
        ])
        #expect(onlyUnresolved.winRateOverResolved == nil && onlyUnresolved.unresolvedCount == 1)

        let s1 = LabsEvidenceScope(principalID: pidA, campaignID: .grandmastersForge, stepID: "gf-chess-solver", modelID: "org/chess-lora", modelGeneration: 1, verifiedAtMs: 10)
        let s2 = LabsEvidenceScope(principalID: pidA, campaignID: .grandmastersForge, stepID: "gf-draughts-solver", modelID: "org/chess-lora", modelGeneration: 1, verifiedAtMs: 20)
        await host.setEvidence(.boardOutcome(VerifiedBoardOutcomeReceipt(boardSessionID: "c1", scope: s1, boardKind: .chess, outcome: .firstWon, plyCount: 10)))
        await host.setEvidence(.boardOutcome(VerifiedBoardOutcomeReceipt(boardSessionID: "d1", scope: s2, boardKind: .draughts, outcome: .firstWon, plyCount: 14)))
        _ = try await actor.recordVerifiedStep(LabsStepRecordRequest(campaignID: .grandmastersForge, stepID: "gf-chess-solver", receiptKind: .boardSession, receiptID: "c1"), principal: principalA)
        _ = try await actor.recordVerifiedStep(LabsStepRecordRequest(campaignID: .grandmastersForge, stepID: "gf-draughts-solver", receiptKind: .boardSession, receiptID: "d1"), principal: principalA)

        let snap = await actor.snapshot(principal: principalA)
        let handoff = try #require(snap.graduationTarget)
        #expect(handoff.endpointPath == "/admin/api/simple/selection")
        let previewJSON = try JSONEncoder().encode(handoff.previewRequestFields(version: "empty"))
        let parsed = try SimpleSelectionRequest(previewJSON)
        #expect(parsed.version == "empty")
    }

    @Test("HTTP auth, origin, virtual key, telemetry key, revoked account and no-store matrix")
    func httpSecurityMatrix() async throws {
        let host = MockLabsCampaignHost()
        let actor = LabsCampaignStateActor(host: host)

        let unconfigured = LabsTestFixtures.makeRouter(state: actor, masterKey: nil)
        try await Application(router: unconfigured).test(.router) { client in
            var spoof: HTTPFields = [.contentType: "application/json"]
            spoof[APIKeyAuthenticator<BasicRequestContext>.rateKeyHeader] = "master"
            try await client.execute(uri: "/admin/api/labs/campaigns/state", method: .get, headers: spoof) { res in
                #expect(res.status == .unauthorized && res.headers[.cacheControl] == "no-store")
            }
        }

        let configured = LabsTestFixtures.makeRouter(state: actor, masterKey: keyA, guestKey: guestKey, telemetryKey: telemetryKey)
        try await Application(router: configured).test(.router) { client in
            try await client.execute(uri: "/admin/api/labs/campaigns/state", method: .get, headers: headers(guestKey)) { res in
                #expect(res.status == .forbidden && res.headers[.cacheControl] == "no-store")
            }
            try await client.execute(uri: "/admin/api/labs/campaigns/state", method: .get, headers: headers(telemetryKey)) { res in
                #expect(res.status == .forbidden && res.headers[.cacheControl] == "no-store")
            }
            var crossSite = headers(keyA)
            crossSite[try #require(HTTPField.Name("Sec-Fetch-Site"))] = "cross-site"
            try await client.execute(uri: "/admin/api/labs/campaigns/state", method: .get, headers: crossSite) { res in
                #expect(res.status == .forbidden && res.headers[.cacheControl] == "no-store")
            }
            let illegal = LabsBoardMoveRequest(sessionID: "b1", kind: .chess, move: LabsBoardMove(from: LabsBoardCoord(row: 6, col: 0), to: LabsBoardCoord(row: 2, col: 0)))
            try await client.execute(uri: "/admin/api/labs/campaigns/board/move", method: .post, headers: headers(keyA), body: ByteBuffer(bytes: JSONEncoder().encode(illegal))) { res in
                #expect(res.status == .unprocessableContent && res.headers[.cacheControl] == "no-store")
            }
            let oversized = ByteBuffer(string: String(repeating: " ", count: LabsCampaignsController.bodyLimit + 1))
            try await client.execute(uri: "/admin/api/labs/campaigns/board/move", method: .post, headers: headers(keyA), body: oversized) { res in
                #expect(res.status == .contentTooLarge && res.headers[.cacheControl] == "no-store")
            }
        }

        let revoked = LabsTestFixtures.makeRouter(state: actor, masterKey: keyA, isAccountActive: { _ in false })
        try await Application(router: revoked).test(.router) { client in
            try await client.execute(uri: "/admin/api/labs/campaigns/state", method: .get, headers: headers(keyA)) { res in
                #expect(res.status == .forbidden && res.headers[.cacheControl] == "no-store")
            }
        }
    }

    @Test("Partitioned TokenRoutingRibbonFeed drops mismatched owner, session, model, generation and epoch")
    func partitionedRibbonDropsMismatchedPackets() throws {
        var partition = LabsRibbonPartitionState()
        let owner = LabsRibbonPartitionKey(principalID: "pA", sessionID: "sess-1", modelID: "org/m1", modelGeneration: 2)
        partition.setActivePartition(owner)
        let epoch1 = partition.subscriptionEpoch

        let valid1 = try LabsTestFixtures.makeFeed(principalID: "pA", sessionID: "sess-1", intervalID: 5, modelID: "org/m1", generation: 2)
        let r1 = partition.ingest(valid1, principalID: "pA", subscriptionEpoch: epoch1)
        #expect(r1)
        let staleInterval = try LabsTestFixtures.makeFeed(principalID: "pA", sessionID: "sess-1", intervalID: 4, modelID: "org/m1", generation: 2)
        let r2 = partition.ingest(staleInterval, principalID: "pA", subscriptionEpoch: epoch1)
        #expect(!r2)
        let wrongOwner = try LabsTestFixtures.makeFeed(principalID: "pB", sessionID: "sess-1", intervalID: 6, modelID: "org/m1", generation: 2)
        let r3 = partition.ingest(wrongOwner, principalID: "pB", subscriptionEpoch: epoch1)
        #expect(!r3)
        let spoofedCaller = try LabsTestFixtures.makeFeed(principalID: "pB", sessionID: "sess-1", intervalID: 7, modelID: "org/m1", generation: 2)
        let r4 = partition.ingest(spoofedCaller, principalID: "pA", subscriptionEpoch: epoch1)
        #expect(!r4)
        let wrongGen = try LabsTestFixtures.makeFeed(principalID: "pA", sessionID: "sess-1", intervalID: 6, modelID: "org/m1", generation: 3)
        let r5 = partition.ingest(wrongGen, principalID: "pA", subscriptionEpoch: epoch1)
        #expect(!r5)

        partition.setActivePartition(LabsRibbonPartitionKey(principalID: "pA", sessionID: "sess-2", modelID: "org/m1", modelGeneration: 2))
        #expect(partition.currentFeed == nil && partition.subscriptionEpoch == epoch1 + 1)
        let r6 = partition.ingest(valid1, principalID: "pA", subscriptionEpoch: epoch1)
        #expect(!r6)
    }

    @Test("Client store clears stale state on 401/403, recovers on reconnect and renders SwiftUI board view")
    @MainActor
    func clientStoreAuthClearingReconnectAndRender() async throws {
        let feed = try LabsTestFixtures.makeFeed(principalID: "pA", sessionID: "sess-live", intervalID: 1, modelID: "org/chess-lora", generation: 2)
        let snap = LabsCampaignStateSnapshot(
            principal: LabsServerPrincipal(principalID: "pA", serverSessionID: "sess-live"),
            progress: LabsCampaignProgressSummary(totalXP: 220, completedStepIDs: ["gf-chess-solver", "gf-draughts-solver"], trackAvailability: LabsCampaignTrackID.allCases.map { LabsCampaignTrackAvailability(trackID: $0, available: true) }),
            activeBoard: LabsBoardSession(sessionID: "live-chess", kind: .chess),
            modelQuality: LabsModelQualitySummary(modelID: "org/chess-lora", modelGeneration: 2, arenaRuns: [
                LabsArenaScoreboard(runID: "r1", boardKind: .chess, candidateModelID: "org/chess-lora", baselineModelID: "org/base", positions: [
                    LabsArenaPositionOutcome(positionID: "p1", result: .win, plies: 20),
                    LabsArenaPositionOutcome(positionID: "p2", result: .unresolved, reason: "timeout", plies: 80),
                ]),
            ], qualityMetricsByStep: [:]),
            routingFeed: feed,
            graduationTarget: LabsSimpleGraduationHandoff(selectionKind: .compose, modelID: "org/chess-lora", targetID: "labs-grandmastersForge-macaq-4bit", campaignID: .grandmastersForge, verifiedStepIDs: ["gf-chess-solver", "gf-draughts-solver"])
        )
        let encodedSnap = try JSONEncoder().encode(snap)
        let okClient = LabsCampaignClient(endpoint: .loopback(port: 8080, token: keyA), transport: LabsCampaignTransport { _ in (encodedSnap, 200) })
        let store = LabsCampaignBoardStore(client: okClient)
        await store.refresh()
        #expect(store.snapshot?.totalXP == 220 && store.routingFeed == feed && store.pendingGraduationHandoff != nil)

        store.selectedTrack = .grandmastersForge
        #expect(AppViewRenderTests.render(LabsCampaignBoardView(store: store)).width > 0)
        store.selectedTrack = .loraDoraBTX
        #expect(AppViewRenderTests.render(LabsCampaignBoardView(store: store)).width > 0)
        store.selectedTrack = .surgeonAndShield
        #expect(AppViewRenderTests.render(LabsCampaignBoardView(store: store)).width > 0)

        let revokedClient = LabsCampaignClient(endpoint: .loopback(port: 8080, token: keyA), transport: LabsCampaignTransport { _ in (Data(), 403) })
        await store.reconnect(client: revokedClient)
        #expect(!store.isAuthorized && store.snapshot == nil && store.routingFeed == nil && store.latestArena == nil && store.pendingGraduationHandoff == nil)

        let oldEpoch = store.ribbonSubscriptionEpoch
        await store.reconnect(client: okClient)
        #expect(store.isAuthorized && store.snapshot?.totalXP == 220 && store.ribbonSubscriptionEpoch > oldEpoch)
    }
}

private actor RecordedMoves {
    var items: [LabsBoardMoveRequest] = []
    func append(_ req: LabsBoardMoveRequest) { items.append(req) }
}

@Suite("Labs Campaigns Wave 21 Review Regressions (H37-H44, M11-M12)")
struct LabsCampaignWave21RegressionTests {
    private let key = "master-key-w21-1677"

    @Test("H37: Enter intent submits revision n without pre-mutating revision and skips unavailable host")
    @MainActor
    func enterIntentSubmitsServerRevisionAndRespectsAvailability() async throws {
        let recorded = RecordedMoves()
        let snap = LabsCampaignStateSnapshot(
            principal: LabsServerPrincipal(principalID: "pA", serverSessionID: "s1"),
            progress: LabsCampaignProgressSummary(totalXP: 0, completedStepIDs: [], trackAvailability: LabsCampaignTrackID.allCases.map { LabsCampaignTrackAvailability(trackID: $0, available: true) }),
            activeBoard: LabsBoardSession(sessionID: "b1", kind: .chess),
            modelQuality: LabsModelQualitySummary(modelID: "m", modelGeneration: 1, arenaRuns: [], qualityMetricsByStep: [:]),
            routingFeed: nil, graduationTarget: nil
        )
        let client = LabsCampaignClient(endpoint: .loopback(port: 8080, token: key), transport: LabsCampaignTransport { req in
            if req.url?.path.hasSuffix("/state") == true {
                return (try JSONEncoder().encode(snap), 200)
            }
            let moveReq = try JSONDecoder().decode(LabsBoardMoveRequest.self, from: req.httpBody ?? Data())
            await recorded.append(moveReq)
            var next = LabsBoardSession(sessionID: moveReq.sessionID, kind: .chess)
            let applied = try next.applyMove(moveReq.move, expectedRevision: moveReq.expectedRevision)
            return (try JSONEncoder().encode(LabsBoardMoveResponse(session: next, appliedMove: applied)), 200)
        })
        let store = LabsCampaignBoardStore(client: client)
        await store.refresh()
        _ = store.handleBoardKey(.down)
        _ = store.handleBoardKey(.s)
        await store.handleEnterIntent()
        #expect(store.board.selectedOrigin == LabsBoardCoord(row: 6, col: 4))
        #expect(store.board.revision == 0)
        _ = store.handleBoardKey(.up)
        _ = store.handleBoardKey(.w)
        await store.handleEnterIntent()
        let sent = await recorded.items
        #expect(sent.count == 1)
        #expect(sent[0].expectedRevision == 0 && sent[0].move.notation == "e2e4")
        #expect(store.board.revision == 1 && store.board.moves.map(\.notation) == ["e2e4"])

        let unavail = LabsCampaignStateSnapshot(
            principal: LabsServerPrincipal(principalID: "pA", serverSessionID: "s1"),
            progress: LabsCampaignProgressSummary(totalXP: 0, completedStepIDs: [], trackAvailability: LabsCampaignTrackID.allCases.map { LabsCampaignTrackAvailability(trackID: $0, available: false, unavailableReason: "down") }),
            activeBoard: LabsBoardSession(sessionID: "b1", kind: .chess),
            modelQuality: LabsModelQualitySummary(modelID: "m", modelGeneration: 1, arenaRuns: [], qualityMetricsByStep: [:]),
            routingFeed: nil, graduationTarget: nil
        )
        let unavailClient = LabsCampaignClient(endpoint: .loopback(port: 8080, token: key), transport: LabsCampaignTransport { _ in (try JSONEncoder().encode(unavail), 200) })
        await store.reconnect(client: unavailClient)
        #expect(!store.isTrackAvailable(.grandmastersForge))
    }

    @Test("H38: Chess castling, en passant, underpromotion and Draughts100 multi-capture match BasaltEnvs")
    func rulesParityWithBasaltEnvs() throws {
        var session = LabsBoardSession(sessionID: "castle", kind: .chess)
        var ref = Chess()
        for uci in ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5", "e1g1"] {
            let move = try #require(session.legalMoves().first { $0.notation == uci })
            _ = try session.applyMove(move)
            _ = try ref.step(try ref.action(uci: Substring(uci)))
        }
        #expect(session.current.piece(at: LabsBoardCoord(row: 7, col: 6))?.piece == "K")
        #expect(session.current.piece(at: LabsBoardCoord(row: 7, col: 5))?.piece == "R")
        #expect(session.legalMoves().map(\.notation).sorted() == ref.legalMovesUCI.map(\.uci).sorted())

        let epFEN = "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 2"
        var epSession = LabsBoardSession(sessionID: "ep", initial: LabsBoardSnapshot(kind: .chess, sideToMove: .first, pieces: []).withEnvState(LabsBoardEnvState(initialEncoding: epFEN)))
        let epMove = try #require(epSession.legalMoves().first { $0.notation == "e5d6" })
        _ = try epSession.applyMove(epMove)
        #expect(epSession.current.piece(at: LabsBoardCoord(row: 3, col: 3)) == nil)

        let promoFEN = "7k/4P3/8/8/8/8/8/4K3 w - - 0 1"
        var promoSession = LabsBoardSession(sessionID: "promo", initial: LabsBoardSnapshot(kind: .chess, sideToMove: .first, pieces: []).withEnvState(LabsBoardEnvState(initialEncoding: promoFEN)))
        let knightPromo = try #require(promoSession.legalMoves().first { $0.notation == "e7e8n" })
        _ = try promoSession.applyMove(knightPromo)
        #expect(promoSession.current.piece(at: LabsBoardCoord(row: 0, col: 4))?.piece == "N")

        let chainPDN = "W:W35:B30,20"
        var dSession = LabsBoardSession(sessionID: "chain", initial: LabsBoardSnapshot(kind: .draughts, sideToMove: .first, pieces: []).withEnvState(LabsBoardEnvState(initialEncoding: chainPDN)))
        var dRef = try Draughts100(pdn: chainPDN)
        let hop1 = try #require(dSession.legalMoves().first { $0.notation == "35x24" })
        _ = try dSession.applyMove(hop1)
        let step1 = try dRef.step(try dRef.action(pdnHop: "35x24"))
        #expect(!step1.sideToMoveChanged && dSession.current.sideToMove == .first)
        let hop2 = try #require(dSession.legalMoves().first { $0.notation == "24x15" })
        _ = try dSession.applyMove(hop2)
        let step2 = try dRef.step(try dRef.action(pdnHop: "24x15"))
        #expect(step2.sideToMoveChanged && dSession.current.sideToMove == .second)
    }

    @Test("H39: Late 200 after 403, missing activeBoard on reconnect and cross-board replies are dropped")
    @MainActor
    func clientEpochBoardGenerationAndAuthClearing() async throws {
        let gate = AsyncGate()
        let snapA = LabsCampaignStateSnapshot(
            principal: LabsServerPrincipal(principalID: "pA", serverSessionID: "sA"),
            progress: LabsCampaignProgressSummary(totalXP: 100, completedStepIDs: ["gf-chess-solver"], trackAvailability: LabsCampaignTrackID.allCases.map { LabsCampaignTrackAvailability(trackID: $0, available: true) }),
            activeBoard: LabsBoardSession(sessionID: "board-a", kind: .chess),
            modelQuality: LabsModelQualitySummary(modelID: "m", modelGeneration: 1, arenaRuns: [], qualityMetricsByStep: [:]),
            routingFeed: nil, graduationTarget: nil
        )
        let delayedClient = LabsCampaignClient(endpoint: .loopback(port: 8080, token: key), transport: LabsCampaignTransport { _ in
            await gate.enterAndWaitForRelease()
            return (try JSONEncoder().encode(snapA), 200)
        })
        let store = LabsCampaignBoardStore(client: delayedClient)
        store.hypothesisDraft = "secret draft"
        let inFlight = Task { await store.refresh() }
        await gate.waitForArrival()

        let denyClient = LabsCampaignClient(endpoint: .loopback(port: 8080, token: key), transport: LabsCampaignTransport { _ in (Data(), 403) })
        await store.reconnect(client: denyClient)
        #expect(!store.isAuthorized && store.hypothesisDraft.isEmpty && store.snapshot == nil)
        await gate.open()
        await inFlight.value
        #expect(!store.isAuthorized && store.snapshot == nil)

        let snapBNoBoard = LabsCampaignStateSnapshot(
            principal: LabsServerPrincipal(principalID: "pB", serverSessionID: "sB"),
            progress: LabsCampaignProgressSummary(totalXP: 0, completedStepIDs: [], trackAvailability: LabsCampaignTrackID.allCases.map { LabsCampaignTrackAvailability(trackID: $0, available: true) }),
            activeBoard: nil,
            modelQuality: LabsModelQualitySummary(modelID: "m", modelGeneration: 1, arenaRuns: [], qualityMetricsByStep: [:]),
            routingFeed: nil, graduationTarget: nil
        )
        let bClient = LabsCampaignClient(endpoint: .loopback(port: 8080, token: key), transport: LabsCampaignTransport { _ in (try JSONEncoder().encode(snapBNoBoard), 200) })
        await store.reconnect(client: bClient)
        #expect(store.board.sessionID != "board-a" && store.board.moves.isEmpty)

        let moveGate = AsyncGate()
        let moveClient = LabsCampaignClient(endpoint: .loopback(port: 8080, token: key), transport: LabsCampaignTransport { req in
            if req.url?.path.hasSuffix("/state") == true {
                return (try JSONEncoder().encode(snapBNoBoard), 200)
            }
            await moveGate.enterAndWaitForRelease()
            var next = LabsBoardSession(sessionID: "stale-chess", kind: .chess)
            let applied = try next.applyMove(LabsBoardMove(from: LabsBoardCoord(row: 6, col: 4), to: LabsBoardCoord(row: 4, col: 4)))
            return (try JSONEncoder().encode(LabsBoardMoveResponse(session: next, appliedMove: applied)), 200)
        })
        await store.reconnect(client: moveClient)
        let moveTask = Task { await store.submitMove(LabsBoardMove(from: LabsBoardCoord(row: 6, col: 4), to: LabsBoardCoord(row: 4, col: 4))) }
        await moveGate.waitForArrival()
        store.switchBoardKind(.draughts)
        await moveGate.open()
        await moveTask.value
        #expect(store.board.kind == .draughts && store.board.moves.isEmpty)
    }

    @Test("H40, H41: Per-model ledger isolation, strict evidence variant/board check and duplicate receipt check")
    func modelLedgerIsolationAndStrictEvidence() async throws {
        let host = MockLabsCampaignHost()
        await host.setModel(id: "org/model-a", generation: 1)
        let actor = LabsCampaignStateActor(host: host)
        let pid = "pA"
        let principal = LabsServerPrincipal(principalID: pid, serverSessionID: "s1")
        let s1 = LabsEvidenceScope(principalID: pid, campaignID: .grandmastersForge, stepID: "gf-chess-solver", modelID: "org/model-a", modelGeneration: 1, verifiedAtMs: 1)
        let s2 = LabsEvidenceScope(principalID: pid, campaignID: .grandmastersForge, stepID: "gf-draughts-solver", modelID: "org/model-a", modelGeneration: 1, verifiedAtMs: 2)
        await host.setEvidence(.boardOutcome(VerifiedBoardOutcomeReceipt(boardSessionID: "c-a", scope: s1, boardKind: .chess, outcome: .firstWon, plyCount: 10)))
        await host.setEvidence(.boardOutcome(VerifiedBoardOutcomeReceipt(boardSessionID: "d-a", scope: s2, boardKind: .draughts, outcome: .firstWon, plyCount: 12)))
        _ = try await actor.recordVerifiedStep(LabsStepRecordRequest(campaignID: .grandmastersForge, stepID: "gf-chess-solver", receiptKind: .boardSession, receiptID: "c-a"), principal: principal)
        _ = try await actor.recordVerifiedStep(LabsStepRecordRequest(campaignID: .grandmastersForge, stepID: "gf-draughts-solver", receiptKind: .boardSession, receiptID: "d-a"), principal: principal)

        await #expect(throws: LabsCampaignError.receiptRejected(.mismatched)) {
            _ = try await actor.recordVerifiedStep(LabsStepRecordRequest(campaignID: .grandmastersForge, stepID: "gf-chess-solver", receiptKind: .boardSession, receiptID: "unrelated-dup"), principal: principal)
        }

        await host.setModel(id: "org/model-b", generation: 2)
        let snapB = await actor.snapshot(principal: principal)
        #expect(snapB.completedStepIDs.isEmpty && snapB.graduationTarget == nil && snapB.totalXP == 220)

        let diagSpoof = LabsEvidenceScope(principalID: pid, campaignID: .grandmastersForge, stepID: "gf-chess-solver", modelID: "org/model-b", modelGeneration: 2, verifiedAtMs: 3)
        await host.setEvidence(.diagnostic(VerifiedDiagnosticReceipt(evidenceID: "spoof-diag", receiptKind: .boardSession, scope: diagSpoof, phase: .succeeded)))
        await #expect(throws: LabsCampaignError.receiptRejected(.mismatched)) {
            _ = try await actor.recordVerifiedStep(LabsStepRecordRequest(campaignID: .grandmastersForge, stepID: "gf-chess-solver", receiptKind: .boardSession, receiptID: "spoof-diag"), principal: principal)
        }
        await host.setEvidence(.boardOutcome(VerifiedBoardOutcomeReceipt(boardSessionID: "wrong-kind", scope: diagSpoof, boardKind: .draughts, outcome: .firstWon, plyCount: 8)))
        await #expect(throws: LabsCampaignError.receiptRejected(.mismatched)) {
            _ = try await actor.recordVerifiedStep(LabsStepRecordRequest(campaignID: .grandmastersForge, stepID: "gf-chess-solver", receiptKind: .boardSession, receiptID: "wrong-kind"), principal: principal)
        }

        let gate = AsyncGate()
        let lateScope = LabsEvidenceScope(principalID: pid, campaignID: .grandmastersForge, stepID: "gf-chess-solver", modelID: "org/model-b", modelGeneration: 2, verifiedAtMs: 4)
        await host.setEvidence(.boardOutcome(VerifiedBoardOutcomeReceipt(boardSessionID: "late-b", scope: lateScope, boardKind: .chess, outcome: .firstWon, plyCount: 8)))
        await host.setVerifyHook { _, _, _ in await gate.enterAndWaitForRelease() }
        let verifyTask = Task {
            try await actor.recordVerifiedStep(LabsStepRecordRequest(campaignID: .grandmastersForge, stepID: "gf-chess-solver", receiptKind: .boardSession, receiptID: "late-b"), principal: principal)
        }
        await gate.waitForArrival()
        await host.setModel(id: "org/model-c", generation: 3)
        await gate.open()
        await #expect(throws: LabsCampaignError.receiptRejected(.stale)) { _ = try await verifyTask.value }
    }
}

extension LabsCampaignWave21RegressionTests {
    @Test("H42, H43: Ribbon guards reject old epoch/foreign owner and a11y labels localize side, piece and square")
    func ribbonGuardsAndLocalizedA11y() throws {
        var partition = LabsRibbonPartitionState()
        partition.setActivePartition(LabsRibbonPartitionKey(principalID: "pA", sessionID: "s1", modelID: "m1", modelGeneration: 1))
        let oldEpoch = partition.subscriptionEpoch
        let f1 = try LabsTestFixtures.makeFeed(principalID: "pA", sessionID: "s1", intervalID: 1, modelID: "m1", generation: 1)
        let ok1 = partition.ingest(f1, principalID: "pA", subscriptionEpoch: oldEpoch)
        #expect(ok1)
        partition.setActivePartition(LabsRibbonPartitionKey(principalID: "pA", sessionID: "s1", modelID: "m1", modelGeneration: 1))
        let old999 = try LabsTestFixtures.makeFeed(principalID: "pA", sessionID: "s1", intervalID: 999, modelID: "m1", generation: 1)
        let ok2 = partition.ingest(old999, principalID: "pA", subscriptionEpoch: oldEpoch)
        #expect(!ok2)
        let foreign = try LabsTestFixtures.makeFeed(principalID: "pB", sessionID: "s1", intervalID: 2, modelID: "m1", generation: 1)
        let ok3 = partition.ingest(foreign, principalID: "pA", subscriptionEpoch: partition.subscriptionEpoch)
        #expect(!ok3)
        #expect(partition.lastIntervalID == 0)

        let whiteKing = LabsBoardPiece(row: 7, col: 4, side: .first, piece: "K")
        let blackKing = LabsBoardPiece(row: 0, col: 4, side: .second, piece: "K")
        #expect(LabsBoardAccessibility.pieceDisplaySymbol(for: whiteKing) != LabsBoardAccessibility.pieceDisplaySymbol(for: blackKing))
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let enBundle = try #require(Bundle(url: root.appendingPathComponent("Localization/en.lproj")))
        let ruBundle = try #require(Bundle(url: root.appendingPathComponent("Localization/ru.lproj")))
        let enW = LabsBoardAccessibility.cellAccessibilityValue(coord: whiteKing.coord, kind: .chess, piece: whiteKing, bundle: enBundle)
        let enB = LabsBoardAccessibility.cellAccessibilityValue(coord: blackKing.coord, kind: .chess, piece: blackKing, bundle: enBundle)
        #expect(enW.contains("e1") && enW.contains("Side 1") && enW.contains("King"))
        #expect(enB.contains("e8") && enB.contains("Side 2") && enB.contains("King"))
        let ruW = LabsBoardAccessibility.cellAccessibilityValue(coord: whiteKing.coord, kind: .chess, piece: whiteKing, bundle: ruBundle)
        #expect(ruW.contains("e1") && ruW.contains("Сторона 1") && ruW.contains("король"))
    }

    @Test("H44, M11, M12: Solver error preserves committed move, draughts journal survives refresh and arena checks counts")
    @MainActor
    func solverErrorJournalAndArenaChecks() async throws {
        let host = MockLabsCampaignHost()
        await host.setSolverReply { _ throws(LabsCampaignError) in throw .hostUnavailable("solver_down") }
        let actor = LabsCampaignStateActor(host: host)
        let principal = LabsServerPrincipal(principalID: "pA", serverSessionID: "s1")
        let res = try await actor.applyBoardMove(
            LabsBoardMoveRequest(sessionID: "sol-err", kind: .chess, move: LabsBoardMove(from: LabsBoardCoord(row: 6, col: 4), to: LabsBoardCoord(row: 4, col: 4)), expectedRevision: 0, requestSolverReply: true),
            principal: principal
        )
        #expect(res.session.revision == 1 && res.solverError == "solver_down" && res.session.moves.count == 1)
        await #expect(throws: LabsCampaignError.boardFailure(.staleSession(expected: 0, actual: 1))) {
            _ = try await actor.applyBoardMove(
                LabsBoardMoveRequest(sessionID: "sol-err", kind: .chess, move: LabsBoardMove(from: LabsBoardCoord(row: 6, col: 3), to: LabsBoardCoord(row: 4, col: 3)), expectedRevision: 0),
                principal: principal
            )
        }

        let snap = await actor.snapshot(principal: principal)
        let client = LabsCampaignClient(endpoint: .loopback(port: 8080, token: key), transport: LabsCampaignTransport { _ in (try JSONEncoder().encode(snap), 200) })
        let store = LabsCampaignBoardStore(client: client, initialKind: .draughts)
        store.switchBoardKind(.draughts)
        #expect(store.activeJournalStepID == "gf-draughts-solver")
        #expect(throws: LabsBoardError.emptyJournalField("hypothesis")) { _ = try store.saveJournalEntry(timestampMs: 10) }
        #expect(store.boardError == .emptyJournalField("hypothesis"))
        store.hypothesisDraft = "Double jump line"
        store.runSummaryDraft = "Verified"
        store.takeawayDraft = "Tempo kept"
        let saved = try store.saveJournalEntry(timestampMs: 20)
        #expect(saved.stepID == "gf-draughts-solver")
        await store.refresh()
        #expect(store.journalEntries.contains(saved))

        let badCounts = LabsArenaCounts(wins: Int.max, draws: 1, losses: 0, unresolvedCount: 0)
        #expect(!badCounts.isValid && badCounts.resolvedCount == 0 && badCounts.totalPositions == 0)
        let negCounts = LabsArenaCounts(wins: -1, draws: 0, losses: 0, unresolvedCount: 0)
        #expect(!negCounts.isValid)
        await host.setArenaProvider { req, _ in
            LabsArenaScoreboard(runID: "bad-arena", boardKind: req.boardKind, candidateModelID: "wrong-model", baselineModelID: req.baselineModelID, positions: [LabsArenaPositionOutcome(positionID: "p1", result: .win, plies: 10)])
        }
        await #expect(throws: LabsCampaignError.invalidRequest("arena_result_mismatch")) {
            _ = try await actor.runArena(LabsArenaRunRequest(boardKind: .chess, candidateModelID: "cand", baselineModelID: "base", positionIDs: ["p1"]), principal: principal)
        }
        await #expect(throws: LabsCampaignError.invalidRequest("invalid_arena_parameters")) {
            _ = try await actor.runArena(LabsArenaRunRequest(boardKind: .chess, candidateModelID: "cand", baselineModelID: "base", positionIDs: ["p1", "p1"]), principal: principal)
        }
    }
}

private actor RecordedStepRequests {
    var items: [LabsStepRecordRequest] = []
    func append(_ req: LabsStepRecordRequest) { items.append(req) }
}

private actor ArenaHookBox {
    var hook: (@Sendable () async -> Void)?
    func set(_ value: (@Sendable () async -> Void)?) { hook = value }
    func run() async { await hook?() }
}

private enum Wave21FinalFixtures {
    static let allAvailable: [LabsCampaignTrackAvailability] = LabsCampaignTrackID.allCases.map {
        LabsCampaignTrackAvailability(trackID: $0, available: true)
    }

    static func makeSnapshot(principalID: String, board: LabsBoardSession?) -> LabsCampaignStateSnapshot {
        LabsCampaignStateSnapshot(
            principal: LabsServerPrincipal(principalID: principalID, serverSessionID: "srv-\(principalID)"),
            progress: LabsCampaignProgressSummary(totalXP: 0, completedStepIDs: [], trackAvailability: allAvailable),
            activeBoard: board,
            modelQuality: LabsModelQualitySummary(modelID: "org/model-a", modelGeneration: 1, arenaRuns: [], qualityMetricsByStep: [:]),
            routingFeed: nil, graduationTarget: nil
        )
    }

    static func makeHostTransport(
        actor: LabsCampaignStateActor, principal: LabsServerPrincipal,
        recordedSteps: RecordedStepRequests? = nil
    ) -> LabsCampaignTransport {
        LabsCampaignTransport { req in
            let path = req.url?.path ?? ""
            if path.hasSuffix("/state") {
                return (try JSONEncoder().encode(await actor.snapshot(principal: principal)), 200)
            }
            if path.hasSuffix("/board/move") {
                let body = try JSONDecoder().decode(LabsBoardMoveRequest.self, from: req.httpBody ?? Data())
                return (try JSONEncoder().encode(try await actor.applyBoardMove(body, principal: principal)), 200)
            }
            if path.hasSuffix("/arena/run") {
                let body = try JSONDecoder().decode(LabsArenaRunRequest.self, from: req.httpBody ?? Data())
                return (try JSONEncoder().encode(try await actor.runArena(body, principal: principal)), 200)
            }
            if path.hasSuffix("/steps/record") {
                let body = try JSONDecoder().decode(LabsStepRecordRequest.self, from: req.httpBody ?? Data())
                await recordedSteps?.append(body)
                return (try JSONEncoder().encode(try await actor.recordVerifiedStep(body, principal: principal)), 200)
            }
            return (Data(), 404)
        }
    }
}

private actor StateGateController {
    private var shouldHold = false
    private let gate = AsyncGate()

    func arm() { shouldHold = true }
    func waitIfArmed() async {
        if shouldHold { await gate.enterAndWaitForRelease() }
    }
    func waitForArrival() async { await gate.waitForArrival() }
    func open() async { await gate.open() }
}

@Suite("Labs Campaigns Wave 21 Final Regressions (H63-H65, M24-M25)")
struct LabsCampaignWave21FinalTests {
    private let key = "master-key-w21-final-1677"

    @Test("H63: Step requests carry distinct board, job and arena IDs and reject foreign receipts")
    @MainActor
    func distinctOperationReceiptsRejectForeignReceipts() async throws {
        let host = MockLabsCampaignHost()
        await host.setModel(id: "org/model-a", generation: 1)
        await host.setArenaProvider { req, _ in
            LabsArenaScoreboard(runID: "arena-303", boardKind: req.boardKind, candidateModelID: req.candidateModelID, baselineModelID: req.baselineModelID, positions: [LabsArenaPositionOutcome(positionID: "p1", result: .win, plies: 16)])
        }
        let actor = LabsCampaignStateActor(host: host)
        let principal = LabsServerPrincipal(principalID: "pA", serverSessionID: "srv-pA")
        await actor.installBoard(LabsBoardSession(sessionID: "board-101", kind: .chess), principal: principal)
        let sChess = LabsEvidenceScope(principalID: "pA", campaignID: .grandmastersForge, stepID: "gf-chess-solver", modelID: "org/model-a", modelGeneration: 1, verifiedAtMs: 1)
        let sTrain = LabsEvidenceScope(principalID: "pA", campaignID: .loraDoraBTX, stepID: "ldb-train-adapter", modelID: "org/model-a", modelGeneration: 1, verifiedAtMs: 2)
        let sArena = LabsEvidenceScope(principalID: "pA", campaignID: .loraDoraBTX, stepID: "ldb-btx-arena", modelID: "org/model-a", modelGeneration: 1, verifiedAtMs: 3)
        await host.setEvidence(.boardOutcome(VerifiedBoardOutcomeReceipt(boardSessionID: "board-101", scope: sChess, boardKind: .chess, outcome: .firstWon, plyCount: 10)))
        await host.setEvidence(.training(VerifiedTrainingReceipt(jobID: "job-202", scope: sTrain, phase: .succeeded, artifactSHA256: "abc123")))
        await host.setEvidence(.arenaOutcome(VerifiedArenaOutcomeReceipt(arenaRunID: "arena-303", scope: sArena, boardKind: .chess, counts: LabsArenaCounts(wins: 1, draws: 0, losses: 0, unresolvedCount: 0), aborted: false)))

        let recorded = RecordedStepRequests()
        let client = LabsCampaignClient(endpoint: .loopback(port: 8080, token: key), transport: Wave21FinalFixtures.makeHostTransport(actor: actor, principal: principal, recordedSteps: recorded))
        let store = LabsCampaignBoardStore(client: client)
        await store.refresh()

        let chessStep = try #require(LabsCampaignTrackCatalog.step(id: "gf-chess-solver"))
        let draughtsStep = try #require(LabsCampaignTrackCatalog.step(id: "gf-draughts-solver"))
        let trainStep = try #require(LabsCampaignTrackCatalog.step(id: "ldb-train-adapter"))
        let arenaStep = try #require(LabsCampaignTrackCatalog.step(id: "ldb-btx-arena"))
        #expect(store.stepRecordRequest(for: chessStep)?.receiptID == "board-101")
        #expect(store.stepRecordRequest(for: draughtsStep) == nil)
        #expect(store.stepRecordRequest(for: trainStep) == nil)
        #expect(store.stepRecordRequest(for: arenaStep) == nil)

        #expect(!store.registerOperationReceipt(LabsStepOperationReceipt(principalID: "pB", stepID: trainStep.id, receiptKind: .trainingJob, receiptID: "job-foreign", modelID: "org/model-a", modelGeneration: 1)))
        #expect(!store.registerOperationReceipt(LabsStepOperationReceipt(principalID: "pA", stepID: trainStep.id, receiptKind: .trainingJob, receiptID: "job-wrong-model", modelID: "org/other", modelGeneration: 1)))
        #expect(store.stepRecordRequest(for: trainStep) == nil)
        #expect(store.registerOperationReceipt(LabsStepOperationReceipt(principalID: "pA", stepID: trainStep.id, receiptKind: .trainingJob, receiptID: "job-202", modelID: "org/model-a", modelGeneration: 1)))

        await store.runArena(LabsArenaRunRequest(boardKind: .chess, candidateModelID: "org/model-a", baselineModelID: "org/base", positionIDs: ["p1"]))
        #expect(store.stepRecordRequest(for: arenaStep)?.receiptID == "arena-303")
        _ = await store.recordStep(for: chessStep)
        _ = await store.recordStep(for: trainStep)
        _ = await store.recordStep(for: arenaStep)
        let sentIDs = await recorded.items.map(\.receiptID)
        #expect(sentIDs == ["board-101", "job-202", "arena-303"])
        #expect(store.snapshot?.totalXP == 500)
        let wrongStep = LabsStepRecordRequest(campaignID: .loraDoraBTX, stepID: "ldb-train-adapter", receiptKind: .trainingJob, receiptID: "board-101")
        #expect(LabsVerifiedServerEvidence.boardOutcome(VerifiedBoardOutcomeReceipt(boardSessionID: "board-101", scope: sChess, boardKind: .chess, outcome: .firstWon, plyCount: 10)).validate(spec: chessStep, request: wrongStep, principalID: "pA", modelID: "org/model-a", modelGeneration: 1) == .mismatched)
    }

    @Test("H64: Forge Enter requests solver reply, records chess and draughts once and creates single handoff")
    @MainActor
    func forgeSolverEnterAndVerifiedCompletion() async throws {
        let host = MockLabsCampaignHost()
        await host.setModel(id: "org/forge-model", generation: 1)
        await host.setSolverReply { session in
            if session.kind == .chess {
                return (expectedRevision: session.revision, move: LabsBoardMove(from: LabsBoardCoord(row: 1, col: 4), to: LabsBoardCoord(row: 3, col: 4)))
            }
            guard let first = session.legalMoves().first else { return nil }
            return (expectedRevision: session.revision, move: first)
        }
        let actor = LabsCampaignStateActor(host: host)
        let principal = LabsServerPrincipal(principalID: "pA", serverSessionID: "srv-pA")
        await actor.installBoard(LabsBoardSession(sessionID: "forge-chess", kind: .chess), principal: principal)
        let sChess = LabsEvidenceScope(principalID: "pA", campaignID: .grandmastersForge, stepID: "gf-chess-solver", modelID: "org/forge-model", modelGeneration: 1, verifiedAtMs: 1)
        let sDraughts = LabsEvidenceScope(principalID: "pA", campaignID: .grandmastersForge, stepID: "gf-draughts-solver", modelID: "org/forge-model", modelGeneration: 1, verifiedAtMs: 2)
        await host.setEvidence(.boardOutcome(VerifiedBoardOutcomeReceipt(boardSessionID: "forge-chess", scope: sChess, boardKind: .chess, outcome: .firstWon, plyCount: 2)))

        let client = LabsCampaignClient(endpoint: .loopback(port: 8080, token: key), transport: Wave21FinalFixtures.makeHostTransport(actor: actor, principal: principal))
        let store = LabsCampaignBoardStore(client: client)
        await store.refresh()
        _ = store.handleBoardKey(.down)
        _ = store.handleBoardKey(.s)
        await store.handleEnterIntent()
        _ = store.handleBoardKey(.up)
        _ = store.handleBoardKey(.w)
        await store.handleEnterIntent()
        #expect(store.board.revision == 2 && store.board.moves.map(\.notation) == ["e2e4", "e7e5"])

        let chessStep = try #require(LabsCampaignTrackCatalog.step(id: "gf-chess-solver"))
        let draughtsStep = try #require(LabsCampaignTrackCatalog.step(id: "gf-draughts-solver"))
        _ = await store.recordStep(for: chessStep)
        #expect(store.snapshot?.totalXP == 100 && store.pendingGraduationHandoff == nil)
        _ = await store.recordStep(for: chessStep)
        #expect(store.snapshot?.totalXP == 100)

        store.switchBoardKind(.draughts)
        let draughtsID = store.board.sessionID
        await host.setEvidence(.boardOutcome(VerifiedBoardOutcomeReceipt(boardSessionID: draughtsID, scope: sDraughts, boardKind: .draughts, outcome: .firstWon, plyCount: 2)))
        let openingDraughts = try #require(store.board.legalMoves().first)
        await store.submitMove(openingDraughts, requestSolverReply: true)
        #expect(store.board.revision == 2)
        _ = await store.recordStep(for: draughtsStep)
        #expect(store.snapshot?.totalXP == 220)
        #expect(store.pendingGraduationHandoff?.verifiedStepIDs == ["gf-chess-solver", "gf-draughts-solver"])

        let unavailActor = LabsCampaignStateActor(host: UnavailableLabsCampaignHost())
        let unavailClient = LabsCampaignClient(endpoint: .loopback(port: 8080, token: key), transport: Wave21FinalFixtures.makeHostTransport(actor: unavailActor, principal: principal))
        await store.reconnect(client: unavailClient)
        #expect(!store.isTrackAvailable(.grandmastersForge) && store.stepRecordRequest(for: chessStep) == nil)
    }
}

extension LabsCampaignWave21FinalTests {
    @Test("H65: Off-model B vs C arena run never pollutes active A ledger and generation change rejects stale run")
    func arenaOffModelAndGenerationIsolation() async throws {
        let host = MockLabsCampaignHost()
        await host.setModel(id: "org/model-a", generation: 1)
        let hookBox = ArenaHookBox()
        await host.setArenaProvider { req, _ in
            await hookBox.run()
            return LabsArenaScoreboard(runID: "run-\(req.candidateModelID)", boardKind: req.boardKind, candidateModelID: req.candidateModelID, baselineModelID: req.baselineModelID, positions: [LabsArenaPositionOutcome(positionID: "p1", result: .win, plies: 12)])
        }
        let actor = LabsCampaignStateActor(host: host)
        let principal = LabsServerPrincipal(principalID: "pA", serverSessionID: "srv-pA")

        let offModel = try await actor.runArena(LabsArenaRunRequest(boardKind: .chess, candidateModelID: "org/model-b", baselineModelID: "org/model-c", positionIDs: ["p1"]), principal: principal)
        #expect(offModel.candidateModelID == "org/model-b")
        let snapA = await actor.snapshot(principal: principal)
        #expect(snapA.modelQuality.modelID == "org/model-a" && snapA.modelQuality.arenaRuns.isEmpty)

        _ = try await actor.runArena(LabsArenaRunRequest(boardKind: .chess, candidateModelID: "org/model-a", baselineModelID: "org/model-c", positionIDs: ["p1"]), principal: principal)
        let snapAAfter = await actor.snapshot(principal: principal)
        #expect(snapAAfter.modelQuality.arenaRuns.map(\.runID) == ["run-org/model-a"])

        let gate = AsyncGate()
        await hookBox.set { await gate.enterAndWaitForRelease() }
        let staleTask = Task {
            try await actor.runArena(LabsArenaRunRequest(boardKind: .chess, candidateModelID: "org/model-a", baselineModelID: "org/model-c", positionIDs: ["p1"]), principal: principal)
        }
        await gate.waitForArrival()
        await host.setModel(id: "org/model-a", generation: 2)
        await gate.open()
        await #expect(throws: LabsCampaignError.receiptRejected(.stale)) { _ = try await staleTask.value }
        let snapGen2 = await actor.snapshot(principal: principal)
        #expect(snapGen2.modelQuality.modelGeneration == 2 && snapGen2.modelQuality.arenaRuns.isEmpty)
    }

    @Test("M24: Parent journal vault survives Campaigns to Quests switch and clears on account switch or auth loss")
    @MainActor
    func journalVaultSurvivesChildSwitchAndIsolatesAccounts() async throws {
        let vault = LabsCampaignJournalVault()
        let snapA = Wave21FinalFixtures.makeSnapshot(principalID: "pA", board: LabsBoardSession(sessionID: "b-a", kind: .chess))
        let snapB = Wave21FinalFixtures.makeSnapshot(principalID: "pB", board: LabsBoardSession(sessionID: "b-b", kind: .chess))
        let clientA = LabsCampaignClient(endpoint: .loopback(port: 8080, token: key), transport: LabsCampaignTransport { _ in (try JSONEncoder().encode(snapA), 200) })
        let clientB = LabsCampaignClient(endpoint: .loopback(port: 8080, token: key), transport: LabsCampaignTransport { _ in (try JSONEncoder().encode(snapB), 200) })

        let store1 = LabsCampaignBoardStore(client: clientA, journalVault: vault)
        await store1.refresh()
        store1.hypothesisDraft = "Control center"
        store1.runSummaryDraft = "2-ply verified"
        store1.takeawayDraft = "Tempo kept"
        let note = try store1.saveJournalEntry(timestampMs: 50)

        let store2 = LabsCampaignBoardStore(client: clientA, journalVault: vault)
        await store2.refresh()
        #expect(store2.journalEntries.contains(note))

        let storeB = LabsCampaignBoardStore(client: clientB, journalVault: vault)
        await storeB.refresh()
        #expect(storeB.journalEntries.isEmpty)

        storeB.hypothesisDraft = "B note"
        storeB.runSummaryDraft = "B run"
        storeB.takeawayDraft = "B takeaway"
        _ = try storeB.saveJournalEntry(timestampMs: 60)
        let denied = LabsCampaignClient(endpoint: .loopback(port: 8080, token: key), transport: LabsCampaignTransport { _ in (Data(), 403) })
        let storeDenied = LabsCampaignBoardStore(client: denied, journalVault: vault)
        await storeDenied.refresh()
        let storeBAfter = LabsCampaignBoardStore(client: clientB, journalVault: vault)
        await storeBAfter.refresh()
        #expect(storeBAfter.journalEntries.isEmpty)
    }

    @Test("M25: Delayed GET for A never overwrites selected B and stale rev n never regresses rev n+1")
    @MainActor
    func refreshChecksCapturedBoardAndRevision() async throws {
        let gateA = AsyncGate()
        let snapA = Wave21FinalFixtures.makeSnapshot(principalID: "pA", board: LabsBoardSession(sessionID: "board-a", kind: .chess))
        let clientA = LabsCampaignClient(endpoint: .loopback(port: 8080, token: key), transport: LabsCampaignTransport { _ in
            await gateA.enterAndWaitForRelease()
            return (try JSONEncoder().encode(snapA), 200)
        })
        let store = LabsCampaignBoardStore(client: clientA)
        let delayedA = Task { await store.refresh() }
        await gateA.waitForArrival()
        store.switchBoardKind(.draughts)
        await gateA.open()
        await delayedA.value
        #expect(store.board.kind == .draughts && store.snapshot?.principal.principalID == "pA")

        let gateRev = StateGateController()
        let staleBoard = LabsBoardSession(sessionID: "board-s", kind: .chess)
        let snapStale = Wave21FinalFixtures.makeSnapshot(principalID: "pA", board: staleBoard)
        let clientRev = LabsCampaignClient(endpoint: .loopback(port: 8080, token: key), transport: LabsCampaignTransport { req in
            if req.url?.path.hasSuffix("/state") == true {
                await gateRev.waitIfArmed()
                return (try JSONEncoder().encode(snapStale), 200)
            }
            let body = try JSONDecoder().decode(LabsBoardMoveRequest.self, from: req.httpBody ?? Data())
            var next = LabsBoardSession(sessionID: body.sessionID, kind: .chess)
            let applied = try next.applyMove(body.move, expectedRevision: body.expectedRevision)
            return (try JSONEncoder().encode(LabsBoardMoveResponse(session: next, appliedMove: applied)), 200)
        })
        await store.reconnect(client: clientRev)
        #expect(store.board.sessionID == "board-s" && store.board.revision == 0)

        await gateRev.arm()
        let staleTask = Task { await store.refresh() }
        await gateRev.waitForArrival()
        await store.submitMove(LabsBoardMove(from: LabsBoardCoord(row: 6, col: 4), to: LabsBoardCoord(row: 4, col: 4)))
        #expect(store.board.revision == 1)
        await gateRev.open()
        await staleTask.value
        #expect(store.board.sessionID == "board-s" && store.board.revision == 1)
    }
}

extension LabsCampaignWave21FinalTests {
    @Test("M29 & H88: Superseded refresh clears isLoading and 403 auth loss does not bump autoLoadKey")
    @MainActor
    func supersededRefreshAndAuthLossAutoLoadKey() async throws {
        let gate = AsyncGate()
        let snap = Wave21FinalFixtures.makeSnapshot(principalID: "pA", board: LabsBoardSession(sessionID: "b1", kind: .chess))
        let client = LabsCampaignClient(endpoint: .loopback(port: 8080, token: key), transport: LabsCampaignTransport { req in
            if req.url?.path.hasSuffix("/state") == true {
                await gate.enterAndWaitForRelease()
                return (try JSONEncoder().encode(snap), 200)
            }
            let body = try JSONDecoder().decode(LabsBoardMoveRequest.self, from: req.httpBody ?? Data())
            var next = LabsBoardSession(sessionID: body.sessionID, kind: .chess)
            let applied = try next.applyMove(body.move, expectedRevision: body.expectedRevision)
            return (try JSONEncoder().encode(LabsBoardMoveResponse(session: next, appliedMove: applied)), 200)
        })
        let store = LabsCampaignBoardStore(client: client)
        let keyBefore = store.autoLoadKey
        let refreshTask = Task { await store.refresh() }
        await gate.waitForArrival()
        #expect(store.isLoading)
        await store.submitMove(LabsBoardMove(from: LabsBoardCoord(row: 6, col: 4), to: LabsBoardCoord(row: 4, col: 4)))
        await gate.open()
        await refreshTask.value
        #expect(!store.isLoading)

        let denied = LabsCampaignClient(endpoint: .loopback(port: 8080, token: key), transport: LabsCampaignTransport { _ in (Data(), 403) })
        await store.reconnect(client: denied)
        let keyAfterDeny = store.autoLoadKey
        #expect(!store.isAuthorized && !store.isLoading)
        #expect(keyAfterDeny != keyBefore)
        await store.loadIfNeeded()
        await store.refresh()
        #expect(store.autoLoadKey == keyAfterDeny && !store.isAuthorized && !store.isLoading)

        let fetchCount = H46TestCounter()
        let counted = LabsCampaignClient(endpoint: .loopback(port: 8080, token: key), transport: LabsCampaignTransport { _ in
            await fetchCount.increment()
            return (try JSONEncoder().encode(snap), 200)
        })
        await store.reconnect(client: counted)
        await store.loadIfNeeded()
        #expect(await fetchCount.value == 1)
    }

    @Test("H89/H90/H91/M30: SimplePromotionSource keeps requiredModelID separate from local Compose source")
    func labsGraduationBindsModelIdentity() throws {
        let payload = LabsGraduationPayload(
            campaign: .grandmastersForge,
            presetID: "labs-grandmastersForge-macaq-4bit",
            targetModeRawValue: "simple",
            quantizationTag: "macaq-4bit",
            artifactTags: ["gf-chess-solver"],
            totalXP: 100
        ).bound(toModelID: "org/A")
        let source = SimplePromotionSource.labs(payload)
        #expect(source.preset == .compose(name: "labs-grandmastersForge-macaq-4bit", source: nil, requiredModelID: "org/A"))
        let modelB = ComposeInfo.Model(name: "lm", source: "org/B", keep: "always", state: "ready", spentToday: nil, limit: nil, refusal: nil)
        let liveB = ComposeInfo(name: "labs-grandmastersForge-macaq-4bit", pipelines: ["default"], models: [modelB], spentToday: 0)
        #expect(throws: SimpleSelectionProblem.self) {
            _ = try liveB.simplePreset(for: "org/B", named: "labs-grandmastersForge-macaq-4bit", source: nil, requiredModelID: "org/A")
        }
        let modelA = ComposeInfo.Model(name: "lm", source: "org/A", keep: "always", state: "ready", spentToday: nil, limit: nil, refusal: nil)
        let liveA = ComposeInfo(name: "labs-grandmastersForge-macaq-4bit", pipelines: ["default"], models: [modelA], spentToday: 0)
        #expect(try liveA.simplePreset(for: "org/A", named: "labs-grandmastersForge-macaq-4bit", source: nil, requiredModelID: "org/A") == "labs-grandmastersForge-macaq-4bit")
        #expect(throws: SimpleSelectionProblem.self) {
            _ = try liveA.simplePreset(for: "local", named: "labs-grandmastersForge-macaq-4bit", source: nil, requiredModelID: "local")
        }
        for localName in ["local", "LOCAL", " Local "] {
            #expect(throws: SimpleSelectionProblem.unavailable) {
                _ = try liveA.simplePreset(for: localName, named: "labs-grandmastersForge-macaq-4bit", source: nil, requiredModelID: "org/A")
            }
        }
        let localModel = ComposeInfo.Model(name: "lm", source: "/models/local-gemma", keep: "always", state: "ready", spentToday: nil, limit: nil, refusal: nil)
        let liveLocal = ComposeInfo(name: "live-local", pipelines: ["default"], models: [localModel], spentToday: 0)
        #expect(try liveLocal.simplePreset(for: "local", named: "live-local", source: "/models/local-gemma") == "live-local")
    }

    @Test("H92: SimpleSelectionClient rejects local model for requiredModelID before fetching compose or posting preview")
    func h92ClientRejectsLocalBeforeComposeAndPreview() async throws {
        let composeHits = H46TestCounter()
        let previewHits = H46TestCounter()
        let router = Router()
        router.get("/v1/models/current") { _, _ in
            WebAdminController.textResponse(
                #"{"display_name":"/models/local-a","is_ready":true}"#, contentType: "application/json", cacheControl: "no-store"
            )
        }
        router.get("/v1/compose") { _, _ in
            await composeHits.increment()
            return WebAdminController.textResponse(
                #"{"name":"labs-grandmastersForge-macaq-4bit","pipelines":["default"],"spent_today":0,"models":[{"name":"lm","source":"org/A","keep":"always","state":"ready"}]}"#,
                contentType: "application/json", cacheControl: "no-store"
            )
        }
        router.post("/admin/api/simple/selection") { _, _ in
            await previewHits.increment()
            return Response(status: .internalServerError)
        }
        try await Application(router: router, server: BasaltHTTPServer.http1()).test(.live) { live in
            let port = try #require(live.port)
            let base = try #require(URL(string: "http://localhost:\(port)"))
            let session = URLSession.isolated
            defer { session.invalidateAndCancel() }
            let client = try #require(SimpleSelectionClient(EngineEndpoint(base: base, token: "fixture"), epoch: 1, session: session))
            let state = SimpleSelectionState(version: "empty", current: nil, previous: nil, canRollback: false)
            await #expect(throws: SimpleSelectionProblem.unavailable) {
                _ = try await client.preview(.compose(name: "labs-grandmastersForge-macaq-4bit", source: nil, requiredModelID: "org/A"), from: state)
            }
        }
        #expect(await composeHits.value == 0)
        #expect(await previewHits.value == 0)
    }
}

private actor H46TestCounter {
    var value = 0
    func increment() { value += 1 }
}
