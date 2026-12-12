import BasaltEnvs
import BasaltSolver
import BasaltSolverMLX
import Foundation
import Testing

@Suite("TS-21 Lichess Bot API v2 Client, Policy, Chess960 Replay, and Solver Match Runner")
struct LichessBotClientTests {
    @Test("li_token resolution prefers li_token, falls back to LI_TOKEN, and fails closed when missing or empty")
    func tokenResolutionAndRedaction() throws {
        #expect(try LichessSecretRedactor.resolveToken(environment: ["li_token": " lip_abc123 ", "LI_TOKEN": "lip_other"]) == "lip_abc123")
        #expect(try LichessSecretRedactor.resolveToken(environment: ["LI_TOKEN": "lip_fallback"]) == "lip_fallback")
        #expect(throws: LichessTokenError.missingToken) {
            _ = try LichessSecretRedactor.resolveToken(environment: [:])
        }
        #expect(throws: LichessTokenError.emptyToken) {
            _ = try LichessSecretRedactor.resolveToken(environment: ["li_token": "   \n"])
        }

        let secret = "lip_super_secret_token_987"
        let scrubbed = LichessSecretRedactor.redact("Authorization: Bearer \(secret) failed for \(secret)", token: secret)
        #expect(!scrubbed.contains(secret))
        #expect(scrubbed.contains("[REDACTED]"))
    }

    @Test("NDJSON parser decodes event and game streams cleanly and skips keepalive or unknown types")
    func ndjsonDecodingAndResilience() throws {
        #expect(try LichessNDJSONParser.decodeStreamEvent(line: "   ") == nil)
        #expect(try LichessNDJSONParser.decodeGameEvent(line: "") == nil)

        let challengeLine = #"{"type":"challenge","challenge":{"id":"ch1","challenger":{"id":"stockbot","name":"StockBot","title":"BOT","rating":1900},"variant":{"key":"chess960"},"rated":false,"timeControl":{"type":"clock","limit":180,"increment":2}}}"#
        let ev1 = try LichessNDJSONParser.decodeStreamEvent(line: challengeLine)
        guard case .challenge(let ch) = ev1 else {
            Issue.record("Expected challenge event")
            return
        }
        #expect(ch.id == "ch1")
        #expect(ch.challenger.isBot)
        #expect(ch.variant.variantKey == .chess960)
        #expect(ch.timeControl.limit == 180)

        let startLine = #"{"type":"gameStart","game":{"gameId":"gm42","color":"white","isMyTurn":true,"opponent":{"id":"opp","username":"OppBot","rating":1800}}}"#
        let ev2 = try LichessNDJSONParser.decodeStreamEvent(line: startLine)
        guard case .gameStart(let summary) = ev2 else {
            Issue.record("Expected gameStart event")
            return
        }
        #expect(summary.resolvedGameId == "gm42")

        let unknownEv = try LichessNDJSONParser.decodeStreamEvent(line: #"{"type":"futureEvent"}"#)
        #expect(unknownEv == .unknown("futureEvent"))

        let gameFullLine = #"{"type":"gameFull","id":"gm42","variant":{"key":"standard"},"clock":{"initial":60000,"increment":0},"rated":false,"white":{"id":"mybot","name":"MyBot","title":"BOT"},"black":{"id":"opp","name":"OppBot","title":"BOT"},"initialFen":"startpos","state":{"moves":"e2e4 e7e5","wtime":60000,"btime":60000,"winc":0,"binc":0,"status":"started"}}"#
        let g1 = try LichessNDJSONParser.decodeGameEvent(line: gameFullLine)
        guard case .gameFull(let full) = g1 else {
            Issue.record("Expected gameFull event")
            return
        }
        #expect(full.state.moveList == ["e2e4", "e7e5"])
        #expect(full.state.isOngoing)

        let chat = try LichessNDJSONParser.decodeGameEvent(line: #"{"type":"chatLine","username":"opp","text":"gl","room":"player"}"#)
        #expect(chat == .chatLine(username: "opp", text: "gl", room: "player"))

        #expect(throws: LichessBotError.self) {
            _ = try LichessNDJSONParser.decodeStreamEvent(line: "{not-json")
        }
    }

    @Test("Challenge filter enforces botsOnly, variants, time controls, rating bounds, and maxConcurrent")
    func challengeAdmissionPolicy() throws {
        let tc1p0 = try LichessTimeControlSpec.parse("1+0")
        let tc3p2 = try LichessTimeControlSpec.parse("3+2")
        let tc60s = try LichessTimeControlSpec.parse("60s+0s")
        #expect(tc1p0 == tc60s)
        #expect(tc3p0Equals(tc3p2, 180, 2))

        var config = LichessChallengeFilterConfig(
            botsOnly: true,
            allowedVariants: [.standard, .chess960],
            allowedTimeControls: [tc1p0, tc3p2],
            maxConcurrentGames: 1
        )
        config.minChallengerRating = 1200
        config.maxChallengerRating = 2400
        let validChallenge = makeChallenge(id: "c1", challengerTitle: "BOT", rating: 1700, variant: "chess960", limit: 180, inc: 2)
        #expect(LichessChallengePolicy.evaluate(challenge: validChallenge, activeGameCount: 0, selfUsername: "mybot", config: config) == .accept)
        #expect(LichessChallengePolicy.evaluate(challenge: validChallenge, activeGameCount: 1, selfUsername: "mybot", config: config) == .decline(reason: "later"))

        let humanChallenge = makeChallenge(id: "c2", challengerTitle: nil, rating: 1700, variant: "standard", limit: 60, inc: 0)
        #expect(LichessChallengePolicy.evaluate(challenge: humanChallenge, activeGameCount: 0, selfUsername: "mybot", config: config) == .decline(reason: "onlyBot"))

        let crazyChallenge = makeChallenge(id: "c3", challengerTitle: "BOT", rating: 1700, variant: "crazyhouse", limit: 60, inc: 0)
        #expect(LichessChallengePolicy.evaluate(challenge: crazyChallenge, activeGameCount: 0, selfUsername: "mybot", config: config) == .decline(reason: "variant"))

        let badTC = makeChallenge(id: "c4", challengerTitle: "BOT", rating: 1700, variant: "standard", limit: 600, inc: 5)
        #expect(LichessChallengePolicy.evaluate(challenge: badTC, activeGameCount: 0, selfUsername: "mybot", config: config) == .decline(reason: "timeControl"))

        let lowRated = makeChallenge(id: "c5", challengerTitle: "BOT", rating: 900, variant: "standard", limit: 60, inc: 0)
        #expect(LichessChallengePolicy.evaluate(challenge: lowRated, activeGameCount: 0, selfUsername: "mybot", config: config) == .decline(reason: "generic"))
    }

    @Test("Standard Chess and Chess960 replay handles initialFen, castling, and canonical action mapping")
    func standardAndChess960Replay() throws {
        let stdPos = try LichessPositionReconstructor.reconstructPosition(
            initialFen: "startpos",
            variant: .standard,
            moves: ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5", "e1g1"]
        )
        #expect(!stdPos.whiteToMove)
        #expect(!stdPos.isChess960)
        #expect(stdPos.boardPiece(atAbsoluteSquare: 6)?.kind == ChessPiece.king)
        #expect(stdPos.boardPiece(atAbsoluteSquare: 5)?.kind == ChessPiece.rook)

        let fen960 = "r3k2r/8/8/8/8/8/8/R3K2R w HAha - 0 1"
        let pos960 = try LichessPositionReconstructor.reconstructPosition(
            initialFen: fen960,
            variant: .chess960,
            moves: ["e1h1", "e8a8"]
        )
        #expect(pos960.isChess960)
        #expect(pos960.whiteToMove)
        #expect(pos960.boardPiece(atAbsoluteSquare: 6)?.kind == ChessPiece.king)
        #expect(pos960.boardPiece(atAbsoluteSquare: 5)?.kind == ChessPiece.rook)
        #expect(pos960.boardPiece(atAbsoluteSquare: 58)?.kind == ChessPiece.king)
        #expect(pos960.boardPiece(atAbsoluteSquare: 59)?.kind == ChessPiece.rook)

        let castleReady = try LichessPositionReconstructor.reconstructPosition(
            initialFen: fen960, variant: .chess960, moves: [])
        let kingSideCanonical = 4 * 73 + 2 * 7 + 1
        let chessAct = try #require(LichessPositionReconstructor.canonicalToChessAction(
            position: castleReady, canonicalAction: kingSideCanonical))
        let uci = try #require(LichessPositionReconstructor.legalUCI(position: castleReady, chessAction: chessAct))
        #expect(uci == "e1h1")

        #expect(throws: LichessBotError.self) {
            _ = try LichessPositionReconstructor.reconstructPosition(
                initialFen: "startpos", variant: .standard, moves: ["e2e5"])
        }
    }

    @Test("Mocked transport handles HTTP 429 Retry-After, BOT verification, and end-to-end game play with redacted scorecard")
    func mockedEndToEndGameAndRateLimit() async throws {
        let token = "lip_mock_secret_value_42"
        let tempDir = FileManager.default.temporaryDirectory.appending(path: "lichess-test-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tempDir) }
        let scorecardPath = tempDir.appending(path: "scorecard.jsonl").path

        let transport = MockLichessTransport(token: token)
        await transport.configureScriptedMatch()
        let sleepRecorder = SleepRecorder()

        let client = try LichessBotClient(
            baseURLString: "https://lichess.org",
            token: token,
            transport: transport,
            backoff: LichessBackoffPolicy(baseDelaySeconds: 0.05, maxDelaySeconds: 1.0, defaultRateLimitSeconds: 2, maxRetries: 2),
            sleep: { duration in await sleepRecorder.record(duration) }
        )

        let selector = FixedFirstLegalSelector()
        var sessionCfg = LichessMatchSessionConfig(
            filter: LichessChallengeFilterConfig(botsOnly: true, allowedVariants: [.standard, .chess960], maxConcurrentGames: 1),
            maxGames: 1,
            scorecardPath: scorecardPath
        )
        sessionCfg.modelId = "goodmai/basalt-ts-v3-solver"
        let runner = LichessBotRunner(
            client: client,
            moveSelector: selector,
            config: sessionCfg,
            tokenForRedaction: token,
            logHandler: { _ in }
        )

        let report = try await runner.runSession()
        #expect(report.account.username == "BasaltBot")
        #expect(report.account.isBot)
        #expect(report.acceptedChallenges == 1)
        #expect(report.declinedChallenges == 1)
        #expect(report.games.count == 1)
        #expect(report.games.first?.result == "win")
        #expect(report.games.first?.gameId == "g99")

        let recordedSleeps = await sleepRecorder.delays
        #expect(recordedSleeps.contains(.seconds(1)))

        let submittedMoves = await transport.submittedMoves
        #expect(submittedMoves.count == 1)
        #expect(submittedMoves.first?.gameId == "g99")

        let declinedIds = await transport.declinedChallengeIds
        #expect(declinedIds == ["ch_human"])

        let rawScorecard = try String(contentsOfFile: scorecardPath, encoding: .utf8)
        #expect(!rawScorecard.contains(token))
        #expect(rawScorecard.contains("g99"))
    }

    private func tc3p0Equals(_ spec: LichessTimeControlSpec, _ initSec: Int, _ incSec: Int) -> Bool {
        spec.initialSeconds == initSec && spec.incrementSeconds == incSec
    }

    private func makeChallenge(
        id: String,
        challengerTitle: String?,
        rating: Int?,
        variant: String,
        limit: Int,
        inc: Int
    ) -> LichessChallenge {
        LichessChallenge(
            id: id,
            challenger: LichessUserSummary(id: "u_\(id)", name: "User_\(id)", title: challengerTitle, rating: rating),
            variant: LichessVariantInfo(key: variant),
            rated: false,
            timeControl: LichessTimeControlInfo(type: "clock", limit: limit, increment: inc)
        )
    }
}

@Suite("TS-21 Lichess Bot Account Redaction & Solver Move Selection")
struct LichessBotSolverTests {
    @Test("LichessBotClient rejects non-BOT accounts and redacts secrets in HTTP errors")
    func nonBotAccountAndErrorRedaction() async throws {
        let token = "lip_private_leak_check"
        let transport = MockLichessTransport(token: token)
        await transport.setAccountResponse(status: 200, json: #"{"id":"human1","username":"HumanUser"}"#)
        let client = try LichessBotClient(
            token: token,
            transport: transport,
            backoff: LichessBackoffPolicy(maxRetries: 0),
            sleep: { _ in }
        )
        await #expect(throws: LichessBotError.notABotAccount(username: "HumanUser", title: nil)) {
            _ = try await client.verifyBotAccount()
        }

        await transport.setAccountResponse(status: 401, json: #"{"error":"invalid token \#(token)"}"#)
        do {
            _ = try await client.verifyBotAccount()
            Issue.record("Expected HTTP 401 error")
        } catch let err as LichessBotError {
            #expect(!err.description.contains(token))
            #expect(err.description.contains("[REDACTED]"))
        }
    }

    @Test("LichessSolverMoveSelector picks legal UCI moves on Standard Chess and Chess960 with synthetic actor")
    func syntheticSolverMoveSelection() async throws {
        var cfg = SolverModelConfig(spec: UnifiedSolverToken.boardSpec)
        cfg.latentDimensions = 32
        cfg.operatorDimensions = 16
        cfg.attentionHeads = 2
        let actor = SolverLatentActor(modelConfig: cfg, ksClusters: 8, koClusters: 8, condLayers: 1, goalLayers: 1, seed: 7)
        let selector = LichessSolverMoveSelector(actor: actor, depthConfig: DepthRegulatorConfig(), maxDepthBinCap: 1)

        let stdPos = Chess()
        let stdState = LichessGameStatePayload(
            moves: "", wtime: 60_000, btime: 60_000, winc: 0, binc: 0, status: "started")
        let stdChoice = try await selector.selectMove(for: LichessMoveRequest(
            gameId: "std1", position: stdPos, state: stdState,
            clockConfig: LichessGameClock(initial: 60_000, increment: 0), botIsWhite: true, ply: 0))
        #expect(stdPos.legalMovesUCI.map(\.uci).contains(stdChoice.uci))

        let pos960 = try Chess(fischerRandomIndex: 284)
        let choice960 = try await selector.selectMove(for: LichessMoveRequest(
            gameId: "c960", position: pos960, state: stdState,
            clockConfig: LichessGameClock(initial: 60_000, increment: 0), botIsWhite: true, ply: 0))
        #expect(pos960.legalMovesUCI.map(\.uci).contains(choice960.uci))
        await selector.releaseResources()
    }
}

@Suite("TS-21 Lichess Auto-Match & Outgoing Challenge Lifecycle")
struct LichessOutgoingResilienceTests {
    private func okChallenge(_ id: String) -> LichessHTTPResponse {
        LichessHTTPResponse(statusCode: 200, body: Data(#"{"id":"\#(id)","status":"created"}"#.utf8))
    }

    @Test("Auto-match skips HTTP 400 bot.vsBot.day and HTTP 429 candidates, succeeds on next bot, and throws if all fail")
    func autoMatchSkipsRateLimitedCandidates() async throws {
        let transport = MockLichessTransport(token: "lip_automatch_secret")
        await transport.configureOutgoing(
            onlineBots: [("basaltbot", false), ("disabled_bot", true), ("maia1", false), ("sargon-1ply", false), ("maia2", false)],
            responses: [
                "maia1": LichessHTTPResponse(statusCode: 400, body: Data(#"{"error":{"bot.vsBot.day":"100 games/day limit"}}"#.utf8)),
                "sargon-1ply": LichessHTTPResponse(statusCode: 429, headers: ["retry-after": "1"], body: Data("rate limit".utf8)),
                "maia2": okChallenge("ch_maia2"),
            ],
            reactions: ["maia2": [#"{"type":"gameStart","game":{"gameId":"ch_maia2","color":"white"}}"#]],
            games: ["ch_maia2": "maia2"]
        )
        let config = LichessMatchSessionConfig(autoMatchCount: 1, maxGames: 1, scorecardPath: nil)
        let report = try await runScriptedSession(
            token: "lip_automatch_secret", transport: transport, config: config, sleep: { _ in try await suspendUntilCancelled() })
        #expect(report.games.count == 1)
        #expect(report.games.first?.gameId == "ch_maia2")
        #expect(await transport.challengedUsers == ["maia1", "sargon-1ply", "maia2"])
        #expect((await transport.lastOnlineBotsLimit ?? 0) >= 25)

        let failTransport = MockLichessTransport(token: "lip_automatch_secret")
        await failTransport.configureOutgoing(
            onlineBots: [("maia1", false), ("sargon-1ply", false)],
            responses: [
                "maia1": LichessHTTPResponse(statusCode: 400, body: Data(#"{"error":{"bot.vsBot.day":"100 games/day limit"}}"#.utf8)),
                "sargon-1ply": LichessHTTPResponse(statusCode: 400, body: Data(#"{"error":"cannot challenge"}"#.utf8)),
            ]
        )
        await #expect(throws: LichessBotError.self) {
            _ = try await runScriptedSession(token: "lip_automatch_secret", transport: failTransport, config: config)
        }
        #expect(await failTransport.challengedUsers == ["maia1", "sargon-1ply"])
    }

    @Test("Declined outgoing challenge advances auto-match to next bot and exits cleanly when single challenge-bot declines")
    func outgoingChallengeDeclinedAdvancesAndExitsCleanly() async throws {
        let transport = MockLichessTransport(token: "lip_decline_secret")
        await transport.configureOutgoing(
            onlineBots: [("maia3", false), ("maia4", false)],
            responses: ["maia3": okChallenge("ch_decline"), "maia4": okChallenge("ch_maia4")],
            reactions: [
                "maia3": [
                    MockLichessTransport.challengeEventLine(type: "challengeCanceled", id: "unrelated_id"),
                    MockLichessTransport.challengeEventLine(type: "challengeDeclined", id: "ch_decline"),
                ],
                "maia4": [#"{"type":"gameStart","game":{"gameId":"ch_maia4","color":"white"}}"#],
            ],
            games: ["ch_maia4": "maia4"]
        )
        let report = try await runScriptedSession(
            token: "lip_decline_secret", transport: transport,
            config: LichessMatchSessionConfig(autoMatchCount: 1, maxGames: 1, scorecardPath: nil),
            sleep: { _ in try await suspendUntilCancelled() })
        #expect(report.games.count == 1)
        #expect(report.games.first?.gameId == "ch_maia4")
        #expect(await transport.challengedUsers == ["maia3", "maia4"])

        let singleTransport = MockLichessTransport(token: "lip_decline_secret")
        await singleTransport.configureOutgoing(
            responses: ["maia3": okChallenge("ch_only")],
            reactions: ["maia3": [MockLichessTransport.challengeEventLine(type: "challengeDeclined", id: "ch_only")]]
        )
        let emptyReport = try await runScriptedSession(
            token: "lip_decline_secret", transport: singleTransport,
            config: LichessMatchSessionConfig(challengeBot: "maia3", maxGames: 1, scorecardPath: nil),
            sleep: { _ in try await suspendUntilCancelled() })
        #expect(emptyReport.games.isEmpty)
        #expect(await singleTransport.challengedUsers == ["maia3"])
    }

    @Test("Outgoing challenge timeout cancels best-effort and advances to next bot or exits cleanly without hanging")
    func outgoingChallengeTimeoutCancelsAndExitsCleanly() async throws {
        let transport = MockLichessTransport(token: "lip_timeout_secret")
        await transport.configureOutgoing(
            onlineBots: [("ghost_bot", false), ("maia5", false)],
            responses: ["ghost_bot": okChallenge("ch_ghost"), "maia5": okChallenge("ch_live")],
            reactions: ["maia5": [#"{"type":"gameStart","game":{"gameId":"ch_live","color":"white"}}"#]],
            games: ["ch_live": "maia5"]
        )
        let sleeper = ControlledTimeoutSleeper(immediateTriggers: 1)
        var autoConfig = LichessMatchSessionConfig(autoMatchCount: 1, maxGames: 1, scorecardPath: nil)
        autoConfig.outgoingChallengeTimeout = .seconds(15)
        let report = try await runScriptedSession(
            token: "lip_timeout_secret", transport: transport, config: autoConfig, sleep: { try await sleeper.sleep(for: $0) })
        #expect(report.games.count == 1)
        #expect(report.games.first?.gameId == "ch_live")
        #expect(await transport.challengedUsers == ["ghost_bot", "maia5"])
        #expect(await transport.canceledChallengeIds == ["ch_ghost"])
        #expect(await sleeper.requestedDurations.first == .seconds(15))

        let singleTransport = MockLichessTransport(token: "lip_timeout_secret")
        await singleTransport.configureOutgoing(responses: ["ghost_only": okChallenge("ch_404")], cancelStatus: 404)
        let singleSleeper = ControlledTimeoutSleeper(immediateTriggers: 1)
        var singleConfig = LichessMatchSessionConfig(challengeBot: "ghost_only", maxGames: 1, scorecardPath: nil)
        singleConfig.outgoingChallengeTimeout = .seconds(12)
        let timedOutReport = try await runScriptedSession(
            token: "lip_timeout_secret", transport: singleTransport, config: singleConfig,
            sleep: { try await singleSleeper.sleep(for: $0) })
        #expect(timedOutReport.games.isEmpty)
        #expect(await singleTransport.canceledChallengeIds == ["ch_404"])
    }

    private func runScriptedSession(
        token: String, transport: MockLichessTransport, config: LichessMatchSessionConfig,
        sleep: @escaping @Sendable (Duration) async throws -> Void = { _ in }
    ) async throws -> LichessSessionReport {
        let client = try LichessBotClient(
            token: token, transport: transport, backoff: LichessBackoffPolicy(maxRetries: 0), sleep: { _ in })
        let runner = LichessBotRunner(
            client: client, moveSelector: FixedFirstLegalSelector(), config: config,
            tokenForRedaction: token, sleep: sleep, logHandler: { _ in })
        return try await runner.runSession()
    }
}

private func suspendUntilCancelled() async throws {
    let gate = CancelGate()
    try await withTaskCancellationHandler { try await gate.wait() } onCancel: { Task { await gate.cancel() } }
}

private actor CancelGate {
    private var continuation: CheckedContinuation<Void, any Error>?
    private var cancelled = false

    func wait() async throws {
        if cancelled { throw CancellationError() }
        try await withCheckedThrowingContinuation { (cont: CheckedContinuation<Void, any Error>) in
            if cancelled { cont.resume(throwing: CancellationError()) } else { continuation = cont }
        }
    }

    func cancel() {
        cancelled = true
        continuation?.resume(throwing: CancellationError())
        continuation = nil
    }
}

private actor ControlledTimeoutSleeper {
    private var remainingImmediate: Int
    private(set) var requestedDurations: [Duration] = []

    init(immediateTriggers: Int) { self.remainingImmediate = immediateTriggers }

    func sleep(for duration: Duration) async throws {
        requestedDurations.append(duration)
        if remainingImmediate > 0 { remainingImmediate -= 1; return }
        try await suspendUntilCancelled()
    }
}

private struct FixedFirstLegalSelector: LichessMoveSelector {
    func selectMove(for request: LichessMoveRequest) async throws -> LichessMoveChoice {
        guard let first = request.position.legalMovesUCI.first?.uci else {
            throw LichessBotError.invalidPosition("no legal move")
        }
        return LichessMoveChoice(uci: first, elapsedMs: 1.5)
    }
}

private actor SleepRecorder {
    var delays: [Duration] = []

    func record(_ delay: Duration) {
        delays.append(delay)
    }
}

private actor MockLichessTransport: LichessTransport {
    private let expectedToken: String
    private var accountStatus = 200
    private var accountJSON = #"{"id":"basaltbot","username":"BasaltBot","title":"BOT"}"#
    private var eventStreamCalls = 0
    private var eventLines: [String] = []
    private var keepEventStreamOpen = false
    private var openEventContinuation: AsyncThrowingStream<String, Error>.Continuation?
    private var gameLinesById: [String: [String]] = [:]
    private var onlineBotsNDJSON = ""
    private var challengeResponses: [String: LichessHTTPResponse] = [:]
    private var eventsOnChallengeCreated: [String: [String]] = [:]
    private var cancelChallengeStatus = 200
    private var return429OnFirstMove = false
    private(set) var submittedMoves: [(gameId: String, uci: String)] = []
    private(set) var declinedChallengeIds: [String] = []
    private(set) var canceledChallengeIds: [String] = []
    private(set) var challengedUsers: [String] = []
    private(set) var lastOnlineBotsLimit: Int?

    init(token: String) {
        self.expectedToken = token
    }

    func setAccountResponse(status: Int, json: String) {
        accountStatus = status
        accountJSON = json
    }

    func configureScriptedMatch() {
        return429OnFirstMove = true
        eventLines = [
            "",
            #"{"type":"challenge","challenge":{"id":"ch_human","challenger":{"id":"human","name":"Human"},"variant":{"key":"standard"},"rated":false,"timeControl":{"type":"clock","limit":60,"increment":0}}}"#,
            #"{"type":"challenge","challenge":{"id":"ch_bot","challenger":{"id":"oppbot","name":"OppBot","title":"BOT","rating":1600},"variant":{"key":"chess960"},"rated":false,"timeControl":{"type":"clock","limit":60,"increment":0}}}"#,
            #"{"type":"gameStart","game":{"gameId":"g99","color":"white"}}"#,
        ]
        gameLinesById["g99"] = Self.makeQuickMateLines(gameId: "g99", opponent: "OppBot", variant: "chess960")
    }

    func configureOutgoing(
        onlineBots: [(String, Bool)] = [],
        responses: [String: LichessHTTPResponse] = [:],
        reactions: [String: [String]] = [:],
        games: [String: String] = [:],
        cancelStatus: Int = 200
    ) {
        keepEventStreamOpen = true
        cancelChallengeStatus = cancelStatus
        onlineBotsNDJSON = onlineBots.map { name, disabled in
            let extra = disabled ? #","disabled":true"# : ""
            return #"{"id":"\#(name.lowercased())","username":"\#(name)","title":"BOT"\#(extra)}"#
        }.joined(separator: "\n")
        challengeResponses = responses
        eventsOnChallengeCreated = reactions
        for (gameId, opp) in games {
            gameLinesById[gameId] = Self.makeQuickMateLines(gameId: gameId, opponent: opp, variant: "standard")
        }
    }

    func data(for request: URLRequest) async throws -> LichessHTTPResponse {
        guard (request.value(forHTTPHeaderField: "Authorization") ?? "") == "Bearer \(expectedToken)" else {
            return LichessHTTPResponse(statusCode: 401, body: Data("unauthorized".utf8))
        }
        let path = request.url?.path ?? ""
        if path == "/api/account" {
            return LichessHTTPResponse(statusCode: accountStatus, body: Data(accountJSON.utf8))
        }
        if path == "/api/bot/online" {
            lastOnlineBotsLimit = request.url?.query?.split(separator: "=").last.flatMap { Int($0) }
            return LichessHTTPResponse(statusCode: 200, body: Data(onlineBotsNDJSON.utf8))
        }
        if path.hasPrefix("/api/challenge/") { return handleChallengeRequest(path: path) }
        if path.hasPrefix("/api/bot/game/") && path.contains("/move/") {
            if return429OnFirstMove {
                return429OnFirstMove = false
                return LichessHTTPResponse(statusCode: 429, headers: ["retry-after": "1"], body: Data("slow down".utf8))
            }
            let comps = path.split(separator: "/")
            if comps.count >= 6 { submittedMoves.append((gameId: String(comps[3]), uci: String(comps[5]))) }
        }
        return LichessHTTPResponse(statusCode: 200, body: Data(#"{"ok":true}"#.utf8))
    }

    func lineStream(for request: URLRequest) async throws -> (
        statusCode: Int, headers: [String: String], lines: AsyncThrowingStream<String, Error>
    ) {
        let path = request.url?.path ?? ""
        if path == "/api/stream/event" {
            eventStreamCalls += 1
            let initial = eventStreamCalls == 1 ? eventLines : []
            eventLines = []
            let (stream, continuation) = AsyncThrowingStream<String, Error>.makeStream()
            for line in initial { continuation.yield(line) }
            if keepEventStreamOpen {
                openEventContinuation = continuation
            } else {
                continuation.finish()
            }
            return (200, [:], stream)
        }
        let payload = gameLinesById[path.split(separator: "/").last.map(String.init) ?? ""] ?? []
        let stream = AsyncThrowingStream<String, Error> { cont in
            for line in payload { cont.yield(line) }
            cont.finish()
        }
        return (200, [:], stream)
    }

    private func handleChallengeRequest(path: String) -> LichessHTTPResponse {
        let comps = path.split(separator: "/")
        if path.hasSuffix("/decline"), comps.count >= 3 { declinedChallengeIds.append(String(comps[2])) }
        else if path.hasSuffix("/cancel"), comps.count >= 3 {
            canceledChallengeIds.append(String(comps[2]))
            return LichessHTTPResponse(statusCode: cancelChallengeStatus, body: Data(#"{"ok":true}"#.utf8))
        } else if !path.hasSuffix("/accept"), comps.count == 3 {
            let user = String(comps[2])
            challengedUsers.append(user)
            let resp = challengeResponses[user] ?? LichessHTTPResponse(statusCode: 404, body: Data("unknown".utf8))
            if (200 ... 299).contains(resp.statusCode), let reactions = eventsOnChallengeCreated[user] {
                for line in reactions {
                    if let cont = openEventContinuation { cont.yield(line) } else { eventLines.append(line) }
                }
            }
            return resp
        }
        return LichessHTTPResponse(statusCode: 200, body: Data(#"{"ok":true}"#.utf8))
    }

    static func challengeEventLine(type: String, id: String) -> String {
        #"{"type":"\#(type)","challenge":{"id":"\#(id)","challenger":{"id":"basaltbot","name":"BasaltBot","title":"BOT"},"variant":{"key":"standard"},"rated":false,"timeControl":{"type":"clock","limit":60,"increment":0}}}"#
    }

    private static func makeQuickMateLines(gameId: String, opponent: String, variant: String) -> [String] {
        [
            #"{"type":"gameFull","id":"\#(gameId)","variant":{"key":"\#(variant)"},"clock":{"initial":60000,"increment":0},"rated":false,"white":{"id":"basaltbot","name":"BasaltBot","title":"BOT"},"black":{"id":"\#(opponent.lowercased())","name":"\#(opponent)","title":"BOT"},"initialFen":"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1","state":{"moves":"","wtime":60000,"btime":60000,"winc":0,"binc":0,"status":"started"}}"#,
            #"{"type":"gameState","moves":"a2a3","wtime":59500,"btime":60000,"winc":0,"binc":0,"status":"started"}"#,
            #"{"type":"gameState","moves":"a2a3 a7a6","wtime":59500,"btime":59000,"winc":0,"binc":0,"status":"mate","winner":"white"}"#,
        ]
    }
}
