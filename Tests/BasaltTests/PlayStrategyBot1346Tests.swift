@testable import BasaltCLI
import BasaltCore
import BasaltEnvs
@testable import BasaltSolver
import Foundation
import Testing

@Suite("F8 #1346 PlayStrategy.org Bot API, Draughts/Backgammon Wire Codecs, Runner, and UCI Bridge")
struct PlayStrategyBot1346Tests {
    @Test("Token resolution follows ps_token -> PS_TOKEN -> PLAYSTRATEGY_TOKEN and redacts secrets")
    func tokenResolutionAndRedaction() throws {
        let env1 = BasaltEnvironment([
            "ps_token": " ps_primary ",
            "PS_TOKEN": "ps_upper",
            "PLAYSTRATEGY_TOKEN": "ps_full",
        ])
        #expect(env1.playStrategyToken == "ps_primary")
        let summary = env1.redactedSummary()
        #expect(summary["ps_token"] == "[REDACTED]")
        #expect(summary["PS_TOKEN"] == "[REDACTED]")
        #expect(summary["PLAYSTRATEGY_TOKEN"] == "[REDACTED]")

        #expect(BasaltEnvironment(["PS_TOKEN": "ps_2", "PLAYSTRATEGY_TOKEN": "ps_3"]).playStrategyToken == "ps_2")
        #expect(BasaltEnvironment(["PLAYSTRATEGY_TOKEN": "ps_3"]).playStrategyToken == "ps_3")
        #expect(BasaltEnvironment([:]).playStrategyToken == nil)

        #expect(try PlayStrategySecretRedactor.resolveToken(environment: ["ps_token": " tok1 ", "PS_TOKEN": "tok2"]) == "tok1")
        #expect(try PlayStrategySecretRedactor.resolveToken(environment: ["PS_TOKEN": "tok2"]) == "tok2")
        #expect(try PlayStrategySecretRedactor.resolveToken(environment: ["PLAYSTRATEGY_TOKEN": "tok3"]) == "tok3")
        #expect(throws: PlayStrategyTokenError.missingToken) {
            _ = try PlayStrategySecretRedactor.resolveToken(environment: [:])
        }
        #expect(throws: PlayStrategyTokenError.emptyToken) {
            _ = try PlayStrategySecretRedactor.resolveToken(environment: ["ps_token": "   \n"])
        }

        let secret = "psp_secret_9911"
        let scrubbed = PlayStrategySecretRedactor.redact("Authorization: Bearer \(secret) body=\(secret)", token: secret)
        #expect(!scrubbed.contains(secret))
        #expect(scrubbed.contains("Bearer [REDACTED]"))
    }

    @Test("Draughts 10x10 and 8x8 UCI codec handles zero-padded squares, multi-jump chains, and FEN replay")
    func draughtsUCICodecAndMultiJump() throws {
        let quiet = try PlayStrategyDraughtsUCIMove.parse("3228", maxSquare: 50)
        #expect(quiet.squares == [32, 28])
        #expect(!quiet.isMultiJump)
        #expect(quiet.uci == "3228")

        let padded = try PlayStrategyDraughtsUCIMove(squares: [4, 9], maxSquare: 50)
        #expect(padded.uci == "0409")

        #expect(throws: PlayStrategyBotError.self) {
            _ = try PlayStrategyDraughtsUCIMove.parse("3251", maxSquare: 50)
        }
        #expect(throws: PlayStrategyBotError.self) {
            _ = try PlayStrategyDraughtsUCIMove.parse("323", maxSquare: 50)
        }

        let (afterOpening, hashes) = try PlayStrategyDraughtsCodec.reconstructDraughts100(
            initialFen: "startpos",
            moves: ["3228", "1722", "2817", "1122"]
        )
        #expect(afterOpening.firstPlayerToMove)
        #expect(hashes.count == 5)

        let multiJumpFEN = "W:W37:B32,22:H0:F1"
        let baseMulti = try PlayStrategyDraughtsCodec.parseDraughts100InitialPosition(multiJumpFEN)
        var viaFull = baseMulti
        try PlayStrategyDraughtsCodec.applyMove("372817", to: &viaFull)
        #expect(!viaFull.firstPlayerToMove)
        #expect(viaFull.displayPiece(atPDNSquare: 17)?.isWhite == true)
        #expect(viaFull.displayPiece(atPDNSquare: 32) == nil)
        #expect(viaFull.displayPiece(atPDNSquare: 22) == nil)

        var viaShort = baseMulti
        try PlayStrategyDraughtsCodec.applyMove("3717", to: &viaShort)
        #expect(viaShort.pdn == viaFull.pdn)

        let tlOpMoves = "3127 2024 3631 1722 4136 1117 3430 1520 4641 0611 2721 1726 3329 2433".split(separator: " ").map(String.init)
        let (tlBoard, _) = try PlayStrategyDraughtsCodec.reconstructDraughts100(
            initialFen: "startpos",
            moves: tlOpMoves + ["3928,2817,1706"]
        )
        #expect(!tlBoard.firstPlayerToMove)
        #expect(tlBoard.displayPiece(atPDNSquare: 6)?.isWhite == true)

        let tefMoves = "3127 1822 2718 1223 3429 2334 4029 1621 2923 1928 3223 1318 2312 0718 3631 1419 3127 2132 3728 2024 4137 1520 4641 1014 3732 0510 4540 1823 4034 2329 3423 1722 2817".split(separator: " ").map(String.init)
        let (tefBoard, _) = try PlayStrategyDraughtsCodec.reconstructDraughts100(
            initialFen: "startpos",
            moves: tefMoves + ["1928,2837,3746"]
        )
        #expect(tefBoard.firstPlayerToMove)

        let multiHopPayload = PlayStrategyGameStatePayload(moves: "3127 3928,2817,1706", status: "started")
        #expect(multiHopPayload.atomicMoveCount == 4)

        var cursor = baseMulti
        var actions: [Int] = []
        for _ in 0 ..< 4 {
            let res = DraughtsDeepSearch.search(cursor, config: DraughtsSearchConfig(maxDepth: 2, timeLimit: .milliseconds(50)))
            let act = try #require(res.bestAction)
            actions.append(act)
            if try cursor.step(act).sideToMoveChanged { break }
        }
        let encoded = try PlayStrategyDraughtsCodec.encodeTurn(from: baseMulti, actions: actions)
        #expect(encoded.uci == "372817")
        #expect(encoded.hopStrings == ["3728", "2817"])
        #expect(encoded.isMultiJump)

        let (checkersPos, _) = try PlayStrategyDraughtsCodec.reconstructCheckers(
            initialFen: "startpos",
            moves: ["0913", "2218"],
            blackMovesFirst: true
        )
        #expect(!checkersPos.firstPlayerToMove)
        #expect(checkersPos.displayPiece(atPDNSquare: 13)?.isWhite == false)
        #expect(checkersPos.displayPiece(atPDNSquare: 18)?.isWhite == true)
    }

    @Test("Backgammon 24-point bijection, all UCI actions, and FEN round-trip")
    func backgammonBijectionAndFEN() throws {
        let expectedKeys = [
            "l1", "k1", "j1", "i1", "h1", "g1", "f1", "e1", "d1", "c1", "b1", "a1",
            "a2", "b2", "c2", "d2", "e2", "f2", "g2", "h2", "i2", "j2", "k2", "l2",
        ]
        for (idx, key) in expectedKeys.enumerated() {
            let pt = try #require(PlayStrategyBackgammonPoint(index: idx))
            #expect(pt.key == key)
            #expect(PlayStrategyBackgammonPoint(key: key)?.index == idx)
            #expect(pt.relativePoint(for: .white) == idx + 1)
            #expect(pt.relativePoint(for: .black) == 24 - idx)
            #expect(PlayStrategyBackgammonPoint.fromRelativePoint(idx + 1, for: .white) == pt)
            #expect(PlayStrategyBackgammonPoint.fromRelativePoint(24 - idx, for: .black) == pt)
        }

        let wireTokens = ["roll", "5/2", "l2j2", "a1f1x", "s@l2", "s@e1x", "^l1", "1^l1", "endturn", "cubeo", "cubey", "cuben"]
        for tok in wireTokens {
            let parsed = try PlayStrategyBackgammonAction.parse(tok)
            #expect(parsed.uci == tok)
        }
        let altLift = try PlayStrategyBackgammonAction.parse("^1l1")
        #expect(altLift == .lift(from: try #require(PlayStrategyBackgammonPoint(key: "l1")), die: 1))

        let startEnv = try PlayStrategyBackgammonCodec.initialPosition(variant: .backgammon, initialFen: "startpos")
        let fen = PlayStrategyBackgammonCodec.formatFEN(startEnv)
        #expect(fen == "5S,3,3s,1,5s,4,2S/5s,3,3S,1,5S,4,2s[] w - 1")
        let parsedFEN = try PlayStrategyBackgammonCodec.initialPosition(variant: .backgammon, initialFen: fen)
        #expect(parsedFEN == startEnv)

        let nack = try PlayStrategyBackgammonCodec.initialPosition(variant: .nackgammon, initialFen: "startpos")
        #expect(nack.ownPoints[23] == 2 && nack.ownPoints[22] == 2 && nack.ownPoints[12] == 4)
    }
}

extension PlayStrategyBot1346Tests {
    @Test("Backgammon full turn replay, partial turn completion, cube policy, and bear-off finish")
    func backgammonTurnReplayCubeAndBearOff() throws {
        let startEnv = try PlayStrategyBackgammonCodec.initialPosition(variant: .backgammon, initialFen: "startpos")
        var bgTable = BackgammonTranspositionTable()
        let roll52 = try BackgammonDiceRoll(die1: 5, die2: 2)
        let searchRes = BackgammonExpectiminimax.search(
            position: startEnv, roll: roll52, config: BackgammonSearchConfig(plyDepth: 1), table: &bgTable
        )
        let wireTurn = try PlayStrategyBackgammonCodec.encodeWireMoves(searchRes.bestMove, sideToMove: .white)
        #expect(wireTurn.last == "endturn")
        #expect(wireTurn.count == searchRes.bestMove.steps.count + 1)

        let afterWhite = try PlayStrategyBackgammonCodec.reconstruct(
            variant: .backgammon,
            initialFen: "startpos",
            moves: ["roll", "5/2"] + wireTurn
        )
        #expect(afterWhite.phase == .awaitingRoll)
        #expect(afterWhite.env.sideToMove == .black)
        #expect(afterWhite.env == (try startEnv.applying(searchRes.bestMove, roll: roll52)))

        let partial = try PlayStrategyBackgammonCodec.reconstruct(
            variant: .backgammon,
            initialFen: "startpos",
            moves: ["5/2", wireTurn[0]]
        )
        let remaining = try PlayStrategyBackgammonCodec.remainingTurnMoves(
            for: partial, config: BackgammonSearchConfig(plyDepth: 1), table: &bgTable
        )
        #expect(remaining.last == "endturn")
        #expect(remaining.count == 2)

        let afterCube = try PlayStrategyBackgammonCodec.reconstruct(
            variant: .backgammon,
            initialFen: "startpos",
            moves: ["cubeo", "cubey"]
        )
        #expect(afterCube.env.doublingCube == 2)
        #expect(afterCube.cubeOwner == .black)
        #expect(afterCube.phase == .awaitingRoll)
        #expect(PlayStrategyCubePolicy.decideTake(env: startEnv, receiver: .black) == .cubeAccept)

        var bearOffOwn = [UInt8](repeating: 0, count: 24)
        var bearOffOpp = [UInt8](repeating: 0, count: 24)
        bearOffOwn[0] = 2
        bearOffOpp[23] = 2
        let bearSnap = BackgammonBoardSnapshot(
            variant: .shortBackgammon,
            ownPoints: bearOffOwn,
            oppPoints: bearOffOpp,
            counts: BackgammonBoardCounts(ownBar: 0, oppBar: 0, ownBorneOff: 13, oppBorneOff: 13)
        )
        let bearFEN = PlayStrategyBackgammonCodec.formatFEN(try BackgammonNardeEnv(snapshot: bearSnap))
        let wonState = try PlayStrategyBackgammonCodec.reconstruct(
            variant: .backgammon,
            initialFen: bearFEN,
            moves: ["3/1", "^l1", "^l1", "endturn"]
        )
        #expect(wonState.phase == .finished)
        #expect(wonState.env.outcome.isTerminal)
    }

    @Test("NDJSON parser, all 13 PlayStrategy variants, and challenge admission policy")
    func variantsNDJSONAndChallengePolicy() throws {
        #expect(PlayStrategyVariantKey.allCases.count == 13)
        #expect(PlayStrategyVariantKey.standard.canonical == .international)
        #expect(PlayStrategyVariantKey.frisian.family == .draughts100)
        #expect(PlayStrategyVariantKey.english.family == .draughts64)
        #expect(PlayStrategyVariantKey.hyper.family == .backgammon)
        #expect(try PlayStrategyNDJSONParser.decodeStreamEvent(line: "  ") == nil)
        #expect(try PlayStrategyNDJSONParser.decodeGameEvent(line: "") == nil)

        let tc3p2 = try PlayStrategyTimeControlSpec.parse("3+2")
        #expect(tc3p2 == PlayStrategyTimeControlSpec(initialSeconds: 180, incrementSeconds: 2))

        var cfg = PlayStrategyChallengeFilterConfig(
            botsOnly: true,
            allowedVariants: [.international, .backgammon],
            allowedTimeControls: [tc3p2],
            maxConcurrentGames: 2
        )
        cfg.minChallengerRating = 1400
        cfg.maxChallengerRating = 2400

        let stdDraughts = makeChallenge(id: "c1", title: "BOT", rating: 1700, variant: "standard", limit: 180, inc: 2)
        #expect(PlayStrategyChallengePolicy.evaluate(challenge: stdDraughts, activeGameCount: 0, selfUsername: "mybot", config: cfg) == .accept)
        #expect(PlayStrategyChallengePolicy.evaluate(challenge: stdDraughts, activeGameCount: 2, selfUsername: "mybot", config: cfg) == .decline(reason: "later"))

        let bgChallenge = makeChallenge(id: "c2", title: "BOT", rating: 1800, variant: "backgammon", limit: 180, inc: 2)
        #expect(PlayStrategyChallengePolicy.evaluate(challenge: bgChallenge, activeGameCount: 1, selfUsername: "mybot", config: cfg) == .accept)

        let human = makeChallenge(id: "c3", title: nil, rating: 1800, variant: "backgammon", limit: 180, inc: 2)
        #expect(PlayStrategyChallengePolicy.evaluate(challenge: human, activeGameCount: 0, selfUsername: "mybot", config: cfg) == .decline(reason: "onlyBot"))

        let hyper = makeChallenge(id: "c4", title: "BOT", rating: 1800, variant: "hyper", limit: 180, inc: 2)
        #expect(PlayStrategyChallengePolicy.evaluate(challenge: hyper, activeGameCount: 0, selfUsername: "mybot", config: cfg) == .decline(reason: "variant"))

        let lowRated = makeChallenge(id: "c5", title: "BOT", rating: 1100, variant: "international", limit: 180, inc: 2)
        #expect(PlayStrategyChallengePolicy.evaluate(challenge: lowRated, activeGameCount: 0, selfUsername: "mybot", config: cfg) == .decline(reason: "generic"))
    }
}

extension PlayStrategyBot1346Tests {
    @Test("Mocked HTTP transport verifies upgrade, playing, online bots, chat, abort, resign, and 429 retry")
    func mockedClientEndpointsAndRateLimit() async throws {
        let token = "psp_mock_token_secret_77"
        let transport = MockPlayStrategyTransport(token: token)
        let sleepRecorder = PlayStrategySleepRecorder()
        let client = try PlayStrategyBotClient(
            baseURLString: "https://playstrategy.org",
            token: token,
            transport: transport,
            backoff: PlayStrategyBackoffPolicy(baseDelaySeconds: 0.01, maxDelaySeconds: 1.0, defaultRateLimitSeconds: 2, maxRetries: 2),
            sleep: { duration in await sleepRecorder.record(duration) }
        )

        try await client.upgradeToBotAccount()
        let profile = try await client.verifyBotAccount()
        #expect(profile.username == "BasaltPSBot")
        let delays = await sleepRecorder.delays
        #expect(delays.contains(.seconds(1)))

        let playing = try await client.ongoingGames()
        #expect(playing.count == 1 && playing[0].resolvedGameId == "live1")
        let online = try await client.onlineBots(limit: 10)
        #expect(online.count == 1 && online[0].username == "OtherBot")
        try await client.sendChat(gameId: "d1", room: "player", text: "gl hf")
        try await client.abortGame(gameId: "d1")
        try await client.resignGame(gameId: "d1")
        try await client.cancelChallenge(id: "ch_x")
    }

    @Test("Concurrent PlayStrategyBotRunner plays Draughts 10x10 and Backgammon and writes 0o600 redacted scorecard")
    func mockedConcurrentDraughtsAndBackgammonRunner() async throws {
        let token = "psp_mock_token_secret_88"
        let tempDir = FileManager.default.temporaryDirectory.appending(path: "ps-test-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tempDir) }
        let scorecardPath = tempDir.appending(path: "playstrategy.jsonl").path

        let transport = MockPlayStrategyTransport(token: token)
        let client = try PlayStrategyBotClient(
            baseURLString: "https://playstrategy.org",
            token: token,
            transport: transport,
            backoff: PlayStrategyBackoffPolicy(baseDelaySeconds: 0.01, maxDelaySeconds: 1.0, defaultRateLimitSeconds: 1, maxRetries: 2),
            sleep: { _ in }
        )
        let selector = PlayStrategyNativeMoveSelector(
            options: PlayStrategySolverOptions(draughtsMaxDepth: 3, draughtsTimeLimitMs: 80, backgammonPlies: 1)
        )
        let cfg = PlayStrategyMatchSessionConfig(
            filter: PlayStrategyChallengeFilterConfig(
                botsOnly: true,
                allowedVariants: [.international, .backgammon],
                maxConcurrentGames: 2
            ),
            maxGames: 2,
            scorecardPath: scorecardPath
        )
        let runner = PlayStrategyBotRunner(
            client: client, moveSelector: selector, config: cfg,
            tokenForRedaction: token, logHandler: { _ in }
        )

        let report = try await runner.runSession()
        #expect(report.account.username == "BasaltPSBot")
        #expect(report.acceptedChallenges == 2)
        #expect(report.declinedChallenges == 1)
        #expect(report.games.count == 2)

        let draughtsMoves = await transport.moves(forGame: "dr100")
        #expect(draughtsMoves.count == 1)
        #expect(try PlayStrategyDraughtsUCIMove.parse(draughtsMoves[0], maxSquare: 50).uci.count == 4)

        let bgMoves = await transport.moves(forGame: "bg1")
        #expect(bgMoves.first == "roll" && bgMoves.contains("endturn") && bgMoves.last == "cubey")

        let rawScorecard = try String(contentsOfFile: scorecardPath, encoding: .utf8)
        #expect(!rawScorecard.contains(token) && rawScorecard.contains("dr100") && rawScorecard.contains("bg1"))
        let attrs = try FileManager.default.attributesOfItem(atPath: scorecardPath)
        #expect((((attrs[.posixPermissions] as? NSNumber)?.intValue ?? 0) & 0o777) == 0o600)
    }
}

extension PlayStrategyBot1346Tests {
    @Test("Local UCI/text stdio bridge handles Draughts 10x10, English Checkers, and Backgammon")
    func localUCIBridge() throws {
        var bridge = PlayStrategyUCIBridge(
            variant: .international,
            options: PlayStrategySolverOptions(draughtsMaxDepth: 3, draughtsTimeLimitMs: 80, backgammonPlies: 1)
        )
        let idReply = bridge.handleLine("uci")
        #expect(idReply.lines.contains("id name Basalt PlayStrategy Solver"))
        #expect(idReply.lines.contains("id author goodmai"))
        #expect(idReply.lines.contains(where: { $0.contains("option name UCI_Variant") && $0.contains("var backgammon") }))
        #expect(idReply.lines.last == "uciok")
        #expect(bridge.handleLine("isready").lines == ["readyok"])

        _ = bridge.handleLine("setoption name UCI_Variant value international")
        _ = bridge.handleLine("ucinewgame")
        _ = bridge.handleLine("position startpos moves 3228")
        let drGo = bridge.handleLine("go depth 3 movetime 50")
        let drLine = try #require(drGo.lines.first)
        #expect(drLine.hasPrefix("bestmove "))
        let drMove = String(drLine.dropFirst("bestmove ".count))
        var drBoard = try PlayStrategyDraughtsCodec.reconstructDraughts100(initialFen: "startpos", moves: ["3228"]).position
        try PlayStrategyDraughtsCodec.applyMove(drMove, to: &drBoard)
        #expect(drBoard.firstPlayerToMove)

        _ = bridge.handleLine("setoption name UCI_Variant value english")
        _ = bridge.handleLine("position startpos")
        let engLine = try #require(bridge.handleLine("go depth 3 movetime 50").lines.first)
        #expect(engLine.hasPrefix("bestmove "))
        let engMove = String(engLine.dropFirst("bestmove ".count))
        var engBoard = try PlayStrategyDraughtsCodec.parseCheckersInitialPosition("startpos", blackMovesFirst: true)
        try PlayStrategyDraughtsCodec.applyMove(engMove, to: &engBoard)
        #expect(engBoard.firstPlayerToMove)

        _ = bridge.handleLine("setoption name UCI_Variant value backgammon")
        _ = bridge.handleLine("position startpos")
        #expect(bridge.handleLine("go").lines == ["bestmove roll"])

        _ = bridge.handleLine("position startpos moves 5/2")
        let bgStep1Line = try #require(bridge.handleLine("go").lines.first)
        let bgStep1 = String(bgStep1Line.dropFirst("bestmove ".count))
        _ = bridge.handleLine("position startpos moves 5/2 \(bgStep1)")
        let bgStep2Line = try #require(bridge.handleLine("go").lines.first)
        let bgStep2 = String(bgStep2Line.dropFirst("bestmove ".count))
        _ = bridge.handleLine("position startpos moves 5/2 \(bgStep1) \(bgStep2)")
        #expect(bridge.handleLine("go").lines == ["bestmove endturn"])

        let quitReply = bridge.handleLine("quit")
        #expect(quitReply.shouldQuit)
    }

    @Test("CLI PlayStrategy command parses flags and rejects invalid combinations")
    func cliValidation() throws {
        let parsed = try SolverCommand.PlayStrategy.parse([
            "--variants", "international,backgammon,english",
            "--no-bots-only",
            "--time-controls", "3+2,5+0",
            "--max-concurrent", "4",
            "--search-depth", "8",
            "--bg-plies", "1",
            "--uci-stdio",
        ])
        #expect(!parsed.botsOnly)
        #expect(parsed.maxConcurrent == 4)
        #expect(parsed.searchDepth == 8)
        #expect(parsed.bgPlies == 1)
        #expect(parsed.uciStdio)

        let formBody = String(
            decoding: PlayStrategyChallengeCreateRequest(rated: true, clockLimitSeconds: 180, clockIncrementSeconds: 2).formEncodedBody(),
            as: UTF8.self
        )
        #expect(formBody.contains("rated=true"))
        #expect(formBody.contains("clock.limit=180"))
        #expect(formBody.contains("clock.increment=2"))
        #expect(formBody.contains("clock.byoyomi=0"))
        #expect(formBody.contains("clock.periods=0"))
        #expect(formBody.contains("clock.delay=0"))

        let nestedCreated = try JSONDecoder().decode(
            PlayStrategyCreatedChallenge.self,
            from: Data(#"{"challenge":{"id":"tefTYqAb","url":"https://playstrategy.org/tefTYqAb","status":"created"}}"#.utf8)
        )
        #expect(nestedCreated.id == "tefTYqAb")
        let flatCreated = try JSONDecoder().decode(
            PlayStrategyCreatedChallenge.self,
            from: Data(#"{"id":"abc"}"#.utf8)
        )
        #expect(flatCreated.id == "abc")

        let liveGameFullLine = #"{"id":"tefTYqAb","variant":{"key":"international","name":"International"},"clock":{"initial":180000,"increment":2000},"rated":true,"p1":{"id":"bot1","name":"Bot1","title":"BOT","rating":1640},"p2":{"id":"goodmai","name":"goodmai","title":"BOT","rating":1500},"initialFen":"startpos","type":"gameFull","state":{"moves":"3127","wtime":180000,"btime":180000,"winc":2000,"binc":2000,"status":"started"}}"#
        let decodedGameFull = try PlayStrategyNDJSONParser.decodeGameEvent(line: liveGameFullLine)
        if case .gameFull(let payload) = decodedGameFull {
            #expect(payload.white.name == "Bot1")
            #expect(payload.black.name == "goodmai")
        } else {
            Issue.record("Expected .gameFull event for p1/p2 wire payload")
        }

        #expect(throws: Error.self) {
            _ = try SolverCommand.PlayStrategy.parse(["--rated", "--casual"])
        }
        #expect(throws: Error.self) {
            _ = try SolverCommand.PlayStrategy.parse(["--bg-plies", "3"])
        }
        #expect(throws: Error.self) {
            _ = try SolverCommand.PlayStrategy.parse(["--max-concurrent", "17"])
        }
    }

    private func makeChallenge(
        id: String,
        title: String?,
        rating: Int,
        variant: String,
        limit: Int,
        inc: Int
    ) -> PlayStrategyChallenge {
        PlayStrategyChallenge(
            id: id,
            challenger: PlayStrategyUserSummary(id: "challenger_\(id)", name: "Challenger", title: title, rating: rating),
            variant: PlayStrategyVariantInfo(key: variant),
            rated: false,
            timeControl: PlayStrategyTimeControlInfo(type: "clock", limit: limit, increment: inc)
        )
    }
}

private actor PlayStrategySleepRecorder {
    private(set) var delays: [Duration] = []

    func record(_ delay: Duration) {
        delays.append(delay)
    }
}

private actor MockPlayStrategyTransport: PlayStrategyHTTPTransport {
    private let token: String
    private var rateLimitedOnce = false
    private var eventStreamServed = false
    private var recordedMoves: [String: [String]] = [:]
    private var gameContinuations: [String: AsyncThrowingStream<String, Error>.Continuation] = [:]
    private var bgMovesSent = 0

    init(token: String) {
        self.token = token
    }

    func moves(forGame gameId: String) -> [String] {
        recordedMoves[gameId] ?? []
    }

    func data(for request: URLRequest) async throws -> PlayStrategyHTTPResponse {
        let auth = request.value(forHTTPHeaderField: "Authorization") ?? ""
        guard auth == "Bearer \(token)" else {
            return PlayStrategyHTTPResponse(statusCode: 401, body: Data("unauthorized".utf8))
        }
        let path = request.url?.path ?? ""
        if path == "/api/account" {
            if !rateLimitedOnce {
                rateLimitedOnce = true
                return PlayStrategyHTTPResponse(statusCode: 429, headers: ["retry-after": "1"], body: Data())
            }
            let json = #"{"id":"basaltpsbot","username":"BasaltPSBot","title":"BOT"}"#
            return PlayStrategyHTTPResponse(statusCode: 200, body: Data(json.utf8))
        }
        if path == "/api/account/playing" {
            let json = #"{"nowPlaying":[{"gameId":"live1","variant":{"key":"international"}}]}"#
            return PlayStrategyHTTPResponse(statusCode: 200, body: Data(json.utf8))
        }
        if path == "/api/bot/online" {
            let ndjson = #"{"id":"otherbot","username":"OtherBot","title":"BOT"}"# + "\n"
            return PlayStrategyHTTPResponse(statusCode: 200, body: Data(ndjson.utf8))
        }
        if path.contains("/api/bot/game/"), path.contains("/move/") {
            return handleMovePost(path: path)
        }
        return PlayStrategyHTTPResponse(statusCode: 200, body: Data("{\"ok\":true}".utf8))
    }

    func lineStream(for request: URLRequest) async throws -> (
        statusCode: Int,
        headers: [String: String],
        lines: AsyncThrowingStream<String, Error>
    ) {
        let path = request.url?.path ?? ""
        let (stream, cont) = AsyncThrowingStream<String, Error>.makeStream()
        if path == "/api/stream/event" {
            if !eventStreamServed {
                eventStreamServed = true
                let lines = [
                    #"{"type":"challenge","challenge":{"id":"ch_dr","challenger":{"id":"bot1","name":"Bot1","title":"BOT","rating":1700},"variant":{"key":"international"},"rated":false,"timeControl":{"type":"clock","limit":180,"increment":2}}}"#,
                    #"{"type":"challenge","challenge":{"id":"ch_bg","challenger":{"id":"bot2","name":"Bot2","title":"BOT","rating":1700},"variant":{"key":"backgammon"},"rated":false,"timeControl":{"type":"clock","limit":180,"increment":2}}}"#,
                    #"{"type":"challenge","challenge":{"id":"ch_hu","challenger":{"id":"human1","name":"Human","rating":1600},"variant":{"key":"backgammon"},"rated":false,"timeControl":{"type":"clock","limit":180,"increment":2}}}"#,
                    #"{"type":"gameStart","game":{"gameId":"dr100","variant":{"key":"international"}}}"#,
                    #"{"type":"gameStart","game":{"gameId":"bg1","variant":{"key":"backgammon"}}}"#,
                ]
                for line in lines { cont.yield(line) }
            }
            cont.finish()
            return (200, [:], stream)
        }
        if path == "/api/bot/game/stream/dr100" {
            gameContinuations["dr100"] = cont
            let full = #"{"type":"gameFull","id":"dr100","variant":{"key":"international"},"clock":{"initial":180000,"increment":2000},"white":{"id":"basaltpsbot","name":"BasaltPSBot","title":"BOT"},"black":{"id":"bot1","name":"Bot1","title":"BOT"},"initialFen":"startpos","state":{"moves":"","wtime":180000,"btime":180000,"winc":2000,"binc":2000,"status":"started"}}"#
            cont.yield(full)
            return (200, [:], stream)
        }
        if path == "/api/bot/game/stream/bg1" {
            gameContinuations["bg1"] = cont
            let full = #"{"type":"gameFull","id":"bg1","variant":{"key":"backgammon"},"clock":{"initial":180000,"increment":2000},"white":{"id":"basaltpsbot","name":"BasaltPSBot","title":"BOT"},"black":{"id":"bot2","name":"Bot2","title":"BOT"},"initialFen":"startpos","state":{"moves":"","wtime":180000,"btime":180000,"winc":2000,"binc":2000,"status":"started"}}"#
            cont.yield(full)
            return (200, [:], stream)
        }
        cont.finish()
        return (404, [:], stream)
    }

    private func handleMovePost(path: String) -> PlayStrategyHTTPResponse {
        let comps = path.split(separator: "/").map(String.init)
        guard let gameIdx = comps.firstIndex(of: "game"),
              gameIdx + 3 < comps.count
        else {
            return PlayStrategyHTTPResponse(statusCode: 400, body: Data())
        }
        let gameId = comps[gameIdx + 1]
        let move = comps[gameIdx + 3]
        recordedMoves[gameId, default: []].append(move)
        if gameId == "dr100", let cont = gameContinuations["dr100"] {
            let done = #"{"type":"gameState","moves":""# + move + #"","wtime":179000,"btime":180000,"winc":2000,"binc":2000,"status":"resign","winner":"white"}"#
            cont.yield(done)
            cont.finish()
        } else if gameId == "bg1", let cont = gameContinuations["bg1"] {
            advanceBackgammonScript(move: move, cont: cont)
        }
        return PlayStrategyHTTPResponse(statusCode: 200, body: Data("{\"ok\":true}".utf8))
    }

    private func advanceBackgammonScript(move: String, cont: AsyncThrowingStream<String, Error>.Continuation) {
        if move == "roll" {
            let rolled = #"{"type":"gameState","moves":"roll 5/2","wtime":180000,"btime":180000,"winc":2000,"binc":2000,"status":"started"}"#
            cont.yield(rolled)
            return
        }
        if move == "endturn" {
            let all = (recordedMoves["bg1"] ?? []).dropFirst().joined(separator: " ")
            let offered = #"{"type":"gameState","moves":"roll 5/2 "# + all + #" cubeo","wtime":179000,"btime":179000,"winc":2000,"binc":2000,"status":"started"}"#
            cont.yield(offered)
            return
        }
        if move == "cubey" || move == "cuben" {
            let all = (recordedMoves["bg1"] ?? []).dropFirst().joined(separator: " ")
            let done = #"{"type":"gameState","moves":"roll 5/2 "# + all + #"","wtime":179000,"btime":179000,"winc":2000,"binc":2000,"status":"resign","winner":"white"}"#
            cont.yield(done)
            cont.finish()
            return
        }
        bgMovesSent += 1
        let partial = (recordedMoves["bg1"] ?? []).dropFirst().joined(separator: " ")
        let echo = #"{"type":"gameState","moves":"roll 5/2 "# + partial + #"","wtime":179000,"btime":180000,"winc":2000,"binc":2000,"status":"started"}"#
        cont.yield(echo)
    }
}
