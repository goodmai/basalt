@testable import BasaltCLI
import BasaltCore
import BasaltEnvs
@testable import BasaltServer
import BasaltSolver
import BasaltSolverMLX
import Foundation
import HTTPTypes
import Hummingbird
import HummingbirdTesting
import NIOCore
import Synchronization
import Testing

@Suite("Solver Chess REST Endpoints, Bridge, and Offline Replay DoRA Prep (#1343, #1322, #1323)")
struct SolverRESTAndReplayTests {
    private actor MockSolverChessProvider: SolverChessServiceProvider {
        var engines: [SolverUCIEngineInfo]
        var analyzeCalls: [SolverChessAnalyzeRequest] = []
        var gauntletCalls: [SolverChessGauntletRequest] = []
        var analyzeOverride: SolverChessAnalyzeResponse?

        init(engines: [SolverUCIEngineInfo] = [
            SolverUCIEngineInfo(family: "stockfish", binaryName: "stockfish", executablePath: "/opt/homebrew/bin/stockfish"),
        ]) {
            self.engines = engines
        }

        func setAnalyzeOverride(_ response: SolverChessAnalyzeResponse?) {
            self.analyzeOverride = response
        }

        func listEngines() async throws -> [SolverUCIEngineInfo] {
            engines
        }

        func analyze(_ request: SolverChessAnalyzeRequest) async throws -> SolverChessAnalyzeResponse {
            analyzeCalls.append(request)
            if let analyzeOverride { return analyzeOverride }
            let lines = (1 ... request.multiPV).map { idx in
                SolverChessAnalyzeLine(
                    multiPV: idx,
                    depth: request.depth ?? 12,
                    scoreCp: 40 - (idx - 1) * 15,
                    mateIn: nil,
                    nodes: 4_096 * idx,
                    pv: idx == 1 ? ["e2e4", "e7e5"] : ["d2d4", "d7d5"]
                )
            }
            return SolverChessAnalyzeResponse(
                fen: request.fen,
                engineName: "MockStockfish 17",
                bestMove: "e2e4",
                ponderMove: "e7e5",
                lines: lines,
                isChess960: request.chess960
            )
        }

        func runGauntlet(_ request: SolverChessGauntletRequest) async throws -> SolverChessGauntletResponse {
            gauntletCalls.append(request)
            return SolverChessGauntletResponse(
                engineA: request.engineA,
                engineB: request.engineB,
                winsA: 3,
                draws: 4,
                lossesA: 1,
                sprtStatus: "accepted_h1"
            ).withMetrics(eloDelta: 88.5, llr: 2.95, stoppedEarly: true)
        }
    }

    private func makeRouter(provider: (any SolverChessServiceProvider)?) async throws -> Application<RouterResponder<BasicRequestContext>> {
        let engine = MockInferenceEngine()
        let orch = ModelOrchestratorActor(engine: engine, maxTokens: 65536, telemetry: TelemetryTracker())
        try await orch.loadModel(path: "mock")
        let server = RESTServer(orchestrator: orch, config: try ServerConfig(modelPath: "org/mock-model"))
            .withSolverChessProvider(provider)
        return Application(router: server.makeRouter())
    }

    private func jsonObject(_ buffer: ByteBuffer) throws -> [String: Any] {
        try #require(try JSONSerialization.jsonObject(with: Data(String(buffer: buffer).utf8)) as? [String: Any])
    }

    @Test("REST endpoints return 503 JSON error when SolverChessServiceProvider is absent")
    func nilProviderReturns503() async throws {
        let app = try await makeRouter(provider: nil)
        try await app.test(.router) { client in
            try await client.execute(uri: "/v1/solver/chess/engines", method: .get) { res in
                #expect(res.status == .serviceUnavailable)
                let body = try jsonObject(res.body)
                #expect(body["type"] as? String == "error")
            }
            let analyzeBody = #"{"fen":"startpos","multi_pv":1,"depth":8}"#
            try await client.execute(
                uri: "/v1/solver/chess/analyze",
                method: .post,
                headers: [.contentType: "application/json"],
                body: ByteBuffer(string: analyzeBody)
            ) { res in
                #expect(res.status == .serviceUnavailable)
                let body = try jsonObject(res.body)
                #expect(body["type"] as? String == "error")
            }
            let gauntletBody = #"{"engine_a":"basalt","engine_b":"stockfish","pairs":2,"boards":1,"movetime_ms":20}"#
            try await client.execute(
                uri: "/v1/solver/chess/gauntlet",
                method: .post,
                headers: [.contentType: "application/json"],
                body: ByteBuffer(string: gauntletBody)
            ) { res in
                #expect(res.status == .serviceUnavailable)
                let body = try jsonObject(res.body)
                #expect(body["type"] as? String == "error")
            }
        }
    }

    @Test("REST solver endpoints serve engines, multi-PV analyze, gauntlet, and OpenAPI spec")
    func solverRESTHappyPath() async throws {
        let provider = MockSolverChessProvider()
        let app = try await makeRouter(provider: provider)
        try await app.test(.router) { client in
            try await client.execute(uri: "/v1/solver/chess/engines", method: .get) { res in
                #expect(res.status == .ok)
                let decoded = try JSONDecoder().decode(SolverChessEnginesResponse.self, from: Data(res.body.readableBytesView))
                #expect(decoded.engines.count == 1)
                #expect(decoded.engines[0].family == "stockfish")
            }

            let analyzeReq = #"{"fen":"startpos","moves_uci":["e2e4"],"multi_pv":2,"depth":10,"chess960":false}"#
            try await client.execute(
                uri: "/v1/solver/chess/analyze",
                method: .post,
                headers: [.contentType: "application/json"],
                body: ByteBuffer(string: analyzeReq)
            ) { res in
                #expect(res.status == .ok)
                let decoded = try JSONDecoder().decode(SolverChessAnalyzeResponse.self, from: Data(res.body.readableBytesView))
                #expect(decoded.engineName == "MockStockfish 17")
                #expect(decoded.bestMove == "e2e4")
                #expect(decoded.lines.count == 2)
                #expect(decoded.lines[0].multiPV == 1)
                #expect(decoded.lines[1].multiPV == 2)
            }

            let gauntletReq = #"{"engine_a":"basalt","engine_b":"stockfish","pairs":2,"boards":2,"movetime_ms":25,"elo0":0,"elo1":15}"#
            try await client.execute(
                uri: "/v1/solver/chess/gauntlet",
                method: .post,
                headers: [.contentType: "application/json"],
                body: ByteBuffer(string: gauntletReq)
            ) { res in
                #expect(res.status == .ok)
                let decoded = try JSONDecoder().decode(SolverChessGauntletResponse.self, from: Data(res.body.readableBytesView))
                #expect(decoded.winsA == 3)
                #expect(decoded.totalGames == 8)
                #expect(decoded.sprtStatus == "accepted_h1")
                #expect(decoded.stoppedEarly)
            }

            try await client.execute(uri: "/api/v1/openapi.json", method: .get) { res in
                #expect(res.status == .ok)
                let text = String(buffer: res.body)
                #expect(text.contains("/v1/solver/chess/engines"))
                #expect(text.contains("/v1/solver/chess/analyze"))
                #expect(text.contains("/v1/solver/chess/gauntlet"))
            }
        }
        let calls = await provider.analyzeCalls
        #expect(calls.count == 1)
        #expect(calls[0].movesUCI == ["e2e4"])
    }

    @Test("REST analyze validates FEN, depth, multi_pv, and provider multi-PV line invariants")
    func solverRESTValidationErrors() async throws {
        let provider = MockSolverChessProvider()
        let app = try await makeRouter(provider: provider)
        let badPayloads = [
            #"{"fen":"","depth":10}"#,
            #"{"fen":"8/8/8/8/8/8/8/8 w - - 0 1","depth":10}"#,
            #"{"fen":"not-valid-fen","depth":10}"#,
            #"{"fen":"startpos","depth":0}"#,
            #"{"fen":"startpos","depth":99}"#,
            #"{"fen":"startpos","multi_pv":0}"#,
            #"{"fen":"startpos","multi_pv":64}"#,
            #"{"fen":"startpos","moves_uci":["z9z9"]}"#,
            #"not json"#,
        ]
        try await app.test(.router) { client in
            for payload in badPayloads {
                try await client.execute(
                    uri: "/v1/solver/chess/analyze",
                    method: .post,
                    headers: [.contentType: "application/json"],
                    body: ByteBuffer(string: payload)
                ) { res in
                    #expect(res.status == .badRequest, "Expected 400 for \(payload)")
                }
            }
            try await client.execute(
                uri: "/v1/solver/chess/gauntlet",
                method: .post,
                headers: [.contentType: "application/json"],
                body: ByteBuffer(string: #"{"engine_b":"stockfish","elo0":20,"elo1":10}"#)
            ) { res in
                #expect(res.status == .badRequest)
            }

            await provider.setAnalyzeOverride(SolverChessAnalyzeResponse(
                fen: "startpos",
                engineName: "BadMultiPV",
                bestMove: "e2e4",
                lines: [SolverChessAnalyzeLine(multiPV: 3, depth: 8, scoreCp: 10, pv: ["e2e4"])]
            ))
            try await client.execute(
                uri: "/v1/solver/chess/analyze",
                method: .post,
                headers: [.contentType: "application/json"],
                body: ByteBuffer(string: #"{"fen":"startpos","multi_pv":1,"depth":8}"#)
            ) { res in
                #expect(res.status == .badGateway)
            }
        }
    }
}

extension SolverRESTAndReplayTests {
    @Test("SolverChessRESTBridge wraps UCIChessEngineRegistry, ExternalUCIChessEngine, and ChessSPRTArena offline")
    func bridgeWithDeterministicMockUCI() async throws {
        let descriptor = UCIChessEngineDescriptor(
            family: .stockfish,
            binaryName: "stockfish",
            executablePath: "/opt/homebrew/bin/stockfish"
        )
        let bridge = SolverChessRESTBridge(
            discoverer: { [descriptor] },
            engineFactory: { spec, config in
                Self.makeDeterministicUCIEngine(name: spec, config: config)
            }
        )

        let engines = try await bridge.listEngines()
        #expect(engines.count == 1)
        #expect(engines[0].executablePath == "/opt/homebrew/bin/stockfish")

        let analyzeReq = SolverChessAnalyzeRequest(fen: "startpos", movesUCI: ["e2e4"], multiPV: 2, depth: 8)
        let analysis = try await bridge.analyze(analyzeReq)
        #expect(analysis.engineName == "MockEngine")
        #expect(analysis.bestMove != nil)
        #expect(analysis.lines.count == 2)
        #expect(analysis.lines[0].multiPV == 1)
        #expect(analysis.lines[1].multiPV == 2)

        let fen960 = "r3k2r/8/8/8/8/8/8/R3K2R w HAha - 0 1"
        let req960 = SolverChessAnalyzeRequest(fen: fen960, multiPV: 1, depth: 6).withChess960(true)
        let res960 = try await bridge.analyze(req960)
        #expect(res960.isChess960)
        #expect(res960.bestMove != nil)

        let gauntletReq = SolverChessGauntletRequest(
            engineA: "stockfish",
            engineB: "berserk",
            pairs: 1,
            boards: 1,
            movetimeMs: 25,
            chess960: false
        )
        let report = try await bridge.runGauntlet(gauntletReq)
        #expect(report.totalGames == 2)
        #expect(report.winsA + report.draws + report.lossesA == 2)
        #expect(!report.sprtStatus.isEmpty)
    }

    private static func makeDeterministicUCIEngine(
        name: String,
        config: ExternalUCIChessConfig
    ) -> ExternalUCIChessEngine {
        let state = Mutex<(fen: String, is960: Bool)>((Chess().fen, config.isChess960))
        let transport = UCIChessScriptedTransport { cmd in
            if cmd == "uci" {
                return [
                    "id name MockEngine",
                    "option name UCI_Chess960 type check default false",
                    "option name MultiPV type spin default 1 min 1 max 500",
                    "uciok",
                ]
            }
            if cmd == "isready" {
                return ["readyok"]
            }
            if cmd.hasPrefix("setoption name UCI_Chess960 value ") {
                let is960 = cmd.hasSuffix("true")
                state.withLock { $0.is960 = is960 }
                return []
            }
            if cmd.hasPrefix("position fen ") {
                let tail = String(cmd.dropFirst("position fen ".count))
                let fenPart = tail.components(separatedBy: " moves ").first ?? tail
                state.withLock { $0.fen = fenPart }
                return []
            }
            if cmd.hasPrefix("position startpos") {
                state.withLock { $0.fen = Chess().fen }
                return []
            }
            if cmd.hasPrefix("go ") {
                let snapshot = state.withLock { $0 }
                let pos = (try? Chess(fen: snapshot.fen, isChess960: snapshot.is960)) ?? Chess()
                let legal = pos.legalMovesUCI.map(\.uci)
                let first = legal.first ?? "0000"
                let second = legal.count > 1 ? legal[1] : first
                if config.multiPV > 1 && second != first {
                    return [
                        "info depth 8 multipv 1 score cp 24 nodes 1024 pv \(first)",
                        "info depth 8 multipv 2 score cp 12 nodes 900 pv \(second)",
                        "bestmove \(first) ponder \(second)",
                    ]
                }
                return [
                    "info depth 8 multipv 1 score cp 18 nodes 512 pv \(first)",
                    "bestmove \(first)",
                ]
            }
            return []
        }
        return ExternalUCIChessEngine(transport: transport, config: config)
    }
}

extension SolverRESTAndReplayTests {
    @Test("Offline PGN and PDN replay parsers build deterministic DoRA batches")
    func offlinePGNAndPDNReplayPrep() throws {
        let pgn = [
            "[Event \"Offline Test\"]",
            "[Site \"https://lichess.org/off1\"]",
            "[Result \"1-0\"]",
            "1. e4 { [%eval 0.25] } e5 { [%eval 0.30] } (1... c5) 2. Nf3 Nc6 3. Bc4 Bc5 4. O-O Nf6 1-0",
        ].joined(separator: "\n")
        let chessPrep = try SolverReplayDoRACore.prepareReplay(game: .chess, text: pgn, batchSize: 3, dryRun: false)
        #expect(chessPrep.metrics.gamesAccepted == 1)
        #expect(chessPrep.metrics.samplesExtracted == 8)
        #expect(chessPrep.metrics.doraBatchCount == 3)
        #expect(chessPrep.samples[0].actionToken == "e2e4")
        #expect(chessPrep.samples[0].evalCentipawns == 25.0)
        #expect(chessPrep.samples[0].outcomeValue == 1.0)
        #expect(chessPrep.samples[1].outcomeValue == 0.0)
        #expect(chessPrep.batches.count == 3)
        #expect(chessPrep.batches[0].samples.count == 3)
        #expect(chessPrep.batches[2].samples.count == 2)

        let pdn = [
            "[Event \"Draughts100 Offline\"]",
            "[Result \"2-0\"]",
            "1. 32-28 17-22 2. 28x17 11x22 2-0",
            "",
            "[Event \"Draughts100 MultiJump\"]",
            "[FEN \"W:W37:B32,22\"]",
            "[Result \"2-0\"]",
            "1. 37x17 2-0",
        ].joined(separator: "\n")
        let draughtsPrep = try SolverReplayDoRACore.prepareReplay(game: .draughts, text: pdn, batchSize: 2, dryRun: false)
        #expect(draughtsPrep.metrics.gamesAccepted == 2)
        #expect(draughtsPrep.metrics.samplesExtracted == 5)
        #expect(draughtsPrep.metrics.doraBatchCount == 3)
        #expect(draughtsPrep.samples[0].actionToken == "32-28")
        #expect(draughtsPrep.samples[4].actionToken == "37x17")
    }

    @Test("Offline FIBS/Narde replay parser validates legal transitions and dry-run metrics")
    func offlineFIBSReplayPrepAndDryRun() throws {
        let fibs = [
            "[GameId \"fibs_short_1\"]",
            "[Variant \"short\"]",
            "[Result \"1-0\"]",
            " 1) 31: 8/5 6/5                  52: 24/22 13/8",
            " 2) 61: 13/7 8/7",
            "",
            "[GameId \"fibs_long_1\"]",
            "[Variant \"long\"]",
            "[Result \"0-1\"]",
            " 1) 61: 24/18 18/17",
        ].joined(separator: "\n")
        let nardePrep = try SolverReplayDoRACore.prepareReplay(game: .narde, text: fibs, batchSize: 2, dryRun: false)
        #expect(nardePrep.metrics.gamesAccepted == 2)
        #expect(nardePrep.metrics.samplesExtracted == 4)
        #expect(nardePrep.metrics.doraBatchCount == 2)
        #expect(nardePrep.samples[0].outcomeValue == 1.0)
        #expect(nardePrep.samples[1].outcomeValue == 0.0)
        #expect(nardePrep.samples[3].gameKind == .narde)

        let dryPrep = try SolverReplayDoRACore.prepareReplay(game: .narde, text: fibs, batchSize: 2, dryRun: true)
        #expect(dryPrep.metrics.dryRun)
        #expect(dryPrep.metrics.samplesExtracted == 4)
        #expect(dryPrep.metrics.doraBatchCount == 2)
        #expect(dryPrep.samples.isEmpty)
        #expect(dryPrep.batches.isEmpty)
    }

    @Test("SolverCommand.Replay parses local replay files and validates CLI arguments offline")
    func cliReplayPrepExecutionAndValidation() throws {
        let tmpDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("basalt-replay-cli-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let pdnURL = tmpDir.appendingPathComponent("sample.pdn")
        let pdnText = "[Result \"1-1\"]\n1. 32-28 17-22 1-1\n"
        try pdnText.write(to: pdnURL, atomically: true, encoding: .utf8)

        let outURL = tmpDir.appendingPathComponent("out/samples.jsonl")
        let result = try SolverCommand.Replay.execute(
            game: .draughts,
            inputPath: pdnURL.path,
            batchSize: 4,
            outputPath: outURL.path,
            dryRun: false
        )
        #expect(result.metrics.samplesExtracted == 2)
        let jsonl = try String(contentsOf: outURL, encoding: .utf8)
        let lines = jsonl.split(whereSeparator: \.isNewline)
        #expect(lines.count == 2)

        let parsed = try SolverCommand.Replay.parse(["--game", "draughts", "--input", pdnURL.path, "--dry-run"])
        #expect(parsed.dryRun)
        #expect(parsed.game == "draughts")

        #expect(throws: (any Error).self) {
            _ = try SolverCommand.Replay.parse(["--game", "unknown", "--input", pdnURL.path])
        }
        #expect(throws: (any Error).self) {
            _ = try SolverCommand.Replay.parse(["--game", "chess", "--input", "../escape.pgn"])
        }
    }
}
