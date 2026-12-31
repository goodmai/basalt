@testable import BasaltCLI
import BasaltEnvs
import BasaltSolver
import Darwin
import Foundation
import Synchronization
import Testing

@Suite("External UCI Chess Engine Bridge, Sandbox & SPRT Arena")
struct ExternalUCIChessEngineTests {
    @Test("UCI codec parses id, options, multi-PV info, WDL, bounds, and bestmove ponder")
    func uciCodecParsing() {
        let opt = UCIChessProtocolCodec.parseOption(
            "option name UCI_Variant type combo default chess var chess var crazyhouse"
        )
        #expect(opt?.name == "UCI_Variant")
        #expect(opt?.kind == .combo)
        #expect(opt?.defaultValue == "chess")
        #expect(opt?.variants == ["chess", "crazyhouse"])

        let spin = UCIChessProtocolCodec.parseOption(
            "option name MultiPV type spin default 1 min 1 max 500"
        )
        #expect(spin?.minValue == 1)
        #expect(spin?.maxValue == 500)

        let info = UCIChessProtocolCodec.parseInfo(
            "info depth 18 seldepth 24 multipv 2 score cp 42 lowerbound wdl 550 380 70 nodes 12000 nps 600000 time 20 pv e2e4 e7e5 g1f3"
        )
        #expect(info?.depth == 18)
        #expect(info?.selDepth == 24)
        #expect(info?.multiPV == 2)
        #expect(info?.score == .cp(42))
        #expect(info?.scoreBound == .lowerbound)
        #expect(info?.wdl == UCIChessWDL(win: 550, draw: 380, loss: 70))
        #expect(info?.nodes == 12_000)
        #expect(info?.nps == 600_000)
        #expect(info?.timeMs == 20)
        #expect(info?.pv == ["e2e4", "e7e5", "g1f3"])

        let mateInfo = UCIChessProtocolCodec.parseInfo("info depth 10 score mate -3 pv d2d4 d7d5")
        #expect(mateInfo?.score == .mate(-3))
        #expect((mateInfo?.score?.centipawnEquivalent() ?? 0) < -20_000)

        let best = UCIChessProtocolCodec.parseBestMove("bestmove e2e4 ponder e7e5")
        #expect(best?.bestMove == "e2e4")
        #expect(best?.ponderMove == "e7e5")

        let none = UCIChessProtocolCodec.parseBestMove("bestmove (none)")
        #expect(none?.bestMove == nil)
        #expect(none?.ponderMove == nil)

        let limits = UCIChessSearchLimits.clock(wtimeMs: 60_000, btimeMs: 55_000, wincMs: 1_000, bincMs: 1_000, movesToGo: 20)
        #expect(limits.goCommand() == "go wtime 60000 btime 55000 winc 1000 binc 1000 movestogo 20")
        #expect(UCIChessSearchLimits(infinite: true).goCommand() == "go infinite")
    }

    @Test("Scripted UCI engine completes handshake, setoption, go, ponder tracking, and LichessMoveSelector")
    func scriptedHandshakeAndMoveSelection() async throws {
        let transport = UCIChessScriptedTransport { cmd in
            if cmd == "uci" {
                return [
                    "id name Stockfish 17",
                    "id author T. Romstad",
                    "option name UCI_Chess960 type check default false",
                    "option name MultiPV type spin default 1 min 1 max 500",
                    "option name UCI_ShowWDL type check default false",
                    "option name UCI_LimitStrength type check default false",
                    "option name UCI_Elo type spin default 1320 min 1320 max 3190",
                    "uciok",
                ]
            }
            if cmd == "isready" { return ["readyok"] }
            if cmd.hasPrefix("go ") {
                return [
                    "info depth 14 multipv 1 score cp 38 wdl 400 500 100 pv e2e4 e7e5",
                    "info depth 14 multipv 2 score cp 22 wdl 320 560 120 pv d2d4 d7d5",
                    "bestmove e2e4 ponder e7e5",
                ]
            }
            return []
        }

        var cfg = ExternalUCIChessConfig(
            engineName: "stockfish",
            isChess960: false,
            multiPV: 2,
            defaultLimits: UCIChessSearchLimits(depth: 14)
        )
        cfg.showWDL = true
        cfg.limitStrength = true
        cfg.targetElo = 1850
        let engine = ExternalUCIChessEngine(transport: transport, config: cfg)
        let id = try await engine.start()
        #expect(id.name == "Stockfish 17")
        #expect(id.author == "T. Romstad")
        #expect(id.supportsChess960)
        #expect(id.supportsMultiPV)
        #expect(id.supportsWDL)
        #expect(id.supportsLimitStrength)

        let state = LichessGameStatePayload(moves: "", wtime: 60_000, btime: 60_000, winc: 0, binc: 0, status: "started")
        let req = LichessMoveRequest(gameId: "g1", position: Chess(), state: state, clockConfig: nil, botIsWhite: true, ply: 0)
        let choice = try await engine.selectMove(for: req)
        #expect(choice.uci == "e2e4")
        #expect(choice.searchScoreCp == 38)
        #expect(choice.depthBin == 14)
        #expect(await engine.lastPonderMove(for: "g1") == "e7e5")

        let sent = await transport.sentCommands
        #expect(sent.contains("setoption name MultiPV value 2"))
        #expect(sent.contains("setoption name UCI_ShowWDL value true"))
        #expect(sent.contains("setoption name UCI_LimitStrength value true"))
        #expect(sent.contains("setoption name UCI_Elo value 1850"))
        await engine.finishGame(gameId: "g1")
        #expect(await engine.lastPonderMove(for: "g1") == nil)
        await engine.close()
    }

    @Test("UCITacticalRelabelBridge converts multi-PV scores into normalized soft policy")
    func uciTacticalRelabelBridgeMultiPV() async throws {
        let transport = UCIChessScriptedTransport { cmd in
            if cmd == "uci" { return ["id name Stockfish 17", "option name MultiPV type spin default 1 min 1 max 500", "uciok"] }
            if cmd == "isready" { return ["readyok"] }
            if cmd.hasPrefix("go ") {
                return [
                    "info depth 14 multipv 1 score cp 38 pv e2e4 e7e5",
                    "info depth 14 multipv 2 score cp 22 pv d2d4 d7d5",
                    "bestmove e2e4 ponder e7e5",
                ]
            }
            return []
        }
        let engine = ExternalUCIChessEngine(transport: transport, config: ExternalUCIChessConfig(multiPV: 2))
        let analysis = try await engine.analyze(position: Chess())
        let relabel = UCITacticalRelabelBridge.toRelabelResult(analysis, position: Chess())
        #expect(relabel.bestUCI == "e2e4")
        #expect(relabel.softPolicy.count == 2)
        let probSum = relabel.softPolicy.values.reduce(0, +)
        #expect(abs(probSum - 1.0) < 1e-4)
        await engine.close()
    }

    @Test("Engine rejects illegal bestmove and gracefully stops on search read timeout")
    func illegalMoveAndTimeoutStopRecovery() async throws {
        let illegalTransport = UCIChessScriptedTransport { cmd in
            if cmd == "uci" { return ["id name Broken", "uciok"] }
            if cmd == "isready" { return ["readyok"] }
            if cmd.hasPrefix("go ") { return ["bestmove e2e8"] }
            return []
        }
        let brokenEngine = ExternalUCIChessEngine(transport: illegalTransport)
        await #expect(throws: UCIChessError.illegalEngineMove(uci: "e2e8", fen: Chess().fen)) {
            _ = try await brokenEngine.analyze(position: Chess())
        }
        await brokenEngine.close()

        let timeoutTransport = TimeoutRecoveringMockTransport()
        var timeoutCfg = ExternalUCIChessConfig(defaultLimits: UCIChessSearchLimits(moveTimeMs: 10))
        timeoutCfg.handshakeTimeoutMs = 100
        timeoutCfg.searchTimeoutPaddingMs = 25
        let timeoutEngine = ExternalUCIChessEngine(transport: timeoutTransport, config: timeoutCfg)
        let recovered = try await timeoutEngine.analyze(position: Chess())
        #expect(recovered.bestMove == "d2d4")
        #expect(await timeoutTransport.sawStopCommand())
        await timeoutEngine.close()
    }

    @Test("Chess960 castling e1h1 and e1a1 round-trip cleanly through UCI engine")
    func chess960CastlingRoundTrip() async throws {
        let fen960 = "r3k2r/8/8/8/8/8/8/R3K2R w HAha - 0 1"
        let pos960 = try Chess(fen: fen960, isChess960: true)

        let kingSideTransport = UCIChessScriptedTransport { cmd in
            if cmd == "uci" { return ["id name SF960", "option name UCI_Chess960 type check default false", "uciok"] }
            if cmd == "isready" { return ["readyok"] }
            if cmd.hasPrefix("go ") { return ["info depth 8 score cp 15 pv e1h1", "bestmove e1h1"] }
            return []
        }
        let engine = ExternalUCIChessEngine(
            transport: kingSideTransport,
            config: ExternalUCIChessConfig(isChess960: true)
        )
        let replyK = try await engine.analyze(position: pos960)
        #expect(replyK.bestMove == "e1h1")
        var afterK = pos960
        let actK = try afterK.action(uci: "e1h1")
        _ = try afterK.step(actK)
        #expect(afterK.boardPiece(atAbsoluteSquare: 6)?.kind == ChessPiece.king)
        #expect(afterK.boardPiece(atAbsoluteSquare: 5)?.kind == ChessPiece.rook)
        await engine.close()

        let queenSideTransport = UCIChessScriptedTransport { cmd in
            if cmd == "uci" { return ["id name SF960", "option name UCI_Chess960 type check default false", "uciok"] }
            if cmd == "isready" { return ["readyok"] }
            if cmd.hasPrefix("go ") { return ["bestmove e1a1"] }
            return []
        }
        let engineQ = ExternalUCIChessEngine(
            transport: queenSideTransport,
            config: ExternalUCIChessConfig(isChess960: true)
        )
        let replyQ = try await engineQ.analyze(position: pos960)
        #expect(replyQ.bestMove == "e1a1")
        var afterQ = pos960
        let actQ = try afterQ.action(uci: "e1a1")
        _ = try afterQ.step(actQ)
        #expect(afterQ.boardPiece(atAbsoluteSquare: 2)?.kind == ChessPiece.king)
        #expect(afterQ.boardPiece(atAbsoluteSquare: 3)?.kind == ChessPiece.rook)
        await engineQ.close()
    }
}

extension ExternalUCIChessEngineTests {
    @Test("Sandbox policy blocks traversal, outside roots, symlink escapes, and non-executables")
    func sandboxPathContainmentAndSymlinks() throws {
        let dir = try makeTempDir(prefix: "uci-sandbox")
        defer { try? FileManager.default.removeItem(at: dir) }
        let outsideDir = try makeTempDir(prefix: "uci-outside")
        defer { try? FileManager.default.removeItem(at: outsideDir) }

        let validScript = dir.appending(path: "stockfish")
        try "#!/bin/sh\necho uciok\n".write(to: validScript, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: validScript.path)

        let nonExec = dir.appending(path: "readme.txt")
        try "not executable".write(to: nonExec, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: nonExec.path)

        let outsideExec = outsideDir.appending(path: "evil")
        try "#!/bin/sh\necho evil\n".write(to: outsideExec, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: outsideExec.path)

        let escapedSymlink = dir.appending(path: "evil-link")
        try FileManager.default.createSymbolicLink(at: escapedSymlink, withDestinationURL: outsideExec)

        let insideSymlink = dir.appending(path: "sf-link")
        try FileManager.default.createSymbolicLink(at: insideSymlink, withDestinationURL: validScript)

        let policy = UCIChessSandboxPolicy(allowedRoots: [dir.path])
        let resolvedValid = try policy.validateExecutable(at: validScript.path)
        #expect(!resolvedValid.isEmpty)
        let resolvedLink = try policy.validateExecutable(at: insideSymlink.path)
        #expect(resolvedLink == resolvedValid)

        #expect(throws: UCIChessError.invalidExecutablePath("")) {
            _ = try policy.validateExecutable(at: "")
        }
        #expect(throws: UCIChessError.invalidExecutablePath("\(dir.path)/../outside")) {
            _ = try policy.validateExecutable(at: "\(dir.path)/../outside")
        }
        #expect(throws: UCIChessError.self) {
            _ = try policy.validateExecutable(at: outsideExec.path)
        }
        #expect(throws: UCIChessError.self) {
            _ = try policy.validateExecutable(at: escapedSymlink.path)
        }
        #expect(throws: UCIChessError.notRegularExecutable(nonExec.path)) {
            _ = try policy.validateExecutable(at: nonExec.path)
        }

        let discovered = UCIChessEngineRegistry.discover(searchDirectories: [dir.path], policy: policy)
        #expect(discovered.count == 1)
        #expect(discovered.first?.family == .stockfish)
    }

    @Test("UCI exit errors keep subprocess diagnostics out of formatted messages")
    func privateProcessExitDiagnostics() {
        let error = UCIChessError.processExited(17, stderr: "private engine output\nsecond line")
        let expected = "UCI engine exited with status 17"
        #expect(String(describing: error) == expected)
        #expect(String(reflecting: error) == expected)
    }

    @Test("Real subprocess stdio transport executes mock UCI script with scrubbed environment")
    func realSubprocessTransportStdioAndScrubbedEnv() async throws {
        let dir = try makeTempDir(prefix: "uci-proc")
        defer { try? FileManager.default.removeItem(at: dir) }

        let uciScript = dir.appending(path: "mock-uci")
        let scriptBody = """
        #!/bin/sh
        while IFS= read -r line; do
          case "$line" in
            uci) echo "id name MockStdio"; echo "info string env_has_li=${li_token:-missing}"; echo "uciok" ;;
            isready) echo "readyok" ;;
            go*) echo "info depth 5 score cp 12 pv e2e4"; echo "bestmove e2e4 ponder e7e5" ;;
            quit) exit 0 ;;
          esac
        done
        """
        try scriptBody.write(to: uciScript, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: uciScript.path)

        let policy = UCIChessSandboxPolicy(allowedRoots: [dir.path], shutdownGracePeriod: .milliseconds(25))
        let transport = UCIChessProcessTransport(executablePath: uciScript.path, policy: policy)
        try await transport.start()
        try await transport.sendLine("uci")
        #expect(try await transport.nextLine(timeout: .seconds(2)) == "id name MockStdio")
        #expect(try await transport.nextLine(timeout: .seconds(2)) == "info string env_has_li=missing")
        #expect(try await transport.nextLine(timeout: .seconds(2)) == "uciok")
        try await transport.sendLine("isready")
        #expect(try await transport.nextLine(timeout: .seconds(2)) == "readyok")
        try await transport.sendLine("go movetime 10")
        _ = try await transport.nextLine(timeout: .seconds(2))
        #expect(try await transport.nextLine(timeout: .seconds(2)) == "bestmove e2e4 ponder e7e5")
        await transport.close()
    }

    @Test("A live engine closing stdin reports a write error and is reaped on close")
    func engineClosesInputBeforeExiting() async throws {
        let dir = try makeTempDir(prefix: "uci-closed-input")
        defer { try? FileManager.default.removeItem(at: dir) }
        let fifo = dir.appending(path: "gate").path
        try #require(Darwin.mkfifo(fifo, 0o600) == 0)
        let policy = UCIChessSandboxPolicy(allowedRoots: ["/bin"], shutdownGracePeriod: .milliseconds(25))
        let script = #"trap '' TERM; exec 0<&-; echo ready; exec 0<"$1""#
        let transport = UCIChessProcessTransport(
            executablePath: "/bin/sh", arguments: ["-c", script, "uci", fifo], policy: policy)
        try await transport.start()
        defer { await transport.close() }
        let pid = await transport.processIdentifier
        try #require(pid > 0)
        try #require(try await transport.nextLine(timeout: .seconds(2)) == "ready")
        await #expect(throws: UCIChessError.processExited(-1, stderr: "")) {
            try await transport.sendLine("uci")
        }
        #expect(Darwin.kill(pid, 0) == 0)
        await transport.close()
        #expect(Darwin.kill(pid, 0) == -1)
    }

    @Test("Subprocess transport escalates timeout to -pgid SIGTERM and SIGKILL cleanup")
    func realSubprocessTransportTimeoutAndKillEscalation() async throws {
        let dir = try makeTempDir(prefix: "uci-kill")
        defer { try? FileManager.default.removeItem(at: dir) }

        let stubbornScript = dir.appending(path: "stubborn-uci")
        let stubbornBody = """
        #!/bin/sh
        trap '' TERM
        echo "id name Stubborn"
        echo "uciok"
        while IFS= read -r line; do :; done
        """
        try stubbornBody.write(to: stubbornScript, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: stubbornScript.path)

        let policy = UCIChessSandboxPolicy(allowedRoots: [dir.path], shutdownGracePeriod: .milliseconds(25))
        let transport = UCIChessProcessTransport(executablePath: stubbornScript.path, policy: policy)
        try await transport.start()
        let childPid = await transport.processIdentifier
        #expect(childPid > 0)
        #expect(try await transport.nextLine(timeout: .seconds(2)) == "id name Stubborn")
        #expect(try await transport.nextLine(timeout: .seconds(2)) == "uciok")
        await #expect(throws: UCIChessError.self) {
            _ = try await transport.nextLine(timeout: .milliseconds(30))
        }
        await transport.close()
        #expect(Darwin.kill(childPid, 0) == -1)
    }
}

extension ExternalUCIChessEngineTests {
    @Test("SPRT arena runs concurrent paired-opening boards, computes LLR, stops early, and exports PGN and NDJSON")
    func sprtArenaConcurrentPairsAndExports() async throws {
        let mateInOneWhiteFEN = "6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1"
        let openings = (0 ..< 16).map { idx in
            ChessArenaOpeningSeed(id: "mate_\(idx)", fen: mateInOneWhiteFEN)
        }
        let strongEngine = DeterministicArenaSelector { request in
            for pair in request.position.legalMovesUCI {
                var probe = request.position
                if let action = try? probe.action(uci: Substring(pair.uci)),
                   let step = try? probe.step(action),
                   step.outcome == .sideToMoveLost {
                    return LichessMoveChoice(uci: pair.uci, elapsedMs: 1.0, searchScoreCp: 30_000, depthBin: 1)
                }
            }
            return LichessMoveChoice(uci: request.position.legalMovesUCI[0].uci, elapsedMs: 1.0)
        }
        let weakEngine = DeterministicArenaSelector { request in
            let moves = request.position.legalMovesUCI
            for pair in moves {
                var probe = request.position
                if let action = try? probe.action(uci: Substring(pair.uci)),
                   let step = try? probe.step(action),
                   step.outcome != .sideToMoveLost {
                    return LichessMoveChoice(uci: pair.uci, elapsedMs: 1.0)
                }
            }
            return LichessMoveChoice(uci: moves[0].uci, elapsedMs: 1.0)
        }

        var config = ChessArenaMatchConfig(
            engineAName: "Strong",
            engineBName: "Weak",
            maxBoards: 4,
            sprt: SPRTConfig(elo0: 0, elo1: 100, alpha: 0.05, beta: 0.05, usePentanomial: true)
        )
        config.maxPlies = 20
        config.stopOnSPRTDecision = true
        let report = try await ChessSPRTArena.runMatch(
            engineA: strongEngine,
            engineB: weakEngine,
            openings: openings,
            config: config
        )
        #expect(report.scoreboard.winsA >= 1)
        #expect(report.scoreboard.totalGames == report.scoreboard.pairs.count * 2)
        #expect(report.scoreboard.pentanomial.reduce(0, +) == report.scoreboard.pairs.count)
        #expect(report.sprt.llr > 0)
        #expect(report.sprt.status == .acceptedH1)
        #expect(report.stoppedEarly)

        let pgn = report.scoreboard.toPGN()
        #expect(pgn.contains("[Event \"Basalt SPRT Arena\"]"))
        #expect(pgn.contains("[FEN \"\(mateInOneWhiteFEN)\"]"))
        let ndjson = try report.scoreboard.toNDJSON()
        #expect(ndjson.split(separator: "\n").count == report.scoreboard.totalGames)
    }

    @Test("SolverCommand.Engines parses and validates list, probe, match, and gauntlet subcommands")
    func cliSubcommandParsing() throws {
        let probe = try SolverCommand.Engines.Probe.parse(["--engine", "stockfish", "--timeout-ms", "1500"])
        #expect(probe.engine == "stockfish")
        #expect(probe.timeoutMs == 1500)

        let match = try SolverCommand.Engines.Match.parse([
            "--engine-a", "basalt", "--engine-b", "stockfish", "--pairs", "4", "--boards", "2", "--chess960",
        ])
        #expect(match.pairs == 4)
        #expect(match.boards == 2)
        #expect(match.chess960)

        let gauntlet = try SolverCommand.Engines.Gauntlet.parse([
            "--engine", "lc0", "--elo0", "0", "--elo1", "15", "--pairs", "10",
        ])
        #expect(gauntlet.elo1 == 15)

        #expect(throws: (any Error).self) {
            _ = try SolverCommand.Engines.Gauntlet.parse(["--engine", "lc0", "--elo0", "20", "--elo1", "10"])
        }
    }

    @Test("Maia engine resolution falls back cleanly to lc0 with weights argument")
    func maiaFamilyDefaultsAndRegistryDiscovery() throws {
        let dir = try makeTempDir(prefix: "uci-maia")
        defer { try? FileManager.default.removeItem(at: dir) }

        let lc0Path = dir.appending(path: "lc0")
        try "#!/bin/sh\necho id name Lc0\necho uciok\n".write(to: lc0Path, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: lc0Path.path)

        let policy = UCIChessSandboxPolicy(allowedRoots: [dir.path])
        let discovered = UCIChessEngineRegistry.discover(searchDirectories: [dir.path], policy: policy)
        let lookupFamily: UCIChessEngineFamily = .lc0
        let maiaEntry = discovered.first { $0.family == .maia || $0.family == lookupFamily }
        let resolved = try #require(maiaEntry)
        let expectedPath = try policy.validateExecutable(at: lc0Path.path)
        #expect(resolved.executablePath == expectedPath)
        let args = UCIChessEngineFamily.maia.defaultArguments(weightsPath: "/tmp/maia-1900.pb.gz")
        #expect(args == ["--backend=metal", "--weights=/tmp/maia-1900.pb.gz"])
    }

    private func makeTempDir(prefix: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appending(path: "\(prefix)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }
}

private actor TimeoutRecoveringMockTransport: UCIChessLineTransport {
    private var queue: [String] = []
    private var sawStop = false
    private var waitStopAfterGo = false

    var stderrSnapshot: String { "" }

    func start() async throws {}

    func sendLine(_ line: String) async throws {
        if line == "uci" {
            queue.append(contentsOf: ["id name SlowEngine", "uciok"])
        } else if line == "isready" {
            queue.append("readyok")
        } else if line.hasPrefix("go ") {
            waitStopAfterGo = true
        } else if line == "stop" {
            sawStop = true
            waitStopAfterGo = false
            queue.append("bestmove d2d4")
        }
    }

    func nextLine(timeout: Duration) async throws -> String? {
        if waitStopAfterGo {
            throw UCIChessError.timeout(operation: "readLine", timeoutMs: 10)
        }
        guard !queue.isEmpty else { return nil }
        return queue.removeFirst()
    }

    func close() async {}

    func sawStopCommand() -> Bool { sawStop }
}

private struct DeterministicArenaSelector: LichessMoveSelector {
    let pick: @Sendable (LichessMoveRequest) -> LichessMoveChoice

    func selectMove(for request: LichessMoveRequest) async throws -> LichessMoveChoice {
        pick(request)
    }

    func finishGame(gameId: String) async {}
}
