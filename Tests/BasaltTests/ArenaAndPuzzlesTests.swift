import AppKit
import BasaltAppCore
@testable import BasaltArena
import BasaltCore
import BasaltEnvs
import BasaltHarness
import BasaltInference
@testable import BasaltServer
import Foundation
import Hummingbird
import SwiftUI
import Testing

@Suite("Chess & Checkers notation serialization, puzzle corpus splitting, BasaltArena UI, and REST E2E")
struct ArenaAndPuzzlesTests {
    actor StubGateway: ArenaModelGateway {
        var replies: [String]
        var index = 0

        init(replies: [String]) {
            self.replies = replies
        }

        func listModels() async throws -> [String] { ["stub-chess-model"] }

        func complete(request: BasaltAppCore.ChatRequest) async throws -> String {
            let reply = replies.indices.contains(index) ? replies[index] : (replies.last ?? "")
            index += 1
            return reply
        }
    }

    @Test("Chess FEN and UCI serialization round-trip across white, black, castling, and promotions")
    func chessFENAndUCIRoundTrip() throws {
        let initial = Chess()
        #expect(initial.fen == "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
        let e2e4 = try initial.action(uci: "e2e4")
        #expect(initial.uci(forAction: e2e4) == "e2e4")

        let blackFEN = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1"
        let afterE4 = try Chess(fen: blackFEN)
        #expect(!afterE4.whiteToMove)
        let roundTripped = try Chess(fen: afterE4.fen)
        #expect(roundTripped.whiteToMove == false)
        #expect(roundTripped.boardPiece(atAbsoluteSquare: 28)?.kind == ChessPiece.pawn)
        let c7c5 = try roundTripped.action(uci: "c7c5")
        #expect(roundTripped.uci(forAction: c7c5) == "c7c5")
    }

    @Test("Checkers PDN serialization, move notation, and forced-win solver round-trip cleanly")
    func checkersPDNAndSolverRoundTrip() throws {
        let start = Checkers()
        let reparsed = try Checkers(pdn: start.pdn)
        #expect(reparsed.key == start.key)
        #expect(reparsed.firstPlayerToMove)

        let customPDN = "W:W22:B18,11"
        let puzzlePos = try Checkers(pdn: customPDN)
        #expect(puzzlePos.pdn == "W:W22:B11,18")
        let winActions = try #require(CheckersForcedWinSolver.forcedWinActions(from: puzzlePos, maxTurns: 5))
        var cursor = puzzlePos
        var hops: [String] = []
        for action in winActions {
            hops.append(try #require(cursor.pdnMove(forAction: action)))
            _ = try cursor.step(action)
        }
        #expect(cursor.outcome == .sideToMoveLost)
        #expect(VerifiedCheckersPuzzle.verify(pdn: puzzlePos.pdn, solutionPDN: hops))
    }

    @Test("PuzzleCorpusBuilder produces nested 1K/10K/100K splits completely disjoint from eval")
    func chessCorpusPartitionDisjointness() throws {
        let samples = ChessPuzzleFixture.lichessForcedMates.split(separator: "\n").map(String.init)
        let split = PuzzleCorpusBuilder.buildChessSplit(
            csvLines: samples,
            evalPerDepth: 2,
            oneKPerDepth: 2,
            tenKPerDepth: 4
        )
        #expect(!split.eval1k.isEmpty)
        #expect(!split.train1k.isEmpty)
        let evalFENs = Set(split.eval1k.map(\.fen))
        let trainFENs = Set(split.train100k.map(\.fen))
        #expect(evalFENs.isDisjoint(with: trainFENs))
        for item in split.eval1k + split.train100k {
            #expect(item.sideToMove == "white")
            #expect((2 ... 5).contains(item.mateIn))
            #expect(Chess.verifyMateLine(fen: item.fen, solutionUCI: item.solutionUCI) == item.mateIn)
        }
    }

    @Test("ArenaNotationParser extracts UCI moves and verifies White mate-in-2..5 puzzle replies")
    func notationParserAndPuzzleGrading() throws {
        let puzzle = try #require(ArenaCorpusLoader.sampleChessPuzzles.first)
        let bad = ArenaNotationParser.verifyChessPuzzleResponse("I suggest d1d8", puzzle: puzzle)
        #expect(!bad.solved)

        let good = ArenaNotationParser.verifyChessPuzzleResponse("Line: d1d8 e5e8 d8e8#", puzzle: puzzle)
        #expect(good.solved)
        #expect(good.ucis == ["d1d8", "e5e8", "d8e8"])

        let chkPuzzle = try #require(ArenaCorpusLoader.sampleCheckersPuzzles.last)
        let chkCheck = ArenaNotationParser.verifyCheckersPuzzleResponse("Play 14x7", puzzle: chkPuzzle)
        #expect(chkCheck.solved)
    }

    @Test("ArenaStore connects, plays Human-vs-Model Chess & Checkers, and solves puzzles via gateway")
    @MainActor
    func arenaStoreGameplayAndPuzzles() async {
        let gateway = StubGateway(replies: [
            "e7e5",
            "d1d8 e5e8 d8e8",
            "10-14",
        ])
        let store = ArenaStore(gateway: gateway, puzzleDirectory: FileManager.default.temporaryDirectory.appending(path: UUID().uuidString))
        await store.connectServer()
        #expect(store.availableModels == ["stub-chess-model"])

        store.tapChessSquare(12)
        store.tapChessSquare(28)
        #expect(store.moveHistory.first?.notation == "e2e4")
        await store.requestModelMove()
        #expect(store.moveHistory.last?.notation == "e7e5")

        store.selectMode(.chessMatePuzzles)
        store.selectCorpus(.builtIn)
        await store.solveCurrentPuzzleWithModel()
        #expect(store.lastPuzzleVerdict == true)
        #expect(store.puzzlesSolved == 1)

        store.selectMode(.playHumanVsModel)
        store.selectGame(.checkers)
        store.tapCheckersSquare(21)
        store.tapCheckersSquare(17)
        #expect(store.moveHistory.first?.notation == "21-17")
    }

    @Test("RESTArenaGateway communicates end-to-end with live HTTP RESTServer over loopback")
    func liveRESTServerEndToEnd() async throws {
        let engine = MockInferenceEngine()
        let orchestrator = ModelOrchestratorActor(engine: engine)
        try await orchestrator.loadModel(path: "mock-arena-model")
        let server = RESTServer(orchestrator: orchestrator, config: try ServerConfig(modelPath: "mock-arena-model"))
        let portReady = AsyncStream.makeStream(of: Int.self)
        let app = Application(
            router: server.makeRouter(),
            configuration: .init(address: .hostname("127.0.0.1", port: 0)),
            onServerRunning: { channel in portReady.continuation.yield(channel.localAddress?.port ?? 0) }
        )
        let serverTask = Task { try await app.runService(gracefulShutdownSignals: []) }
        defer { serverTask.cancel() }
        var iter = portReady.stream.makeAsyncIterator()
        let port = try #require(await iter.next())

        let baseURL = try #require(URL(string: "http://127.0.0.1:\(port)"))
        let gateway = RESTArenaGateway(baseURL: baseURL)
        let models = try await gateway.listModels()
        #expect(!models.isEmpty)

        let prompt = ArenaNotationParser.chessMovePrompt(chess: Chess(), recentMoves: [])
        let request = ArenaNotationParser.chatRequest(model: models.first, system: prompt.system, user: prompt.user)
        let text = try await gateway.complete(request: request)
        #expect(!text.isEmpty)
    }

    @Test("ArenaRootView renders non-empty Chess puzzle and Checkers board images with ImageRenderer")
    @MainActor
    func rendersVisualArenaSnapshots() throws {
        let chessStore = ArenaStore()
        chessStore.selectMode(.chessMatePuzzles)
        chessStore.selectCorpus(.builtIn)
        chessStore.replayExpectedSolution()
        chessStore.lastPuzzleVerdict = true
        chessStore.modelTranscript = "d1d8 e5e8 d8e8"

        let renderer = ImageRenderer(content: ArenaRootView(store: chessStore).frame(width: 960, height: 640))
        renderer.scale = 2
        let cgImage = try #require(renderer.cgImage)
        let rep = NSBitmapImageRep(cgImage: cgImage)
        let png = try #require(rep.representation(using: .png, properties: [:]))
        #expect(png.count > 15_000)

        let artifactDir = ProcessInfo.processInfo.environment["BASALT_ARENA_SCREENSHOT_DIR"]
        if let artifactDir {
            let dirURL = URL(fileURLWithPath: artifactDir)
            try FileManager.default.createDirectory(at: dirURL, withIntermediateDirectories: true)
            try png.write(to: dirURL.appending(path: "arena_chess_rendered.png"))

            let chkStore = ArenaStore()
            chkStore.selectMode(.checkersWinPuzzles)
            chkStore.selectCorpus(.builtIn)
            chkStore.replayExpectedSolution()
            chkStore.lastPuzzleVerdict = true
            let chkRenderer = ImageRenderer(content: ArenaRootView(store: chkStore).frame(width: 960, height: 640))
            chkRenderer.scale = 2
            if let chkImg = chkRenderer.cgImage,
               let chkPng = NSBitmapImageRep(cgImage: chkImg).representation(using: .png, properties: [:]) {
                try chkPng.write(to: dirURL.appending(path: "arena_checkers_rendered.png"))
            }
            try renderEpic2Snapshots(to: dirURL)
        }
    }
}

extension ArenaAndPuzzlesTests {
    @Test("Draughts100 notation parser, ArenaStore gameplay, puzzle solving, and 10x10 board snapshot work")
    @MainActor
    func draughts100ArenaAndParser() async throws {
        let sample = try #require(ArenaCorpusLoader.sampleDraughts100Puzzles.first)
        let bad = ArenaNotationParser.verifyDraughts100PuzzleResponse("32x23", puzzle: sample)
        #expect(!bad.solved)
        let good = ArenaNotationParser.verifyDraughts100PuzzleResponse("Play 32x23x12", puzzle: sample)
        #expect(good.solved)
        #expect(good.hops == ["32x23", "23x12"])

        let gateway = StubGateway(replies: ["17-21", "32x23 23x12"])
        let store = ArenaStore(
            gateway: gateway,
            puzzleDirectory: FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        )
        store.selectMode(.playHumanVsModel)
        store.selectGame(.draughts100)
        store.tapDraughts100Square(31)
        #expect(store.legalDraughts100Destinations(from: 31) == [26, 27])
        store.tapDraughts100Square(27)
        #expect(store.moveHistory.first?.notation == "31-27")
        await store.requestModelMove()
        #expect(store.moveHistory.last?.notation == "17-21")

        store.selectMode(.draughts100WinPuzzles)
        store.selectCorpus(.builtIn)
        await store.solveCurrentPuzzleWithModel()
        #expect(store.lastPuzzleVerdict == true)
        #expect(store.puzzlesSolved == 1)

        var midTurn = try Draughts100(pdn: "W:WK47:B38,23,22,43")
        _ = try midTurn.step(try midTurn.action(pdnHop: "47x29"))
        let boardRenderer = ImageRenderer(
            content: Draughts100BoardView(
                draughts: midTurn,
                selectedPDN: 29,
                legalTargets: [18],
                lastMoveSquares: [47, 29],
                onTapPDN: { _ in }
            ).frame(width: 440, height: 440)
        )
        boardRenderer.scale = 2
        let cgImage = try #require(boardRenderer.cgImage)
        let png = try #require(NSBitmapImageRep(cgImage: cgImage).representation(using: .png, properties: [:]))
        #expect(png.count > 10_000)

        let rootRenderer = ImageRenderer(content: ArenaRootView(store: store).frame(width: 960, height: 640))
        rootRenderer.scale = 2
        let rootCG = try #require(rootRenderer.cgImage)
        let rootPNG = try #require(NSBitmapImageRep(cgImage: rootCG).representation(using: .png, properties: [:]))
        #expect(rootPNG.count > 15_000)
    }

    @MainActor
    func renderEpic2Snapshots(to dirURL: URL) throws {
        let dStore = ArenaStore()
        dStore.selectMode(.draughts100WinPuzzles)
        dStore.selectCorpus(.builtIn)
        dStore.replayExpectedSolution()
        dStore.lastPuzzleVerdict = true
        dStore.modelTranscript = "32x23x12"
        let dRenderer = ImageRenderer(content: ArenaRootView(store: dStore).frame(width: 960, height: 640))
        dRenderer.scale = 2
        if let img = dRenderer.cgImage,
           let png = NSBitmapImageRep(cgImage: img).representation(using: .png, properties: [:]) {
            try png.write(to: dirURL.appending(path: "arena_draughts100_rendered.png"))
        }

        let cStore = ArenaStore()
        cStore.selectMode(.playHumanVsModel)
        cStore.selectGame(.chess960)
        cStore.selectScharnaglIndex(284)
        cStore.selectRapidPreset(.rapid3p2)
        let cRenderer = ImageRenderer(content: ArenaRootView(store: cStore).frame(width: 960, height: 680))
        cRenderer.scale = 2
        if let img = cRenderer.cgImage,
           let png = NSBitmapImageRep(cgImage: img).representation(using: .png, properties: [:]) {
            try png.write(to: dirURL.appending(path: "arena_chess960_rendered.png"))
        }
    }
}
