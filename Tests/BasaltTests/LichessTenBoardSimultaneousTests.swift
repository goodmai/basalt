import BasaltEnvs
import BasaltSolver
import Foundation
import Testing

@Suite("Issue #1318 Race-Free 10-Board Simultaneous Lichess Play & Clock Scaling")
struct LichessTenBoardSimultaneousTests {
    @Test("LichessClockBridge scales 10-board bullet and blitz allocations safely while utilizing single-board clocks")
    func multiBoardClockScaling() {
        let budget = SolverResourceBudget(maxSteps: 1, totalFlops: 500_000, flopsBase: 10, flopsPerSim: 10, maxDepthBin: 3)
        let bulletState = LichessGameStatePayload(
            moves: "", wtime: 60_000, btime: 60_000, winc: 0, binc: 0, status: "started")
        let bulletClock = LichessGameClock(initial: 60_000, increment: 0)

        let singleBullet = LichessClockBridge.allocateMove(
            state: bulletState, clockConfig: bulletClock, botIsWhite: true, ply: 2, budget: budget, activeGameCount: 1)
        #expect(singleBullet.softMilliseconds >= 800)

        let tenBullet = LichessClockBridge.allocateMove(
            state: bulletState, clockConfig: bulletClock, botIsWhite: true, ply: 2, budget: budget, activeGameCount: 10)
        #expect(tenBullet.softMilliseconds >= 150 && tenBullet.softMilliseconds <= 600)
        #expect(tenBullet.hardMilliseconds >= 150 && tenBullet.hardMilliseconds <= 600)

        let blitzState = LichessGameStatePayload(
            moves: "", wtime: 180_000, btime: 180_000, winc: 2_000, binc: 2_000, status: "started")
        let blitzClock = LichessGameClock(initial: 180_000, increment: 2_000)
        let tenBlitz = LichessClockBridge.allocateMove(
            state: blitzState, clockConfig: blitzClock, botIsWhite: true, ply: 4, budget: budget, activeGameCount: 10)
        #expect(tenBlitz.softMilliseconds >= 500 && tenBlitz.softMilliseconds <= 1_800)
        #expect(tenBlitz.hardMilliseconds >= 500 && tenBlitz.hardMilliseconds <= 1_800)

        let scrambleState = LichessGameStatePayload(
            moves: "", wtime: 2_000, btime: 2_000, winc: 0, binc: 0, status: "started")
        let tenScramble = LichessClockBridge.allocateMove(
            state: scrambleState, clockConfig: bulletClock, botIsWhite: true, ply: 50, budget: budget, activeGameCount: 10)
        #expect(tenScramble.hardMilliseconds <= 250)
    }

    @Test("Ten simultaneous Standard and Chess960 games run concurrently with 100% legal moves, zero state corruption, and full TT eviction")
    func tenSimultaneousBoardsConcurrentExecution() async throws {
        let token = "lip_ten_board_secret_token"
        let boards = makeTenBoardSpecs()
        let transport = TenBoardMockTransport(token: token, specs: boards, targetBotMovesPerGame: 3)
        let client = try LichessBotClient(
            baseURLString: "https://lichess.org",
            token: token,
            transport: transport,
            backoff: LichessBackoffPolicy(maxRetries: 0),
            sleep: { _ in }
        )

        let tableStore = ChessGameTableStore(maxGames: 16, tableSizePowerOfTwo: 12)
        let selector = LichessDeepChessSelector(
            tableStore: tableStore,
            searchConfig: ChessDeepSearchConfig(maxDepth: 6, maxQuiescenceDepth: 4),
            useOpeningBook: true,
            fixedMoveBudgetMs: 12
        )
        let observer = RecordingSelectorWrapper(inner: selector)
        let filter = LichessChallengeFilterConfig(
            botsOnly: true,
            allowedVariants: [.standard, .chess960],
            maxConcurrentGames: 10
        )
        let sessionCfg = LichessMatchSessionConfig(
            filter: filter,
            autoMatchCount: 5,
            maxGames: 10,
            ratedChallenges: false,
            scorecardPath: nil
        )
        let runner = LichessBotRunner(
            client: client,
            moveSelector: observer,
            config: sessionCfg,
            tokenForRedaction: token,
            sleep: { _ in try await waitUntilCancelled() },
            logHandler: { _ in }
        )

        let report = try await runner.runSession()
        #expect(report.games.count == 10)
        #expect(report.acceptedChallenges == 5)
        #expect(report.declinedChallenges == 1)

        let metrics = await transport.snapshotMetrics()
        #expect(metrics.peakConcurrentStreams == 10)
        #expect(metrics.illegalSubmissions.isEmpty)
        #expect(metrics.totalSubmittedMoves == 30)
        #expect(metrics.completedGameIds.count == 10)

        let observed = await observer.snapshot()
        #expect(observed.maxSeenActiveGameCount == 10)
        #expect(observed.finishedGameIds.count == 10)
        #expect(await selector.residentTableCount() == 0)
    }

    private func makeTenBoardSpecs() -> [TenBoardSpec] {
        let fen960A = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
        let fen960B = "bbqnnrkr/pppppppp/8/8/8/8/PPPPPPPP/BBQNNRKR w HFhf - 0 1"
        return [
            TenBoardSpec(id: "out_01", opponent: "bot01", isOutgoing: true, variant: "standard", botIsWhite: true, initialMs: 60_000, incMs: 0, initialFen: "startpos"),
            TenBoardSpec(id: "out_02", opponent: "bot02", isOutgoing: true, variant: "standard", botIsWhite: false, initialMs: 180_000, incMs: 2_000, initialFen: "startpos"),
            TenBoardSpec(id: "out_03", opponent: "bot03", isOutgoing: true, variant: "chess960", botIsWhite: true, initialMs: 60_000, incMs: 0, initialFen: fen960B),
            TenBoardSpec(id: "out_04", opponent: "bot04", isOutgoing: true, variant: "chess960", botIsWhite: false, initialMs: 180_000, incMs: 2_000, initialFen: fen960A),
            TenBoardSpec(id: "out_05", opponent: "bot05", isOutgoing: true, variant: "standard", botIsWhite: true, initialMs: 60_000, incMs: 0, initialFen: "startpos"),
            TenBoardSpec(id: "inc_06", opponent: "bot06", isOutgoing: false, variant: "standard", botIsWhite: false, initialMs: 180_000, incMs: 2_000, initialFen: "startpos"),
            TenBoardSpec(id: "inc_07", opponent: "bot07", isOutgoing: false, variant: "chess960", botIsWhite: true, initialMs: 60_000, incMs: 0, initialFen: fen960B),
            TenBoardSpec(id: "inc_08", opponent: "bot08", isOutgoing: false, variant: "chess960", botIsWhite: false, initialMs: 180_000, incMs: 2_000, initialFen: fen960A),
            TenBoardSpec(id: "inc_09", opponent: "bot09", isOutgoing: false, variant: "standard", botIsWhite: true, initialMs: 60_000, incMs: 0, initialFen: "startpos"),
            TenBoardSpec(id: "inc_10", opponent: "bot10", isOutgoing: false, variant: "standard", botIsWhite: false, initialMs: 180_000, incMs: 2_000, initialFen: "startpos"),
        ]
    }
}

private struct TenBoardSpec: Sendable {
    let id: String
    let opponent: String
    let isOutgoing: Bool
    let variant: String
    let botIsWhite: Bool
    let initialMs: Int
    let incMs: Int
    let initialFen: String
}

private struct TenBoardMetrics: Sendable {
    let peakConcurrentStreams: Int
    let totalSubmittedMoves: Int
    let illegalSubmissions: [String]
    let completedGameIds: Set<String>
}

private actor RecordingSelectorStats {
    var maxSeenActiveGameCount = 0
    var finishedGameIds: Set<String> = []

    func recordRequest(activeGameCount: Int) {
        if activeGameCount > maxSeenActiveGameCount {
            maxSeenActiveGameCount = activeGameCount
        }
    }

    func recordFinish(gameId: String) {
        finishedGameIds.insert(gameId)
    }

    func snapshot() -> (maxSeenActiveGameCount: Int, finishedGameIds: Set<String>) {
        (maxSeenActiveGameCount, finishedGameIds)
    }
}

private struct RecordingSelectorWrapper: LichessMoveSelector {
    let inner: LichessDeepChessSelector
    let stats = RecordingSelectorStats()

    func selectMove(for request: LichessMoveRequest) async throws -> LichessMoveChoice {
        await stats.recordRequest(activeGameCount: request.activeGameCount)
        return try await inner.selectMove(for: request)
    }

    func finishGame(gameId: String) async {
        await stats.recordFinish(gameId: gameId)
        await inner.finishGame(gameId: gameId)
    }

    func snapshot() async -> (maxSeenActiveGameCount: Int, finishedGameIds: Set<String>) {
        await stats.snapshot()
    }
}

private actor TenBoardMockTransport: LichessTransport {
    private struct LiveBoard {
        let spec: TenBoardSpec
        var position: Chess
        var moves: [String] = []
        var botMovesSubmitted = 0
        var continuation: AsyncThrowingStream<String, Error>.Continuation?
    }

    private let token: String
    private let specsById: [String: TenBoardSpec]
    private let outgoingByOpponent: [String: TenBoardSpec]
    private let incomingSpecs: [TenBoardSpec]
    private let targetBotMoves: Int

    private var boards: [String: LiveBoard] = [:]
    private var eventContinuation: AsyncThrowingStream<String, Error>.Continuation?
    private var pendingEventLines: [String] = []
    private var activeStreams: Set<String> = []
    private var openedStreams: Set<String> = []
    private var barrierWaiters: [CheckedContinuation<Void, Never>] = []
    private var barrierReleased = false

    private var peakConcurrentStreams = 0
    private var totalSubmittedMoves = 0
    private var illegalSubmissions: [String] = []
    private var completedGameIds: Set<String> = []

    init(token: String, specs: [TenBoardSpec], targetBotMovesPerGame: Int) {
        self.token = token
        self.targetBotMoves = targetBotMovesPerGame
        self.specsById = Dictionary(uniqueKeysWithValues: specs.map { ($0.id, $0) })
        self.outgoingByOpponent = Dictionary(uniqueKeysWithValues: specs.filter(\.isOutgoing).map { ($0.opponent, $0) })
        self.incomingSpecs = specs.filter { !$0.isOutgoing }
    }

    func snapshotMetrics() -> TenBoardMetrics {
        TenBoardMetrics(
            peakConcurrentStreams: peakConcurrentStreams,
            totalSubmittedMoves: totalSubmittedMoves,
            illegalSubmissions: illegalSubmissions,
            completedGameIds: completedGameIds
        )
    }

    func data(for request: URLRequest) async throws -> LichessHTTPResponse {
        guard (request.value(forHTTPHeaderField: "Authorization") ?? "") == "Bearer \(token)" else {
            return LichessHTTPResponse(statusCode: 401, body: Data("unauthorized".utf8))
        }
        let path = request.url?.path ?? ""
        if path == "/api/account" {
            return LichessHTTPResponse(statusCode: 200, body: Data(#"{"id":"basaltbot","username":"BasaltBot","title":"BOT"}"#.utf8))
        }
        if path == "/api/bot/online" {
            let ndjson = outgoingByOpponent.keys.sorted().map { name in
                #"{"id":"\#(name)","username":"\#(name)","title":"BOT"}"#
            }.joined(separator: "\n")
            return LichessHTTPResponse(statusCode: 200, body: Data(ndjson.utf8))
        }
        if path.hasPrefix("/api/challenge/") {
            return handleChallenge(path: path)
        }
        if path.hasPrefix("/api/bot/game/") && path.contains("/move/") {
            return handleMoveSubmission(path: path)
        }
        return LichessHTTPResponse(statusCode: 200, body: Data(#"{"ok":true}"#.utf8))
    }

    func lineStream(for request: URLRequest) async throws -> (
        statusCode: Int, headers: [String: String], lines: AsyncThrowingStream<String, Error>
    ) {
        let path = request.url?.path ?? ""
        if path == "/api/stream/event" {
            return openEventStream()
        }
        let gameId = path.split(separator: "/").last.map(String.init) ?? ""
        return await openGameStream(gameId: gameId)
    }
}

extension TenBoardMockTransport {
    private func openEventStream() -> (Int, [String: String], AsyncThrowingStream<String, Error>) {
        let (stream, continuation) = AsyncThrowingStream<String, Error>.makeStream()
        eventContinuation = continuation
        for line in pendingEventLines { continuation.yield(line) }
        pendingEventLines.removeAll()
        continuation.yield(
            #"{"type":"challenge","challenge":{"id":"ch_human_reject","challenger":{"id":"human1","name":"Human1"},"variant":{"key":"standard"},"rated":false,"timeControl":{"type":"clock","limit":60,"increment":0}}}"#
        )
        for spec in incomingSpecs {
            let limitSec = spec.initialMs / 1000
            let incSec = spec.incMs / 1000
            continuation.yield(
                #"{"type":"challenge","challenge":{"id":"\#(spec.id)","challenger":{"id":"\#(spec.opponent)","name":"\#(spec.opponent)","title":"BOT","rating":1700},"variant":{"key":"\#(spec.variant)"},"rated":false,"timeControl":{"type":"clock","limit":\#(limitSec),"increment":\#(incSec)}}}"#
            )
        }
        return (200, [:], stream)
    }

    private func openGameStream(gameId: String) async -> (Int, [String: String], AsyncThrowingStream<String, Error>) {
        guard let spec = specsById[gameId] else {
            let empty = AsyncThrowingStream<String, Error> { $0.finish() }
            return (404, [:], empty)
        }
        let (stream, continuation) = AsyncThrowingStream<String, Error>.makeStream()
        var board = makeLiveBoard(spec: spec)
        board.continuation = continuation
        boards[gameId] = board
        activeStreams.insert(gameId)
        peakConcurrentStreams = max(peakConcurrentStreams, activeStreams.count)
        openedStreams.insert(gameId)
        await waitForAllBoardsBarrier()
        emitInitialGameFull(gameId: gameId)
        return (200, [:], stream)
    }

    private func waitForAllBoardsBarrier() async {
        if barrierReleased { return }
        if openedStreams.count >= specsById.count {
            barrierReleased = true
            let waiters = barrierWaiters
            barrierWaiters.removeAll()
            for cont in waiters { cont.resume() }
            return
        }
        await withCheckedContinuation { (cont: CheckedContinuation<Void, Never>) in
            if barrierReleased {
                cont.resume()
            } else {
                barrierWaiters.append(cont)
            }
        }
    }

    private func handleChallenge(path: String) -> LichessHTTPResponse {
        let comps = path.split(separator: "/")
        if path.hasSuffix("/accept"), comps.count >= 3 {
            let id = String(comps[2])
            if let spec = specsById[id] {
                let color = spec.botIsWhite ? "white" : "black"
                emitEvent(#"{"type":"gameStart","game":{"gameId":"\#(spec.id)","color":"\#(color)"}}"#)
            }
            return LichessHTTPResponse(statusCode: 200, body: Data(#"{"ok":true}"#.utf8))
        }
        if !path.hasSuffix("/decline"), !path.hasSuffix("/cancel"), comps.count == 3 {
            let user = String(comps[2])
            if let spec = outgoingByOpponent[user] {
                let color = spec.botIsWhite ? "white" : "black"
                emitEvent(#"{"type":"gameStart","game":{"gameId":"\#(spec.id)","color":"\#(color)"}}"#)
                return LichessHTTPResponse(statusCode: 200, body: Data(#"{"id":"\#(spec.id)","status":"created"}"#.utf8))
            }
        }
        return LichessHTTPResponse(statusCode: 200, body: Data(#"{"ok":true}"#.utf8))
    }

    private func handleMoveSubmission(path: String) -> LichessHTTPResponse {
        let comps = path.split(separator: "/")
        guard comps.count >= 6 else { return LichessHTTPResponse(statusCode: 400) }
        let gameId = String(comps[3])
        let uci = String(comps[5])
        guard var live = boards[gameId] else {
            illegalSubmissions.append("\(gameId):missing")
            return LichessHTTPResponse(statusCode: 404)
        }
        guard let action = try? live.position.action(uci: Substring(uci)),
              (try? live.position.step(action)) != nil
        else {
            illegalSubmissions.append("\(gameId):\(uci)")
            return LichessHTTPResponse(statusCode: 400, body: Data("illegal".utf8))
        }
        live.moves.append(uci)
        live.botMovesSubmitted += 1
        totalSubmittedMoves += 1
        advanceAfterBotMove(&live)
        boards[gameId] = live
        return LichessHTTPResponse(statusCode: 200, body: Data(#"{"ok":true}"#.utf8))
    }

    private func advanceAfterBotMove(_ live: inout LiveBoard) {
        if live.position.outcome != .ongoing || live.botMovesSubmitted >= targetBotMoves {
            finishBoard(&live)
            return
        }
        if let oppMove = live.position.legalMovesUCI.first {
            _ = try? live.position.step(oppMove.action)
            live.moves.append(oppMove.uci)
        }
        if live.position.outcome != .ongoing {
            finishBoard(&live)
            return
        }
        let moveStr = live.moves.joined(separator: " ")
        let line = #"{"type":"gameState","moves":"\#(moveStr)","wtime":\#(live.spec.initialMs - 500),"btime":\#(live.spec.initialMs - 500),"winc":\#(live.spec.incMs),"binc":\#(live.spec.incMs),"status":"started"}"#
        live.continuation?.yield(line)
    }

    private func finishBoard(_ live: inout LiveBoard) {
        let moveStr = live.moves.joined(separator: " ")
        let winner = live.spec.botIsWhite ? "white" : "black"
        let line = #"{"type":"gameState","moves":"\#(moveStr)","wtime":\#(live.spec.initialMs - 800),"btime":\#(live.spec.initialMs - 800),"winc":\#(live.spec.incMs),"binc":\#(live.spec.incMs),"status":"resign","winner":"\#(winner)"}"#
        live.continuation?.yield(line)
        live.continuation?.finish()
        live.continuation = nil
        activeStreams.remove(live.spec.id)
        completedGameIds.insert(live.spec.id)
    }

    private func emitInitialGameFull(gameId: String) {
        guard var live = boards[gameId] else { return }
        if !live.spec.botIsWhite, let oppFirst = live.position.legalMovesUCI.first {
            _ = try? live.position.step(oppFirst.action)
            live.moves.append(oppFirst.uci)
            boards[gameId] = live
        }
        let whiteId = live.spec.botIsWhite ? "basaltbot" : live.spec.opponent
        let blackId = live.spec.botIsWhite ? live.spec.opponent : "basaltbot"
        let moveStr = live.moves.joined(separator: " ")
        let line = #"{"type":"gameFull","id":"\#(live.spec.id)","variant":{"key":"\#(live.spec.variant)"},"clock":{"initial":\#(live.spec.initialMs),"increment":\#(live.spec.incMs)},"rated":false,"white":{"id":"\#(whiteId)","name":"\#(whiteId)","title":"BOT"},"black":{"id":"\#(blackId)","name":"\#(blackId)","title":"BOT"},"initialFen":"\#(live.spec.initialFen)","state":{"moves":"\#(moveStr)","wtime":\#(live.spec.initialMs),"btime":\#(live.spec.initialMs),"winc":\#(live.spec.incMs),"binc":\#(live.spec.incMs),"status":"started"}}"#
        live.continuation?.yield(line)
    }

    private func makeLiveBoard(spec: TenBoardSpec) -> LiveBoard {
        let variant = LichessVariantKey(rawValue: spec.variant) ?? .standard
        let pos = (try? LichessPositionReconstructor.reconstructPosition(
            initialFen: spec.initialFen, variant: variant, moves: []
        )) ?? Chess()
        return LiveBoard(spec: spec, position: pos)
    }

    private func emitEvent(_ line: String) {
        if let cont = eventContinuation {
            cont.yield(line)
        } else {
            pendingEventLines.append(line)
        }
    }
}

private func waitUntilCancelled() async throws {
    let gate = TenBoardCancelGate()
    try await withTaskCancellationHandler {
        try await gate.wait()
    } onCancel: {
        Task { await gate.cancel() }
    }
}

private actor TenBoardCancelGate {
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
