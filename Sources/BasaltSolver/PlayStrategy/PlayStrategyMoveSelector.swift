import BasaltEnvs
import Foundation

public struct PlayStrategyMoveRequest: Sendable, Equatable {
    public let gameId: String
    public let variant: PlayStrategyVariantKey
    public let initialFen: String
    public let state: PlayStrategyGameStatePayload
    public let clockConfig: PlayStrategyGameClock?
    public let botIsWhite: Bool
    public var activeGameCount: Int = 1

    public init(
        gameId: String,
        variant: PlayStrategyVariantKey,
        initialFen: String,
        state: PlayStrategyGameStatePayload,
        clockConfig: PlayStrategyGameClock? = nil,
        botIsWhite: Bool
    ) {
        self.gameId = gameId
        self.variant = variant
        self.initialFen = initialFen
        self.state = state
        self.clockConfig = clockConfig
        self.botIsWhite = botIsWhite
    }
}

public struct PlayStrategyMovePlan: Sendable, Equatable {
    public let wireMoves: [String]
    public let elapsedMs: Double
    public let score: Double

    public init(wireMoves: [String], elapsedMs: Double, score: Double = 0) {
        self.wireMoves = wireMoves
        self.elapsedMs = elapsedMs
        self.score = score
    }
}

public protocol PlayStrategyMoveSelector: Sendable {
    func selectMoves(for request: PlayStrategyMoveRequest) async throws -> PlayStrategyMovePlan?
    func finishGame(gameId: String) async
}

public extension PlayStrategyMoveSelector {
    func finishGame(gameId: String) async {}
}

public struct PlayStrategySolverOptions: Sendable, Equatable {
    public var draughtsMaxDepth: Int
    public var draughtsTimeLimitMs: Int
    public var backgammonPlies: Int
    public var draughtsNNUE: DraughtsNNUE?

    public init(
        draughtsMaxDepth: Int = 18,
        draughtsTimeLimitMs: Int = 1500,
        backgammonPlies: Int = 2,
        draughtsNNUE: DraughtsNNUE? = nil
    ) {
        self.draughtsMaxDepth = max(1, min(30, draughtsMaxDepth))
        self.draughtsTimeLimitMs = max(20, min(30_000, draughtsTimeLimitMs))
        self.backgammonPlies = max(1, min(2, backgammonPlies))
        self.draughtsNNUE = draughtsNNUE
    }
}

public actor PlayStrategyNativeMoveSelector: PlayStrategyMoveSelector {
    private let options: PlayStrategySolverOptions
    private var draughtsTables: [String: DraughtsTranspositionTable] = [:]
    private var backgammonTables: [String: BackgammonTranspositionTable] = [:]

    public init(options: PlayStrategySolverOptions = PlayStrategySolverOptions()) {
        self.options = options
    }

    public func finishGame(gameId: String) async {
        draughtsTables.removeValue(forKey: gameId)
        backgammonTables.removeValue(forKey: gameId)
    }

    public func selectMoves(for request: PlayStrategyMoveRequest) async throws -> PlayStrategyMovePlan? {
        guard request.state.isOngoing else { return nil }
        switch request.variant.canonical {
        case .international:
            return try selectDraughts100Move(for: request)
        case .english:
            return try selectCheckersMove(for: request)
        case .backgammon, .nackgammon:
            return try selectBackgammonMoves(for: request)
        default:
            throw PlayStrategyBotError.unsupportedVariant(request.variant.rawValue)
        }
    }

    private func selectDraughts100Move(for request: PlayStrategyMoveRequest) throws -> PlayStrategyMovePlan? {
        let start = ContinuousClock.now
        let (position, hashes) = try PlayStrategyDraughtsCodec.reconstructDraughts100(
            initialFen: request.initialFen,
            moves: request.state.moveList
        )
        guard position.outcome == .ongoing, position.firstPlayerToMove == request.botIsWhite else { return nil }
        var table = draughtsTables.removeValue(forKey: request.gameId) ?? DraughtsTranspositionTable(capacity: 1 << 19)
        defer { draughtsTables[request.gameId] = table }
        let searchCfg = makeDraughtsSearchConfig(for: request)
        let (actions, score) = try collectDraughts100Turn(
            from: position, config: searchCfg, hashes: hashes, table: &table
        )
        let uciMove = try PlayStrategyDraughtsCodec.encodeTurn(from: position, actions: actions)
        return PlayStrategyMovePlan(
            wireMoves: uciMove.hopStrings,
            elapsedMs: elapsedMilliseconds(since: start),
            score: Double(score)
        )
    }

    private func selectCheckersMove(for request: PlayStrategyMoveRequest) throws -> PlayStrategyMovePlan? {
        let start = ContinuousClock.now
        let (position, hashes) = try PlayStrategyDraughtsCodec.reconstructCheckers(
            initialFen: request.initialFen,
            moves: request.state.moveList,
            blackMovesFirst: true
        )
        guard position.outcome == .ongoing, position.firstPlayerToMove == request.botIsWhite else { return nil }
        var table = draughtsTables.removeValue(forKey: request.gameId) ?? DraughtsTranspositionTable(capacity: 1 << 19)
        defer { draughtsTables[request.gameId] = table }
        let searchCfg = makeDraughtsSearchConfig(for: request)
        let (actions, score) = try collectCheckersTurn(
            from: position, config: searchCfg, hashes: hashes, table: &table
        )
        let uciMove = try PlayStrategyDraughtsCodec.encodeTurn(from: position, actions: actions)
        return PlayStrategyMovePlan(
            wireMoves: uciMove.hopStrings,
            elapsedMs: elapsedMilliseconds(since: start),
            score: Double(score)
        )
    }

    private func selectBackgammonMoves(for request: PlayStrategyMoveRequest) throws -> PlayStrategyMovePlan? {
        let start = ContinuousClock.now
        let replay = try PlayStrategyBackgammonCodec.reconstruct(
            variant: request.variant,
            initialFen: request.initialFen,
            moves: request.state.moveList
        )
        let botPlayer: BackgammonPlayer = request.botIsWhite ? .white : .black
        guard replay.activePlayer == botPlayer else { return nil }
        var table = backgammonTables.removeValue(forKey: request.gameId) ?? BackgammonTranspositionTable()
        defer { backgammonTables[request.gameId] = table }
        let searchCfg = BackgammonSearchConfig(plyDepth: options.backgammonPlies)
        let wireMoves = try PlayStrategyBackgammonCodec.remainingTurnMoves(
            for: replay, config: searchCfg, table: &table
        )
        guard !wireMoves.isEmpty else { return nil }
        let equity = BackgammonHeuristicEvaluator().evaluate(replay.env).cubelessEquity
        return PlayStrategyMovePlan(
            wireMoves: wireMoves,
            elapsedMs: elapsedMilliseconds(since: start),
            score: equity
        )
    }

    private func collectDraughts100Turn(
        from position: Draughts100,
        config: DraughtsSearchConfig,
        hashes: [UInt64],
        table: inout DraughtsTranspositionTable
    ) throws -> (actions: [Int], score: Int) {
        var cursor = position
        var actions: [Int] = []
        var lastScore = 0
        for _ in 0 ..< 24 {
            let result = DraughtsDeepSearch.search(
                cursor, config: config, historyHashes: hashes, table: &table, nnue: options.draughtsNNUE
            )
            guard let act = result.bestAction else {
                throw PlayStrategyBotError.invalidPosition("Draughts100 search returned no legal move")
            }
            actions.append(act)
            lastScore = result.score
            let step = try cursor.step(act)
            if step.sideToMoveChanged { break }
        }
        return (actions, lastScore)
    }

    private func collectCheckersTurn(
        from position: Checkers,
        config: DraughtsSearchConfig,
        hashes: [UInt64],
        table: inout DraughtsTranspositionTable
    ) throws -> (actions: [Int], score: Int) {
        var cursor = position
        var actions: [Int] = []
        var lastScore = 0
        for _ in 0 ..< 16 {
            let result = DraughtsDeepSearch.search(
                cursor, config: config, historyHashes: hashes, table: &table, nnue: options.draughtsNNUE
            )
            guard let act = result.bestAction else {
                throw PlayStrategyBotError.invalidPosition("Checkers search returned no legal move")
            }
            actions.append(act)
            lastScore = result.score
            let step = try cursor.step(act)
            if step.sideToMoveChanged { break }
        }
        return (actions, lastScore)
    }

    private func makeDraughtsSearchConfig(for request: PlayStrategyMoveRequest) -> DraughtsSearchConfig {
        let remainingMs = request.botIsWhite ? request.state.whiteTimeMs : request.state.blackTimeMs
        let incMs = request.botIsWhite ? request.state.whiteIncMs : request.state.blackIncMs
        let boards = max(1, request.activeGameCount)
        let dynamicBudget = max(40, (remainingMs / 30 + (incMs * 2) / 3) / boards)
        let budgetMs = min(options.draughtsTimeLimitMs, dynamicBudget)
        return DraughtsSearchConfig(
            maxDepth: options.draughtsMaxDepth,
            minDepth: 1,
            timeLimit: .milliseconds(budgetMs)
        )
    }

    private func elapsedMilliseconds(since start: ContinuousClock.Instant) -> Double {
        let c = (ContinuousClock.now - start).components
        return (Double(c.seconds) + Double(c.attoseconds) * 1e-18) * 1000.0
    }
}
