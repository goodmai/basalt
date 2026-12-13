import BasaltEnvs
import Foundation

public actor ChessGameTableStore {
    private var tables: [String: ChessTranspositionTable] = [:]
    private var activeTokens: [String: UInt64] = [:]
    private var lruOrder: [String] = []
    private var nextToken: UInt64 = 1
    private let maxGames: Int
    private let tableSizePowerOfTwo: Int

    public init(maxGames: Int = 16, tableSizePowerOfTwo: Int = 16) {
        self.maxGames = max(1, maxGames)
        self.tableSizePowerOfTwo = max(8, min(20, tableSizePowerOfTwo))
    }

    public func checkout(gameId: String) -> (table: ChessTranspositionTable, token: UInt64) {
        let token = nextToken
        nextToken &+= 1
        activeTokens[gameId] = token
        touchLRU(gameId)
        if let existing = tables.removeValue(forKey: gameId) {
            return (existing, token)
        }
        return (ChessTranspositionTable(sizePowerOfTwo: tableSizePowerOfTwo), token)
    }

    public func checkin(gameId: String, token: UInt64, table: ChessTranspositionTable) {
        guard activeTokens[gameId] == token else { return }
        tables[gameId] = table
        touchLRU(gameId)
        evictOverflow()
    }

    public func evict(gameId: String) {
        activeTokens.removeValue(forKey: gameId)
        tables.removeValue(forKey: gameId)
        lruOrder.removeAll { $0 == gameId }
    }

    public func evictAll() {
        activeTokens.removeAll()
        tables.removeAll()
        lruOrder.removeAll()
    }

    public func residentCount() -> Int {
        tables.count
    }

    private func touchLRU(_ gameId: String) {
        lruOrder.removeAll { $0 == gameId }
        lruOrder.append(gameId)
    }

    private func evictOverflow() {
        while tables.count > maxGames, let oldest = lruOrder.first {
            lruOrder.removeFirst()
            tables.removeValue(forKey: oldest)
            activeTokens.removeValue(forKey: oldest)
        }
    }
}

public struct LichessDeepChessSelector: LichessMoveSelector {
    private let tableStore: ChessGameTableStore
    private let searchConfig: ChessDeepSearchConfig
    private let useOpeningBook: Bool
    private let bookSeedBase: UInt64
    private let fixedMoveBudgetMs: Int?

    public init(
        tableStore: ChessGameTableStore = ChessGameTableStore(),
        searchConfig: ChessDeepSearchConfig = ChessDeepSearchConfig(),
        useOpeningBook: Bool = true,
        bookSeedBase: UInt64 = 0x517C_C1B7_2722_0A95,
        fixedMoveBudgetMs: Int? = nil
    ) {
        self.tableStore = tableStore
        self.searchConfig = searchConfig
        self.useOpeningBook = useOpeningBook
        self.bookSeedBase = bookSeedBase
        self.fixedMoveBudgetMs = fixedMoveBudgetMs
    }

    @concurrent
    public func selectMove(for request: LichessMoveRequest) async throws -> LichessMoveChoice {
        let start = ContinuousClock.now
        let pos = request.position
        guard !pos.legalMask.isEmpty else {
            throw LichessBotError.invalidPosition("No legal moves in position \(pos.fen)")
        }
        if useOpeningBook, let book = ChessOpeningBook.lookup(
            position: pos, ply: request.ply, seed: Self.bookSeed(gameId: request.gameId, base: bookSeedBase)
        ) {
            return LichessMoveChoice(
                uci: book.uci,
                elapsedMs: Self.elapsedMilliseconds(since: start),
                searchScoreCp: 0,
                depthBin: 0,
                usedPreSearchOverride: false
            )
        }
        let budgetMs = resolvedBudgetMs(for: request)
        let deadline = start.advanced(by: .milliseconds(budgetMs))
        let checkedOut = await tableStore.checkout(gameId: request.gameId)
        var table = checkedOut.table
        let result = ChessDeepSearch.search(
            position: pos,
            deadline: deadline,
            table: &table,
            historyHashes: request.positionHistoryHashes,
            rootPriors: [:],
            config: searchConfig
        )
        await withTaskCancellationShield {
            await tableStore.checkin(gameId: request.gameId, token: checkedOut.token, table: table)
        }
        let uci = resolvedLegalUCI(result: result, position: pos)
        guard !uci.isEmpty else {
            throw LichessBotError.invalidPosition("Unable to map legal UCI move for \(pos.fen)")
        }
        return LichessMoveChoice(
            uci: uci,
            elapsedMs: Self.elapsedMilliseconds(since: start),
            searchScoreCp: Float(result.scoreCentipawns),
            depthBin: result.completedDepth,
            usedPreSearchOverride: false
        )
    }

    public func finishGame(gameId: String) async {
        await tableStore.evict(gameId: gameId)
    }

    public func residentTableCount() async -> Int {
        await tableStore.residentCount()
    }

    private func resolvedBudgetMs(for request: LichessMoveRequest) -> Int {
        if let fixed = fixedMoveBudgetMs { return max(1, fixed) }
        let budget = SolverResourceBudget(maxSteps: 1, totalFlops: 500_000, flopsBase: 10, flopsPerSim: 10, maxDepthBin: 3)
        let allocation = LichessClockBridge.allocateMove(
            state: request.state,
            clockConfig: request.clockConfig,
            botIsWhite: request.botIsWhite,
            ply: request.ply,
            budget: budget,
            activeGameCount: request.activeGameCount
        )
        return max(10, min(allocation.hardMilliseconds, allocation.softMilliseconds))
    }

    private func resolvedLegalUCI(result: ChessDeepSearchResult, position: Chess) -> String {
        if !result.bestUCI.isEmpty { return result.bestUCI }
        return LichessPositionReconstructor.legalUCI(position: position, chessAction: result.bestAction)
            ?? position.legalMovesUCI.first?.uci
            ?? ""
    }

    public static func bookSeed(gameId: String, base: UInt64) -> UInt64 {
        var hash = base
        for byte in gameId.utf8 {
            hash ^= UInt64(byte)
            hash &*= 0x1000_0000_01B3
        }
        return hash == 0 ? 1 : hash
    }

    public static func elapsedMilliseconds(since start: ContinuousClock.Instant) -> Double {
        let elapsed = start.duration(to: .now)
        return Double(elapsed.components.seconds) * 1000.0
            + Double(elapsed.components.attoseconds) / 1_000_000_000_000_000.0
    }
}
