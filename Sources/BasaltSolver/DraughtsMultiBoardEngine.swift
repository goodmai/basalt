import BasaltEnvs

public struct Draughts100MoveRequest: Sendable {
    public let gameId: String
    public let position: Draughts100
    public let historyHashes: [UInt64]
    public let baseTimeLimit: Duration
    public let activeGameCount: Int
    public let maxDepth: Int?
    public let maxNodes: Int

    public init(
        gameId: String,
        position: Draughts100,
        historyHashes: [UInt64] = [],
        baseTimeLimit: Duration = .milliseconds(100),
        activeGameCount: Int = 1,
        maxDepth: Int? = nil
    ) {
        self.gameId = gameId
        self.position = position
        self.historyHashes = historyHashes
        self.baseTimeLimit = baseTimeLimit
        self.activeGameCount = max(1, activeGameCount)
        self.maxDepth = maxDepth
        self.maxNodes = Int.max
    }
}

public struct CheckersMoveRequest: Sendable {
    public let gameId: String
    public let position: Checkers
    public let historyHashes: [UInt64]
    public let baseTimeLimit: Duration
    public let activeGameCount: Int
    public let maxDepth: Int?
    public let maxNodes: Int

    public init(
        gameId: String,
        position: Checkers,
        historyHashes: [UInt64] = [],
        baseTimeLimit: Duration = .milliseconds(100),
        activeGameCount: Int = 1,
        maxDepth: Int? = nil
    ) {
        self.gameId = gameId
        self.position = position
        self.historyHashes = historyHashes
        self.baseTimeLimit = baseTimeLimit
        self.activeGameCount = max(1, activeGameCount)
        self.maxDepth = maxDepth
        self.maxNodes = Int.max
    }
}

public struct DraughtsTableLease: Sendable {
    public let table: DraughtsTranspositionTable
    public let epoch: UInt64

    public init(table: DraughtsTranspositionTable, epoch: UInt64) {
        self.table = table
        self.epoch = epoch
    }
}

public actor DraughtsTableStore {
    private struct Slot {
        var table: DraughtsTranspositionTable
        var lastUsed: UInt64
    }

    public let maxGames: Int
    public let tableCapacity: Int
    private var slots: [String: Slot] = [:]
    private var epochs: [String: UInt64] = [:]
    private var tick: UInt64 = 0
    private var nextEpoch: UInt64 = 1

    public init(
        maxGames: Int = 16,
        tableCapacity: Int = DraughtsTranspositionTable.defaultCapacity
    ) {
        self.maxGames = max(1, maxGames)
        self.tableCapacity = tableCapacity
    }

    public var activeSlotCount: Int { slots.count }

    public func hasSlot(for gameId: String) -> Bool {
        slots[gameId] != nil
    }

    public func checkout(gameId: String) -> DraughtsTableLease {
        let epoch: UInt64
        if let existingEpoch = epochs[gameId] {
            epoch = existingEpoch
        } else {
            epoch = nextEpoch
            nextEpoch &+= 1
            epochs[gameId] = epoch
        }
        if let existing = slots.removeValue(forKey: gameId) {
            return DraughtsTableLease(table: existing.table, epoch: epoch)
        }
        return DraughtsTableLease(table: DraughtsTranspositionTable(capacity: tableCapacity), epoch: epoch)
    }

    public func checkin(gameId: String, table: consuming DraughtsTranspositionTable, epoch: UInt64) {
        guard epochs[gameId] == epoch else { return }
        tick &+= 1
        slots[gameId] = Slot(table: table, lastUsed: tick)
        evictIfNeeded()
    }

    public func finishGame(gameId: String) {
        slots.removeValue(forKey: gameId)
        epochs.removeValue(forKey: gameId)
    }

    private func evictIfNeeded() {
        while slots.count > maxGames {
            var oldestKey: String?
            var oldestTick = UInt64.max
            for (key, slot) in slots where slot.lastUsed < oldestTick {
                oldestTick = slot.lastUsed
                oldestKey = key
            }
            guard let victim = oldestKey else { break }
            slots.removeValue(forKey: victim)
            epochs.removeValue(forKey: victim)
        }
    }
}

public struct DraughtsMultiBoardEngine: Sendable {
    public let store: DraughtsTableStore
    public let defaultMaxDepth: Int
    public let minTimeLimit: Duration

    public init(
        maxGames: Int = 16,
        tableCapacity: Int = DraughtsTranspositionTable.defaultCapacity,
        defaultMaxDepth: Int = 20,
        minTimeLimit: Duration = .milliseconds(5)
    ) {
        self.store = DraughtsTableStore(maxGames: maxGames, tableCapacity: tableCapacity)
        self.defaultMaxDepth = max(1, defaultMaxDepth)
        self.minTimeLimit = minTimeLimit
    }

    public init(
        store: DraughtsTableStore,
        defaultMaxDepth: Int = 20,
        minTimeLimit: Duration = .milliseconds(5)
    ) {
        self.store = store
        self.defaultMaxDepth = max(1, defaultMaxDepth)
        self.minTimeLimit = minTimeLimit
    }

    public static func scaledTimeLimit(
        base: Duration,
        activeGameCount: Int,
        minLimit: Duration = .milliseconds(5)
    ) -> Duration {
        let count = max(1, activeGameCount)
        let components = base.components
        let baseNanos = Double(components.seconds) * 1e9 + Double(components.attoseconds) * 1e-9
        let minComp = minLimit.components
        let minNanos = Double(minComp.seconds) * 1e9 + Double(minComp.attoseconds) * 1e-9
        let scaledNanos = max(minNanos, (baseNanos * 2.0) / Double(count + 1))
        return .nanoseconds(Int64(scaledNanos.rounded()))
    }

    public func selectDraughts100Move(request: Draughts100MoveRequest) async -> DraughtsSearchResult {
        let lease = await store.checkout(gameId: request.gameId)
        var table = lease.table
        let scaled = Self.scaledTimeLimit(
            base: request.baseTimeLimit,
            activeGameCount: request.activeGameCount,
            minLimit: minTimeLimit)
        let config = DraughtsSearchConfig(
            maxDepth: request.maxDepth ?? defaultMaxDepth,
            timeLimit: scaled,
            maxNodes: request.maxNodes)
        let result = DraughtsDeepSearch.search(
            request.position,
            config: config,
            historyHashes: request.historyHashes,
            table: &table)
        let tableToReturn = table
        await withTaskCancellationShield {
            await store.checkin(gameId: request.gameId, table: tableToReturn, epoch: lease.epoch)
        }
        return result
    }

    public func selectCheckersMove(request: CheckersMoveRequest) async -> DraughtsSearchResult {
        let lease = await store.checkout(gameId: request.gameId)
        var table = lease.table
        let scaled = Self.scaledTimeLimit(
            base: request.baseTimeLimit,
            activeGameCount: request.activeGameCount,
            minLimit: minTimeLimit)
        let config = DraughtsSearchConfig(
            maxDepth: request.maxDepth ?? defaultMaxDepth,
            timeLimit: scaled,
            maxNodes: request.maxNodes)
        let result = DraughtsDeepSearch.search(
            request.position,
            config: config,
            historyHashes: request.historyHashes,
            table: &table)
        let tableToReturn = table
        await withTaskCancellationShield {
            await store.checkin(gameId: request.gameId, table: tableToReturn, epoch: lease.epoch)
        }
        return result
    }

    public func finishGame(gameId: String) async {
        await store.finishGame(gameId: gameId)
    }
}
