import Foundation
import Synchronization

public final class SharedChessTranspositionTable: Sendable {
    private final class Stripe: Sendable {
        let mutex: Synchronization::Mutex<ChessTranspositionTable>

        init(sizePowerOfTwo: Int) {
            self.mutex = Synchronization::Mutex(ChessTranspositionTable(sizePowerOfTwo: sizePowerOfTwo))
        }
    }

    private let stripes: [Stripe]
    private let stripeMask: UInt64
    private let stripeShift: UInt64

    public init(totalSizePowerOfTwo: Int = 20, stripeCountPowerOfTwo: Int = 7) {
        let stripePow = max(0, min(8, stripeCountPowerOfTwo))
        let totalPow = max(stripePow + 8, min(22, totalSizePowerOfTwo))
        let perStripePow = totalPow - stripePow
        let count = 1 << stripePow
        self.stripes = (0 ..< count).map { _ in Stripe(sizePowerOfTwo: perStripePow) }
        self.stripeMask = UInt64(count - 1)
        self.stripeShift = UInt64(64 - stripePow)
    }

    public var capacity: Int {
        stripes.reduce(0) { total, stripe in
            total + stripe.mutex.withLock { $0.capacity }
        }
    }

    public func newSearchGeneration() {
        for stripe in stripes {
            stripe.mutex.withLock { $0.newSearchGeneration() }
        }
    }

    public func clear() {
        for stripe in stripes {
            stripe.mutex.withLock { $0.clear() }
        }
    }

    public func probe(hash: UInt64, ply: Int) -> ChessTTProbeResult? {
        let idx = Int((hash >> stripeShift) & stripeMask)
        return stripes[idx].mutex.withLock { $0.probe(hash: hash, ply: ply) }
    }

    public func store(
        hash: UInt64,
        depth: Int,
        score: Int32,
        bound: ChessTTBound,
        bestAction: Int32,
        ply: Int
    ) {
        let idx = Int((hash >> stripeShift) & stripeMask)
        stripes[idx].mutex.withLock { table in
            table.store(hash: hash, depth: depth, score: score, bound: bound, bestAction: bestAction, ply: ply)
        }
    }
}

public actor SharedChessGameTableStore {
    private var tables: [String: SharedChessTranspositionTable] = [:]
    private var lruOrder: [String] = []
    private let maxGames: Int
    private let totalSizePowerOfTwo: Int

    public init(maxGames: Int = 16, totalSizePowerOfTwo: Int = 20) {
        self.maxGames = max(1, maxGames)
        self.totalSizePowerOfTwo = max(14, min(22, totalSizePowerOfTwo))
    }

    public func table(for gameId: String) -> SharedChessTranspositionTable {
        touchLRU(gameId)
        if let existing = tables[gameId] {
            return existing
        }
        let created = SharedChessTranspositionTable(totalSizePowerOfTwo: totalSizePowerOfTwo)
        tables[gameId] = created
        evictOverflow()
        return created
    }

    public func evict(gameId: String) {
        tables.removeValue(forKey: gameId)
        lruOrder.removeAll { $0 == gameId }
    }

    public func evictAll() {
        tables.removeAll()
        lruOrder.removeAll()
    }

    private func touchLRU(_ gameId: String) {
        lruOrder.removeAll { $0 == gameId }
        lruOrder.append(gameId)
    }

    private func evictOverflow() {
        while tables.count > maxGames, let oldest = lruOrder.first {
            lruOrder.removeFirst()
            tables.removeValue(forKey: oldest)
        }
    }
}
