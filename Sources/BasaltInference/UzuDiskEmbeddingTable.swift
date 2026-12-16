import BasaltCore
import Foundation
import MLX

public struct UzuDiskEmbeddingDeltaPlan: Sendable, Equatable {
    public let requestedRowIDs: [Int]
    public let prefetchedRowIDs: Set<Int>
    public let deltaRowIDs: [Int]

    public init(requestedRowIDs: [Int], aheadPrefetched: Set<Int> = []) {
        self.requestedRowIDs = requestedRowIDs
        var seen = aheadPrefetched
        var delta: [Int] = []
        delta.reserveCapacity(requestedRowIDs.count)
        for rowID in requestedRowIDs where seen.insert(rowID).inserted {
            delta.append(rowID)
        }
        self.prefetchedRowIDs = seen
        self.deltaRowIDs = delta
    }
}

public struct UzuPendingDiskEmbeddingLookup: Sendable, Equatable {
    public let plan: UzuDiskEmbeddingDeltaPlan
    public let deltaPrefetchCount: Int
    public let reusedPrefetchCount: Int

    public init(plan: UzuDiskEmbeddingDeltaPlan) {
        self.plan = plan
        self.deltaPrefetchCount = plan.deltaRowIDs.count
        var uniqueRequested: Set<Int> = []
        for rowID in plan.requestedRowIDs {
            uniqueRequested.insert(rowID)
        }
        self.reusedPrefetchCount = max(0, uniqueRequested.count - plan.deltaRowIDs.count)
    }
}

public struct UzuDiskEmbeddingRows: Sendable, Equatable {
    public let shape: [Int]
    public let values: [Float]

    public func toMLXArray() -> MLXArray {
        MLXArray(values, shape)
    }
}

public actor UzuDiskEmbeddingTable {
    private let store: NGramRowStore

    public init(store: sending NGramRowStore) {
        self.store = store
    }

    public init(shards: [URL], config: NGramRowStoreConfig = NGramRowStoreConfig()) throws(BasaltError) {
        self.store = try NGramRowStore(shards: shards, config: config)
    }

    public var totalRows: Int { store.index.totalRows }
    public var embedDim: Int { store.index.embedDim }
    public var stats: NGramRowCacheStats { store.stats }

    public func startLookup(
        rowIDs: [Int],
        ahead: UzuPendingDiskEmbeddingLookup? = nil
    ) throws(BasaltError) -> UzuPendingDiskEmbeddingLookup {
        let prior = ahead?.plan.prefetchedRowIDs ?? []
        let plan = UzuDiskEmbeddingDeltaPlan(requestedRowIDs: rowIDs, aheadPrefetched: prior)
        if !plan.deltaRowIDs.isEmpty {
            try store.prefetch(plan.deltaRowIDs)
        }
        return UzuPendingDiskEmbeddingLookup(plan: plan)
    }

    public func finishLookup(_ pending: UzuPendingDiskEmbeddingLookup) throws(BasaltError) -> UzuDiskEmbeddingRows {
        let rows = try store.lookup(pending.plan.requestedRowIDs).asType(.float32)
        eval(rows)
        return UzuDiskEmbeddingRows(shape: rows.shape, values: rows.asArray(Float.self))
    }

    public func lookup(_ rowIDs: [Int]) throws(BasaltError) -> UzuDiskEmbeddingRows {
        let pending = try startLookup(rowIDs: rowIDs)
        return try finishLookup(pending)
    }

    public func close() {
        store.close()
    }
}

extension DiskEmbeddingLoader {
    static func openUzuTable(
        shards: [URL],
        config: NGramRowStoreConfig = NGramRowStoreConfig()
    ) throws(BasaltError) -> UzuDiskEmbeddingTable {
        try UzuDiskEmbeddingTable(shards: shards, config: config)
    }
}
