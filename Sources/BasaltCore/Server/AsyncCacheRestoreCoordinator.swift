import Foundation

public enum CacheRestoreOutcome<Payload: Sendable>: Sendable {
    case restored(Payload)
    case skippedNoStore
    case cancelled
    case staleEpoch
    case failed(String)
}

public actor AsyncCacheRestoreCoordinator<Payload: Sendable> {
    public struct Stats: Sendable, Equatable {
        public var started: Int = 0
        public var completed: Int = 0
        public var skippedNoStore: Int = 0
        public var cancelled: Int = 0
        public var staleDrops: Int = 0
        public var inFlight: Int = 0
    }

    private var epoch: UInt64 = 0
    private var stats = Stats()
    private var activeRestores: [String: Task<Payload, any Error>] = [:]

    public init() {}

    public func bumpEpoch() {
        epoch &+= 1
        let pending = activeRestores
        activeRestores.removeAll()
        for task in pending.values {
            task.cancel()
        }
    }

    public var currentStats: Stats { stats }

    public func restore(
        key: String,
        noStore: Bool = false,
        loader: @escaping @Sendable () async throws -> Payload
    ) async -> CacheRestoreOutcome<Payload> {
        if noStore {
            stats.skippedNoStore += 1
            return .skippedNoStore
        }
        let expectedEpoch = epoch
        let task: Task<Payload, any Error>
        let owner: Bool
        if let existing = activeRestores[key] {
            task = existing
            owner = false
        } else {
            stats.started += 1
            stats.inFlight += 1
            let created = Task { @concurrent in
                try Task.checkCancellation()
                return try await loader()
            }
            activeRestores[key] = created
            task = created
            owner = true
        }
        defer {
            if owner {
                activeRestores.removeValue(forKey: key)
                stats.inFlight = max(0, stats.inFlight - 1)
            }
        }
        do {
            let value = try await withTaskCancellationHandler {
                try await task.value
            } onCancel: {
                if owner { task.cancel() }
            }
            guard epoch == expectedEpoch else {
                stats.staleDrops += 1
                return .staleEpoch
            }
            stats.completed += 1
            return .restored(value)
        } catch is CancellationError {
            stats.cancelled += 1
            return .cancelled
        } catch {
            return .failed(error.localizedDescription)
        }
    }
}
