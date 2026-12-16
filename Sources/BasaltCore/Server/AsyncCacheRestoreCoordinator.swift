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

    private struct ActiveRestore {
        let id: UUID
        let epoch: UInt64
        let task: Task<Payload, any Error>
        var waiterIDs: Set<UUID>
    }

    private var epoch: UInt64 = 0
    private var stats = Stats()
    private var activeRestores: [String: ActiveRestore] = [:]

    public init() {}

    public func bumpEpoch() {
        epoch &+= 1
        let pending = activeRestores
        activeRestores.removeAll()
        stats.inFlight = 0
        for entry in pending.values {
            entry.task.cancel()
        }
    }

    public var currentStats: Stats { stats }

    package func waiterCount(for key: String) -> Int {
        activeRestores[key]?.waiterIDs.count ?? 0
    }

    private func releaseWaiter(key: String, entryID: UUID, waiterID: UUID) {
        guard var current = activeRestores[key], current.id == entryID else { return }
        guard current.waiterIDs.remove(waiterID) != nil else { return }
        if current.waiterIDs.isEmpty {
            activeRestores.removeValue(forKey: key)
            current.task.cancel()
            stats.inFlight = max(0, stats.inFlight - 1)
        } else {
            activeRestores[key] = current
        }
    }

    public func restore(
        key: String,
        noStore: Bool = false,
        loader: @escaping @Sendable () async throws -> Payload
    ) async -> CacheRestoreOutcome<Payload> {
        if noStore {
            stats.skippedNoStore += 1
            return .skippedNoStore
        }
        if Task.isCancelled {
            stats.cancelled += 1
            return .cancelled
        }
        let expectedEpoch = epoch
        let waiterID = UUID()
        let task: Task<Payload, any Error>
        let entryID: UUID
        if var existing = activeRestores[key] {
            existing.waiterIDs.insert(waiterID)
            activeRestores[key] = existing
            task = existing.task
            entryID = existing.id
        } else {
            stats.started += 1
            stats.inFlight += 1
            let created = Task { @concurrent in
                try Task.checkCancellation()
                return try await loader()
            }
            entryID = UUID()
            activeRestores[key] = ActiveRestore(
                id: entryID,
                epoch: expectedEpoch,
                task: created,
                waiterIDs: [waiterID]
            )
            task = created
        }
        defer { releaseWaiter(key: key, entryID: entryID, waiterID: waiterID) }
        return await withTaskCancellationHandler {
            await awaitOutcome(task: task, expectedEpoch: expectedEpoch)
        } onCancel: {
            Task { await self.releaseWaiter(key: key, entryID: entryID, waiterID: waiterID) }
        }
    }

    private func awaitOutcome(
        task: Task<Payload, any Error>,
        expectedEpoch: UInt64
    ) async -> CacheRestoreOutcome<Payload> {
        guard !Task.isCancelled else {
            stats.cancelled += 1
            return .cancelled
        }
        do {
            let value = try await task.value
            guard !Task.isCancelled else {
                stats.cancelled += 1
                return .cancelled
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
