import BasaltCore
import Foundation
import NIOCore

package actor MetricsSnapshotCache {
    package struct Stats: Sendable, Equatable {
        package var hits: Int = 0
        package var misses: Int = 0
        package var coalesced: Int = 0
    }

    private let ttlSeconds: Double
    private let clock: @Sendable () -> Double
    private var cachedText: String?
    private var cachedAt: Double = -.infinity
    private var generation: UInt64 = 0
    private var inFlight: Task<String, Never>?
    private var stats = Stats()

    package init(
        ttlSeconds: Double = 0.25,
        clock: @escaping @Sendable () -> Double = { ProcessInfo.processInfo.systemUptime }
    ) {
        self.ttlSeconds = max(0, ttlSeconds)
        self.clock = clock
    }

    package var currentStats: Stats { stats }

    package func render(
        producer: @escaping @Sendable () async -> String
    ) async -> String {
        let now = clock()
        if let cachedText, ttlSeconds > 0, (now - cachedAt) < ttlSeconds {
            stats.hits += 1
            return cachedText
        }
        if let running = inFlight {
            stats.coalesced += 1
            return await running.value
        }
        stats.misses += 1
        let gen = generation
        let task = Task { @concurrent in
            await producer()
        }
        inFlight = task
        let rendered = await task.value
        if gen == generation {
            inFlight = nil
            cachedText = rendered
            cachedAt = clock()
        }
        return rendered
    }

    package func invalidate() {
        generation &+= 1
        inFlight = nil
        cachedText = nil
        cachedAt = -.infinity
    }
}
