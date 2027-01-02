import BasaltCore
import Foundation

public struct KVPrefetchStats: Sendable, Equatable {
    public var scheduledCount: Int = 0
    public var completedCount: Int = 0
    public var drainedCount: Int = 0
    public var bufferAllocations: Int = 0
}

private struct KVPrefetchOutcome: Sendable {
    let buffer: [UInt8]
    let result: Result<Int, any Error>
}

private struct KVInFlightPrefetch {
    let layer: Int
    let generation: UInt64
    let task: Task<KVPrefetchOutcome, Never>
    var consumerClaimed: Bool
}

private enum KVPrefetchPhase {
    case idle
    case inFlight(KVInFlightPrefetch)
    case reclaiming(generation: UInt64)
    case leased(generation: UInt64)

    var isReclaiming: Bool {
        if case .reclaiming = self { return true }
        return false
    }

    var isLeased: Bool {
        if case .leased = self { return true }
        return false
    }

    var hasClaimedConsumer: Bool {
        if case .inFlight(let active) = self { return active.consumerClaimed }
        return false
    }

    func isReclaiming(generation expected: UInt64) -> Bool {
        if case .reclaiming(let active) = self { return active == expected }
        return false
    }
}

private enum KVPhaseWaitCondition: Sendable {
    case whileReclaiming
    case whileLeased
    case whileReclaimingGeneration(UInt64)
}

enum KVPrefetchObserverCondition: Sendable {
    case reclaiming
    case consumerClaimed
    case phaseWaitersAtLeast(Int)
}

public actor KVPrefetchCoordinator {
    private var staging: [UInt8]
    private var allocatedCapacity: Int
    private var phase: KVPrefetchPhase = .idle
    private var generation: UInt64 = 0
    private var phaseWaiters: [(id: UInt64, continuation: CheckedContinuation<Void, Never>)] = []
    private var observerWaiters: [CheckedContinuation<Void, Never>] = []
    private var nextWaiterId: UInt64 = 1
    public private(set) var stats = KVPrefetchStats()

    public init(initialCapacity: Int = 0) {
        let cap = max(0, initialCapacity)
        self.staging = cap > 0 ? [UInt8](repeating: 0, count: cap) : []
        self.allocatedCapacity = cap
        if cap > 0 {
            self.stats.bufferAllocations = 1
        }
    }

    public var stagingCapacity: Int { staging.count }
    var isReclaiming: Bool { phase.isReclaiming }
    var isLeased: Bool { phase.isLeased }
    var hasClaimedConsumer: Bool { phase.hasClaimedConsumer }

    public func schedulePrefetch(
        layer: Int,
        fetch: @Sendable @escaping (inout [UInt8]) throws -> Int
    ) async {
        await schedulePrefetchAsync(layer: layer) { buf in
            try fetch(&buf)
        }
    }

    func schedulePrefetchAsync(
        layer: Int,
        fetch: @Sendable @escaping (inout [UInt8]) async throws -> Int
    ) async {
        while true {
            if Task.isCancelled { return }
            switch phase {
            case .idle:
                ensureStagingCapacity()
                let myGen = generation &+ 1
                generation = myGen
                var ownedBuffer = [UInt8]()
                swap(&ownedBuffer, &staging)
                let seedBuffer = ownedBuffer
                stats.scheduledCount += 1
                let task = Task<KVPrefetchOutcome, Never> { @concurrent in
                    var buf = seedBuffer
                    do {
                        let written = try await fetch(&buf)
                        return KVPrefetchOutcome(buffer: buf, result: .success(written))
                    } catch {
                        return KVPrefetchOutcome(buffer: buf, result: .failure(error))
                    }
                }
                phase = .inFlight(KVInFlightPrefetch(layer: layer, generation: myGen, task: task, consumerClaimed: false))
                notifyObservers()
                return
            case .inFlight:
                await cancelAndReclaimInFlight()
            case .reclaiming:
                await waitForPhaseChange(.whileReclaiming)
            case .leased:
                await waitForPhaseChange(.whileLeased)
            }
        }
    }

    public func awaitReady(forLayer layer: Int) async throws(BasaltError) -> [UInt8]? {
        guard case .inFlight(var current) = phase, current.layer == layer, !current.consumerClaimed else {
            return nil
        }
        current.consumerClaimed = true
        phase = .inFlight(current)
        notifyObservers()
        let expectedGen = current.generation
        let outcome = await current.task.value
        guard case .inFlight(let active) = phase, active.generation == expectedGen else {
            return nil
        }
        switch outcome.result {
        case .success(let written):
            let count = max(0, min(written, outcome.buffer.count))
            let payload = Array(outcome.buffer[..<count])
            restoreStaging(from: outcome.buffer)
            if Task.isCancelled {
                phase = .idle
                resumePhaseWaiters()
                throw .cancelled
            }
            phase = .leased(generation: expectedGen)
            stats.completedCount += 1
            notifyObservers()
            return payload
        case .failure(let error):
            restoreStaging(from: outcome.buffer)
            phase = .idle
            resumePhaseWaiters()
            throw Self.mapFetchError(error)
        }
    }

    public func releaseStaging() {
        guard case .leased(let leasedGen) = phase else { return }
        releaseLeased(expectedGeneration: leasedGen)
    }

    public func drain() async {
        await withTaskCancellationShield {
            switch phase {
            case .idle:
                break
            case .inFlight:
                await cancelAndReclaimInFlight()
            case .reclaiming(let activeGen):
                await waitForPhaseChange(.whileReclaimingGeneration(activeGen))
            case .leased(let leasedGen):
                releaseLeased(expectedGeneration: leasedGen)
            }
            stats.drainedCount += 1
        }
    }
}

extension KVPrefetchCoordinator {
    func awaitObserver(_ condition: KVPrefetchObserverCondition) async {
        while !matchesObserver(condition) {
            await withCheckedContinuation { continuation in
                if matchesObserver(condition) {
                    continuation.resume()
                } else {
                    observerWaiters.append(continuation)
                }
            }
        }
    }

    private func matchesObserver(_ condition: KVPrefetchObserverCondition) -> Bool {
        switch condition {
        case .reclaiming: phase.isReclaiming
        case .consumerClaimed: phase.hasClaimedConsumer
        case .phaseWaitersAtLeast(let count): phaseWaiters.count >= count
        }
    }
}

private extension KVPrefetchCoordinator {
    func restoreStaging(from returned: [UInt8]) {
        if returned.count > allocatedCapacity {
            stats.bufferAllocations += 1
            allocatedCapacity = returned.count
            staging = returned
        } else if returned.count >= allocatedCapacity {
            staging = returned
        } else {
            staging = [UInt8](repeating: 0, count: allocatedCapacity)
            stats.bufferAllocations += 1
        }
    }

    func ensureStagingCapacity() {
        if staging.count < allocatedCapacity {
            staging = [UInt8](repeating: 0, count: allocatedCapacity)
            stats.bufferAllocations += 1
        }
    }

    func releaseLeased(expectedGeneration: UInt64) {
        guard case .leased(let leasedGen) = phase, leasedGen == expectedGeneration else { return }
        phase = .idle
        resumePhaseWaiters()
    }

    func notifyObservers() {
        guard !observerWaiters.isEmpty else { return }
        let waiters = observerWaiters
        observerWaiters.removeAll(keepingCapacity: true)
        for continuation in waiters {
            continuation.resume()
        }
    }

    func resumePhaseWaiters() {
        let waiters = phaseWaiters
        phaseWaiters.removeAll(keepingCapacity: true)
        for entry in waiters {
            entry.continuation.resume()
        }
        notifyObservers()
    }

    func matches(_ condition: KVPhaseWaitCondition) -> Bool {
        switch condition {
        case .whileReclaiming: phase.isReclaiming
        case .whileLeased: phase.isLeased
        case .whileReclaimingGeneration(let expected): phase.isReclaiming(generation: expected)
        }
    }

    func waitForPhaseChange(_ condition: KVPhaseWaitCondition) async {
        while matches(condition) && !Task.isCancelled {
            let wid = nextWaiterId
            nextWaiterId &+= 1
            await withTaskCancellationHandler {
                await withCheckedContinuation { continuation in
                    if Task.isCancelled || !matches(condition) {
                        continuation.resume()
                    } else {
                        phaseWaiters.append((id: wid, continuation: continuation))
                        notifyObservers()
                    }
                }
            } onCancel: {
                Task { await self.cancelWaiter(id: wid) }
            }
        }
    }

    func cancelWaiter(id: UInt64) {
        guard let idx = phaseWaiters.firstIndex(where: { $0.id == id }) else { return }
        let entry = phaseWaiters.remove(at: idx)
        entry.continuation.resume()
        notifyObservers()
    }

    func cancelAndReclaimInFlight() async {
        await withTaskCancellationShield {
            guard case .inFlight(let current) = phase else { return }
            generation &+= 1
            let cancelGen = generation
            phase = .reclaiming(generation: cancelGen)
            notifyObservers()
            current.task.cancel()
            let outcome = await current.task.value
            restoreStaging(from: outcome.buffer)
            if case .reclaiming(let activeGen) = phase, activeGen == cancelGen {
                phase = .idle
                resumePhaseWaiters()
            }
        }
    }

    nonisolated static func mapFetchError(_ error: any Error) -> BasaltError {
        if error is CancellationError { return .cancelled }
        if let basalt = error as? BasaltError { return basalt }
        return .inferenceHardwareFailure(reason: "kv prefetch failed: \(error.localizedDescription)")
    }
}
