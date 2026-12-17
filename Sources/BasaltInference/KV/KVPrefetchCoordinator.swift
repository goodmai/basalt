import BasaltCore
import Foundation

public struct KVPrefetchStats: Sendable, Equatable {
    public var scheduledCount: Int = 0
    public var completedCount: Int = 0
    public var drainedCount: Int = 0
    public var bufferAllocations: Int = 0
}

private struct KVPrefetchResult: Sendable {
    let buffer: [UInt8]
    let bytes: Int
}

private struct KVInFlightPrefetch {
    let layer: Int
    let generation: UInt64
    let task: Task<KVPrefetchResult, any Error>
}

public actor KVPrefetchCoordinator {
    private var staging: [UInt8]
    private var allocatedCapacity: Int
    private var isBufferInUse = false
    private var generation: UInt64 = 0
    private var inFlight: KVInFlightPrefetch?
    private var releaseWaiters: [(id: UInt64, continuation: CheckedContinuation<Void, Never>)] = []
    private var nextWaiterId: UInt64 = 1
    public private(set) var stats = KVPrefetchStats()

    public init(initialCapacity: Int = 0) {
        self.staging = initialCapacity > 0 ? [UInt8](repeating: 0, count: initialCapacity) : []
        self.allocatedCapacity = initialCapacity
        if initialCapacity > 0 {
            self.stats.bufferAllocations = 1
        }
    }

    public var stagingCapacity: Int { staging.count }

    public func schedulePrefetch(
        layer: Int,
        fetch: @Sendable @escaping (inout [UInt8]) throws -> Int
    ) async {
        while inFlight != nil || isBufferInUse {
            if Task.isCancelled { return }
            if inFlight != nil { await cancelAndReclaimInFlight() }
            if isBufferInUse { await waitForStagingRelease() }
        }
        if Task.isCancelled { return }
        let myGen = generation &+ 1
        generation = myGen
        var ownedBuffer = [UInt8]()
        swap(&ownedBuffer, &staging)
        let seedBuffer = ownedBuffer
        stats.scheduledCount += 1
        let task = Task<KVPrefetchResult, any Error> { @concurrent in
            var buf = seedBuffer
            let written = try fetch(&buf)
            return KVPrefetchResult(buffer: buf, bytes: written)
        }
        inFlight = KVInFlightPrefetch(layer: layer, generation: myGen, task: task)
    }

    public func awaitReady(forLayer layer: Int) async throws(BasaltError) -> [UInt8]? {
        guard let current = inFlight, current.layer == layer else {
            return nil
        }
        let expectedGen = current.generation
        let outcome: Result<KVPrefetchResult, any Error>
        do {
            outcome = .success(try await current.task.value)
        } catch {
            outcome = .failure(error)
        }
        guard generation == expectedGen else { return nil }
        inFlight = nil
        switch outcome {
        case .success(let result):
            if result.buffer.count > allocatedCapacity {
                stats.bufferAllocations += 1
                allocatedCapacity = result.buffer.count
            }
            staging = result.buffer
            isBufferInUse = true
            stats.completedCount += 1
            let count = max(0, min(result.bytes, staging.count))
            return Array(staging[..<count])
        case .failure(let error):
            if error is CancellationError { throw .cancelled }
            if let basalt = error as? BasaltError { throw basalt }
            throw .inferenceHardwareFailure(reason: "kv prefetch failed: \(error.localizedDescription)")
        }
    }

    public func releaseStaging() {
        isBufferInUse = false
        let waiters = releaseWaiters
        releaseWaiters.removeAll(keepingCapacity: true)
        for entry in waiters {
            entry.continuation.resume()
        }
    }

    public func drain() async {
        await withTaskCancellationShield {
            await cancelAndReclaimInFlight()
            releaseStaging()
            stats.drainedCount += 1
        }
    }

    private func waitForStagingRelease() async {
        while isBufferInUse && !Task.isCancelled {
            let wid = nextWaiterId
            nextWaiterId &+= 1
            await withTaskCancellationHandler {
                await withCheckedContinuation { continuation in
                    releaseWaiters.append((id: wid, continuation: continuation))
                }
            } onCancel: {
                Task { await self.cancelWaiter(id: wid) }
            }
        }
    }

    private func cancelWaiter(id: UInt64) {
        guard let idx = releaseWaiters.firstIndex(where: { $0.id == id }) else { return }
        let entry = releaseWaiters.remove(at: idx)
        entry.continuation.resume()
    }

    private func cancelAndReclaimInFlight() async {
        guard let current = inFlight else { return }
        let expectedGen = current.generation
        current.task.cancel()
        if let recovered = try? await current.task.value, generation == expectedGen {
            staging = recovered.buffer
        }
        if generation == expectedGen {
            inFlight = nil
        }
    }
}
