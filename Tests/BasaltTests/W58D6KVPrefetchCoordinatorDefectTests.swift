import Foundation
import Synchronization
import Testing
@testable import BasaltCore
@testable import BasaltInference

private final class W58AtomicBox<Value: Sendable>: Sendable {
    private let storage: Mutex<Value>

    init(_ initial: Value) {
        self.storage = Mutex(initial)
    }

    func set(_ value: Value) {
        storage.withLock { $0 = value }
    }

    var value: Value {
        storage.withLock { $0 }
    }
}

private actor W58AsyncPrefetchGate {
    private var entered = false
    private var released = false
    private var enterWaiter: CheckedContinuation<Void, Never>?
    private var releaseWaiter: CheckedContinuation<Void, Never>?

    func enterAndWait() async {
        entered = true
        enterWaiter?.resume()
        enterWaiter = nil
        if released { return }
        await withCheckedContinuation { continuation in
            if released { continuation.resume() } else { releaseWaiter = continuation }
        }
    }

    func waitEntered() async {
        if entered { return }
        await withCheckedContinuation { continuation in
            if entered { continuation.resume() } else { enterWaiter = continuation }
        }
    }

    func release() {
        released = true
        releaseWaiter?.resume()
        releaseWaiter = nil
    }
}

@Suite("W58D6KVPrefetchCoordinatorDefectTests", .serialized)
struct W58D6KVPrefetchCoordinatorDefectTests {
    @Test("KVPrefetchCoordinator restores staging capacity on thrown fetch with or without buffer shrink")
    func thrownFetchRestoresCapacity() async throws {
        let coordinator = KVPrefetchCoordinator(initialCapacity: 32)
        await coordinator.schedulePrefetch(layer: 0) { _ in
            throw BasaltError.invalidRequestStructure(details: "simulated fetch failure")
        }
        await #expect(throws: BasaltError.self) {
            _ = try await coordinator.awaitReady(forLayer: 0)
        }
        #expect(await coordinator.stagingCapacity >= 32)

        let secondBufCount = W58AtomicBox<Int>(-1)
        await coordinator.schedulePrefetch(layer: 1) { buf in
            let count = buf.count
            secondBufCount.set(count)
            if count > 0 { buf[0] = 77 }
            return min(1, count)
        }
        let recovered = try #require(await coordinator.awaitReady(forLayer: 1))
        #expect(secondBufCount.value >= 32)
        #expect(recovered == [77])
        #expect(await coordinator.stats.bufferAllocations == 1)
        await coordinator.releaseStaging()

        await coordinator.schedulePrefetch(layer: 2) { buf in
            buf.removeAll()
            throw BasaltError.invalidRequestStructure(details: "shrunk throw")
        }
        await #expect(throws: BasaltError.self) {
            _ = try await coordinator.awaitReady(forLayer: 2)
        }
        let thirdBufCount = W58AtomicBox<Int>(-1)
        await coordinator.schedulePrefetch(layer: 3) { buf in
            let count = buf.count
            thirdBufCount.set(count)
            if count > 0 { buf[0] = 99 }
            return min(1, count)
        }
        let afterShrink = try #require(await coordinator.awaitReady(forLayer: 3))
        #expect(thirdBufCount.value >= 32 && afterShrink == [99])
        await coordinator.releaseStaging()
    }

    @Test("KVPrefetchCoordinator guards reclaiming phase across await and never releases a newer generation on drain")
    func blockedDrainSerializesNewScheduleAndPreservesNewerGeneration() async throws {
        let coordinator = KVPrefetchCoordinator(initialCapacity: 32)
        let drainGate = W58AsyncPrefetchGate()

        await coordinator.schedulePrefetchAsync(layer: 0) { _ in
            await drainGate.enterAndWait()
            throw BasaltError.invalidRequestStructure(details: "cancelled producer throw")
        }
        await drainGate.waitEntered()

        let drainTask = Task { await coordinator.drain() }
        await coordinator.awaitObserver(.reclaiming)

        let nextBufCount = W58AtomicBox<Int>(-1)
        let nextStarted = W58AtomicBox<Bool>(false)
        let nextSchedule = Task {
            await coordinator.schedulePrefetchAsync(layer: 1) { buf in
                nextStarted.set(true)
                let count = buf.count
                nextBufCount.set(count)
                if count > 0 { buf[0] = 88 }
                return min(1, count)
            }
        }
        await coordinator.awaitObserver(.phaseWaitersAtLeast(1))
        #expect(!nextStarted.value)
        await coordinator.releaseStaging()
        #expect(await coordinator.isReclaiming)

        await drainGate.release()
        await drainTask.value
        await nextSchedule.value
        let layer1 = try #require(await coordinator.awaitReady(forLayer: 1))
        #expect(nextBufCount.value >= 32 && layer1 == [88])
        #expect(await coordinator.isLeased)
        await coordinator.releaseStaging()
        #expect(!(await coordinator.isLeased))
    }

    @Test("KVPrefetchCoordinator gates exactly one awaitReady consumer per in-flight completion")
    func doubleAwaitReadyGatesSingleConsumer() async throws {
        let coordinator = KVPrefetchCoordinator(initialCapacity: 32)
        let dupGate = W58AsyncPrefetchGate()

        await coordinator.schedulePrefetchAsync(layer: 5) { buf in
            await dupGate.enterAndWait()
            if buf.count >= 2 { buf[0] = 11; buf[1] = 22 }
            return min(2, buf.count)
        }
        await dupGate.waitEntered()

        let firstAwaiter = Task { try await coordinator.awaitReady(forLayer: 5) }
        await coordinator.awaitObserver(.consumerClaimed)
        #expect(try await coordinator.awaitReady(forLayer: 5) == nil)

        await dupGate.release()
        #expect(try await firstAwaiter.value == [11, 22])
        #expect(try await coordinator.awaitReady(forLayer: 5) == nil)
        #expect(await coordinator.stats.completedCount == 1)
        await coordinator.releaseStaging()
    }
}
