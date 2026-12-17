import BasaltCore
import Darwin
import Foundation
import Synchronization

struct PriorityIOReadSlice: Sendable, Equatable {
    let descriptor: Int32
    let offset: Int64
    let destinationAddress: UInt
    let count: Int

    init(descriptor: Int32, offset: Int64, destination: UnsafeMutableRawPointer, count: Int) {
        self.descriptor = descriptor
        self.offset = offset
        self.destinationAddress = UInt(bitPattern: destination)
        self.count = count
    }
}

struct PriorityIOSubmitRequest: Sendable {
    let slot: Int
    let layer: Int
    let expert: Int
    let ranges: [PriorityIOReadSlice]
    let urgent: Bool
    let mode: ExpertIOMode
    let splitFactorOverride: Int?

    init(
        slot: Int,
        layer: Int,
        expert: Int,
        ranges: [PriorityIOReadSlice],
        urgent: Bool,
        mode: ExpertIOMode
    ) {
        self.slot = slot
        self.layer = layer
        self.expert = expert
        self.ranges = ranges
        self.urgent = urgent
        self.mode = mode
        self.splitFactorOverride = nil
    }
}

struct PriorityIOCancelledSlot: Sendable, Equatable {
    let slot: Int
    let layer: Int
    let expert: Int
}

struct PriorityIOCompletedDelivery: Sendable, Equatable {
    let slot: Int
    let layer: Int
    let expert: Int
    let mode: ExpertIOMode
    let bytes: Int64
}

final class PriorityExpertIOPool: Sendable {
    struct Job: Sendable {
        let slot: Int
        let layer: Int
        let expert: Int
        let descriptor: Int32
        let offset: Int64
        let destinationAddress: UInt
        let count: Int
    }

    struct SlotEntry: Sendable {
        var layer: Int = -1
        var expert: Int = -1
        var state: SlotFenceTracker.IOState = .idle
        var mode: ExpertIOMode = .decode
        var urgent: Bool = false
        var remainingPieces: Int = 0
        var totalBytes: Int64 = 0
    }

    struct State: Sendable {
        var slots: [Int: SlotEntry] = [:]
        var urgentQueue: [Job] = []
        var prefetchQueue: [Job] = []
        var completedDeliveries: [PriorityIOCompletedDelivery] = []
        var workerWaiters: [CheckedContinuation<Void, Never>] = []
        var completionWaiters: [(slots: Set<Int>, continuation: CheckedContinuation<Void, Never>)] = []
        var bytesRead: Int64 = 0
        var readsCompleted: Int = 0
        var prefetchDropped: Int = 0
        var stopped: Bool = false
    }

    let workerCount: Int
    let splitFactor: Int
    private let state = Mutex(State())
    private let workerTasks: Mutex<[Task<Void, Never>]> = Mutex([])

    init(workerCount: Int = 6, splitFactor: Int = 2) {
        self.workerCount = max(1, workerCount)
        self.splitFactor = max(1, min(8, splitFactor))
        var tasks: [Task<Void, Never>] = []
        tasks.reserveCapacity(self.workerCount)
        for _ in 0 ..< self.workerCount {
            tasks.append(Task { @concurrent in
                await self.workerLoop()
            })
        }
        workerTasks.withLock { $0 = tasks }
    }

    deinit {
        shutdown()
    }

    func shutdown() {
        let (waiters, compWaiters) = state.withLock { st -> ([CheckedContinuation<Void, Never>], [CheckedContinuation<Void, Never>]) in
            st.stopped = true
            st.urgentQueue.removeAll()
            st.prefetchQueue.removeAll()
            for slot in st.slots.keys {
                st.slots[slot]?.state = .idle
                st.slots[slot]?.remainingPieces = 0
            }
            let w = st.workerWaiters
            st.workerWaiters.removeAll()
            let c = st.completionWaiters.map(\.continuation)
            st.completionWaiters.removeAll()
            return (w, c)
        }
        for waiter in waiters { waiter.resume() }
        for waiter in compWaiters { waiter.resume() }
        let tasks = workerTasks.withLock { list -> [Task<Void, Never>] in
            let copy = list
            list.removeAll()
            return copy
        }
        for task in tasks { task.cancel() }
    }

    func submit(_ req: PriorityIOSubmitRequest) {
        let split = max(1, min(8, req.splitFactorOverride ?? splitFactor))
        var jobs: [Job] = []
        var totalBytes: Int64 = 0
        for slice in req.ranges where slice.count > 0 {
            totalBytes += Int64(slice.count)
            for piece in Self.splitRange4K(slice: slice, splitFactor: split) {
                jobs.append(Job(
                    slot: req.slot,
                    layer: req.layer,
                    expert: req.expert,
                    descriptor: piece.descriptor,
                    offset: piece.offset,
                    destinationAddress: piece.destinationAddress,
                    count: piece.count
                ))
            }
        }
        if jobs.isEmpty {
            state.withLock { st in
                st.slots[req.slot] = SlotEntry(layer: req.layer, expert: req.expert, state: .idle, mode: req.mode, urgent: req.urgent, remainingPieces: 0, totalBytes: 0)
                st.completedDeliveries.append(PriorityIOCompletedDelivery(slot: req.slot, layer: req.layer, expert: req.expert, mode: req.mode, bytes: 0))
                st.readsCompleted += 1
            }
            return
        }
        let waiters = state.withLock { st -> [CheckedContinuation<Void, Never>] in
            st.slots[req.slot] = SlotEntry(
                layer: req.layer,
                expert: req.expert,
                state: .queued,
                mode: req.mode,
                urgent: req.urgent,
                remainingPieces: jobs.count,
                totalBytes: totalBytes
            )
            if req.urgent {
                st.urgentQueue.append(contentsOf: jobs)
            } else {
                st.prefetchQueue.append(contentsOf: jobs)
            }
            let w = st.workerWaiters
            st.workerWaiters.removeAll(keepingCapacity: true)
            return w
        }
        for waiter in waiters { waiter.resume() }
    }

    static func splitRange4K(slice: PriorityIOReadSlice, splitFactor: Int) -> [PriorityIOReadSlice] {
        let count = slice.count
        let parts = max(1, min(8, splitFactor))
        guard parts > 1, count > 4096 else { return [slice] }
        var pieces: [PriorityIOReadSlice] = []
        pieces.reserveCapacity(parts)
        for part in 0 ..< parts {
            let a = ((count * part) / parts) / 4096 * 4096
            let b = (part + 1 == parts) ? count : ((count * (part + 1)) / parts) / 4096 * 4096
            guard b > a, let base = UnsafeMutableRawPointer(bitPattern: slice.destinationAddress) else { continue }
            pieces.append(PriorityIOReadSlice(
                descriptor: slice.descriptor,
                offset: slice.offset + Int64(a),
                destination: base + a,
                count: b - a
            ))
        }
        return pieces.isEmpty ? [slice] : pieces
    }
}

extension PriorityExpertIOPool {
    @discardableResult
    func cancelUnstartedPrefetches(keepingSlot: (Int, Int) -> Bool) -> [PriorityIOCancelledSlot] {
        state.withLock { st in
            var dropSlots: Set<Int> = []
            var cancelled: [PriorityIOCancelledSlot] = []
            for (slot, entry) in st.slots where entry.state == .queued && !entry.urgent {
                if !keepingSlot(entry.layer, entry.expert) {
                    dropSlots.insert(slot)
                    cancelled.append(PriorityIOCancelledSlot(slot: slot, layer: entry.layer, expert: entry.expert))
                }
            }
            guard !dropSlots.isEmpty else { return [] }
            st.prefetchQueue.removeAll { dropSlots.contains($0.slot) }
            for slot in dropSlots {
                st.slots[slot]?.state = .idle
                st.slots[slot]?.remainingPieces = 0
                st.slots[slot]?.urgent = false
                st.prefetchDropped += 1
            }
            return cancelled
        }
    }

    @discardableResult
    func promoteToUrgent(slot: Int) -> Int {
        let (promoted, waiters) = state.withLock { st -> (Int, [CheckedContinuation<Void, Never>]) in
            var mine: [Job] = []
            var kept: [Job] = []
            kept.reserveCapacity(st.prefetchQueue.count)
            for job in st.prefetchQueue {
                if job.slot == slot { mine.append(job) } else { kept.append(job) }
            }
            guard !mine.isEmpty else { return (0, []) }
            st.prefetchQueue = kept
            st.urgentQueue.insert(contentsOf: mine, at: 0)
            st.slots[slot]?.urgent = true
            let w = st.workerWaiters
            st.workerWaiters.removeAll(keepingCapacity: true)
            return (mine.count, w)
        }
        for waiter in waiters { waiter.resume() }
        return promoted
    }

    func ioState(of slot: Int) -> SlotFenceTracker.IOState {
        state.withLock { $0.slots[slot]?.state ?? .idle }
    }

    func pendingQueueCounts() -> (urgent: Int, prefetch: Int) {
        state.withLock { ($0.urgentQueue.count, $0.prefetchQueue.count) }
    }

    func metrics() -> (bytesRead: Int64, readsCompleted: Int, prefetchDropped: Int) {
        state.withLock { ($0.bytesRead, $0.readsCompleted, $0.prefetchDropped) }
    }

    func takeCompletedDeliveries() -> [PriorityIOCompletedDelivery] {
        state.withLock { st in
            let out = st.completedDeliveries
            st.completedDeliveries.removeAll(keepingCapacity: true)
            return out
        }
    }
}

extension PriorityExpertIOPool {
    func waitSync(slots targetSlots: [Int]) {
        guard !targetSlots.isEmpty else { return }
        let targetSet = Set(targetSlots)
        while true {
            enum WaitStep { case done, steal(Job), spin }
            let step = state.withLock { st -> WaitStep in
                if st.stopped { return .done }
                let pending = targetSet.contains { (st.slots[$0]?.state ?? .idle) != .idle }
                if !pending { return .done }
                if let idx = st.urgentQueue.firstIndex(where: { targetSet.contains($0.slot) }) {
                    let job = st.urgentQueue.remove(at: idx)
                    st.slots[job.slot]?.state = .reading
                    return .steal(job)
                }
                return .spin
            }
            switch step {
            case .done:
                return
            case .steal(let job):
                execute(job: job)
            case .spin:
                Darwin.sched_yield()
            }
        }
    }

    func waitAsync(slots targetSlots: [Int]) async {
        let targetSet = Set(targetSlots)
        guard !targetSet.isEmpty else { return }
        let alreadyDone = state.withLock { st in
            st.stopped || !targetSet.contains { (st.slots[$0]?.state ?? .idle) != .idle }
        }
        if alreadyDone { return }
        await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
            let resumeNow = state.withLock { st -> Bool in
                if st.stopped { return true }
                let stillPending = targetSet.contains { (st.slots[$0]?.state ?? .idle) != .idle }
                if !stillPending { return true }
                st.completionWaiters.append((slots: targetSet, continuation: continuation))
                return false
            }
            if resumeNow { continuation.resume() }
        }
    }

    private func workerLoop() async {
        while true {
            let job = await nextJob()
            guard let job else { return }
            execute(job: job)
        }
    }

    private func nextJob() async -> Job? {
        while true {
            enum Pop { case job(Job), stop, wait }
            let popped = state.withLock { st -> Pop in
                if st.stopped { return .stop }
                if !st.urgentQueue.isEmpty {
                    let j = st.urgentQueue.removeFirst()
                    st.slots[j.slot]?.state = .reading
                    return .job(j)
                }
                if !st.prefetchQueue.isEmpty {
                    let j = st.prefetchQueue.removeFirst()
                    st.slots[j.slot]?.state = .reading
                    return .job(j)
                }
                return .wait
            }
            switch popped {
            case .job(let j): return j
            case .stop: return nil
            case .wait:
                await withCheckedContinuation { (cont: CheckedContinuation<Void, Never>) in
                    let shouldResume = state.withLock { st -> Bool in
                        if st.stopped || !st.urgentQueue.isEmpty || !st.prefetchQueue.isEmpty {
                            return true
                        }
                        st.workerWaiters.append(cont)
                        return false
                    }
                    if shouldResume { cont.resume() }
                }
            }
        }
    }

    private func execute(job: Job) {
        if let ptr = UnsafeMutableRawPointer(bitPattern: job.destinationAddress), job.count > 0 {
            let buf = UnsafeMutableRawBufferPointer(start: ptr, count: job.count)
            let read = ExpertReader.pread(job.descriptor, into: buf, at: job.offset)
            precondition(read == job.count, "priority IO pool: short pread \(read) of \(job.count) at \(job.offset)")
        }
        let readyWaiters = state.withLock { st -> [CheckedContinuation<Void, Never>] in
            st.bytesRead += Int64(job.count)
            guard var entry = st.slots[job.slot] else { return [] }
            entry.remainingPieces = max(0, entry.remainingPieces - 1)
            if entry.remainingPieces == 0 {
                entry.state = .idle
                st.readsCompleted += 1
                st.completedDeliveries.append(PriorityIOCompletedDelivery(
                    slot: job.slot,
                    layer: entry.layer,
                    expert: entry.expert,
                    mode: entry.mode,
                    bytes: entry.totalBytes
                ))
            }
            st.slots[job.slot] = entry
            guard entry.remainingPieces == 0 else { return [] }
            var toResume: [CheckedContinuation<Void, Never>] = []
            var remainingWaiters: [(slots: Set<Int>, continuation: CheckedContinuation<Void, Never>)] = []
            for item in st.completionWaiters {
                let pending = item.slots.contains { (st.slots[$0]?.state ?? .idle) != .idle }
                if pending {
                    remainingWaiters.append(item)
                } else {
                    toResume.append(item.continuation)
                }
            }
            st.completionWaiters = remainingWaiters
            return toResume
        }
        for waiter in readyWaiters { waiter.resume() }
    }
}
