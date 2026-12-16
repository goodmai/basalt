import Foundation
import Synchronization

public final class TestClock: Sendable {
    private struct Waiter {
        let id: UInt64
        let deadline: Duration
        let continuation: CheckedContinuation<Void, any Error>
    }

    private struct State {
        var baseDate: Date
        var elapsed: Duration = .zero
        var nextID: UInt64 = 0
        var waiters: [Waiter] = []
    }

    private let state: Mutex<State>

    public init(start: Date = Date(timeIntervalSince1970: 1_794_300_000)) {
        self.state = Mutex(State(baseDate: start))
    }

    public func now() -> Date {
        state.withLock { current in
            current.baseDate.addingTimeInterval(Self.seconds(current.elapsed))
        }
    }

    public func currentInstant() -> Duration {
        state.withLock(\.elapsed)
    }

    public func pendingCount() -> Int {
        state.withLock { $0.waiters.count }
    }

    public func advance(_ seconds: TimeInterval) {
        let clamped = max(0, seconds)
        advance(by: .nanoseconds(Int64((clamped * 1_000_000_000.0).rounded())))
    }

    public func advance(by duration: Duration) {
        let ready: [CheckedContinuation<Void, any Error>] = state.withLock { current in
            if duration > .zero {
                current.elapsed += duration
            }
            return popReadyLocked(&current)
        }
        for continuation in ready {
            continuation.resume()
        }
    }

    public func sleep(for duration: Duration) async throws {
        try Task.checkCancellation()
        guard duration > .zero else { return }
        let waiterID = state.withLock { current -> UInt64 in
            current.nextID &+= 1
            return current.nextID
        }
        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, any Error>) in
                enum Action {
                    case none
                    case resumeNow
                    case cancelNow
                }
                let action: Action = state.withLock { current in
                    if Task.isCancelled {
                        return .cancelNow
                    }
                    let deadline = current.elapsed + duration
                    if deadline <= current.elapsed {
                        return .resumeNow
                    }
                    current.waiters.append(Waiter(id: waiterID, deadline: deadline, continuation: continuation))
                    return .none
                }
                switch action {
                case .none:
                    break
                case .resumeNow:
                    continuation.resume()
                case .cancelNow:
                    continuation.resume(throwing: CancellationError())
                }
            }
        } onCancel: {
            let cancelled: CheckedContinuation<Void, any Error>? = state.withLock { current in
                guard let idx = current.waiters.firstIndex(where: { $0.id == waiterID }) else { return nil }
                return current.waiters.remove(at: idx).continuation
            }
            cancelled?.resume(throwing: CancellationError())
        }
    }

    public func drainAll(maxSteps: Int = 10_000) async {
        for _ in 0 ..< 2 {
            await Task.yield()
        }
        var steps = 0
        while steps < maxSteps {
            let ready: [CheckedContinuation<Void, any Error>] = state.withLock { current in
                guard let nextDeadline = current.waiters.map(\.deadline).min() else {
                    return []
                }
                if nextDeadline > current.elapsed {
                    current.elapsed = nextDeadline
                }
                return popReadyLocked(&current)
            }
            if ready.isEmpty {
                break
            }
            for continuation in ready {
                continuation.resume()
            }
            for _ in 0 ..< 2 {
                await Task.yield()
            }
            steps += 1
        }
    }

    private func popReadyLocked(_ current: inout State) -> [CheckedContinuation<Void, any Error>] {
        let cutoff = current.elapsed
        let due = current.waiters
            .filter { $0.deadline <= cutoff }
            .sorted { ($0.deadline, $0.id) < ($1.deadline, $1.id) }
        current.waiters.removeAll { $0.deadline <= cutoff }
        return due.map(\.continuation)
    }

    private static func seconds(_ duration: Duration) -> TimeInterval {
        TimeInterval(duration.components.seconds) + TimeInterval(duration.components.attoseconds) * 1e-18
    }
}
