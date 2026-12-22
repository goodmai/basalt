import Foundation
import Synchronization

final class SelectionPermit: Sendable {
    private let invalid = Mutex(false)

    var valid: Bool { invalid.withLock { !$0 } }

    func revoke() {
        invalid.withLock { $0 = true }
    }
}

struct SimpleSelectionIO: Sendable {
    private let enqueue: @Sendable (BlockOperation) -> Void

    init() {
        let queue = OperationQueue()
        queue.maxConcurrentOperationCount = 1
        enqueue = { queue.addOperation($0) }
    }

    init(enqueue: @escaping @Sendable (BlockOperation) -> Void) {
        self.enqueue = enqueue
    }

    func perform<T: Sendable>(
        _ operation: @escaping @Sendable (SelectionPermit) throws(SimpleSelectionFailure) -> T
    ) async throws(SimpleSelectionFailure) -> T {
        guard !Task.isCancelled else { throw .stale }
        let permit = SelectionPermit()
        let pending = Mutex<CheckedContinuation<Result<T, SimpleSelectionFailure>, Never>?>(nil)
        @Sendable func take() -> CheckedContinuation<Result<T, SimpleSelectionFailure>, Never>? {
            pending.withLock { slot in
                defer { slot = nil }
                return slot
            }
        }
        let work = BlockOperation {
            guard let result = take() else { return }
            guard permit.valid else {
                result.resume(returning: .failure(.stale))
                return
            }
            do throws(SimpleSelectionFailure) {
                result.resume(returning: .success(try operation(permit)))
            } catch {
                result.resume(returning: .failure(error))
            }
        }
        let outcome = await withTaskCancellationHandler {
            await withCheckedContinuation { result in
                pending.withLock { $0 = result }
                if permit.valid {
                    enqueue(work)
                } else {
                    take()?.resume(returning: .failure(.stale))
                }
            }
        } onCancel: {
            permit.revoke()
            work.cancel()
            take()?.resume(returning: .failure(.stale))
        }
        return try outcome.get()
    }
}
