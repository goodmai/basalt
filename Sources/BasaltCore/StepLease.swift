import Foundation

public struct StepLease: Sendable {
    public let enter: @Sendable () async throws(BasaltError) -> Int
    public let leave: @Sendable (Int) async -> Void

    package private(set) var progress: StudioProgress?

    package func reporting(_ observer: @escaping StudioProgress) -> StepLease {
        var copy = self
        copy.progress = observer
        return copy
    }

    public init(enter: @escaping @Sendable () async throws(BasaltError) -> Int, leave: @escaping @Sendable (Int) async -> Void) {
        self.enter = enter
        self.leave = leave
    }
}
