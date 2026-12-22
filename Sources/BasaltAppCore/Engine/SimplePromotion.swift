import BasaltCore
import Foundation

package struct SimplePromotion: Sendable {
    package enum Command: Sendable, Equatable {
        case read
        case preview(SimplePromotionTarget?, SimpleSelectionState)
        case finish(SimpleSelectionPreview, confirm: Bool)
    }

    package enum Phase: Sendable, Equatable {
        case working(Command)
        case ready(SimpleSelectionState)
        case preview(SimpleSelectionPreview)
        case saved(SimpleSelectionState)
        case cancelled
        case failed(SimpleSelectionProblem)
    }

    package private(set) var phase = Phase.working(.read)
    package private(set) var generation = 0
    private var scope: SimpleSelectionScope?

    package init() {}

    package mutating func stopWaiting() {
        guard case .working = phase else { return }
        generation += 1
        phase = .cancelled
        scope = nil
    }

    package mutating func refresh() {
        guard case .failed = phase else { return }
        scope = nil
        start(.read)
    }

    package mutating func preview(_ target: SimplePromotionTarget?) {
        guard case .ready(let state) = phase, target != nil || state.canRollback else { return }
        start(.preview(target, state))
    }

    package mutating func finish(confirm: Bool) {
        guard case .preview(let preview) = phase else { return }
        start(.finish(preview, confirm: confirm))
    }

    private mutating func start(_ command: Command) {
        generation += 1
        phase = .working(command)
    }

    package func execute(using client: SimpleSelectionClient) async throws -> Phase {
        guard case .working(let command) = phase, scope == nil || scope == client.scope else {
            throw SimpleSelectionProblem.changed
        }
        try Task.checkCancellation()
        switch command {
        case .read:
            return .ready(try await client.read())
        case .preview(let target, let state):
            return .preview(try await client.preview(target, from: state))
        case .finish(let preview, let confirm):
            let result = try await client.finish(preview, confirm: confirm)
            return confirm ? .saved(result) : .cancelled
        }
    }

    package mutating func receive(_ next: Phase, for expected: Int, scope: SimpleSelectionScope?) {
        guard generation == expected, case .working = phase else { return }
        if case .failed = next {
            self.scope = nil
        } else {
            guard let scope, self.scope == nil || self.scope == scope else {
                phase = .failed(.changed)
                self.scope = nil
                return
            }
            self.scope = scope
        }
        phase = next
    }
}
