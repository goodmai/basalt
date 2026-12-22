import BasaltCore
import Foundation

struct ComposeDeploymentBook: Sendable {
    struct State: Sendable {
        let spec: ComposeSpec
        let revision: String?
    }

    struct RestorePoint: Sendable {
        let id = UUID()
        let state: State
        let inventory: ComposeReviewCache
    }

    enum Binding: Sendable, Equatable {
        case apply(digest: String, revision: String)
        case rollback(UUID)

        static func source(_ source: String, revision: String) -> Self {
            .apply(digest: CanonicalManifestDigest.sha256Hex(of: Data(source.utf8)), revision: revision)
        }

        var operation: ComposeBlockAPI.Operation {
            switch self {
            case .apply: .apply
            case .rollback: .rollback
            }
        }
    }

    struct Ticket: Sendable {
        let token = UUID().uuidString
        let generation: UUID
        let binding: Binding
        let inventory: ComposeReviewCache
        let expires: ContinuousClock.Instant

        func matches(_ candidate: Binding, inventory checked: ComposeReviewCache) -> Bool {
            binding == candidate && inventory == checked
        }
    }

    private(set) var previous: RestorePoint?
    private(set) var generation = UUID()
    private(set) var degraded = false
    private var tickets: [Ticket] = []

    mutating func issue(
        _ binding: Binding, inventory: ComposeReviewCache, now: ContinuousClock.Instant = .now
    ) -> String? {
        guard !degraded else { return nil }
        if case .rollback(let id) = binding, id != previous?.id || previous?.inventory != inventory { return nil }
        tickets.removeAll { $0.expires <= now }
        if tickets.count >= 32 { tickets.removeFirst() }
        let ticket = Ticket(
            generation: generation, binding: binding, inventory: inventory, expires: now.advanced(by: .seconds(300))
        )
        tickets.append(ticket)
        return ticket.token
    }

    mutating func take(_ token: String, now: ContinuousClock.Instant = .now) -> Ticket? {
        guard let index = tickets.firstIndex(where: { $0.token == token }) else { return nil }
        let ticket = tickets.remove(at: index)
        guard !degraded, ticket.generation == generation, ticket.expires > now else { return nil }
        return ticket
    }

    mutating func committed(_ id: UUID, restoring prior: RestorePoint?) {
        generation = id
        previous = prior
        tickets.removeAll(keepingCapacity: true)
    }

    mutating func restorationFailed() {
        committed(UUID(), restoring: nil)
        degraded = true
    }
}
