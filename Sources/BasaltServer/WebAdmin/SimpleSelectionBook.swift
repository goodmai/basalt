import BasaltCore
import Foundation

enum SimpleSelectionFailure: String, Error {
    case invalid, unavailable, stale, storage
}

struct SimpleReference: Equatable, Sendable {
    let kind: SimpleSelection.Kind
    let modelID: String
    let id: String

    init(kind: SimpleSelection.Kind, modelID: String, id: String) throws(SimpleSelectionFailure) {
        guard SimpleSelection.validReference(kind, modelID: modelID, id: id) else { throw .invalid }
        (self.kind, self.modelID, self.id) = (kind, modelID, id)
    }

    init(_ selection: SimpleSelection) throws(SimpleSelectionFailure) {
        try self.init(kind: selection.kind, modelID: selection.modelID, id: selection.id)
    }
}

struct SimpleSelectionRequest: Sendable {
    enum Action: Sendable {
        case preview(SimpleReference)
        case rollback
        case resolve
        case confirm(String)
        case cancel(String)
    }

    let version: String
    let action: Action

    init(_ data: Data) throws(SimpleSelectionFailure) {
        guard case .object(let fields)? = OrderedJSON.parse(data),
              let values = try? JSONDecoder().decode([String: String].self, from: data),
              fields.count == values.count, let version = values["version"], !version.isEmpty else { throw .invalid }
        self.version = version
        switch values["action"] {
        case "preview":
            guard values.count == 5, let kind = values["kind"].flatMap(SimpleSelection.Kind.init(rawValue:)),
                  let model = values["modelID"], let id = values["id"] else { throw .invalid }
            action = .preview(try SimpleReference(kind: kind, modelID: model, id: id))
        case "resolve":
            guard values.count == 2 else { throw .invalid }
            action = .resolve
        case "rollback":
            guard values.count == 2 else { throw .invalid }
            action = .rollback
        case "confirm", "cancel":
            guard values.count == 3, let raw = values["token"], let token = UUID(uuidString: raw)?.uuidString else { throw .invalid }
            action = values["action"] == "confirm" ? .confirm(token) : .cancel(token)
        default:
            throw .invalid
        }
    }
}

struct SimpleSelectionBook: Sendable {
    struct Ticket: Sendable, Equatable {
        let session: String
        let base: SimpleSelectionState
        let proposed: SimpleSelection?
        let rollback: Bool
        let modelEpoch: Int?
        let settingsRevision: UInt64

        var successor: SimpleSelectionState {
            SimpleSelectionState(
                version: UUID().uuidString, current: proposed, previous: rollback ? nil : base.current,
                canRollback: !rollback
            )
        }
    }

    private(set) var preset: SimpleComposePreset?
    private var tickets: [(token: String, ticket: Ticket)] = []

    mutating func replacePreset(_ next: ComposeSpec?, revision: String? = nil) {
        if let next, let revision, BasaltLockfile.isValidSHA256Hex(revision) {
            preset = SimpleComposePreset(spec: next, revision: revision)
        } else {
            preset = nil
        }
        tickets.removeAll()
    }

    mutating func issue(_ ticket: Ticket) throws(SimpleSelectionFailure) -> SimpleSelectionPreview {
        if ticket.rollback {
            guard ticket.base.canRollback else { throw .stale }
            guard ticket.proposed == ticket.base.previous else { throw .unavailable }
        } else {
            guard ticket.proposed != nil, ticket.proposed != ticket.base.current else { throw .stale }
        }
        let token = UUID().uuidString
        if tickets.count == 32 { tickets.removeFirst() }
        tickets.append((token, ticket))
        return SimpleSelectionPreview(
            version: ticket.base.version, token: token, current: ticket.base.current,
            proposed: ticket.proposed, rollback: ticket.rollback
        )
    }

    func lookup(_ token: String, session: String, base: SimpleSelectionState) throws(SimpleSelectionFailure) -> Ticket {
        guard let item = tickets.first(where: { $0.token == token }),
              item.ticket.session == session, item.ticket.base == base else { throw .stale }
        return item.ticket
    }

    mutating func discard(_ base: SimpleSelectionState, session: String) {
        tickets.removeAll { $0.ticket.session == session && $0.ticket.base.version == base.version }
    }

    mutating func remove(_ token: String) {
        tickets.removeAll { $0.token == token }
    }
}
