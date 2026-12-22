import BasaltCore
import Foundation
import HTTPTypes
import Hummingbird

struct SimpleSelectionController: Sendable {
    static let bodyLimit = 4096
    private let registry: PipelineRegistry
    private let context: SimpleSelectionContext?

    init(source: ReadModelSource, state: WebAdminStateActor, root: URL, key: String?, usesHarness: Bool) {
        registry = source.pipelines ?? PipelineRegistry([:])
        if let key, !key.isEmpty {
            context = SimpleSelectionContext(
                file: SimpleSelectionFile(root: root, key: key), state: state,
                availability: SimpleSelectionAvailability(source: source, usesHarness: usesHarness)
            )
        } else {
            context = nil
        }
    }

    func add(to group: RouterGroup<BasicRequestContext>) {
        group.get("/simple/selection") { request, _ in await handle(request) }
        group.post("/simple/selection") { request, _ in await handle(request) }
    }

    private func handle(_ request: Request) async -> Response {
        guard let context, request.headers[APIKeyAuthenticator<BasicRequestContext>.rateKeyHeader] == "master" else {
            return Self.error(.unauthorized, "unauthorized")
        }
        guard RequestGuardMiddleware.allowsBrowser(request) else { return Self.error(.forbidden, "forbidden") }
        do {
            guard request.uri.query == nil else { throw SimpleSelectionFailure.invalid }
            if request.method == .get {
                let current = try await context.read()
                return try WebAdminController.jsonResponse(.ok, current, cacheControl: "no-store")
            }
            guard RequestGuardMiddleware.has(.applicationJson, request) else {
                return Self.error(.unsupportedMediaType, "json_required")
            }
            let buffer = try await request.body.collect(upTo: Self.bodyLimit)
            let command = try SimpleSelectionRequest(Data(buffer.readableBytesView))
            switch try await registry.selectForSimple(command, context: context) {
            case .preview(let preview):
                return try WebAdminController.jsonResponse(.ok, preview, cacheControl: "no-store")
            case .state(let state):
                return try WebAdminController.jsonResponse(.ok, state, cacheControl: "no-store")
            }
        } catch let failure as SimpleSelectionFailure {
            return Self.error(failure.status, failure.rawValue)
        } catch let error as any HTTPResponseError where error.status == .contentTooLarge {
            return Self.error(.contentTooLarge, "too_large")
        } catch {
            return Self.error(.internalServerError, "server_error")
        }
    }

    private static func error(_ status: HTTPResponse.Status, _ code: String) -> Response {
        let message = status == .internalServerError ? "server_error" : code
        var response = ProviderErrorResponse.response(status: status, message: message, shape: .native)
        response.headers[.cacheControl] = "no-store"
        return response
    }
}

private extension SimpleSelectionFailure {
    var status: HTTPResponse.Status {
        switch self {
        case .invalid: .badRequest
        case .unavailable: .unprocessableContent
        case .stale: .conflict
        case .storage: .internalServerError
        }
    }
}

struct SimpleSelectionContext: Sendable {
    let file: SimpleSelectionFile
    let state: WebAdminStateActor
    let availability: SimpleSelectionAvailability
    private let storage = SimpleSelectionIO()

    init(file: SimpleSelectionFile, state: WebAdminStateActor, availability: SimpleSelectionAvailability) {
        self.file = file
        self.state = state
        self.availability = availability
    }

    var session: String { state.benchmarkSession + "." + file.account }

    func read() async throws(SimpleSelectionFailure) -> SimpleSelectionState {
        try await storage.perform { (_) throws(SimpleSelectionFailure) in try file.read() }
    }

    func commit(
        _ ticket: SimpleSelectionBook.Ticket, generation: SelectionPermit
    ) async throws(SimpleSelectionFailure) -> SimpleSelectionState {
        try await storage.perform { (live) throws(SimpleSelectionFailure) in
            try file.commit(ticket) { generation.valid && live.valid }
        }
    }

    func ticket(
        for target: SimpleReference?, base: SimpleSelectionState, rollback: Bool, preset: SimpleComposePreset?
    ) async throws(SimpleSelectionFailure) -> SimpleSelectionBook.Ticket {
        let revision = await state.currentSettings().revision
        let resolved: (selection: SimpleSelection, epoch: Int)?
        if let target {
            resolved = try await availability.resolve(target, preset: preset)
        } else {
            resolved = nil
        }
        guard revision == (await state.currentSettings().revision) else { throw .stale }
        return SimpleSelectionBook.Ticket(
            session: session, base: base, proposed: resolved?.selection, rollback: rollback,
            modelEpoch: resolved?.epoch, settingsRevision: revision
        )
    }
}

enum SimpleSelectionResult: Sendable {
    case preview(SimpleSelectionPreview)
    case state(SimpleSelectionState)
}

extension PipelineRegistry {
    func selectForSimple(
        _ request: SimpleSelectionRequest, context: SimpleSelectionContext
    ) async throws(SimpleSelectionFailure) -> SimpleSelectionResult {
        let base = try await context.read()
        guard request.version == base.version else { throw .stale }
        let generation = simpleGeneration
        let target: SimpleReference?
        let rollback: Bool
        let confirmation: String?
        switch request.action {
        case .resolve:
            return try await resolveForSimple(base, context: context, generation: generation)
        case .preview(let reference):
            (target, rollback, confirmation) = (reference, false, nil)
        case .rollback:
            guard base.canRollback else { throw .stale }
            (target, rollback, confirmation) = (try base.previous.map(SimpleReference.init), true, nil)
        case .cancel(let token):
            _ = try simpleSelections.lookup(token, session: context.session, base: base)
            simpleSelections.remove(token)
            return .state(base)
        case .confirm(let token):
            let ticket = try simpleSelections.lookup(token, session: context.session, base: base)
            (target, rollback, confirmation) = (try ticket.proposed.map(SimpleReference.init), ticket.rollback, token)
        }
        let checked = try await context.ticket(
            for: target, base: base, rollback: rollback, preset: simpleSelections.preset
        )
        guard !Task.isCancelled, generation.valid else { throw .stale }
        if let confirmation {
            guard try simpleSelections.lookup(confirmation, session: context.session, base: base) == checked else {
                throw .stale
            }
            simpleSelections.remove(confirmation)
            let next = try await context.commit(checked, generation: generation)
            simpleSelections.discard(base, session: context.session)
            return .state(next)
        }
        guard try await context.read() == base, generation.valid, !Task.isCancelled else { throw .stale }
        return .preview(try simpleSelections.issue(checked))
    }

    private func resolveForSimple(
        _ base: SimpleSelectionState, context: SimpleSelectionContext, generation: SelectionPermit
    ) async throws(SimpleSelectionFailure) -> SimpleSelectionResult {
        if let item = base.current {
            let ticket = try await context.ticket(
                for: SimpleReference(item), base: base, rollback: false, preset: simpleSelections.preset
            )
            guard ticket.proposed == item else { throw .unavailable }
        }
        guard try await context.read() == base, generation.valid, !Task.isCancelled else { throw .stale }
        return .state(base)
    }
}
