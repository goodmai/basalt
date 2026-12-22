import BasaltCore
import Foundation

package enum SimplePromotionTarget: Sendable, Equatable {
    case model
    case adapter(String)
    case compose(name: String?, source: String?, requiredModelID: String? = nil)
}

package struct SimpleSelectionScope: Equatable, Sendable {
    let base: URL
    let epoch: Int
    let account: String
}

package enum SimpleChatAdmission: Equatable, Sendable {
    case unconnected
    case checked(SimpleChatRoute?)
}

extension EngineSupervisor {
    package var simpleClient: SimpleSelectionClient? {
        guard case .ready = state.phase, let endpoint else { return nil }
        return SimpleSelectionClient(endpoint, epoch: state.epoch)
    }

    package func promotionClient(for expected: EngineState) throws(SimpleSelectionProblem) -> SimpleSelectionClient {
        guard state == expected else { throw .changed }
        guard case .ready = state.phase else { throw .offline }
        guard let client = simpleClient else { throw .access }
        return client
    }

    package func simpleChat(for expected: EngineState) async throws -> SimpleChatAdmission {
        guard state == expected, case .ready = state.phase else { throw SimpleSelectionProblem.offline }
        guard !token.isEmpty else { return .unconnected }
        guard let client = simpleClient else { throw SimpleSelectionProblem.access }
        let snapshot = try await client.read()
        guard client.scope == simpleClient?.scope, !Task.isCancelled else { throw SimpleSelectionProblem.changed }
        let route = try await client.resolve(snapshot)
        guard client.scope == simpleClient?.scope, !Task.isCancelled else { throw SimpleSelectionProblem.changed }
        return .checked(route)
    }
}

package struct SimpleSelectionClient: Sendable {
    package let scope: SimpleSelectionScope
    let endpoint: EngineEndpoint
    let session: URLSession

    init?(_ endpoint: EngineEndpoint, epoch: Int, session: URLSession = .engine) {
        guard let token = endpoint.localAdminToken else { return nil }
        self.endpoint = endpoint
        self.session = session
        scope = SimpleSelectionScope(
            base: endpoint.base, epoch: epoch, account: CanonicalManifestDigest.sha256Hex(of: Data(token.utf8))
        )
    }

    package func read() async throws -> SimpleSelectionState {
        let state: SimpleSelectionState = try await fetch()
        guard state.hasValidHistory else { throw SimpleSelectionProblem.invalid }
        return state
    }

    func resolve(_ state: SimpleSelectionState) async throws -> SimpleChatRoute? {
        guard state.hasValidHistory else { throw SimpleSelectionProblem.invalid }
        let resolved: SimpleSelectionState = try await fetch(fields: ["action": "resolve", "version": state.version])
        guard resolved.hasValidHistory, state == resolved else { throw SimpleSelectionProblem.changed }
        guard let selection = resolved.current else { return nil }
        let route = SimpleChatRoute(selection: selection, version: state.version, account: scope.account)
        try await route.validate(using: self)
        return route
    }

    package func preview(
        _ target: SimplePromotionTarget?, from state: SimpleSelectionState
    ) async throws -> SimpleSelectionPreview {
        guard state.hasValidHistory else { throw SimpleSelectionProblem.invalid }
        var fields = ["action": "rollback", "version": state.version]
        if let target {
            let model = try await currentModel()
            if case .compose(_, _, let requiredModelID?) = target,
               !Self.satisfiesRequiredModel(model, requiredModelID: requiredModelID) {
                throw SimpleSelectionProblem.unavailable
            }
            let reference = try await reference(target, model: model)
            fields = [
                "action": "preview", "version": state.version, "kind": reference.kind.rawValue,
                "modelID": model, "id": reference.id
            ]
        } else if !state.canRollback {
            throw SimpleSelectionProblem.changed
        }
        let ticket: SimpleSelectionPreview = try await fetch(fields: fields)
        guard ticket.version == state.version, ticket.current == state.current, ticket.proposed?.isValid != false,
              ticket.rollback == (target == nil), UUID(uuidString: ticket.token) != nil else {
            throw SimpleSelectionProblem.changed
        }
        if ticket.rollback {
            guard ticket.proposed == state.previous else { throw SimpleSelectionProblem.changed }
        } else {
            guard let next = ticket.proposed, next != state.current, next.kind.rawValue == fields["kind"],
                  next.id == fields["id"], next.modelID == fields["modelID"] else {
                throw SimpleSelectionProblem.changed
            }
        }
        return ticket
    }

    package func finish(_ ticket: SimpleSelectionPreview, confirm: Bool) async throws -> SimpleSelectionState {
        let result: SimpleSelectionState = try await fetch(fields: [
            "action": confirm ? "confirm" : "cancel", "version": ticket.version, "token": ticket.token
        ])
        guard result.hasValidHistory, (result.version != ticket.version) == confirm,
              result.current == (confirm ? ticket.proposed : ticket.current) else { throw SimpleSelectionProblem.changed }
        if confirm {
            guard result.version != "empty", result.canRollback != ticket.rollback,
                  result.previous == (ticket.rollback ? nil : ticket.current) else { throw SimpleSelectionProblem.changed }
        }
        return result
    }

    private func reference(
        _ target: SimplePromotionTarget, model: String
    ) async throws -> (kind: SimpleSelection.Kind, id: String) {
        switch target {
        case .model:
            return (.model, model)
        case .adapter(let name):
            guard Self.validAdapter(name) else { throw SimpleSelectionProblem.invalid }
            return (.adapter, name)
        case .compose(let name, let source, let requiredModelID):
            let live: ComposeInfo = try await fetch(path: "v1/compose")
            return (.compose, try live.simplePreset(for: model, named: name, source: source, requiredModelID: requiredModelID))
        }
    }

    static func satisfiesRequiredModel(_ model: String, requiredModelID: String) -> Bool {
        let normalizedModel = model.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let normalizedRequired = requiredModelID.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !normalizedRequired.isEmpty && normalizedRequired != "local"
            && normalizedModel != "local" && model == requiredModelID
    }

    package static func validAdapter(_ id: String) -> Bool {
        !id.contains("/") && HuggingFaceHub.isRepoId(id) && !["none", "base"].contains(id.lowercased())
    }

    func currentModel() async throws -> String {
        struct Current: Decodable {
            let display_name: String
            let is_ready: Bool
        }
        let current: Current = try await fetch(path: "v1/models/current")
        guard current.is_ready else { throw SimpleSelectionProblem.unavailable }
        return HuggingFaceHub.isRepoId(current.display_name) ? current.display_name : "local"
    }

    func fetch<T: Decodable & Sendable>(
        path: String = "admin/api/simple/selection", fields: [String: String]? = nil
    ) async throws -> T {
        try Task.checkCancellation()
        let body = try fields.map { try JSONEncoder().encode($0) }
        guard (body?.count ?? 0) <= 4096 else { throw SimpleSelectionProblem.http(413) }
        var request = endpoint.request(path, method: body == nil ? "GET" : "POST", body: body)
        request.timeoutInterval = 30
        request.cachePolicy = .reloadIgnoringLocalCacheData
        request.setValue("no-store", forHTTPHeaderField: "Cache-Control")
        let (bytes, response) = try await session.bytes(for: request, delegate: NoRedirects())
        defer { bytes.task.cancel() }
        guard let http = response as? HTTPURLResponse else { throw SimpleSelectionProblem.invalid }
        guard http.statusCode == 200 else { throw SimpleSelectionProblem.http(http.statusCode) }
        guard http.url == request.url else { throw SimpleSelectionProblem.access }
        var data = Data()
        for try await byte in bytes {
            guard data.count < 256 * 1024 else { throw SimpleSelectionProblem.http(413) }
            data.append(byte)
        }
        try Task.checkCancellation()
        guard let result = try? JSONDecoder().decode(T.self, from: data) else { throw SimpleSelectionProblem.invalid }
        return result
    }
}

extension ComposeInfo {
    func simplePreset(
        for model: String, named expected: String?, source: String?, requiredModelID: String? = nil
    ) throws(SimpleSelectionProblem) -> String {
        guard !name.isEmpty, expected == nil || expected == name,
              pipelines.contains(ComposeSpec.defaultPipeline), models.count == 1, let live = models.first,
              !live.isCloud, !live.source.isEmpty, live.state == "ready", live.refusal == nil,
              source == nil || live.source == source else {
            throw .unavailable
        }
        if let requiredModelID {
            guard SimpleSelectionClient.satisfiesRequiredModel(model, requiredModelID: requiredModelID),
                  live.source == requiredModelID else {
                throw .unavailable
            }
        } else if model != "local", live.source != model {
            throw .unavailable
        }
        return name
    }
}
