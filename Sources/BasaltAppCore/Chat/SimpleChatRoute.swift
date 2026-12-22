import BasaltCore
import Foundation

package struct SimpleChatRoute: Codable, Equatable, Sendable {
    package let selection: SimpleSelection
    package let version: String
    let account: String

    package var attachmentProblem: EngineError? {
        selection.kind == .compose ? nil : SimpleSelectionProblem.attachments.engineError
    }

    func check(_ endpoint: EngineEndpoint, session: URLSession, attachments: Bool) async throws(EngineError) {
        guard let client = SimpleSelectionClient(endpoint, epoch: 0, session: session),
              client.scope.account == account else { throw SimpleSelectionProblem.access.engineError }
        if attachments, let attachmentProblem { throw attachmentProblem }
        do {
            try await validate(using: client)
        } catch {
            if Task.isCancelled || error is CancellationError { throw .cancelled }
            throw SimpleSelectionProblem(error).engineError
        }
    }

    func validate(using client: SimpleSelectionClient) async throws {
        guard !version.isEmpty, !selection.revision.isEmpty,
              try await client.currentModel() == selection.modelID else { throw SimpleSelectionProblem.unavailable }
        switch selection.kind {
        case .model:
            guard selection.id == selection.modelID else { throw SimpleSelectionProblem.invalid }
        case .adapter:
            guard SimpleSelectionClient.validAdapter(selection.id) else { throw SimpleSelectionProblem.invalid }
        case .compose:
            let info: ComposeInfo = try await client.fetch(path: "v1/compose")
            _ = try info.simplePreset(for: selection.modelID, named: selection.id, source: nil)
        }
        try Task.checkCancellation()
    }

    func apply(to request: inout URLRequest) {
        request.cachePolicy = .reloadIgnoringLocalCacheData
        request.setValue("no-store", forHTTPHeaderField: "Cache-Control")
        request.setValue(selection.kind == .adapter ? selection.id : nil, forHTTPHeaderField: "X-Basalt-Adapter")
    }

    func verify(_ response: URLResponse, for request: URLRequest) throws(EngineError) {
        guard let url = request.url, let http = response as? HTTPURLResponse, http.url == url else {
            throw SimpleSelectionProblem.access.engineError
        }
        if (300...399).contains(http.statusCode) { throw SimpleSelectionProblem.http(http.statusCode).engineError }
    }

    static func composeBody(_ request: ChatRequest) throws -> Data {
        guard !request.isSculta, let last = request.messages.last, last.role == .user else {
            throw EngineError.refused(status: 422, message: String(localized: "simple.composeTextOnly"))
        }
        let context = request.messages.map { "\($0.role.rawValue): \($0.content)" }.joined(separator: "\n")
        return try JSONEncoder().encode(["text": context, "task": last.content])
    }

    static func answer(_ data: Data) throws -> String {
        let decoder = JSONDecoder()
        if let graph = try? decoder.decode(GraphRunResponse.self, from: data) {
            guard !graph.cancelled, graph.error == nil,
                  let text = graph.output?.text ?? graph.output?.system2?.text ?? graph.pipelineResponse?.system2?.text,
                  !text.isEmpty else { throw EngineError.malformed("compose") }
            return text
        }
        guard let response = try? decoder.decode(PipelineResponse.self, from: data),
              let text = response.system2?.text, !text.isEmpty else { throw EngineError.malformed("compose") }
        return text
    }
}

extension EngineClient {
    static func simpleAnswer(_ endpoint: EngineEndpoint, _ request: ChatRequest, session: URLSession) async throws -> String {
        guard let route = request.simpleRoute, route.selection.kind == .compose else { throw EngineError.notRunning }
        var call = endpoint.request("v1/pipeline", method: "POST", body: try SimpleChatRoute.composeBody(request))
        route.apply(to: &call)
        call.timeoutInterval = 900
        let (data, response) = try await session.data(for: call, delegate: NoRedirects())
        try route.verify(response, for: call)
        try check(response, data)
        try Task.checkCancellation()
        return try SimpleChatRoute.answer(data)
    }
}

extension ChatState {
    mutating func allowSimpleAttachments() -> Bool {
        guard !attachments.isEmpty, let problem = conversation.simpleRoute?.attachmentProblem else { return true }
        run = .failed(problem)
        return false
    }
}
