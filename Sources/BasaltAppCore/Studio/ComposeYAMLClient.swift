import BasaltCore
import Foundation

extension EngineSupervisor {
    package func reviewCompose(
        _ state: ComposeBlockBuilderState, for ticket: ComposeReviewFlow.Ticket
    ) async -> ComposeReviewReply {
        let target = ticket.target
        guard target.matches(state), localStudio?.scope == target.session,
              let endpoint, !Task.isCancelled else { return .failure(.access) }
        let result = await ComposeYAMLClient.fetch(state, endpoint: endpoint, ticket: ticket)
        guard localStudio?.scope == target.session, self.endpoint == endpoint,
              !Task.isCancelled else { return .failure(ticket.mutation == nil ? .access : .uncertain) }
        return result
    }
}

enum ComposeYAMLClient {
    static let limit = 256 << 10
    static let responseLimit = 1 << 20

    static func request(
        _ state: ComposeBlockBuilderState, endpoint: EngineEndpoint, liveSource: String? = nil
    ) throws(ComposeReviewFailure) -> URLRequest {
        guard endpoint.localAdminToken != nil, state.canAccessStudio,
              !state.isEditingYAML || state.canEditRawYAML else { throw .access }
        guard !state.reviewSource.isEmpty else { throw .source(.unsupported) }
        guard state.reviewSource.utf8.count <= limit else { throw .source(.tooLarge) }
        if let liveSource {
            guard !state.isEditingYAML, liveSource.utf8.elementsEqual(state.compiledYAML.utf8) else { throw .changed }
        }
        let body: Data
        do {
            if state.isEditingYAML || liveSource != nil {
                body = try JSONEncoder().encode(ComposeBlockAPI.Source(yaml: state.reviewSource))
            } else {
                var settings = state.includesDistillation ? state.distillation : nil
                settings?.colab.remoteStatus = DiLoCoRemoteStatus()
                let blocks = ComposeBlockAPI.Blocks(name: state.pipelineName, graph: state.graph, distillation: settings)
                body = try JSONEncoder().encode(blocks)
            }
        } catch { throw .incompatible }
        let action = liveSource == nil ? (state.isEditingYAML ? "import" : "compile") : "preview"
        return try post(action, body, endpoint: endpoint, mutation: false)
    }

    static func status(_ response: URLResponse, for request: URLRequest) throws(ComposeReviewFailure) -> Int {
        guard let http = response as? HTTPURLResponse, http.url == request.url else { throw .incompatible }
        let noStore = http.value(forHTTPHeaderField: "Cache-Control") == "no-store"
        switch http.statusCode {
        case 401, 403: throw .access
        case 409: throw .changed
        case 422: throw .refused
        case 503 where ["preview", "apply", "rollback"].contains(request.url?.lastPathComponent ?? ""): throw .notRunning
        case 413: throw .source(.tooLarge)
        case 500 where http.mimeType == "application/json" && noStore: break
        case 200, 400: break
        case 404, 405: throw .incompatible
        default: throw .unavailable
        }
        guard noStore, http.mimeType == "application/json",
              http.expectedContentLength <= Int64(responseLimit) else { throw .incompatible }
        return http.statusCode
    }

    fileprivate static func fetch(
        _ state: ComposeBlockBuilderState, endpoint: EngineEndpoint, ticket: ComposeReviewFlow.Ticket
    ) async -> ComposeReviewReply {
        do {
            let request = try Self.deploymentRequest(state, endpoint: endpoint, ticket: ticket)
            try Task.checkCancellation()
            let (bytes, response) = try await URLSession.engine.bytes(for: request, delegate: NoRedirects())
            let task = bytes.task
            defer { task.cancel() }
            let status = try Self.status(response, for: request)
            return try await withTaskCancellationHandler {
                var data = Data()
                for try await byte in bytes {
                    guard data.count < responseLimit else { return transportFailure(.incompatible, mutation: ticket.mutation != nil) }
                    data.append(byte)
                }
                try Task.checkCancellation()
                if ticket.deployment != nil { return liveReply(data, status: status, ticket: ticket) }
                return decode(data, status: status, state: state, live: ticket.liveSource != nil)
            } onCancel: { task.cancel() }
        } catch let failure as ComposeReviewFailure {
            return transportFailure(failure, mutation: ticket.mutation != nil)
        } catch {
            return transportFailure(.unavailable, mutation: ticket.mutation != nil)
        }
    }

    static func decode(
        _ data: Data, status: Int, state: ComposeBlockBuilderState, live: Bool = false
    ) -> ComposeReviewReply {
        guard state.canAccessStudio, data.count <= responseLimit else { return .failure(.incompatible) }
        if status == 400 { return .failure(problem(data)) }
        if status == 500 { return serviceFailure(data, mutation: false) }
        guard status == 200 else { return .failure(.incompatible) }
        if live {
            guard !state.isEditingYAML, !state.compiledYAML.isEmpty,
                  let preview = OrderedJSON.decodeExact(ComposeBlockAPI.Preview.self, from: data),
                  preview.valid else { return .failure(.incompatible) }
            return .live(preview)
        }
        return document(data, state: state)
    }

    private static func document(_ data: Data, state: ComposeBlockBuilderState) -> ComposeReviewReply {
        if state.isEditingYAML {
            guard state.canEditRawYAML, let source = state.yamlDraft,
                  let blocks = OrderedJSON.decodeExact(ComposeBlockAPI.Blocks.self, from: data),
                  let document = try? blocks.document(for: source) else { return .failure(.incompatible) }
            return .preview(document, ComposeYAMLDelta(before: state.compiledYAML, after: source))
        }
        let report = state.validationReport
        guard report.isValid, !state.compiledYAML.isEmpty,
              let result = OrderedJSON.decodeExact(ComposeBlockAPI.Compilation.self, from: data),
              result.yaml.utf8.elementsEqual(state.compiledYAML.utf8),
              result.topologicalOrder == report.orderedNodeIDs,
              result.warnings == report.warnings.map({ "\($0)" }) else { return .failure(.incompatible) }
        return .checked(warnings: result.warnings.count, source: result.yaml)
    }

    private static func problem(_ data: Data) -> ComposeReviewFailure {
        guard let failure = OrderedJSON.decodeExact(ComposeBlockAPI.Rejection.self, from: data),
              (failure.line ?? 1) > 0, (failure.column ?? 1) > 0 else { return .incompatible }
        switch failure.error {
        case "duplicate_key": return .source(.duplicateKey(line: failure.line))
        case "invalid_yaml": return .source(.invalid(line: failure.line, column: failure.column))
        case "would_change_source": return .source(.wouldChangeSource)
        case "ambiguous_condition": return .ambiguous
        case "unsupported", "unsupported_step": return .source(.unsupported)
        default: return .incompatible
        }
    }
}

extension ComposeYAMLClient {
    static func deploymentRequest(
        _ state: ComposeBlockBuilderState, endpoint: EngineEndpoint, ticket: ComposeReviewFlow.Ticket
    ) throws(ComposeReviewFailure) -> URLRequest {
        guard let command = ticket.deployment else {
            return try request(state, endpoint: endpoint, liveSource: ticket.liveSource)
        }
        guard ticket.target.matches(state), state.canEditRawYAML, endpoint.localAdminToken != nil else { throw .access }
        let action: String
        let body: Data
        switch command {
        case .discover:
            action = "rollback/preview"
            body = Data("{}".utf8)
        case .execute(let operation, let token):
            guard UUID(uuidString: token)?.uuidString == token else { throw .changed }
            action = operation.rawValue
            if operation == .apply {
                guard !state.isEditingYAML, let source = ticket.liveSource,
                      source.utf8.elementsEqual(state.compiledYAML.utf8) else { throw .changed }
                body = try encode(ComposeBlockAPI.Confirmation(yaml: source, token: token))
            } else {
                body = try encode(ComposeBlockAPI.Saved(token: token))
            }
        }
        return try post(action, body, endpoint: endpoint, mutation: ticket.mutation != nil)
    }

    private static func encode(_ value: some Encodable) throws(ComposeReviewFailure) -> Data {
        guard let data = try? JSONEncoder().encode(value) else { throw .incompatible }
        return data
    }

    private static func post(
        _ action: String, _ body: Data, endpoint: EngineEndpoint, mutation: Bool
    ) throws(ComposeReviewFailure) -> URLRequest {
        guard body.count <= limit else { throw .source(.tooLarge) }
        var request = endpoint.request("admin/api/compose/blocks/" + action, method: "POST", body: body)
        request.timeoutInterval = mutation ? 300 : 20
        request.cachePolicy = .reloadIgnoringLocalCacheData
        request.setValue("no-store", forHTTPHeaderField: "Cache-Control")
        request.setValue("application/json", forHTTPHeaderField: "Accept")
        return request
    }

    static func liveReply(
        _ data: Data, status: Int, ticket: ComposeReviewFlow.Ticket
    ) -> ComposeReviewReply {
        if status == 500 { return serviceFailure(data, mutation: ticket.mutation != nil) }
        guard status == 200, let result = OrderedJSON.decodeExact(ComposeBlockAPI.Preview.self, from: data),
              result.valid else { return .failure(ticket.mutation == nil ? .incompatible : .uncertain) }
        return .live(result)
    }

    private static func serviceFailure(_ data: Data, mutation: Bool) -> ComposeReviewReply {
        if let error = OrderedJSON.decodeExact(ErrorResponse.self, from: data), error.code == 500,
           error.error == "compose_restore_failed" { return .failure(.degraded) }
        return .failure(mutation ? .uncertain : .unavailable)
    }

    static func transportFailure(_ failure: ComposeReviewFailure, mutation: Bool) -> ComposeReviewReply {
        guard mutation else { return .failure(failure) }
        switch failure {
        case .degraded, .access, .refused, .notRunning, .source(.tooLarge): return .failure(failure)
        case .changed, .unavailable, .source, .uncertain, .ambiguous, .incompatible: return .failure(.uncertain)
        }
    }
}
