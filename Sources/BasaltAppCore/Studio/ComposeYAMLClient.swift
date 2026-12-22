import BasaltCore
import Foundation

extension EngineSupervisor {
    package func reviewCompose(
        _ state: ComposeBlockBuilderState, for ticket: ComposeReviewFlow.Ticket
    ) async -> ComposeReviewReply {
        let target = ticket.target
        guard target.matches(state), localStudio?.scope == target.session,
              let endpoint, !Task.isCancelled else { return .failure(.access) }
        let result = await ComposeYAMLClient.fetch(state, endpoint: endpoint, liveSource: ticket.liveSource)
        guard localStudio?.scope == target.session, self.endpoint == endpoint,
              !Task.isCancelled else { return .failure(.access) }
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
        guard body.count <= limit else { throw .source(.tooLarge) }
        let action = liveSource == nil ? (state.isEditingYAML ? "import" : "compile") : "preview"
        var request = endpoint.request("admin/api/compose/blocks/" + action, method: "POST", body: body)
        request.timeoutInterval = 20
        request.cachePolicy = .reloadIgnoringLocalCacheData
        request.setValue("no-store", forHTTPHeaderField: "Cache-Control")
        request.setValue("application/json", forHTTPHeaderField: "Accept")
        return request
    }

    static func status(_ response: URLResponse, for request: URLRequest) throws(ComposeReviewFailure) -> Int {
        guard let http = response as? HTTPURLResponse, http.url == request.url else { throw .incompatible }
        switch http.statusCode {
        case 401, 403: throw .access
        case 409: throw .changed
        case 422: throw .refused
        case 503 where request.url?.lastPathComponent == "preview": throw .notRunning
        case 413: throw .source(.tooLarge)
        case 200, 400: break
        case 404, 405: throw .incompatible
        default: throw .unavailable
        }
        guard http.mimeType == "application/json", http.expectedContentLength <= Int64(responseLimit),
              http.value(forHTTPHeaderField: "Cache-Control") == "no-store" else { throw .incompatible }
        return http.statusCode
    }

    fileprivate static func fetch(
        _ state: ComposeBlockBuilderState, endpoint: EngineEndpoint, liveSource: String?
    ) async -> ComposeReviewReply {
        do {
            let request = try Self.request(state, endpoint: endpoint, liveSource: liveSource)
            try Task.checkCancellation()
            let (bytes, response) = try await URLSession.engine.bytes(for: request, delegate: NoRedirects())
            let task = bytes.task
            defer { task.cancel() }
            let status = try Self.status(response, for: request)
            return try await withTaskCancellationHandler {
                var data = Data()
                for try await byte in bytes {
                    guard data.count < responseLimit else { return .failure(.incompatible) }
                    data.append(byte)
                }
                try Task.checkCancellation()
                return decode(data, status: status, state: state, live: liveSource != nil)
            } onCancel: { task.cancel() }
        } catch let failure as ComposeReviewFailure {
            return .failure(failure)
        } catch {
            return .failure(.unavailable)
        }
    }

    static func decode(
        _ data: Data, status: Int, state: ComposeBlockBuilderState, live: Bool = false
    ) -> ComposeReviewReply {
        guard state.canAccessStudio, data.count <= responseLimit else { return .failure(.incompatible) }
        if status == 400 { return .failure(problem(data)) }
        guard status == 200 else { return .failure(.incompatible) }
        if live {
            guard !state.isEditingYAML, !state.compiledYAML.isEmpty,
                  let preview = OrderedJSON.decodeExact(ComposeBlockAPI.Preview.self, from: data),
                  [preview.added, preview.removed, preview.reloaded, preview.kept, preview.pipelines]
                    .allSatisfy({ $0 >= 0 }) else { return .failure(.incompatible) }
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
