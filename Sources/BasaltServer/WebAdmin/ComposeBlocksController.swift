import BasaltCore
import Foundation
import HTTPTypes
import Hummingbird

package struct ComposeBlockAccess: Sendable {
    let validate: @Sendable (String) throws(ComposeBlockImportError) -> Void
    let importSource: @Sendable (String) throws(ComposeBlockImportError) -> ComposeBlockDocument

    package init(
        validate: @escaping @Sendable (String) throws(ComposeBlockImportError) -> Void,
        importSource: @escaping @Sendable (String) throws(ComposeBlockImportError) -> ComposeBlockDocument
    ) {
        self.validate = validate
        self.importSource = importSource
    }
}

struct ComposeBlocksController: Sendable {
    private enum Action {
        case compile
        case importYAML
        case preview
    }

    let access: ComposeBlockAccess?
    let configured: Bool
    let livePreview: (@Sendable (ComposeApply) async throws(BasaltError) -> ComposeDiff)?

    func add(to group: RouterGroup<BasicRequestContext>) {
        group.post("/compile") { request, _ in try await handle(.compile, request) }
        group.post("/import") { request, _ in try await handle(.importYAML, request) }
        group.post("/preview") { request, _ in try await handle(.preview, request) }
    }

    private func handle(_ action: Action, _ request: Request) async throws -> Response {
        guard configured, request.headers[APIKeyAuthenticator<BasicRequestContext>.rateKeyHeader] == "master",
              let alternate = HTTPField.Name("x-api-key"),
              request.headers[values: .authorization].count + request.headers[values: alternate].count == 1 else {
            return Self.error(.unauthorized, "unauthorized")
        }
        guard RequestGuardMiddleware.allowsBrowser(request) else { return Self.error(.forbidden, "forbidden") }
        guard request.uri.query == nil else { return Self.error(.badRequest, "unexpected_query") }
        guard let access else { return Self.error(.serviceUnavailable, "compose_parser_unavailable") }
        do {
            let data = try await WebAdminController.collectJSONBody(request)
            guard data.count <= WebAdminController.bodyLimit else { throw ComposeBlockImportError.tooLarge }
            switch action {
            case .compile: return try Self.compile(data, using: access)
            case .importYAML, .preview: return try await readSource(action, data: data, using: access)
            }
        } catch let failure as WebAdminController.WebAdminBodyFailure {
            return failure.response(path: request.uri.path)
        } catch let failure as ComposeBlockImportError {
            return try WebAdminController.jsonResponse(
                failure == .tooLarge ? .contentTooLarge : .badRequest,
                ComposeBlockAPI.Rejection(failure), cacheControl: "no-store"
            )
        }
    }

    private static func compile(_ data: Data, using access: ComposeBlockAccess) throws -> Response {
        guard let payload = OrderedJSON.decodeExact(
            ComposeBlockAPI.Blocks.self, from: data, root: "compile", allowingNull: isOptional) else {
            return error(.badRequest, "invalid_blocks")
        }
        let yaml: String
        do {
            yaml = try payload.graph.compileComposeV3YAML(name: payload.name, distillation: payload.distillation)
        } catch {
            return try WebAdminController.validationErrorResponse(
                message: "Compose block graph failed compilation.", errors: [diagnostic(error, graph: payload.graph)])
        }
        try access.validate(yaml)
        let report = payload.graph.validate()
        let result = ComposeBlockAPI.Compilation(
            yaml: yaml, topologicalOrder: report.orderedNodeIDs, warnings: report.warnings.map { "\($0)" }
        )
        return try WebAdminController.jsonResponse(.ok, result, cacheControl: "no-store")
    }

    private func readSource(_ action: Action, data: Data, using access: ComposeBlockAccess) async throws -> Response {
        guard let source = OrderedJSON.decodeExact(
            ComposeBlockAPI.Source.self, from: data, root: "import") else {
            return Self.error(.badRequest, "invalid_source")
        }
        let document = try access.importSource(source.yaml)
        guard document.yaml.utf8.elementsEqual(source.yaml.utf8) else { throw ComposeBlockImportError.wouldChangeSource }
        if case .preview = action {
            guard let livePreview else { return Self.error(.serviceUnavailable, "compose_unavailable") }
            let diff: ComposeDiff
            do {
                diff = try await livePreview(ComposeApply(yaml: document.yaml))
            } catch {
                if case .serverBusy = error { return Self.error(.conflict, "compose_changed") }
                return Self.error(.unprocessableContent, "compose_refused")
            }
            return try WebAdminController.jsonResponse(.ok, ComposeBlockAPI.Preview(diff), cacheControl: "no-store")
        }
        let result = ComposeBlockAPI.Blocks(
            name: document.name, graph: document.graph, distillation: document.distillation
        )
        return try WebAdminController.jsonResponse(.ok, result, cacheControl: "no-store")
    }

    private static func error(_ status: HTTPResponse.Status, _ code: String) -> Response {
        ProviderErrorResponse.response(status: status, message: code, shape: .native)
    }
}

private extension ComposeBlocksController {
    static func isOptional(_ key: String, in parent: String) -> Bool {
        switch (parent, key) {
        case ("compile", "distillation"), ("edges", "condition"),
             ("remoteStatus", "etaSeconds"), ("remoteStatus", "lastError"): true
        default: false
        }
    }
}

private extension ComposeBlocksController {
    static func diagnostic(_ error: ComposeBlockCompileError, graph: ComposeBlockGraph) -> WebAdminFieldError {
        switch error {
        case .invalidNodeReference(let id, _):
            if let edge = graph.invalidConditionIndex(targetID: id) { return issue("condition", edge: edge) }
            return issue("reference", node: graph.nodes.firstIndex { $0.id == id })
        case .validationFailed(let errors):
            guard let first = errors.first else { return issue("invalid") }
            return invalid(first, graph: graph)
        case .missingModelNode: return issue("model")
        case .missingOutputNode: return issue("output")
        case .invalidPresetMetadata: return issue("metadata")
        case .containsSecret: return issue("sensitive")
        case .invalidDistillation: return WebAdminFieldError(field: "distillation", message: "invalid_distillation")
        }
    }

    static func invalid(_ error: ComposeBlockValidationError, graph: ComposeBlockGraph) -> WebAdminFieldError {
        switch error {
        case .emptyGraph: return issue("empty")
        case .emptyNodeID:
            return issue("id", node: graph.nodes.firstIndex { $0.id.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty })
        case .invalidNodePosition(let id):
            return issue("position", node: graph.nodes.firstIndex { $0.id == id })
        case .invalidNodeID(let id), .duplicateNodeID(let id):
            return issue("id", node: graph.nodes.lastIndex { $0.id == id })
        case .selfLoop(let id):
            return issue("loop", edge: graph.edges.firstIndex { $0.from == id && $0.to == id })
        case .danglingEdge(let id, let missing):
            let index = graph.edges.firstIndex { $0.id == id && ($0.from == missing || $0.to == missing) }
            return issue("dangling", edge: index)
        case .duplicateEdge(let from, let to):
            return issue("duplicate", edge: graph.edges.lastIndex { $0.from == from && $0.to == to })
        case .cycleDetected(let ids):
            return issue("cycle", edge: cycleEdge(in: graph, blocked: ids))
        }
    }

    static func cycleEdge(in graph: ComposeBlockGraph, blocked: [String]) -> Int? {
        let pending = Set(blocked)
        var incoming: [String: Int] = [:]
        for (index, edge) in graph.edges.enumerated() where pending.contains(edge.from) {
            incoming[edge.to] = index
        }
        var seen: Set<String> = []
        guard var id = blocked.first else { return nil }
        while let index = incoming[id] {
            if !seen.insert(id).inserted { return index }
            id = graph.edges[index].from
        }
        return nil
    }

    static func issue(_ code: String, node: Int? = nil, edge: Int? = nil) -> WebAdminFieldError {
        let field = node.map { "nodes[\($0)]" } ?? edge.map { "edges[\($0)]" } ?? "graph"
        return WebAdminFieldError(field: field, message: "invalid_" + code)
    }
}
