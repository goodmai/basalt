import BasaltCore
import Foundation
import HTTPTypes
import Hummingbird
import HummingbirdTesting
import NIOCore
import Testing
@testable import BasaltCLI
@testable import BasaltServer

@Suite("Compose block REST access (#1674)")
struct ComposeBlocksAccessTests {
    private let prefix = "/admin/api/compose/blocks/"
    private let key = UUID().uuidString
    private let guest = UUID().uuidString
    private let telemetry = UUID().uuidString
    private var headers: HTTPFields { [.contentType: "application/json", .authorization: "Bearer " + key] }

    private func liveControl() -> ComposeControl {
        var control = ComposeControl(
            status: {
                Issue.record("Unexpected live status")
                return ComposeStatus(name: "live", pipelines: [], models: [], spentToday: 0)
            },
            apply: { _ throws(BasaltError) in
                Issue.record("Unexpected live apply")
                throw .invalidRequestStructure(details: "live apply")
            }
        )
        control.preview = control.apply
        control.plan = { _ throws(BasaltError) in
            Issue.record("Unexpected live plan")
            throw .invalidRequestStructure(details: "live plan")
        }
        control.parseSpec = { _ throws(BasaltError) in
            Issue.record("Unexpected live parser")
            throw .invalidRequestStructure(details: "live parser")
        }
        return control
    }

    private func makeApp(
        configured: Bool = true, parser: ComposeBlockAccess? = ServeCommand.composeBlockAccess,
        live: Bool = false, editor: ComposeControl.BlockEditor? = nil,
        preview: (@Sendable (ComposeApply) async throws(BasaltError) -> ComposeDiff)? = nil
    ) throws -> Application<RouterResponder<BasicRequestContext>> {
        let engine = MockInferenceEngine()
        let orchestrator = ModelOrchestratorActor(engine: engine, telemetry: TelemetryTracker())
        var config = try ServerConfig(
            modelPath: "local", apiKey: configured ? key : nil,
            access: .init(virtualKeys: configured ? [VirtualKey(key: guest, id: "guest")] : [])
        )
        config.telemetryKey = configured ? telemetry : nil
        var server = RESTServer(orchestrator: orchestrator, config: config)
        if let parser { server = server.withComposeBlockAccess(parser) }
        var control = liveControl()
        control.editBlocks = editor
        if let preview { control.preview = preview }
        server = server.withPipelines(nil, compose: live || preview != nil || editor != nil ? control : nil).withReadyHandler(nil)
        return Application(router: server.makeRouter())
    }

    private func post(
        _ client: some TestClientProtocol, _ operation: String, _ body: Data,
        expecting status: HTTPResponse.Status = .ok, headers custom: HTTPFields? = nil
    ) async throws -> Data {
        try await client.execute(
            uri: prefix + operation, method: .post, headers: custom ?? headers, body: ByteBuffer(bytes: body)
        ) { response in
            try #require(response.status == status)
            #expect(response.headers[.cacheControl] == "no-store")
            return Data(response.body.readableBytesView)
        }
    }

    private func input(_ graph: ComposeBlockGraph = .starterTemplate) throws -> Data {
        try JSONEncoder().encode(ComposeBlockAPI.Blocks(name: "demo", graph: graph, distillation: nil))
    }

    private func source(_ yaml: String) throws -> Data {
        try JSONEncoder().encode(ComposeBlockAPI.Source(yaml: yaml))
    }

    @Test("The authenticated exchange preserves the submitted source and optional settings", arguments: [false, true])
    func roundTrip(_ live: Bool) async throws {
        let settings = live ? DistillationStudioConfig(teacherModel: "org/\"t\"\\file") : nil
        var graph = ComposeBlockGraph.starterTemplate
        graph.nodes[1].modelOrRef = "org/e\u{301}-\"model\"\\nested"
        graph.edges[0].condition = "route=a=b"
        graph.nodes[1].enableThinking = live
        graph.nodes[3].enableThinking = !live
        let blocks = ComposeBlockAPI.Blocks(name: "demo", graph: graph, distillation: settings)
        let expected = try graph.compileComposeV3YAML(name: blocks.name, distillation: settings)
        try await makeApp(live: live).test(.router) { client in
            let raw = try await post(client, "compile", JSONEncoder().encode(blocks))
            let result = try JSONDecoder().decode(ComposeBlockAPI.Compilation.self, from: raw)
            #expect(result.yaml.utf8.elementsEqual(expected.utf8))
            #expect(result.topologicalOrder == blocks.graph.validate().orderedNodeIDs)
            let imported = try await post(client, "import", source(result.yaml))
            let payload = try JSONDecoder().decode(ComposeBlockAPI.Blocks.self, from: imported)
            let document = try payload.document(for: result.yaml)
            let reference = try ComposeFile.importBlocks(expected)
            #expect(document == reference)
            #expect(document.distillation == settings)
            #expect(document.graph.edges == blocks.graph.edges)
            #expect(document.graph.nodes.map(\.enableThinking) == [nil, live, nil, !live])
            let changed = result.yaml.precomposedStringWithCanonicalMapping
            try #require(changed == result.yaml && !changed.utf8.elementsEqual(result.yaml.utf8))
            #expect(throws: ComposeBlockImportError.wouldChangeSource) { try payload.document(for: changed) }
            let replay = try await post(client, "compile", imported)
            let again = try JSONDecoder().decode(ComposeBlockAPI.Compilation.self, from: replay)
            #expect(again.yaml.utf8.elementsEqual(expected.utf8))
        }
    }

    @Test("No route trusts an internal header or an absent, virtual or telemetry key", arguments: [false, true])
    func authorization(_ configured: Bool) async throws {
        try await makeApp(configured: configured).test(.router) { client in
            for operation in ["compile", "import", "preview", "complete", "apply", "rollback", "rollback/preview"] {
                for credential in ["", "wrong", guest, telemetry] {
                    var fields: HTTPFields = [.contentType: "application/json"]
                    fields[APIKeyAuthenticator<BasicRequestContext>.rateKeyHeader] = "master"
                    if !credential.isEmpty { fields[.authorization] = "Bearer " + credential }
                    let restricted = configured && (credential == guest || credential == telemetry)
                    _ = try await post(
                        client, operation, Data("{}".utf8),
                        expecting: restricted ? .forbidden : .unauthorized, headers: fields
                    )
                }
            }
        }
    }

    @Test("No fallback to live Compose when the block parser is absent")
    func unavailable() async throws {
        try await makeApp(parser: nil, live: true).test(.router) { client in
            let yaml = try ComposeBlockGraph.starterTemplate.compileComposeV3YAML(name: "demo")
            _ = try await post(client, "compile", input(), expecting: .serviceUnavailable)
            _ = try await post(client, "import", source(yaml), expecting: .serviceUnavailable)
        }
    }
}

extension ComposeBlocksAccessTests {
    @Test("Origin, browser, credential, query, media and size checks cover every endpoint", arguments: ["compile", "import", "preview", "complete", "apply", "rollback", "rollback/preview"])
    func boundaries(_ operation: String) async throws {
        let alternate = try #require(HTTPField.Name("x-api-key"))
        let site = try #require(HTTPField.Name("sec-fetch-site"))
        let data = Data("{}".utf8)
        let limit = WebAdminController.bodyLimit
        #expect(JSONNestingLimitMiddleware<BasicRequestContext>.bodyLimit(for: prefix + operation) == limit)
        try await makeApp().test(.router) { client in
            var fields = headers
            fields[.origin] = "https://unrelated.invalid"
            _ = try await post(client, operation, data, expecting: .forbidden, headers: fields)
            fields = headers
            fields[site] = "same-site"
            _ = try await post(client, operation, data, expecting: .forbidden, headers: fields)
            fields = headers
            fields[alternate] = key
            fields[.authorization] = "Bearer invalid"
            _ = try await post(client, operation, data, expecting: .unauthorized, headers: fields)
            fields = headers
            fields[.contentType] = "text/plain"
            _ = try await post(client, operation, data, expecting: .unsupportedMediaType, headers: fields)
            _ = try await post(client, operation + "?apply=1", data, expecting: .badRequest)
            _ = try await post(client, operation, Data(repeating: 32, count: limit + 1), expecting: .contentTooLarge)
        }
    }

    @Test("A rejected compiler result and a different returned source cannot become editable")
    func parserAuthority() async throws {
        let yaml = try ComposeBlockGraph.starterTemplate.compileComposeV3YAML(name: "demo")
        let other = try ComposeFile.importBlocks(yaml)
        let parser = ComposeBlockAccess(
            validate: { generated throws(ComposeBlockImportError) in
                #expect(generated.utf8.elementsEqual(yaml.utf8))
                throw .invalid(line: 11, column: 7)
            },
            importSource: { _ in other }
        )
        try await makeApp(parser: parser, live: true).test(.router) { client in
            let raw = try await post(client, "compile", input(), expecting: .badRequest)
            let rejection = try JSONDecoder().decode(ComposeBlockAPI.Rejection.self, from: raw)
            #expect(rejection.error == "invalid_yaml" && rejection.line == 11 && rejection.column == 7)
            let draft = yaml + "# local edits\n"
            try await rejected(client, draft, code: "would_change_source")
        }
    }

    @Test("Reject unknown and repeated keys even when escaped or nested, preserve legitimate nulls")
    func strictJSON() async throws {
        let yaml = try ComposeBlockGraph.starterTemplate.compileComposeV3YAML(name: "demo")
        let request = String(decoding: try input(), as: UTF8.self)
        let sourceBody = String(decoding: try source(yaml), as: UTF8.self)
        let compatible = request.replacingOccurrences(of: #""name":"demo""#, with: #""name":"demo","distillation":null"#)
        try #require(compatible != request)
        let settings = ComposeBlockAPI.Blocks(name: "demo", graph: .starterTemplate, distillation: .init())
        let enabled = String(decoding: try JSONEncoder().encode(settings), as: UTF8.self)
        let nullable = enabled
            .replacingOccurrences(of: #""remoteStatus":{"#, with: #""remoteStatus":{"etaSeconds":null,"lastError":null,"#)
            .replacingOccurrences(of: #""from":"#, with: #""condition":null,"from":"#)
        try #require(nullable.contains("etaSeconds") && nullable.contains("condition"))
        try await makeApp().test(.router) { client in
            let alternate = try #require(HTTPField.Name("x-api-key"))
            let fields: HTTPFields = [.contentType: "application/json", alternate: key]
            _ = try await post(client, "compile", Data(compatible.utf8), headers: fields)
            _ = try await post(client, "compile", Data(nullable.utf8), headers: fields)
            let duplicate = String(sourceBody.dropFirst().dropLast()).replacingOccurrences(of: #""yaml":"#, with: #""\u0079aml":"#)
            for extra in [#""base":"/tmp""#, #""apply":true"#, #""distillation":null"#, duplicate] {
                let body = "{" + extra + "," + String(sourceBody.dropFirst())
                let raw = try await post(client, "import", Data(body.utf8), expecting: .badRequest)
                let failure = try JSONDecoder().decode(ComposeBlockAPI.Rejection.self, from: raw)
                #expect(failure.error == "invalid_source")
            }
            let nodeID = #""id":"primary_llm""#
            for extra in [#""future":null"#, #""\u0069d":"primary_llm""#, #""max_tokens":3"#] {
                let body = request.replacingOccurrences(of: nodeID, with: extra + "," + nodeID)
                try #require(body != request)
                let raw = try await post(client, "compile", Data(body.utf8), expecting: .badRequest)
                let failure = try JSONDecoder().decode(ComposeBlockAPI.Rejection.self, from: raw)
                #expect(failure.error == "invalid_blocks")
            }
        }
    }

    private func rejected(_ client: some TestClientProtocol, _ yaml: String, code: String) async throws {
        let data = try await post(client, "import", source(yaml), expecting: .badRequest)
        let failure = try JSONDecoder().decode(ComposeBlockAPI.Rejection.self, from: data)
        #expect(failure.error == code)
        let text = String(decoding: data, as: UTF8.self)
        #expect(!text.contains("private_marker") && !text.contains("source:") && !text.contains("graphs:"))
        if code == "duplicate_key" { #expect((failure.line ?? 0) > 0) }
        if code == "invalid_yaml" { #expect(failure.line == 2 && failure.column != nil) }
    }

    @Test("No path lookup, execution, secret echo or silent YAML loss")
    func sourceSafety() async throws {
        let yaml = try ComposeBlockGraph.starterTemplate.compileComposeV3YAML(name: "demo")
        let malformed = yaml.replacingOccurrences(of: "name: \"demo\"", with: "name: [}")
        let duplicate = yaml.replacingOccurrences(of: "models:", with: "models: {}\nmodels:")
        let option = yaml.replacingOccurrences(of: "type: model", with: "type: model\n        max_tokens: 17")
        let privatePath = "experimental:\n  ane_vision_tower: \"/private_marker\"\n"
        try await makeApp(live: true).test(.router) { client in
            try await rejected(client, malformed, code: "invalid_yaml")
            try await rejected(client, duplicate, code: "duplicate_key")
            try await rejected(client, option, code: "would_change_source")
            try await rejected(client, yaml + privatePath, code: "would_change_source")
            try await rejected(client, yaml + "# private_marker\n", code: "would_change_source")
            try await rejected(client, "/private_marker", code: "unsupported")
            try await rejected(client, "version: 3\nmodels: &private_marker {}\n", code: "unsupported")
            _ = try await post(client, "import", source(yaml))
        }
    }

    @Test("A condition with two inputs cannot be attributed to an arbitrary edge on import")
    func ambiguous() async throws {
        let graph = ComposeBlockGraph(nodes: [
            .init(id: "z", kind: .model, label: "Z", modelOrRef: "repo/z"),
            .init(id: "a", kind: .model, label: "A", modelOrRef: "repo/a"),
            .init(id: "private_marker", kind: .output, label: "Output", modelOrRef: "text"),
        ], edges: [
            .init(from: "z", to: "private_marker", condition: "route=fast"),
            .init(from: "a", to: "private_marker"),
        ])
        try await makeApp(live: true).test(.router) { client in
            let data = try await post(client, "compile", input(graph))
            let result = try JSONDecoder().decode(ComposeBlockAPI.Compilation.self, from: data)
            try await rejected(client, result.yaml, code: "ambiguous_condition")
        }
    }
}

extension ComposeBlocksAccessTests {
    @Test("Generated YAML is also bounded even for a smaller JSON request")
    func outputSize() async throws {
        var graph = ComposeBlockGraph.starterTemplate
        graph.nodes[1].modelOrRef = "org/large_literal"
        let request = String(decoding: try input(graph), as: UTF8.self)
        let literal = String(repeating: "\u{80}", count: WebAdminController.bodyLimit / 4)
        let bytes = Data(request.replacingOccurrences(of: "large_literal", with: literal).utf8)
        try #require(bytes.count < WebAdminController.bodyLimit)
        try await makeApp().test(.router) { client in
            let raw = try await post(client, "compile", bytes, expecting: .contentTooLarge)
            let failure = try JSONDecoder().decode(ComposeBlockAPI.Rejection.self, from: raw)
            #expect(failure.error == "too_large")
        }
    }

    @Test("Canonical parser errors and secret-like values never disclose input")
    func diagnostics() async throws {
        var graph = ComposeBlockGraph.starterTemplate
        let yaml = try graph.compileComposeV3YAML(name: "demo")
        let marker = "sk-" + String(repeating: "x", count: 24)
        let hidden = yaml.replacingOccurrences(of: graph.nodes[1].modelOrRef, with: "org/" + marker)
        let missing = yaml.replacingOccurrences(of: "model: \"primary_llm\"", with: "model: \"private_marker\"")
        graph.nodes[1].modelOrRef = "org/" + marker
        let invalid = try input(graph)
        try await makeApp().test(.router) { client in
            let badModel = try await post(client, "import", source(missing), expecting: .badRequest)
            let problem = try JSONDecoder().decode(ComposeBlockAPI.Rejection.self, from: badModel)
            #expect(problem.error == "invalid_yaml")
            #expect(!String(decoding: badModel, as: UTF8.self).contains("private_marker"))
            let graphError = try await post(client, "compile", invalid, expecting: .badRequest)
            let yamlError = try await post(client, "import", source(hidden), expecting: .badRequest)
            for raw in [graphError, yamlError] {
                #expect(!String(decoding: raw, as: UTF8.self).contains(marker))
            }
        }
    }
}

extension ComposeBlocksAccessTests {
    private struct Reply: Decodable {
        let field_errors: [WebAdminFieldError]
    }

    @Test("The first invalid input is addressed by index without reflecting source text")
    func focus() async throws {
        var cycle = ComposeBlockGraph.starterTemplate
        cycle.edges.append(ComposeBlockEdge(from: "safety_gate", to: "primary_llm"))
        var duplicate = ComposeBlockGraph.starterTemplate
        duplicate.edges.append(duplicate.edges[0])
        var condition = ComposeBlockGraph.starterTemplate
        condition.edges[1].condition = "private_marker="
        var reference = ComposeBlockGraph.starterTemplate
        reference.nodes[1].modelOrRef = "cloud:private_marker"
        var invalidID = ComposeBlockGraph.starterTemplate
        invalidID.nodes[2].id = "private_marker!"
        var loop = ComposeBlockGraph.starterTemplate
        loop.edges[2].from = "final_out"
        var unsupported = ComposeBlockGraph.starterTemplate
        unsupported.nodes[0].enableThinking = true
        #expect(unsupported.validate().errors == [.unsupportedThinkingPolicy("rag_lookup")])
        let cases: [(ComposeBlockGraph, Set<String>, String)] = [
            (unsupported, ["nodes[0]"], "invalid_thinking"),
            (cycle, ["edges[1]", "edges[3]"], "invalid_cycle"),
            (duplicate, ["edges[3]"], "invalid_duplicate"),
            (condition, ["edges[1]"], "invalid_condition"),
            (reference, ["nodes[1]"], "invalid_reference"),
            (invalidID, ["nodes[2]"], "invalid_id"),
            (loop, ["edges[2]"], "invalid_loop")
        ]
        try await makeApp().test(.router) { client in
            for (graph, fields, code) in cases {
                let body = try await post(client, "compile", input(graph), expecting: .badRequest)
                let errors = try JSONDecoder().decode(Reply.self, from: body).field_errors
                try #require(errors.count == 1)
                #expect(fields.contains(errors[0].field) && errors[0].message == code)
                #expect(!String(decoding: body, as: UTF8.self).contains("private_marker"))
            }
        }
    }
}

extension ComposeBlocksAccessTests {
    @Test("Only canonical source reaches the live preview, which never exposes model strings or starts an apply")
    func previewOnly() async throws {
        let yaml = try ComposeBlockGraph.starterTemplate.compileComposeV3YAML(name: "demo")
        let app = try makeApp(preview: { request throws(BasaltError) in
            #expect(request == ComposeApply(yaml: yaml))
            var diff = ComposeDiff()
            diff.chat = "private_marker"
            diff.added = ["private_marker"]
            diff.kept = ["a", "b"]
            diff.refusal = "private_marker"
            return diff
        })
        try await app.test(.router) { client in
            let raw = try await post(client, "preview", source(yaml))
            let result = try JSONDecoder().decode(ComposeBlockAPI.Preview.self, from: raw)
            #expect(result.status == .refused && result.switchesChat)
            #expect(result.added == 1 && result.removed == 0 && result.kept == 2)
            #expect(!String(decoding: raw, as: UTF8.self).contains("private_marker"))
        }
        try await makeApp(live: true).test(.router) { client in
            _ = try await post(client, "preview", source(yaml + "\n"), expecting: .badRequest)
            let extras = try JSONEncoder().encode(ComposeApply(yaml: yaml, base: "/"))
            _ = try await post(client, "preview", extras, expecting: .badRequest)
        }
    }

    @Test("Dry runs decline a missing, changed or refused deployment without leaking errors")
    func previewErrors() async throws {
        let yaml = try ComposeBlockGraph.starterTemplate.compileComposeV3YAML(name: "demo")
        let body = try source(yaml)
        try await makeApp().test(.router) { client in
            _ = try await post(client, "preview", body, expecting: .serviceUnavailable)
        }
        let conflict = try makeApp(preview: { _ throws(BasaltError) in throw .serverBusy(retryAfterSeconds: 5) })
        try await conflict.test(.router) { client in
            _ = try await post(client, "preview", body, expecting: .conflict)
        }
        let refused = try makeApp(preview: { _ throws(BasaltError) in throw .invalidRequestStructure(details: "private_marker") })
        try await refused.test(.router) { client in
            let data = try await post(client, "preview", body, expecting: .unprocessableContent)
            #expect(!String(decoding: data, as: UTF8.self).contains("private_marker"))
        }
        var diff = ComposeDiff()
        #expect(ComposeBlockAPI.Preview(diff).status == .ready)
        diff.restart = "different name"
        #expect(ComposeBlockAPI.Preview(diff).status == .restart)
    }
}

extension ComposeBlocksAccessTests {
    @Test("The editor takes an exact canonical apply body and a separate source-free rollback")
    func confirmations() async throws {
        let yaml = try ComposeBlockGraph.starterTemplate.compileComposeV3YAML(name: "demo")
        let first = UUID().uuidString
        let second = UUID().uuidString
        let app = try makeApp(editor: { edit throws(ComposeBlockAPI.Failure) in
            var diff = ComposeDiff()
            diff.chat = "never_expose"
            switch edit {
            case .preview(let source):
                #expect(source.utf8.elementsEqual(yaml.utf8))
                return .init(diff, operation: .apply, token: first, canRollback: false)
            case .apply(let request):
                #expect(request == .init(yaml: yaml, token: first))
                return .init(diff, canRollback: true)
            case .previewRollback:
                return .init(diff, operation: .rollback, token: second, canRollback: true)
            case .rollback(let saved):
                #expect(saved.token == second)
                return .init(diff, canRollback: false)
            }
        })
        try await app.test(.router) { client in
            let apply = try JSONEncoder().encode(ComposeBlockAPI.Confirmation(yaml: yaml, token: first))
            let rollback = try JSONEncoder().encode(ComposeBlockAPI.Saved(token: second))
            let a = try await post(client, "preview", source(yaml))
            let b = try await post(client, "apply", apply)
            let c = try await post(client, "rollback/preview", Data("{}".utf8))
            let d = try await post(client, "rollback", rollback)
            let replies = try [a, b, c, d].map { data in
                #expect(!String(decoding: data, as: UTF8.self).contains("never_expose"))
                return try JSONDecoder().decode(ComposeBlockAPI.Preview.self, from: data)
            }
            #expect(replies.allSatisfy { $0.valid })
            #expect(replies.map(\.token) == [first, nil, second, nil])
            #expect(replies.map(\.canRollback) == [false, true, true, false])
            _ = try await post(client, "apply", rollback, expecting: .badRequest)
            _ = try await post(client, "rollback", apply, expecting: .badRequest)
            _ = try await post(client, "rollback/preview", rollback, expecting: .badRequest)
        }
    }

    @Test("Invalid confirmations never enter a host, and absent, stale and damaged hosts are distinct")
    func rejectedConfirmations() async throws {
        let ticket = UUID().uuidString
        let discovery = Data("{}".utf8)
        let duplicate = Data("{\"token\":\"\(ticket)\",\"token\":\"\(ticket)\"}".utf8)
        try await makeApp().test(.router) { client in
            _ = try await post(client, "rollback/preview", discovery, expecting: .serviceUnavailable)
            _ = try await post(client, "rollback", duplicate, expecting: .badRequest)
            _ = try await post(client, "rollback", Data("{\"token\":\"x\"}".utf8), expecting: .badRequest)
            let yaml = try ComposeBlockGraph.starterTemplate.compileComposeV3YAML(name: "demo")
            let data = try JSONEncoder().encode(ComposeBlockAPI.Confirmation(yaml: yaml, token: ticket))
            _ = try await post(client, "apply", data, expecting: .serviceUnavailable)
            let rollback = try JSONEncoder().encode(ComposeBlockAPI.Saved(token: ticket))
            _ = try await post(client, "rollback", rollback, expecting: .serviceUnavailable)
            let changed = try JSONEncoder().encode(ComposeBlockAPI.Confirmation(yaml: yaml + "\n", token: ticket))
            _ = try await post(client, "apply", changed, expecting: .badRequest)
            let repeated = Data(data.dropLast()) + Data(",\"token\":\"\(ticket)\"}".utf8)
            _ = try await post(client, "apply", repeated, expecting: .badRequest)
        }
        let cases: [(ComposeBlockAPI.Failure, HTTPResponse.Status)] = [
            (.unavailable, .serviceUnavailable), (.changed, .conflict),
            (.degraded, .internalServerError), (.refused, .unprocessableContent)
        ]
        for (error, status) in cases {
            let app = try makeApp(editor: { _ throws(ComposeBlockAPI.Failure) in throw error })
            try await app.test(.router) { client in
                _ = try await post(client, "rollback/preview", discovery, expecting: status)
            }
        }
    }

    @Test("Completions use the native range and cap with exact JSON input")
    func suggestions() async throws {
        let text = "name: \"🌊\"\ngra"
        let query = ComposeBlockCompletion.Query(yaml: text, cursor: text.utf16.count)
        try await makeApp().test(.router) { client in
            let data = try await post(client, "complete", JSONEncoder().encode(query))
            let reply = try JSONDecoder().decode(ComposeBlockCompletion.self, from: data)
            #expect(reply == ComposeBlockCompletion(query))
            #expect(reply.accepting("graphs:", for: query) == "name: \"🌊\"\ngraphs:")
            let bad = ComposeBlockCompletion.Query(yaml: "🌊", cursor: 1)
            _ = try await post(client, "complete", JSONEncoder().encode(bad), expecting: .unprocessableContent)
            for suffix in ["3.0", "3e0", "null", "\"3\"", "true", #"3,"\u0063ursor":3"#] {
                let input = Data("{\"yaml\":\"gra\",\"cursor\":\(suffix)}".utf8)
                _ = try await post(client, "complete", input, expecting: .badRequest)
            }
            let key = "sk-" + String(repeating: "x", count: 21)
            let source = "name: \(key)\ngra"
            let raw = ComposeBlockCompletion.Query(yaml: source, cursor: source.utf16.count)
            let rejection = try await post(client, "complete", JSONEncoder().encode(raw), expecting: .badRequest)
            #expect(!String(decoding: rejection, as: UTF8.self).contains(key))
        }
    }
}

extension ComposeBlocksAccessTests {
    @Test("Reject invalid direct reasoning policies before compilation")
    func typedThinking() async throws {
        var graph = ComposeBlockGraph.starterTemplate
        graph.nodes[1].enableThinking = false
        let valid = String(decoding: try input(graph), as: UTF8.self)
        let key = #""enableThinking":false"#
        try #require(valid.contains(key))
        let invalid = [#""true""#, "1", "null", #"false,"enableThinking":true"#]
        try await makeApp().test(.router) { client in
            for value in invalid {
                let body = valid.replacingOccurrences(of: key, with: #""enableThinking":\#(value)"#)
                _ = try await post(client, "compile", Data(body.utf8), expecting: .badRequest)
            }
        }
    }
}
