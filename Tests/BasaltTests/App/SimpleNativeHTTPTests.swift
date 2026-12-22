import BasaltCore
import Foundation
import HTTPTypes
import Hummingbird
import HummingbirdTesting
import Testing
@testable import BasaltAppCore
@testable import BasaltServer

struct NativeSelectionFixture: Sendable {
    let path: RouterPath = "/admin/api/simple/selection"
    let base = SimpleSelection(
        kind: .model, modelID: "org/base", id: "org/base", revision: String(repeating: "e1967b02", count: 8)
    )
    let next = SimpleSelection(kind: .adapter, modelID: "org/base", id: "math", revision: String(repeating: "245a8fcb", count: 8))
    let token = UUID().uuidString

    var snapshot: SimpleSelectionState {
        .init(version: "ABCDEF00-0000-4000-8000-000000000001", current: base, previous: nil, canRollback: true)
    }

    var ticket: SimpleSelectionPreview {
        .init(version: "ABCDEF00-0000-4000-8000-000000000001", token: token, current: base, proposed: next, rollback: false)
    }

    func router() -> Router<BasicRequestContext> {
        let router = Router()
        router.get(path) { request, _ in
            try #require(request.headers[.authorization] == "Bearer fixture")
            return try WebAdminController.jsonResponse(.ok, snapshot, cacheControl: "no-store")
        }
        router.get("/v1/models/current") { _, _ in
            WebAdminController.textResponse(
                #"{"display_name":"org/base","is_ready":true}"#, contentType: "application/json", cacheControl: "no-store"
            )
        }
        router.get("/v1/compose") { _, _ in
            let info = """
                {"name":"live","pipelines":["default"],"spent_today":0,
                "models":[{"name":"lm","source":"org/base","keep":"always","state":"ready"}]}
                """
            return WebAdminController.textResponse(info, contentType: "application/json", cacheControl: "no-store")
        }
        router.post("/v1/pipeline") { request, _ in
            try #require(request.headers[.authorization] == "Bearer fixture")
            let field = try #require(HTTPField.Name("x-basalt-adapter"))
            try #require(request.headers[.cacheControl] == "no-store" && request.headers[field] == nil)
            let data = Data(try await request.body.collect(upTo: 4096).readableBytesView)
            return try pipeline(data)
        }
        router.post("/v1/chat/completions") { request, _ in
            let field = try #require(HTTPField.Name("x-basalt-adapter"))
            try #require(request.headers[.cacheControl] == "no-store" && request.headers[.authorization] == "Bearer fixture")
            let data = Data(try await request.body.collect(upTo: 4096).readableBytesView)
            let body = try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
            try #require(body["model"] as? String == "org/base" && body["simpleRoute"] == nil)
            let messages = try #require(body["messages"] as? [[String: String]])
            let plain = messages.first?["content"] == "base"
            try #require(request.headers[field] == (plain ? nil : "math"))
            let result = plain ? "base" : "adapted"
            let answer = "data: {\"choices\":[{\"delta\":{\"content\":\"\(result)\"}}]}\n\ndata: [DONE]\n\n"
            return WebAdminController.textResponse(answer, contentType: "text/event-stream", cacheControl: "no-store")
        }
        router.post(path) { request, _ in
            try #require(request.headers[.authorization] == "Bearer fixture")
            try #require(request.headers[.cacheControl] == "no-store")
            let body = Data(try await request.body.collect(upTo: 4096).readableBytesView)
            return try reply(JSONDecoder().decode([String: String].self, from: body))
        }
        return router
    }

    func pipeline(_ data: Data) throws -> Response {
        struct Input: Decodable {
            let task: String
            let attachments: [[String: String]]?
        }
        let input = try JSONDecoder().decode(Input.self, from: data)
        var graph = GraphRunResponse(graph: "default", outputStep: "final", output: .init(text: "ok"), steps: [], ms: 1)
        if let attachments = input.attachments {
            try #require(attachments.count == 1 && attachments.first?["data"] == "AQ==")
            let result = PipelineResponse(
                perceived: .init(pages: [.init(attachment: 0, page: 1, markdown: "document")]),
                answers: [:], system2: .init(model: "org/base", text: input.task),
                receipt: .init(stages: [], answeredBy: [:], escalated: false, system2Calls: 1, ms: 1)
            )
            if input.task == "pipeline" {
                return try WebAdminController.jsonResponse(.ok, result, cacheControl: "no-store")
            }
            graph.pipelineResponse = result
        } else {
            try #require(input.task == "hello")
        }
        return try WebAdminController.jsonResponse(.ok, graph, cacheControl: "no-store")
    }

    func reply(_ fields: [String: String]) throws -> Response {
        let action = try #require(fields["action"])
        switch action {
        case "resolve":
            try #require(fields.count == 2)
            if fields["version"] == "empty" {
                let empty = SimpleSelectionState(version: "empty", current: nil, previous: nil, canRollback: false)
                return try WebAdminController.jsonResponse(.ok, empty, cacheControl: "no-store")
            }
            if fields["version"] == "ABCDEF00-0000-4000-8000-000000000003" { return Response(status: .conflict) }
            if fields["version"] == "ABCDEF00-0000-4000-8000-000000000004" { return Response(status: .unprocessableContent) }
            return try WebAdminController.jsonResponse(.ok, snapshot, cacheControl: "no-store")
        case "preview":
            try #require(fields["version"] == "ABCDEF00-0000-4000-8000-000000000001" && fields.count == 5 && fields["modelID"] == "org/base")
            if fields["kind"] == "compose" {
                try #require(fields["id"] == "live")
                let preset = SimpleSelection(
                    kind: .compose, modelID: "org/base", id: "live", revision: String(repeating: "a027c6ef", count: 8)
                )
                let preview = SimpleSelectionPreview(
                    version: "ABCDEF00-0000-4000-8000-000000000001", token: token, current: base, proposed: preset, rollback: false
                )
                return try WebAdminController.jsonResponse(.ok, preview, cacheControl: "no-store")
            }
            try #require(fields["kind"] == "adapter" && fields["id"] == "math")
            return try WebAdminController.jsonResponse(.ok, ticket, cacheControl: "no-store")
        case "rollback":
            try #require(fields == ["action": "rollback", "version": "ABCDEF00-0000-4000-8000-000000000001"])
            let rollback = SimpleSelectionPreview(version: "ABCDEF00-0000-4000-8000-000000000001", token: token, current: base, proposed: nil, rollback: true)
            return try WebAdminController.jsonResponse(.ok, rollback, cacheControl: "no-store")
        default:
            try #require(["cancel", "confirm"].contains(action))
            try #require(fields == ["action": action, "version": "ABCDEF00-0000-4000-8000-000000000001", "token": token])
            let saved = SimpleSelectionState(version: "ABCDEF00-0000-4000-8000-000000000002", current: next, previous: base, canRollback: true)
            return try WebAdminController.jsonResponse(.ok, action == "confirm" ? saved : snapshot, cacheControl: "no-store")
        }
    }
}

@Suite("Native Simple selection HTTP", .timeLimit(.minutes(1)))
struct SimpleNativeHTTPTests {
    @Test("Authenticated preview, cancel, confirm, rollback and explicit resolve use the same endpoint")
    func roundTrip() async throws {
        let fixture = NativeSelectionFixture()
        try await Application(router: fixture.router(), server: BasaltHTTPServer.http1()).test(.live) { live in
            let port = try #require(live.port)
            let base = try #require(URL(string: "http://localhost:\(port)"))
            let endpoint = EngineEndpoint(base: base, token: "fixture")
            let session = URLSession.isolated
            defer { session.invalidateAndCancel() }
            let client = try #require(SimpleSelectionClient(endpoint, epoch: 2, session: session))
            let state = try await client.read()
            #expect(state == fixture.snapshot)
            let resolved = try await client.resolve(state)
            let route: SimpleChatRoute = try #require(resolved)
            #expect(route.selection == fixture.base && route.version == state.version)
            let empty = SimpleSelectionState(version: "empty", current: nil, previous: nil, canRollback: false)
            let unpinned = try await client.resolve(empty)
            #expect(unpinned == nil)
            let ticket = try await client.preview(.adapter("math"), from: state)
            #expect(ticket == fixture.ticket)
            let cancelled = try await client.finish(ticket, confirm: false)
            #expect(cancelled == state)
            let fresh = try await client.preview(.adapter("math"), from: state)
            let saved = try await client.finish(fresh, confirm: true)
            #expect(saved.version == "ABCDEF00-0000-4000-8000-000000000002" && saved.current == fixture.next)
            let rollback = try await client.preview(nil, from: state)
            #expect(rollback.rollback && rollback.proposed == nil)
            var conversation = ConversationSnapshot(id: ConversationID(), model: "org/base")
            conversation.simpleRoute = SimpleChatRoute(selection: fixture.next, version: saved.version, account: client.scope.account)
            conversation.messages = [MessageSnapshot(id: MessageID(), role: .user, parts: [.text("hello")])]
            let engine = EngineClient.http(endpoint, session: session)
            let answer = try await AppEngineClientTests.collect(engine.chat(ChatRequest(conversation)))
            #expect(answer == [.text("adapted")])
            conversation.simpleRoute = route
            conversation.messages = [MessageSnapshot(id: MessageID(), role: .user, parts: [.text("base")])]
            let plain = try await AppEngineClientTests.collect(engine.chat(ChatRequest(conversation)))
            #expect(plain == [.text("base")])
            try await Self.checkPreset(client, state)
            try await Self.checkFailures(client, state)
        }
    }

    private static func checkPreset(_ client: SimpleSelectionClient, _ state: SimpleSelectionState) async throws {
        let ticket = try await client.preview(.compose(name: "live", source: "org/base"), from: state)
        #expect(ticket.proposed?.kind == .compose && ticket.proposed?.id == "live")
        let selection = try #require(ticket.proposed)
        let route = SimpleChatRoute(selection: selection, version: "ABCDEF00-0000-4000-8000-000000000002", account: client.scope.account)
        var request = AppEngineClientTests.request("hello")
        request.simpleRoute = route
        let engine = EngineClient.http(client.endpoint, session: client.session)
        let deltas = try await AppEngineClientTests.collect(engine.chat(request))
        #expect(deltas == [.text("ok")])
        let file = try #require(ChatAttachment(name: "report.pdf", data: Data([1])))
        for task in ["pipeline", "graph"] {
            let output = try await engine.pipeline(PipelineCall(attachments: [file], task: task, simpleRoute: route))
            #expect(output.system2?.text == task && output.perceived.pages?.first?.markdown == "document")
        }
        let sculta = AppEngineClientTests.request("/sculta edit this shape")
        #expect(sculta.isSculta)
        #expect(throws: EngineError.refused(status: 422, message: String(localized: "simple.composeTextOnly"))) {
            try SimpleChatRoute.composeBody(sculta)
        }
        for target in [SimplePromotionTarget.compose(name: "draft", source: nil), .compose(name: "live", source: "other")] {
            await #expect(throws: SimpleSelectionProblem.unavailable) {
                try await client.preview(target, from: state)
            }
        }
    }

    @Test("Reject invalid history before a preview, rollback, or resolving a chat")
    func malformed() async throws {
        let fixture = NativeSelectionFixture()
        let next = fixture.next
        let absent = SimpleSelection(kind: .adapter, modelID: next.modelID, id: "none", revision: next.revision)
        let badRevision = SimpleSelection(kind: .model, modelID: next.modelID, id: next.modelID, revision: " ")
        let badParent = SimpleSelection(kind: .adapter, modelID: "../missing", id: next.id, revision: next.revision)
        let badName = SimpleSelection(kind: .compose, modelID: next.modelID, id: "a/b", revision: next.revision)
        let version = fixture.snapshot.version
        let invalid: [SimpleSelectionState] = [
            .init(version: "empty", current: next, previous: nil, canRollback: true),
            .init(version: " ", current: next, previous: nil, canRollback: true),
            .init(version: version, current: next, previous: next, canRollback: true),
            .init(version: version, current: next, previous: badRevision, canRollback: true),
            .init(version: version, current: absent, previous: nil, canRollback: true),
            .init(version: version, current: badParent, previous: nil, canRollback: true),
            .init(version: version, current: badName, previous: nil, canRollback: true),
        ]
        let endpoint = EngineEndpoint(base: try #require(URL(string: "http://localhost:1")), token: "fixture")
        let client = try #require(SimpleSelectionClient(endpoint, epoch: 1))
        for state in invalid {
            #expect(!state.hasValidHistory)
            await #expect(throws: SimpleSelectionProblem.invalid) { _ = try await client.resolve(state) }
            await #expect(throws: SimpleSelectionProblem.invalid) { _ = try await client.preview(nil, from: state) }
        }
        #expect(fixture.snapshot.hasValidHistory)
        #expect(SimpleSelectionState(version: version, current: nil, previous: nil, canRollback: false).hasValidHistory)
    }

    private static func checkFailures(_ client: SimpleSelectionClient, _ state: SimpleSelectionState) async throws {
        for (version, problem) in [("ABCDEF00-0000-4000-8000-000000000003", SimpleSelectionProblem.changed), ("ABCDEF00-0000-4000-8000-000000000004", .unavailable), ("ABCDEF00-0000-4000-8000-000000000000", .changed)] {
            let other = SimpleSelectionState(version: version, current: state.current, previous: nil, canRollback: true)
            await #expect(throws: problem) { try await client.resolve(other) }
        }
        let swapped = SimpleSelectionState(version: state.version, current: nil, previous: nil, canRollback: false)
        await #expect(throws: SimpleSelectionProblem.changed) { try await client.resolve(swapped) }
    }

    @Test("No key never requests private state and a stopped engine does not create a replacement chat")
    func noAccess() async throws {
        let launch = HelperLaunch(executable: URL(fileURLWithPath: "/usr/bin/false"), arguments: [])
        let supervisor = EngineSupervisor(launch: launch, environment: .live, token: "")
        let stopped = await supervisor.state
        await #expect(throws: SimpleSelectionProblem.offline) { try await supervisor.simpleChat(for: stopped) }
        await supervisor.send(.adopted(port: 1))
        let ready = await supervisor.state
        let admission = try await supervisor.simpleChat(for: ready)
        #expect(admission == .unconnected)
        await #expect(throws: SimpleSelectionProblem.access) { try await supervisor.promotionClient(for: ready) }
        let client = await supervisor.simpleClient
        #expect(client == nil)
        let url = try #require(URL(string: "https://example.invalid:8000"))
        #expect(SimpleSelectionClient(EngineEndpoint(base: url, token: "fixture"), epoch: 1) == nil)
    }

    @Test("Invalid adapter IDs never reach the wire", arguments: ["base", "NONE", "", ".", "bad/name", "x\r\nBad: y"])
    func rejectID(_ id: String) {
        #expect(!SimpleSelectionClient.validAdapter(id))
    }
}
