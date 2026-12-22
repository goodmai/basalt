import BasaltCore
import Foundation
import HTTPTypes
import Hummingbird
import HummingbirdTesting
import Testing
@testable import BasaltApp
@testable import BasaltAppCore
@testable import BasaltServer

@Suite("Native selection admission", .serialized, .timeLimit(.minutes(1)))
struct SimpleNativeAdmissionTests {
    private static let path: RouterPath = "/admin/api/simple/selection"

    @Test("Exact HTTP refusals reach the sheet and the chat instead of a transport error",
          arguments: [307, 400, 401, 403, 404, 409, 413, 415, 422, 429, 503])
    func refused(_ code: Int) async throws {
        let router = Router()
        router.get(Self.path) { _, _ in Self.rejection(code) }
        router.get("/v1/models/current") { _, _ in Self.rejection(code) }
        router.get("/redirect") { _, _ in
            Issue.record("Unexpected redirect")
            return Response(status: .forbidden)
        }
        try await Application(router: router, server: BasaltHTTPServer.http1()).test(.live) { live in
            let port = try #require(live.port)
            let url = try #require(URL(string: "http://localhost:\(port)"))
            let endpoint = EngineEndpoint(base: url, token: "fixture")
            let session = URLSession.isolated
            defer { session.invalidateAndCancel() }
            let client = try #require(SimpleSelectionClient(endpoint, epoch: 1, session: session))
            let problem = SimpleSelectionProblem.http(code)
            #expect(problem.messageKey != "simple.offline")
            await #expect(throws: problem) { try await client.read() }
            let selection = SimpleSelection(kind: .model, modelID: "org/base", id: "org/base", revision: String(repeating: "aa", count: 32))
            let route = SimpleChatRoute(selection: selection, version: "ABCDEF00-0000-4000-8000-000000000001", account: client.scope.account)
            let expected = EngineError.refused(status: code, message: NSLocalizedString(problem.messageKey, comment: ""))
            await #expect(throws: expected) { try await route.check(endpoint, session: session, attachments: false) }
        }
    }

    private static func rejection(_ code: Int) -> Response {
        if code == 307 { return Response(status: .temporaryRedirect, headers: [.location: "/redirect"]) }
        return Response(status: HTTPResponse.Status(code: code))
    }

    @Test("Malformed and oversized selection responses are distinct from transport errors", arguments: [false, true])
    func bounds(_ oversized: Bool) async throws {
        let router = Router()
        router.get(Self.path) { _, _ in
            let json = oversized ? #"{"version":"empty","canRollback":false}"# + String(repeating: " ", count: 256 * 1024) : "{"
            return WebAdminController.textResponse(json, contentType: "application/json", cacheControl: "no-store")
        }
        try await Application(router: router, server: BasaltHTTPServer.http1()).test(.live) { live in
            let port = try #require(live.port)
            let base = try #require(URL(string: "http://localhost:\(port)"))
            let endpoint = EngineEndpoint(base: base, token: "fixture")
            let session = URLSession.isolated
            defer { session.invalidateAndCancel() }
            let client = try #require(SimpleSelectionClient(endpoint, epoch: 1, session: session))
            let expected = oversized ? SimpleSelectionProblem.http(413) : .invalid
            await #expect(throws: expected) { try await client.read() }
        }
    }

    @Test("Both review and chat require a matching active local preset with one healthy answer model")
    func composeGuard() throws {
        let model = ComposeInfo.Model(
            name: "lm", source: "org/base", keep: "always", state: "ready", spentToday: nil, limit: nil, refusal: nil
        )
        let live = ComposeInfo(name: "live", pipelines: ["default"], models: [model], spentToday: 0)
        let accepted = try live.simplePreset(for: "org/base", named: "live", source: "org/base")
        #expect(accepted == "live")
        var wrongPipeline = live
        wrongPipeline.pipelines = ["unused"]
        var multiple = live
        multiple.models.append(model)
        var empty = live
        empty.models = []
        var cloud = live
        cloud.models[0].source = "cloud:provider"
        var loading = live
        loading.models[0].state = "loading"
        var refused = live
        refused.models[0].refusal = "denied"
        for info in [wrongPipeline, multiple, empty, cloud, loading, refused] {
            #expect(throws: SimpleSelectionProblem.unavailable) {
                try info.simplePreset(for: "local", named: nil, source: nil)
            }
        }
        #expect(throws: SimpleSelectionProblem.unavailable) {
            try live.simplePreset(for: "org/changed", named: nil, source: nil)
        }
    }

    @Test("Ready AppModel only switches the chat after authenticated resolve", arguments: [200, 401, 403, 409, 422])
    func openChat(_ code: Int) async throws {
        let selection = SimpleSelection(kind: .adapter, modelID: "org/base", id: "math", revision: String(repeating: "245a8fcb", count: 8))
        let snapshot = SimpleSelectionState(version: "ABCDEF00-0000-4000-8000-000000000002", current: selection, previous: nil, canRollback: true)
        let router = Router()
        router.get(Self.path) { request, _ in
            try #require(request.headers[.authorization]?.hasPrefix("Bearer ") == true)
            if code == 401 { return Self.rejection(code) }
            return try WebAdminController.jsonResponse(.ok, snapshot, cacheControl: "no-store")
        }
        router.post(Self.path) { request, _ in
            try #require(request.headers[.authorization]?.hasPrefix("Bearer ") == true)
            let body = Data(try await request.body.collect(upTo: 4096).readableBytesView)
            let fields = try JSONDecoder().decode([String: String].self, from: body)
            try #require(fields == ["action": "resolve", "version": "ABCDEF00-0000-4000-8000-000000000002"])
            if code != 200 { return Self.rejection(code) }
            return try WebAdminController.jsonResponse(.ok, snapshot, cacheControl: "no-store")
        }
        router.get("/v1/models/current") { _, _ in
            WebAdminController.textResponse(
                #"{"display_name":"org/base","is_ready":true}"#, contentType: "application/json", cacheControl: "no-store"
            )
        }
        let ready = AsyncStream.makeStream(of: Int.self)
        let app = Application(
            router: router, server: BasaltHTTPServer.http1(), configuration: .init(address: .hostname("127.0.0.1", port: 0)),
            onServerRunning: { channel in ready.continuation.yield(channel.localAddress?.port ?? 0) }
        )
        let service = Task {
            defer { ready.continuation.finish() }
            try await app.runService(gracefulShutdownSignals: [])
        }
        defer {
            service.cancel()
            _ = await service.result
        }
        var ports = ready.stream.makeAsyncIterator()
        let port = try #require(await ports.next())
        try #require(port > 0)
        try await Self.checkChat(port: port, selection: selection, status: code)
    }

    @MainActor private static func checkChat(port: Int, selection: SimpleSelection, status: Int) async throws {
        let model = try AppViewRenderTests.model()
        await model.supervisor.send(.adopted(port: port))
        await model.engineChanged(model.supervisor.state)
        defer { model.composeEventsTask?.cancel() }
        model.newConversation(mode: .advanced)
        let previous = try #require(model.selection)
        let old = try #require(model.chats[previous])
        old.send(.draftChanged("stay"))
        model.newConversation(mode: .simple)
        await model.simpleOpening.task?.value
        #expect(model.chats[previous] === old && old.state.draft == "stay")
        if status == 200 {
            let id = try #require(model.selection)
            let chat = try #require(model.chats[id])
            #expect(id != previous && chat.state.conversation.simpleRoute?.selection == selection)
            #expect(chat.state.conversation.simpleRoute?.version == "ABCDEF00-0000-4000-8000-000000000002")
        } else {
            #expect(model.selection == previous && model.chats.count == 1)
            #expect(model.simpleOpening.failure == .http(status))
            #expect(model.simpleOpening.unconnected == nil)
        }
    }
}
