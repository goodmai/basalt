import BasaltCore
import Foundation
import Hummingbird
import HummingbirdTesting
import Testing
@testable import BasaltAppCore
@testable import BasaltServer

@Suite("Native Studio uses authenticated loopback REST and resumes SSE by sequence", .timeLimit(.minutes(1)))
struct LocalStudioHTTPTests {
    private struct Validated: Encodable {
        let valid = true
        let normalizedCorpus: CorpusSourceMix
        let warnings: [String] = []
    }

    private static func check(_ request: Request) throws {
        try #require(request.headers[.authorization] == "Bearer fixture")
        try #require(request.headers[.cacheControl] == "no-store")
    }

    private static func body(_ request: Request) async throws -> Data {
        try check(request)
        try #require(request.headers[.contentType] == "application/json")
        return Data(try await request.body.collect(upTo: 32 << 10).readableBytesView)
    }

    private static func router(_ fixture: LocalStudioFixture) -> Router<BasicRequestContext> {
        let router = Router()
        router.post("/admin/api/studio/inspect") { request, _ in
            let recipe = try JSONDecoder().decode(StudioTrainingRecipe.self, from: await body(request))
            try #require(recipe.modelID == "local")
            try #require(fixture.inspection.matches(recipe))
            return try WebAdminController.jsonResponse(.ok, fixture.inspection, cacheControl: "no-store")
        }
        router.post("/admin/api/studio/validate") { request, _ in
            let payload = try JSONDecoder().decode([String: CorpusSourceMix].self, from: await body(request))
            let mix = try #require(payload["corpus"])
            try #require(mix == fixture.inspection.recipe.corpus)
            return try WebAdminController.jsonResponse(.ok, Validated(normalizedCorpus: mix), cacheControl: "no-store")
        }
        router.post("/admin/api/studio/jobs") { request, _ in
            let start = try JSONDecoder().decode(StudioStart.self, from: await body(request))
            try #require(start == fixture.start)
            return try WebAdminController.jsonResponse(.accepted, fixture.job(1, .queued), cacheControl: "no-store")
        }
        router.get("/admin/api/studio/jobs/\(fixture.jobID)/events") { request, _ in
            try check(request)
            try #require(request.headers[.accept] == "text/event-stream")
            let cursor = try #require(request.uri.queryParameters.get("after").flatMap { Int($0) })
            try #require(cursor == 1 || cursor == 3)
            let next = cursor == 1 ? fixture.job(2, .running) : fixture.job(4, .succeeded)
            let json = String(decoding: try JSONEncoder().encode(next), as: UTF8.self)
            let sse = ": pulse\r\n\r\nid: \(next.sequence)\r\nevent: snapshot\r\ndata: \(json)\r\n\r\n"
            return WebAdminController.textResponse(sse, contentType: "text/event-stream", cacheControl: "no-store")
        }
        router.get("/admin/api/studio/jobs/\(fixture.jobID)") { request, _ in
            try check(request)
            try #require(request.uri.queryParameters.get("after") == "2")
            return try WebAdminController.jsonResponse(.ok, fixture.job(3, .running), cacheControl: "no-store")
        }
        router.post("/admin/api/studio/jobs/\(fixture.jobID)/cancel") { request, _ in
            let payload = try await body(request)
            try #require(payload == Data("{}".utf8))
            return try WebAdminController.jsonResponse(.ok, fixture.job(2, .cancelled), cacheControl: "no-store")
        }
        return router
    }

    @Test("The first stream ends mid-job, status catches up and the second stream delivers the published result")
    func resume() async throws {
        let fixture = try LocalStudioFixture()
        try await Application(router: Self.router(fixture), server: BasaltHTTPServer.http1()).test(.live) { live in
            let port = try #require(live.port)
            let base = try #require(URL(string: "http://localhost:\(port)"))
            let endpoint = EngineEndpoint(base: base, token: "fixture")
            let session = URLSession.isolated
            defer { session.invalidateAndCancel() }
            let client = try #require(LocalStudioClient(endpoint: endpoint, epoch: 2, session: session))
            try await Self.run(fixture, client: client)
        }
    }

    @MainActor private static func run(_ fixture: LocalStudioFixture, client: LocalStudioClient) async throws {
        let handle = LocalStudioClient.handler { client }
        let store = Store(LocalStudioState(mode: .advanced), reduce: LocalStudioState.reduce, handle: handle)
        store.send(.bind(client.scope))
        store.send(.intent(.inspect))
        await store.settle()
        try #require(store.state.stage == .review(fixture.inspection))
        store.send(.intent(.validate))
        await store.settle()
        try #require(store.state.stage == .ready(fixture.inspection))
        store.send(.intent(.start(generation: store.state.generation, id: fixture.id)))
        store.send(.mode(.pro))
        await store.settle()
        #expect(store.state.stage == .finished(fixture.job(4, .succeeded)))
        #expect(store.running.isEmpty)
        let active = Store(fixture.running(scope: client.scope), reduce: LocalStudioState.reduce, handle: handle)
        active.send(.intent(.stop(generation: active.state.generation)))
        await active.settle()
        #expect(active.state.stage == .finished(fixture.job(2, .cancelled)))
    }

    @Test("Absent credentials and remote endpoints cannot create a native training client")
    func authorization() throws {
        let remote = EngineEndpoint(base: try #require(URL(string: "https://example.com")), token: "fixture")
        #expect(LocalStudioClient(endpoint: remote, epoch: 0) == nil)
        for token in [nil, "", " ", "line\nbreak"] as [String?] {
            #expect(LocalStudioClient(endpoint: .loopback(port: 4000, token: token), epoch: 0) == nil)
        }
        let client = try #require(LocalStudioClient(endpoint: .loopback(port: 4000, token: "fixture"), epoch: 1))
        let fixture = try LocalStudioFixture()
        let request = try client.request(for: .events(fixture.job(5, .running)))
        #expect(request.url?.absoluteString == "http://127.0.0.1:4000/admin/api/studio/jobs/\(fixture.jobID)/events?after=5")
        #expect(request.value(forHTTPHeaderField: "Authorization") == "Bearer fixture")
    }

    @MainActor @Test("A different principal between review and dispatch prevents sending the request")
    func changedAccount() async throws {
        let fixture = try LocalStudioFixture()
        let other = try #require(LocalStudioClient(endpoint: .loopback(port: 4000, token: "other"), epoch: 1))
        let store = Store(fixture.prepared(), reduce: LocalStudioState.reduce, handle: LocalStudioClient.handler { other })
        store.send(.intent(.start(generation: store.state.generation, id: fixture.id)))
        await store.settle()
        #expect(store.state.scope == nil && store.state.stage == .editing)
    }

    @Test("A mismatched event ID and an overlong frame fail before any state can be updated")
    func frames() throws {
        let value = try LocalStudioFixture().job(2, .running)
        let json = String(decoding: try JSONEncoder().encode(value), as: UTF8.self)
        #expect(throws: LocalStudioProblem.malformed) {
            var parser = LocalStudioFrames()
            for byte in "id: 3\ndata: \(json)\n\n".utf8 { _ = try parser.push(byte) }
        }
        #expect(throws: LocalStudioProblem.malformed) {
            var parser = LocalStudioFrames()
            for _ in 0...LocalStudioClient.limit { _ = try parser.push(97) }
        }
    }
}

extension LocalStudioHTTPTests {
    private static func read(_ bytes: [UInt8]) throws -> [StudioJobSnapshot] {
        var parser = LocalStudioFrames()
        var snapshots: [StudioJobSnapshot] = []
        for byte in bytes {
            if let snapshot = try parser.push(byte) { snapshots.append(snapshot) }
        }
        return snapshots
    }

    @Test("Keepalives, multiline payloads and split line endings preserve the most recent event ID",
          arguments: ["\n", "\r\n", "\r"])
    func boundaries(ending: String) throws {
        let job = try LocalStudioFixture().job(2, .running)
        let json = String(decoding: try JSONEncoder().encode(job), as: UTF8.self)
        let lines = [
            ": keepalive", "", ": пульс", "", "data: ", "", "id: 1", "id:2", "event: snapshot",
            "data: {", "data: \(json.dropFirst())", "", ": keepalive", "", ""
        ]
        let stream = lines.joined(separator: ending)
        let result = try Self.read(Array(stream.utf8))
        #expect(result == [job])
    }

    @Test("Invalid UTF-8, missing IDs, non-decimal IDs, overflow and ID reuse fail with a malformed frame")
    func malformed() throws {
        let job = try LocalStudioFixture().job(2, .running)
        let json = String(decoding: try JSONEncoder().encode(job), as: UTF8.self)
        let data = "data: \(json)\n\n"
        for prefix in ["", "id\n", "id:\n", "id: +2\n", "id: -2\n", "id: 0\n", "id: 2x\n",
                       "id: 18446744073709551616\n", "id: 2\n\n", "id: 2\n" + data, "event: failure\nid: 2\n"] {
            #expect(throws: LocalStudioProblem.malformed) { _ = try Self.read(Array((prefix + data).utf8)) }
        }
        #expect(throws: LocalStudioProblem.malformed) { _ = try Self.read([58, 255, 10, 10]) }
        let incomplete = try Self.read(Array("id: 2\ndata: \(json)\n".utf8))
        #expect(incomplete.isEmpty)
    }

    @Test("Multiple lines share one frame limit and a blank line resets it")
    func boundedFrames() throws {
        let comment = ":" + String(repeating: " ", count: LocalStudioClient.limit - 3) + "\n"
        let pair = try Self.read(Array((comment + "\n" + comment + "\n").utf8))
        #expect(pair.isEmpty)
        #expect(throws: LocalStudioProblem.malformed) { _ = try Self.read(Array((comment + ":\n\n").utf8)) }
    }
}
