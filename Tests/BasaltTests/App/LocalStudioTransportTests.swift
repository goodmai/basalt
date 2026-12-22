import BasaltCore
import Foundation
import Hummingbird
import HummingbirdTesting
import Testing
@testable import BasaltAppCore
@testable import BasaltServer

@Suite("Native Studio fails closed at the HTTP and SSE boundaries", .timeLimit(.minutes(1)))
struct LocalStudioTransportTests {
    private static func serve(
        _ router: Router<BasicRequestContext>, _ test: @Sendable (LocalStudioClient) async throws -> Void
    ) async throws {
        try await Application(router: router, server: BasaltHTTPServer.http1()).test(.live) { live in
            let port = try #require(live.port)
            let base = try #require(URL(string: "http://localhost:\(port)"))
            let endpoint = EngineEndpoint(base: base, token: "fixture")
            let session = URLSession.isolated
            defer { session.invalidateAndCancel() }
            let client = try #require(LocalStudioClient(endpoint: endpoint, epoch: 2, session: session))
            try await test(client)
        }
    }

    @MainActor private static func submit(_ fixture: LocalStudioFixture, _ client: LocalStudioClient) async -> LocalStudioState {
        let handle = LocalStudioClient.handler { client }
        let store = Store(fixture.prepared(scope: client.scope), reduce: LocalStudioState.reduce, handle: handle)
        store.send(.intent(.start(generation: store.state.generation, id: fixture.id)))
        await store.settle()
        return store.state
    }

    @Test("The bearer token and training body never follow redirects", arguments: [302, 307])
    func redirect(code: Int) async throws {
        let fixture = try LocalStudioFixture()
        let router = Router()
        router.post("/admin/api/studio/jobs") { _, _ in
            Response(status: .init(code: code), headers: [.location: "/forbidden"])
        }
        router.get("/forbidden") { _, _ in
            Issue.record("The client followed a GET redirect")
            return Response(status: .forbidden)
        }
        router.post("/forbidden") { _, _ in
            Issue.record("The client replayed a POST redirect")
            return Response(status: .forbidden)
        }
        try await Self.serve(router) { client in
            let state = await Self.submit(fixture, client)
            #expect(state.problem == .unavailable && state.stage == .uncertain(fixture.start))
        }
    }

    @Test("The session cap is definitive even with an empty body and a Retry-After header")
    func cap() async throws {
        let fixture = try LocalStudioFixture()
        let router = Router()
        router.post("/admin/api/studio/jobs") { _, _ in
            Response(status: .tooManyRequests, headers: [.retryAfter: "1"])
        }
        try await Self.serve(router) { client in
            let state = await Self.submit(fixture, client)
            #expect(state.stage == .exhausted && state.problem == .exhausted)
        }
    }

    @Test("A valid JSON response at the byte limit is accepted and a single extra byte is rejected",
          arguments: [0, 1])
    func boundedJSON(extra: Int) async throws {
        let fixture = try LocalStudioFixture()
        let json = String(decoding: try JSONEncoder().encode(fixture.job(3, .succeeded)), as: UTF8.self)
        let padding = LocalStudioClient.limit - json.utf8.count + extra
        let payload = json + String(repeating: " ", count: padding)
        let router = Router()
        router.post("/admin/api/studio/jobs") { _, _ in
            WebAdminController.textResponse(payload, contentType: "application/json", cacheControl: "no-store")
        }
        try await Self.serve(router) { client in
            let state = await Self.submit(fixture, client)
            if extra == 0 {
                #expect(state.stage == .finished(fixture.job(3, .succeeded)))
            } else {
                #expect(state.problem == .malformed && state.stage == .uncertain(fixture.start))
            }
        }
    }

    @Test("An invalid or foreign SSE frame cannot be skipped in favor of a later success",
          arguments: ["foreign", "replay", "invalid", "syntax", "mime"])
    func badStream(scenario: String) async throws {
        let fixture = try LocalStudioFixture()
        let initial = fixture.job(1, .queued)
        let router = Router()
        router.post("/admin/api/studio/jobs") { _, _ in
            try WebAdminController.jsonResponse(.accepted, initial, cacheControl: "no-store")
        }
        let bad: StudioJobSnapshot = switch scenario {
        case "foreign": fixture.job(2, .running, jobID: fixture.start.requestID)
        case "replay": initial
        case "invalid": fixture.job(2, .succeeded)
        default: fixture.job(2, .running)
        }
        let json = String(decoding: try JSONEncoder().encode(bad), as: UTF8.self)
        let terminal = String(decoding: try JSONEncoder().encode(fixture.job(3, .succeeded)), as: UTF8.self)
        let payload = scenario == "syntax" ? "{" : json
        let first = "id: \(bad.sequence)\ndata: \(payload)\n\n"
        router.get("/admin/api/studio/jobs/\(fixture.jobID)/events") { _, _ in
            WebAdminController.textResponse(
                first + "id: 3\ndata: \(terminal)\n\n",
                contentType: scenario == "mime" ? "application/json" : "text/event-stream", cacheControl: "no-store"
            )
        }
        try await Self.serve(router) { client in
            let state = await Self.submit(fixture, client)
            #expect(state.problem == .malformed && state.stage == .offline(initial))
        }
    }

    @Test("Rate limits, conflicts, authentication, missing resources and transport errors remain distinguishable")
    func status() throws {
        let endpoint = EngineEndpoint.loopback(port: 4000, token: "fixture")
        let fixture = try LocalStudioFixture()
        let client = try #require(LocalStudioClient(endpoint: endpoint, epoch: 2))
        let request = try client.request(for: .start(fixture.start))
        let url = try #require(request.url)
        let codes: [(LocalStudioProblem, [Int])] = [
            (.invalid, [400, 413, 422]), (.access, [401, 403]), (.missing, [404, 410]),
            (.conflict, [409]), (.exhausted, [429]), (.unavailable, [302, 307, 500, 503])
        ]
        for (problem, statuses) in codes {
            for status in statuses {
                let http = try #require(HTTPURLResponse(url: url, statusCode: status, httpVersion: nil, headerFields: nil))
                #expect(throws: problem) { try LocalStudioClient.check(http, for: request) }
            }
        }
        let wrong = try #require(HTTPURLResponse(
            url: url, statusCode: 202, httpVersion: nil, headerFields: ["Content-Type": "text/plain"]
        ))
        #expect(throws: LocalStudioProblem.malformed) { try LocalStudioClient.check(wrong, for: request) }
        let different = try #require(HTTPURLResponse(
            url: endpoint.base, statusCode: 200, httpVersion: nil, headerFields: ["Content-Type": "application/json"]
        ))
        #expect(throws: LocalStudioProblem.malformed) { try LocalStudioClient.check(different, for: request) }
    }

    @Test("A slow inspection, admission, cancellation or event stream does not inherit the 30-second default")
    func timeout() throws {
        let fixture = try LocalStudioFixture()
        let endpoint = EngineEndpoint.loopback(port: 4000, token: "fixture")
        let client = try #require(LocalStudioClient(endpoint: endpoint, epoch: 1))
        let job = fixture.job(2, .running)
        let requests: [(LocalStudioCommand, TimeInterval)] = [
            (.inspect(fixture.start.recipe), 300), (.start(fixture.start), 300), (.stop(job), 120),
            (.events(job), 7 * 24 * 3600), (.validate(fixture.start.recipe.corpus), 30), (.status(job), 30)
        ]
        for (command, seconds) in requests {
            let request = try client.request(for: command)
            #expect(request.timeoutInterval == seconds)
        }
    }
}
