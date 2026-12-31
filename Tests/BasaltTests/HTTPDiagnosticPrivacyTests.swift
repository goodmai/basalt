import Foundation
import Testing
@testable import BasaltAppCore
@testable import BasaltBench
@testable import BasaltCore
@testable import BasaltHarness
@testable import BasaltInference

@Suite("HTTP diagnostic privacy")
struct HTTPDiagnosticPrivacyTests {
    private static let privateRoute = "/v1/opaque-route"
    private static let privateBody = Data("opaque-body".utf8)

    @Test(arguments: ["GET", "POST"])
    func benchmarkFailures(_ method: String) async throws {
        let endpoint = BenchmarkEndpoint.mock { request in
            #expect(request.method == method)
            return BenchmarkHTTPResponse(statusCode: 403, body: Self.privateBody)
        }
        do {
            if method == "POST" {
                _ = try await endpoint.postJSON(Self.privateRoute, payload: ["test": 1])
            } else {
                _ = try await endpoint.getJSON(Self.privateRoute)
            }
            Issue.record("Expected a failed HTTP request")
        } catch let error as BenchmarkError {
            #expect(error.description.contains("403"))
            #expect(!String(reflecting: error).contains("opaque-"))
            guard case .httpFailure(_, let path, let body) = error else {
                Issue.record("Expected an HTTP failure")
                return
            }
            #expect(!path.contains("opaque-"))
            #expect(body.isEmpty)
        }
    }

    @Test func publicErrorRendering() {
        let error = BenchmarkError.httpFailure(status: 500, path: Self.privateRoute, body: "opaque-body")
        #expect(error.description.contains("500"))
        #expect(!error.description.contains("opaque-"))
    }

    @Test(arguments: [401, 403, 422, 429, 502])
    func vikadoStatus(_ status: Int) throws {
        let url = try #require(URL(string: "https://example.test"))
        let response = try #require(HTTPURLResponse(url: url, statusCode: status, httpVersion: nil, headerFields: nil))
        let failure = try #require(throws: VikadoAppError.self) {
            try VikadoRESTClient.validateHTTP(response, data: Self.privateBody)
        }
        #expect(!failure.localizedDescription.contains("opaque-"))
        #expect(!String(reflecting: failure).contains("opaque-"))
    }

    @Test func preservesFixedVikadoCategories() throws {
        let url = try #require(URL(string: "https://example.test"))
        let response = try #require(HTTPURLResponse(url: url, statusCode: 422, httpVersion: nil, headerFields: nil))
        #expect(throws: VikadoAppError.schemaDrift("HTTP 422")) {
            try VikadoRESTClient.validateHTTP(response, data: Data("schemaDrift opaque-body".utf8))
        }
        #expect(throws: VikadoAppError.integrityMismatch("HTTP 422")) {
            try VikadoRESTClient.validateHTTP(response, data: Data("integrityMismatch opaque-body".utf8))
        }
    }

    @Test func remoteHarness() async throws {
        let host = StubURLProtocol.host { _, _ in (403, [:], Self.privateBody) }
        defer { StubURLProtocol.setHandler(for: host, nil) }
        let url = try #require(URL(string: "https://\(host)\(Self.privateRoute)"))
        let engine = RemoteRESTInferenceEngine(endpoint: url, modelName: "test", sessionConfiguration: StubURLProtocol.configuration)
        let readiness = try await #require(throws: BasaltError.self) { try await engine.load(modelPath: "test") }
        #expect(!readiness.localizedDescription.contains("opaque-"))
        let failure = try await #require(throws: BasaltError.self) {
            try await engine.generate(request: GenerationRequest(prompt: "probe", maxTokens: 1))
        }
        #expect(failure.localizedDescription.contains("403"))
        #expect(!failure.localizedDescription.contains("opaque-"))
    }

    @Test(arguments: [403, 429, 502])
    func frontierDiagnostics(_ status: Int) async throws {
        let host = StubURLProtocol.host { _, _ in
            (status, ["X-RateLimit-Remaining": "opaque-value", "X-RateLimit-Reset": "300"], Self.privateBody)
        }
        defer { StubURLProtocol.setHandler(for: host, nil) }
        let url = try #require(URL(string: "https://\(host)"))
        let session = URLSession(configuration: StubURLProtocol.configuration)
        defer { session.finishTasksAndInvalidate() }
        let transport = GitHubFrontierMathTransport(apiBaseURL: url, rawBaseURL: url, token: "", session: session)
        let entry = try #require(FrontierMathRepoCatalog.all.first)
        let snapshot = await transport.fetchSnapshot(for: entry)
        let error = try #require(snapshot.fetchError)
        #expect(error.contains("HTTP \(status)"))
        #expect(!error.contains("opaque-"))
        if status != 502 {
            #expect(error.contains("remaining=?"))
            #expect(error.contains("reset=300"))
        }
    }

    @Test func teacher() async throws {
        let host = StubURLProtocol.host { _, _ in (403, [:], Self.privateBody) }
        defer { StubURLProtocol.setHandler(for: host, nil) }
        let session = URLSession(configuration: StubURLProtocol.configuration)
        defer { session.finishTasksAndInvalidate() }
        let client = try TeacherClient("https://\(host)\(Self.privateRoute)", model: "test", environment: [:], session: session)
        let failure = try await #require(throws: BasaltError.self) {
            try await client.complete("probe", maxTokens: 1, temperature: 0)
        }
        #expect(failure.localizedDescription.contains("403"))
        #expect(!failure.localizedDescription.contains("opaque-"))
    }
}
