import ArgumentParser
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltServer
import Foundation
import HTTPTypes
import Hummingbird
import HummingbirdTesting
import NIOCore
import Testing

private struct StubPostizStatusTransport: PostizHTTPTransport {
    func send(_ request: PostizHTTPRequest, pinnedBaseURL: URL, apiKey: String) async throws -> PostizHTTPResponse {
        PostizHTTPResponse(statusCode: 200, body: Data("[]".utf8))
    }
}

@Suite("Postiz self-hosted base URL configuration (#1687)")
struct PostizBaseURLConfigTests {
    @Test("BasaltEnvironment reads BASALT_POSTIZ_BASE_URL, marks it non-secret, and ignores blank values")
    func environmentReadsAndTrimsPostizBaseURL() {
        let configured = BasaltEnvironment(["BASALT_POSTIZ_BASE_URL": "  http://127.0.0.1:18999/public/v1  "])
        #expect(configured.postizBaseURL == "http://127.0.0.1:18999/public/v1")
        #expect(BasaltEnvironmentKey.postizBaseURL.isSecret == false)
        #expect(configured.redactedSummary()["BASALT_POSTIZ_BASE_URL"] == "http://127.0.0.1:18999/public/v1")

        let blank = BasaltEnvironment(["BASALT_POSTIZ_BASE_URL": "   \n\t  "])
        #expect(blank.postizBaseURL == nil)
        #expect(BasaltEnvironment([:]).postizBaseURL == nil)
    }

    @Test("MCPOptions prefers --postiz-base-url over BASALT_POSTIZ_BASE_URL and rejects SSRF URLs in validate")
    func mcpOptionsPrecedenceAndValidation() throws {
        let env = BasaltEnvironment(["BASALT_POSTIZ_BASE_URL": "https://env.postiz.example/public/v1"])
        let fromFlag = try MCPOptions.parse(["--postiz-base-url", "http://127.0.0.1:18999/public/v1"])
        #expect(fromFlag.resolvedPostizBaseURL(environment: env) == "http://127.0.0.1:18999/public/v1")

        let fromEnv = try MCPOptions.parse([])
        #expect(fromEnv.resolvedPostizBaseURL(environment: env) == "https://env.postiz.example/public/v1")
        #expect(fromEnv.resolvedPostizBaseURL(environment: BasaltEnvironment([:])) == nil)

        for rejected in ["http://169.254.169.254/latest/meta-data", "http://example.com/public/v1", "   "] {
            var direct = MCPOptions()
            direct.postizBaseURL = rejected
            #expect(throws: ValidationError.self) {
                try direct.validate()
            }
            let err = #expect(throws: (any Error).self) {
                _ = try MCPOptions.parse(["--postiz-base-url", rejected])
            }
            if let err {
                #expect(MCPOptions.message(for: err).contains("--postiz-base-url"))
            }
        }
    }

    @Test("PostizConfiguration accepts loopback HTTP and rejects SSRF endpoints")
    func configurationAcceptsLoopbackAndRejectsSSRF() throws {
        let ledgerURL = FileManager.default.temporaryDirectory
            .appending(path: "postiz-baseurl-\(UUID().uuidString)")
            .appending(path: "ledger.jsonl")
        let loopback = try PostizConfiguration(
            pinnedBaseURLString: "http://127.0.0.1:18999/public/v1",
            ledgerURL: ledgerURL
        )
        #expect(loopback.pinnedBaseURL.absoluteString == "http://127.0.0.1:18999/public/v1")
        #expect(PostizEndpointPolicy.redactedHostDisplay(loopback.pinnedBaseURL) == "http://127.0.0.1:18999")

        for rejected in ["http://169.254.169.254", "http://example.com"] {
            #expect(throws: PostizError.self) {
                _ = try PostizConfiguration(pinnedBaseURLString: rejected, ledgerURL: ledgerURL)
            }
        }
    }

    @Test("PostizController status returns the configured loopback redactedHost")
    func controllerStatusReturnsLoopbackRedactedHost() async throws {
        let masterKey = "bsk_master_postiz_baseurl_test"
        let ledgerURL = FileManager.default.temporaryDirectory
            .appending(path: "postiz-status-\(UUID().uuidString)")
            .appending(path: "ledger.jsonl")
        let config = try PostizConfiguration(
            pinnedBaseURLString: "http://127.0.0.1:18999/public/v1",
            ledgerURL: ledgerURL
        )
        let actor = PostizClientActor(
            configuration: config,
            transport: StubPostizStatusTransport(),
            secretProvider: PostizEnvironmentSecretProvider(environment: ["POSTIZ_API_KEY": "pz_test_key"])
        )
        let router = Router()
        router.add(middleware: RequestGuardMiddleware(bindHost: "127.0.0.1", bindPort: 8080, allowedOrigins: ["http://127.0.0.1:8080"]))
        router.add(middleware: APIKeyAuthenticator(apiKey: masterKey))
        PostizController(
            client: actor,
            masterKey: masterKey,
            serverSessionID: "sess-baseurl",
            allowedOrigins: ["http://127.0.0.1:8080"],
            isPrincipalActive: { _ in true }
        ).add(to: router.group("/api/v1"))

        try await Application(router: router).test(.router) { client in
            try await client.execute(
                uri: "/api/v1/publish/postiz/status",
                method: .get,
                headers: [.authorization: "Bearer \(masterKey)"]
            ) { response in
                #expect(response.status == .ok)
                let decoded = try JSONDecoder().decode(PostizStatusResponse.self, from: Data(buffer: response.body))
                #expect(decoded.configured == true)
                #expect(decoded.reachable == true)
                #expect(decoded.compatible == true)
                #expect(decoded.redactedHost == "http://127.0.0.1:18999")
            }
        }
    }
}
