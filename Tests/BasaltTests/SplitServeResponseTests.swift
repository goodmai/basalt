import Foundation
import Hummingbird
import HummingbirdTesting
import Testing
@testable import BasaltCore
@testable import BasaltServer

@Suite("SplitServe response serialization (#1645)")
struct SplitServeResponseTests {
    private let fingerprint = SessionHandoverFingerprint(
        modelSampleDigests: ["sample"], engineVersion: "1", kvScheme: "dense", maxContext: 32, ropeSignature: "standard"
    )

    private func envelope(created: Double) -> SessionHandoverEnvelope {
        SessionHandoverEnvelope(
            sessionId: "private-name", fingerprint: fingerprint, promptTokenCount: 3,
            nextTokenId: 7, statePayload: Data("private-state".utf8), createdAtEpoch: created
        )
    }

    private func router(for split: SplitServeRouter) -> Router<BasicRequestContext> {
        let router = Router(context: BasicRequestContext.self)
        let identity = fingerprint
        ClusterWorkerController.addSplitServeRoutes(to: router.group("/cluster"), router: split) { identity }
        return router
    }

    @Test func rejectsUnencodableHandoverWithoutDisclosingState() async throws {
        let split = SplitServeRouter(config: SplitServeConfig(enabled: true))
        try await split.saveHandover(envelope(created: .nan), expectedFingerprint: fingerprint)
        let routes = router(for: split)
        routes.get("/invalid-metrics") { _, _ in
            var value = SplitServeMetrics()
            value.saveSeconds = .infinity
            return ClusterWorkerController.jsonResponse(.ok, value)
        }
        try await Application(router: routes).test(.router) { client in
            let body = ByteBuffer(string: #"{"session_id":"private-name"}"#)
            try await client.execute(uri: "/cluster/restore-decode", method: .post, body: body) { response in
                #expect(response.status == .internalServerError)
                #expect(response.headers[.contentType] == "application/json")
                let parsed = try JSONDecoder().decode([String: String].self, from: Data(buffer: response.body))
                #expect(parsed == ["error": "Could not encode response"])
            }
            try await client.execute(uri: "/invalid-metrics", method: .get) { response in
                #expect(response.status == .internalServerError)
                let parsed = try JSONDecoder().decode([String: String].self, from: Data(buffer: response.body))
                #expect(parsed == ["error": "Could not encode response"])
            }
        }
    }

    @Test func successMetricsAndFallbackRemainJSON() async throws {
        let split = SplitServeRouter(config: SplitServeConfig(enabled: true))
        let original = envelope(created: 42)
        let data = try JSONEncoder().encode(original)
        try await Application(router: router(for: split)).test(.router) { client in
            try await client.execute(uri: "/cluster/prefill-save", method: .post, body: ByteBuffer(bytes: data)) { response in
                #expect(response.status == .ok)
                let saved = try JSONDecoder().decode([String: String].self, from: Data(buffer: response.body))
                #expect(saved == ["status": "saved", "session_id": original.sessionId])
            }
            let request = ByteBuffer(string: #"{"session_id":"private-name"}"#)
            try await client.execute(uri: "/cluster/restore-decode", method: .post, body: request) { response in
                #expect(response.status == .ok)
                #expect(response.headers[.contentType] == "application/json")
                let result = try JSONDecoder().decode(SessionHandoverEnvelope.self, from: Data(buffer: response.body))
                #expect(result == original)
            }
            try await client.execute(uri: "/cluster/restore-decode", method: .post, body: request) { response in
                #expect(response.status == .ok)
                let fallback = try JSONDecoder().decode([String: String].self, from: Data(buffer: response.body))
                #expect(fallback == ["status": "fallback", "session_id": original.sessionId])
            }
            try await client.execute(uri: "/cluster/split-serve/metrics", method: .get) { response in
                #expect(response.status == .ok)
                let value = try JSONDecoder().decode(SplitServeMetrics.self, from: Data(buffer: response.body))
                #expect(value.handovers == 1)
                #expect(value.fallbacks == 1)
            }
            try await client.execute(uri: "/cluster/restore-decode", method: .post, body: ByteBuffer(string: "{}")) {
                #expect($0.status == .badRequest)
            }
        }
    }
}
