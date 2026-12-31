import Foundation
import HTTPTypes
import Hummingbird
import HummingbirdTesting
import MLX
import MLXLMCommon
import NIOCore
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

private struct ServeAldersonStubTokenizer: MLXLMCommon.Tokenizer, Sendable {
    let vocabSize: Int = 256

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        let ids = Array(text.utf8.prefix(64)).map { Int($0) % (vocabSize - 4) + 1 }
        return ids.isEmpty ? [1] : ids
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        tokenIds.map(String.init).joined(separator: " ")
    }

    func convertTokenToId(_ token: String) -> Int? { nil }
    func convertIdToToken(_ id: Int) -> String? { "\(id)" }
    var bosToken: String? { nil }
    var eosToken: String? { nil }
    var unknownToken: String? { nil }

    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        [1, 2, 3]
    }
}

private struct ServeAldersonStubTokenizerLoader: TokenizerLoader, Sendable {
    func load(from directory: URL) async throws -> any MLXLMCommon.Tokenizer {
        let tokFile = directory.appending(component: "tokenizer.json")
        guard FileManager.default.fileExists(atPath: tokFile.path) else {
            throw BasaltError.modelConfigurationInvalid(path: tokFile.path, reason: "missing tokenizer.json")
        }
        return ServeAldersonStubTokenizer()
    }
}

private func writeServeAldersonFixture(to directory: URL, includeTokenizer: Bool = true) throws {
    let model = try #require(try TinyModel.make(.alderson) as? AldersonModel)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    var arrays: [String: MLXArray] = [:]
    for (key, arr) in model.parameters().flattened() {
        arrays[key] = arr
    }
    try MLX.save(arrays: arrays, url: directory.appending(component: "model.safetensors"))
    try JSONEncoder().encode(model.configuration).write(to: directory.appending(component: "config.json"))
    if includeTokenizer {
        try Data("{}".utf8).write(to: directory.appending(component: "tokenizer.json"))
    }
}

private func makeAuthenticatedServeAldersonApp(
    under root: URL,
    apiKey: String
) async throws -> Application<RouterResponder<BasicRequestContext>> {
    let modelDir = root.appending(component: "alderson")
    try writeServeAldersonFixture(to: modelDir, includeTokenizer: true)
    let control = try await ServeCommand.loadAldersonGuardrailControl(
        directory: modelDir,
        tokenizerLoader: ServeAldersonStubTokenizerLoader()
    )
    let config = try ServerConfig(modelPath: "org/mock", apiKey: apiKey)
    let orchestrator = ModelOrchestratorActor(engine: MockInferenceEngine())
    var launch = ServerLaunch(config: config, startREST: true, mcpServer: nil)
    launch.aldersonGuardrail = control
    return Application(router: ServeCommand.makeRESTServer(launch, orchestrator: orchestrator).makeRouter())
}

@Suite("ServeCommand --alderson-model production wiring and API-key protection (#1859)", .serialized)
struct W55AldersonServeWiringTests {
    @Test("ServeCommand parses and validates --alderson-model")
    func cliParsesAndValidatesAldersonModelFlag() throws {
        let parsed = try #require(
            try BasaltCLI.parseAsRoot(["serve", "--alderson-model", "/tmp/alderson-v3"]) as? ServeCommand
        )
        #expect(parsed.wave9.alderson.model == "/tmp/alderson-v3")

        #expect(throws: (any Error).self) {
            _ = try BasaltCLI.parseAsRoot(["serve", "--alderson-model", "   "])
        }
    }

    @Test("ServeCommand.makeRESTServer enforces API key auth and serves persistent stateful scoring")
    func productionMakeRESTServerAuthAndPersistentEntityState() async throws {
        let root = FileManager.default.temporaryDirectory
            .appending(path: "alderson-serve-wiring-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let app = try await makeAuthenticatedServeAldersonApp(under: root, apiKey: "serve-secret-key")
        let unauthHeaders: HTTPFields = [.contentType: "application/json"]
        let authHeaders: HTTPFields = [
            .contentType: "application/json",
            .authorization: "Bearer serve-secret-key",
        ]

        try await app.test(.router) { client in
            try await client.execute(
                uri: GuardrailsController.scorePath, method: .post, headers: unauthHeaders,
                body: ByteBuffer(string: #"{"text":"GET /health HTTP/1.1","entity_id":"ent-1","timestamp":10.0}"#)
            ) { res in #expect(res.status == .unauthorized) }
            let firstEntityLogit: Float = try await client.execute(
                uri: GuardrailsController.scorePath, method: .post, headers: authHeaders,
                body: ByteBuffer(string: #"{"text":"GET /health HTTP/1.1","entity_id":"ent-1","timestamp":10.0}"#)
            ) { res in
                #expect(res.status == .ok)
                let decoded = try JSONDecoder().decode(AldersonScoreResult.self, from: Data(res.body.readableBytesView))
                #expect(decoded.entityId == "ent-1" && decoded.entityLogit.isFinite)
                return decoded.entityLogit
            }
            let secondEntityLogit: Float = try await client.execute(
                uri: GuardrailsController.scorePath, method: .post, headers: authHeaders,
                body: ByteBuffer(string: #"{"text":"GET /health HTTP/1.1","entity_id":"ent-1","timestamp":25.0}"#)
            ) { res in
                #expect(res.status == .ok)
                let decoded = try JSONDecoder().decode(AldersonScoreResult.self, from: Data(res.body.readableBytesView))
                #expect(decoded.entityId == "ent-1" && decoded.entityLogit.isFinite)
                return decoded.entityLogit
            }
            #expect(firstEntityLogit.isFinite && secondEntityLogit.isFinite && firstEntityLogit != secondEntityLogit)
            try await client.execute(
                uri: GuardrailsController.envoyExtAuthzPath, method: .post, headers: authHeaders,
                body: ByteBuffer(string: #"{"text":"POST /login HTTP/1.1","entity_id":"ent-2","timestamp":30.0}"#)
            ) { res in
                let decoded = try JSONDecoder().decode(AldersonEnvoyAuthzResponse.self, from: Data(res.body.readableBytesView))
                #expect(res.status == (decoded.decision.allowed ? .ok : .forbidden))
            }
        }
    }

    @Test("ServeCommand.makeRESTServer returns 503 when --alderson-model is not configured")
    func productionMakeRESTServerReturns503WhenUnconfigured() async throws {
        let config = try ServerConfig(modelPath: "org/mock", apiKey: "serve-secret-key")
        let orchestrator = ModelOrchestratorActor(engine: MockInferenceEngine())
        let launch = ServerLaunch(config: config, startREST: true, mcpServer: nil)
        let app = Application(router: ServeCommand.makeRESTServer(launch, orchestrator: orchestrator).makeRouter())
        let authHeaders: HTTPFields = [
            .contentType: "application/json",
            .authorization: "Bearer serve-secret-key",
        ]
        try await app.test(.router) { client in
            try await client.execute(
                uri: GuardrailsController.scorePath, method: .post, headers: authHeaders,
                body: ByteBuffer(string: #"{"text":"GET /health HTTP/1.1","entity_id":"ent-1","timestamp":10.0}"#)
            ) { res in
                #expect(res.status == .serviceUnavailable)
            }
        }
    }

    @Test("ServeCommand.loadAldersonGuardrailControl fails closed on missing path, missing tokenizer, or escaping symlink")
    func startupFailsClosedOnMissingPathOrTokenizer() async throws {
        let root = FileManager.default.temporaryDirectory
            .appending(path: "alderson-serve-fail-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }

        let missingDir = root.appending(component: "does-not-exist")
        await #expect(throws: BasaltError.self) {
            _ = try await ServeCommand.loadAldersonGuardrailControl(
                directory: missingDir,
                tokenizerLoader: ServeAldersonStubTokenizerLoader()
            )
        }

        let noTokDir = root.appending(component: "no-tokenizer")
        try writeServeAldersonFixture(to: noTokDir, includeTokenizer: false)
        await #expect(throws: BasaltError.self) {
            _ = try await ServeCommand.loadAldersonGuardrailControl(
                directory: noTokDir,
                tokenizerLoader: ServeAldersonStubTokenizerLoader()
            )
        }

        let outsideTok = root.appending(component: "outside-tokenizer.json")
        try Data("{}".utf8).write(to: outsideTok)
        let escapedDir = root.appending(component: "escaped-tokenizer")
        try writeServeAldersonFixture(to: escapedDir, includeTokenizer: false)
        try FileManager.default.createSymbolicLink(
            at: escapedDir.appending(component: "tokenizer.json"),
            withDestinationURL: outsideTok
        )
        await #expect(throws: BasaltError.self) {
            _ = try await ServeCommand.loadAldersonGuardrailControl(
                directory: escapedDir,
                tokenizerLoader: ServeAldersonStubTokenizerLoader()
            )
        }
    }
}
