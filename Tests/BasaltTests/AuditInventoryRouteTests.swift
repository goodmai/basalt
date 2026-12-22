import BasaltCore
import Foundation
import HTTPTypes
import Hummingbird
import HummingbirdTesting
import NIOCore
import Testing
@testable import BasaltAppCore
@testable import BasaltServer

@Suite("Read-only Audit Center inventory #1676", .timeLimit(.minutes(1)))
struct AuditInventoryRouteTests {
    private let path = "/admin/api/audit/methods"
    private let root = FileManager.default.temporaryDirectory.appending(component: UUID().uuidString)
    private let master = UUID().uuidString
    private let virtual = UUID().uuidString
    private let telemetry = UUID().uuidString
    private var headers: HTTPFields { [.authorization: "Bearer " + master] }

    private func server(_ engine: MockInferenceEngine, configured: Bool = true) throws -> RESTServer {
        var config = try ServerConfig(
            modelPath: "local", apiKey: configured ? master : nil,
            access: .init(virtualKeys: configured ? [VirtualKey(key: virtual, id: "guest")] : [])
        )
        config.telemetryKey = configured ? telemetry : nil
        let host = ModelOrchestratorActor(engine: engine, telemetry: TelemetryTracker())
        var result = RESTServer(orchestrator: host, config: config)
        result.simpleRoot = root
        result.webAdminState = WebAdminStateActor(studioRoot: root)
        return result
    }

    @Test("An open loopback server and forged internal headers cannot grant access", arguments: [false, true])
    func credentials(_ configured: Bool) async throws {
        let server = try server(MockInferenceEngine(), configured: configured)
        try await Application(router: server.makeRouter()).test(.router) { client in
            for key in ["", UUID().uuidString, virtual, telemetry] {
                var fields = HTTPFields()
                fields[APIKeyAuthenticator<BasicRequestContext>.rateKeyHeader] = "master"
                if !key.isEmpty { fields[.authorization] = "Bearer " + key }
                let restricted = configured && (key == virtual || key == telemetry)
                try await client.execute(uri: path, method: .get, headers: fields) { response in
                    #expect(response.status == (restricted ? .forbidden : .unauthorized))
                    #expect(response.headers[.cacheControl] == "no-store")
                    #expect(!String(buffer: response.body).contains("reportInputKeySets"))
                }
            }
        }
    }

    @Test("Native and same-origin clients receive exactly the same inventory without a loaded model")
    func inventory() async throws {
        let engine = MockInferenceEngine()
        let server = try server(engine)
        let expected = try WebAdminController.encodedJSON(AuditCapabilityInventory.current)
        var browser = headers
        browser[.origin] = "http://127.0.0.1:8080"
        browser[try #require(HTTPField.Name("Sec-Fetch-Site"))] = "same-origin"
        let identities = [headers, browser]
        try await Application(router: server.makeRouter()).test(.router) { client in
            for fields in identities {
                try await client.execute(uri: path, method: .get, headers: fields) { response in
                    try #require(response.status == .ok)
                    #expect(response.headers[.cacheControl] == "no-store")
                    #expect(response.headers[.contentType] == "application/json; charset=utf-8")
                    let data = Data(buffer: response.body)
                    #expect(data == expected)
                    #expect(data.count == WebAdminAssets.auditCatalogReference.length)
                    #expect(CanonicalManifestDigest.sha256Hex(of: data) == WebAdminAssets.auditCatalogReference.digest)
                    #expect(AuditInventoryClient.decode(data) == .success(.current))
                    let value = try JSONDecoder().decode(AuditCapabilityInventory.self, from: data)
                    #expect(value == .current)
                    #expect(value.conformanceStatus == "report-only")
                    #expect(!value.allowsNetwork && !value.allowsFileWrites)
                    #expect(!String(buffer: response.body).contains(#""passed""#))
                }
            }
        }
        #expect(await engine.loadCount == 0)
        #expect(await engine.lastRequest == nil)
        #expect(await engine.persistCount == 0)
        #expect(await server.webAdminState.recentBenchmarks().isEmpty)
        #expect(!FileManager.default.fileExists(atPath: root.path))
    }

    @Test("No input, execution or alternate browser origin can turn a read into an action")
    func boundaries() async throws {
        let engine = MockInferenceEngine()
        let server = try server(engine)
        var foreign = headers
        foreign[.origin] = "https://outside.invalid"
        var sibling = headers
        sibling[try #require(HTTPField.Name("Sec-Fetch-Site"))] = "same-site"
        let denied = [foreign, sibling]
        let json: HTTPFields = [.authorization: "Bearer " + master, .contentType: "application/json"]
        try await Application(router: server.makeRouter()).test(.router) { client in
            for fields in denied {
                try await client.execute(uri: path, method: .get, headers: fields) {
                    #expect($0.status == .forbidden)
                    #expect($0.headers[.cacheControl] == "no-store")
                }
            }
            try await client.execute(uri: path + "?action=run", method: .get, headers: headers) {
                #expect($0.status == .badRequest)
            }
            try await client.execute(uri: path, method: .get, headers: json, body: ByteBuffer(string: "{}")) {
                #expect($0.status == .badRequest)
            }
            try await client.execute(uri: path, method: .post, headers: json, body: ByteBuffer(string: "{}")) {
                #expect($0.status == .notFound || $0.status.code == 405)
                #expect($0.headers[.cacheControl] == "no-store")
            }
        }
        #expect(await engine.loadCount == 0)
        #expect(await engine.lastRequest == nil)
    }
}
