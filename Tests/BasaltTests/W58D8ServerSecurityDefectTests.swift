import Darwin
import Foundation
import HTTPTypes
import Hummingbird
import HummingbirdTesting
import NIOCore
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltServer

@Suite("W58 D8 server and CLI security defect regressions")
struct W58D8ServerSecurityDefectTests {
    private static func makeTempDir(_ prefix: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("\(prefix)-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private static func makeCaleControl(fence: String) -> CaleCartridgesControl {
        let backbone = CaleBackboneSpec(
            modelID: "org/mock",
            residentBytes: 1_000_000,
            relativePath: "backbone.safetensors",
            sha256: String(repeating: "a", count: 64)
        )
        let epochs = CaleCartridgeEpochMetadata(
            generationID: 1,
            swapEpoch: 1,
            promptCacheEpoch: 1,
            kvCacheFenceKey: fence
        )
        let snapshot = CaleCartridgeListRESTResponse(
            backbone: backbone,
            cartridges: [],
            activeAlias: "math",
            defaultAlias: "math",
            epochs: epochs
        )
        return CaleCartridgesControl(
            list: { snapshot },
            swap: { _ async throws(BasaltError) in throw .modelNotLoaded },
            compose: { _ async throws(BasaltError) in throw .modelNotLoaded }
        )
    }

    private static func makePostizRecord() -> PostizReservationRecord {
        let scope = PostizReservationScope(
            pinnedBaseURL: "https://api.postiz.example/public/v1",
            principalID: "principal-1",
            serverSessionID: "session-1",
            canonicalPayloadSHA256: String(repeating: "b", count: 64),
            idempotencyKey: "idem-1",
            contentFingerprint: String(repeating: "c", count: 64)
        )
        return PostizReservationRecord(
            reservationID: "res-1",
            scope: scope,
            mode: .draft,
            receipts: [PostizIntegrationReceipt(integrationID: "int-1", status: .reserved)],
            createdAtMs: 1_700_000_000_000,
            updatedAtMs: 1_700_000_000_000
        )
    }

    @Test("OpenAIController preserves nil cacheKey under X-Cache-Store off, Cache-Control no-store, and X-Service-Request with active CALE fence")
    func caleCartridgeFenceRespectsCacheStoreOptOut() async throws {
        let engine = MockInferenceEngine()
        let orchestrator = ModelOrchestratorActor(engine: engine)
        try await orchestrator.loadModel(path: "org/mock")
        let config = try ServerConfig(modelPath: "org/mock")
        let server = RESTServer(orchestrator: orchestrator, config: config)
            .withCaleCartridges(Self.makeCaleControl(fence: "math:1"))
        let body = ByteBuffer(string: #"{"model":"org/mock","messages":[{"role":"user","content":"hello"}],"max_tokens":8}"#)
        let cacheStoreOff = try #require(HTTPField.Name("x-cache-store"))
        let serviceReq = try #require(HTTPField.Name("x-service-request"))

        try await Application(router: server.makeRouter()).test(.router) { client in
            var normalHeaders: HTTPFields = [.contentType: "application/json"]
            try await client.execute(uri: "/v1/chat/completions", method: .post, headers: normalHeaders, body: body) { response in
                #expect(response.status == .ok)
            }
            #expect(await engine.lastRequest?.cacheKey == "shared|cale:math:1")
            #expect(await engine.lastRequest?.requiredCaleFence == CaleRequestFence("math:1"))

            normalHeaders[cacheStoreOff] = "off"
            try await client.execute(uri: "/v1/chat/completions", method: .post, headers: normalHeaders, body: body) { response in
                #expect(response.status == .ok)
            }
            #expect(await engine.lastRequest?.cacheKey == nil)
            #expect(await engine.lastRequest?.requiredCaleFence == CaleRequestFence("math:1"))

            let noStoreHeaders: HTTPFields = [.contentType: "application/json", .cacheControl: "no-store"]
            try await client.execute(uri: "/v1/chat/completions", method: .post, headers: noStoreHeaders, body: body) { response in
                #expect(response.status == .ok)
            }
            #expect(await engine.lastRequest?.cacheKey == nil)

            var svcHeaders: HTTPFields = [.contentType: "application/json"]
            svcHeaders[serviceReq] = "true"
            try await client.execute(uri: "/v1/chat/completions", method: .post, headers: svcHeaders, body: body) { response in
                #expect(response.status == .ok)
            }
            #expect(await engine.lastRequest?.cacheKey == nil)
        }
    }

    @Test("APIKeyAuthenticator blocks virtual keys on VRAM, SimReady, Chess, and CutStorm routes and protects telemetry-only WebAdmin router")
    func authDeniesVirtualKeysOnAdminRoutesAndProtectsWebAdmin() async throws {
        let orchestrator = ModelOrchestratorActor(engine: MockInferenceEngine())
        let config = try ServerConfig(
            modelPath: "org/mock",
            apiKey: "master-secret",
            access: .init(virtualKeys: [VirtualKey(key: "vk-secret", id: "vk1")])
        )
        let app = Application(router: RESTServer(orchestrator: orchestrator, config: config).makeRouter())
        let vkHeaders: HTTPFields = [.authorization: "Bearer vk-secret", .contentType: "application/json"]
        let masterHeaders: HTTPFields = [.authorization: "Bearer master-secret", .contentType: "application/json"]
        let routes: [(HTTPRequest.Method, String)] = [
            (.post, "/v1/vram"),
            (.post, "/v1/memory/elastic"),
            (.post, "/v1/world/simready/inspect"),
            (.get, "/v1/solver/chess/engines"),
            (.post, "/v1/solver/chess/analyze"),
            (.post, "/v1/solver/chess/gauntlet"),
            (.get, "/api/v1/adapters/cutstorm/status"),
        ]

        try await app.test(.router) { client in
            for (method, uri) in routes {
                let body: ByteBuffer? = method == .post ? ByteBuffer(string: "{}") : nil
                try await client.execute(uri: uri, method: method, headers: vkHeaders, body: body) { response in
                    #expect(response.status == .forbidden)
                }
                try await client.execute(uri: uri, method: method, headers: masterHeaders, body: body) { response in
                    #expect(response.status != .unauthorized && response.status != .forbidden)
                }
            }
        }

        var telemetryConfig = try ServerConfig(modelPath: "org/mock")
        telemetryConfig.telemetryKey = "telemetry-only-secret"
        telemetryConfig.strictNonHealthAuth = true
        let webAdminRouter = RESTServer(orchestrator: orchestrator, config: telemetryConfig)
            .makeWebAdminRouter(state: WebAdminStateActor())
        try await Application(router: webAdminRouter).test(.router) { client in
            try await client.execute(uri: "/admin", method: .get) { response in
                #expect(response.status == .unauthorized)
            }
            let telHeaders: HTTPFields = [.authorization: "Bearer telemetry-only-secret"]
            try await client.execute(uri: "/admin", method: .get, headers: telHeaders) { response in
                #expect(response.status == .forbidden)
            }
        }
    }
}

extension W58D8ServerSecurityDefectTests {
    private static func verifyRedactedLogEdges(root: URL, logFile: URL, bearerToken: String) async throws {
        let server = LifecycleMCPServer(
            stateDirectory: root, logFileURL: logFile,
            configPath: root.appendingPathComponent("config.json").path, allowedRoots: [root]
        )
        let fullLogs = await server.invokeTool(name: "basalt_manage_logs", arguments: ["lines": 20])
        let fullText = fullLogs.payload["lines"] ?? ""
        let fullHasMarkers = fullText.contains("[REDACTED:bearer]") && fullText.contains("[REDACTED:private_key]")
        let fullLeaksSecret = fullText.contains(bearerToken) || fullText.contains("MIIFakeBody")
        #expect(!fullLogs.isError && fullHasMarkers && !fullLeaksSecret)

        let shortLogs = await server.invokeTool(name: "basalt_manage_logs", arguments: ["lines": 1])
        let shortText = shortLogs.payload["lines"] ?? ""
        let shortLeaksSecret = shortText.contains(bearerToken) || shortText.contains("MIIFakeBody") || shortText.contains("END PRIVATE")
        #expect(!shortLogs.isError && shortText == "[REDACTED:private_key]" && !shortLeaksSecret)

        let singleLineURL = root.appendingPathComponent("single-lf.log")
        try Data("ready ok\n".utf8).write(to: singleLineURL)
        let singleServer = LifecycleMCPServer(stateDirectory: root, logFileURL: singleLineURL, allowedRoots: [root])
        let singleLogs = await singleServer.invokeTool(name: "basalt_manage_logs", arguments: ["lines": 1])
        #expect(!singleLogs.isError && singleLogs.payload["lines"] == "ready ok")

        let crlfURL = root.appendingPathComponent("crlf.log")
        try Data("one\r\ntwo\r\n".utf8).write(to: crlfURL)
        let crlfServer = LifecycleMCPServer(stateDirectory: root, logFileURL: crlfURL, allowedRoots: [root])
        let crlfLogs = await crlfServer.invokeTool(name: "basalt_manage_logs", arguments: ["lines": 1])
        #expect(!crlfLogs.isError && crlfLogs.payload["lines"] == "two")

        let oversizedURL = root.appendingPathComponent("oversized.log")
        let hugePrefix = String(repeating: "a", count: 1_048_600)
        try Data("\(hugePrefix)\nMIIFakeBody\n".utf8).write(to: oversizedURL)
        let oversizedServer = LifecycleMCPServer(stateDirectory: root, logFileURL: oversizedURL, allowedRoots: [root])
        let oversizedLogs = await oversizedServer.invokeTool(name: "basalt_manage_logs", arguments: ["lines": 5])
        let oversizedLines = oversizedLogs.payload["lines"] ?? ""
        let oversizedErr = oversizedLogs.payload["error"] ?? ""
        let oversizedLeaked = oversizedLines.contains("MIIFakeBody") || oversizedLines.contains("aaaa")
        #expect(oversizedLogs.isError && oversizedLines.isEmpty && oversizedErr.contains("redaction limit") && !oversizedLeaked)

        let fifoURL = root.appendingPathComponent("log.fifo")
        try #require(Darwin.mkfifo(fifoURL.path, 0o600) == 0)
        let fifoServer = LifecycleMCPServer(stateDirectory: root, logFileURL: fifoURL, allowedRoots: [root])
        let fifoLogs = await fifoServer.invokeTool(name: "basalt_manage_logs", arguments: ["lines": 5])
        #expect(fifoLogs.payload["lines"] == "")
    }

    @Test("LifecycleMCPServer enforces allowed-root containment on remove and scan, redacts logs before suffixing, and rejects oversized logs and FIFOs")
    func lifecycleMCPServerContainmentAndRedactedLogs() async throws {
        let root = try Self.makeTempDir("w58-lifecycle-root")
        let outside = try Self.makeTempDir("w58-lifecycle-outside")
        defer {
            try? FileManager.default.removeItem(at: root)
            try? FileManager.default.removeItem(at: outside)
        }
        let allowedFile = root.appendingPathComponent("removable.txt")
        let outsideFile = outside.appendingPathComponent("secret.txt")
        let escapeLink = root.appendingPathComponent("escape.link")
        let logFile = root.appendingPathComponent("serve.log")
        try Data("inside".utf8).write(to: allowedFile)
        try Data("outside".utf8).write(to: outsideFile)
        try FileManager.default.createSymbolicLink(at: escapeLink, withDestinationURL: outsideFile)
        let pemHead = ["-----BEGIN", "PRIVATE", "KEY-----"].joined(separator: " ")
        let pemFoot = ["-----END", "PRIVATE", "KEY-----"].joined(separator: " ")
        let bearerToken = "Bearer " + String(repeating: "z", count: 24)
        try Data("line1 \(bearerToken)\n\(pemHead)\nMIIFakeBody\n\(pemFoot)\n".utf8).write(to: logFile)

        let server = LifecycleMCPServer(
            stateDirectory: root,
            logFileURL: logFile,
            configPath: root.appendingPathComponent("config.json").path,
            allowedRoots: [root]
        )

        let dryRun = await server.invokeTool(name: "basalt_manage_remove", arguments: ["path": outsideFile.path, "confirm": false])
        #expect(!dryRun.isError && dryRun.payload["dry_run"] == "true")

        let outsideRemove = await server.invokeTool(name: "basalt_manage_remove", arguments: ["path": outsideFile.path, "confirm": true])
        #expect(outsideRemove.isError && FileManager.default.fileExists(atPath: outsideFile.path))

        let linkRemove = await server.invokeTool(name: "basalt_manage_remove", arguments: ["path": escapeLink.path, "confirm": true])
        #expect(linkRemove.isError && FileManager.default.fileExists(atPath: outsideFile.path))

        let rootRemove = await server.invokeTool(name: "basalt_manage_remove", arguments: ["path": root.path, "confirm": true])
        #expect(rootRemove.isError && FileManager.default.fileExists(atPath: root.path))

        let outsideScan = await server.invokeTool(name: "basalt_manage_scan", arguments: ["path": outsideFile.path])
        #expect(outsideScan.isError)

        let insideRemove = await server.invokeTool(name: "basalt_manage_remove", arguments: ["path": allowedFile.path, "confirm": true])
        #expect(!insideRemove.isError && !FileManager.default.fileExists(atPath: allowedFile.path))

        try await Self.verifyRedactedLogEdges(root: root, logFile: logFile, bearerToken: bearerToken)
    }
}

extension W58D8ServerSecurityDefectTests {
    @Test("GraphQLExecutor rejects exponential mutation fragment DAG without hanging")
    func graphQLMutationFragmentDAGRejectedBounded() async {
        let orchestrator = ModelOrchestratorActor(engine: MockInferenceEngine())
        let readModel = ReadModelSource(orchestrator: orchestrator, defaultModelId: "mock")
        let executor = GraphQLExecutor(readModel: readModel, orchestrator: orchestrator)
        var parts = ["mutation { ...F0 }"]
        for i in 0 ..< 27 {
            parts.append("fragment F\(i) on Mutation { ...F\(i + 1) ...F\(i + 1) }")
        }
        parts.append("fragment F27 on Mutation { ...Missing }")
        let outcome = await executor.execute(query: parts.joined(separator: "\n"), allowMutations: true)
        #expect(outcome.statusCode == 400)
        #expect(outcome.errorMessages.contains(where: { $0.contains("selected fields exceed limit") }))

        let multiRoot = await executor.execute(query: "mutation { a: __typename b: __typename }", allowMutations: true)
        #expect(multiRoot.statusCode == 400)
        #expect(multiRoot.errorMessages.contains(where: { $0.contains("at most 1 root field") }))
    }

    @Test("RequestGuardMiddleware and CaleCartridgesController reject multi-header cross-site Sec-Fetch-Site and wrong-port loopback Origin")
    func requestGuardAndCaleOriginHardening() async throws {
        let guardMiddleware = RequestGuardMiddleware(bindHost: "127.0.0.1", bindPort: 8080)
        let secFetch = try #require(HTTPField.Name("Sec-Fetch-Site"))
        for path in ["/v1/audio/live/sessions", "/v1/vram", "/v1/memory/elastic", "/v1/cale/cartridges/swap", "/v1/solver/chess/analyze", "/v1/world/simready/inspect"] {
            #expect(RequestGuardMiddleware.isPrivilegedLocalPath(path))
            var headers = HTTPFields()
            headers.append(HTTPField(name: secFetch, value: "same-origin"))
            headers.append(HTTPField(name: secFetch, value: "  cross-site "))
            let head = HTTPRequest(method: .post, scheme: "http", authority: "127.0.0.1:8080", path: path, headerFields: headers)
            #expect(!guardMiddleware.allowsOrigin(Request(head: head, body: .init(buffer: .init()))))
        }

        let multipartRouter = Router(context: BasicRequestContext.self)
        multipartRouter.add(middleware: guardMiddleware)
        multipartRouter.post("/v1/audio/transcriptions") { _, _ in Response(status: .ok) }
        try await Application(router: multipartRouter).test(.router) { client in
            let headers: HTTPFields = [.contentType: "multipart/form-data; boundary=abc"]
            try await client.execute(uri: "/v1/audio/transcriptions/", method: .post, headers: headers, body: ByteBuffer(string: "--abc--")) { response in
                #expect(response.status == .ok)
            }
        }

        let caleRouter = Router(context: BasicRequestContext.self)
        CaleCartridgesController(control: nil, allowedOrigins: [], listener: RESTListenerPort(8080)).add(to: caleRouter.group("/v1"))
        try await Application(router: caleRouter).test(.router) { client in
            let body = ByteBuffer(string: #"{"alias":"math"}"#)
            let wrongPort: HTTPFields = [.origin: "http://localhost:3000"]
            try await client.execute(uri: "/v1/cale/cartridges/swap", method: .post, headers: wrongPort, body: body) { response in
                #expect(response.status == .unauthorized)
            }
            var crossSite: HTTPFields = [.origin: "http://localhost:8080"]
            crossSite[secFetch] = "cross-site"
            try await client.execute(uri: "/v1/cale/cartridges/swap", method: .post, headers: crossSite, body: body) { response in
                #expect(response.status == .unauthorized)
            }
            let samePort: HTTPFields = [.origin: "http://localhost:8080"]
            try await client.execute(uri: "/v1/cale/cartridges/swap", method: .post, headers: samePort, body: body) { response in
                #expect(response.status == .serviceUnavailable)
            }
        }
    }
}

extension W58D8ServerSecurityDefectTests {
    @Test("JSONNestingLimitMiddleware bodyLimit stays synchronized with Wave controllers and admits valid payloads")
    func jsonNestingMiddlewareBodyLimitSync() async throws {
        typealias Limit = JSONNestingLimitMiddleware<BasicRequestContext>
        #expect(Limit.bodyLimit(for: "/api/v1/adapters/vikado/jobs/render") == VikadoController.bodyLimit)
        #expect(Limit.bodyLimit(for: "/api/v1/adapters/cutstorm/projects") == CutStormController.bodyLimit)
        #expect(Limit.bodyLimit(for: QwenAudioDecisionAndAlignController.alignmentsPath) == QwenAudioDecisionAndAlignController.bodyLimit)
        #expect(Limit.bodyLimit(for: QwenAudioDecisionAndAlignController.decisionsPath) == QwenAudioDecisionAndAlignController.bodyLimit)
        #expect(Limit.bodyLimit(for: "/v1/memory/cap") == MemoryCapController.bodyLimit)
        #expect(Limit.bodyLimit(for: "/v1/vram") == MemoryCapController.bodyLimit)
        #expect(Limit.bodyLimit(for: "/v1/memory/elastic") == MemoryCapController.bodyLimit)
        #expect(Limit.bodyLimit(for: GuardrailsController.scorePath) == GuardrailsController.singleBodyLimit)
        #expect(Limit.bodyLimit(for: GuardrailsController.batchPath) == GuardrailsController.batchBodyLimit)
        #expect(Limit.bodyLimit(for: MicroJevController.classifyPath) == MicroJevController.bodyLimit)
        #expect(Limit.bodyLimit(for: CaleCartridgesController.swapPath) == CaleCartridgesController.bodyLimit)
        #expect(Limit.bodyLimit(for: CaleEpistemicController.fullPath) == CaleEpistemicController.bodyLimit)
        #expect(Limit.bodyLimit(for: Monograph10ComposeController.planPath) == Monograph10ComposeController.bodyLimit)
        #expect(Limit.bodyLimit(for: WorldAndCutsceneController.simReadyInspectPath) == WorldAndCutsceneController.bodyLimit)
        #expect(Limit.bodyLimit(for: SolverChessController.analyzePath) == SolverChessController.bodyLimit)
        #expect(Limit.bodyLimit(for: "/api/v1/publish/postiz/posts") == PostizController.jsonBodyLimit)
        #expect(Limit.bodyLimit(for: "/v1/tokenize") == TokenizeController.maxBodyBytes)
        #expect(Limit.bodyLimit(for: "/v1/audio/live/sessions") == QwenAudio4LiveController.bodyLimit)

        let router = Router(context: BasicRequestContext.self)
        router.add(middleware: JSONNestingLimitMiddleware())
        router.post("/v1/audio/alignments") { _, _ in Response(status: .ok) }
        router.post("/v1/guardrails/alderson/score") { _, _ in Response(status: .ok) }
        try await Application(router: router).test(.router) { client in
            let fiveMB = ByteBuffer(string: #"{"a":""# + String(repeating: "x", count: 5 * 1024 * 1024) + #""}"#)
            try await client.execute(uri: "/v1/audio/alignments", method: .post, body: fiveMB) { response in
                #expect(response.status == .ok)
            }
            let over256KB = ByteBuffer(string: #"{"a":""# + String(repeating: "x", count: 300 * 1024) + #""}"#)
            try await client.execute(uri: "/v1/guardrails/alderson/score", method: .post, body: over256KB) { response in
                #expect(response.status == .contentTooLarge)
            }
        }
    }

    @Test("FilePostizLedgerStore, MCPImages, and MCPServer.selfEditStart reject FIFOs and escaping symlinks without blocking")
    func regularFileAdmissionHardening() async throws {
        let root = try Self.makeTempDir("w58-io-root")
        let outside = try Self.makeTempDir("w58-io-outside")
        defer {
            try? FileManager.default.removeItem(at: root)
            try? FileManager.default.removeItem(at: outside)
        }

        let lockFifoLedger = root.appendingPathComponent("claim.jsonl")
        try #require(Darwin.mkfifo(lockFifoLedger.path + ".lock", 0o600) == 0)
        let claimStore = FilePostizLedgerStore(url: lockFifoLedger)
        #expect(throws: PostizError.self) {
            _ = try claimStore.atomicClaim(Self.makePostizRecord())
        }

        let appendFifoLedger = root.appendingPathComponent("append.jsonl")
        try #require(Darwin.mkfifo(appendFifoLedger.path, 0o600) == 0)
        let appendStore = FilePostizLedgerStore(url: appendFifoLedger)
        #expect(throws: PostizError.self) {
            try appendStore.append(Self.makePostizRecord())
        }

        let imageFifo = root.appendingPathComponent("trap.png")
        try #require(Darwin.mkfifo(imageFifo.path, 0o600) == 0)
        #expect(throws: BasaltError.self) {
            _ = try MCPImages.read(imageFifo.path, allowedIn: [root])
        }

        let outsideImg = outside.appendingPathComponent("secret.png")
        try Data([0x89, 0x50, 0x4E, 0x47]).write(to: outsideImg)
        let escapeImg = root.appendingPathComponent("escape.png")
        try FileManager.default.createSymbolicLink(at: escapeImg, withDestinationURL: outsideImg)
        do {
            _ = try MCPImages.read(escapeImg.path, allowedIn: [root])
            Issue.record("Expected escaping image symlink to fail containment")
        } catch {
            #expect(error.localizedDescription.contains("is not inside a directory given with serve --image-dir"))
        }

        let practiceURL = root.appendingPathComponent("practice.jsonl")
        try Data(#"{"id":"1","prompt":"1+1","expected_answer":"2"}"#.utf8).write(to: practiceURL)
        let adapterDir = root.appendingPathComponent("adapter-1", isDirectory: true)
        try FileManager.default.createDirectory(at: adapterDir, withIntermediateDirectories: true)
        let outsideProgram = outside.appendingPathComponent("edit.json")
        try JSONEncoder().encode(EditProgram(approval: .approved, ops: [])).write(to: outsideProgram)
        try FileManager.default.createSymbolicLink(
            at: adapterDir.appendingPathComponent("edit.json"),
            withDestinationURL: outsideProgram
        )
        let mcp = MCPServer(orchestrator: ModelOrchestratorActor(engine: MockInferenceEngine()))
            .withResearchTools(true)
            .withSelfEditDirectory(root)
        do {
            _ = try await mcp.selfEditStart([
                "experimentalSelfRewrite": true,
                "practicePath": practiceURL.path,
                "baseAdapters": [adapterDir.path],
            ])
            Issue.record("Expected symlinked edit.json escaping allowed roots to be rejected")
        } catch {
            #expect(error.message.contains("is missing a valid edit.json"))
        }
    }
}

extension W58D8ServerSecurityDefectTests {
    private struct StubCartridgeTransport: CaleCartridgesHTTPTransport {
        let reply: CaleCartridgesHTTPResponse

        func send(method: String, url: URL, headers: [String: String], body: Data?) async throws -> CaleCartridgesHTTPResponse {
            reply
        }
    }

    @Test("MCPServer HITL summary guards non-JSON values and redacts secrets, and CaleCartridgesCommand hardens transport and error output")
    func hitlSummaryAndCartridgeCLIHardening() async throws {
        #expect(MCPServer.sanitizedHITLArgumentsSummary(["nan": Double.nan]) == "{}")
        let token = "Bearer " + String(repeating: "z", count: 24)
        let redactedSummary = MCPServer.sanitizedHITLArgumentsSummary(["authorization": token])
        #expect(redactedSummary.contains("[REDACTED:") && !redactedSummary.contains(token))

        let sessionConfig = URLSessionCaleCartridgesTransport.configuration()
        #expect(!sessionConfig.httpShouldSetCookies)
        #expect(sessionConfig.httpCookieStorage == nil)
        #expect(sessionConfig.urlCredentialStorage == nil)
        #expect(sessionConfig.urlCache == nil)

        let jsonSecretBody = Data(#"{"error":{"message":"upstream rejected \#(token)"}}"#.utf8)
        let jsonTransport = StubCartridgeTransport(reply: CaleCartridgesHTTPResponse(statusCode: 502, body: jsonSecretBody))
        let execConfig = CaleCartridgesCommand.ExecutionConfig(apiKey: nil)
        do {
            _ = try await CaleCartridgesCommand.execute(arguments: ["list"], json: false, config: execConfig, transport: jsonTransport)
            Issue.record("Expected non-2xx JSON response to fail")
        } catch {
            let text = String(describing: error)
            #expect(text.contains("[REDACTED:bearer]") && !text.contains(token))
        }

        let rawSecretBody = Data("HTML trace leaking \(token)".utf8)
        let rawTransport = StubCartridgeTransport(reply: CaleCartridgesHTTPResponse(statusCode: 502, body: rawSecretBody))
        do {
            _ = try await CaleCartridgesCommand.execute(arguments: ["list"], json: false, config: execConfig, transport: rawTransport)
            Issue.record("Expected non-2xx raw response to fail")
        } catch {
            let text = String(describing: error)
            #expect(text.contains("unexpected error response") && !text.contains(token))
        }
    }

    @Test("ModelsRubricController rejects duplicate JSON keys and X-Ray encoders handle non-conforming floats")
    func rubricDuplicateKeyRejectionAndFloatSafeEncoding() async throws {
        let router = Router(context: BasicRequestContext.self)
        ModelsRubricController().add(to: router.group("/v1"))
        let dupWrapped = #"{"rubric":{"name":"a","name":"b","criteria":[{"id":"c1","weight":1.0,"kind":"contains_all","terms":["ok"]}]}}"#
        let dupScore = #"{"rubric":{"name":"r","criteria":[{"id":"c1","weight":1.0,"kind":"contains_all","terms":["ok"]}]},"prompt":"p","response":"ok","response":"bad"}"#

        try await Application(router: router).test(.router) { client in
            try await client.execute(uri: "/v1/models/rubric/validate", method: .post, body: ByteBuffer(string: dupWrapped)) { response in
                #expect(response.status == .badRequest)
            }
            try await client.execute(uri: "/v1/models/rubric/score", method: .post, body: ByteBuffer(string: dupScore)) { response in
                #expect(response.status == .badRequest)
            }
        }

        let nonFiniteToken = OutputTokenTelemetry(index: 0, token: "x", tokenId: 1, logprob: -.infinity, entropy: .nan, margin: 0)
        let frame = XrayTokensController.streamingLogprobsFinishFrame(
            id: "chatcmpl-1",
            created: 1,
            model: "mock",
            finishReason: "stop",
            telemetry: [nonFiniteToken]
        )
        let sse = String(buffer: frame)
        #expect(sse.contains(#""finish_reason":"stop""#) && sse.contains(#""-inf""#) && !sse.contains("data: {}\n\n"))

        struct FloatBox: Encodable {
            let a: Float
            let b: Float
        }
        let encoded = try XrayController.makeFloatSafeEncoder().encode(FloatBox(a: .nan, b: -.infinity))
        let json = String(decoding: encoded, as: UTF8.self)
        #expect(json.contains(#""nan""#) && json.contains(#""-inf""#))
    }
}
