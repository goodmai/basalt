import Foundation
import HTTPTypes
import Hummingbird
import HummingbirdTesting
import NIOCore
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltServer

@Suite("Web Admin Studio and Labs endpoints (#1597)")
struct WebAdminStudio1597Tests {
    private let composeKey = UUID().uuidString
    private var composeHeaders: HTTPFields { [.contentType: "application/json", .authorization: "Bearer " + composeKey] }

    private func makeApp(apiKey: String? = nil) async throws -> Application<RouterResponder<BasicRequestContext>> {
        let engine = MockInferenceEngine()
        let orch = ModelOrchestratorActor(engine: engine, maxTokens: 65536, telemetry: TelemetryTracker())
        try await orch.loadModel(path: "org/mock-model")
        let access = ServerConfig.Access()
        var config = try ServerConfig(modelPath: "org/mock-model", restPort: 8080, host: "127.0.0.1", apiKey: apiKey, access: access)
        config.modelId = "org/mock-model"
        let server = RESTServer(orchestrator: orch, config: config)
            .withComposeBlockAccess(ServeCommand.composeBlockAccess)
        return Application(router: server.makeWebAdminRouter(state: WebAdminStateActor()))
    }

    private func json(_ buffer: ByteBuffer) throws -> [String: Any] {
        try #require(try JSONSerialization.jsonObject(with: Data(String(buffer: buffer).utf8)) as? [String: Any])
    }

    @Test("POST /admin/api/studio/validate accepts valid payload and returns honest GiB estimate")
    func validateStudioValid() async throws {
        let app = try await makeApp()
        let payload = WebAdminController.StudioValidationPayload(
            fineTuning: FineTuningResourceRequest(
                modelParametersBillions: 4.0,
                baseBitsPerWeight: 4.0,
                method: .qlora,
                hyperparameters: StudioPreset.balanced.hyperparameters(for: .qlora),
                hardware: .defaultProfile,
                deduplicateCorpus: true
            ),
            corpus: .defaultMix,
            distillation: DistillationStudioConfig()
        )
        let body = try JSONEncoder().encode(payload)
        try await app.test(.router) { client in
            try await client.execute(
                uri: "/admin/api/studio/validate",
                method: .post,
                headers: [.contentType: "application/json"],
                body: ByteBuffer(bytes: body)
            ) { response in
                #expect(response.status == .ok)
                #expect(response.headers[.cacheControl] == "no-store")
                let obj = try json(response.body)
                #expect(obj["valid"] as? Bool == true)
                let est = try #require(obj["estimate"] as? [String: Any])
                #expect((est["totalRequiredGiB"] as? Double ?? 0) > 0)
            }
        }
    }

    @Test("POST /admin/api/studio/validate rejects invalid corpus weights with 400")
    func validateStudioRejectsInvalidCorpus() async throws {
        let app = try await makeApp()
        let badCorpus = CorpusSourceMix(
            entries: [CorpusSourceEntry(id: "bad", kind: .localJSONL, locator: "/tmp/a.jsonl", weight: 0.0)],
            deduplicate: true
        )
        let payload = WebAdminController.StudioValidationPayload(fineTuning: nil, corpus: badCorpus, distillation: nil)
        let body = try JSONEncoder().encode(payload)
        try await app.test(.router) { client in
            try await client.execute(
                uri: "/admin/api/studio/validate",
                method: .post,
                headers: [.contentType: "application/json"],
                body: ByteBuffer(bytes: body)
            ) { response in
                #expect(response.status == .badRequest)
                #expect(response.headers[.cacheControl] == "no-store")
            }
        }
    }

    @Test("POST /admin/api/compose/blocks/compile compiles acyclic DAG and rejects cycles with 400")
    func compileComposeBlocksAndRejectCycle() async throws {
        let app = try await makeApp(apiKey: composeKey)
        let okBody = try JSONEncoder().encode(
            WebAdminController.ComposeBlockCompilePayload(name: "demo", graph: .starterTemplate, distillation: nil)
        )
        try await app.test(.router) { client in
            try await client.execute(
                uri: "/admin/api/compose/blocks/compile",
                method: .post,
                headers: composeHeaders,
                body: ByteBuffer(bytes: okBody)
            ) { response in
                #expect(response.status == .ok)
                #expect(response.headers[.cacheControl] == "no-store")
                let obj = try json(response.body)
                let yaml = try #require(obj["yaml"] as? String)
                #expect(!yaml.isEmpty)
                let order = try #require(obj["topologicalOrder"] as? [String])
                #expect(order.count == ComposeBlockGraph.starterTemplate.nodes.count)
            }
        }

        let a = ComposeBlockNode(id: "n-a", kind: .model, label: "A", modelOrRef: "m1", x: 0, y: 0)
        let b = ComposeBlockNode(id: "n-b", kind: .router, label: "B", modelOrRef: "r1", x: 100, y: 0)
        let cyclic = ComposeBlockGraph(
            nodes: [a, b],
            edges: [
                ComposeBlockEdge(id: "e1", from: "n-a", to: "n-b"),
                ComposeBlockEdge(id: "e2", from: "n-b", to: "n-a"),
            ]
        )
        let badBody = try JSONEncoder().encode(
            WebAdminController.ComposeBlockCompilePayload(name: "cycle", graph: cyclic, distillation: nil)
        )
        try await app.test(.router) { client in
            try await client.execute(
                uri: "/admin/api/compose/blocks/compile",
                method: .post,
                headers: composeHeaders,
                body: ByteBuffer(bytes: badBody)
            ) { response in
                #expect(response.status == .badRequest)
                #expect(response.headers[.cacheControl] == "no-store")
            }
        }
    }

    @Test("POST /admin/api/compose/blocks/compile rejects invalid and duplicate edge conditions with 400")
    func compileComposeBlocksRejectsBadConditions() async throws {
        let app = try await makeApp(apiKey: composeKey)
        let model = ComposeBlockNode(id: "m", kind: .model, label: "M", modelOrRef: "repo/m")
        let router = ComposeBlockNode(id: "r", kind: .router, label: "R", modelOrRef: "repo/decider")
        let out = ComposeBlockNode(id: "out", kind: .output, label: "Out", modelOrRef: "text")
        let badCondGraphs = [
            ComposeBlockGraph(nodes: [model, out], edges: [ComposeBlockEdge(from: "m", to: "out", condition: "kind=")]),
            ComposeBlockGraph(nodes: [model, router, out], edges: [
                ComposeBlockEdge(from: "m", to: "out", condition: "kind=a"),
                ComposeBlockEdge(from: "r", to: "out", condition: "kind=b"),
            ]),
        ]
        for badGraph in badCondGraphs {
            let body = try JSONEncoder().encode(
                WebAdminController.ComposeBlockCompilePayload(name: "bad-cond", graph: badGraph, distillation: nil)
            )
            try await app.test(.router) { client in
                try await client.execute(
                    uri: "/admin/api/compose/blocks/compile",
                    method: .post,
                    headers: composeHeaders,
                    body: ByteBuffer(bytes: body)
                ) { response in
                    #expect(response.status == .badRequest)
                    #expect(response.headers[.cacheControl] == "no-store")
                }
            }
        }
    }
}

extension WebAdminStudio1597Tests {
    @Test("Size refusals in both Studio routes prevent caching", arguments: ["/admin/api/studio/validate", "/admin/api/compose/blocks/compile"])
    func studioSizePolicy(_ route: String) async throws {
        let blocks = route == "/admin/api/compose/blocks/compile"
        let app = try await makeApp(apiKey: blocks ? composeKey : nil)
        let fields: HTTPFields = blocks ? composeHeaders : [.contentType: "application/json"]
        let bytes = [UInt8](repeating: 32, count: WebAdminController.bodyLimit + 1)
        try await app.test(.router) { client in
            try await client.execute(
                uri: route, method: .post, headers: fields, body: ByteBuffer(bytes: bytes)
            ) { response in
                #expect(response.status == .contentTooLarge)
                #expect(response.headers[.cacheControl] == "no-store")
            }
        }
    }

    @Test("POST /admin/api/studio/validate rejects empty, misspelled, all-null, and unknown-key payloads with 400")
    func validateStudioRejectsEmptyOrUnknownKeys() async throws {
        let app = try await makeApp()
        let badBodies = [
            "{}",
            "{",
            #"{"fineTuning": false}"#,
            #"{"fine_tuning": {}}"#,
            #"{"fineTuning": null, "corpus": null, "distillation": null}"#,
            #"{"distillation": null, "extra": 1}"#,
        ]
        try await app.test(.router) { client in
            for raw in badBodies {
                try await client.execute(
                    uri: "/admin/api/studio/validate",
                    method: .post,
                    headers: [.contentType: "application/json"],
                    body: ByteBuffer(bytes: Data(raw.utf8))
                ) { response in
                    #expect(response.status == .badRequest)
                    #expect(response.headers[.cacheControl] == "no-store")
                }
            }
        }
    }

    @Test("GET /admin/api/labs/campaigns returns all three Labs campaigns with no-store")
    func listLabsCampaigns() async throws {
        let app = try await makeApp()
        try await app.test(.router) { client in
            try await client.execute(uri: "/admin/api/labs/campaigns", method: .get) { response in
                #expect(response.status == .ok)
                #expect(response.headers[.cacheControl] == "no-store")
                let payload = try JSONDecoder().decode(
                    WebAdminController.LabsCampaignListResponse.self, from: Data(buffer: response.body)
                )
                #expect(payload.totalQuests == LabsQuestCatalog.allQuests.count)
                #expect(payload.campaigns.count == LabsCampaignID.allCases.count)
                for id in LabsCampaignID.allCases {
                    let row = try #require(payload.campaigns.first { $0.id == id.rawValue })
                    let quests = LabsQuestCatalog.allQuests.filter { $0.campaign == id }
                    #expect(row.questCount == quests.count)
                    #expect(row.totalXP == quests.reduce(UInt64(0)) { $0 + $1.reward.xp })
                }
            }
        }
    }
}
