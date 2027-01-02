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

@Suite("REST /v1/models and /v1/models/hub unified filtering and 400 validation (#1775)")
struct ModelFilterRESTAndCLITests {
    private func jsonObject(_ buffer: ByteBuffer) throws -> [String: Any] {
        try #require(try JSONSerialization.jsonObject(with: Data(String(buffer: buffer).utf8)) as? [String: Any])
    }

    private func makeTempCacheFixture() throws -> URL {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("basalt-rest-filter-\(UUID().uuidString)")
        let specs: [(dir: String, config: String, payloadBytes: Int, modOffsetDays: Double)] = [
            (
                "models--mlx-community--Qwen3-4B-4bit",
                #"{"quantization":{"bits":4,"group_size":64}}"#,
                4_000,
                -2
            ),
            (
                "models--Ex0bit--Qwen3.6-35B-A3B-PRISM-MLX-NVFP4",
                #"{"quantization_config":{"quant_method":"nvfp4","bits":4}}"#,
                18_000,
                -10
            ),
            (
                "models--goodmai--Flint-40B-A2.5B-PV-MACaQ-3bit-MLX",
                #"{"quantization":{"bits":3,"mode":"macaq","avg_bits":3.25}}"#,
                12_000,
                -1
            ),
        ]
        for spec in specs {
            let snap = root.appendingPathComponent("\(spec.dir)/snapshots/main")
            try FileManager.default.createDirectory(at: snap, withIntermediateDirectories: true)
            let cfgURL = snap.appendingPathComponent("config.json")
            let weightsURL = snap.appendingPathComponent("model.safetensors")
            try Data(spec.config.utf8).write(to: cfgURL)
            try Data(repeating: 0x5A, count: spec.payloadBytes).write(to: weightsURL)
            let date = Date().addingTimeInterval(spec.modOffsetDays * 86_400)
            let attrs: [FileAttributeKey: Any] = [.modificationDate: date]
            for target in [cfgURL, weightsURL, snap, root.appendingPathComponent(spec.dir)] {
                try FileManager.default.setAttributes(attrs, ofItemAtPath: target.path)
            }
        }
        return root
    }

    @Test("GET /v1/models preserves unfiltered OpenAI shape with additive facets, filters by query params and returns 400 on invalid filters")
    func restLocalModelsFilteringAndValidation() async throws {
        let root = try makeTempCacheFixture()
        defer { try? FileManager.default.removeItem(at: root) }

        let orchestrator = ModelOrchestratorActor(engine: MockInferenceEngine(), telemetry: TelemetryTracker())
        try await orchestrator.loadModel(path: "mock")
        await orchestrator.setModelId("Ex0bit/Qwen3.6-35B-A3B-PRISM-MLX-NVFP4")

        let controller = ModelsController(
            orchestrator: orchestrator,
            defaultModelId: "mlx-community/Qwen3-4B-4bit",
            cacheRoot: root,
            ramBudgetProvider: { 16_000 }
        )
        let router = Router(context: BasicRequestContext.self)
        router.get("/v1/models") { try await controller.listModels(request: $0, context: $1) }
        let app = Application(router: router)

        try await app.test(.router) { client in
            try await client.execute(uri: "/v1/models", method: .get) { res in
                #expect(res.status == .ok)
                let body = try jsonObject(res.body)
                #expect(body["object"] as? String == "list")
                let data = try #require(body["data"] as? [[String: Any]])
                #expect(data.count == 3)
                #expect(data.first?["display_name"] as? String == "Ex0bit/Qwen3.6-35B-A3B-PRISM-MLX-NVFP4")
                #expect(data.first?["is_loaded"] as? Bool == true)
                #expect(data.first?["author"] as? String == "Ex0bit")
                #expect(data.first?["quantization"] as? String == "nvfp4")
                #expect(data.first?["bits"] as? Double == 4.0)
                #expect(data.first?["parameter_billions"] as? Double == 35.0)
                #expect(data.first?["modified_at"] is String)
            }

            try await client.execute(uri: "/v1/models?bits=%3C=3.5&quant=macaq", method: .get) { res in
                #expect(res.status == .ok)
                let data = try #require((try jsonObject(res.body))["data"] as? [[String: Any]])
                #expect(data.count == 1)
                #expect(data.first?["display_name"] as? String == "goodmai/Flint-40B-A2.5B-PV-MACaQ-3bit-MLX")
                #expect(data.first?["bits"] as? Double == 3.25)
            }

            try await client.execute(uri: "/v1/models?fits_ram=true&sort=size&order=asc&limit=2", method: .get) { res in
                #expect(res.status == .ok)
                let data = try #require((try jsonObject(res.body))["data"] as? [[String: Any]])
                #expect(data.map { $0["display_name"] as? String } == [
                    "mlx-community/Qwen3-4B-4bit",
                    "goodmai/Flint-40B-A2.5B-PV-MACaQ-3bit-MLX",
                ])
            }

            for invalidURI in [
                "/v1/models?bits=not-a-number",
                "/v1/models?size=24GB..4GB",
                "/v1/models?after=2026-02-30",
                "/v1/models?after=2026-02-30T12%3A00%3A00Z",
                "/v1/models?before=2026-12-01T10%3A00%3A00Zxyz",
                "/v1/models?size=9223372036854775808B",
                "/v1/models?fits_ram=maybe",
                "/v1/models?sort=unknown",
                "/v1/models?limit=0",
            ] {
                try await client.execute(uri: invalidURI, method: .get) { res in
                    #expect(res.status == .badRequest)
                }
            }
            #expect(throws: ModelFilterValidationError.self) {
                _ = try ModelRESTFilterParser.parse(queryString: "bits=4\nbad")
            }
        }
    }

    @Test("GET /v1/models/hub filters, sorts and enriches Hub models and rejects malformed queries with 400")
    func restHubModelsFilteringAndValidation() async throws {
        let mockCatalog: [HFModelInfo] = [
            HFModelInfo(
                id: "mlx-community/Qwen3-4B-4bit",
                downloads: 5_000,
                likes: 90,
                tags: ["mlx"],
                author: "mlx-community",
                lastModified: "2026-10-15T00:00:00Z",
                usedStorage: 2_500_000_000
            ),
            HFModelInfo(
                id: "Ex0bit/Qwen3.6-35B-A3B-PRISM-MLX-NVFP4",
                downloads: 2_000,
                likes: 120,
                tags: ["mlx"],
                author: "Ex0bit",
                lastModified: "2026-11-20T00:00:00Z",
                usedStorage: 19_000_000_000
            ),
            HFModelInfo(
                id: "Qwen/Qwen3-32B-FP8",
                downloads: 9_000,
                likes: 300,
                tags: ["fp8"],
                author: "Qwen",
                lastModified: "2026-09-01T00:00:00Z",
                usedStorage: 34_000_000_000
            ),
        ]

        let hubOps = ModelHubOperations { _, _ in FileManager.default.temporaryDirectory }
            .withCatalogAndPublish(
                search: { _, _ in mockCatalog },
                publish: { _, req, _ in
                    HubPublishResult(repoId: req.repoId, url: "https://huggingface.co/\(req.repoId)", uploadedFiles: 1, totalBytes: 1)
                }
            )
        let orchestrator = ModelOrchestratorActor(engine: MockInferenceEngine(), telemetry: TelemetryTracker())
        try await orchestrator.loadModel(path: "mock")
        let server = RESTServer(orchestrator: orchestrator, config: try ServerConfig(modelPath: "org/mock-model"))
            .withModelHub(hubOps)
        let app = Application(router: server.makeRouter())

        try await app.test(.router) { client in
            try await client.execute(
                uri: "/v1/models/hub?q=Qwen&bits=%3C=4&after=2026-10-01&sort=size&order=desc",
                method: .get
            ) { res in
                #expect(res.status == .ok)
                let data = try #require((try jsonObject(res.body))["data"] as? [[String: Any]])
                #expect(data.map { $0["id"] as? String } == [
                    "Ex0bit/Qwen3.6-35B-A3B-PRISM-MLX-NVFP4",
                    "mlx-community/Qwen3-4B-4bit",
                ])
                #expect(data.first?["author"] as? String == "Ex0bit")
                #expect(data.first?["bits"] as? Double == 4.0)
                #expect(data.first?["active_parameter_billions"] as? Double == 3.0)
                #expect(data.first?["size_bytes"] as? Int == 19_000_000_000)
            }

            try await client.execute(uri: "/v1/models/hub?bits=invalid", method: .get) { res in
                #expect(res.status == .badRequest)
            }
            try await client.execute(uri: "/v1/models/hub?after=2026-12-01&before=2026-10-01", method: .get) { res in
                #expect(res.status == .badRequest)
            }
        }
    }
}

extension ModelFilterRESTAndCLITests {
    @Test("Current model reports only the loaded local storage and ignores unrelated files", arguments: [false, true])
    func currentLocalStorage(singleFile: Bool) async throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let model = root.appendingPathComponent("converted")
        try fm.createDirectory(at: model, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: root) }
        let weights = model.appendingPathComponent(singleFile ? "demo.gguf" : "model.safetensors")
        let outside = root.appendingPathComponent("other.safetensors")
        try Data(repeating: 1, count: 4096).write(to: weights)
        try Data(repeating: 2, count: 1024).write(to: outside)
        try fm.createSymbolicLink(at: model.appendingPathComponent("alias"), withDestinationURL: weights)
        try fm.createSymbolicLink(at: model.appendingPathComponent("external"), withDestinationURL: outside)

        let loaded = singleFile ? weights.path : model.path
        let orchestrator = ModelOrchestratorActor(engine: MockInferenceEngine(), telemetry: TelemetryTracker())
        try await orchestrator.loadModel(path: loaded)
        await orchestrator.setModelId(loaded)
        let controller = ModelsController(orchestrator: orchestrator, defaultModelId: loaded, cacheRoot: root)
        let router = Router(context: BasicRequestContext.self)
        router.get("/v1/models/current") { try await controller.currentModel(request: $0, context: $1) }
        let app = Application(router: router)

        try await app.test(.router) { client in
            try await client.execute(uri: "/v1/models/current", method: .get) { res in
                #expect(res.status == .ok)
                let body = try jsonObject(res.body)
                #expect(body["display_name"] as? String == loaded)
                #expect(body["size_bytes"] as? Int == 4096)
                #expect(body["size_human"] as? String == formatRAMBytes(4096))
            }
            await orchestrator.setModelId(outside.path)
            try await client.execute(uri: "/v1/models/current", method: .get) { res in
                let body = try jsonObject(res.body)
                #expect(body["size_bytes"] as? Int == 0)
                #expect(body["size_human"] as? String == "unknown")
            }
        }
    }
}

@Suite("CLI ModelFilterOptions parsing, validation and serve local model selection (#1775)")
struct ModelFilterCLITests {
    @Test("CLI subcommands parse unified filter flags while keeping existing invocations intact")
    func cliSubcommandsParseFilterFlags() throws {
        let listCmd = try #require(try BasaltCLI.parseAsRoot([
            "list", "--author", "mlx-community", "--bits", "<=4", "--sort", "size", "--asc", "--json",
        ]) as? ListCommand)
        #expect(listCmd.json && listCmd.filter.bits == "<=4" && listCmd.filter.asc)

        let modelsList = try #require(try BasaltCLI.parseAsRoot([
            "models", "list", "--author", "Ex0bit", "--quant", "nvfp4", "--params", "7B..35B", "--after", "30d", "--json",
        ]) as? ListSubcommand)
        #expect(modelsList.json)
        #expect(modelsList.filter.author == ["Ex0bit"] && modelsList.filter.quant == ["nvfp4"])

        let downloadCmd = try #require(try BasaltCLI.parseAsRoot([
            "models", "download", "--bits", "3,4", "--first", "--fits-ram",
        ]) as? DownloadSubcommand)
        #expect(downloadCmd.modelId == nil && downloadCmd.filter.first && downloadCmd.filter.fitsRAM)

        let searchCmd = try #require(try BasaltCLI.parseAsRoot([
            "models", "search", "--source", "ms", "--bits", "<=4", "Qwen3",
        ]) as? SearchSubcommand)
        #expect(searchCmd.query == "Qwen3" && searchCmd.filter.bits == "<=4")

        let pullFiltered = try #require(try BasaltCLI.parseAsRoot([
            "models", "pull", "--quant", "4bit", "--first", "--queue-only",
        ]) as? PullSubcommand)
        #expect(pullFiltered.repo == nil && pullFiltered.filter.first)

        let serveSubfolder = try #require(try BasaltCLI.parseAsRoot([
            "serve", "--model", "org/model", "--quant", "4bit",
        ]) as? ServeCommand)
        #expect(serveSubfolder.model == "org/model" && serveSubfolder.quant == "4bit")

        let serveFiltered = try #require(try BasaltCLI.parseAsRoot([
            "serve", "--bits", "<=4", "--fits-ram", "--pick",
        ]) as? ServeCommand)
        #expect(serveFiltered.model == nil && serveFiltered.modelFilter.pick && serveFiltered.modelFilter.fitsRAM)
    }

    @Test("CLI validation rejects conflicting flags and malformed filter values before execution")
    func cliValidationRejectsBadFlags() {
        let invalidInvocations: [[String]] = [
            ["list", "--asc", "--desc"],
            ["models", "download", "--pick", "--first"],
            ["models", "list", "--bits", "bad"],
            ["models", "list", "--after", "2026-02-30T12:00:00Z"],
            ["list", "--before", "2026-12-01T10:00:00Zxyz"],
            ["models", "search", "--size", "20GB..4GB"],
            ["serve", "--after", "2026-12-20", "--before", "2026-12-01"],
            ["serve", "--sort", "nonexistent"],
            ["models", "pull"],
        ]
        for args in invalidInvocations {
            #expect(throws: (any Error).self) {
                _ = try BasaltCLI.parseAsRoot(args)
            }
        }
    }

    @Test("ModelFilterPicker.selectLocalModel handles auto-select single, --first, interactive picker and empty hint")
    func serveLocalModelSelectionPaths() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("basalt-serve-select-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }

        let alpha = root.appendingPathComponent("models--mlx-community--Qwen3-4B-4bit/snapshots/main")
        let beta = root.appendingPathComponent("models--goodmai--Qwen3-14B-Custom/snapshots/main")
        try FileManager.default.createDirectory(at: alpha, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: beta, withIntermediateDirectories: true)
        try Data(#"{"quantization":{"bits":4}}"#.utf8).write(to: alpha.appendingPathComponent("config.json"))
        try Data(#"{"quantization":{"bits":3}}"#.utf8).write(to: beta.appendingPathComponent("config.json"))

        let singleFilter = try ModelFilterOptions.parse(["--bits", "3"])
        var chooserCalled = false
        let singleSelected = try ModelFilterPicker.selectLocalModel(
            filter: singleFilter,
            in: root,
            choose: { _ in chooserCalled = true; return 0 },
            log: { _ in }
        )
        #expect(singleSelected == "goodmai/Qwen3-14B-Custom")
        #expect(!chooserCalled)

        let forcedPickFilter = try ModelFilterOptions.parse(["--bits", "3", "--pick"])
        let pickedSingle = try ModelFilterPicker.selectLocalModel(
            filter: forcedPickFilter,
            in: root,
            choose: { _ in chooserCalled = true; return 0 },
            log: { _ in }
        )
        #expect(pickedSingle == "goodmai/Qwen3-14B-Custom")
        #expect(chooserCalled)

        let firstFilter = try ModelFilterOptions.parse(["--bits", "3..4", "--sort", "bits", "--asc", "--first"])
        let firstSelected = try ModelFilterPicker.selectLocalModel(
            filter: firstFilter,
            in: root,
            choose: { _ in Issue.record("chooser must not run with --first"); return nil },
            log: { _ in }
        )
        #expect(firstSelected == "goodmai/Qwen3-14B-Custom")

        let multiFilter = try ModelFilterOptions.parse(["--bits", "3..4", "--sort", "bits", "--asc"])
        let secondPicked = try ModelFilterPicker.selectLocalModel(
            filter: multiFilter,
            in: root,
            choose: { models in models.count == 2 ? 1 : nil },
            log: { _ in }
        )
        #expect(secondPicked == "mlx-community/Qwen3-4B-4bit")

        let emptyFilter = try ModelFilterOptions.parse(["--quant", "fp8", "--author", "Qwen"])
        var loggedLines: [String] = []
        #expect(throws: ExitCode.self) {
            _ = try ModelFilterPicker.selectLocalModel(
                filter: emptyFilter,
                in: root,
                choose: { _ in nil },
                log: { loggedLines.append($0) }
            )
        }
        #expect(loggedLines.joined(separator: "\n").contains("basalt models download --author Qwen --quant fp8"))
    }
}

extension ModelFilterCLITests {
    @Test("Hub output displays full IDs, known sizes, UTC dates and exact RAM fit boundaries")
    func remoteTable() throws {
        let id = "org/" + String(repeating: "long-", count: 15) + "Qwen3-8B-4bit"
        var model = HFModelInfo(id: id, downloads: 2000, likes: 1, tags: nil)
        model.usedStorage = 1_073_741_824
        model.createdAt = "2024-01-02T00:00:00Z"
        model.lastModified = "2026-03-01T04:00:00Z"
        let budget = try #require(model.facets.estimatedRequiredRAMBytes)
        let regular = ModelListTable.hub([model]) { _ in true }
        for field in ["MODEL", "QUANT", "BITS", "PARAMS", "SIZE", "UPDATED", "↓", "★"] {
            #expect(regular.contains(field))
        }
        #expect(!regular.contains("FIT"))
        #expect(regular.contains(id))
        #expect(regular.contains("1.00 GB"))
        #expect(regular.contains("8B"))
        #expect(regular.contains("2026-03-01"))
        #expect(!regular.contains("2024-01-02"))
        #expect(regular.contains("2k"))
        let fits = ModelListTable.hub([model], numbered: true, ramBudgetBytes: budget) { _ in false }
        let exceeds = ModelListTable.hub([model], numbered: true, ramBudgetBytes: budget - 1) { _ in false }
        #expect(fits.contains("FIT") && fits.contains(" yes "))
        #expect(exceeds.contains(" no "))
        #expect(fits.contains("1  " + id))
    }

    @Test("Unknown Hub fields stay unknown and the local picker adds model parameters")
    func localAndUnknownRows() throws {
        var unknown = HFModelInfo(id: "org/test", downloads: nil, likes: nil, tags: nil)
        unknown.createdAt = "2025-01-01T00:00:00Z"
        let hub = ModelListTable.hub([unknown], numbered: true, ramBudgetBytes: .max) { _ in false }
        #expect(!hub.contains(" yes ") && !hub.contains(" no "))
        #expect(hub.contains("2025-01-01"))
        #expect(!hub.contains("0 B"))
        let local = LocalCachedModel(
            id: "org/Custom-7B-3.25bpw", sizeBytes: 1024, sizeHuman: "1 KB", modifiedAt: nil, path: "/tmp/example"
        )
        for numbered in [false, true] {
            let table = ModelListTable.local([local], numbered: numbered)
            #expect(table.contains("PARAMS") && table.contains("7B"))
            #expect(table.contains("BITS") && table.contains("3.25"))
            #expect(table.contains("MODIFIED") && table.contains("1.0 KB"))
            #expect(table.contains("#") == numbered)
        }
    }
}
