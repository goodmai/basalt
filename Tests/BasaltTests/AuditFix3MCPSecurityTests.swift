import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

@Suite("MCP path containment and TeacherClient SSRF security regressions", .serialized)
struct AuditFix3MCPSecurityTests {
    struct Sandbox {
        let base: URL
        let harness: URL
        let adapters: URL
        let outside: URL

        init() throws {
            let fm = FileManager.default
            base = fm.temporaryDirectory.appending(path: "audit-fix-3-\(UUID().uuidString)")
            harness = base.appending(path: "harness")
            adapters = base.appending(path: "adapters")
            outside = base.appending(path: "outside")
            for dir in [harness, adapters, outside] {
                try fm.createDirectory(at: dir, withIntermediateDirectories: true)
            }
        }

        func cleanup() {
            try? FileManager.default.removeItem(at: base)
        }
    }

    static func dispatch(
        _ server: MCPServer,
        name: String,
        arguments: [String: Any],
        capturer: OutputCapturer
    ) async throws -> String {
        let before = capturer.lines.count
        let payload: [String: Any] = [
            "jsonrpc": "2.0",
            "id": before + 1,
            "method": "tools/call",
            "params": ["name": name, "arguments": arguments],
        ]
        let raw = String(decoding: try JSONSerialization.data(withJSONObject: payload), as: UTF8.self)
        await server.dispatch(raw)
        return try #require(capturer.lines.dropFirst(before).first)
    }

    static func makeServer(
        engine: MLXInferenceEngine,
        box: Sandbox,
        capturer: OutputCapturer
    ) -> MCPServer {
        MCPServer(
            orchestrator: ModelOrchestratorActor(engine: engine),
            harnessRoots: [box.harness],
            writer: { capturer.capture($0) }
        )
            .withResearchTools(true)
            .withAdapterAllowedRoots([box.adapters])
    }

    static func writeTinyLoRA(for model: Module, at dir: URL, seed: UInt64) throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let linears = model.namedModules()
            .compactMap { path, mod in (mod as? Linear).map { (path, $0) } }
            .filter { $0.0.hasSuffix("q_proj") }
        let keys = Array(Set(linears.compactMap { PEFTLoRAReader.layerRelative($0.0) })).sorted()
        let config = LoRAConfiguration(numLayers: 4, fineTuneType: .lora, loraParameters: .init(rank: 2, scale: 2.0, keys: keys))
        try JSONEncoder().encode(config).write(to: dir.appending(component: "adapter_config.json"))
        let arrays: [String: MLXArray] = withRandomState(MLXRandom.RandomState(seed: seed)) {
            var dict: [String: MLXArray] = [:]
            for (path, linear) in linears {
                let (outDim, inDim) = linear.shape
                dict["\(path).lora_a"] = MLXRandom.normal([inDim, 2]) * Float(0.05)
                dict["\(path).lora_b"] = MLXRandom.normal([2, outDim]) * Float(0.05)
            }
            return dict
        }
        try MLX.save(arrays: arrays, url: dir.appending(component: "adapters.safetensors"))
    }

    @Test("overlay_import rejects outside paths, traversal, symlinks, and directories while accepting valid manifests inside allowed roots")
    func overlayImportPathContainment() async throws {
        let box = try Sandbox()
        defer { box.cleanup() }
        let engine = try await TinyModel.engine(.qwen3)
        let u = [Float](repeating: 0.25, count: 128)
        let v = [Float](repeating: 0.0, count: 64)
        let gate = GateRequest(heldOut: ["The quick brown fox"], maxKL: 100, maxPerplexityRise: 100)
        let applied = try await engine.applyAdapter(.rankOne(module: "model.layers.0.mlp.down_proj", input: u, output: v, scale: 0.0), gate: gate)
        let overlay = try #require(applied.overlay)
        let json = try await engine.exportOverlay(overlay.id).toJSON()
        try await engine.undo(overlay.id)

        let goodFile = box.harness.appending(path: "valid.json")
        let outsideFile = box.outside.appending(path: "secret.json")
        let linkInside = box.harness.appending(path: "link-in.json")
        let linkOutside = box.harness.appending(path: "link-out.json")
        try Data(json.utf8).write(to: goodFile)
        try Data(json.utf8).write(to: outsideFile)
        try FileManager.default.createSymbolicLink(at: linkInside, withDestinationURL: goodFile)
        try FileManager.default.createSymbolicLink(at: linkOutside, withDestinationURL: outsideFile)

        for badPath in [outsideFile.path, box.harness.path + "/../outside/secret.json", linkInside.path, linkOutside.path, box.harness.path] {
            #expect(throws: MCPFailure.self) {
                _ = try OverlayImportArguments(mcp: ["path": badPath], allowedRoots: [box.harness, box.adapters])
            }
        }

        let capturer = OutputCapturer()
        let server = Self.makeServer(engine: engine, box: box, capturer: capturer)
        let badResp = try await Self.dispatch(server, name: "overlay_import", arguments: ["path": outsideFile.path], capturer: capturer)
        #expect(badResp.contains("\"error\""))
        let okResp = try await Self.dispatch(server, name: "overlay_import", arguments: ["path": goodFile.path], capturer: capturer)
        #expect(okResp.contains("\"result\"") && !okResp.contains("\"error\""))
    }
}

extension AuditFix3MCPSecurityTests {
    @Test("adapter_compose confines sources, calibrationDatasetPath, and output while allowing valid adapters and HF repo IDs")
    func adapterComposePathContainment() async throws {
        let box = try Sandbox()
        defer { box.cleanup() }
        let engine = try await TinyModel.engine(.qwen3)
        let model = try TinyModel.make(.qwen3)
        let src0 = box.adapters.appending(path: "src0")
        let src1 = box.adapters.appending(path: "src1")
        let outsideSrc = box.outside.appending(path: "evil-src")
        try Self.writeTinyLoRA(for: model, at: src0, seed: 101)
        try Self.writeTinyLoRA(for: model, at: src1, seed: 102)
        try Self.writeTinyLoRA(for: model, at: outsideSrc, seed: 103)

        let linkSrc = box.adapters.appending(path: "link-src")
        let linkOut = box.adapters.appending(path: "link-out")
        try FileManager.default.createSymbolicLink(at: linkSrc, withDestinationURL: src0)
        try FileManager.default.createSymbolicLink(at: linkOut, withDestinationURL: box.outside)

        let goodCal = box.harness.appending(path: "cal.jsonl")
        let badCal = box.outside.appending(path: "cal.jsonl")
        try Data("{\"prompt\":\"hi\",\"completion\":\"there\"}\n".utf8).write(to: goodCal)
        try Data("{\"prompt\":\"hi\",\"completion\":\"there\"}\n".utf8).write(to: badCal)

        let server = Self.makeServer(engine: engine, box: box, capturer: OutputCapturer())
        for badOut in ["/tmp/pwned", "~/pwned", "../pwned", "./pwned", box.outside.appending(path: "out").path, linkOut.path] {
            await #expect(throws: MCPFailure.self) {
                _ = try await server.adapterCompose(["mode": "moe", "output": badOut, "sources": [["adapter": src0.path], ["adapter": src1.path]]])
            }
        }
        for badSource in [outsideSrc.path, linkSrc.path, "hf:../etc", "repo:../etc"] {
            await #expect(throws: MCPFailure.self) {
                _ = try await server.adapterCompose(["mode": "moe", "output": "valid-out", "sources": [["adapter": badSource], ["adapter": src1.path]]])
            }
        }
        await #expect(throws: MCPFailure.self) {
            _ = try await server.adapterCompose(["mode": "cat", "output": "valid-cat", "calibrationDatasetPath": badCal.path, "sources": [["adapter": src0.path]]])
        }

        #expect(try MCPPathSecurity.validateComposeSourceAdapter("repo:org/my-lora", adapterRoots: [box.adapters]) == "hf:org/my-lora")
        #expect(try MCPPathSecurity.validateComposeSourceAdapter("org/my-lora", adapterRoots: [box.adapters]) == "org/my-lora")

        let okResult = try await server.adapterCompose([
            "mode": "moe",
            "moeTopK": 2,
            "moeSharedA": true,
            "output": "composed-ok",
            "calibrationDatasetPath": goodCal.path,
            "sources": [["name": "s0", "adapter": src0.path], ["name": "s1", "adapter": src1.path]],
        ])
        #expect(okResult.text.contains("composed-ok"))
        #expect(FileManager.default.fileExists(atPath: box.adapters.appending(path: "composed-ok").path))
    }

    @Test("TeacherClient blocks SSRF private/metadata hosts unless matched by BASALT_TEACHER_URL and disables HTTP redirects")
    func teacherClientSSRFAndRedirectGuard() async throws {
        for blocked in [
            "http://169.254.169.254/latest/meta-data/",
            "http://169.254.1.2/v1",
            "http://10.0.0.1/v1",
            "http://172.16.0.1/v1",
            "http://192.168.1.10/v1",
            "http://100.64.0.1/v1",
            "http://127.0.0.1:8080/v1",
            "http://localhost:8080/v1",
            "http://[::1]:8080/v1",
            "http://[fc00::1]/v1",
            "http://[::ffff:127.0.0.1]/v1",
            "http://metadata.google.internal/computeMetadata/v1",
            "http://0.0.0.0:8080/v1",
        ] {
            #expect(throws: BasaltError.self) {
                _ = try TeacherClient(blocked, model: "t", environment: [:])
            }
        }

        let env = [TeacherClient.urlVariable: "http://127.0.0.1:8080/v1"]
        let allowedLocal = try TeacherClient("http://127.0.0.1:8080/v1", model: "t", environment: env)
        #expect(allowedLocal.session !== URLSession.shared && allowedLocal.session.delegate is NoRedirects)
        #expect(throws: BasaltError.self) {
            _ = try TeacherClient("http://169.254.169.254/latest/meta-data/", model: "t", environment: env)
        }

        let targetURL = try #require(URL(string: "http://169.254.169.254/latest/meta-data/"))
        let publicURL = try #require(URL(string: "https://public.example.com/v1/chat/completions"))
        let redirectResponse = try #require(HTTPURLResponse(url: publicURL, statusCode: 302, httpVersion: "HTTP/1.1", headerFields: ["Location": targetURL.absoluteString]))
        let task = URLSession(configuration: .ephemeral).dataTask(with: publicURL)
        #expect(await NoRedirects().urlSession(.shared, task: task, willPerformHTTPRedirection: redirectResponse, newRequest: URLRequest(url: targetURL)) == nil)

        let redirectHost = StubURLProtocol.host { _, _ in (302, ["Location": targetURL.absoluteString], Data()) }
        let client = try TeacherClient("https://\(redirectHost)/v1", model: "t", environment: [:], session: URLSession(configuration: StubURLProtocol.configuration))
        await #expect(throws: BasaltError.self) {
            _ = try await client.complete("hi", maxTokens: 8, temperature: 0)
        }
        #expect(StubURLProtocol.requests(for: redirectHost).count == 1)
    }
}

extension AuditFix3MCPSecurityTests {
    @Test("distill and train_experts reject path traversal, outside files, and symlinks while allowing safe output slugs and contained files")
    func distillAndTrainExpertsPathContainment() throws {
        let box = try Sandbox()
        defer { box.cleanup() }
        let goodFile = box.harness.appending(path: "prompts.jsonl")
        let outsideFile = box.outside.appending(path: "secret.jsonl")
        let linkFile = box.harness.appending(path: "link.jsonl")
        let linkOut = box.adapters.appending(path: "link-out")
        try Data("{\"prompt\":\"2+2\"}\n".utf8).write(to: goodFile)
        try Data("{\"prompt\":\"secret\"}\n".utf8).write(to: outsideFile)
        try FileManager.default.createSymbolicLink(at: linkFile, withDestinationURL: outsideFile)
        try FileManager.default.createSymbolicLink(at: linkOut, withDestinationURL: box.outside)

        let baseDistill: [String: Any] = ["prompts": goodFile.path, "teacherUrl": "https://teacher.example.com/v1", "teacherModel": "m", "heldOut": ["Hello."]]
        for bad in [outsideFile.path, linkFile.path, box.harness.path + "/../outside/secret.jsonl"] {
            var req = try DistillRequest(mcp: baseDistill.merging(["prompts": bad]) { _, r in r })
            #expect(throws: MCPFailure.self) { try req.validatePaths(harnessRoots: [box.harness], adapterRoots: [box.adapters]) }
            var protReq = try DistillRequest(mcp: baseDistill.merging(["cordaProtectedPrompts": bad]) { _, r in r })
            #expect(throws: MCPFailure.self) { try protReq.validatePaths(harnessRoots: [box.harness], adapterRoots: [box.adapters]) }
        }
        for badOut in ["/tmp/pwned", "~/pwned", "../pwned", "./pwned", linkOut.path, box.adapters.path] {
            var req = try DistillRequest(mcp: baseDistill.merging(["output": badOut]) { _, r in r })
            #expect(throws: MCPFailure.self) { try req.validatePaths(harnessRoots: [box.harness], adapterRoots: [box.adapters]) }
        }

        var slugDistill = try DistillRequest(mcp: baseDistill.merging(["output": "my-lora", "cordaProtectedPrompts": goodFile.path]) { _, r in r })
        try slugDistill.validatePaths(harnessRoots: [box.harness], adapterRoots: [box.adapters])
        let canonicalAdapters = box.adapters.resolvingSymlinksInPath().standardizedFileURL.path
        #expect(slugDistill.output == canonicalAdapters + "/my-lora")

        let baseTrain: [String: Any] = ["heldOut": ["Hello."], "file": goodFile.path, "cordaProtectedPrompts": goodFile.path]
        for bad in [outsideFile.path, linkFile.path] {
            var req = try TrainRequest(mcp: baseTrain.merging(["file": bad]) { _, r in r })
            #expect(throws: MCPFailure.self) { try req.validatePaths(harnessRoots: [box.harness], adapterRoots: [box.adapters]) }
        }
        for badOut in ["/tmp/pwned", "~/pwned", "../pwned", linkOut.path] {
            var req = try TrainRequest(mcp: baseTrain.merging(["output": badOut]) { _, r in r })
            #expect(throws: MCPFailure.self) { try req.validatePaths(harnessRoots: [box.harness], adapterRoots: [box.adapters]) }
        }

        var okTrain = try TrainRequest(mcp: baseTrain.merging(["output": "local/my-expert"]) { _, r in r })
        try okTrain.validatePaths(harnessRoots: [box.harness], adapterRoots: [box.adapters])
        #expect(okTrain.output == canonicalAdapters + "/local/my-expert")
    }

    @Test("platonic_view_search and train_jepa enforce input file, symlink, and output containment")
    func pvsAndTrainJepaPathContainment() throws {
        let box = try Sandbox()
        defer { box.cleanup() }
        let corpus = box.harness.appending(path: "corpus.txt")
        let outsideCorpus = box.outside.appending(path: "outside.txt")
        let linkCorpus = box.harness.appending(path: "link.txt")
        let linkOut = box.harness.appending(path: "link-out.jsonl")
        try Data("alpha scene\nbeta scene\n".utf8).write(to: corpus)
        try Data("secret scene\n".utf8).write(to: outsideCorpus)
        try FileManager.default.createSymbolicLink(at: linkCorpus, withDestinationURL: outsideCorpus)
        try FileManager.default.createSymbolicLink(at: linkOut, withDestinationURL: outsideCorpus)

        for badPath in [outsideCorpus.path, linkCorpus.path, box.harness.path + "/../outside/outside.txt"] {
            var pvs = try PlatonicViewSearchRequest(mcp: ["corpusPath": badPath])
            #expect(throws: MCPFailure.self) { try pvs.validatePaths(harnessRoots: [box.harness], adapterRoots: [box.adapters]) }
            var jepa = try LeJEPATrainRequest(mcp: ["datasetPath": badPath, "iterations": 4])
            #expect(throws: MCPFailure.self) { try jepa.validatePaths(harnessRoots: [box.harness], adapterRoots: [box.adapters]) }
        }
        for badOut in ["/tmp/views.jsonl", "~/views.jsonl", "../views.jsonl", linkOut.path] {
            var pvs = try PlatonicViewSearchRequest(mcp: ["corpusPath": corpus.path, "outputPath": badOut])
            #expect(throws: MCPFailure.self) { try pvs.validatePaths(harnessRoots: [box.harness], adapterRoots: [box.adapters]) }
            var jepa = try LeJEPATrainRequest(mcp: ["datasetPath": corpus.path, "output": badOut, "iterations": 4])
            #expect(throws: MCPFailure.self) { try jepa.validatePaths(harnessRoots: [box.harness], adapterRoots: [box.adapters]) }
        }

        var okPVS = try PlatonicViewSearchRequest(mcp: ["corpusPath": corpus.path, "outputPath": "views.jsonl"])
        try okPVS.validatePaths(harnessRoots: [box.harness], adapterRoots: [box.adapters])
        #expect(okPVS.outputPath == box.harness.resolvingSymlinksInPath().standardizedFileURL.path + "/views.jsonl")

        var okJEPA = try LeJEPATrainRequest(mcp: ["datasetPath": corpus.path, "output": "jepa-out", "iterations": 4])
        try okJEPA.validatePaths(harnessRoots: [box.harness], adapterRoots: [box.adapters])
        #expect(okJEPA.output == box.adapters.resolvingSymlinksInPath().standardizedFileURL.path + "/jepa-out")
    }

    @Test("platonic_reason enforces bridge, decoder, anchor, and bank containment over live MCPServer")
    func platonicReasonPathContainment() async throws {
        let box = try Sandbox()
        defer { box.cleanup() }
        let a = MLXRandom.normal([6, 4], key: MLXRandom.key(1))
        let t = MLXRandom.normal([6, 4], key: MLXRandom.key(2))
        eval(a, t)
        let bridge = try PlatonicBridge.fit(anchors: a, texts: t, config: PlatonicBridgeConfig(method: .procrustes))
        let goodBridge = box.harness.appending(path: "bridge")
        let badBridge = box.outside.appending(path: "bridge")
        try bridge.save(to: goodBridge)
        try bridge.save(to: badBridge)

        let queryFile = box.harness.appending(path: "query.npy")
        let badQueryFile = box.outside.appending(path: "query.npy")
        let bankFile = box.harness.appending(path: "bank.txt")
        let bankEmbFile = box.harness.appending(path: "bank.npy")
        try MLX.save(array: a[0], url: queryFile)
        try MLX.save(array: a[0], url: badQueryFile)
        try Data("c0\nc1\nc2\nc3\nc4\nc5\n".utf8).write(to: bankFile)
        try MLX.save(array: t, url: bankEmbFile)

        var badReason = try PlatonicReasonRequest(mcp: ["bridgePath": badBridge.path, "anchorPath": queryFile.path, "bankPath": bankFile.path, "prompt": "Identify"])
        #expect(throws: MCPFailure.self) { try badReason.validatePaths(harnessRoots: [box.harness], adapterRoots: [box.adapters]) }

        let engine = try await TinyModel.engine(.qwen3)
        let capturer = OutputCapturer()
        let server = Self.makeServer(engine: engine, box: box, capturer: capturer)
        let denied = try await Self.dispatch(server, name: "platonic_reason", arguments: [
            "bridgePath": goodBridge.path,
            "anchorPath": badQueryFile.path,
            "bankPath": bankFile.path,
            "prompt": "Identify",
        ], capturer: capturer)
        #expect(denied.contains("\"error\""))

        let allowed = try await Self.dispatch(server, name: "platonic_reason", arguments: [
            "bridgePath": goodBridge.path,
            "anchorPath": queryFile.path,
            "bankPath": bankFile.path,
            "bankEmbeddingsPath": bankEmbFile.path,
            "prompt": "Identify",
            "topK": 2,
            "maxTokens": 4,
        ], capturer: capturer)
        #expect(allowed.contains("\"result\"") && !allowed.contains("\"error\""))
    }

    @Test("adapter_apply enforces checkpoint directory containment and symlink rejection on MCPServer while preserving ResearchCall parsing")
    func adapterApplyPathContainment() async throws {
        let box = try Sandbox()
        defer { box.cleanup() }
        let engine = try await TinyModel.engine(.qwen3)
        let model = try TinyModel.make(.qwen3)
        let goodAdapter = box.adapters.appending(path: "good-adapter")
        let badAdapter = box.outside.appending(path: "bad-adapter")
        let linkAdapter = box.adapters.appending(path: "link-adapter")
        let notDir = box.adapters.appending(path: "file.txt")
        try Self.writeTinyLoRA(for: model, at: goodAdapter, seed: 7)
        try Self.writeTinyLoRA(for: model, at: badAdapter, seed: 8)
        try FileManager.default.createSymbolicLink(at: linkAdapter, withDestinationURL: goodAdapter)
        try Data("not a dir".utf8).write(to: notDir)

        #expect(try ResearchCall(.adapterApply, ["directory": "/a"]) == .adapter(.directory("/a"), gate: nil))
        #expect(throws: MCPFailure.self) {
            _ = try ResearchCall(.adapterApply, ["directory": "/a"]).validated(harnessRoots: [box.harness], adapterRoots: [box.adapters])
        }

        let capturer = OutputCapturer()
        let server = Self.makeServer(engine: engine, box: box, capturer: capturer)
        for badDir in [badAdapter.path, linkAdapter.path, notDir.path, "/tmp/nonexistent-adapter"] {
            let resp = try await Self.dispatch(server, name: "adapter_apply", arguments: ["directory": badDir], capturer: capturer)
            #expect(resp.contains("\"error\""), "\(badDir): \(resp)")
        }

        let okResp = try await Self.dispatch(server, name: "adapter_apply", arguments: ["directory": goodAdapter.path], capturer: capturer)
        #expect(okResp.contains("\"result\"") && !okResp.contains("\"error\""), "\(okResp)")
    }
}
