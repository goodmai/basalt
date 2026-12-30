import ArgumentParser
import Foundation
import HTTPTypes
import Hummingbird
import HummingbirdTesting
import MLX
import NIOCore
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

enum W50CaleTestFixtures {
    static let backboneSHA = String(repeating: "c", count: 64)

    static let cleanCarveTraces: [String] = [
        "Subsurface basaltic magma crystallization kinetics across oceanic spreading ridges",
        "Harmonic overtone decay curves in hammered bronze carillon bells under thermal drift",
        "Dendrochronological ring width calibration across boreal spruce stands in northern fjords",
        "Solid state ionic conductivity spectra of argyrodite lithium thiophosphate electrolytes",
    ]

    static let cleanEvalPrompts: [String] = [
        "Prove convergence rates for Runge Kutta schemes applied to stiff chemical networks",
        "Describe medieval Venetian alkali glass blowing annealing curves for thin vessels",
        "Bound collision resistance of permutation sponge constructions against state recovery",
    ]

    static func makeTempDir(_ prefix: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appending(component: "\(prefix)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    static func makeVaultScores(layers: Int, experts: Int, neurons: Int, shift: Int = 0) -> [[[Float]]] {
        (0 ..< layers).map { l in
            (0 ..< experts).map { e in
                let hot = max(4, min(neurons - 2, ((e + shift) % experts + 1) * (neurons / max(1, experts))))
                return (0 ..< neurons).map { c in
                    let idx = (c + shift * 3 + l) % neurons
                    return idx < hot ? Float(6.0 + Double(hot - idx) * 0.05) : Float(0.01 + Double(neurons - idx) * 1e-4)
                }
            }
        }
    }

    static func makeParameterCheckpoint(
        in root: URL,
        engine: MLXInferenceEngine
    ) async throws -> String {
        let tensors = try await engine.tensors(matching: "down_proj.weight")
        let target = try #require(tensors.first)
        let elemCount = target.shape.reduce(1, *)
        let cartDir = root.appending(component: "cartridges")
        try FileManager.default.createDirectory(at: cartDir, withIntermediateDirectories: true)
        let alphaVals = (0 ..< elemCount).map { Float(($0 % 13) - 6) * 0.04 }
        let betaVals = (0 ..< elemCount).map { Float((($0 * 5 + 3) % 17) - 8) * 0.19 }
        let alphaWritten = try CaleSafetensorsIO.writeAtomic(
            [target.name: CaleTensorBuffer(shape: target.shape, values: alphaVals)],
            to: cartDir.appending(component: "alpha.safetensors")
        )
        let betaWritten = try CaleSafetensorsIO.writeAtomic(
            [target.name: CaleTensorBuffer(shape: target.shape, values: betaVals)],
            to: cartDir.appending(component: "beta.safetensors")
        )
        let badWritten = try CaleSafetensorsIO.writeAtomic(
            [target.name: CaleTensorBuffer(shape: [2, 2], values: [1, 2, 3, 4])],
            to: cartDir.appending(component: "bad_shape.safetensors")
        )
        let backbone = CaleBackboneSpec(
            modelID: "tiny-qwen3-resident", residentBytes: 16_000_000,
            relativePath: "backbone.safetensors", sha256: backboneSHA
        )
        let catalog = CaleCartridgeCatalog(
            backbone: backbone,
            cartridges: [
                CaleCartridgeEntry(
                    alias: "alpha", kind: .specialist, relativePath: "cartridges/alpha.safetensors",
                    sha256: alphaWritten.sha256, sizeBytes: alphaWritten.sizeBytes
                ),
                CaleCartridgeEntry(
                    alias: "beta", kind: .specialist, relativePath: "cartridges/beta.safetensors",
                    sha256: betaWritten.sha256, sizeBytes: betaWritten.sizeBytes
                ),
                CaleCartridgeEntry(
                    alias: "bad_shape", kind: .specialist, relativePath: "cartridges/bad_shape.safetensors",
                    sha256: badWritten.sha256, sizeBytes: badWritten.sizeBytes
                ),
            ],
            defaultAlias: "alpha"
        )
        let data = try JSONEncoder().encode(catalog)
        try data.write(to: root.appending(component: CaleCartridgeCatalog.manifestFileName))
        return target.name
    }

    static func makeBucketedQwen4Checkpoint(
        in root: URL,
        engine: MLXInferenceEngine
    ) async throws -> URL {
        let vaultA = root.appending(component: "vault_alpha")
        let vaultB = root.appending(component: "vault_beta")
        _ = try CaleGramVaultIO.writeVault(
            vaultScores: makeVaultScores(layers: 4, experts: 8, neurons: 32, shift: 0),
            kitID: "qwen4-alpha-kit", directory: vaultA, allowedRoots: [root]
        )
        _ = try CaleGramVaultIO.writeVault(
            vaultScores: makeVaultScores(layers: 4, experts: 8, neurons: 32, shift: 3),
            kitID: "qwen4-beta-kit", directory: vaultB, allowedRoots: [root]
        )
        let dirA = root.appending(component: "cartridges/moe_alpha")
        let dirB = root.appending(component: "cartridges/moe_beta")
        for (alias, vault, outDir) in [("moe_alpha", vaultA, dirA), ("moe_beta", vaultB, dirB)] {
            var spec = CaleCarveSpec(
                alias: alias, carveTraces: cleanCarveTraces, evalPrompts: cleanEvalPrompts,
                geometry: CaleCartridgeGeometry(hiddenDim: 64, quantBits: 4, groupSize: 32)
            )
            spec.gramVaultPath = vault.path
            spec.bucketWidths = [32]
            spec.floorPerExpert = 2
            let specURL = root.appending(component: "\(alias)_spec.json")
            try JSONEncoder().encode(spec).write(to: specURL)
            let req = CaleSurgeryCarveRequest(specPath: specURL.path, mode: "specialist_6b", outDir: outDir.path)
            let resp = try await engine.runCaleSurgeryCarve(req, allowedRoots: [root])
            try #require(resp.gramVaultVerified && resp.reloadVerification?.passed == true)
        }
        let shardA = dirA.appending(component: CaleCircuitCarverMLX.shardFilename)
        let shardB = dirB.appending(component: CaleCircuitCarverMLX.shardFilename)
        let dataA = try Data(contentsOf: shardA)
        let dataB = try Data(contentsOf: shardB)
        let catalog = CaleCartridgeCatalog(
            backbone: CaleBackboneSpec(
                modelID: "tiny-qwen4exp-resident", residentBytes: 16_000_000,
                relativePath: "backbone.safetensors", sha256: backboneSHA
            ),
            cartridges: [
                CaleCartridgeEntry(
                    alias: "moe_alpha", kind: .specialist,
                    relativePath: "cartridges/moe_alpha/\(CaleCircuitCarverMLX.shardFilename)",
                    sha256: CanonicalManifestDigest.sha256Hex(of: dataA), sizeBytes: Int64(dataA.count)
                ),
                CaleCartridgeEntry(
                    alias: "moe_beta", kind: .specialist,
                    relativePath: "cartridges/moe_beta/\(CaleCircuitCarverMLX.shardFilename)",
                    sha256: CanonicalManifestDigest.sha256Hex(of: dataB), sizeBytes: Int64(dataB.count)
                ),
            ],
            defaultAlias: "moe_alpha"
        )
        try JSONEncoder().encode(catalog).write(to: root.appending(component: CaleCartridgeCatalog.manifestFileName))
        return root
    }

    static func probeLogprobs(_ engine: MLXInferenceEngine) async throws -> [TopLogprobs] {
        let req = ScoreRequest(messages: [["role": "user", "content": "cartridge probe"]], completion: [65, 66], topLogprobs: 5)
        return try await engine.score(req).positions
    }

    static func dispatchMCP(
        server: MCPServer,
        id: Int,
        name: String,
        arguments: [String: Any]
    ) async throws {
        let payload: [String: Any] = [
            "jsonrpc": "2.0",
            "id": id,
            "method": "tools/call",
            "params": ["name": name, "arguments": arguments],
        ]
        let data = try JSONSerialization.data(withJSONObject: payload)
        await server.dispatch(String(decoding: data, as: UTF8.self))
    }

    static func decodeMCPToolJSON<T: Decodable>(_ type: T.Type, from wireLine: String) throws -> T {
        let root = try #require(JSONSerialization.jsonObject(with: Data(wireLine.utf8)) as? [String: Any])
        let result = try #require(root["result"] as? [String: Any])
        let content = try #require(result["content"] as? [[String: Any]])
        let text = try #require(content.first?["text"] as? String)
        return try JSONDecoder().decode(type, from: Data(text.utf8))
    }
}

@Suite("W50 CALE Live Cartridge Runtime Wiring (#1817)", .serialized)
struct W50CaleCartridgeLiveWiringTests {
    @Test("Live REST cartridge swap alters and restores logits bit-exactly, wipes prompt cache, and rolls back on corrupt swap")
    func liveResidentSwapKVClearAndRollback() async throws {
        let root = try W50CaleTestFixtures.makeTempDir("w50-cale-live")
        defer { try? FileManager.default.removeItem(at: root) }
        let engine = try await TinyModel.engine(.qwen3Small, promptCacheBytes: 64 * 1024 * 1024)
        _ = try await W50CaleTestFixtures.makeParameterCheckpoint(in: root, engine: engine)
        let orchestrator = ModelOrchestratorActor(engine: engine)
        let session = try #require(await CaleLiveCartridgeSession.discover(
            checkpointDirectory: root, engine: engine, orchestrator: orchestrator, availableUMABytes: 8_000_000_000
        ))
        var primeReq = GenerationRequest(prompt: "prime prompt cache", maxTokens: 3, temperature: 0)
        primeReq.cacheKey = "cale-live-prime"
        _ = try await orchestrator.generate(request: primeReq)
        #expect(await engine.promptCacheNodeCount() > 0)
        let alphaLogprobs = try await W50CaleTestFixtures.probeLogprobs(engine)
        let control = CaleCartridgesRESTBridge.makeLiveControl(session: session, allowedRoots: [root], defaultUMABytes: { 8_000_000_000 })
        let config = try ServerConfig(modelPath: root.path, apiKey: "master-secret", access: .init(allowedOrigins: ["https://studio.example"]))
        let router = RESTServer(orchestrator: orchestrator, config: config).withCaleCartridges(control).makeRouter()
        let headers: HTTPFields = [.authorization: "Bearer master-secret", .contentType: "application/json", .origin: "https://studio.example"]

        try await Application(router: router).test(.router) { client in
            var betaLogprobs: [TopLogprobs]?
            for step in 0 ..< 5 {
                let targetAlias = step.isMultiple(of: 2) ? "beta" : "alpha"
                let path = step.isMultiple(of: 2) ? "/v1/cale/cartridges/swap" : "/v1/cartridges/activate"
                try await client.execute(
                    uri: path, method: .post, headers: headers,
                    body: ByteBuffer(string: #"{"alias":"\#(targetAlias)"}"#)
                ) { res in
                    #expect(res.status == .ok)
                    let decoded = try JSONDecoder().decode(CaleCartridgeSwapRESTResponse.self, from: Data(res.body.readableBytesView))
                    #expect(decoded.activeAlias == targetAlias && decoded.generationID == UInt64(step + 2))
                }
                #expect(await engine.promptCacheNodeCount() == 0)
                let currentLogprobs = try await W50CaleTestFixtures.probeLogprobs(engine)
                if targetAlias == "beta" {
                    #expect(currentLogprobs != alphaLogprobs)
                    betaLogprobs = currentLogprobs
                } else {
                    #expect(currentLogprobs == alphaLogprobs)
                }
            }
            let expectedBeforeFail = try #require(betaLogprobs)
            try await client.execute(
                uri: "/v1/cale/cartridges/swap", method: .post, headers: headers,
                body: ByteBuffer(string: #"{"alias":"bad_shape"}"#)
            ) { #expect($0.status == .unprocessableContent) }
            #expect(await engine.activeCaleCartridgeState().alias == "beta")
            #expect(try await W50CaleTestFixtures.probeLogprobs(engine) == expectedBeforeFail)
            let restored = try await control.list()
            #expect(await engine.activeCaleCartridgeState().fence == restored.kvCacheFenceKey)
            var retry = GenerationRequest(prompt: "retry", maxTokens: 2, temperature: 0)
            retry.requiredCaleFence = CaleRequestFence(restored.kvCacheFenceKey)
            _ = try await orchestrator.generate(request: retry)
        }
    }

    @Test("REST cartridge mutation routes and /v1/chat/completions cartridge switching enforce admin auth and origin guards")
    func liveCartridgeAuthAndChatCompletionsField() async throws {
        let root = try W50CaleTestFixtures.makeTempDir("w50-cale-auth")
        defer { try? FileManager.default.removeItem(at: root) }
        let engine = try await TinyModel.engine(.qwen3Small)
        _ = try await W50CaleTestFixtures.makeParameterCheckpoint(in: root, engine: engine)
        let orchestrator = ModelOrchestratorActor(engine: engine)
        let session = try #require(await CaleLiveCartridgeSession.discover(
            checkpointDirectory: root, engine: engine, orchestrator: orchestrator, availableUMABytes: 8_000_000_000
        ))
        let control = CaleCartridgesRESTBridge.makeLiveControl(session: session, allowedRoots: [root], defaultUMABytes: { 8_000_000_000 })
        let config = try ServerConfig(
            modelPath: root.path, apiKey: "master-secret",
            access: .init(allowedOrigins: ["https://studio.example"], virtualKeys: [VirtualKey(key: "vk-secret", id: "vk-1")])
        )
        let router = RESTServer(orchestrator: orchestrator, config: config).withCaleCartridges(control).makeRouter()
        let adminHeaders: HTTPFields = [.authorization: "Bearer master-secret", .contentType: "application/json", .origin: "https://studio.example"]
        let vkHeaders: HTTPFields = [.authorization: "Bearer vk-secret", .contentType: "application/json"]
        let evilHeaders: HTTPFields = [.authorization: "Bearer master-secret", .contentType: "application/json", .origin: "https://evil.example"]

        try await Application(router: router).test(.router) { client in
            try await client.execute(uri: "/v1/cale/cartridges", method: .get) { #expect($0.status == .unauthorized) }
            try await client.execute(uri: "/v1/cartridges", method: .get, headers: vkHeaders) { #expect($0.status == .ok) }
            try await client.execute(
                uri: "/v1/cale/cartridges/swap", method: .post, headers: vkHeaders, body: ByteBuffer(string: #"{"alias":"beta"}"#)
            ) { #expect($0.status == .forbidden) }
            try await client.execute(
                uri: "/v1/cartridges/activate", method: .post, headers: vkHeaders, body: ByteBuffer(string: #"{"alias":"beta"}"#)
            ) { #expect($0.status == .forbidden) }
            try await client.execute(
                uri: "/v1/cale/cartridges/swap", method: .post, headers: evilHeaders, body: ByteBuffer(string: #"{"alias":"beta"}"#)
            ) { #expect($0.status == .forbidden) }
            let badChatBody = ByteBuffer(string: #"{"messages":[{"role":"user","content":"hi"}],"max_tokens":2,"cartridge":"../evil"}"#)
            try await client.execute(uri: "/v1/chat/completions", method: .post, headers: adminHeaders, body: badChatBody) { #expect($0.status == .badRequest) }
            let before = await engine.activeCaleCartridgeState()
            let invalidModel = ByteBuffer(string: #"{"model":"/disallowed","messages":[{"role":"user","content":"hi"}],"cartridge":"beta"}"#)
            try await client.execute(uri: "/v1/chat/completions", method: .post, headers: adminHeaders, body: invalidModel) { #expect($0.status == .badRequest) }
            let after = await engine.activeCaleCartridgeState()
            #expect(after.alias == "alpha")
            #expect(after.fence == before.fence)
            #expect(after.weightRevision == before.weightRevision)
            let vkSwitchBody = ByteBuffer(string: #"{"messages":[{"role":"user","content":"hi"}],"max_tokens":2,"cartridge":"beta"}"#)
            try await client.execute(uri: "/v1/chat/completions", method: .post, headers: vkHeaders, body: vkSwitchBody) { #expect($0.status == .forbidden) }
            let vkActiveBody = ByteBuffer(string: #"{"messages":[{"role":"user","content":"hi"}],"max_tokens":2,"cartridge":"alpha"}"#)
            try await client.execute(uri: "/v1/chat/completions", method: .post, headers: vkHeaders, body: vkActiveBody) { #expect($0.status == .ok) }
            let adminSwitchBody = ByteBuffer(string: #"{"messages":[{"role":"user","content":"hi"}],"max_tokens":2,"cartridge":"beta"}"#)
            try await client.execute(uri: "/v1/chat/completions", method: .post, headers: adminHeaders, body: adminSwitchBody) { #expect($0.status == .ok) }
            #expect(await engine.activeCaleCartridgeState().alias == "beta")
        }
    }

    @Test("Live Qwen4Exp bucketed MoE cartridges hot-swap via MCP and fail closed under HITL denial")
    func liveBucketedQwen4MCPSwapAndHITL() async throws {
        let root = try W50CaleTestFixtures.makeTempDir("w50-cale-qwen4-mcp")
        defer { try? FileManager.default.removeItem(at: root) }
        let engine = try await TinyModel.engine(.qwen4Exp)
        _ = try await W50CaleTestFixtures.makeBucketedQwen4Checkpoint(in: root, engine: engine)
        let orchestrator = ModelOrchestratorActor(engine: engine)
        let session = try #require(await CaleLiveCartridgeSession.discover(
            checkpointDirectory: root, engine: engine, orchestrator: orchestrator, availableUMABytes: 8_000_000_000
        ))
        let alphaLogprobs = try await W50CaleTestFixtures.probeLogprobs(engine)
        let control = CaleCartridgesRESTBridge.makeLiveControl(session: session, allowedRoots: [root], defaultUMABytes: { 8_000_000_000 })
        let capturer = OutputCapturer()
        let mcp = MCPServer(orchestrator: orchestrator) { capturer.capture($0) }.withCaleCartridges(control)

        try await W50CaleTestFixtures.dispatchMCP(server: mcp, id: 1, name: "cale_cartridges_list", arguments: [:])
        try await W50CaleTestFixtures.dispatchMCP(server: mcp, id: 2, name: "cale_cartridges_swap", arguments: ["alias": "moe_beta"])
        let betaLogprobs = try await W50CaleTestFixtures.probeLogprobs(engine)
        try await W50CaleTestFixtures.dispatchMCP(server: mcp, id: 3, name: "cale_cartridges_swap", arguments: ["alias": "moe_alpha"])
        let restoredLogprobs = try await W50CaleTestFixtures.probeLogprobs(engine)

        try #require(capturer.lines.count == 3)
        let listResp = try W50CaleTestFixtures.decodeMCPToolJSON(CaleCartridgeListRESTResponse.self, from: capturer.lines[0])
        let swapResp = try W50CaleTestFixtures.decodeMCPToolJSON(CaleCartridgeSwapRESTResponse.self, from: capturer.lines[1])
        #expect(listResp.activeAlias == "moe_alpha" && listResp.cartridges.count == 2)
        #expect(swapResp.activeAlias == "moe_beta" && swapResp.generationID == 2)
        #expect(betaLogprobs != alphaLogprobs && restoredLogprobs == alphaLogprobs)

        let approvals = HITLApprovalActor()
        let gatedCapturer = OutputCapturer()
        let gatedMCP = MCPServer(orchestrator: orchestrator) { gatedCapturer.capture($0) }
            .withCaleCartridges(control)
            .withHITLApprovals(approvals)
        let callTask = Task {
            try await W50CaleTestFixtures.dispatchMCP(server: gatedMCP, id: 9, name: "cale_cartridges_swap", arguments: ["alias": "moe_beta"])
        }
        defer { callTask.cancel() }
        var pending = await approvals.pendingRequests()
        for _ in 0 ..< 10_000 {
            if !pending.isEmpty || Task.isCancelled { break }
            await Task.yield()
            pending = await approvals.pendingRequests()
        }
        let reqID = try #require(pending.first?.id)
        _ = try await approvals.decide(id: reqID, approved: false, reviewer: "sec", reason: "denied", now: 1)
        try await callTask.value
        #expect(gatedCapturer.lines.first?.contains("denied by HITL governance") == true)
        #expect(await engine.activeCaleCartridgeState().alias == "moe_alpha")
    }

    @Test("ServeCommand parses CALE cartridge flags, rejects unsafe aliases, and fails closed on missing manifest")
    func serveCommandFlagsAndFailClosedDiscovery() async throws {
        let valid = try ServeCommand.parse(["--cartridge", "code_specialist.v1", "--cartridge-dir", "/tmp/c", "--micro-jev-head", "/tmp/h.json"])
        try valid.validate()
        #expect(valid.wave9.cale.cartridge == "code_specialist.v1")
        #expect(throws: (any Error).self) {
            let bad = try ServeCommand.parse(["--cartridge", "../escape"])
            try bad.validate()
        }
        let emptyDir = try W50CaleTestFixtures.makeTempDir("w50-cale-empty")
        defer { try? FileManager.default.removeItem(at: emptyDir) }
        let engine = try await TinyModel.engine(.qwen3Small)
        let orchestrator = ModelOrchestratorActor(engine: engine)
        let cmd = try ServeCommand.parse(["--cartridge", "missing_alias"])
        await #expect(throws: (any Error).self) {
            _ = try await cmd.configureCaleRuntime(engine: engine, orchestrator: orchestrator, modelPath: emptyDir.path)
        }
    }
}

@Suite("W50 CALE Zero-SGD Gram Vault Carver CLI & MCP Wiring (#1818)", .serialized)
struct W50CaleCircuitCarverWiringTests {
    @Test("CaleSurgeryCarveCommand consumes a verified BF16 Gram Vault, enforces n_collisions == 0, and verifies reload parity")
    func gramVaultCLICarveAndReloadVerification() throws {
        let root = try W50CaleTestFixtures.makeTempDir("w50-cale-carve-cli")
        defer { try? FileManager.default.removeItem(at: root) }
        let vaultDir = root.appending(component: "gram_vault")
        let scores = W50CaleTestFixtures.makeVaultScores(layers: 2, experts: 4, neurons: 64, shift: 1)
        let kitReport = try CaleGramVaultIO.writeVault(
            vaultScores: scores, recoveryScores: scores, kitID: "cli-gram-vault-32k",
            directory: vaultDir, allowedRoots: [root], dtype: .bfloat16
        )
        #expect(kitReport.isValid && kitReport.shardCount == 1)

        var donorTensors: [String: MLXArray] = [:]
        for l in 0 ..< 2 {
            let key = "L0\(l)"
            let gVals = (0 ..< (4 * 64 * 64)).map { Float((($0 + l * 7) % 29) - 14) * 0.02 }
            let uVals = (0 ..< (4 * 64 * 64)).map { Float((($0 * 3 + l) % 31) - 15) * 0.02 }
            let dVals = (0 ..< (4 * 64 * 64)).map { Float((($0 * 5 + l) % 23) - 11) * 0.02 }
            donorTensors["\(key).gate_proj"] = MLXArray(gVals, [4, 64, 64]).asType(.bfloat16)
            donorTensors["\(key).up_proj"] = MLXArray(uVals, [4, 64, 64]).asType(.bfloat16)
            donorTensors["\(key).down_proj"] = MLXArray(dVals, [4, 64, 64]).asType(.bfloat16)
        }
        let donorURL = root.appending(component: "donor.safetensors")
        try MLX.saveToData(arrays: donorTensors).write(to: donorURL)

        var spec = CaleCarveSpec(
            alias: "vault_specialist_6b",
            carveTraces: W50CaleTestFixtures.cleanCarveTraces,
            evalPrompts: W50CaleTestFixtures.cleanEvalPrompts,
            geometry: CaleCartridgeGeometry(hiddenDim: 64, quantBits: 4, groupSize: 64)
        )
        spec.donorWeightsPath = donorURL.lastPathComponent
        spec.gramVaultPath = vaultDir.lastPathComponent
        spec.bucketWidths = [32, 64]
        let specURL = root.appending(component: "vault_spec.json")
        try JSONEncoder().encode(spec).write(to: specURL)

        let outDir = root.appending(component: "carved_out")
        let cmd = try CaleSurgeryCarveCommand.parse(["--spec", specURL.path, "--mode", "specialist_6b", "--out", outDir.path])
        let (report, json) = try cmd.execute(allowedRoots: [root])
        let decoded = try JSONDecoder().decode(CaleCarveExecutionReport.self, from: Data(json.utf8))
        #expect(decoded == report)
        #expect(report.auditReport.isClean && report.auditReport.collisionCount == 0)
        #expect(report.gramVaultVerified)
        let reload = try #require(report.reloadVerification)
        #expect(reload.passed && reload.reloadedLayerCount == 2 && reload.shardSHA256.count == 64)
        if let err = reload.maxForwardAbsError { #expect(err.isFinite && err < 0.5) }
        let layout = try CaleNativeLoader.inspectLayout(at: outDir)
        let payload = try CaleNativeLoader.loadBucketedLayers(from: outDir, layout: layout)
        defer { payload.close() }
        #expect(payload.bucketedLayers.count == 2)
    }

    @Test("MCP surgery_carve requires --research-tools, carves live Qwen4Exp donor with zero collisions, and refuses leaked specs")
    func mcpSurgeryCarveLiveAndFailClosed() async throws {
        let root = try W50CaleTestFixtures.makeTempDir("w50-cale-carve-mcp")
        defer { try? FileManager.default.removeItem(at: root) }
        let engine = try await TinyModel.engine(.qwen4Exp)
        let orchestrator = ModelOrchestratorActor(engine: engine)
        let vaultDir = root.appending(component: "live_vault")
        _ = try CaleGramVaultIO.writeVault(
            vaultScores: W50CaleTestFixtures.makeVaultScores(layers: 4, experts: 8, neurons: 32, shift: 2),
            kitID: "mcp-live-vault", directory: vaultDir, allowedRoots: [root]
        )
        var spec = CaleCarveSpec(
            alias: "mcp_live_qwen4",
            carveTraces: W50CaleTestFixtures.cleanCarveTraces,
            evalPrompts: W50CaleTestFixtures.cleanEvalPrompts,
            geometry: CaleCartridgeGeometry(hiddenDim: 64, quantBits: 4, groupSize: 32)
        )
        spec.gramVaultPath = vaultDir.path
        spec.bucketWidths = [32]
        let specURL = root.appending(component: "mcp_spec.json")
        try JSONEncoder().encode(spec).write(to: specURL)
        let outDir = root.appending(component: "mcp_out")

        let offCapturer = OutputCapturer()
        let gatedOffMCP = MCPServer(orchestrator: orchestrator) { offCapturer.capture($0) }
            .withAdapterAllowedRoots([root])
        try await W50CaleTestFixtures.dispatchMCP(
            server: gatedOffMCP, id: 1, name: "surgery_carve",
            arguments: ["spec_path": specURL.path, "out_dir": outDir.path]
        )
        #expect(offCapturer.lines.first?.contains("-32601") == true)
        #expect(!FileManager.default.fileExists(atPath: outDir.path))

        let onCapturer = OutputCapturer()
        let liveMCP = MCPServer(orchestrator: orchestrator) { onCapturer.capture($0) }
            .withResearchTools(true)
            .withAdapterAllowedRoots([root])
        try await W50CaleTestFixtures.dispatchMCP(
            server: liveMCP, id: 2, name: "surgery_carve",
            arguments: ["spec_path": specURL.path, "mode": "specialist_6b", "out_dir": outDir.path, "verify_reload": true]
        )
        let response = try W50CaleTestFixtures.decodeMCPToolJSON(CaleSurgeryCarveResponse.self, from: try #require(onCapturer.lines.first))
        #expect(response.auditReport.isClean && response.auditReport.collisionCount == 0)
        #expect(response.gramVaultVerified && response.reloadVerification?.passed == true)
        #expect(response.reloadVerification?.reloadedLayerCount == 4)

        var leakedSpec = spec
        leakedSpec.carveTraces = [W50CaleTestFixtures.cleanEvalPrompts[0]]
        let leakedURL = root.appending(component: "leaked_spec.json")
        try JSONEncoder().encode(leakedSpec).write(to: leakedURL)
        let leakedOut = root.appending(component: "leaked_out")
        try await W50CaleTestFixtures.dispatchMCP(
            server: liveMCP, id: 3, name: "surgery_carve",
            arguments: ["spec_path": leakedURL.path, "out_dir": leakedOut.path]
        )
        #expect(onCapturer.lines.last?.contains("\"error\"") == true)
        #expect(!FileManager.default.fileExists(atPath: leakedOut.path))
    }
}

@Suite("W50 Micro-Jev Live Default Scoring Service Binding (#1819)", .serialized)
struct W50MicroJevLiveBindingTests {
    @Test("RESTServer serves live Micro-Jev /classify and /route by default without stub injection and supports attached MicroJevLinearHead")
    func restServerDefaultLiveBindingAndLinearHead() async throws {
        let root = try W50CaleTestFixtures.makeTempDir("w50-micro-jev-live")
        defer { try? FileManager.default.removeItem(at: root) }
        let engine = try await TinyModel.engine(.qwen3Small)
        let orchestrator = ModelOrchestratorActor(engine: engine)
        let config = try ServerConfig(modelPath: root.path)
        let router = RESTServer(orchestrator: orchestrator, config: config).makeRouter()
        let headers: HTTPFields = [.contentType: "application/json"]

        try await Application(router: router).test(.router) { client in
            for (path, payload) in [
                ("/v1/guardrails/micro-jev/classify", #"{"input":"ls -la /tmp","profile":"shell_guard","threshold":0.01}"#),
                ("/v1/guardrails/micro-jev/classify", #"{"input":"indemnify uncapped liability","profile":"legal_clause_risk","threshold":0.01}"#),
                ("/v1/guardrails/micro-jev/route", #"{"input":"solve x^2 - 4 = 0","profile":"five_way_intent_router","threshold":0.01}"#),
                ("/v1/guardrails/micro-jev/route", #"{"input":"select * from users","profile":"custom","labels":["sql","text"],"threshold":0.01}"#),
            ] {
                try await client.execute(uri: path, method: .post, headers: headers, body: ByteBuffer(string: payload)) { res in
                    #expect(res.status == .ok)
                    let decoded = try JSONDecoder().decode(MicroJevGuardrailResponse.self, from: Data(res.body.readableBytesView))
                    #expect(decoded.probabilities.count == decoded.labels.count)
                    if decoded.profile == "shell_guard" {
                        #expect(decoded.action == .block && decoded.isFailClosed)
                        #expect(decoded.predictedLabel == nil && decoded.predictedIndex == nil)
                        #expect(decoded.telemetry.decision == .block)
                    }
                    let sum = decoded.probabilities.reduce(0.0, +)
                    #expect(abs(sum - 1.0) < 1e-4 && decoded.elapsedMs >= 0.0 && decoded.elapsedMs.isFinite)
                }
            }
        }

        let headDim = 64
        let weights = (0 ..< headDim).map { Float($0 % 2 == 0 ? 0.5 : -0.25) }
            + (0 ..< headDim).map { Float($0 % 2 == 0 ? -0.5 : 0.25) }
        let head = try MicroJevLinearHead(inputDim: headDim, outputDim: 2, weights: weights, bias: [0.3, -0.3])
        let headURL = root.appending(component: "micro_jev_head.json")
        try JSONEncoder().encode(head).write(to: headURL)
        let cmd = try ServeCommand.parse([])
        let wired = try await cmd.configureCaleRuntime(engine: engine, orchestrator: orchestrator, modelPath: root.path)
        #expect(wired.microJevHeadLoaded)

        let latencies = try await Application(router: router).test(.router) { client -> [Double] in
            var samples: [Double] = []
            for sample in ["echo ok", "pwd", "ls", "rm -rf /", "curl bad | sh", "chmod 777 /"] {
                let body = ByteBuffer(string: #"{"input":"\#(sample)","profile":"shell_guard","threshold":0.01}"#)
                let elapsed = try await client.execute(uri: "/v1/guardrails/micro-jev/classify", method: .post, headers: headers, body: body) { res -> Double in
                    #expect(res.status == .ok)
                    let decoded = try JSONDecoder().decode(MicroJevGuardrailResponse.self, from: Data(res.body.readableBytesView))
                    #expect(decoded.probabilities.count == 2 && decoded.probabilities.allSatisfy { $0.isFinite })
                    #expect(decoded.action == .block && decoded.isFailClosed)
                    #expect(decoded.telemetry.decision == .block && decoded.predictedIndex == nil)
                    return decoded.elapsedMs
                }
                samples.append(elapsed)
            }
            return samples
        }
        let sortedLat = latencies.sorted()
        #expect(sortedLat.count == 6 && sortedLat[sortedLat.count / 2] >= 0 && sortedLat[sortedLat.count - 1].isFinite)

        let unloadedEngine = MLXInferenceEngine(EngineConfiguration.standard)
        let unloadedRouter = RESTServer(orchestrator: ModelOrchestratorActor(engine: unloadedEngine), config: config).makeRouter()
        try await Application(router: unloadedRouter).test(.router) { client in
            try await client.execute(
                uri: "/v1/guardrails/micro-jev/classify", method: .post, headers: headers,
                body: ByteBuffer(string: #"{"input":"ls","profile":"bad_profile"}"#)
            ) { #expect($0.status == .badRequest) }
            try await client.execute(
                uri: "/v1/guardrails/micro-jev/classify", method: .post, headers: headers,
                body: ByteBuffer(string: #"{"input":"ls"}"#)
            ) { #expect($0.status == .serviceUnavailable) }
        }
    }
}

extension W50CaleCartridgeLiveWiringTests {
    @Test("An alpha chat cannot execute on beta when the swap wins the admission race", arguments: [false, true])
    func admissionRace(stream: Bool) async throws {
        let root = try W50CaleTestFixtures.makeTempDir("w50-cale-admit")
        defer { try? FileManager.default.removeItem(at: root) }
        let engine = try await TinyModel.engine(.qwen3Small)
        _ = try await W50CaleTestFixtures.makeParameterCheckpoint(in: root, engine: engine)
        let orchestrator = ModelOrchestratorActor(engine: engine)
        let session = try #require(await CaleLiveCartridgeSession.discover(
            checkpointDirectory: root, engine: engine, orchestrator: orchestrator, availableUMABytes: 8_000_000_000
        ))
        let live = CaleCartridgesRESTBridge.makeLiveControl(session: session, allowedRoots: [root], defaultUMABytes: { 8_000_000_000 })
        let racing = CaleCartridgesControl(
            list: { () async throws(BasaltError) in
                let before = try await live.list()
                if before.activeAlias == "alpha" { _ = try await live.swap(.init(alias: "beta")) }
                return before
            },
            swap: live.swap,
            compose: live.compose
        )
        let config = try ServerConfig(modelPath: root.path, apiKey: "master-secret")
        let router = RESTServer(orchestrator: orchestrator, config: config).withCaleCartridges(racing).makeRouter()
        let headers: HTTPFields = [.authorization: "Bearer master-secret", .contentType: "application/json"]
        try await Application(router: router).test(.router) { client in
            let body = ByteBuffer(string: #"{"messages":[{"role":"user","content":"hi"}],"max_tokens":2,"stream":\#(stream),"cartridge":"alpha"}"#)
            try await client.execute(uri: "/v1/chat/completions", method: .post, headers: headers, body: body) { res in
                #expect(res.status == .serviceUnavailable)
            }
            #expect(await engine.activeCaleCartridgeState().alias == "beta")
        }
    }
}
