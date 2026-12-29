import ArgumentParser
import BasaltCLI
import BasaltCore
import BasaltInference
@testable import BasaltServer
import Darwin
import Foundation
import HTTPTypes
import Hummingbird
import HummingbirdTesting
import NIOCore
import Testing

private actor MaintenanceRecorder {
    var traceInvalidations = 0
    var memoryCacheClears = 0

    func recordTraceInvalidation() { traceInvalidations += 1 }
    func recordMemoryCacheClear() { memoryCacheClears += 1 }
}

private actor SwapGate {
    private var arrivedContinuation: CheckedContinuation<Void, Never>?
    private var releaseContinuation: CheckedContinuation<Void, Never>?
    private var arrived = false
    private var released = false

    func waitUntilArrived() async {
        if arrived { return }
        await withCheckedContinuation { continuation in arrivedContinuation = continuation }
    }

    func markArrivedAndWaitForRelease() async throws {
        arrived = true
        arrivedContinuation?.resume()
        arrivedContinuation = nil
        if !released {
            await withCheckedContinuation { continuation in releaseContinuation = continuation }
        }
        try Task.checkCancellation()
    }

    func pauseFirstMaintenance() async {
        guard !arrived else { return }
        try? await markArrivedAndWaitForRelease()
    }

    func release() {
        released = true
        releaseContinuation?.resume()
        releaseContinuation = nil
    }
}

private struct StubCartridgesHTTPTransport: CaleCartridgesHTTPTransport {
    let handler: @Sendable (String, URL, [String: String], Data?) async throws -> CaleCartridgesHTTPResponse

    func send(
        method: String, url: URL, headers: [String: String], body: Data?
    ) async throws -> CaleCartridgesHTTPResponse {
        try await handler(method, url, headers, body)
    }
}

@Suite("W49 CALE Hot-Swappable Cartridge Manager, Algebra Composition, REST Controller & CLI (#1817)")
struct W49CaleCartridgeRuntimeTests {
    static let backboneSHA = String(repeating: "a", count: 64)

    static func makeTempWorkspace() throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appending(path: "cale-w49-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    static func makeCatalogFixture(
        in root: URL,
        lhsTensors: [String: CaleTensorBuffer]? = nil,
        rhsTensors: [String: CaleTensorBuffer]? = nil,
        specialistDeclaredBytes: Int64? = nil
    ) throws -> CaleCartridgeCatalog {
        let dir = root.appending(path: "cartridges")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let defaultLHS = lhsTensors ?? [
            "w.gate": CaleTensorBuffer(shape: [2, 2], values: [1.0, 0.0, 2.0, -3.0]),
            "w.down": CaleTensorBuffer(shape: [4], values: [0.5, -1.5, 2.5, 0.25]),
        ]
        let defaultRHS = rhsTensors ?? [
            "w.gate": CaleTensorBuffer(shape: [2, 2], values: [0.0, 1.0, -1.0, 5.0]),
            "w.down": CaleTensorBuffer(shape: [4], values: [1.5, 0.5, -0.5, 0.75]),
        ]
        let lhsWritten = try CaleSafetensorsIO.writeAtomic(defaultLHS, to: dir.appending(path: "micro-jev-math.safetensors"))
        let rhsWritten = try CaleSafetensorsIO.writeAtomic(defaultRHS, to: dir.appending(path: "code-specialist.safetensors"))
        let backbone = CaleBackboneSpec(
            modelID: "cale-1.94b-resident", residentBytes: 1_200_000_000,
            relativePath: "backbone/cale-1.94b.safetensors", sha256: backboneSHA
        )
        let micro = CaleCartridgeEntry(
            alias: "micro-jev-math", kind: .microJev, relativePath: "cartridges/micro-jev-math.safetensors",
            sha256: lhsWritten.sha256, sizeBytes: lhsWritten.sizeBytes, description: "Micro-Jev math"
        )
        let specialist = CaleCartridgeEntry(
            alias: "code_specialist.v1", kind: .specialist, relativePath: "cartridges/code-specialist.safetensors",
            sha256: rhsWritten.sha256, sizeBytes: specialistDeclaredBytes ?? rhsWritten.sizeBytes,
            description: "Coding specialist"
        )
        return CaleCartridgeCatalog(backbone: backbone, cartridges: [micro, specialist], defaultAlias: "micro-jev-math")
    }

    @Test("Actor swap increments generationID and epochs, verifies SHA-256 on disk, runs maintenance hooks, and records telemetry")
    func actorSwapEpochIncrementsAndTelemetry() async throws {
        let root = try Self.makeTempWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let catalog = try Self.makeCatalogFixture(in: root)
        let recorder = MaintenanceRecorder()
        let hooks = CaleCartridgeMaintenanceHooks(
            invalidateTraces: { await recorder.recordTraceInvalidation() },
            clearMemoryCache: { await recorder.recordMemoryCacheClear() }
        )
        let manager = try CaleCartridgeManager(catalog: catalog, cartridgeRoot: root, maintenance: hooks)

        let initial = await manager.listCartridges()
        #expect(initial.activeAlias == "micro-jev-math")
        #expect(initial.generationID == 0 && initial.swapEpoch == 0 && initial.promptCacheEpoch == 0)

        let first = try await manager.swap(alias: "code_specialist.v1", availableUMABytes: 8_000_000_000) { entry, url in
            #expect(entry.alias == "code_specialist.v1")
            #expect(url?.lastPathComponent == "code-specialist.safetensors")
        }
        #expect(first.previousAlias == "micro-jev-math" && first.activeAlias == "code_specialist.v1")
        #expect(first.generationID == 1 && first.swapEpoch == 1 && first.promptCacheEpoch == 1)
        #expect(first.traceInvalidated && first.memoryCacheCleared && first.budgetCheck.admitted)

        let second = try await manager.swap(
            alias: "micro-jev-math", availableUMABytes: 8_000_000_000, expectedGenerationID: 1
        ) { _, _ in }
        #expect(second.previousAlias == "code_specialist.v1" && second.activeAlias == "micro-jev-math")
        #expect(second.generationID == 2 && second.swapEpoch == 2 && second.promptCacheEpoch == 2)

        let after = await manager.listCartridges()
        let traceCount = await recorder.traceInvalidations
        let cacheCount = await recorder.memoryCacheClears
        #expect(after.generationID == 2 && after.telemetry.successfulSwaps == 2 && after.telemetry.failedSwaps == 0)
        #expect(traceCount == 2 && cacheCount == 2)
    }

    @Test("DJ-19 UMA budget refusal fails closed before mutating actor state or calling loader")
    func umaBudgetRefusalPreservesPriorCartridge() async throws {
        let root = try Self.makeTempWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let catalog = try Self.makeCatalogFixture(in: root, specialistDeclaredBytes: 4_800_000_000)
        let manager = try CaleCartridgeManager(catalog: catalog)
        let before = await manager.listCartridges()

        let loaderCalled = MaintenanceRecorder()
        let err = await #expect(throws: BasaltError.self) {
            _ = try await manager.swap(alias: "code_specialist.v1", availableUMABytes: 2_000_000_000) { _, _ in
                await loaderCalled.recordTraceInvalidation()
            }
        }
        if case .outOfMemory? = err { } else { Issue.record("Expected BasaltError.outOfMemory on tight UMA ceiling") }
        let callCount = await loaderCalled.traceInvalidations
        #expect(callCount == 0)

        let after = await manager.listCartridges()
        #expect(after.activeAlias == before.activeAlias)
        #expect(after.generationID == before.generationID && after.swapEpoch == before.swapEpoch)
        #expect(after.promptCacheEpoch == before.promptCacheEpoch && after.kvCacheFenceKey == before.kvCacheFenceKey)
        #expect(after.telemetry.budgetRefusals == 1 && after.telemetry.totalSwaps == 0)
    }

    @Test("DJ-6 failed swap and cancelled swap roll back inside cancellation shield keeping prior cartridge and generationID intact")
    func failedSwapRollbackAndConcurrencyRejection() async throws {
        let root = try Self.makeTempWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let catalog = try Self.makeCatalogFixture(in: root)
        let recorder = MaintenanceRecorder()
        let hooks = CaleCartridgeMaintenanceHooks(
            invalidateTraces: { await recorder.recordTraceInvalidation() },
            clearMemoryCache: { await recorder.recordMemoryCacheClear() }
        )
        let manager = try CaleCartridgeManager(catalog: catalog, cartridgeRoot: root, maintenance: hooks)

        let failedErr = await #expect(throws: BasaltError.self) {
            _ = try await manager.swap(alias: "code_specialist.v1", availableUMABytes: 8_000_000_000) { _, _ in
                throw BasaltError.weightsCorrupted(path: "code-specialist.safetensors", reason: "simulated load failure")
            }
        }
        if case .weightsCorrupted? = failedErr { } else { Issue.record("Expected weightsCorrupted error") }

        let afterFail = await manager.listCartridges()
        let tracesAfterFail = await recorder.traceInvalidations
        let clearsAfterFail = await recorder.memoryCacheClears
        #expect(afterFail.activeAlias == "micro-jev-math" && afterFail.generationID == 0 && !afterFail.isSwapping)
        #expect(afterFail.promptCacheEpoch == 2 && afterFail.telemetry.rollbacks == 1)
        #expect(tracesAfterFail == 1 && clearsAfterFail == 1)

        let gate = SwapGate()
        let swapTask = Task {
            try await manager.swap(alias: "code_specialist.v1", availableUMABytes: 8_000_000_000) { _, _ in
                try await gate.markArrivedAndWaitForRelease()
            }
        }
        await gate.waitUntilArrived()
        let concurrentErr = await #expect(throws: BasaltError.self) {
            _ = try await manager.swap(alias: "micro-jev-math", availableUMABytes: 8_000_000_000) { _, _ in }
        }
        if case .modelSwitching? = concurrentErr { } else { Issue.record("Expected modelSwitching during concurrent swap") }

        swapTask.cancel()
        await gate.release()
        _ = await #expect(throws: BasaltError.self) { _ = try await swapTask.value }

        let afterCancel = await manager.listCartridges()
        #expect(afterCancel.activeAlias == "micro-jev-math" && afterCancel.generationID == 0 && afterCancel.telemetry.rollbacks == 2)
        let recovered = try await manager.swap(alias: "code_specialist.v1", availableUMABytes: 8_000_000_000) { _, _ in }
        #expect(recovered.activeAlias == "code_specialist.v1" && recovered.generationID == 1)
    }
}

extension W49CaleCartridgeRuntimeTests {
    @Test("Algebraic composition round-trips add, subtract, average, ties, slerp, and orthogonal with exact SHA-256 verification")
    func algebraicCompositionCoreOpsRoundTrip() async throws {
        let root = try Self.makeTempWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let lhs = ["w": CaleTensorBuffer(shape: [2], values: [1.0, 0.0])]
        let rhs = ["w": CaleTensorBuffer(shape: [2], values: [0.0, 1.0])]
        let catalog = try Self.makeCatalogFixture(in: root, lhsTensors: lhs, rhsTensors: rhs)
        let manager = try CaleCartridgeManager(catalog: catalog, cartridgeRoot: root)
        let expectedByOp: [(CaleTensorComposeOperation, [Float])] = [
            (.add, [1.0, 1.0]), (.subtract, [1.0, -1.0]), (.average, [0.5, 0.5]),
            (.ties, [1.0, 1.0]), (.slerp, [Float(0.5.squareRoot()), Float(0.5.squareRoot())]), (.orthogonal, [1.0, 1.0]),
        ]
        let opts = CaleCartridgeComposeOptions(tiesDensity: 0.5, slerpT: 0.5)
        for (op, expected) in expectedByOp {
            let outDir = root.appending(path: "out-\(op.rawValue)")
            let receipt = try await manager.compose(
                lhsAlias: "micro-jev-math", rhsAlias: "code_specialist.v1",
                operation: op, outputDirectory: outDir, allowedRoots: [root], options: opts
            )
            let diskWeights = try Data(contentsOf: URL(fileURLWithPath: receipt.weightsPath))
            let diskManifest = try Data(contentsOf: URL(fileURLWithPath: receipt.manifestPath))
            #expect(CanonicalManifestDigest.sha256Hex(of: diskWeights) == receipt.weightsSHA256)
            #expect(CanonicalManifestDigest.sha256Hex(of: diskManifest) == receipt.manifestSHA256)
            let verifiedURL = try CaleCartridgeCatalog.parse(manifestData: diskManifest)
                .verifyCartridgeFile(forAlias: receipt.composedAlias, under: outDir)
            let tensor = try #require(try CaleSafetensorsIO.readFile(at: verifiedURL)["w"])
            #expect(tensor.shape == [2] && tensor.values.count == 2)
            for i in 0 ..< 2 { #expect(abs(tensor.values[i] - expected[i]) < 1e-5) }
        }
    }

    @Test("Orthogonal complement removes parallel component and dare-ties is deterministic across seeds")
    func orthogonalComplementAndDareTiesDeterminism() async throws {
        let root = try Self.makeTempWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let catalog = try Self.makeCatalogFixture(in: root)
        let manager = try CaleCartridgeManager(catalog: catalog, cartridgeRoot: root)

        let orthoTensors = try CaleCartridgeAlgebraCore.composeTensors(
            lhs: ["w": CaleTensorBuffer(shape: [3], values: [2.0, 0.0, 0.0])],
            rhs: ["w": CaleTensorBuffer(shape: [3], values: [5.0, 3.0, -4.0])],
            operation: .orthogonal
        )
        let orthoVals = try #require(orthoTensors["w"]?.values)
        #expect(abs(orthoVals[0] - 2.0) < 1e-5 && abs(orthoVals[1] - 3.0) < 1e-5 && abs(orthoVals[2] + 4.0) < 1e-5)

        let dareOpts = CaleCartridgeComposeOptions(tiesDensity: 1.0, dareDropRate: 0.25, seed: 777)
        let dare1 = try await manager.compose(
            lhsAlias: "micro-jev-math", rhsAlias: "code_specialist.v1",
            operation: .dareTies, outputDirectory: root.appending(path: "out-dare-1"), allowedRoots: [root], options: dareOpts
        )
        let dare2 = try await manager.compose(
            lhsAlias: "micro-jev-math", rhsAlias: "code_specialist.v1",
            operation: .dareTies, outputDirectory: root.appending(path: "out-dare-2"), allowedRoots: [root], options: dareOpts
        )
        #expect(dare1.weightsSHA256 == dare2.weightsSHA256)
    }

    @Test("DJ-16 compose enforces allowedRoots containment, symlink refusal, and mismatched tensor shape rejection")
    func composeContainmentAndValidationRefusals() async throws {
        let root = try Self.makeTempWorkspace()
        let outside = try Self.makeTempWorkspace()
        defer {
            try? FileManager.default.removeItem(at: root)
            try? FileManager.default.removeItem(at: outside)
        }
        let catalog = try Self.makeCatalogFixture(in: root)
        let manager = try CaleCartridgeManager(catalog: catalog, cartridgeRoot: root)

        await #expect(throws: BasaltError.self) {
            _ = try await manager.compose(
                lhsAlias: "micro-jev-math", rhsAlias: "code_specialist.v1",
                operation: .add, outputDirectory: root.appending(path: "out"), allowedRoots: []
            )
        }
        await #expect(throws: BasaltError.self) {
            _ = try await manager.compose(
                lhsAlias: "micro-jev-math", rhsAlias: "code_specialist.v1",
                operation: .add, outputDirectory: outside.appending(path: "escape"), allowedRoots: [root]
            )
        }
        let linkOut = root.appending(path: "symlink-out")
        try FileManager.default.createSymbolicLink(at: linkOut, withDestinationURL: outside)
        await #expect(throws: BasaltError.self) {
            _ = try await manager.compose(
                lhsAlias: "micro-jev-math", rhsAlias: "code_specialist.v1",
                operation: .add, outputDirectory: linkOut, allowedRoots: [root]
            )
        }
        #expect(throws: BasaltError.self) {
            _ = try CaleCartridgeAlgebraCore.composeTensors(
                lhs: ["w": CaleTensorBuffer(shape: [2], values: [1, 2])],
                rhs: ["w": CaleTensorBuffer(shape: [3], values: [1, 2, 3])],
                operation: .add
            )
        }
    }
}

extension W49CaleCartridgeRuntimeTests {
    @Test("REST controller serves frozen /v1/cale/cartridges list, swap, and compose routes")
    func restControllerHappyPaths() async throws {
        let root = try Self.makeTempWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let catalog = try Self.makeCatalogFixture(in: root)
        let manager = try CaleCartridgeManager(catalog: catalog, cartridgeRoot: root)
        let control = CaleCartridgesRESTBridge.makeControl(manager: manager, allowedRoots: [root], defaultUMABytes: { 8_000_000_000 })
        let config = try ServerConfig(modelPath: "org/mock", apiKey: "cale-key", access: .init(allowedOrigins: ["https://studio.example.com"]))
        let server = RESTServer(orchestrator: ModelOrchestratorActor(engine: MockInferenceEngine()), config: config)
            .withCaleCartridges(control)
        let headers: HTTPFields = [.authorization: "Bearer cale-key", .contentType: "application/json", .origin: "https://studio.example.com"]
        try await Application(router: server.makeRouter()).test(.router) { client in
            try await client.execute(uri: "/v1/cale/cartridges", method: .get) { response in
                #expect(response.status == .unauthorized)
            }
            try await client.execute(uri: "/v1/cale/cartridges", method: .get, headers: headers) { response in
                #expect(response.status == .ok)
                let decoded = try JSONDecoder().decode(CaleCartridgeListRESTResponse.self, from: Data(response.body.readableBytesView))
                #expect(decoded.activeAlias == "micro-jev-math" && decoded.generationID == 0 && decoded.cartridges.count == 2)
            }
            let swapBody = ByteBuffer(string: #"{"alias":"code_specialist.v1","expected_generation_id":0,"available_uma_bytes":8000000000}"#)
            try await client.execute(uri: "/v1/cale/cartridges/swap", method: .post, headers: headers, body: swapBody) { response in
                #expect(response.status == .ok)
                let decoded = try JSONDecoder().decode(CaleCartridgeSwapRESTResponse.self, from: Data(response.body.readableBytesView))
                #expect(decoded.activeAlias == "code_specialist.v1" && decoded.generationID == 1)
            }
            let composePayload = CaleCartridgeComposeRESTRequest(
                lhsAlias: "micro-jev-math", rhsAlias: "code_specialist.v1",
                operation: "slerp", outputDirectory: root.appending(path: "rest-composed").path, outputAlias: "rest_slerp"
            )
            let composeBody = ByteBuffer(bytes: try JSONEncoder().encode(composePayload))
            try await client.execute(uri: "/v1/cale/cartridges/compose", method: .post, headers: headers, body: composeBody) { response in
                #expect(response.status == .ok)
                let decoded = try JSONDecoder().decode(CaleCartridgeComposeRESTResponse.self, from: Data(response.body.readableBytesView))
                #expect(decoded.composedAlias == "rest_slerp" && decoded.operation == "slerp" && decoded.weightsSHA256.count == 64)
            }
        }
    }

    @Test("REST controller rejects malformed JSON, invalid aliases/ops, tight UMA, disallowed Origin, and oversized bodies")
    func restControllerErrorResponses() async throws {
        let root = try Self.makeTempWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let catalog = try Self.makeCatalogFixture(in: root)
        let manager = try CaleCartridgeManager(catalog: catalog, cartridgeRoot: root)
        let control = CaleCartridgesRESTBridge.makeControl(manager: manager, allowedRoots: [root], defaultUMABytes: { 8_000_000_000 })
        let router = Router()
        CaleCartridgesController(control: control).add(to: router.group("/v1"))

        try await Application(router: router).test(.router) { client in
            try await client.execute(
                uri: "/v1/cale/cartridges/swap", method: .post, body: ByteBuffer(string: #"{"alias":"micro-jev-math","available_uma_bytes":1000}"#)
            ) { response in #expect(response.status.code == 507) }
            try await client.execute(uri: "/v1/cale/cartridges/swap", method: .post, body: ByteBuffer(string: "{bad-json")) { response in
                #expect(response.status == .badRequest)
            }
            try await client.execute(uri: "/v1/cale/cartridges/swap", method: .post, body: ByteBuffer(string: #"{"alias":"../evil"}"#)) { response in
                #expect(response.status == .badRequest)
            }
            let evilHeaders: HTTPFields = [.origin: "https://evil.example"]
            try await client.execute(
                uri: "/v1/cale/cartridges/swap", method: .post, headers: evilHeaders, body: ByteBuffer(string: #"{"alias":"micro-jev-math"}"#)
            ) { response in #expect(response.status == .unauthorized) }
            let oversized = ByteBuffer(string: #"{"alias":""# + String(repeating: "a", count: CaleCartridgesController.bodyLimit + 64) + #""}"#)
            try await client.execute(uri: "/v1/cale/cartridges/swap", method: .post, body: oversized) { response in
                #expect(response.status == .contentTooLarge)
            }
            let badOp = ByteBuffer(string: #"{"lhs_alias":"micro-jev-math","rhs_alias":"code_specialist.v1","operation":"xor","output_directory":"/tmp/x"}"#)
            try await client.execute(uri: "/v1/cale/cartridges/compose", method: .post, body: badOp) { response in
                #expect(response.status == .badRequest)
            }
        }
    }

    @Test("REST controller returns 503 when unconfigured and encodes non-conforming floats safely per DJ-16")
    func restControllerUnavailableAndNonConformingFloats() async throws {
        let config = try ServerConfig(modelPath: "org/mock")
        let unconfiguredRouter = RESTServer(orchestrator: ModelOrchestratorActor(engine: MockInferenceEngine()), config: config).makeRouter()
        try await Application(router: unconfiguredRouter).test(.router) { client in
            try await client.execute(uri: "/v1/cale/cartridges", method: .get) { response in
                #expect(response.status == .serviceUnavailable)
            }
        }

        let nanControl = CaleCartridgesControl(
            list: { () async throws(BasaltError) in throw .modelNotLoaded },
            swap: { _ in
                let epochs = CaleCartridgeEpochMetadata(generationID: 1, swapEpoch: 1, promptCacheEpoch: 1, kvCacheFenceKey: "micro-jev-math:1")
                let budget = CaleMemoryBudgetCheck(
                    alias: "micro-jev-math", backboneBytes: 1_200_000_000, cartridgeBytes: 140_000_000,
                    reservedOverheadBytes: 0, availableUMABytes: 4_000_000_000, refusalReason: nil
                )
                return CaleCartridgeSwapRESTResponse(
                    previousAlias: nil, activeAlias: "micro-jev-math", sha256: String(repeating: "b", count: 64),
                    budgetCheck: budget, epochs: epochs,
                    metrics: CaleCartridgeSwapMetrics(durationMs: .nan, traceInvalidated: true, memoryCacheCleared: true)
                )
            },
            compose: { _ async throws(BasaltError) in throw .modelNotLoaded }
        )
        let nanRouter = Router()
        CaleCartridgesController(control: nanControl).add(to: nanRouter.group("/v1"))
        try await Application(router: nanRouter).test(.router) { client in
            try await client.execute(
                uri: "/v1/cale/cartridges/swap", method: .post, body: ByteBuffer(string: #"{"alias":"micro-jev-math"}"#)
            ) { response in
                #expect(response.status == .ok)
                let text = String(decoding: Data(response.body.readableBytesView), as: UTF8.self)
                #expect(text.contains(#""duration_ms":"nan""#))
            }
        }
    }
}

extension W49CaleCartridgeRuntimeTests {
    @Test("CLI CaleCartridgesCommand bridges CaleCommandCore for list, swap, and compose with --json output")
    func cliBridgeListSwapCompose() async throws {
        let root = try Self.makeTempWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let catalog = try Self.makeCatalogFixture(in: root)
        try PosixIO.writeAtomic(data: try catalog.encodeCanonical(), to: root.appending(path: CaleCartridgeCatalog.manifestFileName))
        let config = CaleCartridgesCommand.ExecutionConfig(allowedRoots: [root], requireExistingInputs: true, apiKey: nil)
        let stubTransport = StubCartridgesHTTPTransport { method, url, _, _ in
            if method == "POST", url.path == CaleCartridgesController.swapPath {
                let epochs = CaleCartridgeEpochMetadata(generationID: 1, swapEpoch: 1, promptCacheEpoch: 1, kvCacheFenceKey: "code_specialist.v1:1")
                let budget = try catalog.checkMemoryBudget(forAlias: "code_specialist.v1", availableUMABytes: 8_000_000_000)
                let reply = CaleCartridgeSwapRESTResponse(
                    previousAlias: "micro-jev-math", activeAlias: "code_specialist.v1", sha256: catalog.cartridges[1].sha256,
                    budgetCheck: budget, epochs: epochs,
                    metrics: CaleCartridgeSwapMetrics(durationMs: 1.5, traceInvalidated: true, memoryCacheCleared: true)
                )
                return CaleCartridgesHTTPResponse(statusCode: 200, body: try JSONEncoder().encode(reply))
            }
            return CaleCartridgesHTTPResponse(statusCode: 404, body: Data(#"{"error":{"message":"not found"}}"#.utf8))
        }

        let listOut = try await CaleCartridgesCommand.execute(
            arguments: ["list", "--repo", root.path, "--json"], json: false, config: config, transport: stubTransport
        )
        let listed = try JSONDecoder().decode(CaleCartridgeListRESTResponse.self, from: Data(listOut.utf8))
        #expect(listed.cartridges.count == 2 && listed.activeAlias == "micro-jev-math")

        let swapOut = try await CaleCartridgesCommand.execute(
            arguments: ["swap", "--alias", "code_specialist.v1", "--port", "9091"], json: true, config: config, transport: stubTransport
        )
        let swapped = try JSONDecoder().decode(CaleCartridgeSwapRESTResponse.self, from: Data(swapOut.utf8))
        #expect(swapped.activeAlias == "code_specialist.v1" && swapped.generationID == 1)

        let lhsFile = root.appending(path: "cartridges/micro-jev-math.safetensors")
        let rhsFile = root.appending(path: "cartridges/code-specialist.safetensors")
        let composeOut = try await CaleCartridgesCommand.execute(
            arguments: ["compose", "--lhs", lhsFile.path, "--rhs", rhsFile.path, "--operation", "add", "--out-dir", root.appending(path: "cli-composed").path, "--json"],
            json: false, config: config, transport: stubTransport
        )
        let composed = try JSONDecoder().decode(CaleCartridgeComposeReceipt.self, from: Data(composeOut.utf8))
        #expect(composed.operation == .add && composed.weightsSHA256.count == 64 && composed.manifestSHA256.count == 64)

        await #expect(throws: ValidationError.self) {
            _ = try await CaleCartridgesCommand.execute(
                arguments: ["swap", "--alias", "../bad"], json: true, config: config, transport: stubTransport
            )
        }
    }
}

extension W49CaleCartridgeRuntimeTests {
    @Test(arguments: [false, true])
    func swapExcludesCompetingLoaderDuringMaintenance(rollback: Bool) async throws {
        let root = try Self.makeTempWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let gate = SwapGate()
        let hooks = CaleCartridgeMaintenanceHooks(
            invalidateTraces: { await gate.pauseFirstMaintenance() },
            clearMemoryCache: {}
        )
        let manager = try CaleCartridgeManager(
            catalog: Self.makeCatalogFixture(in: root), initialAlias: "micro-jev-math", maintenance: hooks
        )
        let active = Task {
            try await manager.swap(alias: "code_specialist.v1", availableUMABytes: 8_000_000_000) { _, _ in
                if rollback { throw BasaltError.cancelled }
            }
        }
        await gate.waitUntilArrived()
        let snapshot = await manager.listCartridges()
        #expect(snapshot.isSwapping)
        let rejected = await #expect(throws: BasaltError.self) {
            _ = try await manager.swap(alias: "micro-jev-math", availableUMABytes: 8_000_000_000) { _, _ in
                Issue.record("Overlapping loader ran during cartridge maintenance")
            }
        }
        await gate.release()
        guard case .modelSwitching? = rejected else {
            _ = await active.result
            Issue.record("Expected modelSwitching during maintenance")
            return
        }
        if rollback {
            _ = await #expect(throws: BasaltError.self) { _ = try await active.value }
        } else {
            let committed = try await active.value
            #expect(committed.generationID == 1 && committed.activeAlias == "code_specialist.v1")
        }
        let after = await manager.listCartridges()
        #expect(!after.isSwapping && after.generationID == (rollback ? 0 : 1))
        #expect(after.telemetry.totalSwaps == 1)
    }

    @Test
    func oversizedSwapBudgetReportsRoundedMiB() async throws {
        let root = try Self.makeTempWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let manager = try CaleCartridgeManager(catalog: Self.makeCatalogFixture(in: root))
        do {
            _ = try await manager.swap(alias: "micro-jev-math", availableUMABytes: 0, reservedOverheadBytes: .max) { _, _ in
                Issue.record("Loader ran over budget")
            }
            Issue.record("Expected an out-of-memory error")
        } catch BasaltError.outOfMemory(let requested, let available) {
            #expect(requested == 1 << 43 && available == 0)
        }
    }
}
