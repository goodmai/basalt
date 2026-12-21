@testable import BasaltCore
import BasaltEnvs
@testable import BasaltInference
@testable import BasaltServer
@testable import BasaltSolver
import Foundation
import HTTPTypes
import Hummingbird
import MLX
import Testing

private actor DelayedUCITransport: UCIChessLineTransport {
    private var responses: [String] = []
    private var lineWaiter: CheckedContinuation<String?, any Error>?
    private var lineWaiterCancelled = false
    private var goStartedWaiter: CheckedContinuation<Void, Never>?
    private var stopReceivedWaiter: CheckedContinuation<Void, Never>?
    private var nextLineWaitingWaiter: CheckedContinuation<Void, Never>?
    private var stopCount = 0
    private(set) var sentCommands: [String] = []
    private(set) var goCount = 0

    var stderrSnapshot: String { "" }
    func start() async throws {}

    func sendLine(_ line: String) async throws {
        sentCommands.append(line)
        if line == "uci" {
            enqueue(["id name MockUCI", "uciok"])
        } else if line == "isready" {
            enqueue(["readyok"])
        } else if line.hasPrefix("go ") {
            goCount += 1
            goStartedWaiter?.resume()
            goStartedWaiter = nil
            if goCount > 1 {
                enqueue(["bestmove g1f3"])
            }
        } else if line == "stop" {
            stopCount += 1
            enqueue(["bestmove e2e4"])
            stopReceivedWaiter?.resume()
            stopReceivedWaiter = nil
        }
    }

    func nextLine(timeout: Duration) async throws -> String? {
        try Task.checkCancellation()
        if !responses.isEmpty { return responses.removeFirst() }
        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { cont in
                if !responses.isEmpty {
                    cont.resume(returning: responses.removeFirst())
                } else if lineWaiterCancelled || Task.isCancelled {
                    lineWaiterCancelled = false
                    cont.resume(throwing: CancellationError())
                } else {
                    lineWaiter = cont
                    nextLineWaitingWaiter?.resume()
                    nextLineWaitingWaiter = nil
                }
            }
        } onCancel: {
            Task { await self.cancelWaiter() }
        }
    }

    func close() async {
        goStartedWaiter?.resume()
        goStartedWaiter = nil
        nextLineWaitingWaiter?.resume()
        nextLineWaitingWaiter = nil
        stopReceivedWaiter?.resume()
        stopReceivedWaiter = nil
        lineWaiter?.resume(returning: nil)
        lineWaiter = nil
    }

    func waitForFirstGoAndNextLine() async {
        if goCount == 0 {
            await withCheckedContinuation { goStartedWaiter = $0 }
        }
        if lineWaiter == nil {
            await withCheckedContinuation { nextLineWaitingWaiter = $0 }
        }
    }

    func waitForStop() async {
        if stopCount > 0 { return }
        await withCheckedContinuation { stopReceivedWaiter = $0 }
    }

    private func cancelWaiter() {
        if let waiter = lineWaiter {
            lineWaiter = nil
            waiter.resume(throwing: CancellationError())
        } else {
            lineWaiterCancelled = true
        }
    }

    private func enqueue(_ lines: [String]) {
        responses.append(contentsOf: lines)
        if let waiter = lineWaiter, !responses.isEmpty {
            lineWaiter = nil
            waiter.resume(returning: responses.removeFirst())
        }
    }
}

private struct NonFiniteJSONPayload: Encodable {
    let value: Double
}

@Suite("Wave H8 Deep Engineering & Concurrency Audit Regressions")
struct WaveH8AuditRegressionTests {
    @Test("Fused gate_up_proj checkpoint splitter handles 2D bias, 3D weights, and scalar/1D global_scale")
    func fusedGateUpSplitHandlesAllRanks() throws {
        let bias = MLXArray((0 ..< 16).map(Float.init), [2, 8])
        let (biasGate, biasUp) = DeepseekV4Checkpoint.splitGateUp(bias, part: "bias")
        eval(biasGate, biasUp)
        #expect(biasGate.shape == [2, 4])
        #expect(biasUp.shape == [2, 4])
        #expect(biasGate[0].asArray(Float.self) == [0, 1, 2, 3])
        #expect(biasUp[0].asArray(Float.self) == [4, 5, 6, 7])

        let weight = MLXArray((0 ..< 24).map(Float.init), [2, 4, 3])
        let (wGate, wUp) = DeepseekV4Checkpoint.splitGateUp(weight, part: "weight")
        eval(wGate, wUp)
        #expect(wGate.shape == [2, 2, 3])
        #expect(wUp.shape == [2, 2, 3])

        let globalScale = MLXArray([Float(1.5), Float(2.5)], [2])
        let (gsGate, gsUp) = DeepseekV4Checkpoint.splitGateUp(globalScale, part: "global_scale")
        eval(gsGate, gsUp)
        #expect(gsGate.asArray(Float.self) == [1.5, 2.5])
        #expect(gsUp.asArray(Float.self) == [1.5, 2.5])

        let frontierCfg = try JSONDecoder.json5().decode(
            FrontierSparseMoEConfiguration.self, from: Data(FrontierSparseMoEModel.tinyConfigJSON.utf8)
        ).validated()
        let sanitized = FrontierSparseMoECheckpoint.sanitize([
            "model.layers.1.mlp.experts.gate_up_proj.bias": bias,
            "model.layers.1.mlp.experts.gate_up_proj.global_scale": globalScale,
        ], config: frontierCfg)
        #expect(sanitized["model.layers.1.mlp.switch_mlp.gate_proj.bias"]?.shape == [2, 4])
        #expect(sanitized["model.layers.1.mlp.switch_mlp.up_proj.bias"]?.shape == [2, 4])
        #expect(sanitized["model.layers.1.mlp.switch_mlp.gate_proj.global_scale"]?.shape == [2])
    }

    @Test("ExpertStore synchronizes pending GPU slot reads before overwriting SlotBuffer")
    func expertStoreSynchronizesPendingSlotReads() throws {
        let tempDir = FileManager.default.temporaryDirectory.appendingPathComponent("h8-slot-sync-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }
        let shardURL = tempDir.appendingPathComponent("experts.bin")
        let expertCount = 4
        let expertBytes = 16 * MemoryLayout<Float>.size
        let payload = Data((0 ..< expertCount * 16).flatMap { idx in
            withUnsafeBytes(of: Float(idx)) { Array($0) }
        })
        try payload.write(to: shardURL)

        let tensor = ExpertTensor(file: 0, offset: 0, expertBytes: expertBytes, shape: [4, 4], dtype: .float32)
        let layout = ExpertLayout(path: "model.layers.0.mlp.switch_mlp.up_proj", numExperts: expertCount, weight: tensor)
        let store = try ExpertStore(files: [shardURL], layouts: [layout], capacity: ByteCount(Int64(expertBytes * 2)))

        let lazyOut = MLXArray([Float(1), Float(2)]) + MLXArray([Float(3), Float(4)])
        store.pendingSlotReads[0] = lazyOut
        store.hasPendingOptimisticReads = true
        store.synchronizeSlotWrites(modules: [0])
        #expect(store.pendingSlotReads[0] == nil)
        #expect(!store.hasPendingOptimisticReads)

        let idxA = MLXArray([Int32(0), Int32(1)])
        let idxB = MLXArray([Int32(2), Int32(3)])
        let x = MLXArray.ones([1, 4], dtype: .float32)
        let first = store.stepRouted(module: 0, x: x, indices: idxA)
        let second = store.stepRouted(module: 0, x: x, indices: idxB)
        #expect(first.routed == [0, 1])
        #expect(second.routed == [2, 3])
    }

    @Test("ExternalUCIChessEngine drains stale bestmove after cancellation before next analyze")
    func externalUCIDrainsStaleBestMoveAfterCancellation() async throws {
        let transport = DelayedUCITransport()
        let engine = ExternalUCIChessEngine(transport: transport)
        _ = try await engine.start()

        let firstTask = Task {
            try await engine.analyze(position: Chess(), limits: UCIChessSearchLimits(depth: 8))
        }
        await transport.waitForFirstGoAndNextLine()
        firstTask.cancel()
        do {
            _ = try await firstTask.value
            Issue.record("expected cancellation")
        } catch let error as UCIChessError {
            #expect(error == .cancelled)
        }
        await transport.waitForStop()

        let second = try await engine.analyze(position: Chess(), limits: UCIChessSearchLimits(depth: 2))
        #expect(second.bestMove == "g1f3")
        let cmds = await transport.sentCommands
        let readyCount = cmds.filter { $0 == "isready" }.count
        #expect(readyCount >= 2)
        await engine.close()
    }

    @Test("UCIChessProcessTransport close wakes blocked nextLine waiters cleanly without hanging")
    func uciProcessTransportCloseUnblocksWaiters() async throws {
        let tempDir = FileManager.default.temporaryDirectory.appendingPathComponent("h8-uci-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }
        let scriptURL = tempDir.appendingPathComponent("sleep_uci.sh")
        try "#!/bin/sh\nread line\n".write(to: scriptURL, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: scriptURL.path)

        let policy = UCIChessSandboxPolicy(allowedRoots: [tempDir.path], shutdownGracePeriod: .milliseconds(20))
        let transport = UCIChessProcessTransport(executablePath: scriptURL.path, policy: policy)
        try await transport.start()

        let readerA = Task { try await transport.nextLine(timeout: .seconds(5)) }
        let readerB = Task { try await transport.nextLine(timeout: .seconds(5)) }
        await Task.yield()
        await transport.close()

        for reader in [readerA, readerB] {
            do {
                let value = try await reader.value
                #expect(value == nil)
            } catch let err as UCIChessError {
                #expect(err == .closed)
            }
        }
    }
}

extension WaveH8AuditRegressionTests {
    @Test("SubprocessEngineTransport fails closed on untrusted paths outside allowed roots")
    func subprocessEngineTransportRejectsUntrustedExecutable() async {
        let transport = SubprocessEngineTransport(executablePath: "/tmp/untrusted_engine_binary")
        await #expect(throws: UCIChessError.self) {
            try await transport.send("uci")
        }
        await transport.close()
    }

    @Test("ChessDeepSearch.searchParallel exits promptly on parent Task cancellation")
    func chessSMPSearchStopsOnParentCancellation() async {
        let table = SharedChessTranspositionTable(totalSizePowerOfTwo: 12, stripeCountPowerOfTwo: 2)
        let config = ChessDeepSearchConfig(maxDepth: 16, threads: 2)
        let task = Task {
            await ChessDeepSearch.searchParallel(
                position: Chess(),
                deadline: ContinuousClock.now.advanced(by: .seconds(30)),
                sharedTable: table,
                config: config
            )
        }
        task.cancel()
        let result = await task.value
        #expect(result.completedDepth <= 16)
    }

    @Test("MetricsSnapshotCache discards stale in-flight render when invalidated mid-flight")
    func metricsSnapshotCacheRejectsStaleRenderAfterInvalidate() async {
        let (arrivals, clock) = AsyncStream<Void>.makeStream()
        var ticks = arrivals.makeAsyncIterator()
        let cache = MetricsSnapshotCache(ttlSeconds: 60) {
            clock.yield()
            return 100
        }
        let (oldGate, releaseOld) = AsyncStream<Void>.makeStream()
        let (nextGate, releaseNext) = AsyncStream<Void>.makeStream()
        let first = Task {
            await cache.render {
                for await _ in oldGate { break }
                return "stale_metrics"
            }
        }
        _ = await ticks.next()
        await cache.invalidate()
        let second = Task {
            await cache.render {
                for await _ in nextGate { break }
                return "fresh_metrics"
            }
        }
        _ = await ticks.next()
        releaseOld.finish()
        let old = await first.value
        let overlapping = Task { await cache.render { "unexpected_duplicate" } }
        _ = await ticks.next()
        let pending = await cache.currentStats
        releaseNext.finish()
        let fresh = await second.value
        let shared = await overlapping.value
        let cached = await cache.render { "unexpected_miss" }
        let stats = await cache.currentStats
        #expect(old == "stale_metrics")
        #expect(fresh == "fresh_metrics")
        #expect(shared == fresh && cached == fresh)
        #expect(pending.coalesced == 1 && pending.misses == 2 && pending.hits == 0)
        #expect(stats.hits == 1 && stats.misses == 2 && stats.coalesced == 1)
    }

    @Test("RequestGuardMiddleware blocks cross-site Sec-Fetch-Site on /api/v1 privileged routes")
    func requestGuardBlocksCrossSiteAPIV1PrivilegedRoutes() {
        let guardMiddleware = RequestGuardMiddleware(bindHost: "127.0.0.1", bindPort: 8080)
        for path in ["/api/v1/graphql", "/api/v1/xray/inspect", "/api/v1/mcp", "/api/v1/audio/duplex"] {
            #expect(RequestGuardMiddleware.isPrivilegedLocalPath(path))
            var headers = HTTPFields()
            headers[HTTPField.Name("Sec-Fetch-Site")!] = "cross-site"
            let head = HTTPRequest(method: .post, scheme: "http", authority: "127.0.0.1:8080", path: path, headerFields: headers)
            let req = Request(head: head, body: .init(buffer: .init()))
            #expect(!guardMiddleware.allowsOrigin(req))
        }
    }

    @Test("REST JSON helpers return explicit 500 error instead of empty HTTP 200 on encode failure")
    func restJSONHelpersFailExplicitlyOnEncodeFailure() {
        let bad = NonFiniteJSONPayload(value: .nan)
        let containersResp = ContainersController.jsonResponse(bad)
        #expect(containersResp.status == .internalServerError)
        let composeResp = ComposeController.json(bad)
        #expect(composeResp.status == .internalServerError)
        let nativeErr = ProviderErrorResponse.response(status: .badRequest, message: "bad", shape: .native)
        #expect(nativeErr.status == .badRequest)
    }
}
