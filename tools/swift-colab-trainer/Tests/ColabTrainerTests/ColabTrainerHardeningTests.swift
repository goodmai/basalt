import ColabTrainerCore
import ColabTrainerRuntime
import Foundation
import Testing
#if canImport(Darwin)
import Darwin
#elseif canImport(Glibc)
import Glibc
#endif

@Suite("Swift Colab Trainer Round 3 Hardening")
struct ColabTrainerHardeningTests {
    @Test("Restart emits fresh generationID without colliding with prior run telemetry IDs")
    func freshGenerationOnRestart() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("colab-gen-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let spoolPath = dir.appendingPathComponent("spool.jsonl").path
        let spool = DurableJSONLSpoolSink(spoolPath: spoolPath, maxSpoolBytes: 65_536)
        let store = try AtomicFileCheckpointStore(directory: dir.appendingPathComponent("ckpt").path)
        let cfg1 = try makeConfig(runID: "gen-run", totalSteps: 2, dir: dir, ckptInterval: 2)
        let deps1 = TrainerDependencies(backend: NativeCPUBackendAdapter(), checkpointStore: store, telemetryCollector: SystemAndNvidiaCollector(probeNvidia: false), telemetrySink: spool)
        _ = try await TrainerOrchestrator(config: cfg1, dependencies: deps1).run()
        let cfg2 = try makeConfig(runID: "gen-run", totalSteps: 4, dir: dir, ckptInterval: 2)
        _ = try await TrainerOrchestrator(config: cfg2, dependencies: deps1).run()
        let events = await spool.drainAll()
        let ids = events.map(\.identity)
        #expect(Set(ids).count == ids.count && Set(ids.map(\.generationID)).count == 2)
    }

    @Test("Repeated rollback at same failing cursor aborts after maxConsecutiveFailures instead of looping")
    func boundedRollbackRetries() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("colab-rb-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let cfg = try makeConfig(runID: "rb-bound", totalSteps: 4, dir: dir, ckptInterval: 2, maxFailures: 2)
        let deps = try DefaultAdapterRegistry.buildDependencies(from: cfg, faultInjection: NativeCPUFaultInjection(persistentNonFiniteAtStep: 4))
        let summary = try await TrainerOrchestrator(config: cfg, dependencies: deps).run()
        #expect(summary.status.hasPrefix("aborted:exceeded rollback limit") && summary.faults.rollbacks == 1)
    }

    @Test("Pause on step 2 before scheduled checkpoint commits step 2 cleanly without stale metadata")
    func pauseBeforeScheduledCheckpoint() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("colab-pause-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = try AtomicFileCheckpointStore(directory: dir.appendingPathComponent("ckpt").path)
        let cfg = try makeConfig(runID: "pause-clean", totalSteps: 5, dir: dir, ckptInterval: 5, maxFailures: 3)
        let deps = TrainerDependencies(backend: StepStateProbe(), checkpointStore: store, telemetryCollector: HighTempAfterTwoSamples(), telemetrySink: NullTelemetrySink())
        let summary = try await TrainerOrchestrator(config: cfg, dependencies: deps).run()
        #expect(summary.status.hasPrefix("paused:"))
        let loaded = try #require(try await store.loadLatest(runID: "pause-clean"))
        #expect(loaded.record.progress.step == 1)
        #expect(String(decoding: loaded.payload, as: UTF8.self) == "state-1")
    }

    @Test("FIFO config path, infinity timeout, and Int.max checkpoint step are rejected without blocking or trapping")
    func fifoTimeoutAndStepBounds() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("colab-fifo-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let fifoPath = dir.appendingPathComponent("pipe.json").path
        #expect(mkfifo(fifoPath, 0o600) == 0)
        #expect(throws: ColabTrainerError.self) { _ = try AtomicFileOps.readBoundedFile(atPath: fifoPath, maxBytes: 1_024) }
        #expect(throws: ColabTrainerError.self) { _ = try BoundedSubprocess.run(executable: "/bin/sh", arguments: ["-c", "true"], timeoutSeconds: .infinity) }

        let store = try AtomicFileCheckpointStore(directory: dir.appendingPathComponent("ckpt").path)
        let runDir = dir.appendingPathComponent("ckpt").appendingPathComponent("bad-step")
        try FileManager.default.createDirectory(at: runDir, withIntermediateDirectories: true)
        let bad = CheckpointRecord(runID: "bad-step", generationID: "g1", progress: CheckpointProgress(step: Int.max, epoch: 0, loss: 1.0, learningRate: 1e-3), digest: CheckpointDigest(sha256Hex: PureCrypto.sha256Hex(Data("x".utf8)), filename: "a.bin", isChampion: true, payloadBytes: 1))
        try Data("x".utf8).write(to: runDir.appendingPathComponent("a.bin"))
        try JSONEncoder().encode(bad).write(to: runDir.appendingPathComponent("latest.meta.json"))
        await #expect(throws: ColabTrainerError.self) { _ = try await store.loadLatest(runID: "bad-step") }

        let varTmpDir = URL(fileURLWithPath: "/var/tmp/colab-anchor-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: varTmpDir) }
        let varStore = try AtomicFileCheckpointStore(directory: varTmpDir.path)
        #expect(try await varStore.loadLatest(runID: "missing-new") == nil)
        _ = try await varStore.save(runID: "missing-new", generationID: "g1", progress: CheckpointProgress(step: 1, epoch: 0, loss: 0.5, learningRate: 1e-3), payload: Data("ok".utf8))
        #expect(try await varStore.loadLatest(runID: "missing-new")?.record.progress.step == 1)
    }

    @Test("Invalid CUDA prepare base64 and mismatched worker step metrics are rejected")
    func badWorkerPayloadsRejected() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("colab-badw-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let workerURL = dir.appendingPathComponent("bad_worker.py")
        let body = "#!/usr/bin/env python3\nimport json; print(json.dumps({'stateBase64':'!!!not-base64!!!'}))\n"
        try body.write(to: workerURL, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: workerURL.path)
        let cfg = try makeConfig(runID: "bad-w", totalSteps: 2, dir: dir, ckptInterval: 1)
        let adapter = SubprocessCUDAWorkerAdapter(workerCommand: workerURL.path, retryPolicy: try RetryPolicy(maxAttempts: 1, baseDelayMs: 10, maxDelayMs: 50, jitterFraction: 0.0))
        await #expect(throws: ColabTrainerError.self) { try await adapter.prepare(config: cfg, timeoutSeconds: 2.0) }
        let wrongDeps = TrainerDependencies(backend: WrongStepBackend(), checkpointStore: InMemoryCheckpointStore(), telemetryCollector: SystemAndNvidiaCollector(probeNvidia: false), telemetrySink: NullTelemetrySink())
        await #expect(throws: ColabTrainerError.self) { _ = try await TrainerOrchestrator(config: cfg, dependencies: wrongDeps).run() }
    }

    @Test("Final accepted unsaved step persists on completion, resume seeds bestLoss, tampered step metadata fails, and contradictory isFinite=false triggers rollback")
    func round4ResumeBestLossMetadataAndIsFinite() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("colab-r4-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = try AtomicFileCheckpointStore(directory: dir.appendingPathComponent("ckpt").path)
        let cfg = try makeConfig(runID: "final-save", totalSteps: 3, dir: dir, ckptInterval: 2)
        let deps = TrainerDependencies(backend: NativeCPUBackendAdapter(), checkpointStore: store, telemetryCollector: SystemAndNvidiaCollector(probeNvidia: false), telemetrySink: NullTelemetrySink())
        let first = try await TrainerOrchestrator(config: cfg, dependencies: deps).run()
        #expect(first.status == "completed" && first.faults.checkpointsSaved == 2)
        let second = try await TrainerOrchestrator(config: cfg, dependencies: deps).run()
        #expect(second.status == "completed" && second.metrics.completedSteps == 0)

        let tamperDir = dir.appendingPathComponent("ckpt").appendingPathComponent("tamper")
        let cpu = NativeCPUBackendAdapter()
        try await cpu.prepare(config: cfg, timeoutSeconds: 5.0)
        let payload2 = try await cpu.exportState(step: 2, loss: 0.2, learningRate: 1e-3)
        let rec = try await store.save(runID: "tamper", generationID: "g1", progress: CheckpointProgress(step: 2, epoch: 0, loss: 0.2, learningRate: 1e-3, bestLoss: 0.1), payload: payload2)
        let tampered = CheckpointRecord(runID: "tamper", generationID: "g1", progress: CheckpointProgress(step: 4, epoch: 0, loss: 0.2, learningRate: 1e-3, bestLoss: 0.1), digest: rec.digest)
        try JSONEncoder().encode(tampered).write(to: tamperDir.appendingPathComponent("latest.meta.json"))
        let tCfg = try makeConfig(runID: "tamper", totalSteps: 4, dir: dir, ckptInterval: 2)
        let tDeps = TrainerDependencies(backend: NativeCPUBackendAdapter(), checkpointStore: store, telemetryCollector: SystemAndNvidiaCollector(probeNvidia: false), telemetrySink: NullTelemetrySink())
        await #expect(throws: ColabTrainerError.self) { _ = try await TrainerOrchestrator(config: tCfg, dependencies: tDeps).run() }

        let spikeCfg = try makeConfig(runID: "spike-resume", totalSteps: 4, dir: dir, ckptInterval: 2, maxFailures: 1)
        let sCPU = NativeCPUBackendAdapter()
        try await sCPU.prepare(config: spikeCfg, timeoutSeconds: 5.0)
        let sPayload = try await sCPU.exportState(step: 2, loss: 0.5, learningRate: 1e-3)
        _ = try await store.save(runID: "spike-resume", generationID: "g1", progress: CheckpointProgress(step: 2, epoch: 0, loss: 0.5, learningRate: 1e-3, bestLoss: 0.1), payload: sPayload)
        let sDeps = TrainerDependencies(backend: SpikeLossBackend(), checkpointStore: store, telemetryCollector: SystemAndNvidiaCollector(probeNvidia: false), telemetrySink: NullTelemetrySink())
        let spikeRes = try await TrainerOrchestrator(config: spikeCfg, dependencies: sDeps).run()
        #expect(spikeRes.status.hasPrefix("aborted:"))

        let badFinCfg = try makeConfig(runID: "bad-fin", totalSteps: 2, dir: dir, ckptInterval: 1, maxFailures: 1)
        let badFinDeps = TrainerDependencies(backend: ContradictoryFiniteBackend(), checkpointStore: InMemoryCheckpointStore(), telemetryCollector: SystemAndNvidiaCollector(probeNvidia: false), telemetrySink: NullTelemetrySink())
        let badFinRes = try await TrainerOrchestrator(config: badFinCfg, dependencies: badFinDeps).run()
        #expect(badFinRes.status.hasPrefix("aborted:"))
    }

    @Test("Post-step resource pause updates bestLoss before saving so resumed spike is rejected")
    func postStepPausePersistsBestLossForResume() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("colab-r5-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = try AtomicFileCheckpointStore(directory: dir.appendingPathComponent("ckpt").path)
        let cfg = try makeConfig(runID: "pause-best", totalSteps: 4, dir: dir, ckptInterval: 4, maxFailures: 1)
        let deps = TrainerDependencies(backend: TwoStepDropBackend(), checkpointStore: store, telemetryCollector: HighTempOnFourthSample(), telemetrySink: NullTelemetrySink())
        let paused = try await TrainerOrchestrator(config: cfg, dependencies: deps).run()
        #expect(paused.status.hasPrefix("paused:") && paused.metrics.bestLoss == 0.1)
        let loaded = try #require(try await store.loadLatest(runID: "pause-best"))
        #expect(loaded.record.progress.step == 2 && loaded.record.progress.loss == 0.1 && loaded.record.progress.bestLoss == 0.1)
        let resumeDeps = TrainerDependencies(backend: ResumedSpike2Backend(), checkpointStore: store, telemetryCollector: SystemAndNvidiaCollector(probeNvidia: false), telemetrySink: NullTelemetrySink())
        let resumed = try await TrainerOrchestrator(config: cfg, dependencies: resumeDeps).run()
        #expect(resumed.status.hasPrefix("aborted:"))
    }

    private func makeConfig(runID: String, totalSteps: Int, dir: URL, ckptInterval: Int, maxFailures: Int = 3) throws -> TrainerConfig {
        try TrainerConfig(
            identity: RunIdentityConfig(runID: runID, mode: .train),
            hyperparameters: TrainingHyperparameters(totalSteps: totalSteps, checkpointInterval: ckptInterval, telemetryInterval: 1, learningRate: 1e-3, batchSize: 2, seqLength: 16),
            adapters: AdapterSelection(sink: .jsonlSpool),
            transport: HostTransportConfig(endpointURL: nil),
            watchdog: WatchdogThresholds(maxConsecutiveFailures: maxFailures),
            paths: TrainerPaths(checkpointDirectory: dir.appendingPathComponent("ckpt").path, spoolPath: dir.appendingPathComponent("spool.jsonl").path)
        )
    }
}

private actor StepStateProbe: ComputeBackendAdapter {
    nonisolated let name = "step-probe"
    nonisolated let isSyntheticReference = true
    var current = 0
    func prepare(config: TrainerConfig, timeoutSeconds: Double) async throws {}
    func trainStep(step: Int, learningRate: Double, config: TrainerConfig, timeoutSeconds: Double) async throws -> StepMetrics {
        current = step
        return StepMetrics(step: step, loss: 0.5, gradNorm: 0.1, learningRate: learningRate, tokensPerSecond: 10.0, stepDurationMs: 1.0)
    }
    func finetuneStep(step: Int, learningRate: Double, config: TrainerConfig, timeoutSeconds: Double) async throws -> StepMetrics {
        try await trainStep(step: step, learningRate: learningRate, config: config, timeoutSeconds: timeoutSeconds)
    }
    func exportState(step: Int, loss: Double, learningRate: Double) async throws -> Data { Data("state-\(current)".utf8) }
    func restoreState(_ data: Data, expected: CheckpointProgress?, timeoutSeconds: Double) async throws {}
}

private actor HighTempAfterTwoSamples: TelemetryCollectorAdapter {
    nonisolated let name = "temp-trip"
    private var calls = 0
    func sample(directory: String) async -> ResourceSnapshot {
        calls += 1
        return ResourceSnapshot(gpu: GPUResourceMetrics(tempC: calls >= 3 ? 99.0 : 50.0), freeDiskGB: 50.0)
    }
}

private actor WrongStepBackend: ComputeBackendAdapter {
    nonisolated let name = "wrong-step"
    nonisolated let isSyntheticReference = true
    func prepare(config: TrainerConfig, timeoutSeconds: Double) async throws {}
    func trainStep(step: Int, learningRate: Double, config: TrainerConfig, timeoutSeconds: Double) async throws -> StepMetrics {
        StepMetrics(step: step + 5, loss: 0.5, gradNorm: 0.1, learningRate: learningRate, tokensPerSecond: 10.0, stepDurationMs: 1.0)
    }
    func finetuneStep(step: Int, learningRate: Double, config: TrainerConfig, timeoutSeconds: Double) async throws -> StepMetrics {
        try await trainStep(step: step, learningRate: learningRate, config: config, timeoutSeconds: timeoutSeconds)
    }
    func exportState(step: Int, loss: Double, learningRate: Double) async throws -> Data { Data() }
    func restoreState(_ data: Data, expected: CheckpointProgress?, timeoutSeconds: Double) async throws {}
}

private actor SpikeLossBackend: ComputeBackendAdapter {
    nonisolated let name = "spike-loss"
    nonisolated let isSyntheticReference = true
    func prepare(config: TrainerConfig, timeoutSeconds: Double) async throws {}
    func trainStep(step: Int, learningRate: Double, config: TrainerConfig, timeoutSeconds: Double) async throws -> StepMetrics {
        StepMetrics(step: step, loss: 50.0, gradNorm: 0.1, learningRate: learningRate, tokensPerSecond: 10.0, stepDurationMs: 1.0)
    }
    func finetuneStep(step: Int, learningRate: Double, config: TrainerConfig, timeoutSeconds: Double) async throws -> StepMetrics {
        try await trainStep(step: step, learningRate: learningRate, config: config, timeoutSeconds: timeoutSeconds)
    }
    func exportState(step: Int, loss: Double, learningRate: Double) async throws -> Data { Data() }
    func restoreState(_ data: Data, expected: CheckpointProgress?, timeoutSeconds: Double) async throws {}
}

private actor ContradictoryFiniteBackend: ComputeBackendAdapter {
    nonisolated let name = "contradictory-finite"
    nonisolated let isSyntheticReference = true
    func prepare(config: TrainerConfig, timeoutSeconds: Double) async throws {}
    func trainStep(step: Int, learningRate: Double, config: TrainerConfig, timeoutSeconds: Double) async throws -> StepMetrics {
        let raw = Data("{\"step\":\(step),\"loss\":0.5,\"gradNorm\":0.1,\"learningRate\":\(learningRate),\"tokensPerSecond\":10.0,\"stepDurationMs\":1.0,\"isFinite\":false}".utf8)
        return try JSONDecoder().decode(StepMetrics.self, from: raw)
    }
    func finetuneStep(step: Int, learningRate: Double, config: TrainerConfig, timeoutSeconds: Double) async throws -> StepMetrics {
        try await trainStep(step: step, learningRate: learningRate, config: config, timeoutSeconds: timeoutSeconds)
    }
    func exportState(step: Int, loss: Double, learningRate: Double) async throws -> Data { Data() }
    func restoreState(_ data: Data, expected: CheckpointProgress?, timeoutSeconds: Double) async throws {}
}

private actor TwoStepDropBackend: ComputeBackendAdapter {
    nonisolated let name = "two-step-drop"
    nonisolated let isSyntheticReference = true
    private var lastStep = 0
    private var lastLoss = 0.0
    private var lastLR = 1e-3
    func prepare(config: TrainerConfig, timeoutSeconds: Double) async throws {}
    func trainStep(step: Int, learningRate: Double, config: TrainerConfig, timeoutSeconds: Double) async throws -> StepMetrics {
        lastStep = step; lastLoss = step == 1 ? 1.0 : 0.1; lastLR = learningRate
        return StepMetrics(step: step, loss: lastLoss, gradNorm: 0.1, learningRate: learningRate, tokensPerSecond: 10.0, stepDurationMs: 1.0)
    }
    func finetuneStep(step: Int, learningRate: Double, config: TrainerConfig, timeoutSeconds: Double) async throws -> StepMetrics {
        try await trainStep(step: step, learningRate: learningRate, config: config, timeoutSeconds: timeoutSeconds)
    }
    func exportState(step: Int, loss: Double, learningRate: Double) async throws -> Data {
        try JSONEncoder().encode(ResumeProbeState(step: lastStep, loss: lastLoss, learningRate: lastLR))
    }
    func restoreState(_ data: Data, expected: CheckpointProgress?, timeoutSeconds: Double) async throws {}
}

private actor ResumedSpike2Backend: ComputeBackendAdapter {
    nonisolated let name = "resumed-spike2"
    nonisolated let isSyntheticReference = true
    func prepare(config: TrainerConfig, timeoutSeconds: Double) async throws {}
    func trainStep(step: Int, learningRate: Double, config: TrainerConfig, timeoutSeconds: Double) async throws -> StepMetrics {
        StepMetrics(step: step, loss: 2.0, gradNorm: 0.1, learningRate: learningRate, tokensPerSecond: 10.0, stepDurationMs: 1.0)
    }
    func finetuneStep(step: Int, learningRate: Double, config: TrainerConfig, timeoutSeconds: Double) async throws -> StepMetrics {
        try await trainStep(step: step, learningRate: learningRate, config: config, timeoutSeconds: timeoutSeconds)
    }
    func exportState(step: Int, loss: Double, learningRate: Double) async throws -> Data { Data() }
    func restoreState(_ data: Data, expected: CheckpointProgress?, timeoutSeconds: Double) async throws {}
}

private actor HighTempOnFourthSample: TelemetryCollectorAdapter {
    nonisolated let name = "temp-trip-4"
    private var calls = 0
    func sample(directory: String) async -> ResourceSnapshot {
        calls += 1
        return ResourceSnapshot(gpu: GPUResourceMetrics(tempC: calls == 4 ? 99.0 : 50.0), freeDiskGB: 50.0)
    }
}

private struct ResumeProbeState: Codable {
    let step: Int
    let loss: Double
    let learningRate: Double
}
