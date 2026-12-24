import ColabTrainerCore
import ColabTrainerRuntime
import Foundation
import Testing

@Suite("Swift Colab Trainer Orchestrator and Subprocess")
struct ColabTrainerOrchestratorAndSubprocessTests {
    @Test("BoundedSubprocess handles >100 KB stdout, unresponsive stdin, and SIGTERM-ignoring process within deadline")
    func subprocessHardening() throws {
        let large = try BoundedSubprocess.run(executable: "/bin/sh", arguments: ["-c", "head -c 110000 /dev/zero | tr '\\0' 'A'"], timeoutSeconds: 10.0, maxOutputBytes: 120_000)
        #expect(!large.timedOut && large.exitCode == 0 && large.stdout.count == 110_000)
        let capped = try BoundedSubprocess.run(executable: "/bin/sh", arguments: ["-c", "head -c 110000 /dev/zero | tr '\\0' 'B'"], timeoutSeconds: 10.0, maxOutputBytes: 4_096)
        #expect(!capped.timedOut && capped.exitCode == 0 && capped.stdout.count == 4_096)
        let clock = ContinuousClock()
        let start = clock.now
        let hung = try BoundedSubprocess.run(executable: "/bin/sh", arguments: ["-c", "trap '' TERM; sleep 30"], stdinData: Data(repeating: 0x58, count: 100_000), timeoutSeconds: 0.4, maxOutputBytes: 1_024)
        let elapsed = start.duration(to: clock.now)
        let secs = Double(elapsed.components.seconds) + Double(elapsed.components.attoseconds) / 1e18
        #expect(hung.timedOut && secs < 3.0)
    }

    @Test("SubprocessCUDAWorkerAdapter carries opaque state across fresh processes and retries transient exit")
    func cudaWorkerStatefulIPC() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("colab-worker-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let scriptURL = dir.appendingPathComponent("worker.py")
        let markerURL = dir.appendingPathComponent("flaked")
        let script = """
        #!/usr/bin/env python3
        import base64, json, os, sys
        req = json.loads(sys.stdin.read())
        op = req["op"]
        if op == "prepare":
            st = {"val": 10}
            print(json.dumps({"stateBase64": base64.b64encode(json.dumps(st).encode()).decode()}))
        elif op == "restore_state":
            st = json.loads(base64.b64decode(req["stateBase64"]).decode())
            print(json.dumps({"stateBase64": base64.b64encode(json.dumps(st).encode()).decode()}))
        else:
            if req["step"] == 2 and not os.path.exists("\(markerURL.path)"):
                open("\(markerURL.path)", "w").write("1"); sys.stderr.write("transient"); sys.exit(2)
            st = json.loads(base64.b64decode(req["stateBase64"]).decode())
            st["val"] += req["step"]
            metrics = {"step": req["step"], "loss": float(st["val"]), "gradNorm": 0.1, "learningRate": req["learningRate"], "tokensPerSecond": 100.0, "stepDurationMs": 1.0, "isFinite": True}
            print(json.dumps({"metrics": metrics, "stateBase64": base64.b64encode(json.dumps(st).encode()).decode()}))
        """
        try script.write(to: scriptURL, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: scriptURL.path)
        let cfg = try makeConfig(runID: "cuda-ipc", mode: .train, totalSteps: 2, dir: dir, dryRun: false)
        let adapter = SubprocessCUDAWorkerAdapter(workerCommand: "/usr/bin/env", workerArguments: ["python3", scriptURL.path], retryPolicy: try RetryPolicy(maxAttempts: 2, baseDelayMs: 10, maxDelayMs: 50, jitterFraction: 0.0))
        try await adapter.prepare(config: cfg)
        let m1 = try await adapter.trainStep(step: 1, learningRate: 1e-3, config: cfg)
        let snap = try await adapter.exportState(step: 1, loss: m1.loss, learningRate: 1e-3)
        let m2 = try await adapter.trainStep(step: 2, learningRate: 1e-3, config: cfg)
        try await adapter.restoreState(snap)
        let m2Again = try await adapter.trainStep(step: 2, learningRate: 1e-3, config: cfg)
        #expect(m1.loss == 11.0 && m2.loss == 13.0 && m2Again.loss == 13.0)
    }

    @Test("TrainerOrchestrator resumes train checkpoints, retries rolled-back step, and aborts without checkpoint")
    func orchestratorResumeAndRollbackRetry() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("colab-resume-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let faultCfg = try makeConfig(runID: "retry-run", mode: .train, totalSteps: 4, dir: dir, ckptInterval: 1)
        let faultDeps = try DefaultAdapterRegistry.buildDependencies(from: faultCfg, faultInjection: NativeCPUFaultInjection(nonFiniteAtStep: 3))
        let summary = try await TrainerOrchestrator(config: faultCfg, dependencies: faultDeps).run()
        #expect(summary.status == "completed" && summary.faults.rollbacks == 1 && summary.metrics.completedSteps == 4)

        let noCkptCfg = try makeConfig(runID: "no-ckpt", mode: .train, totalSteps: 3, dir: dir, ckptInterval: 3)
        let noCkptDeps = try DefaultAdapterRegistry.buildDependencies(from: noCkptCfg, faultInjection: NativeCPUFaultInjection(nonFiniteAtStep: 1))
        let abortSummary = try await TrainerOrchestrator(config: noCkptCfg, dependencies: noCkptDeps).run()
        #expect(abortSummary.status.hasPrefix("aborted:"))

        let ckptStore = try AtomicFileCheckpointStore(directory: dir.appendingPathComponent("ckpt").path)
        let probe = RecordingComputeAdapter()
        let resumeCfg = try makeConfig(runID: "resume-train", mode: .train, totalSteps: 5, dir: dir, ckptInterval: 2)
        let payload = try await probe.exportState(step: 2, loss: 0.4, learningRate: 5e-4)
        _ = try await ckptStore.save(runID: "resume-train", generationID: "gen-orig", progress: CheckpointProgress(step: 2, epoch: 0, loss: 0.4, learningRate: 5e-4, lastTelemetrySeq: 9), payload: payload)
        let resumeDeps = TrainerDependencies(backend: probe, checkpointStore: ckptStore, telemetryCollector: SystemAndNvidiaCollector(probeNvidia: false), telemetrySink: NullTelemetrySink())
        let resumed = try await TrainerOrchestrator(config: resumeCfg, dependencies: resumeDeps).run()
        #expect(resumed.status == "completed" && resumed.metrics.completedSteps == 3)
        let stepsRun = await probe.stepsRun
        #expect(stepsRun == [3, 4, 5])
    }

    @Test("TrainerOrchestrator checks deadline before work, skips dry-run/bench emergency saves, and guards epoch exhaustion")
    func deadlineCancellationAndEpochGuard() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("colab-dl-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let dlCfg = try makeConfig(runID: "dl-run", mode: .train, totalSteps: 3, dir: dir, ckptInterval: 1)
        let dlDeps = try DefaultAdapterRegistry.buildDependencies(from: dlCfg)
        let paused = try await TrainerOrchestrator(config: dlCfg, dependencies: dlDeps).run(deadlineSeconds: 1.0)
        #expect(paused.status.hasPrefix("paused:") && paused.metrics.completedSteps == 0 && paused.faults.checkpointsSaved == 0)

        let benchCfg = try makeConfig(runID: "bench-cancel", mode: .bench, totalSteps: 3, dir: dir, ckptInterval: 1)
        let benchDeps = try DefaultAdapterRegistry.buildDependencies(from: benchCfg)
        let cancelled = try await TrainerOrchestrator(config: benchCfg, dependencies: benchDeps) { true }.run()
        #expect(cancelled.status == "cancelled" && cancelled.faults.checkpointsSaved == 0)

        let exhausted = TrainerOrchestrator(config: dlCfg, dependencies: dlDeps, initialEpoch: UInt64.max)
        do {
            try await exhausted.reconfigure(dependencies: dlDeps, config: dlCfg)
            Issue.record("Expected invalidConfiguration on exhausted epoch")
        } catch let err {
            if case .invalidConfiguration = err {} else { Issue.record("Unexpected error: \(err)") }
        }
    }

    @Test("TrainerOrchestrator rejects concurrent run and fences suspended run after reconfigure")
    func singleFlightAndReconfigureFence() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("colab-fence-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let cfgA = try makeConfig(runID: "run-a", mode: .train, totalSteps: 2, dir: dir, ckptInterval: 1)
        let cfgB = try makeConfig(runID: "run-b", mode: .train, totalSteps: 2, dir: dir, ckptInterval: 1)
        let gate = SuspendGate()
        let depsA = TrainerDependencies(backend: gate, checkpointStore: InMemoryCheckpointStore(), telemetryCollector: SystemAndNvidiaCollector(probeNvidia: false), telemetrySink: NullTelemetrySink())
        let depsB = try DefaultAdapterRegistry.buildDependencies(from: cfgB)
        let orch = TrainerOrchestrator(config: cfgA, dependencies: depsA)
        let taskA = Task { try await orch.run() }
        await gate.waitUntilEntered()
        await #expect(throws: ColabTrainerError.self) { _ = try await orch.run() }
        try await orch.reconfigure(dependencies: depsB, config: cfgB)
        await gate.release()
        let summaryA = try await taskA.value
        #expect(summaryA.status == "aborted:reconfigured")
        let summaryB = try await orch.run()
        #expect(summaryB.status == "completed" && summaryB.runID == "run-b")
    }

    private func makeConfig(runID: String, mode: TrainerMode, totalSteps: Int, dir: URL, ckptInterval: Int = 1, dryRun: Bool = false) throws -> TrainerConfig {
        try TrainerConfig(
            identity: RunIdentityConfig(runID: runID, mode: mode, dryRun: dryRun),
            hyperparameters: TrainingHyperparameters(totalSteps: totalSteps, checkpointInterval: ckptInterval, telemetryInterval: 1, learningRate: 1e-3, batchSize: 2, seqLength: 32),
            adapters: AdapterSelection(sink: .jsonlSpool),
            transport: HostTransportConfig(endpointURL: nil),
            watchdog: WatchdogThresholds(maxConsecutiveFailures: 3, deadlineReserveSeconds: 300.0),
            paths: TrainerPaths(checkpointDirectory: dir.appendingPathComponent("ckpt").path, spoolPath: dir.appendingPathComponent("spool.jsonl").path)
        )
    }
}

private actor RecordingComputeAdapter: ComputeBackendAdapter {
    nonisolated let name = "recording-cpu"
    nonisolated let isSyntheticReference = true
    var stepsRun: [Int] = []

    func prepare(config: TrainerConfig, timeoutSeconds: Double) async throws {}
    func trainStep(step: Int, learningRate: Double, config: TrainerConfig, timeoutSeconds: Double) async throws -> StepMetrics {
        stepsRun.append(step)
        return StepMetrics(step: step, loss: 0.3, gradNorm: 0.1, learningRate: learningRate, tokensPerSecond: 100.0, stepDurationMs: 1.0)
    }
    func finetuneStep(step: Int, learningRate: Double, config: TrainerConfig, timeoutSeconds: Double) async throws -> StepMetrics {
        try await trainStep(step: step, learningRate: learningRate, config: config, timeoutSeconds: timeoutSeconds)
    }
    func exportState(step: Int, loss: Double, learningRate: Double) async throws -> Data { Data("step-\(step)".utf8) }
    func restoreState(_ data: Data, expected: CheckpointProgress?, timeoutSeconds: Double) async throws {}
}

private actor SuspendGate: ComputeBackendAdapter {
    nonisolated let name = "suspend-gate"
    nonisolated let isSyntheticReference = true
    private var entered = false
    private var enteredWaiter: CheckedContinuation<Void, Never>?
    private var releaseWaiter: CheckedContinuation<Void, Never>?
    private var released = false

    func waitUntilEntered() async {
        if entered { return }
        await withCheckedContinuation { enteredWaiter = $0 }
    }

    func release() {
        released = true
        releaseWaiter?.resume()
        releaseWaiter = nil
    }

    func prepare(config: TrainerConfig, timeoutSeconds: Double) async throws {
        entered = true
        enteredWaiter?.resume()
        enteredWaiter = nil
        if !released { await withCheckedContinuation { releaseWaiter = $0 } }
    }

    func trainStep(step: Int, learningRate: Double, config: TrainerConfig, timeoutSeconds: Double) async throws -> StepMetrics {
        StepMetrics(step: step, loss: 0.5, gradNorm: 0.1, learningRate: learningRate, tokensPerSecond: 100.0, stepDurationMs: 1.0)
    }

    func finetuneStep(step: Int, learningRate: Double, config: TrainerConfig, timeoutSeconds: Double) async throws -> StepMetrics {
        try await trainStep(step: step, learningRate: learningRate, config: config, timeoutSeconds: timeoutSeconds)
    }

    func exportState(step: Int, loss: Double, learningRate: Double) async throws -> Data { Data("gate".utf8) }
    func restoreState(_ data: Data, expected: CheckpointProgress?, timeoutSeconds: Double) async throws {}
}
