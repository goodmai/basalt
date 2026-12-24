import ColabTrainerCore
import Foundation

public actor TrainerOrchestrator {
    var config: TrainerConfig
    var dependencies: TrainerDependencies
    var epoch: UInt64
    var isRunning = false
    let cancelFlag: @Sendable () -> Bool

    public init(
        config: TrainerConfig,
        dependencies: TrainerDependencies,
        initialEpoch: UInt64 = 0,
        cancelFlag: @escaping @Sendable () -> Bool = { false }
    ) {
        self.config = config
        self.dependencies = dependencies
        self.epoch = initialEpoch
        self.cancelFlag = cancelFlag
    }

    public func reconfigure(dependencies: TrainerDependencies, config: TrainerConfig) throws(ColabTrainerError) {
        guard epoch < UInt64.max else {
            throw .invalidConfiguration("orchestrator epoch exhausted")
        }
        self.dependencies = dependencies
        self.config = config
        epoch += 1
    }

    public func currentEpoch() -> UInt64 { epoch }

    public func run(deadlineSeconds: Double? = nil) async throws -> RunSummary {
        guard !isRunning else {
            throw ColabTrainerError.invalidConfiguration("orchestrator run already in progress")
        }
        isRunning = true
        defer { isRunning = false }
        let startEpoch = epoch
        let clock = ContinuousClock()
        let deadlineInstant: ContinuousClock.Instant? = deadlineSeconds.flatMap { secs -> ContinuousClock.Instant? in
            guard secs.isFinite, secs > 0 else { return nil }
            let clampedMs = min(secs * 1_000.0, 86_400_000.0)
            return clock.now + .milliseconds(Int64(clampedMs))
        }
        let activeConfig = config
        let activeDeps = dependencies
        let runGenID = "gen-\(UUID().uuidString.prefix(12))"
        var state = RunCounters(lr: activeConfig.learningRate, generationID: runGenID)
        var watchdog = NumericalWatchdog(thresholds: activeConfig.watchdog)
        let ctx = LoopContext(config: activeConfig, deps: activeDeps, epoch: startEpoch, clock: clock, deadline: deadlineInstant)
        if !activeConfig.dryRun {
            try await activeDeps.backend.prepare(config: activeConfig, timeoutSeconds: backendTimeoutSeconds(ctx))
            guard epoch == startEpoch else {
                return buildSummary(activeConfig, state, finalEpoch: startEpoch, synthetic: activeDeps.backend.isSyntheticReference, statusOverride: "aborted:reconfigured")
            }
            if activeConfig.mode == .train || activeConfig.mode == .finetune {
                try await restoreLatestIfPresent(ctx, watchdog: &watchdog, state: &state)
            }
        }
        defer {
            let budget = boundedFlushSeconds(clock: clock, deadline: deadlineInstant)
            await withTaskCancellationShield {
                try? await activeDeps.telemetrySink.flush(timeoutSeconds: budget)
            }
        }
        switch activeConfig.mode {
        case .telemetry:
            try await runTelemetryLoop(ctx, state: &state)
        case .train, .finetune, .bench:
            try await runComputeLoop(ctx, watchdog: &watchdog, state: &state)
            if (activeConfig.mode == .train || activeConfig.mode == .finetune), state.status == "completed", !isStale(startEpoch: startEpoch) {
                try await saveEmergencyCheckpointIfEligible(ctx, state: &state, watchdog: watchdog)
            }
        }
        let summary = buildSummary(activeConfig, state, finalEpoch: startEpoch, synthetic: activeDeps.backend.isSyntheticReference || activeConfig.dryRun)
        if epoch == startEpoch {
            try? await emitEvent(ctx, state: &state, payload: TelemetryPayload(kind: "summary", message: summary.status))
        }
        return summary
    }

    func remainingSeconds(clock: ContinuousClock, deadline: ContinuousClock.Instant?) -> Double? {
        guard let deadline else { return nil }
        let dur = clock.now.duration(to: deadline)
        return Double(dur.components.seconds) + Double(dur.components.attoseconds) / 1e18
    }

    func backendTimeoutSeconds(_ ctx: LoopContext) -> Double {
        guard let rem = remainingSeconds(clock: ctx.clock, deadline: ctx.deadline) else { return 120.0 }
        return max(0.2, min(120.0, rem))
    }

    func boundedFlushSeconds(clock: ContinuousClock, deadline: ContinuousClock.Instant?) -> Double {
        guard let rem = remainingSeconds(clock: clock, deadline: deadline) else { return 5.0 }
        return max(0.25, min(5.0, rem))
    }

    func isStale(startEpoch: UInt64) -> Bool { epoch != startEpoch }

    struct SavedCheckpointSnapshot {
        let payload: Data
        let step: Int
        let loss: Double
        let lr: Double
        let completedSteps: Int
        let tpsSum: Double
        let bestLoss: Double?
    }

    struct LoopContext {
        let config: TrainerConfig
        let deps: TrainerDependencies
        let epoch: UInt64
        let clock: ContinuousClock
        let deadline: ContinuousClock.Instant?
    }

    struct RunCounters {
        var lr: Double
        let generationID: String
        var runSeq: UInt64 = 0
        var nextStep = 1
        var furthestAcceptedStep = 0
        var retriesAtCurrentCursor = 0
        var completedSteps = 0
        var lastAcceptedStep = 0
        var lastSavedStep = 0
        var lastLoss: Double?
        var bestLoss: Double?
        var rollbacks = 0
        var checkpointsSaved = 0
        var telemetryEmitted = 0
        var tpsSum = 0.0
        var status = "completed"
        var backendDirty = false
        var lastKnownGood: SavedCheckpointSnapshot?
    }
}
