import ColabTrainerCore
import Foundation

extension TrainerOrchestrator {
    func handleVerdict(_ verdict: WatchdogVerdict, ctx: LoopContext, metrics: StepMetrics, resources: ResourceSnapshot, watchdog: inout NumericalWatchdog, state: inout RunCounters) async throws -> Bool {
        switch verdict.action {
        case .continueRun:
            commitAcceptedStep(metrics, state: &state)
            if metrics.step % ctx.config.telemetryInterval == 0 {
                try await emitEvent(ctx, state: &state, payload: TelemetryPayload(kind: ctx.config.mode.rawValue, metrics: metrics, resources: resources))
                state.telemetryEmitted += 1
            }
            if metrics.step % ctx.config.checkpointInterval == 0 && ctx.config.mode != .bench && !ctx.config.dryRun {
                try await saveCheckpointSafe(ctx, step: metrics.step, loss: metrics.loss, lr: state.lr, bestLoss: watchdog.bestLoss, state: &state)
            }
            return false
        case .reduceLRAndRollback:
            return try await performRollback(verdict: verdict, ctx: ctx, metrics: metrics, resources: resources, watchdog: &watchdog, state: &state)
        case .checkpointAndPause:
            state.status = "paused:\(verdict.reason)"
            if isHealthyCandidate(metrics, watchdog: watchdog) {
                watchdog.restoreBestLoss(min(watchdog.bestLoss ?? metrics.loss, metrics.loss))
                commitAcceptedStep(metrics, state: &state)
                try await saveEmergencyCheckpointIfEligible(ctx, state: &state, watchdog: watchdog)
            }
            return true
        case .abortFatal:
            state.status = "aborted:\(verdict.reason)"
            try await emitEvent(ctx, state: &state, payload: TelemetryPayload(kind: "abort", metrics: metrics, resources: resources, message: verdict.reason))
            state.telemetryEmitted += 1
            return true
        }
    }

    private func commitAcceptedStep(_ metrics: StepMetrics, state: inout RunCounters) {
        if metrics.step > state.furthestAcceptedStep {
            state.furthestAcceptedStep = metrics.step
            state.retriesAtCurrentCursor = 0
        }
        state.completedSteps += 1
        state.lastAcceptedStep = metrics.step
        state.nextStep = metrics.step + 1
        state.lastLoss = metrics.loss
        state.tpsSum += metrics.tokensPerSecond
        state.backendDirty = false
    }

    private func isHealthyCandidate(_ metrics: StepMetrics, watchdog: NumericalWatchdog) -> Bool {
        guard metrics.isFinite, metrics.loss >= 0.0, metrics.gradNorm >= 0.0, metrics.gradNorm <= watchdog.thresholds.maxGradNorm else { return false }
        if let best = watchdog.bestLoss, best > 0.0, metrics.loss > best * watchdog.thresholds.maxLossSpikeRatio { return false }
        return true
    }

    private func performRollback(verdict: WatchdogVerdict, ctx: LoopContext, metrics: StepMetrics, resources: ResourceSnapshot, watchdog: inout NumericalWatchdog, state: inout RunCounters) async throws -> Bool {
        guard let good = state.lastKnownGood else {
            state.status = "aborted:no known-good checkpoint for rollback"
            try await emitEvent(ctx, state: &state, payload: TelemetryPayload(kind: "abort", metrics: metrics, resources: resources, message: state.status))
            state.telemetryEmitted += 1
            return true
        }
        state.retriesAtCurrentCursor += 1
        if state.retriesAtCurrentCursor >= ctx.config.watchdog.maxConsecutiveFailures {
            state.status = "aborted:exceeded rollback limit at step \(metrics.step)"
            try await emitEvent(ctx, state: &state, payload: TelemetryPayload(kind: "abort", metrics: metrics, resources: resources, message: state.status))
            state.telemetryEmitted += 1
            return true
        }
        state.rollbacks += 1
        state.lr = max(1e-7, state.lr * 0.5)
        let expected = CheckpointProgress(step: good.step, epoch: ctx.epoch, loss: good.loss, learningRate: good.lr)
        if !ctx.config.dryRun { try await ctx.deps.backend.restoreState(good.payload, expected: expected, timeoutSeconds: backendTimeoutSeconds(ctx)) }
        state.nextStep = good.step + 1
        state.completedSteps = good.completedSteps
        state.tpsSum = good.tpsSum
        state.lastAcceptedStep = good.step
        state.lastLoss = good.loss
        watchdog.restoreBestLoss(good.bestLoss)
        state.backendDirty = false
        try await emitEvent(ctx, state: &state, payload: TelemetryPayload(kind: "rollback", metrics: metrics, resources: resources, message: verdict.reason))
        state.telemetryEmitted += 1
        return false
    }

    func saveEmergencyCheckpointIfEligible(_ ctx: LoopContext, state: inout RunCounters, watchdog: NumericalWatchdog) async throws {
        guard !ctx.config.dryRun, ctx.config.mode != .bench, !isStale(startEpoch: ctx.epoch), !state.backendDirty else { return }
        guard state.lastAcceptedStep > state.lastSavedStep, let loss = state.lastLoss else { return }
        let acceptedStep = state.lastAcceptedStep
        let currentLR = state.lr
        let payload = try await withTaskCancellationShield { try await ctx.deps.backend.exportState(step: acceptedStep, loss: loss, learningRate: currentLR) }
        guard !isStale(startEpoch: ctx.epoch) else { return }
        let progress = CheckpointProgress(step: acceptedStep, epoch: ctx.epoch, loss: loss, learningRate: currentLR, lastTelemetrySeq: state.runSeq, bestLoss: watchdog.bestLoss)
        _ = try await withTaskCancellationShield { try await ctx.deps.checkpointStore.save(runID: ctx.config.runID, generationID: state.generationID, progress: progress, payload: payload) }
        state.lastKnownGood = SavedCheckpointSnapshot(payload: payload, step: acceptedStep, loss: loss, lr: currentLR, completedSteps: state.completedSteps, tpsSum: state.tpsSum, bestLoss: watchdog.bestLoss)
        state.lastSavedStep = acceptedStep
        state.checkpointsSaved += 1
    }

    private func saveCheckpointSafe(_ ctx: LoopContext, step: Int, loss: Double, lr: Double, bestLoss: Double?, state: inout RunCounters) async throws {
        let payload = try await ctx.deps.backend.exportState(step: step, loss: loss, learningRate: lr)
        guard !isStale(startEpoch: ctx.epoch) else { return }
        let progress = CheckpointProgress(step: step, epoch: ctx.epoch, loss: loss, learningRate: lr, lastTelemetrySeq: state.runSeq, bestLoss: bestLoss)
        _ = try await ctx.deps.checkpointStore.save(runID: ctx.config.runID, generationID: state.generationID, progress: progress, payload: payload)
        state.lastKnownGood = SavedCheckpointSnapshot(payload: payload, step: step, loss: loss, lr: lr, completedSteps: state.completedSteps, tpsSum: state.tpsSum, bestLoss: bestLoss)
        state.lastSavedStep = step
        state.checkpointsSaved += 1
    }

    func emitEvent(_ ctx: LoopContext, state: inout RunCounters, payload: TelemetryPayload) async throws {
        state.runSeq &+= 1
        let id = TelemetryIdentity(runID: ctx.config.runID, generationID: state.generationID, epoch: ctx.epoch, seq: state.runSeq)
        let env = TelemetryEnvelope(identity: id, mode: ctx.config.mode, timestampUnix: Date().timeIntervalSince1970, payload: payload)
        try await ctx.deps.telemetrySink.emit(env)
    }

    func buildSummary(_ cfg: TrainerConfig, _ state: RunCounters, finalEpoch: UInt64, synthetic: Bool, statusOverride: String? = nil) -> RunSummary {
        let meanTPS = state.completedSteps > 0 ? state.tpsSum / Double(state.completedSteps) : 0.0
        let metrics = RunMetricsSummary(completedSteps: state.completedSteps, lastLoss: state.lastLoss, bestLoss: state.bestLoss, meanTokensPerSecond: meanTPS, syntheticMetrics: synthetic)
        let faults = RunFaultSummary(rollbacks: state.rollbacks, checkpointsSaved: state.checkpointsSaved, telemetryEmitted: state.telemetryEmitted)
        return RunSummary(runID: cfg.runID, mode: cfg.mode, finalEpoch: finalEpoch, status: statusOverride ?? state.status, metrics: metrics, faults: faults)
    }
}
