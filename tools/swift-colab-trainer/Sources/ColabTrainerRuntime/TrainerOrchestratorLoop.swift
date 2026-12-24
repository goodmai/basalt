import ColabTrainerCore
import Foundation

extension TrainerOrchestrator {
    func restoreLatestIfPresent(_ ctx: LoopContext, watchdog: inout NumericalWatchdog, state: inout RunCounters) async throws {
        guard let loaded = try await ctx.deps.checkpointStore.loadLatest(runID: ctx.config.runID) else { return }
        guard !isStale(startEpoch: ctx.epoch) else { state.status = "aborted:reconfigured"; return }
        let prog = loaded.record.progress
        guard prog.step >= 0, prog.step <= ctx.config.totalSteps else {
            throw ColabTrainerError.checkpointCorrupted("resumed step \(prog.step) out of 0...\(ctx.config.totalSteps)")
        }
        try await ctx.deps.backend.restoreState(loaded.payload, expected: prog, timeoutSeconds: backendTimeoutSeconds(ctx))
        guard !isStale(startEpoch: ctx.epoch) else { state.status = "aborted:reconfigured"; return }
        let seededBest = min(prog.bestLoss ?? prog.loss, prog.loss)
        watchdog.restoreBestLoss(seededBest)
        state.nextStep = prog.step + 1
        state.furthestAcceptedStep = prog.step
        state.lastAcceptedStep = prog.step
        state.lastSavedStep = prog.step
        state.lastLoss = prog.loss
        state.lr = prog.learningRate
        state.lastKnownGood = SavedCheckpointSnapshot(payload: loaded.payload, step: prog.step, loss: prog.loss, lr: prog.learningRate, completedSteps: 0, tpsSum: 0.0, bestLoss: seededBest)
    }

    func runTelemetryLoop(_ ctx: LoopContext, state: inout RunCounters) async throws {
        let interval = max(1, ctx.config.telemetryInterval)
        for tick in 1 ... ctx.config.totalSteps {
            if isStale(startEpoch: ctx.epoch) { state.status = "aborted:reconfigured"; break }
            if Task.isCancelled || cancelFlag() { state.status = "cancelled"; break }
            if let rem = remainingSeconds(clock: ctx.clock, deadline: ctx.deadline), rem <= ctx.config.watchdog.deadlineReserveSeconds {
                state.status = "paused:colab deadline reserve reached"; break
            }
            let resources = await ctx.deps.telemetryCollector.sample(directory: ctx.config.paths.checkpointDirectory)
            guard !isStale(startEpoch: ctx.epoch) else { state.status = "aborted:reconfigured"; break }
            if tick % interval == 0 {
                try await emitEvent(ctx, state: &state, payload: TelemetryPayload(kind: "resource", resources: resources))
                state.telemetryEmitted += 1
            }
            state.completedSteps += 1
        }
    }

    func runComputeLoop(_ ctx: LoopContext, watchdog: inout NumericalWatchdog, state: inout RunCounters) async throws {
        while state.nextStep <= ctx.config.totalSteps {
            if isStale(startEpoch: ctx.epoch) { state.status = "aborted:reconfigured"; break }
            if try await checkPreStepStop(ctx, watchdog: watchdog, state: &state) { break }
            let step = state.nextStep
            state.backendDirty = true
            let outcome = try await executeOneStepSafe(ctx, step: step, lr: state.lr)
            guard !isStale(startEpoch: ctx.epoch) else { state.status = "aborted:reconfigured"; break }
            let resources = await ctx.deps.telemetryCollector.sample(directory: ctx.config.paths.checkpointDirectory)
            guard !isStale(startEpoch: ctx.epoch) else { state.status = "aborted:reconfigured"; break }
            let remAfter = remainingSeconds(clock: ctx.clock, deadline: ctx.deadline)
            let verdict = watchdog.evaluate(loss: outcome.loss, gradNorm: outcome.gradNorm, resources: resources, remainingDeadlineSeconds: remAfter)
            if try await handleVerdict(verdict, ctx: ctx, metrics: outcome, resources: resources, watchdog: &watchdog, state: &state) { break }
        }
        state.bestLoss = watchdog.bestLoss
    }

    private func checkPreStepStop(_ ctx: LoopContext, watchdog: NumericalWatchdog, state: inout RunCounters) async throws -> Bool {
        if Task.isCancelled || cancelFlag() {
            state.status = "cancelled"
            try await saveEmergencyCheckpointIfEligible(ctx, state: &state, watchdog: watchdog)
            return true
        }
        if let rem = remainingSeconds(clock: ctx.clock, deadline: ctx.deadline), rem <= ctx.config.watchdog.deadlineReserveSeconds {
            state.status = "paused:colab deadline reserve reached"
            try await saveEmergencyCheckpointIfEligible(ctx, state: &state, watchdog: watchdog)
            return true
        }
        let preRes = await ctx.deps.telemetryCollector.sample(directory: ctx.config.paths.checkpointDirectory)
        guard !isStale(startEpoch: ctx.epoch) else { state.status = "aborted:reconfigured"; return true }
        if let free = preRes.freeDiskGB, free < ctx.config.watchdog.minFreeDiskGB {
            state.status = "paused:free disk \(free) GB below threshold"
            try await saveEmergencyCheckpointIfEligible(ctx, state: &state, watchdog: watchdog)
            return true
        }
        if let temp = preRes.gpuTempC, temp >= ctx.config.watchdog.maxTemperatureC {
            state.status = "paused:gpu temperature \(temp) C above limit"
            try await saveEmergencyCheckpointIfEligible(ctx, state: &state, watchdog: watchdog)
            return true
        }
        return false
    }

    private func executeOneStepSafe(_ ctx: LoopContext, step: Int, lr: Double) async throws -> StepMetrics {
        if ctx.config.dryRun {
            let synthLoss = 1.0 / Double(step + 1)
            return StepMetrics(step: step, loss: synthLoss, gradNorm: 0.5, learningRate: lr, tokensPerSecond: Double(ctx.config.batchSize * ctx.config.seqLength) * 10.0, stepDurationMs: 100.0)
        }
        let budget = backendTimeoutSeconds(ctx)
        let metrics: StepMetrics
        do {
            metrics = switch ctx.config.mode {
            case .finetune: try await ctx.deps.backend.finetuneStep(step: step, learningRate: lr, config: ctx.config, timeoutSeconds: budget)
            default: try await ctx.deps.backend.trainStep(step: step, learningRate: lr, config: ctx.config, timeoutSeconds: budget)
            }
        } catch let err as ColabTrainerError {
            switch err {
            case .numericalInstability, .subprocessFailed:
                return StepMetrics(step: step, loss: .nan, gradNorm: .infinity, learningRate: lr, tokensPerSecond: 0.0, stepDurationMs: 0.0)
            default:
                throw err
            }
        }
        guard metrics.step == step, metrics.learningRate.isFinite, metrics.learningRate > 0.0,
              metrics.tokensPerSecond.isFinite, metrics.tokensPerSecond >= 0.0,
              metrics.stepDurationMs.isFinite, metrics.stepDurationMs >= 0.0
        else {
            throw ColabTrainerError.invalidConfiguration("backend returned invalid metrics for step \(step)")
        }
        let actuallyFinite = metrics.loss.isFinite && metrics.gradNorm.isFinite && metrics.learningRate.isFinite
        if metrics.isFinite != actuallyFinite {
            return StepMetrics(step: step, loss: .nan, gradNorm: .infinity, learningRate: lr, tokensPerSecond: 0.0, stepDurationMs: 0.0)
        }
        return metrics
    }
}
