import ColabTrainerCore
import Foundation

public struct NativeCPUFaultInjection: Sendable, Codable, Equatable {
    public let nonFiniteAtStep: Int?
    public let persistentNonFiniteAtStep: Int?
    public let spikeAtStep: Int?
    public let spikeMultiplier: Double

    public init(
        nonFiniteAtStep: Int? = nil,
        persistentNonFiniteAtStep: Int? = nil,
        spikeAtStep: Int? = nil,
        spikeMultiplier: Double = 10.0
    ) {
        self.nonFiniteAtStep = nonFiniteAtStep
        self.persistentNonFiniteAtStep = persistentNonFiniteAtStep
        self.spikeAtStep = spikeAtStep
        self.spikeMultiplier = spikeMultiplier
    }
}

public actor NativeCPUBackendAdapter: ComputeBackendAdapter {
    public nonisolated let name = "cpu-native"
    public nonisolated let isSyntheticReference = true
    private let faultInjection: NativeCPUFaultInjection
    private var triggeredOneShotSteps: Set<Int> = []
    private var weights: [Double] = []
    private var lastStep: Int = 0
    private var lastLoss: Double = 2.5

    public init(faultInjection: NativeCPUFaultInjection = NativeCPUFaultInjection()) {
        self.faultInjection = faultInjection
    }

    public func prepare(config: TrainerConfig, timeoutSeconds: Double = 120.0) async throws {
        _ = timeoutSeconds
        let count = max(16, min(256, config.batchSize * 8))
        var seed = config.seed &+ 0x9E37_79B9_7F4A_7C15
        weights = (0 ..< count).map { idx in
            seed = seed &* 6364136223846793005 &+ UInt64(idx + 1)
            let centered = Double(Int64(bitPattern: seed >> 33)) / Double(Int32.max)
            return centered * 0.25
        }
        lastStep = 0
        lastLoss = computeLoss()
    }

    public func trainStep(step: Int, learningRate: Double, config: TrainerConfig, timeoutSeconds: Double = 120.0) async throws -> StepMetrics {
        _ = timeoutSeconds
        return try runStep(step: step, learningRate: learningRate, scale: 1.0, config: config)
    }

    public func finetuneStep(step: Int, learningRate: Double, config: TrainerConfig, timeoutSeconds: Double = 120.0) async throws -> StepMetrics {
        _ = timeoutSeconds
        return try runStep(step: step, learningRate: learningRate, scale: 0.5, config: config)
    }

    public func exportState(step: Int, loss: Double, learningRate: Double) async throws -> Data {
        try JSONEncoder().encode(SnapshotPayload(step: step, loss: loss, learningRate: learningRate, weights: weights))
    }

    public func restoreState(_ data: Data, expected: CheckpointProgress? = nil, timeoutSeconds: Double = 120.0) async throws {
        _ = timeoutSeconds
        let snapshot = try JSONDecoder().decode(SnapshotPayload.self, from: data)
        if let expected {
            guard snapshot.step == expected.step,
                  snapshot.loss.isFinite, abs(snapshot.loss - expected.loss) <= 1e-9,
                  snapshot.learningRate.isFinite, abs(snapshot.learningRate - expected.learningRate) <= 1e-12
            else {
                throw ColabTrainerError.checkpointCorrupted("cpu checkpoint payload metadata mismatch")
            }
        }
        weights = snapshot.weights
        lastStep = snapshot.step
        lastLoss = snapshot.loss
    }

    private func runStep(step: Int, learningRate: Double, scale: Double, config: TrainerConfig) throws -> StepMetrics {
        let started = ContinuousClock.now
        if weights.isEmpty { weights = Array(repeating: 0.1, count: 32) }
        var gradSq = 0.0
        for idx in weights.indices {
            let target = sin(Double(idx + 1) * 0.25) * 0.1
            let grad = (weights[idx] - target) * scale
            weights[idx] -= learningRate * grad * 100.0
            gradSq += grad * grad
        }
        var loss = computeLoss()
        var gradNorm = gradSq.squareRoot()
        if faultInjection.persistentNonFiniteAtStep == step {
            loss = .nan; gradNorm = .infinity
        } else if faultInjection.nonFiniteAtStep == step && !triggeredOneShotSteps.contains(step) {
            triggeredOneShotSteps.insert(step)
            loss = .nan; gradNorm = .infinity
        } else if faultInjection.spikeAtStep == step {
            loss = max(lastLoss, 1.0) * faultInjection.spikeMultiplier
        }
        lastStep = step
        if loss.isFinite { lastLoss = loss }
        let elapsed = started.duration(to: .now)
        let ms = max(0.05, Double(elapsed.components.seconds) * 1_000.0 + Double(elapsed.components.attoseconds) / 1e15)
        let tokens = Double(config.batchSize * config.seqLength)
        return StepMetrics(step: step, loss: loss, gradNorm: gradNorm, learningRate: learningRate, tokensPerSecond: tokens / (ms / 1_000.0), stepDurationMs: ms)
    }

    private func computeLoss() -> Double {
        var total = 0.0
        for idx in weights.indices {
            let target = sin(Double(idx + 1) * 0.25) * 0.1
            let diff = weights[idx] - target
            total += diff * diff
        }
        return total / Double(max(1, weights.count))
    }

    private struct SnapshotPayload: Codable {
        let step: Int
        let loss: Double
        let learningRate: Double
        let weights: [Double]
    }
}

public actor SubprocessCUDAWorkerAdapter: ComputeBackendAdapter {
    public nonisolated let name = "cuda-subprocess"
    public nonisolated let isSyntheticReference = false
    private let workerCommand: String
    private let workerArguments: [String]
    private let retryPolicy: RetryPolicy
    private var currentState: Data = Data()

    public init(workerCommand: String, workerArguments: [String] = [], retryPolicy: RetryPolicy? = nil) {
        self.workerCommand = workerCommand
        self.workerArguments = workerArguments
        self.retryPolicy = retryPolicy ?? (try! RetryPolicy(maxAttempts: 3, baseDelayMs: 50, maxDelayMs: 500, jitterFraction: 0.1))
    }

    public func prepare(config: TrainerConfig, timeoutSeconds: Double = 120.0) async throws {
        guard FileManager.default.isExecutableFile(atPath: workerCommand) else {
            throw ColabTrainerError.adapterUnavailable("cuda worker not executable at \(workerCommand)")
        }
        let req = WorkerRequest(op: "prepare", step: 0, learningRate: config.learningRate, mode: config.mode.rawValue, stateBase64: nil)
        let resp = try await invokeWithRetry(req, timeoutSeconds: timeoutSeconds)
        guard let initState = Data(base64Encoded: resp.stateBase64) else {
            throw ColabTrainerError.checkpointCorrupted("worker returned invalid base64 state on prepare")
        }
        currentState = initState
    }

    public func trainStep(step: Int, learningRate: Double, config: TrainerConfig, timeoutSeconds: Double = 120.0) async throws -> StepMetrics {
        try await executeStep(op: "train_step", step: step, learningRate: learningRate, mode: config.mode.rawValue, timeoutSeconds: timeoutSeconds)
    }

    public func finetuneStep(step: Int, learningRate: Double, config: TrainerConfig, timeoutSeconds: Double = 120.0) async throws -> StepMetrics {
        try await executeStep(op: "finetune_step", step: step, learningRate: learningRate, mode: config.mode.rawValue, timeoutSeconds: timeoutSeconds)
    }

    public func exportState(step: Int, loss: Double, learningRate: Double) async throws -> Data {
        try JSONEncoder().encode(StateEnvelope(step: step, loss: loss, learningRate: learningRate, opaque: currentState))
    }

    public func restoreState(_ data: Data, expected: CheckpointProgress? = nil, timeoutSeconds: Double = 120.0) async throws {
        let decoded = try JSONDecoder().decode(StateEnvelope.self, from: data)
        if let expected {
            guard decoded.step == expected.step,
                  decoded.loss.isFinite, abs(decoded.loss - expected.loss) <= 1e-9,
                  decoded.learningRate.isFinite, abs(decoded.learningRate - expected.learningRate) <= 1e-12
            else {
                throw ColabTrainerError.checkpointCorrupted("cuda checkpoint payload metadata mismatch")
            }
        }
        let req = WorkerRequest(op: "restore_state", step: decoded.step, learningRate: decoded.learningRate, mode: "restore", stateBase64: decoded.opaque.base64EncodedString())
        let resp = try await invokeWithRetry(req, timeoutSeconds: timeoutSeconds)
        guard let restored = Data(base64Encoded: resp.stateBase64) else {
            throw ColabTrainerError.checkpointCorrupted("worker returned invalid base64 state on restore")
        }
        currentState = restored
    }

    private func executeStep(op: String, step: Int, learningRate: Double, mode: String, timeoutSeconds: Double) async throws -> StepMetrics {
        let req = WorkerRequest(op: op, step: step, learningRate: learningRate, mode: mode, stateBase64: currentState.base64EncodedString())
        let resp = try await invokeWithRetry(req, timeoutSeconds: timeoutSeconds)
        guard let metrics = resp.metrics, let nextState = Data(base64Encoded: resp.stateBase64) else {
            throw ColabTrainerError.subprocessFailed(exitCode: -2, detail: "worker response missing metrics or valid stateBase64")
        }
        let actuallyFinite = metrics.loss.isFinite && metrics.gradNorm.isFinite && metrics.learningRate.isFinite
        guard metrics.isFinite == actuallyFinite else {
            throw ColabTrainerError.numericalInstability("worker reported contradictory isFinite=\(metrics.isFinite)")
        }
        if actuallyFinite {
            currentState = nextState
        }
        return metrics
    }

    private func invokeWithRetry(_ req: WorkerRequest, timeoutSeconds: Double) async throws -> WorkerResponse {
        let budget = timeoutSeconds.isFinite ? max(0.1, min(timeoutSeconds, 86_400.0)) : 120.0
        let clock = ContinuousClock()
        let deadline = clock.now + .milliseconds(Int64((budget * 1_000.0).rounded()))
        var lastError: any Error = ColabTrainerError.subprocessFailed(exitCode: -1, detail: "worker failed")
        for attempt in 1 ... retryPolicy.maxAttempts {
            let rem = remainingSeconds(clock: clock, deadline: deadline)
            guard rem >= 0.1 else {
                throw ColabTrainerError.subprocessFailed(exitCode: -1, detail: "cuda worker deadline budget exhausted")
            }
            do {
                let raw = try invokeOnce(req, timeoutSeconds: rem)
                return try JSONDecoder().decode(WorkerResponse.self, from: raw)
            } catch let err as ColabTrainerError {
                if case .numericalInstability = err { throw err }
                lastError = err
            } catch {
                lastError = error
            }
            if attempt < retryPolicy.maxAttempts {
                let delayMs = Double(retryPolicy.delayMilliseconds(attempt: attempt, seed: UInt64(max(0, req.step)))) / 1_000.0
                let remAfter = remainingSeconds(clock: clock, deadline: deadline)
                guard remAfter > 0.1 else { break }
                let sleepMs = Int64(min(delayMs, remAfter - 0.05) * 1_000.0)
                if sleepMs > 0 { try await Task.sleep(for: .milliseconds(sleepMs)) }
            }
        }
        throw lastError
    }

    private func remainingSeconds(clock: ContinuousClock, deadline: ContinuousClock.Instant) -> Double {
        let dur = clock.now.duration(to: deadline)
        return Double(dur.components.seconds) + Double(dur.components.attoseconds) / 1e18
    }

    private func invokeOnce(_ req: WorkerRequest, timeoutSeconds: Double) throws -> Data {
        let payload = try JSONEncoder().encode(req)
        let result = try BoundedSubprocess.run(executable: workerCommand, arguments: workerArguments, stdinData: payload, timeoutSeconds: timeoutSeconds)
        if result.timedOut { throw ColabTrainerError.subprocessFailed(exitCode: -1, detail: "cuda worker timed out") }
        if result.exitCode == 137 { throw ColabTrainerError.subprocessFailed(exitCode: 137, detail: "cuda worker killed (possible OOM)") }
        if result.exitCode != 0 {
            let errText = String(decoding: result.stderr, as: UTF8.self)
            if errText.localizedCaseInsensitiveContains("nan") || errText.localizedCaseInsensitiveContains("inf") {
                throw ColabTrainerError.numericalInstability(errText)
            }
            throw ColabTrainerError.subprocessFailed(exitCode: result.exitCode, detail: errText)
        }
        return result.stdout
    }

    private struct WorkerRequest: Codable {
        let op: String
        let step: Int
        let learningRate: Double
        let mode: String
        let stateBase64: String?
    }

    private struct WorkerResponse: Codable {
        let metrics: StepMetrics?
        let stateBase64: String
    }

    private struct StateEnvelope: Codable {
        let step: Int
        let loss: Double
        let learningRate: Double
        let opaque: Data
    }
}
