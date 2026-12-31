import BasaltCore
import Foundation
import MLX

public struct MicroJevLinearHead: Sendable, Codable, Equatable, Hashable {
    public let inputDim: Int
    public let outputDim: Int
    public let weights: [Float]
    public let bias: [Float]?
    public let labels: [String]?

    enum CodingKeys: String, CodingKey {
        case inputDim = "input_dim"
        case outputDim = "output_dim"
        case weights
        case bias
        case labels
    }

    public init(inputDim: Int, outputDim: Int, weights: [Float], bias: [Float]? = nil, labels: [String]? = nil) throws(BasaltError) {
        if let labels, labels.count != outputDim || !MicroJevProfile.custom(labels: labels).hasValidLabels {
            throw .invalidRequestStructure(details: "micro-jev head requires one distinct, nonempty label per output")
        }
        try Self.validate(inputDim: inputDim, outputDim: outputDim, weights: weights, bias: bias)
        self.inputDim = inputDim
        self.outputDim = outputDim
        self.weights = weights
        self.bias = bias
        self.labels = labels
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let inputDim = try container.decode(Int.self, forKey: .inputDim)
        let outputDim = try container.decode(Int.self, forKey: .outputDim)
        let weights = try container.decode([Float].self, forKey: .weights)
        let bias = try container.decodeIfPresent([Float].self, forKey: .bias)
        let labels = try container.decodeIfPresent([String].self, forKey: .labels)
        do {
            try self.init(inputDim: inputDim, outputDim: outputDim, weights: weights, bias: bias, labels: labels)
        } catch {
            throw DecodingError.dataCorrupted(
                DecodingError.Context(codingPath: decoder.codingPath, debugDescription: error.localizedDescription)
            )
        }
    }

    package func matches(_ profile: MicroJevProfile) -> Bool {
        outputDim == profile.labels.count && (labels == nil || labels == profile.labels)
    }

    public func project(_ hidden: MLXArray) throws(BasaltError) -> [Float] {
        let vector = try Self.extractLastVector(hidden, expectedDim: inputDim)
        let weightMatrix = MLXArray(weights, [outputDim, inputDim])
        var logits = MLX.matmul(vector, weightMatrix.T)
        if let bias {
            logits = logits + MLXArray(bias, [outputDim])
        }
        let flat = logits.asType(.float32).reshaped(outputDim)
        MLX.eval(flat)
        return flat.asArray(Float.self)
    }

    private static func validate(
        inputDim: Int,
        outputDim: Int,
        weights: [Float],
        bias: [Float]?
    ) throws(BasaltError) {
        guard inputDim > 0, outputDim >= 2 else {
            throw .invalidRequestStructure(details: "micro-jev linear head requires inputDim > 0 and outputDim >= 2")
        }
        let (expectedWeights, overflow) = outputDim.multipliedReportingOverflow(by: inputDim)
        guard !overflow, weights.count == expectedWeights else {
            throw .invalidRequestStructure(details: "micro-jev linear head weights count mismatch")
        }
        guard weights.allSatisfy({ $0.isFinite }) else {
            throw .invalidRequestStructure(details: "micro-jev linear head weights must be finite")
        }
        if let bias {
            guard bias.count == outputDim, bias.allSatisfy({ $0.isFinite }) else {
                throw .invalidRequestStructure(details: "micro-jev linear head bias must have \(outputDim) finite values")
            }
        }
    }

    private static func extractLastVector(_ hidden: MLXArray, expectedDim: Int) throws(BasaltError) -> MLXArray {
        guard hidden.dtype == .float16 || hidden.dtype == .bfloat16 || hidden.dtype == .float32 else {
            throw .invalidRequestStructure(details: "micro-jev linear head requires float16, bfloat16, or float32 hidden state")
        }
        switch hidden.ndim {
        case 1:
            guard hidden.dim(0) == expectedDim else {
                throw .invalidRequestStructure(details: "micro-jev hidden dim \(hidden.dim(0)) != expected \(expectedDim)")
            }
            return hidden.asType(.float32)
        case 2:
            guard hidden.dim(0) > 0, hidden.dim(1) == expectedDim else {
                throw .invalidRequestStructure(details: "micro-jev 2D hidden shape \(hidden.shape) incompatible with dim \(expectedDim)")
            }
            let last = hidden.dim(0) - 1
            return hidden[last ..< (last + 1), 0 ..< expectedDim].reshaped(expectedDim).asType(.float32)
        case 3:
            guard hidden.dim(0) == 1, hidden.dim(1) > 0, hidden.dim(2) == expectedDim else {
                throw .invalidRequestStructure(details: "micro-jev 3D hidden shape \(hidden.shape) incompatible with [1, seq>0, \(expectedDim)]")
            }
            let last = hidden.dim(1) - 1
            return hidden[0 ..< 1, last ..< (last + 1), 0 ..< expectedDim].reshaped(expectedDim).asType(.float32)
        default:
            throw .invalidRequestStructure(details: "micro-jev hidden rank \(hidden.ndim) unsupported; expected 1D, 2D, or 3D")
        }
    }
}

public struct MicroJevGuardrailConfig: Sendable, Codable, Equatable, Hashable {
    public var profile: MicroJevProfile
    public var calibration: MicroJevCalibration
    public var threshold: Double?
    public var latencyBudgetMs: Double
    public var enforceLatencyBudget: Bool

    enum CodingKeys: String, CodingKey {
        case profile
        case calibration
        case threshold
        case latencyBudgetMs = "latency_budget_ms"
        case enforceLatencyBudget = "enforce_latency_budget"
    }

    public init(
        profile: MicroJevProfile = .shellGuard,
        calibration: MicroJevCalibration = .identity,
        threshold: Double? = nil,
        latencyBudgetMs: Double = MicroJevClassifierCore.defaultLatencyBudgetMs,
        enforceLatencyBudget: Bool = false
    ) {
        self.profile = profile
        self.calibration = calibration
        self.threshold = threshold
        self.latencyBudgetMs = latencyBudgetMs
        self.enforceLatencyBudget = enforceLatencyBudget
    }
}

public struct MicroJevGuardrailResult: Sendable, Codable, Equatable, Hashable {
    public let decision: MicroJevDecision
    public let elapsedMs: Double
    public let latencyBudgetMs: Double
    public let withinLatencyBudget: Bool
    public let runtimeError: String?

    public var action: MicroJevAction { decision.action }
    public var predictedLabel: String? { decision.predictedLabel }
    public var topCandidateLabel: String? { decision.topCandidateLabel }
    public var predictedIndex: Int? { decision.predictedIndex }
    public var confidence: Double { decision.confidence }
    public var margin: Double { decision.margin }
    public var isFailClosed: Bool { decision.isFailClosed }
    public var failureReason: MicroJevFailureReason? { decision.failureReason }
    public var profile: MicroJevProfile { decision.profile }

    enum CodingKeys: String, CodingKey {
        case decision
        case elapsedMs = "elapsed_ms"
        case latencyBudgetMs = "latency_budget_ms"
        case withinLatencyBudget = "within_latency_budget"
        case runtimeError = "runtime_error"
    }

    public init(
        decision: MicroJevDecision,
        elapsedMs: Double,
        latencyBudgetMs: Double,
        withinLatencyBudget: Bool,
        runtimeError: String? = nil
    ) {
        self.decision = decision
        self.elapsedMs = elapsedMs
        self.latencyBudgetMs = latencyBudgetMs
        self.withinLatencyBudget = withinLatencyBudget
        self.runtimeError = runtimeError
    }
}

public struct MicroJevGuardrailRunner: Sendable {
    public typealias LogitExtractor = @Sendable (String) async throws -> [Float]
    public typealias HiddenExtractor = @Sendable (String) async throws -> [Float]
    public typealias ClockNow = @Sendable () -> ContinuousClock.Instant

    public let config: MicroJevGuardrailConfig
    private let extractor: LogitExtractor
    private let readout: MicroJevReadout
    private let clock: ClockNow

    public init(
        config: MicroJevGuardrailConfig = MicroJevGuardrailConfig(),
        clock: @escaping ClockNow = { ContinuousClock.now },
        extractor: @escaping LogitExtractor
    ) {
        self.config = config
        self.clock = clock
        self.extractor = extractor
        self.readout = .providedLogits
    }

    public init(
        config: MicroJevGuardrailConfig = MicroJevGuardrailConfig(),
        head: MicroJevLinearHead,
        clock: @escaping ClockNow = { ContinuousClock.now },
        hiddenExtractor: @escaping HiddenExtractor
    ) {
        self.config = config
        self.clock = clock
        self.readout = .linear(labels: head.labels)
        self.extractor = { input in
            let hidden = try await hiddenExtractor(input)
            guard hidden.count == head.inputDim else {
                throw BasaltError.invalidRequestStructure(
                    details: "micro-jev hidden vector count \(hidden.count) != head inputDim \(head.inputDim)"
                )
            }
            return try head.project(MLXArray(hidden, [head.inputDim]))
        }
    }

    public func evaluate(
        _ input: String,
        profile: MicroJevProfile? = nil,
        calibration: MicroJevCalibration? = nil,
        threshold: Double? = nil,
        latencyBudgetMs: Double? = nil
    ) async -> MicroJevGuardrailResult {
        let started = clock()
        let resolved = resolvedConfig(
            profile: profile,
            calibration: calibration,
            threshold: threshold,
            latencyBudgetMs: latencyBudgetMs
        )
        if let preflight = Self.preflightFailure(input: input, config: resolved) {
            return Self.failClosedResult(
                config: resolved,
                elapsedMs: Self.elapsedMilliseconds(from: started, to: clock()),
                reason: preflight.reason,
                runtimeError: preflight.error
            )
        }
        let rawLogits: [Float]
        do {
            rawLogits = try await extractor(input)
        } catch {
            let reasonText = error is CancellationError ? "cancelled" : error.localizedDescription
            return Self.failClosedResult(
                config: resolved,
                elapsedMs: Self.elapsedMilliseconds(from: started, to: clock()),
                reason: .emptyLogits,
                runtimeError: reasonText
            )
        }
        return Self.finalize(
            rawLogits: rawLogits,
            readout: readout,
            config: resolved,
            elapsedMs: Self.elapsedMilliseconds(from: started, to: clock())
        )
    }

    public func classify(
        _ input: String,
        profile: MicroJevProfile? = nil,
        calibration: MicroJevCalibration? = nil,
        threshold: Double? = nil,
        latencyBudgetMs: Double? = nil
    ) async -> MicroJevGuardrailResult {
        await evaluate(
            input,
            profile: profile,
            calibration: calibration,
            threshold: threshold,
            latencyBudgetMs: latencyBudgetMs
        )
    }

    public func route(
        _ input: String,
        profile: MicroJevProfile? = nil,
        calibration: MicroJevCalibration? = nil,
        threshold: Double? = nil,
        latencyBudgetMs: Double? = nil
    ) async -> MicroJevGuardrailResult {
        let target = profile ?? (config.profile.isFailClosedGuard ? .fiveWayIntentRouter : config.profile)
        return await evaluate(
            input,
            profile: target,
            calibration: calibration,
            threshold: threshold,
            latencyBudgetMs: latencyBudgetMs
        )
    }

    public func evaluate(
        hidden: MLXArray,
        head: MicroJevLinearHead,
        profile: MicroJevProfile? = nil,
        calibration: MicroJevCalibration? = nil,
        threshold: Double? = nil
    ) -> MicroJevGuardrailResult {
        let started = clock()
        let resolved = resolvedConfig(
            profile: profile,
            calibration: calibration,
            threshold: threshold,
            latencyBudgetMs: nil
        )
        if let preflight = Self.preflightFailure(input: nil, config: resolved) {
            return Self.failClosedResult(
                config: resolved,
                elapsedMs: Self.elapsedMilliseconds(from: started, to: clock()),
                reason: preflight.reason,
                runtimeError: preflight.error
            )
        }
        let rawLogits: [Float]
        do {
            rawLogits = try head.project(hidden)
        } catch {
            return Self.failClosedResult(
                config: resolved,
                elapsedMs: Self.elapsedMilliseconds(from: started, to: clock()),
                reason: .emptyLogits,
                runtimeError: error.localizedDescription
            )
        }
        return Self.finalize(
            rawLogits: rawLogits,
            readout: .linear(labels: head.labels),
            config: resolved,
            elapsedMs: Self.elapsedMilliseconds(from: started, to: clock())
        )
    }
}

private extension MicroJevGuardrailRunner {
    func resolvedConfig(
        profile: MicroJevProfile?,
        calibration: MicroJevCalibration?,
        threshold: Double?,
        latencyBudgetMs: Double?
    ) -> MicroJevGuardrailConfig {
        let resolvedProfile = profile ?? config.profile
        return MicroJevGuardrailConfig(
            profile: resolvedProfile,
            calibration: calibration ?? config.calibration,
            threshold: threshold ?? config.threshold ?? resolvedProfile.defaultThreshold,
            latencyBudgetMs: latencyBudgetMs ?? config.latencyBudgetMs,
            enforceLatencyBudget: config.enforceLatencyBudget
        )
    }

    static func preflightFailure(
        input: String?,
        config: MicroJevGuardrailConfig
    ) -> (reason: MicroJevFailureReason, error: String)? {
        guard config.profile.hasValidLabels else { return (.invalidLabels, "invalid_labels") }
        guard config.calibration.isValid(forLabelCount: config.profile.labels.count) else {
            return (.invalidCalibration, "invalid_calibration")
        }
        let threshold = config.threshold ?? config.profile.defaultThreshold
        guard threshold.isFinite, threshold > 0.0, threshold <= 1.0 else {
            return (.invalidThreshold, "invalid_threshold")
        }
        guard config.latencyBudgetMs.isFinite, config.latencyBudgetMs > 0.0 else {
            return (.emptyLogits, "invalid_latency_budget")
        }
        if let input, input.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            return (.emptyLogits, "empty_input")
        }
        return nil
    }

    static func finalize(
        rawLogits: [Float],
        readout: MicroJevReadout,
        config: MicroJevGuardrailConfig,
        elapsedMs: Double
    ) -> MicroJevGuardrailResult {
        guard elapsedMs.isFinite, elapsedMs >= 0.0 else {
            return failClosedResult(
                config: config,
                elapsedMs: elapsedMs,
                reason: .emptyLogits,
                runtimeError: "invalid_clock_duration"
            )
        }
        let withinBudget = config.latencyBudgetMs.isFinite
            && config.latencyBudgetMs > 0.0
            && elapsedMs <= config.latencyBudgetMs
        if config.enforceLatencyBudget, !withinBudget {
            return failClosedResult(
                config: config,
                elapsedMs: elapsedMs,
                reason: .emptyLogits,
                runtimeError: "latency_budget_exceeded"
            )
        }
        let choiceLogits = rawLogits.map { Double($0) }
        var decision = MicroJevClassifierCore.classify(
            choiceLogits: choiceLogits,
            profile: config.profile,
            calibration: config.calibration,
            threshold: config.threshold,
            latencyMs: elapsedMs
        )
        readout.enforceBinding(on: &decision)
        decision.telemetry.exceededLatencyBudget = !withinBudget
        return MicroJevGuardrailResult(
            decision: decision,
            elapsedMs: elapsedMs,
            latencyBudgetMs: config.latencyBudgetMs,
            withinLatencyBudget: withinBudget,
            runtimeError: nil
        )
    }

    static func failClosedResult(
        config: MicroJevGuardrailConfig,
        elapsedMs: Double,
        reason: MicroJevFailureReason,
        runtimeError: String
    ) -> MicroJevGuardrailResult {
        let validElapsed = elapsedMs.isFinite && elapsedMs >= 0.0
        let validBudget = config.latencyBudgetMs.isFinite && config.latencyBudgetMs > 0.0
        let sanitizedMs = validElapsed ? elapsedMs : 0.0
        let sanitizedBudget = validBudget ? config.latencyBudgetMs : MicroJevClassifierCore.defaultLatencyBudgetMs
        let withinBudget = validElapsed && validBudget && sanitizedMs <= sanitizedBudget
        let rawThreshold = config.threshold ?? config.profile.defaultThreshold
        let sanitizedThreshold = rawThreshold.isFinite && rawThreshold > 0.0 && rawThreshold <= 1.0 ? rawThreshold : 1.0
        let action = config.profile.failClosedAction
        let telemetry = MicroJevTelemetrySnapshot(
            microJevMs: sanitizedMs,
            decision: action,
            margin: 0.0,
            profile: config.profile,
            exceededLatencyBudget: !withinBudget
        )
        let decision = MicroJevDecision(
            action: action,
            scores: .empty,
            threshold: sanitizedThreshold,
            failureReason: reason,
            telemetry: telemetry
        )
        return MicroJevGuardrailResult(
            decision: decision,
            elapsedMs: sanitizedMs,
            latencyBudgetMs: sanitizedBudget,
            withinLatencyBudget: withinBudget,
            runtimeError: runtimeError
        )
    }

    static func elapsedMilliseconds(from start: ContinuousClock.Instant, to end: ContinuousClock.Instant) -> Double {
        let duration = end - start
        return Double(duration.components.seconds) * 1000.0 + Double(duration.components.attoseconds) / 1e15
    }
}
