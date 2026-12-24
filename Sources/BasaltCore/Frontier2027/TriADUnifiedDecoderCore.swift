import Foundation

public enum TriADError: Error, Sendable, Equatable, LocalizedError {
    case invalidConfiguration(String)
    case invalidSequenceLength(Int)
    case invalidObservation(String)
    case invalidRank(Int)
    case invalidSpectrum(String)
    case unsupportedLayer(String)
    case shapeMismatch(String)
    case nonFiniteTensor(String)
    case modelError(String)

    public var errorDescription: String? {
        switch self {
        case .invalidConfiguration(let detail),
             .invalidObservation(let detail),
             .invalidSpectrum(let detail),
             .unsupportedLayer(let detail),
             .shapeMismatch(let detail),
             .nonFiniteTensor(let detail),
             .modelError(let detail):
            detail
        case .invalidSequenceLength(let length):
            "triad: sequence length must be non-negative, got \(length)"
        case .invalidRank(let rank):
            "triad: SVD rank must be positive, got \(rank)"
        }
    }
}

public enum TriADDecodingMode: String, Sendable, Equatable, CaseIterable, Codable {
    case autoregressive
    case blockDiffusion
    case fullDiffusion
}

public struct TriADSchedulerConfig: Sendable, Equatable, Codable {
    public let initialMode: TriADDecodingMode
    public let blockSize: Int
    public let confidenceBand: ClosedRange<Double>
    public let entropyBand: ClosedRange<Double>
    public let minDwellSteps: Int
    public let hysteresisCount: Int

    public var lowConfidenceThreshold: Double { confidenceBand.lowerBound }
    public var highConfidenceThreshold: Double { confidenceBand.upperBound }
    public var lowEntropyThreshold: Double { entropyBand.lowerBound }
    public var highEntropyThreshold: Double { entropyBand.upperBound }

    public init(
        initialMode: TriADDecodingMode = .autoregressive,
        blockSize: Int = 8,
        confidenceBand: ClosedRange<Double> = 0.55 ... 0.85,
        entropyBand: ClosedRange<Double> = 0.25 ... 0.65,
        minDwellSteps: Int = 2,
        hysteresisCount: Int = 2
    ) {
        self.initialMode = initialMode
        self.blockSize = blockSize
        self.confidenceBand = confidenceBand
        self.entropyBand = entropyBand
        self.minDwellSteps = minDwellSteps
        self.hysteresisCount = hysteresisCount
    }

    public func validated() throws(TriADError) -> Self {
        guard blockSize >= 1 else {
            throw .invalidConfiguration("triad: blockSize must be >= 1, got \(blockSize)")
        }
        guard minDwellSteps >= 1 else {
            throw .invalidConfiguration("triad: minDwellSteps must be >= 1, got \(minDwellSteps)")
        }
        guard hysteresisCount >= 1 else {
            throw .invalidConfiguration("triad: hysteresisCount must be >= 1, got \(hysteresisCount)")
        }
        guard confidenceBand.lowerBound.isFinite,
              confidenceBand.upperBound.isFinite,
              confidenceBand.lowerBound >= 0.0,
              confidenceBand.upperBound <= 1.0,
              confidenceBand.lowerBound < confidenceBand.upperBound
        else {
            throw .invalidConfiguration("triad: confidenceBand must satisfy 0 <= low < high <= 1")
        }
        guard entropyBand.lowerBound.isFinite,
              entropyBand.upperBound.isFinite,
              entropyBand.lowerBound >= 0.0,
              entropyBand.upperBound <= 1.0,
              entropyBand.lowerBound < entropyBand.upperBound
        else {
            throw .invalidConfiguration("triad: entropyBand must satisfy 0 <= low < high <= 1")
        }
        return self
    }
}

public struct TriADStepObservation: Sendable, Equatable {
    public let stepIndex: Int
    public let meanConfidence: Double
    public let normalizedEntropy: Double
    public let maskedFraction: Double
    public let remainingTokens: Int

    public init(
        stepIndex: Int,
        meanConfidence: Double,
        normalizedEntropy: Double,
        maskedFraction: Double = 1.0,
        remainingTokens: Int = 1
    ) {
        self.stepIndex = stepIndex
        self.meanConfidence = meanConfidence
        self.normalizedEntropy = normalizedEntropy
        self.maskedFraction = maskedFraction
        self.remainingTokens = remainingTokens
    }

    func validate() throws(TriADError) {
        guard stepIndex >= 0 else {
            throw .invalidObservation("triad: stepIndex must be >= 0, got \(stepIndex)")
        }
        guard remainingTokens >= 0 else {
            throw .invalidObservation("triad: remainingTokens must be >= 0, got \(remainingTokens)")
        }
        guard meanConfidence.isFinite, (0.0 ... 1.0).contains(meanConfidence) else {
            throw .invalidObservation("triad: meanConfidence must be finite in [0, 1]")
        }
        guard normalizedEntropy.isFinite, (0.0 ... 1.0).contains(normalizedEntropy) else {
            throw .invalidObservation("triad: normalizedEntropy must be finite in [0, 1]")
        }
        guard maskedFraction.isFinite, (0.0 ... 1.0).contains(maskedFraction) else {
            throw .invalidObservation("triad: maskedFraction must be finite in [0, 1]")
        }
    }
}

public struct TriADModeDecision: Sendable, Equatable {
    public let previousMode: TriADDecodingMode
    public let selectedMode: TriADDecodingMode
    public let candidateMode: TriADDecodingMode
    public let switched: Bool
    public let requiresCacheRealign: Bool
    public let epoch: UInt64
    public let effectiveBlockSize: Int
    public let reason: String
}

public struct TriADSchedulerState: Sendable, Equatable {
    public let mode: TriADDecodingMode
    public let stepsInCurrentMode: Int
    public let pendingMode: TriADDecodingMode?
    public let pendingStreak: Int
    public let epoch: UInt64
    public let lastStepIndex: Int?

    public init(initialMode: TriADDecodingMode = .autoregressive) {
        self.mode = initialMode
        self.stepsInCurrentMode = 0
        self.pendingMode = nil
        self.pendingStreak = 0
        self.epoch = 0
        self.lastStepIndex = nil
    }

    init(
        mode: TriADDecodingMode,
        stepsInCurrentMode: Int,
        pendingMode: TriADDecodingMode?,
        pendingStreak: Int,
        epoch: UInt64,
        lastStepIndex: Int?
    ) {
        self.mode = mode
        self.stepsInCurrentMode = stepsInCurrentMode
        self.pendingMode = pendingMode
        self.pendingStreak = pendingStreak
        self.epoch = epoch
        self.lastStepIndex = lastStepIndex
    }
}

public struct TriADSVDQualityReport: Sendable, Equatable {
    public let requestedRank: Int
    public let retainedRank: Int
    public let totalEnergy: Double
    public let retainedEnergy: Double
    public let explainedEnergyRatio: Double
    public let relativeFrobeniusError: Double
    public let isZeroSpectrum: Bool

    public init(requestedRank: Int, retainedRank: Int, totalEnergy: Double, retainedEnergy: Double, explainedEnergyRatio: Double, relativeFrobeniusError: Double) {
        (self.requestedRank, self.retainedRank, self.totalEnergy, self.retainedEnergy, self.explainedEnergyRatio, self.relativeFrobeniusError, self.isZeroSpectrum) = (requestedRank, retainedRank, totalEnergy, retainedEnergy, explainedEnergyRatio, relativeFrobeniusError, totalEnergy == 0.0)
    }
}

public enum TriADModeSchedulerCore: Sendable {
    public static func recommendMode(
        observation: TriADStepObservation,
        config: TriADSchedulerConfig
    ) throws(TriADError) -> TriADDecodingMode {
        _ = try config.validated()
        try observation.validate()
        if observation.remainingTokens == 0 || observation.maskedFraction == 0.0 {
            return .autoregressive
        }
        if observation.meanConfidence <= config.lowConfidenceThreshold
            || observation.normalizedEntropy >= config.highEntropyThreshold
        {
            return .autoregressive
        }
        let highConfidence = observation.meanConfidence >= config.highConfidenceThreshold
        let lowEntropy = observation.normalizedEntropy <= config.lowEntropyThreshold
        if highConfidence && lowEntropy && observation.remainingTokens >= config.blockSize {
            return .fullDiffusion
        }
        return observation.remainingTokens >= 2 ? .blockDiffusion : .autoregressive
    }

    public static func effectiveBlockSize(
        for mode: TriADDecodingMode,
        remainingTokens: Int,
        config: TriADSchedulerConfig
    ) -> Int {
        guard remainingTokens > 0 else { return 0 }
        return switch mode {
        case .autoregressive: 1
        case .blockDiffusion: min(max(1, config.blockSize), remainingTokens)
        case .fullDiffusion: remainingTokens
        }
    }

    public static func step(
        state: TriADSchedulerState,
        observation: TriADStepObservation,
        config: TriADSchedulerConfig
    ) throws(TriADError) -> (state: TriADSchedulerState, decision: TriADModeDecision) {
        _ = try config.validated()
        try observation.validate()
        if let lastStep = state.lastStepIndex, observation.stepIndex <= lastStep {
            throw .invalidObservation("triad: stepIndex must strictly increase (\(observation.stepIndex) <= \(lastStep))")
        }
        let candidate = try recommendMode(observation: observation, config: config)
        let elapsedInMode = state.stepsInCurrentMode + 1
        if candidate == state.mode {
            return stayResult(state: state, candidate: candidate, observation: observation, config: config, reason: "aligned")
        }
        let nextStreak = state.pendingMode == candidate ? state.pendingStreak + 1 : 1
        guard elapsedInMode >= config.minDwellSteps, nextStreak >= config.hysteresisCount else {
            let pendingState = TriADSchedulerState(
                mode: state.mode,
                stepsInCurrentMode: elapsedInMode,
                pendingMode: candidate,
                pendingStreak: nextStreak,
                epoch: state.epoch,
                lastStepIndex: observation.stepIndex
            )
            let reason = elapsedInMode < config.minDwellSteps ? "dwell_hold" : "hysteresis_hold"
            let decision = TriADModeDecision(
                previousMode: state.mode,
                selectedMode: state.mode,
                candidateMode: candidate,
                switched: false,
                requiresCacheRealign: false,
                epoch: state.epoch,
                effectiveBlockSize: effectiveBlockSize(for: state.mode, remainingTokens: observation.remainingTokens, config: config),
                reason: reason
            )
            return (pendingState, decision)
        }
        let nextEpoch = state.epoch == UInt64.max ? UInt64.max : state.epoch + 1
        let nextState = TriADSchedulerState(
            mode: candidate,
            stepsInCurrentMode: 0,
            pendingMode: nil,
            pendingStreak: 0,
            epoch: nextEpoch,
            lastStepIndex: observation.stepIndex
        )
        let decision = TriADModeDecision(
            previousMode: state.mode,
            selectedMode: candidate,
            candidateMode: candidate,
            switched: true,
            requiresCacheRealign: true,
            epoch: nextEpoch,
            effectiveBlockSize: effectiveBlockSize(for: candidate, remainingTokens: observation.remainingTokens, config: config),
            reason: "mode_switch"
        )
        return (nextState, decision)
    }

    private static func stayResult(
        state: TriADSchedulerState,
        candidate: TriADDecodingMode,
        observation: TriADStepObservation,
        config: TriADSchedulerConfig,
        reason: String
    ) -> (state: TriADSchedulerState, decision: TriADModeDecision) {
        let nextState = TriADSchedulerState(
            mode: state.mode,
            stepsInCurrentMode: state.stepsInCurrentMode + 1,
            pendingMode: nil,
            pendingStreak: 0,
            epoch: state.epoch,
            lastStepIndex: observation.stepIndex
        )
        let decision = TriADModeDecision(
            previousMode: state.mode,
            selectedMode: state.mode,
            candidateMode: candidate,
            switched: false,
            requiresCacheRealign: false,
            epoch: state.epoch,
            effectiveBlockSize: effectiveBlockSize(for: state.mode, remainingTokens: observation.remainingTokens, config: config),
            reason: reason
        )
        return (nextState, decision)
    }
}

extension TriADModeSchedulerCore {
    public static func attentionMaskMatrix(
        mode: TriADDecodingMode,
        sequenceLength: Int,
        blockSize: Int
    ) throws(TriADError) -> [[Bool]] {
        guard sequenceLength >= 0, sequenceLength <= 16_384 else {
            throw .invalidSequenceLength(sequenceLength)
        }
        guard blockSize >= 1 else {
            throw .invalidConfiguration("triad: blockSize must be >= 1, got \(blockSize)")
        }
        guard sequenceLength > 0 else { return [] }
        var matrix: [[Bool]] = []
        matrix.reserveCapacity(sequenceLength)
        for row in 0 ..< sequenceLength {
            var maskRow = [Bool](repeating: false, count: sequenceLength)
            for col in 0 ..< sequenceLength {
                maskRow[col] = switch mode {
                case .autoregressive: col <= row
                case .blockDiffusion: (col / blockSize) <= (row / blockSize)
                case .fullDiffusion: true
                }
            }
            matrix.append(maskRow)
        }
        return matrix
    }

    public static func evaluateSVDSpectrum(
        singularValues: [Double],
        rank: Int
    ) throws(TriADError) -> TriADSVDQualityReport {
        guard rank > 0 else {
            throw .invalidRank(rank)
        }
        for value in singularValues {
            guard value.isFinite, value >= 0.0 else {
                throw .invalidSpectrum("triad: singular values must be finite and non-negative")
            }
        }
        let sorted = singularValues.sorted(by: >)
        guard let maxSigma = sorted.first, maxSigma > 0.0 else {
            return TriADSVDQualityReport(
                requestedRank: rank,
                retainedRank: 0,
                totalEnergy: 0.0,
                retainedEnergy: 0.0,
                explainedEnergyRatio: 1.0,
                relativeFrobeniusError: 0.0
            )
        }
        let keepCount = min(rank, sorted.count)
        var scaledTotal = 0.0
        var scaledRetained = 0.0
        var retainedNonZero = 0
        for (index, value) in sorted.enumerated() {
            let scaled = value / maxSigma
            let energy = scaled * scaled
            scaledTotal += energy
            if index < keepCount {
                scaledRetained += energy
                if value > 0.0 {
                    retainedNonZero += 1
                }
            }
        }
        let explained = min(max(scaledRetained / scaledTotal, 0.0), 1.0)
        let tailFraction = max(0.0, scaledTotal - scaledRetained) / scaledTotal
        let maxSq = maxSigma * maxSigma
        let totalEnergy = scaledTotal * maxSq
        guard totalEnergy.isFinite else {
            throw .invalidSpectrum("triad: singular value energy overflowed Double")
        }
        return TriADSVDQualityReport(
            requestedRank: rank,
            retainedRank: retainedNonZero,
            totalEnergy: totalEnergy,
            retainedEnergy: min(totalEnergy, scaledRetained * maxSq),
            explainedEnergyRatio: explained,
            relativeFrobeniusError: tailFraction.squareRoot()
        )
    }
}
