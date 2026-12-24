import Foundation

public enum LaLanDPRIMEError: Error, Sendable, Equatable, LocalizedError {
    case invalidContextLength(Int, max: Int)
    case invalidPromptLength(Int, seqLen: Int)
    case invalidDiffusionStep(step: Int, totalSteps: Int)
    case invalidScheduleParameter(name: String, value: Double)
    case invalidTokenID(name: String, value: Int, vocabSize: Int)
    case vocabularyMismatch(expected: Int, actual: Int)
    case shapeMismatch(expected: [Int], actual: [Int])
    case lengthMismatch(expected: Int, actual: Int)
    case emptyInput(label: String)
    case nonFiniteValue(label: String)
    case invalidDecayFloor(min: Double, max: Double)
    case diagnosticsFailure(DiagnosticsProbeMathError)

    public var errorDescription: String? {
        switch self {
        case .invalidContextLength(let actual, let max):
            "context length \(actual) outside 1...\(max)"
        case .invalidPromptLength(let promptLength, let seqLen):
            "prompt length \(promptLength) outside 0...\(seqLen)"
        case .invalidDiffusionStep(let step, let totalSteps):
            "diffusion step \(step) out of bounds for totalSteps \(totalSteps)"
        case .invalidScheduleParameter(let name, let value):
            "invalid schedule parameter \(name)=\(value)"
        case .invalidTokenID(let name, let value, let vocabSize):
            "token \(name)=\(value) outside 0..<\(vocabSize)"
        case .vocabularyMismatch(let expected, let actual):
            "vocabulary mismatch: expected \(expected), got \(actual)"
        case .shapeMismatch(let expected, let actual):
            "shape mismatch: expected \(expected), got \(actual)"
        case .lengthMismatch(let expected, let actual):
            "length mismatch: expected \(expected), got \(actual)"
        case .emptyInput(let label):
            "\(label) must not be empty"
        case .nonFiniteValue(let label):
            "\(label) contains a non-finite value"
        case .invalidDecayFloor(let min, let max):
            "invalid decay logit bounds [\(min), \(max)]"
        case .diagnosticsFailure(let error):
            "SSM diagnostics failed: \(error)"
        }
    }
}

public struct LaLanDConfig: Sendable, Codable, Equatable {
    public static let maxContextLength = 65_536

    public let contextLength: Int
    public let totalSteps: Int
    public let maskTokenID: Int
    public let vocabSize: Int
    public let minMaskFraction: Double

    public init(
        contextLength: Int = Self.maxContextLength,
        totalSteps: Int = 16,
        maskTokenID: Int,
        vocabSize: Int,
        minMaskFraction: Double = 0.0
    ) {
        self.contextLength = contextLength
        self.totalSteps = totalSteps
        self.maskTokenID = maskTokenID
        self.vocabSize = vocabSize
        self.minMaskFraction = minMaskFraction
    }

    public func validated() throws(LaLanDPRIMEError) -> Self {
        guard contextLength >= 1, contextLength <= Self.maxContextLength else {
            throw .invalidContextLength(contextLength, max: Self.maxContextLength)
        }
        guard totalSteps >= 1 else {
            throw .invalidDiffusionStep(step: 0, totalSteps: totalSteps)
        }
        guard vocabSize >= 2 else {
            throw .vocabularyMismatch(expected: 2, actual: vocabSize)
        }
        guard maskTokenID >= 0, maskTokenID < vocabSize else {
            throw .invalidTokenID(name: "maskTokenID", value: maskTokenID, vocabSize: vocabSize)
        }
        guard minMaskFraction.isFinite, (0.0 ... 1.0).contains(minMaskFraction) else {
            throw .invalidScheduleParameter(name: "minMaskFraction", value: minMaskFraction)
        }
        return self
    }
}

public struct LaLanDStepPlan: Sendable, Equatable {
    public let step: Int
    public let totalSteps: Int
    public let currentNoiseLevel: Double
    public let nextNoiseLevel: Double
    public let transferCount: Int
    public let remainingMaskCount: Int

    public init(
        step: Int,
        totalSteps: Int,
        currentNoiseLevel: Double,
        nextNoiseLevel: Double,
        transferCount: Int,
        remainingMaskCount: Int
    ) {
        self.step = step
        self.totalSteps = totalSteps
        self.currentNoiseLevel = currentNoiseLevel
        self.nextNoiseLevel = nextNoiseLevel
        self.transferCount = transferCount
        self.remainingMaskCount = remainingMaskCount
    }
}

public enum LaLanDScheduleCore: Sendable {
    public static func noiseSchedule(
        step: Int,
        totalSteps: Int,
        minFraction: Double = 0.0
    ) throws(LaLanDPRIMEError) -> Double {
        guard totalSteps >= 1 else {
            throw .invalidDiffusionStep(step: step, totalSteps: totalSteps)
        }
        guard step >= 0, step <= totalSteps else {
            throw .invalidDiffusionStep(step: step, totalSteps: totalSteps)
        }
        guard minFraction.isFinite, (0.0 ... 1.0).contains(minFraction) else {
            throw .invalidScheduleParameter(name: "minFraction", value: minFraction)
        }
        if step == 0 { return 0.0 }
        if step == totalSteps { return 1.0 }
        let ratio = Double(step) / Double(totalSteps)
        let halfSin = sin(0.5 * .pi * ratio)
        let cosine = halfSin * halfSin
        return max(minFraction, min(1.0, cosine))
    }

    public static func planStep(
        step: Int,
        totalSteps: Int,
        remainingMasks: Int,
        minFraction: Double = 0.0
    ) throws(LaLanDPRIMEError) -> LaLanDStepPlan {
        guard totalSteps >= 1, step >= 1, step <= totalSteps else {
            throw .invalidDiffusionStep(step: step, totalSteps: totalSteps)
        }
        guard remainingMasks >= 0 else {
            throw .invalidScheduleParameter(name: "remainingMasks", value: Double(remainingMasks))
        }
        let current = try noiseSchedule(step: step, totalSteps: totalSteps, minFraction: minFraction)
        let next = step == 1 ? 0.0 : try noiseSchedule(step: step - 1, totalSteps: totalSteps, minFraction: minFraction)
        let transferCount: Int
        if remainingMasks == 0 {
            transferCount = 0
        } else if step == 1 {
            transferCount = remainingMasks
        } else {
            let dropRatio = current > 0.0 ? max(0.0, (current - next) / current) : 1.0
            let scaled = (Double(remainingMasks) * dropRatio).rounded(.up)
            transferCount = scaled >= Double(remainingMasks) ? remainingMasks : min(remainingMasks, max(1, Int(scaled)))
        }
        return LaLanDStepPlan(
            step: step,
            totalSteps: totalSteps,
            currentNoiseLevel: current,
            nextNoiseLevel: next,
            transferCount: transferCount,
            remainingMaskCount: remainingMasks
        )
    }

    public static func selectUnmaskPositions(
        confidences: [Double],
        maskedMask: [Bool],
        count: Int
    ) throws(LaLanDPRIMEError) -> [Int] {
        guard confidences.count == maskedMask.count else {
            throw .lengthMismatch(expected: maskedMask.count, actual: confidences.count)
        }
        guard count >= 0 else {
            throw .invalidScheduleParameter(name: "count", value: Double(count))
        }
        var maskedIndices: [Int] = []
        maskedIndices.reserveCapacity(maskedMask.count)
        for idx in confidences.indices {
            guard confidences[idx].isFinite else {
                throw .nonFiniteValue(label: "confidences")
            }
            if maskedMask[idx] {
                maskedIndices.append(idx)
            }
        }
        guard count > 0, !maskedIndices.isEmpty else { return [] }
        maskedIndices.sort { lhs, rhs in
            if confidences[lhs] != confidences[rhs] {
                return confidences[lhs] > confidences[rhs]
            }
            return lhs < rhs
        }
        return Array(maskedIndices.prefix(min(count, maskedIndices.count)))
    }

    public static func bidirectionalLinearRecurrenceReference(
        values: [Double],
        width: Int,
        forwardDecay: [Double],
        backwardDecay: [Double],
        fuseAlpha: Double = 0.5
    ) throws(LaLanDPRIMEError) -> [Double] {
        guard !values.isEmpty else { throw .emptyInput(label: "values") }
        guard width >= 1, values.count.isMultiple(of: width) else {
            throw .shapeMismatch(expected: [max(1, width)], actual: [values.count])
        }
        let seqLen = values.count / width
        guard seqLen <= LaLanDConfig.maxContextLength else {
            throw .invalidContextLength(seqLen, max: LaLanDConfig.maxContextLength)
        }
        guard forwardDecay.count == values.count else {
            throw .lengthMismatch(expected: values.count, actual: forwardDecay.count)
        }
        guard backwardDecay.count == values.count else {
            throw .lengthMismatch(expected: values.count, actual: backwardDecay.count)
        }
        guard fuseAlpha.isFinite, (0.0 ... 1.0).contains(fuseAlpha) else {
            throw .invalidScheduleParameter(name: "fuseAlpha", value: fuseAlpha)
        }
        try validateRecurrenceVectors(values: values, forwardDecay: forwardDecay, backwardDecay: backwardDecay)
        return runBidirectionalScan(
            values: values,
            width: width,
            forwardDecay: forwardDecay,
            backwardDecay: backwardDecay,
            fuseAlpha: fuseAlpha
        )
    }

    private static func validateRecurrenceVectors(
        values: [Double],
        forwardDecay: [Double],
        backwardDecay: [Double]
    ) throws(LaLanDPRIMEError) {
        for idx in values.indices {
            guard values[idx].isFinite else { throw .nonFiniteValue(label: "values") }
            guard forwardDecay[idx].isFinite else { throw .nonFiniteValue(label: "forwardDecay") }
            guard backwardDecay[idx].isFinite else { throw .nonFiniteValue(label: "backwardDecay") }
            guard (0.0 ... 1.0).contains(forwardDecay[idx]) else {
                throw .invalidScheduleParameter(name: "forwardDecay", value: forwardDecay[idx])
            }
            guard (0.0 ... 1.0).contains(backwardDecay[idx]) else {
                throw .invalidScheduleParameter(name: "backwardDecay", value: backwardDecay[idx])
            }
        }
    }

    private static func runBidirectionalScan(
        values: [Double],
        width: Int,
        forwardDecay: [Double],
        backwardDecay: [Double],
        fuseAlpha: Double
    ) -> [Double] {
        let seqLen = values.count / width
        var fwd = Array(repeating: 0.0, count: values.count)
        var stateFwd = Array(repeating: 0.0, count: width)
        for step in 0 ..< seqLen {
            let base = step * width
            for dim in 0 ..< width {
                let updated = forwardDecay[base + dim] * stateFwd[dim] + values[base + dim]
                stateFwd[dim] = updated
                fwd[base + dim] = updated
            }
        }
        var out = Array(repeating: 0.0, count: values.count)
        var stateBwd = Array(repeating: 0.0, count: width)
        let oneMinus = 1.0 - fuseAlpha
        for step in (0 ..< seqLen).reversed() {
            let base = step * width
            for dim in 0 ..< width {
                let updated = backwardDecay[base + dim] * stateBwd[dim] + values[base + dim]
                stateBwd[dim] = updated
                out[base + dim] = fuseAlpha * fwd[base + dim] + oneMinus * updated
            }
        }
        return out
    }
}

public struct PRIMEScheduleConfig: Sendable, Codable, Equatable {
    public let totalSteps: Int
    public let betaStart: Double
    public let betaEnd: Double
    public let decayLogitFloor: Double
    public let decayLogitCeiling: Double
    public let maxNoiseNorm: Double

    public init(
        totalSteps: Int = 100,
        betaStart: Double = 1e-4,
        betaEnd: Double = 0.02,
        decayLogitFloor: Double = -8.0,
        decayLogitCeiling: Double = -1e-4,
        maxNoiseNorm: Double = 0.5
    ) {
        self.totalSteps = totalSteps
        self.betaStart = betaStart
        self.betaEnd = betaEnd
        self.decayLogitFloor = decayLogitFloor
        self.decayLogitCeiling = decayLogitCeiling
        self.maxNoiseNorm = maxNoiseNorm
    }

    public static let maxTotalSteps = 100_000

    public func validated() throws(LaLanDPRIMEError) -> Self {
        guard totalSteps >= 1, totalSteps <= Self.maxTotalSteps else {
            throw .invalidDiffusionStep(step: 0, totalSteps: totalSteps)
        }
        guard betaStart.isFinite, betaStart > 0.0, betaStart < 1.0 else {
            throw .invalidScheduleParameter(name: "betaStart", value: betaStart)
        }
        guard betaEnd.isFinite, betaEnd > 0.0, betaEnd < 1.0, betaStart <= betaEnd else {
            throw .invalidScheduleParameter(name: "betaEnd", value: betaEnd)
        }
        guard decayLogitFloor.isFinite, decayLogitCeiling.isFinite,
              decayLogitFloor < decayLogitCeiling, decayLogitCeiling <= 0.0
        else {
            throw .invalidDecayFloor(min: decayLogitFloor, max: decayLogitCeiling)
        }
        guard maxNoiseNorm.isFinite, maxNoiseNorm >= 0.0 else {
            throw .invalidScheduleParameter(name: "maxNoiseNorm", value: maxNoiseNorm)
        }
        return self
    }
}

public struct PRIMEDiffusionNoiseParams: Sendable, Equatable {
    public let step: Int
    public let beta: Double
    public let alpha: Double
    public let alphaBar: Double
    public let signalScale: Double
    public let noiseScale: Double

    public init(
        step: Int,
        beta: Double,
        alpha: Double,
        alphaBar: Double,
        signalScale: Double,
        noiseScale: Double
    ) {
        self.step = step
        self.beta = beta
        self.alpha = alpha
        self.alphaBar = alphaBar
        self.signalScale = signalScale
        self.noiseScale = noiseScale
    }
}

public struct PRIMETemporalMetrics: Sendable, Codable, Equatable {
    public let meanStepDeltaNorm: Double
    public let maxStepDeltaNorm: Double
    public let spectralDecayRatio: Double
    public let clampedFraction: Double
    public let isBounded: Bool
    public let totalElements: Int

    public init(
        meanStepDeltaNorm: Double,
        maxStepDeltaNorm: Double,
        spectralDecayRatio: Double,
        clampedFraction: Double,
        isBounded: Bool,
        totalElements: Int
    ) {
        self.meanStepDeltaNorm = meanStepDeltaNorm
        self.maxStepDeltaNorm = maxStepDeltaNorm
        self.spectralDecayRatio = spectralDecayRatio
        self.clampedFraction = clampedFraction
        self.isBounded = isBounded
        self.totalElements = totalElements
    }
}

public enum PRIMEStabilizerCore: Sendable {
    public static func diffusionNoiseParams(
        step: Int,
        config: PRIMEScheduleConfig
    ) throws(LaLanDPRIMEError) -> PRIMEDiffusionNoiseParams {
        let cfg = try config.validated()
        guard step >= 0, step < cfg.totalSteps else {
            throw .invalidDiffusionStep(step: step, totalSteps: cfg.totalSteps)
        }
        var logAlphaBar = 0.0
        var stepBeta = cfg.betaStart
        let denom = Double(max(1, cfg.totalSteps - 1))
        for idx in 0 ... step {
            let ratio = cfg.totalSteps == 1 ? 0.0 : Double(idx) / denom
            let beta = cfg.betaStart + (cfg.betaEnd - cfg.betaStart) * ratio
            logAlphaBar += log1p(-beta)
            stepBeta = beta
        }
        let alpha = 1.0 - stepBeta
        let alphaBar = min(1.0, max(0.0, exp(logAlphaBar)))
        return PRIMEDiffusionNoiseParams(
            step: step,
            beta: stepBeta,
            alpha: alpha,
            alphaBar: alphaBar,
            signalScale: sqrt(alphaBar),
            noiseScale: sqrt(max(0.0, 1.0 - alphaBar))
        )
    }

    public static func clampDecayLogits(
        _ logits: [Double],
        floor: Double,
        ceiling: Double
    ) throws(LaLanDPRIMEError) -> (clamped: [Double], clampedCount: Int) {
        guard !logits.isEmpty else { throw .emptyInput(label: "decayLogits") }
        guard floor.isFinite, ceiling.isFinite, floor < ceiling, ceiling <= 0.0 else {
            throw .invalidDecayFloor(min: floor, max: ceiling)
        }
        var out: [Double] = []
        out.reserveCapacity(logits.count)
        var count = 0
        for value in logits {
            guard value.isFinite else { throw .nonFiniteValue(label: "decayLogits") }
            let clipped = min(ceiling, max(floor, value))
            if clipped != value { count += 1 }
            out.append(clipped)
        }
        return (out, count)
    }

    public static func evaluateTemporalRegularization(
        stepNorms: [Double],
        clampedFraction: Double,
        maxStepDeltaNorm: Double
    ) throws(LaLanDPRIMEError) -> PRIMETemporalMetrics {
        guard !stepNorms.isEmpty else { throw .emptyInput(label: "stepNorms") }
        guard clampedFraction.isFinite, (0.0 ... 1.0).contains(clampedFraction) else {
            throw .invalidScheduleParameter(name: "clampedFraction", value: clampedFraction)
        }
        guard maxStepDeltaNorm.isFinite, maxStepDeltaNorm >= 0.0 else {
            throw .invalidScheduleParameter(name: "maxStepDeltaNorm", value: maxStepDeltaNorm)
        }
        for value in stepNorms {
            guard value.isFinite, value >= 0.0 else {
                throw .nonFiniteValue(label: "stepNorms")
            }
        }
        var sumDelta = 0.0
        var maxDelta = 0.0
        if stepNorms.count > 1 {
            for idx in 1 ..< stepNorms.count {
                let delta = abs(stepNorms[idx] - stepNorms[idx - 1])
                sumDelta += delta
                if delta > maxDelta { maxDelta = delta }
            }
        }
        let meanDelta = stepNorms.count > 1 ? sumDelta / Double(stepNorms.count - 1) : 0.0
        let first = stepNorms[0]
        let last = stepNorms[stepNorms.count - 1]
        let ratio = first > 0.0 ? last / first : 0.0
        return PRIMETemporalMetrics(
            meanStepDeltaNorm: meanDelta,
            maxStepDeltaNorm: maxDelta,
            spectralDecayRatio: ratio,
            clampedFraction: clampedFraction,
            isBounded: maxDelta <= maxStepDeltaNorm && ratio.isFinite,
            totalElements: stepNorms.count
        )
    }
}
