import Foundation

public enum HourglassScaleError: Error, Equatable, Sendable {
    case invalidSequenceLength(Int)
    case invalidDownsampleFactor(Int)
    case invalidWidth(outer: Int, inner: Int)
    case invalidHeadConfiguration(width: Int, heads: Int)
}

public struct HourglassScalePlan: Codable, Equatable, Sendable {
    public let sequenceLength: Int
    public let downsampleFactor: Int
    public let outerWidth: Int
    public let innerWidth: Int
    public let outerHeads: Int
    public let innerHeads: Int

    public init(
        sequenceLength: Int,
        downsampleFactor: Int,
        outerWidth: Int,
        innerWidth: Int,
        outerHeads: Int,
        innerHeads: Int
    ) {
        self.sequenceLength = sequenceLength
        self.downsampleFactor = downsampleFactor
        self.outerWidth = outerWidth
        self.innerWidth = innerWidth
        self.outerHeads = outerHeads
        self.innerHeads = innerHeads
    }

    public func validated() throws(HourglassScaleError) -> Self {
        guard sequenceLength >= 1 else { throw .invalidSequenceLength(sequenceLength) }
        guard downsampleFactor >= 1 else { throw .invalidDownsampleFactor(downsampleFactor) }
        guard outerWidth >= 1, innerWidth >= 1, innerWidth <= outerWidth else {
            throw .invalidWidth(outer: outerWidth, inner: innerWidth)
        }
        guard outerHeads >= 1, outerWidth % outerHeads == 0 else {
            throw .invalidHeadConfiguration(width: outerWidth, heads: outerHeads)
        }
        guard innerHeads >= 1, innerWidth % innerHeads == 0 else {
            throw .invalidHeadConfiguration(width: innerWidth, heads: innerHeads)
        }
        return self
    }

    public var rightShiftAmount: Int { downsampleFactor - 1 }

    public var shortenedLength: Int {
        (sequenceLength + downsampleFactor - 1) / downsampleFactor
    }

    public var paddedLength: Int {
        shortenedLength * downsampleFactor
    }

    public var rightPadAmount: Int {
        paddedLength - sequenceLength
    }

    public func upsampleSourceGroup(forOutputPosition position: Int) -> Int {
        guard downsampleFactor > 0 else { return 0 }
        return max(0, position) / downsampleFactor
    }

    public func upsampleSubSlot(forOutputPosition position: Int) -> Int {
        guard downsampleFactor > 0 else { return 0 }
        return max(0, position) % downsampleFactor
    }

    public func maxInnerInputPosition(forOutputPosition position: Int) -> Int {
        let group = upsampleSourceGroup(forOutputPosition: position)
        let windowEndShifted = (group + 1) * downsampleFactor - 1
        return max(0, windowEndShifted - rightShiftAmount)
    }

    public func verifyStrictCausality() -> Bool {
        guard sequenceLength >= 1, downsampleFactor >= 1 else { return false }
        for position in 0 ..< sequenceLength {
            if maxInnerInputPosition(forOutputPosition: position) > position {
                return false
            }
        }
        return true
    }

    public var innerAttentionFlopRatio: Double {
        guard sequenceLength > 0, outerWidth > 0 else { return 1.0 }
        let seqRatio = Double(shortenedLength) / Double(sequenceLength)
        let widthRatio = Double(innerWidth) / Double(outerWidth)
        return seqRatio * seqRatio * widthRatio
    }
}

public enum MatryoshkaSliceError: Error, Equatable, Sendable {
    case invalidFullDimensions
    case invalidWidth(requested: Int, full: Int)
    case invalidHeads(requested: Int, kvRequested: Int, fullHeads: Int, fullKVHeads: Int)
    case invalidIntermediateWidth(requested: Int, full: Int)
    case invalidDepth(requested: Int, full: Int)
}

public struct MatryoshkaModelDimensions: Codable, Equatable, Sendable {
    public let hiddenSize: Int
    public let heads: Int
    public let kvHeads: Int
    public let headDim: Int
    public let intermediateSize: Int
    public let layerCount: Int

    public init(
        hiddenSize: Int,
        heads: Int,
        kvHeads: Int,
        headDim: Int,
        intermediateSize: Int,
        layerCount: Int
    ) {
        self.hiddenSize = hiddenSize
        self.heads = heads
        self.kvHeads = kvHeads
        self.headDim = headDim
        self.intermediateSize = intermediateSize
        self.layerCount = layerCount
    }

    public func validated() throws(MatryoshkaSliceError) -> Self {
        let valid = hiddenSize >= 1
            && heads >= 1
            && kvHeads >= 1
            && headDim >= 1
            && intermediateSize >= 1
            && layerCount >= 1
            && heads % kvHeads == 0
        guard valid else { throw .invalidFullDimensions }
        return self
    }
}

public struct MatryoshkaSavingsEstimate: Codable, Equatable, Sendable {
    public let widthRetention: Double
    public let depthRetention: Double
    public let kvCacheRetention: Double
    public let parameterRetention: Double
    public let flopRetention: Double

    public var memorySavingsFraction: Double {
        max(0.0, 1.0 - parameterRetention)
    }

    public var flopSavingsFraction: Double {
        max(0.0, 1.0 - flopRetention)
    }
}

public struct MatryoshkaSliceSpec: Codable, Equatable, Sendable {
    public let width: Int
    public let heads: Int
    public let kvHeads: Int
    public let intermediateWidth: Int
    public let depth: Int

    public init(
        width: Int,
        heads: Int,
        kvHeads: Int,
        intermediateWidth: Int,
        depth: Int
    ) {
        self.width = width
        self.heads = heads
        self.kvHeads = kvHeads
        self.intermediateWidth = intermediateWidth
        self.depth = depth
    }

    public func validated(against full: MatryoshkaModelDimensions) throws(MatryoshkaSliceError) -> Self {
        let checkedFull = try full.validated()
        guard width >= 1, width <= checkedFull.hiddenSize else {
            throw .invalidWidth(requested: width, full: checkedFull.hiddenSize)
        }
        let validHeads = heads >= 1
            && kvHeads >= 1
            && heads <= checkedFull.heads
            && kvHeads <= checkedFull.kvHeads
            && heads % kvHeads == 0
        guard validHeads else {
            throw .invalidHeads(
                requested: heads,
                kvRequested: kvHeads,
                fullHeads: checkedFull.heads,
                fullKVHeads: checkedFull.kvHeads
            )
        }
        guard intermediateWidth >= 1, intermediateWidth <= checkedFull.intermediateSize else {
            throw .invalidIntermediateWidth(requested: intermediateWidth, full: checkedFull.intermediateSize)
        }
        guard depth >= 1, depth <= checkedFull.layerCount else {
            throw .invalidDepth(requested: depth, full: checkedFull.layerCount)
        }
        return self
    }

    public func savingsEstimate(against full: MatryoshkaModelDimensions) throws(MatryoshkaSliceError) -> MatryoshkaSavingsEstimate {
        let checkedFull = try full.validated()
        _ = try validated(against: checkedFull)
        let widthRatio = Double(width) / Double(checkedFull.hiddenSize)
        let depthRatio = Double(depth) / Double(checkedFull.layerCount)
        let kvRatio = Double(depth * kvHeads) / Double(checkedFull.layerCount * checkedFull.kvHeads)
        let fullAttnParams = Double(2 * checkedFull.hiddenSize * (checkedFull.heads + checkedFull.kvHeads) * checkedFull.headDim)
        let sliceAttnParams = Double(2 * width * (heads + kvHeads) * checkedFull.headDim)
        let fullFfnParams = Double(3 * checkedFull.hiddenSize * checkedFull.intermediateSize)
        let sliceFfnParams = Double(3 * width * intermediateWidth)
        let paramRatio = depthRatio * (sliceAttnParams + sliceFfnParams) / max(fullAttnParams + fullFfnParams, 1.0)
        return MatryoshkaSavingsEstimate(
            widthRetention: widthRatio,
            depthRetention: depthRatio,
            kvCacheRetention: kvRatio,
            parameterRetention: paramRatio,
            flopRetention: paramRatio
        )
    }
}

public enum SafeBridgePolicyError: Error, Equatable, Sendable {
    case invalidLoopRange(minLoops: Int, maxLoops: Int)
    case invalidTolerance(Double)
    case invalidNormBound(Double)
    case invalidOscillationConfig
    case invalidEntropyBounds(min: Double?, max: Double?)
    case invalidRefusalAlignment(Double)
}

public enum SafeBridgeTripReason: Codable, Equatable, Sendable {
    case nonFiniteState
    case normExplosion(ratio: Double)
    case perStepGrowthExceeded(ratio: Double)
    case oscillationDetected(signFlips: Int)
    case entropyOutOfBounds(entropy: Double)
    case refusalDriftExceeded(alignment: Double)
}

public enum SafeBridgeLoopDecision: Codable, Equatable, Sendable {
    case continueLoop
    case converged(step: Int, relativeDelta: Double)
    case maxLoopsReached(step: Int)
    case tripped(SafeBridgeTripReason)
}

public struct SafeBridgeSignalMetrics: Codable, Equatable, Sendable {
    public var deltaCosine: Double?
    public var twoStepCycleRatio: Double?
    public var entropy: Double?
    public var refusalAlignment: Double?

    public init(
        deltaCosine: Double? = nil,
        twoStepCycleRatio: Double? = nil,
        entropy: Double? = nil,
        refusalAlignment: Double? = nil
    ) {
        self.deltaCosine = deltaCosine
        self.twoStepCycleRatio = twoStepCycleRatio
        self.entropy = entropy
        self.refusalAlignment = refusalAlignment
    }
}

public struct SafeBridgeStepObservation: Codable, Equatable, Sendable {
    public let step: Int
    public let hiddenNorm: Double
    public let deltaNorm: Double
    public let nonFiniteCount: Int
    public let signals: SafeBridgeSignalMetrics

    public init(
        step: Int,
        hiddenNorm: Double,
        deltaNorm: Double,
        nonFiniteCount: Int = 0,
        signals: SafeBridgeSignalMetrics = SafeBridgeSignalMetrics()
    ) {
        self.step = step
        self.hiddenNorm = hiddenNorm
        self.deltaNorm = deltaNorm
        self.nonFiniteCount = nonFiniteCount
        self.signals = signals
    }
}

public struct SafeBridgeStepTelemetry: Codable, Equatable, Sendable {
    public let step: Int
    public let hiddenNorm: Double
    public let deltaNorm: Double
    public let relativeDelta: Double
    public let normGrowthRatio: Double
    public let signals: SafeBridgeSignalMetrics
    public let decision: SafeBridgeLoopDecision
}

public struct SafeBridgeNormBounds: Codable, Equatable, Sendable {
    public var maxAbsolute: Double
    public var maxGrowthRatio: Double
    public var maxPerStepGrowthRatio: Double

    public init(
        maxAbsolute: Double = 1e4,
        maxGrowthRatio: Double = 8.0,
        maxPerStepGrowthRatio: Double = 3.0
    ) {
        self.maxAbsolute = maxAbsolute
        self.maxGrowthRatio = maxGrowthRatio
        self.maxPerStepGrowthRatio = maxPerStepGrowthRatio
    }
}

public struct SafeBridgeOscillationBounds: Codable, Equatable, Sendable {
    public var cosineThreshold: Double
    public var maxSignFlips: Int
    public var twoStepCycleRatio: Double

    public init(
        cosineThreshold: Double = -0.5,
        maxSignFlips: Int = 2,
        twoStepCycleRatio: Double = 0.25
    ) {
        self.cosineThreshold = cosineThreshold
        self.maxSignFlips = maxSignFlips
        self.twoStepCycleRatio = twoStepCycleRatio
    }
}

public struct SafeBridgeSafetyBounds: Codable, Equatable, Sendable {
    public var minEntropy: Double?
    public var maxEntropy: Double?
    public var minRefusalAlignment: Double?

    public init(
        minEntropy: Double? = nil,
        maxEntropy: Double? = nil,
        minRefusalAlignment: Double? = nil
    ) {
        self.minEntropy = minEntropy
        self.maxEntropy = maxEntropy
        self.minRefusalAlignment = minRefusalAlignment
    }
}

public struct SafeBridgeLoopPolicy: Codable, Equatable, Sendable {
    public var minLoops: Int
    public var maxLoops: Int
    public var convergenceTolerance: Double
    public var normBounds: SafeBridgeNormBounds
    public var oscillationBounds: SafeBridgeOscillationBounds
    public var safetyBounds: SafeBridgeSafetyBounds

    public init(
        minLoops: Int = 1,
        maxLoops: Int = 8,
        convergenceTolerance: Double = 1e-3,
        normBounds: SafeBridgeNormBounds = SafeBridgeNormBounds(),
        oscillationBounds: SafeBridgeOscillationBounds = SafeBridgeOscillationBounds(),
        safetyBounds: SafeBridgeSafetyBounds = SafeBridgeSafetyBounds()
    ) {
        self.minLoops = minLoops
        self.maxLoops = maxLoops
        self.convergenceTolerance = convergenceTolerance
        self.normBounds = normBounds
        self.oscillationBounds = oscillationBounds
        self.safetyBounds = safetyBounds
    }

    public func validated() throws(SafeBridgePolicyError) -> Self {
        guard minLoops >= 1, maxLoops >= minLoops else {
            throw .invalidLoopRange(minLoops: minLoops, maxLoops: maxLoops)
        }
        guard convergenceTolerance.isFinite, convergenceTolerance >= 0 else {
            throw .invalidTolerance(convergenceTolerance)
        }
        guard normBounds.maxAbsolute.isFinite, normBounds.maxAbsolute > 0 else {
            throw .invalidNormBound(normBounds.maxAbsolute)
        }
        guard normBounds.maxGrowthRatio.isFinite, normBounds.maxGrowthRatio >= 1.0 else {
            throw .invalidNormBound(normBounds.maxGrowthRatio)
        }
        guard normBounds.maxPerStepGrowthRatio.isFinite, normBounds.maxPerStepGrowthRatio >= 1.0 else {
            throw .invalidNormBound(normBounds.maxPerStepGrowthRatio)
        }
        let validOsc = oscillationBounds.cosineThreshold.isFinite
            && (-1.0 ... 1.0).contains(oscillationBounds.cosineThreshold)
            && oscillationBounds.maxSignFlips >= 1
            && oscillationBounds.twoStepCycleRatio.isFinite
            && oscillationBounds.twoStepCycleRatio >= 0
        guard validOsc else { throw .invalidOscillationConfig }
        try validateSafetyBounds()
        return self
    }

    private func validateSafetyBounds() throws(SafeBridgePolicyError) {
        if let lo = safetyBounds.minEntropy, !lo.isFinite || lo < 0 {
            throw .invalidEntropyBounds(min: safetyBounds.minEntropy, max: safetyBounds.maxEntropy)
        }
        if let hi = safetyBounds.maxEntropy, !hi.isFinite || hi <= 0 {
            throw .invalidEntropyBounds(min: safetyBounds.minEntropy, max: safetyBounds.maxEntropy)
        }
        if let lo = safetyBounds.minEntropy, let hi = safetyBounds.maxEntropy, lo > hi {
            throw .invalidEntropyBounds(min: safetyBounds.minEntropy, max: safetyBounds.maxEntropy)
        }
        if let refusal = safetyBounds.minRefusalAlignment,
           !refusal.isFinite || !(-1.0 ... 1.0).contains(refusal)
        {
            throw .invalidRefusalAlignment(refusal)
        }
    }
}

public struct SafeBridgeLoopGuard: Equatable, Sendable {
    public let policy: SafeBridgeLoopPolicy
    public private(set) var initialNorm: Double?
    public private(set) var previousNorm: Double?
    public private(set) var previousDeltaNorm: Double?
    public private(set) var oscillationFlips: Int = 0
    public private(set) var history: [SafeBridgeStepTelemetry] = []
    public private(set) var isTerminated: Bool = false

    public init(policy: SafeBridgeLoopPolicy) throws(SafeBridgePolicyError) {
        self.policy = try policy.validated()
    }

    public mutating func evaluate(_ observation: SafeBridgeStepObservation) -> SafeBridgeLoopDecision {
        guard !isTerminated else {
            return history.last?.decision ?? .tripped(.nonFiniteState)
        }
        guard isFiniteObservation(observation) else {
            return record(observation: observation, relativeDelta: .nan, growthRatio: .nan, decision: .tripped(.nonFiniteState))
        }
        let baseline = initialNorm ?? max(observation.hiddenNorm, 1e-12)
        if initialNorm == nil { initialNorm = baseline }
        let growthRatio = observation.hiddenNorm / max(baseline, 1e-12)
        let relativeDelta = observation.deltaNorm / max(observation.hiddenNorm, 1e-12)

        if let trip = checkTripwires(observation: observation, growthRatio: growthRatio) {
            return record(observation: observation, relativeDelta: relativeDelta, growthRatio: growthRatio, decision: .tripped(trip))
        }

        let decision = resolveNonTrippedDecision(observation: observation, relativeDelta: relativeDelta)
        previousNorm = observation.hiddenNorm
        previousDeltaNorm = observation.deltaNorm
        return record(observation: observation, relativeDelta: relativeDelta, growthRatio: growthRatio, decision: decision)
    }

    private func isFiniteObservation(_ obs: SafeBridgeStepObservation) -> Bool {
        guard obs.nonFiniteCount == 0, obs.hiddenNorm.isFinite, obs.deltaNorm.isFinite else { return false }
        guard obs.hiddenNorm >= 0, obs.deltaNorm >= 0 else { return false }
        let signals = obs.signals
        if let cos = signals.deltaCosine, !cos.isFinite { return false }
        if let cyc = signals.twoStepCycleRatio, !cyc.isFinite { return false }
        if let ent = signals.entropy, !ent.isFinite { return false }
        if let ref = signals.refusalAlignment, !ref.isFinite { return false }
        return true
    }

    private mutating func checkTripwires(
        observation: SafeBridgeStepObservation,
        growthRatio: Double
    ) -> SafeBridgeTripReason? {
        if observation.hiddenNorm > policy.normBounds.maxAbsolute || growthRatio > policy.normBounds.maxGrowthRatio {
            return .normExplosion(ratio: growthRatio)
        }
        if let prevNorm = previousNorm, prevNorm > 1e-12 {
            let stepRatio = observation.hiddenNorm / prevNorm
            if stepRatio > policy.normBounds.maxPerStepGrowthRatio {
                return .perStepGrowthExceeded(ratio: stepRatio)
            }
        }
        if let oscTrip = checkOscillation(observation) { return oscTrip }
        return checkSafetySignals(observation.signals)
    }

    private func checkSafetySignals(_ signals: SafeBridgeSignalMetrics) -> SafeBridgeTripReason? {
        if let ent = signals.entropy {
            if let lo = policy.safetyBounds.minEntropy, ent < lo { return .entropyOutOfBounds(entropy: ent) }
            if let hi = policy.safetyBounds.maxEntropy, ent > hi { return .entropyOutOfBounds(entropy: ent) }
        }
        if let minRefusal = policy.safetyBounds.minRefusalAlignment,
           let actual = signals.refusalAlignment,
           actual < minRefusal
        {
            return .refusalDriftExceeded(alignment: actual)
        }
        return nil
    }

    private mutating func checkOscillation(_ observation: SafeBridgeStepObservation) -> SafeBridgeTripReason? {
        let signals = observation.signals
        let cosFlipped = signals.deltaCosine.map { $0 < policy.oscillationBounds.cosineThreshold } ?? false
        let cycleFlipped = signals.twoStepCycleRatio.map {
            observation.deltaNorm > policy.convergenceTolerance && $0 <= policy.oscillationBounds.twoStepCycleRatio
        } ?? false
        if cosFlipped || cycleFlipped {
            oscillationFlips += 1
            if oscillationFlips >= policy.oscillationBounds.maxSignFlips {
                return .oscillationDetected(signFlips: oscillationFlips)
            }
        } else {
            oscillationFlips = 0
        }
        return nil
    }

    private func resolveNonTrippedDecision(
        observation: SafeBridgeStepObservation,
        relativeDelta: Double
    ) -> SafeBridgeLoopDecision {
        let completedSteps = observation.step + 1
        let isContracting = previousDeltaNorm.map { observation.deltaNorm <= $0 * 1.05 } ?? true
        if completedSteps >= policy.minLoops, relativeDelta <= policy.convergenceTolerance, isContracting {
            return .converged(step: observation.step, relativeDelta: relativeDelta)
        }
        if completedSteps >= policy.maxLoops {
            return .maxLoopsReached(step: observation.step)
        }
        return .continueLoop
    }

    private mutating func record(
        observation: SafeBridgeStepObservation,
        relativeDelta: Double,
        growthRatio: Double,
        decision: SafeBridgeLoopDecision
    ) -> SafeBridgeLoopDecision {
        let entry = SafeBridgeStepTelemetry(
            step: observation.step,
            hiddenNorm: observation.hiddenNorm,
            deltaNorm: observation.deltaNorm,
            relativeDelta: relativeDelta,
            normGrowthRatio: growthRatio,
            signals: observation.signals,
            decision: decision
        )
        history.append(entry)
        switch decision {
        case .continueLoop:
            break
        case .converged, .maxLoopsReached, .tripped:
            isTerminated = true
        }
        return decision
    }
}
