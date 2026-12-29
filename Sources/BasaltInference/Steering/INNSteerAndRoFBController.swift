import BasaltCore
import Foundation
import MLX
import MLXNN

extension MLXArray {
    var steeringStream: StreamOrDevice { dtype == .float64 ? .cpu : .default }

    func steeringCast(_ type: DType) -> MLXArray {
        asType(type, stream: type == .float64 ? .cpu : steeringStream)
    }
}

public struct INNSteerConfig: Sendable, Equatable, Codable {
    public let hiddenDim: Int
    public let couplingHiddenDim: Int
    public let blockCount: Int
    public let scaleClamp: Float
    public let initScale: Float
    public let seed: UInt64

    public init(
        hiddenDim: Int,
        couplingHiddenDim: Int? = nil,
        blockCount: Int = 4,
        scaleClamp: Float = 2.0,
        initScale: Float = 0.05,
        seed: UInt64 = 42
    ) {
        self.hiddenDim = hiddenDim
        self.couplingHiddenDim = couplingHiddenDim ?? Swift.max(4, hiddenDim)
        self.blockCount = blockCount
        self.scaleClamp = scaleClamp
        self.initScale = initScale
        self.seed = seed
    }

    public func validate() throws(BasaltError) {
        let limit = 1 ... Int(Int32.max)
        guard hiddenDim >= 2, limit.contains(hiddenDim), limit.contains(couplingHiddenDim), limit.contains(blockCount) else {
            throw .invalidRequestStructure(details: "inn-steer: hiddenDim must be at least 2 and all dimensions and counts must fit positive Int32")
        }
        let transformed = hiddenDim - hiddenDim / 2
        let weights = (hiddenDim + transformed) * couplingHiddenDim
        let biases = couplingHiddenDim + 2 * transformed
        guard weights + biases <= Int.max / MemoryLayout<Float>.stride / blockCount else {
            throw .invalidRequestStructure(details: "inn-steer: block parameter storage exceeds addressable size")
        }
        guard scaleClamp.isFinite, scaleClamp >= 0, scaleClamp <= 10.0 else {
            throw .invalidRequestStructure(details: "inn-steer: scaleClamp must be finite in [0, 10]")
        }
        guard initScale.isFinite, initScale >= 0 else {
            throw .invalidRequestStructure(details: "inn-steer: initScale must be finite and >= 0")
        }
    }
}

public final class INNSteerCouplingBlock: Module {
    public let hiddenDim: Int
    public let splitDim: Int
    public let conditionDim: Int
    public let transformDim: Int
    public let swapHalves: Bool
    public let scaleClamp: Float

    @ModuleInfo(key: "hidden_proj") public var hiddenProj: Linear
    @ModuleInfo(key: "scale_proj") public var scaleProj: Linear
    @ModuleInfo(key: "shift_proj") public var shiftProj: Linear

    public init(
        hiddenDim: Int,
        couplingHiddenDim: Int,
        swapHalves: Bool,
        scaleClamp: Float = 2.0,
        initScale: Float = 0.05,
        seed: UInt64 = 42
    ) throws(BasaltError) {
        try INNSteerConfig(
            hiddenDim: hiddenDim,
            couplingHiddenDim: couplingHiddenDim,
            blockCount: 1,
            scaleClamp: scaleClamp,
            initScale: initScale,
            seed: seed
        ).validate()
        let split = hiddenDim / 2
        let condDim = swapHalves ? (hiddenDim - split) : split
        let transDim = swapHalves ? split : (hiddenDim - split)
        self.hiddenDim = hiddenDim
        self.splitDim = split
        self.conditionDim = condDim
        self.transformDim = transDim
        self.swapHalves = swapHalves
        self.scaleClamp = scaleClamp
        let keys = MLXRandom.split(key: MLXRandom.key(seed), into: 6)
        self._hiddenProj.wrappedValue = Self.makeProjection(
            inputDim: condDim, outputDim: couplingHiddenDim, initScale: initScale,
            weightKey: keys[0], biasKey: keys[1]
        )
        self._scaleProj.wrappedValue = Self.makeProjection(
            inputDim: couplingHiddenDim, outputDim: transDim, initScale: initScale,
            weightKey: keys[2], biasKey: keys[3]
        )
        self._shiftProj.wrappedValue = Self.makeProjection(
            inputDim: couplingHiddenDim, outputDim: transDim, initScale: initScale,
            weightKey: keys[4], biasKey: keys[5]
        )
        super.init()
        train(false)
        eval(self)
    }
}

extension INNSteerCouplingBlock {
    public func forward(_ x: MLXArray) -> MLXArray {
        precondition(x.ndim >= 1 && x.dim(-1) == hiddenDim, "inn-steer: expected last dim \(hiddenDim)")
        let x32 = x.steeringCast(.float32)
        guard x.size > 0 else { return x32 }
        let (condition, transform) = splitHalves(x32)
        let (scale, shift) = scaleAndShift(condition)
        let transformed = transform * MLX.exp(scale) + shift
        return mergeHalves(condition: condition, transform: transformed)
    }

    public func inverse(_ y: MLXArray) -> MLXArray {
        precondition(y.ndim >= 1 && y.dim(-1) == hiddenDim, "inn-steer: expected last dim \(hiddenDim)")
        let y32 = y.steeringCast(.float32)
        guard y.size > 0 else { return y32 }
        let (condition, transform) = splitHalves(y32)
        let (scale, shift) = scaleAndShift(condition)
        let recovered = (transform - shift) * MLX.exp(-scale)
        return mergeHalves(condition: condition, transform: recovered)
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        forward(x)
    }
}

extension INNSteerCouplingBlock {
    private func splitHalves(_ x: MLXArray) -> (condition: MLXArray, transform: MLXArray) {
        let parts = MLX.split(x, indices: [splitDim], axis: -1)
        return swapHalves ? (parts[1], parts[0]) : (parts[0], parts[1])
    }

    private func mergeHalves(condition: MLXArray, transform: MLXArray) -> MLXArray {
        let ordered = swapHalves ? [transform, condition] : [condition, transform]
        return MLX.concatenated(ordered, axis: -1)
    }

    private func scaleAndShift(_ condition: MLXArray) -> (scale: MLXArray, shift: MLXArray) {
        let hidden = MLXNN.silu(hiddenProj(condition).asType(.float32))
        let rawScale = scaleProj(hidden).asType(.float32)
        let clampedScale = MLX.clip(rawScale, min: -scaleClamp, max: scaleClamp)
        let shift = shiftProj(hidden).asType(.float32)
        return (clampedScale, shift)
    }

    private static func makeProjection(
        inputDim: Int,
        outputDim: Int,
        initScale: Float,
        weightKey: MLXArray,
        biasKey: MLXArray
    ) -> Linear {
        guard initScale > 0 else {
            return Linear(
                weight: MLXArray.zeros([outputDim, inputDim], dtype: .float32),
                bias: MLXArray.zeros([outputDim], dtype: .float32)
            )
        }
        let fanScale = initScale / Foundation.sqrt(Float(inputDim))
        let weight = MLXRandom.normal(
            [outputDim, inputDim], dtype: .float32, loc: 0, scale: fanScale, key: weightKey
        )
        let bias = MLXRandom.normal(
            [outputDim], dtype: .float32, loc: 0, scale: fanScale * 0.5, key: biasKey
        )
        return Linear(weight: weight, bias: bias)
    }
}

public final class INNSteerRectifier: Module {
    public let config: INNSteerConfig
    @ModuleInfo(key: "blocks") public var blocks: [INNSteerCouplingBlock]

    public init(config: INNSteerConfig) throws(BasaltError) {
        try config.validate()
        self.config = config
        var builtBlocks: [INNSteerCouplingBlock] = []
        builtBlocks.reserveCapacity(config.blockCount)
        let stride: UInt64 = 0x9E37_79B9_7F4A_7C15
        for idx in 0 ..< config.blockCount {
            let blockSeed = config.seed &+ UInt64(idx) &* stride
            let block = try INNSteerCouplingBlock(
                hiddenDim: config.hiddenDim,
                couplingHiddenDim: config.couplingHiddenDim,
                swapHalves: idx % 2 == 1,
                scaleClamp: config.scaleClamp,
                initScale: config.initScale,
                seed: blockSeed
            )
            builtBlocks.append(block)
        }
        self._blocks.wrappedValue = builtBlocks
        super.init()
        train(false)
        eval(self)
    }
}

extension INNSteerRectifier {
    public func forward(_ x: MLXArray) -> MLXArray {
        precondition(x.ndim >= 1 && x.dim(-1) == config.hiddenDim, "inn-steer: expected last dim \(config.hiddenDim)")
        guard x.size > 0 else { return x }
        return forwardFP32(x).steeringCast(x.dtype)
    }

    public func inverse(_ z: MLXArray) -> MLXArray {
        precondition(z.ndim >= 1 && z.dim(-1) == config.hiddenDim, "inn-steer: expected last dim \(config.hiddenDim)")
        guard z.size > 0 else { return z }
        return inverseFP32(z).steeringCast(z.dtype)
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        forward(x)
    }

    public func steer(_ x: MLXArray, latentDelta: MLXArray) -> MLXArray {
        precondition(x.ndim >= 1 && x.dim(-1) == config.hiddenDim, "inn-steer: expected x last dim \(config.hiddenDim)")
        precondition(
            latentDelta.ndim >= 1 && latentDelta.dim(-1) == config.hiddenDim,
            "inn-steer: expected latentDelta last dim \(config.hiddenDim)"
        )
        guard x.size > 0 else { return x }
        let rectified = forwardFP32(x)
        let shifted = rectified + latentDelta.steeringCast(.float32)
        return inverseFP32(shifted).steeringCast(x.dtype)
    }

    private func forwardFP32(_ x: MLXArray) -> MLXArray {
        var current = x.steeringCast(.float32)
        for block in blocks {
            current = block.forward(current)
        }
        return current
    }

    private func inverseFP32(_ z: MLXArray) -> MLXArray {
        var current = z.steeringCast(.float32)
        for block in blocks.reversed() {
            current = block.inverse(current)
        }
        return current
    }
}

public struct RoFBControllerConfig: Sendable, Equatable, Codable {
    public let targetReadout: Double
    public let kP: Double
    public let kI: Double
    public let integralLeak: Double
    public let maxNorm: Double
    public let convergenceTolerance: Double

    public init(
        targetReadout: Double,
        kP: Double = 0.5,
        kI: Double = 0.1,
        integralLeak: Double = 0.9,
        maxNorm: Double = 1.0,
        convergenceTolerance: Double = 1e-2
    ) {
        self.targetReadout = targetReadout
        self.kP = kP
        self.kI = kI
        self.integralLeak = integralLeak
        self.maxNorm = maxNorm
        self.convergenceTolerance = convergenceTolerance
    }

    public func validate() throws(BasaltError) {
        guard targetReadout.isFinite else {
            throw .invalidRequestStructure(details: "rofb: targetReadout must be finite")
        }
        guard kP.isFinite, kP >= 0 else {
            throw .invalidRequestStructure(details: "rofb: kP must be finite and >= 0")
        }
        guard kI.isFinite, kI >= 0 else {
            throw .invalidRequestStructure(details: "rofb: kI must be finite and >= 0")
        }
        guard integralLeak.isFinite, integralLeak >= 0, integralLeak <= 1.0 else {
            throw .invalidRequestStructure(details: "rofb: integralLeak must be finite in [0, 1]")
        }
        guard maxNorm.isFinite, maxNorm >= 0 else {
            throw .invalidRequestStructure(details: "rofb: maxNorm must be finite and >= 0")
        }
        guard convergenceTolerance.isFinite, convergenceTolerance > 0 else {
            throw .invalidRequestStructure(details: "rofb: convergenceTolerance must be finite and > 0")
        }
    }
}

public struct RoFBGainStep: Sendable, Equatable {
    public let error: Double?
    public let integralError: Double
    public let rawGain: Double
    public let appliedGain: Double
    public let wasClipped: Bool
    public let failedClosed: Bool
}

public struct MLXRoFBStepResult {
    public let steeringUpdate: MLXArray
    public let error: Double?
    public let integralError: Double
    public let rawGain: Double
    public let appliedGain: Double
    public let updateNorm: Double
    public let wasClipped: Bool
    public let failedClosed: Bool
}

public struct RoFBTelemetry: Sendable, Equatable, Codable {
    public let totalSteps: Int
    public let finiteSteps: Int
    public let failClosedSteps: Int
    public let saturatedSteps: Int
    public let integralError: Double
    public let initialAbsError: Double?
    public let lastError: Double?
    public let minAbsError: Double?
    public let meanAbsError: Double
    public let lastAppliedGain: Double
    public let consecutiveConvergedSteps: Int

    public var isConverged: Bool {
        consecutiveConvergedSteps > 0
    }
}

public struct RoFBClosedLoopController: Sendable {
    public let config: RoFBControllerConfig

    private var integralError: Double = 0.0
    private var totalSteps: Int = 0
    private var finiteSteps: Int = 0
    private var failClosedSteps: Int = 0
    private var saturatedSteps: Int = 0
    private var initialAbsError: Double?
    private var lastError: Double?
    private var minAbsError: Double?
    private var meanAbsError: Double = 0.0
    private var lastAppliedGain: Double = 0.0
    private var consecutiveConvergedSteps: Int = 0

    public init(config: RoFBControllerConfig) throws(BasaltError) {
        try config.validate()
        self.config = config
    }

    public var telemetry: RoFBTelemetry {
        RoFBTelemetry(
            totalSteps: totalSteps,
            finiteSteps: finiteSteps,
            failClosedSteps: failClosedSteps,
            saturatedSteps: saturatedSteps,
            integralError: integralError,
            initialAbsError: initialAbsError,
            lastError: lastError,
            minAbsError: minAbsError,
            meanAbsError: meanAbsError,
            lastAppliedGain: lastAppliedGain,
            consecutiveConvergedSteps: consecutiveConvergedSteps
        )
    }

    public mutating func reset() {
        integralError = 0.0
        totalSteps = 0
        finiteSteps = 0
        failClosedSteps = 0
        saturatedSteps = 0
        initialAbsError = nil
        lastError = nil
        minAbsError = nil
        meanAbsError = 0.0
        lastAppliedGain = 0.0
        consecutiveConvergedSteps = 0
    }

    public mutating func computeGain(observedReadout: Double) -> RoFBGainStep {
        guard observedReadout.isFinite else {
            return recordFailClosedGain()
        }
        let error = config.targetReadout - observedReadout
        let nextIntegral = config.integralLeak * integralError + error
        let rawGain = config.kP * error + config.kI * nextIntegral
        guard error.isFinite, nextIntegral.isFinite, rawGain.isFinite else {
            return recordFailClosedGain()
        }
        let appliedGain = Swift.min(Swift.max(rawGain, -config.maxNorm), config.maxNorm)
        let wasClipped = Swift.abs(rawGain) > config.maxNorm
        recordFiniteMetrics(
            error: error,
            nextIntegral: nextIntegral,
            appliedGain: appliedGain,
            wasClipped: wasClipped
        )
        return RoFBGainStep(
            error: error,
            integralError: integralError,
            rawGain: rawGain,
            appliedGain: appliedGain,
            wasClipped: wasClipped,
            failedClosed: false
        )
    }

    public mutating func step(observedReadout: Double, direction: MLXArray) -> MLXRoFBStepResult {
        guard observedReadout.isFinite, let validDir = Self.validatedDirection(direction) else {
            _ = recordFailClosedGain()
            return Self.failClosedResult(like: direction)
        }
        var candidate = self
        let gainStep = candidate.computeGain(observedReadout: observedReadout)
        guard !gainStep.failedClosed, let update = Self.checkedUpdate(
            validDir, gain: gainStep.appliedGain, dtype: direction.dtype, cap: config.maxNorm
        ) else {
            _ = recordFailClosedGain()
            return Self.failClosedResult(like: direction)
        }
        self = candidate
        return MLXRoFBStepResult(
            steeringUpdate: update.array,
            error: gainStep.error,
            integralError: gainStep.integralError,
            rawGain: gainStep.rawGain,
            appliedGain: gainStep.appliedGain,
            updateNorm: update.norm,
            wasClipped: gainStep.wasClipped,
            failedClosed: false
        )
    }

    private static func checkedUpdate(
        _ direction: (array32: MLXArray, norm: Double), gain: Double, dtype: DType, cap: Double
    ) -> (array: MLXArray, norm: Double)? {
        if gain == 0 { return (MLXArray.zeros(like: direction.array32).steeringCast(dtype), 0) }
        let scale = Float(gain / direction.norm)
        guard scale.isFinite else { return nil }
        let raw = direction.array32 * scale
        let result = raw.steeringCast(dtype)
        guard let measured = validatedDirection(result) else { return nil }
        if measured.norm <= cap { return (result, measured.norm) }
        let ulp: Float = switch dtype {
        case .float16: Float(Float16.ulpOfOne)
        case .bfloat16: 1 / 128
        default: Float.ulpOfOne
        }
        let reduced = (raw * (Float(cap / measured.norm) * (1 - ulp))).steeringCast(dtype)
        guard let corrected = validatedDirection(reduced), corrected.norm <= cap else { return nil }
        return (reduced, corrected.norm)
    }

    private mutating func recordFiniteMetrics(
        error: Double,
        nextIntegral: Double,
        appliedGain: Double,
        wasClipped: Bool
    ) {
        totalSteps += 1
        finiteSteps += 1
        if wasClipped { saturatedSteps += 1 }
        integralError = nextIntegral
        let absErr = Swift.abs(error)
        if initialAbsError == nil { initialAbsError = absErr }
        lastError = error
        minAbsError = minAbsError.map { Swift.min($0, absErr) } ?? absErr
        meanAbsError += (absErr - meanAbsError) / Double(finiteSteps)
        lastAppliedGain = appliedGain
        consecutiveConvergedSteps = absErr <= config.convergenceTolerance ? consecutiveConvergedSteps + 1 : 0
    }

    private mutating func recordFailClosedGain() -> RoFBGainStep {
        totalSteps += 1
        failClosedSteps += 1
        integralError = 0.0
        lastAppliedGain = 0.0
        consecutiveConvergedSteps = 0
        return RoFBGainStep(
            error: nil,
            integralError: 0.0,
            rawGain: 0.0,
            appliedGain: 0.0,
            wasClipped: false,
            failedClosed: true
        )
    }

    private static func failClosedResult(like direction: MLXArray) -> MLXRoFBStepResult {
        MLXRoFBStepResult(
            steeringUpdate: MLXArray.zeros(like: direction, stream: direction.steeringStream),
            error: nil,
            integralError: 0.0,
            rawGain: 0.0,
            appliedGain: 0.0,
            updateNorm: 0.0,
            wasClipped: false,
            failedClosed: true
        )
    }

    private static func validatedDirection(_ direction: MLXArray) -> (array32: MLXArray, norm: Double)? {
        guard direction.ndim >= 1, direction.size > 0,
              direction.dtype.isFloatingPoint, !direction.dtype.isComplex else { return nil }
        let d32 = direction.steeringCast(.float32)
        let finiteFlag = MLX.all(MLX.isFinite(d32))
        let maxAbsScalar = MLX.max(MLX.abs(d32))
        eval(finiteFlag, maxAbsScalar)
        guard finiteFlag.item(Bool.self) else { return nil }
        let maxAbs = Double(maxAbsScalar.item(Float.self))
        guard maxAbs.isFinite, maxAbs > 0.0 else { return nil }
        let scaled = d32 / Float(maxAbs)
        let scaledNormScalar = MLX.sqrt(MLX.sum(MLX.square(scaled)))
        eval(scaledNormScalar)
        let norm = maxAbs * Double(scaledNormScalar.item(Float.self))
        guard norm.isFinite, norm >= 1e-12 else { return nil }
        return (d32, norm)
    }
}
