import BasaltCore
import Foundation
import MLX
import MLXNN

public final class RelaxQATLinear: Module, UnaryLayer {
    @ParameterInfo(key: "weight") public var weight: MLXArray
    @ParameterInfo(key: "scales") public var scales: MLXArray
    @ParameterInfo(key: "bias") public var bias: MLXArray?

    public let config: ScaleQ158Config
    public let schedule: RelaxQATSchedule
    public let outFeatures: Int
    public let inFeatures: Int
    private var stepValue: Int

    public var currentStep: Int { stepValue }
    public var currentState: RelaxQATStepState { schedule.state(at: stepValue) }
    public var currentAlpha: Double { currentState.alpha }
    public var currentTau: Double { currentState.tau }
    public var shape: (Int, Int) { (outFeatures, inFeatures) }

    public init(
        weight: MLXArray,
        bias: MLXArray? = nil,
        config: ScaleQ158Config = .standard,
        schedule: RelaxQATSchedule = .standard,
        channelWeights: [Double]? = nil
    ) throws(ScaleQ158Error) {
        try config.validate()
        try schedule.validate()
        try Self.validateInputs(weight: weight, bias: bias, groupSize: config.groupSize)
        let rows = weight.dim(0)
        let cols = weight.dim(1)
        let detachedWeight = MLX.stopGradient(weight.asType(.float32)) + MLXArray(Float(0.0))
        let detachedBias = bias.map { MLX.stopGradient($0.asType(.float32)) + MLXArray(Float(0.0)) }
        if let detachedBias {
            eval(detachedWeight, detachedBias)
        } else {
            eval(detachedWeight)
        }
        let initialPack = try ScaleQ158TernaryCore.quantizeMatrix(
            weights: detachedWeight.asArray(Float.self),
            rows: rows,
            cols: cols,
            bias: detachedBias?.asArray(Float.self),
            channelWeights: channelWeights,
            config: config
        )
        let scaleArray = MLXArray(initialPack.scales, [rows, cols / config.groupSize])
        eval(scaleArray)
        self._weight.wrappedValue = detachedWeight
        self._scales.wrappedValue = scaleArray
        self._bias.wrappedValue = detachedBias
        self.config = config
        self.schedule = schedule
        self.outFeatures = rows
        self.inFeatures = cols
        self.stepValue = 0
        super.init()
    }
}

extension RelaxQATLinear {
    private static func validateInputs(
        weight: MLXArray,
        bias: MLXArray?,
        groupSize: Int
    ) throws(ScaleQ158Error) {
        guard weight.dtype.isFloatingPoint else {
            throw .invalidConfig("RelaxQATLinear requires floating-point weight, got \(weight.dtype)")
        }
        guard weight.ndim == 2 else {
            throw .invalidDimensions(rows: weight.ndim > 0 ? weight.dim(0) : 0, cols: 0, groupSize: groupSize)
        }
        let rows = weight.dim(0)
        let cols = weight.dim(1)
        guard rows > 0, cols > 0, cols.isMultiple(of: groupSize) else {
            throw .invalidDimensions(rows: rows, cols: cols, groupSize: groupSize)
        }
        if let bias {
            guard bias.dtype.isFloatingPoint else {
                throw .invalidConfig("RelaxQATLinear requires floating-point bias, got \(bias.dtype)")
            }
            guard bias.ndim == 1, bias.dim(0) == rows else {
                throw .invalidLength(expected: rows, actual: bias.ndim == 1 ? bias.dim(0) : bias.size)
            }
        }
    }
}

extension RelaxQATLinear {
    public func setStep(_ step: Int) {
        stepValue = Swift.max(0, step)
    }

    public func advanceStep(by delta: Int = 1) {
        stepValue = Swift.max(0, stepValue + delta)
    }

    public func effectiveWeight(alpha: Double, tau: Double) -> MLXArray {
        let groupsPerRow = inFeatures / config.groupSize
        let wf = weight.asType(.float32).reshaped([outFeatures, groupsPerRow, config.groupSize])
        let s = MLX.maximum(scales.asType(.float32), Float(0.0)).reshaped([outFeatures, groupsPerRow, 1])
        let activeGroup = s .> Float(config.scaleFloor)
        let threshold = s * Float(config.thresholdRatio)
        let rawTrits = MLX.which(wf .> threshold, Float(1.0), MLX.which(wf .< -threshold, Float(-1.0), Float(0.0)))
        let qHard = MLX.stopGradient(MLX.which(activeGroup, rawTrits, Float(0.0)))
        let steTernary = qHard * s + (wf - MLX.stopGradient(wf))
        let clampedAlpha = Swift.min(Swift.max(alpha, 0.0), 1.0)
        if clampedAlpha >= 1.0 {
            return steTernary.reshaped([outFeatures, inFeatures])
        }
        let sSafe = MLX.which(activeGroup, s, Float(1.0))
        let u = wf / sSafe
        let halfInvTau = Float(0.5) / Float(Swift.max(tau, 1e-4))
        let th = Float(config.thresholdRatio)
        let qSoft = Float(0.5) * (MLX.tanh((u - th) * halfInvTau) + MLX.tanh((u + th) * halfInvTau))
        let soft = MLX.which(activeGroup, qSoft * s, Float(0.0))
        let blended = soft * Float(1.0 - clampedAlpha) + steTernary * Float(clampedAlpha)
        return blended.reshaped([outFeatures, inFeatures])
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let state = currentState
        let wEff = effectiveWeight(alpha: state.alpha, tau: state.tau)
        var y = MLX.matmul(x.asType(.float32), wEff.T)
        if let bias {
            y = y + bias.asType(.float32)
        }
        return x.dtype == .float32 ? y : y.asType(x.dtype)
    }

    public func exportPackedTernary() throws(ScaleQ158Error) -> ScaleQ158PackedMatrix {
        let wf = weight.asType(.float32)
        let sf = MLX.maximum(scales.asType(.float32), Float(0.0))
        let bf = bias?.asType(.float32)
        if let bf {
            eval(wf, sf, bf)
        } else {
            eval(wf, sf)
        }
        return try ScaleQ158TernaryCore.packWithScales(
            weights: wf.asArray(Float.self),
            scales: sf.asArray(Float.self),
            rows: outFeatures,
            cols: inFeatures,
            bias: bf?.asArray(Float.self),
            config: config
        )
    }

    public func exportDequantizedLinear(dtype: DType = .float32) throws(ScaleQ158Error) -> Linear {
        let packed = try exportPackedTernary()
        let dense = try packed.dequantizeWeights()
        let w = MLXArray(dense, [outFeatures, inFeatures]).asType(dtype)
        let b = packed.bias.map { MLXArray($0, [outFeatures]).asType(dtype) }
        return Linear(weight: w, bias: b)
    }
}

extension RelaxQATLinear {
    public convenience init(
        wrapping linear: Linear,
        config: ScaleQ158Config = .standard,
        schedule: RelaxQATSchedule = .standard,
        channelWeights: [Double]? = nil
    ) throws(ScaleQ158Error) {
        try self.init(
            weight: linear.weight,
            bias: linear.bias,
            config: config,
            schedule: schedule,
            channelWeights: channelWeights
        )
    }
}
