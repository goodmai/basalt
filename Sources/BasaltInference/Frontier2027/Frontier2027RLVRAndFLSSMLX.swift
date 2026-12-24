import BasaltCore
import Foundation
import MLX

private enum RLVRMLXArrayCodec {
    static func readDoubles(_ array: MLXArray) -> [Double] {
        Stream.withNewDefaultStream(device: .cpu) {
            let f64 = array.asType(.float64, stream: .cpu)
            eval(f64)
            return f64.asArray(Double.self)
        }
    }

    static func doublesToFloats(_ values: [Double]) throws(RLTrajectoryMathError) -> [Float] {
        var out = Array(repeating: Float(0), count: values.count)
        for index in values.indices {
            let f = Float(values[index])
            guard f.isFinite else { throw .nonFiniteInput("float32Overflow") }
            out[index] = f
        }
        return out
    }
}

public enum DeltaSteeringMLX {
    public static func decomposeRank1(
        _ delta: MLXArray,
        config: DeltaSteeringConfig = .init()
    ) throws(RLTrajectoryMathError) -> DeltaSteeringDecomposition {
        guard delta.ndim == 2 else {
            throw .dimensionMismatch(expected: "2D matrix [rows, cols]", actual: "\(delta.shape)")
        }
        let rows = delta.dim(0)
        let cols = delta.dim(1)
        guard rows > 0, cols > 0 else {
            throw .emptyInput("delta")
        }
        let values = RLVRMLXArrayCodec.readDoubles(delta)
        let plan = try DeltaSteeringCore.prepareSVD(matrix: values, rows: rows, cols: cols, config: config)
        if plan.shouldShortCircuitZero {
            return .zero(rows: rows, cols: cols)
        }
        let factors = try runScaledCPUSVD(delta: delta, plan: plan)
        return try DeltaSteeringCore.buildDecomposition(
            u: factors.u,
            v: factors.v,
            rawSingularValues: factors.s,
            scaleDivisor: plan.scaleDivisor,
            config: config
        )
    }

    private static func runScaledCPUSVD(
        delta: MLXArray,
        plan: DeltaSteeringPlan
    ) throws(RLTrajectoryMathError) -> (u: [Double], s: [Double], v: [Double]) {
        let result = Stream.withNewDefaultStream(device: .cpu) { () -> (u: [Double], s: [Double], v: [Double], valid: Bool) in
            let d64 = delta.asType(.float64, stream: .cpu)
            let work = plan.scaleDivisor == 1.0
                ? d64
                : d64 / MLXArray(plan.scaleDivisor, dtype: .float64)
            let (uMat, sVec, vtMat) = MLXLinalg.svd(work, stream: .cpu)
            eval(uMat, sVec, vtMat)
            guard uMat.ndim == 2, vtMat.ndim == 2, sVec.size >= 1,
                  uMat.dim(0) == plan.rows, uMat.dim(1) >= 1,
                  vtMat.dim(0) >= 1, vtMat.dim(1) == plan.cols
            else {
                return ([], [], [], false)
            }
            let uFirst = uMat[0..., 0].asType(.float64, stream: .cpu)
            let vFirst = vtMat[0, 0...].asType(.float64, stream: .cpu)
            let s64 = sVec.asType(.float64, stream: .cpu)
            eval(uFirst, vFirst, s64)
            return (uFirst.asArray(Double.self), s64.asArray(Double.self), vFirst.asArray(Double.self), true)
        }
        guard result.valid else {
            throw .svdComputationFailed("unexpected SVD output shapes for [\(plan.rows), \(plan.cols)]")
        }
        return (result.u, result.s, result.v)
    }

    public static func applyRank1Steering(
        _ input: MLXArray,
        decomposition: DeltaSteeringDecomposition,
        strength: Float = 1.0
    ) throws(RLTrajectoryMathError) -> MLXArray {
        guard strength.isFinite else { throw .nonFiniteInput("strength") }
        guard input.ndim >= 1 else { throw .emptyInput("input") }
        guard input.dim(-1) == decomposition.v.count else {
            throw .dimensionMismatch(expected: "\(decomposition.v.count)", actual: "\(input.dim(-1))")
        }
        let coeff = Double(strength) * decomposition.sigma
        let coeff32 = Float(coeff)
        guard coeff.isFinite, coeff32.isFinite else { throw .nonFiniteInput("steeringCoefficient") }
        if decomposition.isZeroDelta || coeff == 0.0 {
            var outShape = input.shape
            outShape[outShape.count - 1] = decomposition.u.count
            return MLXArray.zeros(outShape, dtype: input.dtype)
        }
        let uVec = MLXArray(try RLVRMLXArrayCodec.doublesToFloats(decomposition.u), [decomposition.u.count])
        let vVec = MLXArray(try RLVRMLXArrayCodec.doublesToFloats(decomposition.v), [decomposition.v.count])
        let proj = MLX.sum(input.asType(.float32) * vVec, axis: -1, keepDims: true)
        let steered = proj * uVec * coeff32
        return steered.asType(input.dtype)
    }
}

public enum FLSSProjectionMLX {
    public static func analyzeTrajectory(
        _ steps: [MLXArray],
        config: FLSSConfig = .init()
    ) throws(RLTrajectoryMathError) -> FLSSTrajectoryMetrics {
        guard steps.count >= 2 else {
            throw .insufficientTrajectorySteps(required: 2, actual: steps.count)
        }
        let shape = steps[0].shape
        var hostSteps: [[Double]] = []
        hostSteps.reserveCapacity(steps.count)
        for step in steps {
            guard step.shape == shape else {
                throw .dimensionMismatch(expected: "\(shape)", actual: "\(step.shape)")
            }
            hostSteps.append(RLVRMLXArrayCodec.readDoubles(step.reshaped([-1])))
        }
        return try FLSSTrajectoryCore.analyzeTrajectory(steps: hostSteps, config: config)
    }

    public static func projectGradient(
        _ gradient: MLXArray,
        trajectorySteps: [MLXArray],
        config: FLSSConfig = .init()
    ) throws(RLTrajectoryMathError) -> (reconstructed: MLXArray, summary: FLSSProjectionSummary) {
        try config.validate()
        guard gradient.size > 0 else { throw .emptyInput("gradient") }
        guard trajectorySteps.count >= 2 else {
            throw .insufficientTrajectorySteps(required: 2, actual: trajectorySteps.count)
        }
        let origShape = gradient.shape
        let origDType = gradient.dtype
        var hostSteps: [[Double]] = []
        hostSteps.reserveCapacity(trajectorySteps.count)
        for step in trajectorySteps {
            guard step.shape == origShape else {
                throw .dimensionMismatch(expected: "\(origShape)", actual: "\(step.shape)")
            }
            hostSteps.append(RLVRMLXArrayCodec.readDoubles(step.reshaped([-1])))
        }
        let gradValues = RLVRMLXArrayCodec.readDoubles(gradient.reshaped([-1]))
        let segments = try FLSSTrajectoryCore.displacementSegments(steps: hostSteps)
        let summary = try FLSSTrajectoryCore.projectGradient(gradValues, basis: segments, config: config)
        let outFloats = try RLVRMLXArrayCodec.doublesToFloats(summary.reconstructed)
        let recon = MLXArray(outFloats, origShape).asType(origDType)
        return (recon, summary)
    }
}

public enum APEXGroupAdvantageMLX {
    public static func normalize(
        rewards: MLXArray,
        state: APEXCurriculumState = .init(),
        config: APEXConfig = .init()
    ) throws(RLTrajectoryMathError) -> (advantages: MLXArray, result: APEXStepResult) {
        guard rewards.ndim == 1, rewards.dim(0) > 0 else {
            throw .dimensionMismatch(expected: "1D non-empty reward tensor", actual: "\(rewards.shape)")
        }
        let hostRewards = RLVRMLXArrayCodec.readDoubles(rewards)
        let result = try APEXAdvantageCore.computeAdvantages(rewards: hostRewards, state: state, config: config)
        let advFloats = try RLVRMLXArrayCodec.doublesToFloats(result.advantages)
        return (MLXArray(advFloats, [advFloats.count]), result)
    }
}
