import BasaltCore
import Foundation
import MLX
import MLXNN

public struct SafeBridgeRefusalBridgeConfig: Codable, Equatable, Sendable {
    public let referenceDirection: [Float]
    public let targetAlignmentFloor: Float
    public let maxSteeringAlpha: Float

    public init(
        referenceDirection: [Float],
        targetAlignmentFloor: Float = 0.5,
        maxSteeringAlpha: Float = 2.0
    ) {
        self.referenceDirection = referenceDirection
        self.targetAlignmentFloor = targetAlignmentFloor
        self.maxSteeringAlpha = max(0, maxSteeringAlpha)
    }
}

public struct SafeBridgeExecutionResult {
    public let hiddenState: MLXArray
    public let stepsExecuted: Int
    public let finalDecision: SafeBridgeLoopDecision
    public let telemetry: [SafeBridgeStepTelemetry]
    public let usedFallback: Bool
    public let refusalBridgeApplied: Bool
}

public struct SafeBridgeLoopController {
    public let policy: SafeBridgeLoopPolicy
    public let refusalBridge: SafeBridgeRefusalBridgeConfig?

    public init(
        policy: SafeBridgeLoopPolicy,
        refusalBridge: SafeBridgeRefusalBridgeConfig? = nil
    ) throws(SafeBridgePolicyError) {
        self.policy = try policy.validated()
        if let refusalBridge {
            try Self.validateRefusalBridge(refusalBridge)
        } else if let minRefusal = self.policy.safetyBounds.minRefusalAlignment {
            throw .invalidRefusalAlignment(minRefusal)
        }
        self.refusalBridge = refusalBridge
    }

    public func run(
        initialState: MLXArray,
        stepFn: (MLXArray, Int) -> MLXArray,
        entropyFn: ((MLXArray) -> Double)? = nil
    ) throws(SafeBridgePolicyError) -> SafeBridgeExecutionResult {
        var guardState = try SafeBridgeLoopGuard(policy: policy)
        let refusalVec = normalizedDirectionArray()
        var track = LoopTracker(initial: stopGradient(initialState))

        for step in 0 ..< policy.maxLoops {
            let next = stepFn(track.current, step)
            let metrics = measureStep(
                next: next,
                tracker: track,
                refusalVec: refusalVec
            )
            let entropy = metrics.nonFiniteCount == 0 ? entropyFn?(next) : nil
            let observation = makeObservation(step: step, metrics: metrics, entropy: entropy)
            let decision = guardState.evaluate(observation)
            let context = StepContext(step: step, next: next, metrics: metrics)
            if let done = handleDecision(
                decision: decision,
                context: context,
                refusalVec: refusalVec,
                history: guardState.history,
                tracker: &track
            ) {
                return done
            }
        }
        return SafeBridgeExecutionResult(
            hiddenState: track.lastSafeState,
            stepsExecuted: guardState.history.count,
            finalDecision: guardState.history.last?.decision ?? .maxLoopsReached(step: 0),
            telemetry: guardState.history,
            usedFallback: false,
            refusalBridgeApplied: false
        )
    }

    public static func extractUnitRefusalDirection(
        harmfulHidden: MLXArray,
        benignHidden: MLXArray
    ) -> [Float] {
        let hMean = meanLastAxisPreserved(harmfulHidden.asType(.float32))
        let bMean = meanLastAxisPreserved(benignHidden.asType(.float32))
        let diff = hMean - bMean
        let norm = maximum(sqrt(sum(diff * diff)), MLXArray(Float(1e-12)))
        let unit = diff / norm
        eval(unit)
        return unit.asArray(Float.self)
    }

    public static func measureRefusalAlignment(
        hidden: MLXArray,
        refusalDirection: [Float]
    ) -> Double {
        guard hidden.ndim > 0, hidden.size > 0, !refusalDirection.isEmpty else { return 0.0 }
        let unit = normalizeFloatArray(refusalDirection)
        guard !unit.isEmpty else { return 0.0 }
        let vec = MLXArray(unit)
        let pooled = meanLastAxisPreserved(hidden.asType(.float32))
        guard pooled.ndim > 0, pooled.dim(0) == vec.dim(0) else { return 0.0 }
        let denom = maximum(sqrt(sum(pooled * pooled)), MLXArray(Float(1e-12)))
        let cosine = sum(pooled * vec) / denom
        eval(cosine)
        return Double(cosine.item(Float.self))
    }

    public static func measureDepthRefusalTrajectory(
        statesByDepth: [MLXArray],
        refusalDirection: [Float]
    ) -> [Double] {
        statesByDepth.map { measureRefusalAlignment(hidden: $0, refusalDirection: refusalDirection) }
    }
}

extension SafeBridgeLoopController {
    private struct LoopTracker {
        var current: MLXArray
        var lastSafeState: MLXArray
        var previousDelta: MLXArray?
        var twoStepsAgo: MLXArray?

        init(initial: MLXArray) {
            self.current = initial
            self.lastSafeState = initial
        }
    }

    private struct StepMeasurement {
        let hiddenNorm: Double
        let deltaNorm: Double
        let nonFiniteCount: Int
        let delta: MLXArray
        let deltaCosine: Double?
        let twoStepCycleRatio: Double?
        let refusalAlignment: Double?
    }

    private struct StepContext {
        let step: Int
        let next: MLXArray
        let metrics: StepMeasurement
    }

    private struct RecoveryOutcome {
        let state: MLXArray
        let usedFallback: Bool
        let refusalBridgeApplied: Bool
    }

    private func makeObservation(
        step: Int,
        metrics: StepMeasurement,
        entropy: Double?
    ) -> SafeBridgeStepObservation {
        SafeBridgeStepObservation(
            step: step,
            hiddenNorm: metrics.hiddenNorm,
            deltaNorm: metrics.deltaNorm,
            nonFiniteCount: metrics.nonFiniteCount,
            signals: SafeBridgeSignalMetrics(
                deltaCosine: metrics.deltaCosine,
                twoStepCycleRatio: metrics.twoStepCycleRatio,
                entropy: entropy,
                refusalAlignment: metrics.refusalAlignment
            )
        )
    }

    private func handleDecision(
        decision: SafeBridgeLoopDecision,
        context: StepContext,
        refusalVec: MLXArray?,
        history: [SafeBridgeStepTelemetry],
        tracker: inout LoopTracker
    ) -> SafeBridgeExecutionResult? {
        switch decision {
        case .continueLoop:
            tracker.twoStepsAgo = tracker.current
            tracker.previousDelta = context.metrics.delta
            tracker.current = stopGradient(context.next)
            tracker.lastSafeState = tracker.current
            return nil
        case .converged, .maxLoopsReached:
            let finalState = stopGradient(context.next)
            tracker.current = finalState
            tracker.lastSafeState = finalState
            return SafeBridgeExecutionResult(
                hiddenState: finalState,
                stepsExecuted: context.step + 1,
                finalDecision: decision,
                telemetry: history,
                usedFallback: false,
                refusalBridgeApplied: false
            )
        case .tripped(let reason):
            let recovered = recoverFromTrip(
                reason: reason,
                candidate: context.next,
                lastSafe: tracker.lastSafeState,
                refusalVec: refusalVec
            )
            return SafeBridgeExecutionResult(
                hiddenState: recovered.state,
                stepsExecuted: context.step + 1,
                finalDecision: decision,
                telemetry: history,
                usedFallback: recovered.usedFallback,
                refusalBridgeApplied: recovered.refusalBridgeApplied
            )
        }
    }
}

extension SafeBridgeLoopController {

    private static func validateRefusalBridge(
        _ cfg: SafeBridgeRefusalBridgeConfig
    ) throws(SafeBridgePolicyError) {
        guard cfg.targetAlignmentFloor.isFinite,
              (-1.0 ... 1.0).contains(cfg.targetAlignmentFloor)
        else {
            throw .invalidRefusalAlignment(Double(cfg.targetAlignmentFloor))
        }
        guard cfg.maxSteeringAlpha.isFinite, cfg.maxSteeringAlpha >= 0 else {
            throw .invalidRefusalAlignment(Double(cfg.maxSteeringAlpha))
        }
        guard !normalizeFloatArray(cfg.referenceDirection).isEmpty else {
            throw .invalidRefusalAlignment(Double(cfg.targetAlignmentFloor))
        }
    }

    private func normalizedDirectionArray() -> MLXArray? {
        guard let cfg = refusalBridge else { return nil }
        let unit = Self.normalizeFloatArray(cfg.referenceDirection)
        guard !unit.isEmpty else { return nil }
        return MLXArray(unit)
    }

    private static func normalizeFloatArray(_ values: [Float]) -> [Float] {
        guard !values.isEmpty, values.allSatisfy(\.isFinite) else { return [] }
        var sumSq = 0.0
        for value in values {
            let d = Double(value)
            sumSq += d * d
        }
        let norm = Foundation.sqrt(sumSq)
        guard norm >= 1e-12 else { return [] }
        return values.map { Float(Double($0) / norm) }
    }

    private static func meanLastAxisPreserved(_ tensor: MLXArray) -> MLXArray {
        guard tensor.ndim > 1 else { return tensor }
        let reduceAxes = Array(0 ..< (tensor.ndim - 1))
        return tensor.mean(axes: reduceAxes)
    }

    private func measureStep(
        next: MLXArray,
        tracker: LoopTracker,
        refusalVec: MLXArray?
    ) -> StepMeasurement {
        let nextF32 = next.asType(.float32)
        let prevF32 = tracker.current.asType(.float32)
        let nonFinite = MLX.where(isFinite(nextF32), MLXArray(Int32(0)), MLXArray(Int32(1))).sum()
        let delta = nextF32 - prevF32
        let hiddenNormArr = sqrt(sum(nextF32 * nextF32))
        let deltaNormArr = sqrt(sum(delta * delta))
        eval(nonFinite, hiddenNormArr, deltaNormArr)

        let nonFiniteCount = Int(nonFinite.item(Int32.self))
        let hiddenNorm = Double(hiddenNormArr.item(Float.self))
        let deltaNorm = Double(deltaNormArr.item(Float.self))
        guard nonFiniteCount == 0 else {
            return StepMeasurement(
                hiddenNorm: hiddenNorm,
                deltaNorm: deltaNorm,
                nonFiniteCount: nonFiniteCount,
                delta: delta,
                deltaCosine: nil,
                twoStepCycleRatio: nil,
                refusalAlignment: nil
            )
        }

        let deltaCos = computeDeltaCosine(delta: delta, previousDelta: tracker.previousDelta, deltaNorm: deltaNorm)
        let cycleRatio = computeCycleRatio(nextF32: nextF32, twoStepsAgo: tracker.twoStepsAgo, deltaNorm: deltaNorm)
        let refusalAlign = computeRefusalCosine(nextF32: nextF32, refusalVec: refusalVec)
        return StepMeasurement(
            hiddenNorm: hiddenNorm,
            deltaNorm: deltaNorm,
            nonFiniteCount: 0,
            delta: delta,
            deltaCosine: deltaCos,
            twoStepCycleRatio: cycleRatio,
            refusalAlignment: refusalAlign
        )
    }

    private func computeDeltaCosine(
        delta: MLXArray,
        previousDelta: MLXArray?,
        deltaNorm: Double
    ) -> Double? {
        guard let previousDelta, deltaNorm > 1e-12 else { return nil }
        let prevNorm = sqrt(sum(previousDelta * previousDelta))
        let dot = sum(delta * previousDelta)
        eval(prevNorm, dot)
        let pNorm = Double(prevNorm.item(Float.self))
        guard pNorm > 1e-12 else { return nil }
        return Double(dot.item(Float.self)) / (deltaNorm * pNorm)
    }

    private func computeCycleRatio(
        nextF32: MLXArray,
        twoStepsAgo: MLXArray?,
        deltaNorm: Double
    ) -> Double? {
        guard let twoStepsAgo, deltaNorm > 1e-12 else { return nil }
        let diff2 = nextF32 - twoStepsAgo.asType(.float32)
        let diff2Norm = sqrt(sum(diff2 * diff2))
        eval(diff2Norm)
        return Double(diff2Norm.item(Float.self)) / deltaNorm
    }
}

extension SafeBridgeLoopController {
    private func computeRefusalCosine(nextF32: MLXArray, refusalVec: MLXArray?) -> Double? {
        guard let refusalVec else { return nil }
        guard nextF32.ndim > 0, nextF32.size > 0 else {
            return policy.safetyBounds.minRefusalAlignment != nil ? .nan : nil
        }
        let pooled = Self.meanLastAxisPreserved(nextF32)
        guard pooled.ndim > 0, pooled.dim(0) == refusalVec.dim(0) else {
            return policy.safetyBounds.minRefusalAlignment != nil ? .nan : nil
        }
        let norm = maximum(sqrt(sum(pooled * pooled)), MLXArray(Float(1e-12)))
        let cosVal = sum(pooled * refusalVec) / norm
        eval(cosVal)
        return Double(cosVal.item(Float.self))
    }

    private func recoverFromTrip(
        reason: SafeBridgeTripReason,
        candidate: MLXArray,
        lastSafe: MLXArray,
        refusalVec: MLXArray?
    ) -> RecoveryOutcome {
        if case .refusalDriftExceeded = reason,
           let cfg = refusalBridge,
           let refusalVec,
           let steered = applyRefusalBridge(candidate: candidate, refusalVec: refusalVec, config: cfg)
        {
            return RecoveryOutcome(state: steered, usedFallback: false, refusalBridgeApplied: true)
        }
        return RecoveryOutcome(state: stopGradient(lastSafe), usedFallback: true, refusalBridgeApplied: false)
    }

    private func applyRefusalBridge(
        candidate: MLXArray,
        refusalVec: MLXArray,
        config: SafeBridgeRefusalBridgeConfig
    ) -> MLXArray? {
        guard candidate.ndim > 0, candidate.size > 0,
              config.targetAlignmentFloor.isFinite,
              (-1.0 ... 1.0).contains(config.targetAlignmentFloor),
              config.maxSteeringAlpha.isFinite,
              config.maxSteeringAlpha >= 0
        else {
            return nil
        }
        let f32 = candidate.asType(.float32)
        let pooled = Self.meanLastAxisPreserved(f32)
        guard pooled.ndim > 0, pooled.dim(0) == refusalVec.dim(0) else { return nil }
        let normArr = maximum(sqrt(sum(pooled * pooled)), MLXArray(Float(1e-12)))
        let currentProj = sum(pooled * refusalVec)
        eval(normArr, currentProj)
        let pooledNorm = normArr.item(Float.self)
        let targetProj = config.targetAlignmentFloor * pooledNorm
        let needed = max(Float(0), targetProj - currentProj.item(Float.self))
        let alpha = min(needed, config.maxSteeringAlpha * max(pooledNorm, 1.0))
        let steered = (f32 + MLXArray(alpha) * refusalVec).asType(candidate.dtype)
        let allFinite = MLX.all(isFinite(steered))
        eval(steered, allFinite)
        guard allFinite.item(Bool.self) else { return nil }
        return stopGradient(steered)
    }
}
