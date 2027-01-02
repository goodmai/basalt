import BasaltCore
import Foundation
import MLX

public struct FourBitProbeConfig: Sendable, Equatable {
    public let preQuantTargetScore: Double
    public let postQuantTargetScore: Double
    public let quantScheme: WeightSurgeryQuantScheme
    public let groupSize: Int

    public init(
        preQuantTargetScore: Double,
        postQuantTargetScore: Double,
        quantScheme: WeightSurgeryQuantScheme = .affine4,
        groupSize: Int = 32
    ) {
        self.preQuantTargetScore = preQuantTargetScore
        self.postQuantTargetScore = postQuantTargetScore
        self.quantScheme = quantScheme
        self.groupSize = groupSize
    }
}

public struct WeightSurgeryMLXProbeInput {
    public let weightBefore: MLXArray
    public let weightAfter: MLXArray
    public let retainedActivations: MLXArray
    public let referenceLogits: [[Double]]
    public let candidateLogits: [[Double]]
    public let fourBitConfig: FourBitProbeConfig

    public init(
        weightBefore: MLXArray,
        weightAfter: MLXArray,
        retainedActivations: MLXArray,
        referenceLogits: [[Double]],
        candidateLogits: [[Double]],
        fourBitConfig: FourBitProbeConfig
    ) {
        self.weightBefore = weightBefore
        self.weightAfter = weightAfter
        self.retainedActivations = retainedActivations
        self.referenceLogits = referenceLogits
        self.candidateLogits = candidateLogits
        self.fourBitConfig = fourBitConfig
    }
}

public enum WeightSurgeryGateMLX {
    public static func evaluate(
        input: WeightSurgeryMLXProbeInput,
        thresholds: WeightSurgeryGateThresholds = WeightSurgeryGateThresholds()
    ) throws(WeightSurgeryError) -> WeightSurgeryGateReport {
        guard input.weightBefore.ndim == 2,
              input.weightAfter.shape == input.weightBefore.shape else {
            throw .invalidMatrixShape(
                rows: input.weightBefore.ndim > 0 ? input.weightBefore.dim(0) : 0,
                cols: input.weightBefore.ndim > 1 ? input.weightBefore.dim(1) : 0
            )
        }
        let dIn = input.weightBefore.dim(1)
        guard input.retainedActivations.ndim == 2,
              input.retainedActivations.dim(0) > 0,
              input.retainedActivations.dim(1) == dIn else {
            throw .activationDimensionMismatch(
                expected: dIn,
                actual: input.retainedActivations.ndim == 2 ? input.retainedActivations.dim(1) : 0
            )
        }

        let spectralDrift = spectralNormDrift(before: input.weightBefore, after: input.weightAfter)
        let retainedKL = try WeightSurgeryGateEvaluator.retainedTaskKL(
            referenceLogits: input.referenceLogits,
            candidateLogits: input.candidateLogits
        )
        let cfg = input.fourBitConfig
        let quantStats = try measureFourBitStability(
            before: input.weightBefore,
            after: input.weightAfter,
            retainedActivations: input.retainedActivations,
            scheme: cfg.quantScheme,
            groupSize: cfg.groupSize
        )
        let rawDelta = cfg.postQuantTargetScore - cfg.preQuantTargetScore
        let resurrectionDelta = (cfg.postQuantTargetScore.isFinite && cfg.preQuantTargetScore.isFinite && rawDelta.isFinite)
            ? max(0.0, rawDelta)
            : Double.nan

        let measurements = WeightSurgeryGateMeasurements(
            spectralNormDrift: spectralDrift,
            retainedTaskKL: retainedKL,
            fourBit: FourBitStabilityMetrics(
                resurrectionDelta: resurrectionDelta,
                retainedDrift: quantStats.retainedDrift,
                snapRatio: quantStats.snapRatio,
                quantScheme: cfg.quantScheme,
                quantizationBits: 4
            )
        )
        return WeightSurgeryGateEvaluator.evaluate(measurements: measurements, thresholds: thresholds)
    }

    public static func spectralNormDrift(before: MLXArray, after: MLXArray) -> Double {
        guard before.ndim == 2, after.shape == before.shape, before.size > 0 else {
            return Double.nan
        }
        let (w0, delta): (MLXArray, MLXArray)
        if before.dtype == .float64 || after.dtype == .float64 {
            (w0, delta) = Device.withDefaultDevice(.cpu) {
                let b = before.asType(.float32)
                let d = (after.asType(.float64) - before.asType(.float64)).asType(.float32)
                eval(b, d)
                return (b, d)
            }
        } else {
            w0 = before.asType(.float32)
            delta = (after - before).asType(.float32)
        }
        let baseSingular: MLXArray = MLXLinalg.svd(w0, stream: .cpu)
        let deltaSingular: MLXArray = MLXLinalg.svd(delta, stream: .cpu)
        let baseTop = MLX.max(baseSingular)
        let deltaTop = MLX.max(deltaSingular)
        eval(baseTop, deltaTop)
        let baseVal = Double(baseTop.item(Float.self))
        let deltaVal = Double(deltaTop.item(Float.self))
        guard baseVal.isFinite, deltaVal.isFinite else { return Double.nan }
        let denom = max(baseVal, 1e-12)
        return deltaVal / denom
    }

    private static func toFloat32Safe(_ array: MLXArray) -> MLXArray {
        guard array.dtype == .float64 else { return array.asType(.float32) }
        return Device.withDefaultDevice(.cpu) {
            let cast = array.asType(.float32)
            eval(cast)
            return cast
        }
    }

    private static func measureFourBitStability(
        before: MLXArray,
        after: MLXArray,
        retainedActivations: MLXArray,
        scheme: WeightSurgeryQuantScheme,
        groupSize: Int
    ) throws(WeightSurgeryError) -> (snapRatio: Double, retainedDrift: Double) {
        let (mode, resolvedGroup) = resolveQuantMode(scheme: scheme, groupSize: groupSize)
        let validGroup = mode == .affine ? [32, 64, 128].contains(resolvedGroup) : resolvedGroup > 0
        guard validGroup, before.dim(1) % resolvedGroup == 0 else {
            throw .invalidQuantizationSpec(bits: 4, groupSize: resolvedGroup)
        }
        let before32 = toFloat32Safe(before)
        let after32 = toFloat32Safe(after)
        let snap0 = quantizeFourBitSnapshot(weight: before32, mode: mode, groupSize: resolvedGroup)
        let snap1 = quantizeFourBitSnapshot(weight: after32, mode: mode, groupSize: resolvedGroup)
        let editedMask = MLX.abs(after32 - before32) .> Float(1e-6)
        let sameBucketMask = computeSameBucketMask(before: snap0, after: snap1, groupSize: resolvedGroup)
        let snappedMask = editedMask .&& sameBucketMask
        let editedCount = MLX.sum(editedMask.asType(.float32))
        let snappedCount = MLX.sum(snappedMask.asType(.float32))

        let xFloat = toFloat32Safe(retainedActivations)
        let yAfter = matmul(xFloat, after32.T)
        let yQuant = matmul(xFloat, snap1.dequantized.T)
        let outDiff = MLX.sqrt(MLX.sum(MLX.square(yAfter - yQuant)))
        let outBase = MLX.maximum(MLX.sqrt(MLX.sum(MLX.square(yAfter))), Float(1e-12))
        let relDrift = outDiff / outBase
        eval(editedCount, snappedCount, relDrift)

        let edits = Double(editedCount.item(Float.self))
        let snapRatio = edits > 0 ? Double(snappedCount.item(Float.self)) / edits : 0.0
        return (snapRatio, Double(relDrift.item(Float.self)))
    }
}

extension WeightSurgeryGateMLX {
    private struct QuantizedSnapshot {
        let dequantized: MLXArray
        let scales: MLXArray
        let biases: MLXArray?
    }

    private static func quantizeFourBitSnapshot(
        weight: MLXArray,
        mode: QuantizationMode,
        groupSize: Int
    ) -> QuantizedSnapshot {
        let qDType: DType = mode == .affine ? .float32 : .bfloat16
        if mode == .nvfp4 {
            let (wq, scales, globalScale) = WeightConverter.quantizedNVFP4(weight.asType(qDType))
            let deq = MLX.dequantized(
                wq,
                scales: scales,
                biases: nil,
                groupSize: 16,
                bits: 4,
                mode: .nvfp4,
                globalScale: globalScale,
                dtype: .float32
            )
            return QuantizedSnapshot(dequantized: deq, scales: scales, biases: nil)
        }
        let (wq, scales, biases) = MLX.quantized(
            weight.asType(qDType),
            groupSize: groupSize,
            bits: 4,
            mode: mode,
            globalScale: nil
        )
        let deq = MLX.dequantized(
            wq,
            scales: scales,
            biases: biases,
            groupSize: groupSize,
            bits: 4,
            mode: mode,
            globalScale: nil,
            dtype: .float32
        )
        return QuantizedSnapshot(dequantized: deq, scales: scales, biases: biases)
    }

    private static func computeSameBucketMask(
        before: QuantizedSnapshot,
        after: QuantizedSnapshot,
        groupSize: Int
    ) -> MLXArray {
        guard before.biases != nil, after.biases != nil else {
            return MLX.abs(after.dequantized - before.dequantized) .<= Float(1e-6)
        }
        let rows = before.dequantized.dim(0)
        let cols = before.dequantized.dim(1)
        let groups = cols / groupSize
        let diff = MLX.abs(after.dequantized - before.dequantized).reshaped([rows, groups, groupSize])
        let stepTol = MLX.maximum(MLX.abs(before.scales.asType(.float32)).reshaped([rows, groups, 1]) * Float(0.25), Float(1e-6))
        return (diff .<= stepTol).reshaped([rows, cols])
    }

    private static func resolveQuantMode(
        scheme: WeightSurgeryQuantScheme,
        groupSize: Int
    ) -> (QuantizationMode, Int) {
        switch scheme {
        case .affine4, .pvMacaq4:
            return (.affine, groupSize)
        case .mxfp4:
            return (.mxfp4, 32)
        case .nvfp4:
            return (.nvfp4, 16)
        }
    }
}
