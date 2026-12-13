import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

extension NullSpaceAbliteration {
    public static func extractProjectedDirection(
        targetActivations: MLXArray,
        retainActivations: MLXArray,
        winsorQuantile: Float = 0.995
    ) throws(HardExcisionError) -> MLXArray {
        try MoEHardExcision.validateFinite(targetActivations, name: "targetActivations")
        try MoEHardExcision.validateFinite(retainActivations, name: "retainActivations")
        guard targetActivations.ndim == 2, retainActivations.ndim == 2,
              targetActivations.dim(1) == retainActivations.dim(1)
        else {
            throw .shapeMismatch(
                expected: "2D activation matrices with matching hidden width",
                actual: "target=\(targetActivations.shape), retain=\(retainActivations.shape)"
            )
        }
        let muTarget = winsorizeVector(MLX.mean(targetActivations.asType(.float32), axis: 0), quantile: winsorQuantile)
        let muRetain = winsorizeVector(MLX.mean(retainActivations.asType(.float32), axis: 0), quantile: winsorQuantile)
        let rawDiff = muTarget - muRetain
        let retainNorm = MLX.sqrt(MLX.sum(muRetain * muRetain)) + Float(1e-12)
        let retainUnit = muRetain / retainNorm
        let projection = MLX.sum(rawDiff * retainUnit)
        let orth = rawDiff - projection * retainUnit
        let orthNorm = MLX.sqrt(MLX.sum(orth * orth)) + Float(1e-12)
        let unit = orth / orthNorm
        eval(unit)
        return unit
    }

    public static func applyMPOA(
        weight: MLXArray,
        direction: MLXArray,
        config: MPOAConfig = MPOAConfig()
    ) throws(HardExcisionError) -> MLXArray {
        try MoEHardExcision.validateFinite(weight, name: "weight")
        try MoEHardExcision.validateFinite(direction, name: "direction")
        guard weight.ndim == 2, direction.ndim == 1 else {
            throw .shapeMismatch(expected: "2D weight and 1D direction", actual: "W=\(weight.shape), dir=\(direction.shape)")
        }
        let w = weight.asType(.float32)
        let rawDir = direction.asType(.float32)
        let dirNorm = MLX.sqrt(MLX.sum(rawDir * rawDir))
        eval(dirNorm)
        guard dirNorm.item(Float.self) > 1e-12 else {
            throw .evaluationFailed(details: "MPOA direction has near-zero norm")
        }
        let r = rawDir / dirNorm
        let wOrth: MLXArray
        switch config.side {
        case .write:
            guard r.dim(0) == w.dim(0) else {
                throw .shapeMismatch(expected: "direction length \(w.dim(0))", actual: "\(r.dim(0))")
            }
            let rCol = r.reshaped([w.dim(0), 1])
            wOrth = w - config.alpha * MLX.matmul(rCol, MLX.matmul(rCol.T, w))
        case .read:
            guard r.dim(0) == w.dim(1) else {
                throw .shapeMismatch(expected: "direction length \(w.dim(1))", actual: "\(r.dim(0))")
            }
            let rCol = r.reshaped([w.dim(1), 1])
            wOrth = w - config.alpha * MLX.matmul(MLX.matmul(w, rCol), rCol.T)
        }
        let result: MLXArray
        if config.preserveRowNorms {
            let origRowNorms = MLX.sqrt(MLX.sum(w * w, axis: 1, keepDims: true))
            let newRowNorms = MLX.sqrt(MLX.sum(wOrth * wOrth, axis: 1, keepDims: true)) + Float(1e-12)
            result = wOrth * (origRowNorms / newRowNorms)
        } else {
            result = wOrth
        }
        let cast = result.asType(weight.dtype)
        eval(cast)
        return cast
    }

    public static func applyMPOAToLinear(
        _ linear: Linear,
        direction: MLXArray,
        config: MPOAConfig = MPOAConfig()
    ) throws(HardExcisionError) -> Linear {
        let (denseW, bias) = try MoEHardExcision.extractDenseWeight(from: linear)
        let updatedW = try applyMPOA(weight: denseW, direction: direction, config: config)
        return try MoEHardExcision.repackLinear(linear, newWeight: updatedW, newBias: bias)
    }

    private static func winsorizeVector(_ vec: MLXArray, quantile: Float) -> MLXArray {
        eval(vec)
        let absVals = vec.asArray(Float.self).map(abs).sorted()
        guard !absVals.isEmpty else { return vec }
        let clampedQ = min(1.0, max(0.0, quantile))
        let pos = min(absVals.count - 1, Int((Double(absVals.count - 1) * Double(clampedQ)).rounded()))
        let threshold = absVals[pos]
        return MLX.clip(vec, min: -threshold, max: threshold)
    }
}
