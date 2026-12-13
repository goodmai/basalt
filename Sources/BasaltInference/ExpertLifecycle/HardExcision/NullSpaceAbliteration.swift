import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public enum AblationSide: String, Sendable, Codable, Equatable {
    case write
    case read
}

public struct AlphaEditConfig: Sendable, Codable, Equatable {
    public let eigenThreshold: Float
    public let regLambda: Float

    public init(eigenThreshold: Float = 1e-2, regLambda: Float = 1.0) {
        self.eigenThreshold = eigenThreshold
        self.regLambda = regLambda
    }
}

public struct MPOAConfig: Sendable, Codable, Equatable {
    public let winsorQuantile: Float
    public let alpha: Float
    public let side: AblationSide
    public let preserveRowNorms: Bool

    public init(
        winsorQuantile: Float = 0.995,
        alpha: Float = 1.0,
        side: AblationSide = .write,
        preserveRowNorms: Bool = true
    ) {
        self.winsorQuantile = winsorQuantile
        self.alpha = alpha
        self.side = side
        self.preserveRowNorms = preserveRowNorms
    }
}

public struct LEACETransform {
    public let projector: MLXArray
    public let biasShift: MLXArray
    public let meanX: MLXArray
}

public enum NullSpaceAbliteration {
    public static func computeNullSpaceProjector(
        retainedKeys: MLXArray,
        eigenThreshold: Float = 1e-2
    ) throws(HardExcisionError) -> MLXArray {
        try MoEHardExcision.validateFinite(retainedKeys, name: "retainedKeys")
        guard retainedKeys.ndim == 2 else {
            throw .shapeMismatch(expected: "2D retainedKeys [d_in, N_0]", actual: "\(retainedKeys.shape)")
        }
        let dIn = retainedKeys.dim(0)
        guard eigenThreshold >= 0, eigenThreshold.isFinite else {
            throw .evaluationFailed(details: "eigenThreshold must be non-negative and finite")
        }
        let k0 = retainedKeys.asType(.float32)
        let cov = MLX.matmul(k0, k0.T)
        let sym = 0.5 * (cov + cov.T)
        let (eigVals, eigVecs) = MLXLinalg.eigh(sym, stream: .cpu)
        eval(eigVals, eigVecs)
        let vals = eigVals.asArray(Float.self)
        let nullIndices = vals.indices.filter { vals[$0] <= eigenThreshold }
        if nullIndices.isEmpty {
            return MLXArray.zeros([dIn, dIn], dtype: .float32)
        }
        let idx = MLXArray(nullIndices.map(Int32.init))
        let uNull = eigVecs[0..., idx]
        let projector = MLX.matmul(uNull, uNull.T)
        let symProj = 0.5 * (projector + projector.T)
        eval(symProj)
        return symProj
    }

    public static func alphaEditUpdate(
        weight: MLXArray,
        editKeys: MLXArray,
        targetValues: MLXArray,
        nullProjector: MLXArray,
        previousEditKeys: MLXArray? = nil,
        config: AlphaEditConfig = AlphaEditConfig()
    ) throws(HardExcisionError) -> MLXArray {
        try validateAlphaEditInputs(
            weight: weight, editKeys: editKeys, targetValues: targetValues, nullProjector: nullProjector
        )
        guard config.regLambda > 0, config.regLambda.isFinite else {
            throw .evaluationFailed(details: "AlphaEdit regLambda must be positive and finite")
        }
        let w = weight.asType(.float32)
        let k1 = editKeys.asType(.float32)
        let v1 = targetValues.asType(.float32)
        let pMat = nullProjector.asType(.float32)
        let dIn = w.dim(1)
        let residual = v1 - MLX.matmul(w, k1)
        var keyCov = MLX.matmul(k1, k1.T)
        if let kp = previousEditKeys, kp.size > 0 {
            try MoEHardExcision.validateFinite(kp, name: "previousEditKeys")
            guard kp.ndim == 2, kp.dim(0) == dIn else {
                throw .shapeMismatch(expected: "previousEditKeys [\(dIn), N_p]", actual: "\(kp.shape)")
            }
            let kp32 = kp.asType(.float32)
            keyCov = keyCov + MLX.matmul(kp32, kp32.T)
        }
        let gram = MLX.matmul(keyCov, pMat) + MLXArray.eye(dIn, dtype: .float32) * config.regLambda
        let rhs = MLX.matmul(MLX.matmul(residual, k1.T), pMat)
        let deltaT = MLXLinalg.solve(gram.T, rhs.T, stream: .cpu)
        let delta = MLX.matmul(deltaT.T, pMat)
        let updated = (w + delta).asType(weight.dtype)
        eval(updated)
        return updated
    }

    public static func alphaEditErase(
        weight: MLXArray,
        eraseKeys: MLXArray,
        retainedKeys: MLXArray,
        config: AlphaEditConfig = AlphaEditConfig()
    ) throws(HardExcisionError) -> (updatedWeight: MLXArray, projector: MLXArray) {
        let projector = try computeNullSpaceProjector(
            retainedKeys: retainedKeys,
            eigenThreshold: config.eigenThreshold
        )
        let zeroTargets = MLXArray.zeros([weight.dim(0), eraseKeys.dim(1)], dtype: .float32)
        let updated = try alphaEditUpdate(
            weight: weight,
            editKeys: eraseKeys,
            targetValues: zeroTargets,
            nullProjector: projector,
            config: config
        )
        return (updated, projector)
    }

    public static func computeLEACE(
        activations: MLXArray,
        conceptLabels: MLXArray,
        regularization: Float = 1e-5
    ) throws(HardExcisionError) -> LEACETransform {
        try MoEHardExcision.validateFinite(activations, name: "activations")
        try MoEHardExcision.validateFinite(conceptLabels, name: "conceptLabels")
        guard activations.ndim == 2, activations.dim(0) >= 2 else {
            throw .shapeMismatch(expected: "activations [N >= 2, d]", actual: "\(activations.shape)")
        }
        let n = activations.dim(0)
        let d = activations.dim(1)
        let zMat: MLXArray
        if conceptLabels.ndim == 1, conceptLabels.dim(0) == n {
            zMat = conceptLabels.reshaped([n, 1]).asType(.float32)
        } else if conceptLabels.ndim == 2, conceptLabels.dim(0) == n {
            zMat = conceptLabels.asType(.float32)
        } else {
            throw .shapeMismatch(expected: "conceptLabels [\(n)] or [\(n), c]", actual: "\(conceptLabels.shape)")
        }
        let xF32 = activations.asType(.float32)
        let muX = MLX.mean(xF32, axis: 0)
        let muZ = MLX.mean(zMat, axis: 0)
        let xc = xF32 - muX
        let zc = zMat - muZ
        let invN = Float(1.0) / Float(n)
        let reg = max(regularization, 1e-7)
        let sigmaXX = MLX.matmul(xc.T, xc) * invN + MLXArray.eye(d, dtype: .float32) * reg
        let sigmaXZ = MLX.matmul(xc.T, zc) * invN
        let symXX = 0.5 * (sigmaXX + sigmaXX.T)
        let (eigVals, eigVecs) = MLXLinalg.eigh(symXX, stream: .cpu)
        let clampedVals = MLX.maximum(eigVals, MLXArray(reg))
        let invSqrt = MLX.rsqrt(clampedVals)
        let sqrtVals = MLX.sqrt(clampedVals)
        let whiten = MLX.matmul(eigVecs * invSqrt.reshaped([1, d]), eigVecs.T)
        let whitenPinverse = MLX.matmul(eigVecs * sqrtVals.reshaped([1, d]), eigVecs.T)
        let whitenedCross = MLX.matmul(whiten, sigmaXZ)
        let (uMat, sVals, _) = MLXLinalg.svd(whitenedCross, stream: .cpu)
        eval(sVals, uMat)
        let sArray = sVals.asArray(Float.self)
        let sPeak = sArray.max() ?? 0
        let rankIndices = sArray.indices.filter { sArray[$0] > max(1e-6 * sPeak, 1e-8) }
        let eye = MLXArray.eye(d, dtype: .float32)
        let projector: MLXArray
        if rankIndices.isEmpty {
            projector = eye
        } else {
            let idx = MLXArray(rankIndices.map(Int32.init))
            let uRank = uMat[0..., idx]
            let pOrth = MLX.matmul(uRank, uRank.T)
            projector = eye - MLX.matmul(MLX.matmul(whitenPinverse, pOrth), whiten)
        }
        let biasShift = MLX.matmul(eye - projector, muX.reshaped([d, 1])).reshaped([d])
        eval(projector, biasShift, muX)
        return LEACETransform(projector: projector, biasShift: biasShift, meanX: muX)
    }

    public static func applyLEACE(
        to activations: MLXArray,
        transform: LEACETransform
    ) throws(HardExcisionError) -> MLXArray {
        try MoEHardExcision.validateFinite(activations, name: "activations")
        guard activations.ndim == 2, activations.dim(1) == transform.projector.dim(0) else {
            throw .shapeMismatch(expected: "activations [N, \(transform.projector.dim(0))]", actual: "\(activations.shape)")
        }
        let out = MLX.matmul(activations.asType(.float32), transform.projector.T) + transform.biasShift
        eval(out)
        return out.asType(activations.dtype)
    }

    public static func applyLEACEToWeight(
        weight: MLXArray,
        bias: MLXArray?,
        transform: LEACETransform
    ) throws(HardExcisionError) -> (weight: MLXArray, bias: MLXArray?) {
        try MoEHardExcision.validateFinite(weight, name: "weight")
        guard weight.ndim == 2, weight.dim(0) == transform.projector.dim(0) else {
            throw .shapeMismatch(expected: "weight [\(transform.projector.dim(0)), d_in]", actual: "\(weight.shape)")
        }
        let updatedW = MLX.matmul(transform.projector, weight.asType(.float32)).asType(weight.dtype)
        let updatedBias: MLXArray?
        if let bias {
            try MoEHardExcision.validateFinite(bias, name: "bias")
            let shifted = MLX.matmul(transform.projector, bias.asType(.float32).reshaped([bias.dim(0), 1])).reshaped([bias.dim(0)])
            updatedBias = (shifted + transform.biasShift).asType(bias.dtype)
        } else {
            updatedBias = nil
        }
        eval(updatedW)
        if let updatedBias { eval(updatedBias) }
        return (updatedW, updatedBias)
    }
}

extension NullSpaceAbliteration {
    private static func validateAlphaEditInputs(
        weight: MLXArray,
        editKeys: MLXArray,
        targetValues: MLXArray,
        nullProjector: MLXArray
    ) throws(HardExcisionError) {
        try MoEHardExcision.validateFinite(weight, name: "weight")
        try MoEHardExcision.validateFinite(editKeys, name: "editKeys")
        try MoEHardExcision.validateFinite(targetValues, name: "targetValues")
        try MoEHardExcision.validateFinite(nullProjector, name: "nullProjector")
        guard weight.ndim == 2, editKeys.ndim == 2, targetValues.ndim == 2, nullProjector.ndim == 2,
              editKeys.dim(0) == weight.dim(1),
              targetValues.dim(0) == weight.dim(0),
              targetValues.dim(1) == editKeys.dim(1),
              nullProjector.dim(0) == weight.dim(1),
              nullProjector.dim(1) == weight.dim(1)
        else {
            throw .shapeMismatch(
                expected: "W[d_out,d_in], K1[d_in,T], V1[d_out,T], P[d_in,d_in]",
                actual: "W=\(weight.shape), K1=\(editKeys.shape), V1=\(targetValues.shape), P=\(nullProjector.shape)"
            )
        }
    }
}
