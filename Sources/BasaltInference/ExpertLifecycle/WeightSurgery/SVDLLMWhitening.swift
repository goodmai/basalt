import BasaltCore
import Foundation
import MLX

public struct SVDLLMResult {
    public let factorU: MLXArray
    public let factorV: MLXArray
    public let whitenedSingularValues: [Float]
    public let theoreticalTruncationError: Float
    public let empiricalActivationError: Float
    public let rank: Int
    public let usedCholesky: Bool

    public func reconstructedWeight() -> MLXArray {
        matmul(factorU, factorV)
    }

    public func forward(_ x: MLXArray) -> MLXArray {
        matmul(matmul(x, factorV.T), factorU.T)
    }
}

public enum SVDLLMWhitening {
    public static func compress(
        weight: MLXArray,
        activations: MLXArray,
        rank: Int,
        updatedActivations: MLXArray? = nil,
        damping: Float = 1e-6
    ) throws(WeightSurgeryError) -> SVDLLMResult {
        try validateInputs(weight: weight, activations: activations, rank: rank, damping: damping)
        let xFloat = activations.asType(.float32)
        let gram = matmul(xFloat.T, xFloat)
        let evalActivations: MLXArray
        let updatedGram: MLXArray?
        if let updated = updatedActivations {
            guard updated.ndim == 2, updated.dim(0) > 0, updated.dim(1) == weight.dim(1) else {
                throw .activationDimensionMismatch(
                    expected: weight.dim(1),
                    actual: updated.ndim == 2 ? updated.dim(1) : 0
                )
            }
            let updFloat = updated.asType(.float32)
            updatedGram = matmul(updFloat.T, updFloat)
            evalActivations = updFloat
        } else {
            updatedGram = nil
            evalActivations = xFloat
        }
        let baseResult = try compressFromGram(
            weight: weight,
            gram: gram,
            rank: rank,
            updatedGram: updatedGram,
            damping: damping
        )
        let referenceOut = matmul(evalActivations, weight.asType(.float32).T)
        let approxOut = baseResult.forward(evalActivations).asType(.float32)
        let empErr = MLX.sqrt(MLX.sum(MLX.square(referenceOut - approxOut)))
        eval(empErr)
        return SVDLLMResult(
            factorU: baseResult.factorU,
            factorV: baseResult.factorV,
            whitenedSingularValues: baseResult.whitenedSingularValues,
            theoreticalTruncationError: baseResult.theoreticalTruncationError,
            empiricalActivationError: empErr.item(Float.self),
            rank: baseResult.rank,
            usedCholesky: baseResult.usedCholesky
        )
    }

    public static func compressFromGram(
        weight: MLXArray,
        gram: MLXArray,
        rank: Int,
        updatedGram: MLXArray? = nil,
        damping: Float = 1e-6
    ) throws(WeightSurgeryError) -> SVDLLMResult {
        let dIn = try validateGramInputs(weight: weight, gram: gram, rank: rank, updatedGram: updatedGram, damping: damping)
        let wFloat = weight.asType(.float32)
        let (sFactor, sInv, usedCholesky) = computeWhiteningCholeskyOrFallback(
            gram: gram.asType(.float32),
            damping: damping
        )
        let ws = matmul(wFloat, sFactor)
        let (uMat, sigma, vtMat) = MLXLinalg.svd(ws, stream: .cpu)
        eval(uMat, sigma, vtMat)

        let sigmaHost = sigma.asArray(Float.self)
        let tailError = computeTailError(singularValues: sigmaHost, rank: rank)
        let uR = uMat[0..., 0 ..< rank]
        let sigR = sigma[0 ..< rank]
        let vtR = vtMat[0 ..< rank, 0...]
        let sqrtSig = MLX.sqrt(MLX.maximum(sigR, Float(0)))

        let leftU: MLXArray
        if let gramUpd = updatedGram {
            leftU = closedFormLeftUpdate(
                weight: wFloat,
                sInv: sInv,
                vtR: vtR,
                sigR: sigR,
                updatedGram: gramUpd.asType(.float32)
            )
        } else {
            leftU = uR
        }

        let factorU = (leftU * sqrtSig.reshaped([1, rank])).asType(weight.dtype)
        let factorV = (sqrtSig.reshaped([rank, 1]) * matmul(vtR, sInv)).asType(weight.dtype)
        eval(factorU, factorV)
        _ = dIn

        return SVDLLMResult(
            factorU: factorU,
            factorV: factorV,
            whitenedSingularValues: sigmaHost,
            theoreticalTruncationError: tailError,
            empiricalActivationError: tailError,
            rank: rank,
            usedCholesky: usedCholesky
        )
    }

    public static func naiveSVDActivationError(
        weight: MLXArray,
        activations: MLXArray,
        rank: Int
    ) throws(WeightSurgeryError) -> Float {
        try validateInputs(weight: weight, activations: activations, rank: rank, damping: 0)
        let wFloat = weight.asType(.float32)
        let xFloat = activations.asType(.float32)
        let (uMat, sigma, vtMat) = MLXLinalg.svd(wFloat, stream: .cpu)
        let wApprox = matmul(uMat[0..., 0 ..< rank] * sigma[0 ..< rank].reshaped([1, rank]), vtMat[0 ..< rank, 0...])
        let diff = matmul(xFloat, wFloat.T) - matmul(xFloat, wApprox.T)
        let err = MLX.sqrt(MLX.sum(MLX.square(diff)))
        eval(err)
        return err.item(Float.self)
    }
}

extension SVDLLMWhitening {
    private static func validateGramInputs(
        weight: MLXArray,
        gram: MLXArray,
        rank: Int,
        updatedGram: MLXArray?,
        damping: Float
    ) throws(WeightSurgeryError) -> Int {
        guard weight.ndim == 2, weight.dim(0) > 0, weight.dim(1) > 0 else {
            throw .invalidMatrixShape(
                rows: weight.ndim > 0 ? weight.dim(0) : 0,
                cols: weight.ndim > 1 ? weight.dim(1) : 0
            )
        }
        let dIn = weight.dim(1)
        guard gram.ndim == 2, gram.dim(0) == dIn, gram.dim(1) == dIn else {
            throw .activationDimensionMismatch(expected: dIn, actual: gram.ndim == 2 ? gram.dim(0) : 0)
        }
        if let gramUpd = updatedGram {
            guard gramUpd.ndim == 2, gramUpd.dim(0) == dIn, gramUpd.dim(1) == dIn else {
                throw .activationDimensionMismatch(expected: dIn, actual: gramUpd.ndim == 2 ? gramUpd.dim(0) : 0)
            }
        }
        let maxRank = min(weight.dim(0), dIn)
        guard rank >= 1, rank <= maxRank else {
            throw .invalidRank(requested: rank, maxRank: maxRank)
        }
        guard damping.isFinite, damping >= 0 else {
            throw .nonFiniteMetric(name: "damping")
        }
        return dIn
    }

    private static func validateInputs(
        weight: MLXArray,
        activations: MLXArray,
        rank: Int,
        damping: Float
    ) throws(WeightSurgeryError) {
        guard weight.ndim == 2, weight.dim(0) > 0, weight.dim(1) > 0 else {
            throw .invalidMatrixShape(
                rows: weight.ndim > 0 ? weight.dim(0) : 0,
                cols: weight.ndim > 1 ? weight.dim(1) : 0
            )
        }
        let dIn = weight.dim(1)
        guard activations.ndim == 2, activations.dim(0) > 0, activations.dim(1) == dIn else {
            throw .activationDimensionMismatch(expected: dIn, actual: activations.ndim == 2 ? activations.dim(1) : 0)
        }
        let maxRank = min(weight.dim(0), dIn)
        guard rank >= 1, rank <= maxRank else {
            throw .invalidRank(requested: rank, maxRank: maxRank)
        }
        guard damping.isFinite, damping >= 0 else {
            throw .nonFiniteMetric(name: "damping")
        }
    }

    private static func computeWhiteningCholeskyOrFallback(
        gram: MLXArray,
        damping: Float
    ) -> (s: MLXArray, sInv: MLXArray, usedCholesky: Bool) {
        let dIn = gram.dim(0)
        let sym = 0.5 * (gram + gram.T)
        let diag = sym.diagonal()
        let diagMean = MLX.mean(diag)
        let diagMax = MLX.max(MLX.abs(diag))
        eval(diagMean, diagMax)
        let meanVal = max(diagMean.item(Float.self), 1e-8)
        let maxVal = max(diagMax.item(Float.self), 1e-8)
        let eye = MLXArray.eye(dIn, dtype: .float32)
        let reg = sym + eye * max(damping * meanVal, 1e-10)
        let sChol = MLXLinalg.cholesky(reg, upper: false, stream: .cpu)
        let sFinite = all(isFinite(sChol))
        let minCholDiag = MLX.min(MLX.abs(sChol.diagonal()))
        let cholReconErr = MLX.max(MLX.abs(matmul(sChol, sChol.T) - reg))
        eval(sChol, sFinite, minCholDiag, cholReconErr)
        let diagFloor = max(1e-6 * maxVal.squareRoot(), 1e-7)
        if sFinite.item(Bool.self),
           minCholDiag.item(Float.self) > diagFloor,
           cholReconErr.item(Float.self) <= max(1e-3 * maxVal, 1e-4) {
            let sInv = MLXLinalg.triInv(sChol, upper: false, stream: .cpu)
            let invFinite = all(isFinite(sInv))
            let invReconErr = MLX.max(MLX.abs(matmul(sChol, sInv) - eye))
            eval(sInv, invFinite, invReconErr)
            if invFinite.item(Bool.self), invReconErr.item(Float.self) <= 1e-2 {
                return (sChol, sInv, true)
            }
        }
        let fallback = InputWhitenedSVD.computeWhiteningPair(
            hessian: sym,
            epsilonFloor: max(damping, 1e-5)
        )
        return (fallback.s, fallback.sInv, false)
    }

    private static func closedFormLeftUpdate(
        weight: MLXArray,
        sInv: MLXArray,
        vtR: MLXArray,
        sigR: MLXArray,
        updatedGram: MLXArray
    ) -> MLXArray {
        let rank = sigR.dim(0)
        let bProj = matmul(sInv.T, vtR.T) * sigR.reshaped([1, rank])
        let lhsBase = matmul(bProj.T, matmul(updatedGram, bProj))
        let lhsDiag = MLX.mean(lhsBase.diagonal())
        eval(lhsDiag)
        let ridge = max(1e-6 * max(lhsDiag.item(Float.self), 1e-8), 1e-8)
        let lhs = lhsBase + MLXArray.eye(rank, dtype: .float32) * ridge
        let rhs = matmul(weight, matmul(updatedGram, bProj))
        let solved = MLXLinalg.solve(lhs.T, rhs.T, stream: .cpu).T
        eval(solved)
        return solved
    }

    private static func computeTailError(singularValues: [Float], rank: Int) -> Float {
        guard rank < singularValues.count else { return 0 }
        var sumSq: Double = 0
        for idx in rank ..< singularValues.count {
            let v = Double(singularValues[idx])
            sumSq += v * v
        }
        return Float(sumSq.squareRoot())
    }
}
