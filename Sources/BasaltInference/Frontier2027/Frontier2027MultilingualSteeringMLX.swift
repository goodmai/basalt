import BasaltCore
import Foundation
import MLX

public enum MultilingualSteeringMLX {
    public static func applySteering(
        hidden: MLXArray,
        basis: OrthogonalizedLanguageBasis,
        config: LanguageSteeringConfig
    ) throws(BasaltError) -> MLXArray {
        guard hidden.ndim >= 1, hidden.size > 0, hidden.dim(-1) == basis.dimension else {
            throw .invalidRequestStructure(details: "lang-steer: hidden shape must end with \(basis.dimension)")
        }
        let h32 = hidden.asType(.float32)
        try ensureAllFinite(h32, label: "lang-steer hidden")
        let eEnRaw = MLXArray(basis.unitEnglish.map(Float.init), [basis.dimension])
        let eTgtRaw = MLXArray(basis.unitTargetPerp.map(Float.init), [basis.dimension])
        try ensureAllFinite(eEnRaw, label: "lang-steer unitEnglish")
        try ensureAllFinite(eTgtRaw, label: "lang-steer unitTargetPerp")
        let floor = Float(config.minNormFloor)
        let enNorm = sqrt(sum(eEnRaw * eEnRaw))
        eval(enNorm)
        let enNormVal = enNorm.item(Float.self)
        guard enNormVal.isFinite, enNormVal > floor else {
            throw .invalidRequestStructure(details: "lang-steer: unitEnglish norm below minNormFloor")
        }
        let eEn = eEnRaw / enNormVal
        let perpProj = sum(eTgtRaw * eEn)
        let eTgtUnnorm = eTgtRaw - perpProj * eEn
        let perpNorm = sqrt(sum(eTgtUnnorm * eTgtUnnorm))
        eval(perpNorm)
        let perpNormVal = perpNorm.item(Float.self)
        guard perpNormVal.isFinite, perpNormVal > floor else {
            throw .invalidRequestStructure(details: "lang-steer: unitTargetPerp is collinear with unitEnglish")
        }
        let eTgt = eTgtUnnorm / perpNormVal
        let enDot = sum(h32 * eEn, axis: -1, keepDims: true)
        let sEn = Float(config.suppressEnglishStrength)
        let alpha = Float(config.targetAlpha)
        let steered = h32 - (sEn * enDot) * eEn + alpha * eTgt
        try ensureAllFinite(steered, label: "lang-steer output")
        return steered.asType(hidden.dtype)
    }

    public static func extractContrastiveDirection(
        positiveActivations: MLXArray,
        negativeActivations: MLXArray,
        minNormFloor: Float = 1e-6
    ) throws(BasaltError) -> MLXArray {
        guard minNormFloor.isFinite, minNormFloor > 0.0 else {
            throw .invalidRequestStructure(details: "lang-steer: minNormFloor must be finite and positive")
        }
        guard positiveActivations.ndim == 2, negativeActivations.ndim == 2,
              positiveActivations.dim(0) > 0, negativeActivations.dim(0) > 0,
              positiveActivations.dim(1) > 0,
              positiveActivations.dim(1) == negativeActivations.dim(1)
        else {
            throw .invalidRequestStructure(details: "lang-steer: activations must be non-empty 2D tensors with equal width")
        }
        let pos32 = positiveActivations.asType(.float32)
        let neg32 = negativeActivations.asType(.float32)
        try ensureAllFinite(pos32, label: "lang-steer positiveActivations")
        try ensureAllFinite(neg32, label: "lang-steer negativeActivations")
        let diff = mean(pos32, axis: 0) - mean(neg32, axis: 0)
        let normTensor = sqrt(sum(diff * diff))
        eval(normTensor)
        let norm = normTensor.item(Float.self)
        guard norm.isFinite, norm > minNormFloor else {
            throw .invalidRequestStructure(details: "lang-steer: contrastive direction norm below minNormFloor")
        }
        return diff / norm
    }

    public static func applyLogitLanguagePrior(
        logits: MLXArray,
        targetTokenIDs: [Int],
        suppressedTokenIDs: [Int],
        targetBoost: Float,
        suppressedPenalty: Float
    ) throws(BasaltError) -> MLXArray {
        guard logits.ndim >= 1, logits.size > 0 else {
            throw .invalidRequestStructure(details: "lang-steer: logits must be non-empty")
        }
        guard targetBoost.isFinite, targetBoost >= 0.0, suppressedPenalty.isFinite, suppressedPenalty >= 0.0 else {
            throw .invalidRequestStructure(details: "lang-steer: boosts and penalties must be finite and non-negative")
        }
        let vocab = logits.dim(-1)
        let targetSet = try validateTokenIDs(targetTokenIDs, vocab: vocab, label: "targetTokenIDs")
        let suppressedSet = try validateTokenIDs(suppressedTokenIDs, vocab: vocab, label: "suppressedTokenIDs")
        guard targetSet.isDisjoint(with: suppressedSet) else {
            throw .invalidRequestStructure(details: "lang-steer: token ID cannot be both boosted and suppressed")
        }
        let l32 = logits.asType(.float32)
        try ensureAllFinite(l32, label: "lang-steer logits")
        var bias = [Float](repeating: 0.0, count: vocab)
        for tokenID in targetSet { bias[tokenID] = targetBoost }
        for tokenID in suppressedSet { bias[tokenID] = -suppressedPenalty }
        let shape = Array(repeating: 1, count: logits.ndim - 1) + [vocab]
        let shifted = l32 + MLXArray(bias, shape)
        try ensureAllFinite(shifted, label: "lang-steer shifted logits")
        return shifted.asType(logits.dtype)
    }

    public static func selectGreedyTokenID(_ logits: MLXArray) throws(BasaltError) -> Int {
        guard logits.ndim == 1, logits.dim(0) > 0 else {
            throw .invalidRequestStructure(details: "lang-steer: greedy selection expects non-empty 1D logits")
        }
        let l32 = logits.asType(.float32)
        try ensureAllFinite(l32, label: "lang-steer greedy logits")
        let values = l32.asArray(Float.self)
        var bestID = 0
        var bestValue = values[0]
        for idx in 1 ..< values.count where values[idx] > bestValue {
            bestValue = values[idx]
            bestID = idx
        }
        return bestID
    }

    private static func validateTokenIDs(_ ids: [Int], vocab: Int, label: String) throws(BasaltError) -> Set<Int> {
        var result = Set<Int>()
        for id in ids {
            guard id >= 0, id < vocab else {
                throw .invalidRequestStructure(details: "lang-steer: \(label) contains index \(id) outside 0..<\(vocab)")
            }
            result.insert(id)
        }
        return result
    }
}

public enum HaakkimBradleyTerryMLX {
    public static func fitWinMatrix(
        _ winMatrix: MLXArray,
        modelIDs: [String],
        dialect: ArabicDialect? = nil,
        config: HaakkimBradleyTerryConfig
    ) throws(BasaltError) -> HaakkimBradleyTerryResult {
        try HaakkimBradleyTerryCore.validateModelIDs(modelIDs, maxModels: config.maxModels)
        let m = modelIDs.count
        guard winMatrix.ndim == 2, winMatrix.dim(0) == m, winMatrix.dim(1) == m else {
            throw .invalidRequestStructure(details: "haakkim-bt: expected winMatrix shape [\(m), \(m)]")
        }
        let w32 = winMatrix.asType(.float32)
        try ensureAllFinite(w32, label: "haakkim-bt winMatrix")
        let eye = MLXArray.eye(m, dtype: .float32)
        let offDiag = MLXArray(Float(1)) - eye
        let hasNegative = MLX.any(w32 .< Float(0))
        let hasSelfWin = MLX.any(abs(w32 * eye) .> Float(0))
        eval(hasNegative, hasSelfWin)
        guard !hasNegative.item(Bool.self) else {
            throw .invalidRequestStructure(details: "haakkim-bt: winMatrix entries must be non-negative")
        }
        guard !hasSelfWin.item(Bool.self) else {
            throw .invalidRequestStructure(details: "haakkim-bt: winMatrix diagonal must be zero")
        }
        guard config.maxIterations >= 1 else {
            throw .invalidRequestStructure(details: "haakkim-bt: maxIterations must be >= 1")
        }
        let eps = Float(config.laplaceSmoothing)
        guard eps.isFinite, eps > 0.0 else {
            throw .invalidRequestStructure(details: "haakkim-bt: laplaceSmoothing must be finite and positive in Float32")
        }
        let wSmooth = (w32 + eps) * offDiag
        let wins = sum(wSmooth, axis: 1)
        let nMat = wSmooth + wSmooth.T
        let logWins = log(wins)
        let tol = Float(max(config.tolerance, 1e-6))
        var theta = MLXArray.zeros([m], dtype: .float32)
        var maxDelta = Float.infinity
        var iteration = 0
        var converged = false
        for step in 1 ... config.maxIterations {
            iteration = step
            let row = theta.reshaped(m, 1)
            let col = theta.reshaped(1, m)
            let hi = maximum(row, col)
            let logSum = hi + log(exp(row - hi) + exp(col - hi))
            let denom = sum(nMat * exp(-logSum) * offDiag, axis: 1)
            var next = logWins - log(denom)
            next = next - mean(next)
            let delta = MLX.max(abs(next - theta))
            eval(next, delta)
            maxDelta = delta.item(Float.self)
            guard maxDelta.isFinite else { throw .nonFiniteLogits }
            theta = next
            if maxDelta <= tol {
                converged = true
                break
            }
        }
        let logStrengths = theta.asArray(Float.self).map(Double.init)
        return try HaakkimBradleyTerryCore.buildResult(
            modelIDs: modelIDs,
            logStrengths: logStrengths,
            iterations: iteration,
            maxDelta: Double(maxDelta),
            converged: converged,
            dialect: dialect
        )
    }
}

private func ensureAllFinite(_ tensor: MLXArray, label: String) throws(BasaltError) {
    let finite = MLX.all(MLX.isFinite(tensor))
    eval(finite)
    guard finite.item(Bool.self) else {
        throw .invalidRequestStructure(details: "\(label) contains non-finite values")
    }
}
