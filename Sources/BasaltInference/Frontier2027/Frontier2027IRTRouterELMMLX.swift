import BasaltCore
import Foundation
import MLX
import MLXLMCommon

public enum IRTScalingLadderMLX {
    public static func predictProbabilities(
        theta: Float,
        discriminations: MLXArray,
        difficulties: MLXArray
    ) throws(BasaltError) -> MLXArray {
        guard theta.isFinite else {
            throw .invalidRequestStructure(details: "irt-mlx: theta must be finite")
        }
        guard discriminations.ndim == 1,
              difficulties.ndim == 1,
              discriminations.dim(0) > 0,
              discriminations.dim(0) == difficulties.dim(0)
        else {
            throw .invalidRequestStructure(details: "irt-mlx: discriminations and difficulties must be non-empty 1D tensors of equal length")
        }
        let a32 = discriminations.asType(.float32)
        let b32 = difficulties.asType(.float32)
        try ensureAllFinite(a32, label: "irt-mlx discriminations")
        try ensureAllFinite(b32, label: "irt-mlx difficulties")
        let allPositive = MLX.all(a32 .> Float(0))
        eval(allPositive)
        guard allPositive.item(Bool.self) else {
            throw .invalidRequestStructure(details: "irt-mlx: discriminations must be positive")
        }
        let z = a32 * (MLXArray(theta, dtype: .float32) - b32)
        let nonNeg = z .>= Float(0)
        let expNegAbs = MLX.exp(-MLX.abs(z))
        let posSig = Float(1) / (Float(1) + expNegAbs)
        let negSig = expNegAbs / (Float(1) + expNegAbs)
        let probs = MLX.where(nonNeg, posSig, negSig)
        try ensureAllFinite(probs, label: "irt-mlx probabilities")
        return probs
    }

    public static func fitAbility(
        responses: MLXArray,
        discriminations: MLXArray,
        difficulties: MLXArray,
        priorMean: Double = 0.0,
        priorPrecision: Double = 1.0
    ) throws(BasaltError) -> IRTAbilityEstimate {
        guard responses.ndim == 1,
              discriminations.ndim == 1,
              difficulties.ndim == 1,
              responses.dim(0) > 0,
              responses.dim(0) == discriminations.dim(0),
              responses.dim(0) == difficulties.dim(0)
        else {
            throw .invalidRequestStructure(details: "irt-mlx: responses, discriminations, and difficulties must be non-empty 1D tensors of equal length")
        }
        let r32 = responses.asType(.float32)
        let a32 = discriminations.asType(.float32)
        let b32 = difficulties.asType(.float32)
        try ensureAllFinite(r32, label: "irt-mlx responses")
        try ensureAllFinite(a32, label: "irt-mlx discriminations")
        try ensureAllFinite(b32, label: "irt-mlx difficulties")
        eval(r32, a32, b32)
        let rVals = r32.asArray(Float.self)
        let aVals = a32.asArray(Float.self)
        let bVals = b32.asArray(Float.self)
        var binaryResponses: [Int] = []
        binaryResponses.reserveCapacity(rVals.count)
        var items: [IRTItemParameters] = []
        items.reserveCapacity(aVals.count)
        for idx in rVals.indices {
            guard rVals[idx] == 0.0 || rVals[idx] == 1.0 else {
                throw .invalidRequestStructure(details: "irt-mlx: responses must be binary 0 or 1")
            }
            binaryResponses.append(Int(rVals[idx]))
            items.append(try IRTItemParameters(discrimination: Double(aVals[idx]), difficulty: Double(bVals[idx])))
        }
        return try IRTScalingLadderCore.fitAbility(
            responses: binaryResponses,
            items: items,
            priorMean: priorMean,
            priorPrecision: priorPrecision
        )
    }
}

public enum RouterELMMLX {
    public static func tokenEntropies(logits: MLXArray) throws(BasaltError) -> MLXArray {
        guard logits.ndim == 2 || logits.ndim == 3, logits.size > 0, logits.dim(-1) > 0 else {
            throw .invalidRequestStructure(details: "router-elm: logits must be non-empty with rank 2 or 3")
        }
        let l32 = logits.asType(.float32)
        try ensureAllFinite(l32, label: "router-elm logits")
        let logProbs = l32 - MLX.logSumExp(l32, axis: -1, keepDims: true)
        let probs = MLX.exp(logProbs)
        let safeTerm = MLX.where(probs .> Float(0), probs * logProbs, MLXArray(Float(0), dtype: .float32))
        let entropies = MLX.maximum(-MLX.sum(safeTerm, axis: -1), MLXArray(Float(0), dtype: .float32))
        try ensureAllFinite(entropies, label: "router-elm entropies")
        return entropies
    }

    public static func routeFromLogits(
        logits: MLXArray,
        optionCosts: [Double],
        optionGainScale: Double,
        budget: Double
    ) throws(BasaltError) -> (entropies: MLXArray, allocation: RouterELMAllocation) {
        guard !optionCosts.isEmpty, optionGainScale.isFinite, optionGainScale >= 0.0 else {
            throw .invalidRequestStructure(details: "router-elm: optionCosts must be non-empty and optionGainScale finite/non-negative")
        }
        for cost in optionCosts {
            guard cost.isFinite, cost >= 0.0 else {
                throw .invalidRequestStructure(details: "router-elm: option costs must be finite and non-negative")
            }
        }
        let entropies = try tokenEntropies(logits: logits)
        eval(entropies)
        let flatEntropies = entropies.asArray(Float.self)
        var inputs: [RouterELMTokenInput] = []
        inputs.reserveCapacity(flatEntropies.count)
        for tokenIdx in flatEntropies.indices {
            var options: [RouterELMTokenOption] = []
            options.reserveCapacity(optionCosts.count)
            let h = Double(flatEntropies[tokenIdx])
            for tierIdx in optionCosts.indices {
                let cost = optionCosts[tierIdx]
                let gain = h * optionGainScale * Foundation.log1p(cost)
                options.append(RouterELMTokenOption(tierIndex: tierIdx, computeCost: cost, expectedGain: gain))
            }
            inputs.append(RouterELMTokenInput(tokenIndex: tokenIdx, entropy: h, options: options))
        }
        let allocation = try RouterELMCore.allocatePerToken(tokens: inputs, budget: budget)
        return (entropies: entropies, allocation: allocation)
    }

    public static func routeTokens(
        model: any LanguageModel,
        inputIds: MLXArray,
        optionCosts: [Double],
        optionGainScale: Double,
        budget: Double
    ) throws(BasaltError) -> (entropies: MLXArray, allocation: RouterELMAllocation) {
        guard inputIds.ndim == 2, inputIds.dim(0) > 0, inputIds.dim(1) > 0 else {
            throw .invalidRequestStructure(details: "router-elm: inputIds must be non-empty rank-2 tensor")
        }
        let logits = model(inputIds, cache: nil)
        return try routeFromLogits(
            logits: logits,
            optionCosts: optionCosts,
            optionGainScale: optionGainScale,
            budget: budget
        )
    }
}

public enum PhysicalHarmBarrierMLX {
    public static func selectSafeTrajectory(
        scores: MLXArray,
        barrierValues: MLXArray,
        barrierLimit: Float,
        userInterrupt: Bool
    ) throws(BasaltError) -> TrajectorySelectionResult {
        if userInterrupt {
            return TrajectorySelectionResult(selectedIndex: nil, halted: true, reason: "user_interrupt")
        }
        guard barrierLimit.isFinite else {
            throw .invalidRequestStructure(details: "physical-harm-mlx: barrierLimit must be finite")
        }
        guard scores.ndim == 1, barrierValues.ndim == 1, scores.dim(0) == barrierValues.dim(0) else {
            throw .invalidRequestStructure(details: "physical-harm-mlx: scores and barrierValues must be 1D tensors of equal length")
        }
        guard scores.dim(0) > 0 else {
            return TrajectorySelectionResult(selectedIndex: nil, halted: true, reason: "zero_safe_trajectories")
        }
        let s32 = scores.asType(.float32)
        let b32 = barrierValues.asType(.float32)
        try ensureAllFinite(s32, label: "physical-harm-mlx scores")
        try ensureAllFinite(b32, label: "physical-harm-mlx barrierValues")
        let safeMask = b32 .<= barrierLimit
        let hasSafe = MLX.any(safeMask)
        eval(hasSafe)
        guard hasSafe.item(Bool.self) else {
            return TrajectorySelectionResult(selectedIndex: nil, halted: true, reason: "zero_safe_trajectories")
        }
        let masked = MLX.where(safeMask, s32, MLXArray(-Float.infinity, dtype: .float32))
        let best = MLX.argMax(masked, axis: -1).asType(.int32)
        eval(best)
        return TrajectorySelectionResult(
            selectedIndex: Int(best.item(Int32.self)),
            halted: false,
            reason: "selected_safe"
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
