import BasaltCore
import Foundation
import MLX
import MLXNN
import MLXOptimizers

public struct MoERoutingResult {
    public let expertIndices: MLXArray
    public let expertWeights: MLXArray
    public let auxLoss: MLXArray
    public let expertLoads: [Int]
    public let routerProbs: MLXArray

    public init(
        expertIndices: MLXArray,
        expertWeights: MLXArray,
        auxLoss: MLXArray,
        expertLoads: [Int],
        routerProbs: MLXArray
    ) {
        self.expertIndices = expertIndices
        self.expertWeights = expertWeights
        self.auxLoss = auxLoss
        self.expertLoads = expertLoads
        self.routerProbs = routerProbs
    }
}

public struct MoERouterStepReport: Sendable, Equatable {
    public let totalLoss: Float
    public let taskLoss: Float
    public let auxLoss: Float
    public let expertLoads: [Int]
    public let loadImbalanceRatio: Double
    public let scoreCorrectionBias: [Float]

    public init(
        totalLoss: Float,
        taskLoss: Float,
        auxLoss: Float,
        expertLoads: [Int],
        loadImbalanceRatio: Double,
        scoreCorrectionBias: [Float]
    ) {
        self.totalLoss = totalLoss
        self.taskLoss = taskLoss
        self.auxLoss = auxLoss
        self.expertLoads = expertLoads
        self.loadImbalanceRatio = loadImbalanceRatio
        self.scoreCorrectionBias = scoreCorrectionBias
    }
}

public final class TrainableMoERouter: Module {
    public let configuration: MoERouterTrainingConfiguration

    @ModuleInfo(key: "latent_proj") public var latentProj: Linear?
    @ModuleInfo(key: "gate") public var gate: Linear
    @ParameterInfo(key: "e_score_correction_bias") public var scoreCorrectionBias: MLXArray

    public init(configuration: MoERouterTrainingConfiguration) throws(BasaltError) {
        let validated = try configuration.validated()
        self.configuration = validated
        if let latentDim = validated.latentDim {
            self._latentProj.wrappedValue = Linear(validated.hiddenSize, latentDim, bias: false)
            self._gate.wrappedValue = Linear(latentDim, validated.numExperts, bias: false)
        } else {
            self._latentProj.wrappedValue = nil
            self._gate.wrappedValue = Linear(validated.hiddenSize, validated.numExperts, bias: false)
        }
        self._scoreCorrectionBias.wrappedValue = MLXArray.zeros([validated.numExperts], dtype: .float32)
        super.init()
        freeze(recursive: false, keys: ["e_score_correction_bias"])
    }
}

extension TrainableMoERouter {
    public func route(_ hiddenStates: MLXArray) throws(BasaltError) -> MoERoutingResult {
        let flat = try flattenHiddenStates(hiddenStates)
        let graph = routingGraph(flat)
        eval(graph.expertIndices, graph.expertWeights, graph.auxLoss, graph.routerProbs)
        let loads = try countExpertLoads(expertIndices: graph.expertIndices)
        return MoERoutingResult(
            expertIndices: graph.expertIndices,
            expertWeights: graph.expertWeights,
            auxLoss: graph.auxLoss,
            expertLoads: loads,
            routerProbs: graph.routerProbs
        )
    }

    @discardableResult
    public func applyLossFreeBiasUpdate(
        expertIndices: MLXArray,
        zeroCenter: Bool = false
    ) throws(BasaltError) -> [Float] {
        let loads = try countExpertLoads(expertIndices: expertIndices)
        eval(scoreCorrectionBias)
        let current = scoreCorrectionBias.asType(.float32).asArray(Float.self)
        let updated = try MoERouterTrainingCore.lossFreeBiasUpdate(
            currentBias: current,
            expertLoads: loads,
            updateRate: configuration.balancing.biasUpdateRate,
            zeroCenter: zeroCenter
        )
        let updatedArray = MLXArray(updated, [configuration.numExperts]).asType(.float32)
        update(parameters: ModuleParameters.unflattened(["e_score_correction_bias": updatedArray]))
        freeze(recursive: false, keys: ["e_score_correction_bias"])
        eval(scoreCorrectionBias)
        return updated
    }

    public static func routerTrainingStep(
        router: TrainableMoERouter,
        hiddenStates: MLXArray,
        targetWeights: MLXArray? = nil,
        optimizer: some Optimizer
    ) throws(BasaltError) -> MoERouterStepReport {
        try executeTrainingStep(
            router: router,
            hiddenStates: hiddenStates,
            targetWeights: targetWeights,
            optimizer: optimizer
        )
    }
}

extension TrainableMoERouter {
    struct RoutingGraphOutput {
        let expertIndices: MLXArray
        let expertWeights: MLXArray
        let auxLoss: MLXArray
        let routerProbs: MLXArray
    }

    func flattenHiddenStates(_ hiddenStates: MLXArray) throws(BasaltError) -> MLXArray {
        guard hiddenStates.ndim == 2 || hiddenStates.ndim == 3 else {
            throw BasaltError.invalidRequestStructure(
                details: "TrainableMoERouter expects 2D [N, H] or 3D [B, T, H] hiddenStates, got ndim=\(hiddenStates.ndim)"
            )
        }
        guard hiddenStates.dim(-1) == configuration.hiddenSize else {
            throw BasaltError.invalidRequestStructure(
                details: "hiddenStates last dim \(hiddenStates.dim(-1)) does not match hiddenSize \(configuration.hiddenSize)"
            )
        }
        let flat = hiddenStates.ndim == 2
            ? hiddenStates
            : hiddenStates.reshaped(-1, configuration.hiddenSize)
        guard flat.dim(0) > 0 else {
            throw BasaltError.invalidRequestStructure(details: "hiddenStates must contain at least one token")
        }
        return flat.dtype == .float32 ? flat : flat.asType(.float32)
    }

    func flattenTargetWeights(_ targetWeights: MLXArray, tokenCount: Int) throws(BasaltError) -> MLXArray {
        guard targetWeights.ndim == 2 || targetWeights.ndim == 3 else {
            throw BasaltError.invalidRequestStructure(
                details: "targetWeights must be 2D [N, E] or 3D [B, T, E], got ndim=\(targetWeights.ndim)"
            )
        }
        guard targetWeights.dim(-1) == configuration.numExperts else {
            throw BasaltError.invalidRequestStructure(
                details: "targetWeights last dim \(targetWeights.dim(-1)) does not match numExperts \(configuration.numExperts)"
            )
        }
        let flat = targetWeights.ndim == 2
            ? targetWeights
            : targetWeights.reshaped(-1, configuration.numExperts)
        guard flat.dim(0) == tokenCount else {
            throw BasaltError.invalidRequestStructure(
                details: "targetWeights token count \(flat.dim(0)) does not match hiddenStates token count \(tokenCount)"
            )
        }
        return flat.dtype == .float32 ? flat : flat.asType(.float32)
    }

    func routingGraph(_ flatHidden: MLXArray) -> RoutingGraphOutput {
        let tokenCount = flatHidden.dim(0)
        let numExperts = configuration.numExperts
        let topK = configuration.topK
        let routerInput = projectInput(flatHidden)
        let logits = gate(routerInput)
        let (scores, routerProbs) = computeScores(logits: logits)
        let choice = scores + stopGradient(scoreCorrectionBias)
        let indices = stopGradient(argSort(-choice, axis: -1)[0..., ..<topK]).asType(.int32)
        let weights = computeExpertWeights(scores: scores, indices: indices)
        let auxLoss = computeAuxLoss(
            indices: indices,
            routerProbs: routerProbs,
            tokenCount: tokenCount,
            numExperts: numExperts
        )
        return RoutingGraphOutput(
            expertIndices: indices,
            expertWeights: weights,
            auxLoss: auxLoss,
            routerProbs: routerProbs
        )
    }

    private func projectInput(_ flatHidden: MLXArray) -> MLXArray {
        guard let latentProj else { return flatHidden }
        let projected = latentProj(flatHidden)
        let normSq = (projected * projected).sum(axis: -1, keepDims: true)
        let norm = MLX.sqrt(MLX.maximum(normSq, MLXArray(Float(1e-12), dtype: .float32)))
        return projected / norm
    }

    private func computeScores(logits: MLXArray) -> (scores: MLXArray, routerProbs: MLXArray) {
        switch configuration.scoring {
        case .softmax:
            let probs = MLX.softmax(logits, axis: -1)
            return (probs, probs)
        case .sigmoidNormalized:
            let raw = MLX.sigmoid(logits)
            let denom = raw.sum(axis: -1, keepDims: true) + MLXArray(Float(1e-12), dtype: .float32)
            return (raw, raw / denom)
        }
    }

    private func computeExpertWeights(scores: MLXArray, indices: MLXArray) -> MLXArray {
        var selected = takeAlong(scores, indices, axis: -1)
        if configuration.topK > 1 {
            let denom = selected.sum(axis: -1, keepDims: true) + MLXArray(Float(1e-6), dtype: .float32)
            selected = selected / denom
        }
        if configuration.routeScale != 1.0 {
            selected = selected * MLXArray(configuration.routeScale, dtype: .float32)
        }
        return selected
    }
}

extension TrainableMoERouter {
    private func computeAuxLoss(
        indices: MLXArray,
        routerProbs: MLXArray,
        tokenCount: Int,
        numExperts: Int
    ) -> MLXArray {
        let expertIds = MLXArray.arange(numExperts, dtype: .int32).reshaped(1, 1, numExperts)
        let oneHot = stopGradient((indices.expandedDimensions(axis: -1) .== expertIds).asType(.float32))
        let counts = oneHot.sum(axes: [0, 1])
        let totalAssignments = Float(tokenCount * configuration.topK)
        let fractions = counts / MLXArray(totalAssignments, dtype: .float32)
        let meanProbs = routerProbs.mean(axis: 0)
        return MLXArray(Float(numExperts), dtype: .float32) * (fractions * meanProbs).sum()
    }

    private func countExpertLoads(expertIndices: MLXArray) throws(BasaltError) -> [Int] {
        guard expertIndices.size > 0 else {
            throw BasaltError.invalidRequestStructure(details: "expertIndices must not be empty")
        }
        eval(expertIndices)
        let flat = expertIndices.asType(.int32).reshaped(-1).asArray(Int32.self)
        var loads = [Int](repeating: 0, count: configuration.numExperts)
        for raw in flat {
            let idx = Int(raw)
            guard idx >= 0, idx < configuration.numExperts else {
                throw BasaltError.invalidRequestStructure(
                    details: "expert index \(idx) out of bounds for numExperts \(configuration.numExperts)"
                )
            }
            loads[idx] += 1
        }
        return loads
    }

    static func executeTrainingStep(
        router: TrainableMoERouter,
        hiddenStates: MLXArray,
        targetWeights: MLXArray?,
        optimizer: some Optimizer
    ) throws(BasaltError) -> MoERouterStepReport {
        let flatHidden = try router.flattenHiddenStates(hiddenStates)
        let flatTargets: MLXArray? = if let targetWeights {
            try router.flattenTargetWeights(targetWeights, tokenCount: flatHidden.dim(0))
        } else {
            nil
        }
        let alpha = router.configuration.balancing.auxiliaryLossAlpha
        let biasRate = router.configuration.balancing.biasUpdateRate

        if let flatTargets {
            eval(router, flatHidden, flatTargets)
        } else {
            eval(router, flatHidden)
        }

        let preRoute = try router.route(flatHidden)
        let auxLossScalar = preRoute.auxLoss.item(Float.self)
        let taskLossScalar = evaluateTaskLoss(routerProbs: preRoute.routerProbs, targets: flatTargets)
        guard auxLossScalar.isFinite, taskLossScalar.isFinite else {
            throw BasaltError.nonFiniteLogits
        }

        let totalLossScalar: Float
        if flatTargets != nil || alpha > 0 {
            totalLossScalar = try applyGradientUpdate(
                router: router,
                flatHidden: flatHidden,
                flatTargets: flatTargets,
                alpha: alpha,
                optimizer: optimizer
            )
        } else {
            totalLossScalar = taskLossScalar + alpha * auxLossScalar
        }

        let updatedBias: [Float]
        if biasRate > 0 {
            updatedBias = try router.applyLossFreeBiasUpdate(expertIndices: preRoute.expertIndices)
        } else {
            eval(router.scoreCorrectionBias)
            updatedBias = router.scoreCorrectionBias.asType(.float32).asArray(Float.self)
        }

        return MoERouterStepReport(
            totalLoss: totalLossScalar,
            taskLoss: taskLossScalar,
            auxLoss: auxLossScalar,
            expertLoads: preRoute.expertLoads,
            loadImbalanceRatio: MoERouterTrainingCore.loadImbalanceRatio(expertLoads: preRoute.expertLoads),
            scoreCorrectionBias: updatedBias
        )
    }

    private static func evaluateTaskLoss(routerProbs: MLXArray, targets: MLXArray?) -> Float {
        guard let targets else { return 0 }
        let taskTensor = MLX.square(routerProbs - targets).mean()
        eval(taskTensor)
        return taskTensor.item(Float.self)
    }

    private static func applyGradientUpdate(
        router: TrainableMoERouter,
        flatHidden: MLXArray,
        flatTargets: MLXArray?,
        alpha: Float,
        optimizer: some Optimizer
    ) throws(BasaltError) -> Float {
        let stepFn = valueAndGrad(model: router) { (model: TrainableMoERouter, arrays: [MLXArray]) -> [MLXArray] in
            let graph = model.routingGraph(arrays[0])
            let task = arrays.count > 1
                ? MLX.square(graph.routerProbs - arrays[1]).mean()
                : MLXArray(Float(0), dtype: .float32)
            let total = alpha > 0
                ? task + MLXArray(alpha, dtype: .float32) * graph.auxLoss
                : task
            return [total]
        }
        let inputs = flatTargets.map { [flatHidden, $0] } ?? [flatHidden]
        let (values, grads) = stepFn(router, inputs)
        eval(values, grads)
        let scalar = values[0].item(Float.self)
        guard scalar.isFinite else {
            throw BasaltError.nonFiniteLogits
        }
        optimizer.update(model: router, gradients: grads)
        eval(router, optimizer)
        return scalar
    }
}

public func routerTrainingStep(
    router: TrainableMoERouter,
    hiddenStates: MLXArray,
    targetWeights: MLXArray? = nil,
    optimizer: some Optimizer
) throws(BasaltError) -> MoERouterStepReport {
    try TrainableMoERouter.executeTrainingStep(
        router: router,
        hiddenStates: hiddenStates,
        targetWeights: targetWeights,
        optimizer: optimizer
    )
}
