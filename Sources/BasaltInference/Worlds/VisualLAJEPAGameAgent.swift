import BasaltCore
import Foundation
import MLX
import MLXNN

public enum LAJEPAActionMode: String, Sendable, Codable, Equatable, CaseIterable {
    case continuous
    case discrete
}

public struct VisualLAJEPAConfig: Sendable, Codable, Equatable {
    public var visionConfig: VisionJEPAConfiguration = VisionJEPAConfiguration()
    public var latentDim: Int = 64
    public var actionDim: Int = 8
    public var textDim: Int = 64
    public var hiddenDim: Int = 128
    public var actionMode: LAJEPAActionMode = .continuous
    public var discreteTemperature: Float = 1.0

    public init(_ configure: (inout Self) -> Void = { _ in }) { configure(&self) }

    public func validated() throws(BasaltError) -> Self {
        _ = try visionConfig.validated()
        guard latentDim > 0, actionDim > 0, textDim > 0, hiddenDim > 0 else {
            throw .modelConfigurationInvalid(path: "VisualLAJEPAConfig", reason: "latentDim, actionDim, textDim, and hiddenDim must be positive")
        }
        let (tripleLatent, overflow) = latentDim.multipliedReportingOverflow(by: 3)
        guard !overflow,
              LAJEPATensorValidation.fitsFloatMatrix(tripleLatent, hiddenDim),
              LAJEPATensorValidation.fitsFloatMatrix(Swift.max(visionConfig.embedDim, hiddenDim), latentDim),
              LAJEPATensorValidation.fitsFloatMatrix(Swift.max(actionDim, textDim), hiddenDim) else {
            throw .modelConfigurationInvalid(path: "VisualLAJEPAConfig", reason: "projection dimensions exceed tensor limits")
        }
        guard discreteTemperature.isFinite, discreteTemperature > 0.0 else {
            throw .modelConfigurationInvalid(path: "VisualLAJEPAConfig", reason: "discreteTemperature must be finite and positive")
        }
        return self
    }
}

public struct LAJEPALossOutput {
    public let total: MLXArray
    public let predictionL2: MLXArray
    public let predictionCosine: MLXArray
    public let variance: MLXArray
    public let covariance: MLXArray

    public init(total: MLXArray, predictionL2: MLXArray, predictionCosine: MLXArray, variance: MLXArray, covariance: MLXArray) {
        self.total = total
        self.predictionL2 = predictionL2
        self.predictionCosine = predictionCosine
        self.variance = variance
        self.covariance = covariance
    }
}

public struct LAJEPAObjective: Sendable, Codable, Equatable {
    public var l2Weight: Float = 1.0
    public var cosineWeight: Float = 1.0
    public var varianceWeight: Float = 25.0
    public var covarianceWeight: Float = 1.0
    public var varianceFloorGamma: Float = 1.0
    public var varianceEps: Float = 1e-4
    public var normEps: Float = 1e-6

    public init(_ configure: (inout Self) -> Void = { _ in }) { configure(&self) }

    public func validated() throws(BasaltError) -> Self {
        for weight in [l2Weight, cosineWeight, varianceWeight, covarianceWeight] {
            guard weight.isFinite, weight >= 0.0 else {
                throw .invalidRequestStructure(details: "lajepa: objective weights must be finite and non-negative")
            }
        }
        guard varianceFloorGamma.isFinite, varianceFloorGamma > 0.0,
              varianceEps.isFinite, varianceEps > 0.0,
              normEps.isFinite, normEps > 0.0 else {
            throw .invalidRequestStructure(details: "lajepa: gamma, varianceEps, and normEps must be finite and positive")
        }
        return self
    }

    public func compute(predicted: MLXArray, target: MLXArray, stopTargetGradient: Bool = true) throws(BasaltError) -> LAJEPALossOutput {
        let cfg = try validated()
        try LAJEPATensorValidation.validateBatchMatrix(predicted, minRows: 2, label: "predicted")
        try LAJEPATensorValidation.validateRealFloat(target, label: "target")
        guard target.ndim == 2, predicted.shape == target.shape else {
            throw .invalidRequestStructure(details: "lajepa: predicted \(predicted.shape) and target \(target.shape) must match 2D [B, D]")
        }
        let predFP32 = predicted.asType(.float32)
        let rawTarget = target.asType(.float32)
        let targetFP32 = stopTargetGradient ? MLX.stopGradient(rawTarget) : rawTarget
        let diff = predFP32 - targetFP32
        let l2 = MLX.mean(diff * diff)
        let cos = MLX.mean(Self.cosineDistance(predFP32, targetFP32, eps: cfg.normEps))
        let varTerm = cfg.computeVariancePenalty(predFP32)
        let covTerm = cfg.computeCovariancePenalty(predFP32)
        let total = MLXArray(cfg.l2Weight) * l2 + MLXArray(cfg.cosineWeight) * cos
            + MLXArray(cfg.varianceWeight) * varTerm + MLXArray(cfg.covarianceWeight) * covTerm
        return LAJEPALossOutput(total: total, predictionL2: l2, predictionCosine: cos, variance: varTerm, covariance: covTerm)
    }

    public func variancePenalty(_ latents: MLXArray) throws(BasaltError) -> MLXArray {
        let cfg = try validated()
        try LAJEPATensorValidation.validateBatchMatrix(latents, minRows: 2, label: "latents")
        return cfg.computeVariancePenalty(latents.asType(.float32))
    }

    public func covariancePenalty(_ latents: MLXArray) throws(BasaltError) -> MLXArray {
        let cfg = try validated()
        try LAJEPATensorValidation.validateBatchMatrix(latents, minRows: 2, label: "latents")
        return cfg.computeCovariancePenalty(latents.asType(.float32))
    }

    public static func cosineDistance(_ lhs: MLXArray, _ rhs: MLXArray, eps: Float = 1e-6) -> MLXArray {
        let a = lhs.asType(.float32)
        let b = rhs.asType(.float32)
        let floorSq = MLXArray(eps * eps)
        let normA = MLX.sqrt(MLX.maximum(MLX.sum(a * a, axis: -1, keepDims: true), floorSq))
        let normB = MLX.sqrt(MLX.maximum(MLX.sum(b * b, axis: -1, keepDims: true), floorSq))
        let sim = MLX.sum((a / normA) * (b / normB), axis: -1)
        let bounded = MLX.clip(sim, min: Float(-1), max: Float(1))
        return MLX.where(MLX.isFinite(sim), MLXArray(Float(1)) - bounded, sim)
    }

    private func computeVariancePenalty(_ z: MLXArray) -> MLXArray {
        let centered = z - MLX.mean(z, axis: 0, keepDims: true)
        let variance = MLX.sum(centered * centered, axis: 0) / MLXArray(Float(z.dim(0) - 1))
        let std = MLX.sqrt(variance + MLXArray(varianceEps))
        return MLX.mean(MLX.maximum(MLXArray(Float(0)), MLXArray(varianceFloorGamma) - std))
    }

    private func computeCovariancePenalty(_ z: MLXArray) -> MLXArray {
        let dim = z.dim(1)
        guard dim >= 2 else { return MLXArray(Float(0)) }
        let centered = z - MLX.mean(z, axis: 0, keepDims: true)
        let cov = MLX.matmul(centered.transposed(1, 0), centered) / MLXArray(Float(z.dim(0) - 1))
        let offDiag = cov * (MLXArray(Float(1)) - MLXArray.eye(dim, dtype: .float32))
        return MLX.sum(offDiag * offDiag) / MLXArray(Float(dim))
    }
}

public final class LAJEPAInverseDynamics: Module {
    public let latentDim: Int
    public let actionDim: Int
    public let hiddenDim: Int
    public let actionMode: LAJEPAActionMode
    public let temperature: Float

    @ModuleInfo(key: "fc1") public var fc1: Linear
    @ModuleInfo(key: "norm") public var norm: LayerNorm
    @ModuleInfo(key: "fc2") public var fc2: Linear

    public init(
        latentDim: Int,
        actionDim: Int,
        hiddenDim: Int,
        actionMode: LAJEPAActionMode = .continuous,
        temperature: Float = 1.0
    ) throws(BasaltError) {
        let (tripleLatent, overflow) = latentDim.multipliedReportingOverflow(by: 3)
        guard latentDim > 0, actionDim > 0, hiddenDim > 0, !overflow,
              LAJEPATensorValidation.fitsFloatMatrix(tripleLatent, hiddenDim),
              LAJEPATensorValidation.fitsFloatMatrix(hiddenDim, actionDim) else {
            throw .modelConfigurationInvalid(path: "LAJEPAInverseDynamics", reason: "dimensions must be positive and fit tensor bounds")
        }
        guard temperature.isFinite, temperature > 0.0 else {
            throw .modelConfigurationInvalid(path: "LAJEPAInverseDynamics", reason: "temperature must be finite and positive")
        }
        self.latentDim = latentDim
        self.actionDim = actionDim
        self.hiddenDim = hiddenDim
        self.actionMode = actionMode
        self.temperature = temperature
        self._fc1.wrappedValue = Linear(tripleLatent, hiddenDim)
        self._norm.wrappedValue = LayerNorm(dimensions: hiddenDim, eps: 1e-5)
        self._fc2.wrappedValue = Linear(hiddenDim, actionDim)
        super.init()
    }
}

extension LAJEPAInverseDynamics {
    public func actionLogits(currentLatent: MLXArray, nextLatent: MLXArray) throws(BasaltError) -> MLXArray {
        try LAJEPATensorValidation.validateMatrix(currentLatent, expectedCols: latentDim, expectedRows: nil, label: "currentLatent")
        try LAJEPATensorValidation.validateMatrix(nextLatent, expectedCols: latentDim, expectedRows: currentLatent.dim(0), label: "nextLatent")
        let zCurr = currentLatent.asType(.float32)
        let zNext = nextLatent.asType(.float32)
        let features = MLX.concatenated([zCurr, zNext, zNext - zCurr], axis: -1)
        return fc2(MLXNN.gelu(norm(fc1(features))))
    }

    public func callAsFunction(currentLatent: MLXArray, nextLatent: MLXArray) throws(BasaltError) -> MLXArray {
        let logits = try actionLogits(currentLatent: currentLatent, nextLatent: nextLatent)
        switch actionMode {
        case .continuous:
            return MLX.tanh(logits)
        case .discrete:
            let scaled = logits / MLXArray(temperature)
            let probs = MLX.softmax(scaled, axis: -1, precise: true)
            let chosen = scaled.argMax(axis: -1, keepDims: true).asType(.int32)
            let bins = MLXArray((0 ..< actionDim).map(Int32.init)).reshaped(1, actionDim)
            let hard = (chosen .== bins).asType(.float32)
            return MLX.stopGradient(hard - probs) + probs
        }
    }
}

public final class LAJEPAWorldPredictor: Module {
    public let latentDim: Int
    public let actionDim: Int
    public let textDim: Int
    public let hiddenDim: Int

    @ModuleInfo(key: "state_proj") public var stateProj: Linear
    @ModuleInfo(key: "action_proj") public var actionProj: Linear
    @ModuleInfo(key: "text_proj") public var textProj: Linear
    @ModuleInfo(key: "norm") public var norm: LayerNorm
    @ModuleInfo(key: "delta_proj") public var deltaProj: Linear

    public init(latentDim: Int, actionDim: Int, textDim: Int, hiddenDim: Int) throws(BasaltError) {
        guard latentDim > 0, actionDim > 0, textDim > 0, hiddenDim > 0,
              LAJEPATensorValidation.fitsFloatMatrix(Swift.max(latentDim, Swift.max(actionDim, textDim)), hiddenDim),
              LAJEPATensorValidation.fitsFloatMatrix(hiddenDim, latentDim) else {
            throw .modelConfigurationInvalid(path: "LAJEPAWorldPredictor", reason: "dimensions must be positive and fit tensor bounds")
        }
        self.latentDim = latentDim
        self.actionDim = actionDim
        self.textDim = textDim
        self.hiddenDim = hiddenDim
        self._stateProj.wrappedValue = Linear(latentDim, hiddenDim)
        self._actionProj.wrappedValue = Linear(actionDim, hiddenDim)
        self._textProj.wrappedValue = Linear(textDim, hiddenDim)
        self._norm.wrappedValue = LayerNorm(dimensions: hiddenDim, eps: 1e-5)
        self._deltaProj.wrappedValue = Linear(hiddenDim, latentDim)
        super.init()
    }
}

extension LAJEPAWorldPredictor {
    public func callAsFunction(stateLatent: MLXArray, action: MLXArray, textGoal: MLXArray? = nil) throws(BasaltError) -> MLXArray {
        try LAJEPATensorValidation.validateMatrix(stateLatent, expectedCols: latentDim, expectedRows: nil, label: "stateLatent")
        let batch = stateLatent.dim(0)
        try LAJEPATensorValidation.validateMatrix(action, expectedCols: actionDim, expectedRows: batch, label: "action")
        let z = stateLatent.asType(.float32)
        var fused = stateProj(z) + actionProj(action.asType(.float32))
        if let textGoal {
            fused = fused + textProj(try LAJEPATensorValidation.normalizeTextGoal(textGoal, textDim: textDim, batch: batch))
        }
        return z + deltaProj(MLXNN.gelu(norm(fused)))
    }

    public func rollout(initialLatent: MLXArray, actionSequence: MLXArray, textGoal: MLXArray? = nil) throws(BasaltError) -> MLXArray {
        try LAJEPATensorValidation.validateMatrix(initialLatent, expectedCols: latentDim, expectedRows: nil, label: "initialLatent")
        try LAJEPATensorValidation.validateRealFloat(actionSequence, label: "actionSequence")
        let batch = initialLatent.dim(0)
        guard actionSequence.ndim == 3, actionSequence.dim(0) == batch, actionSequence.dim(1) > 0, actionSequence.dim(2) == actionDim else {
            throw .invalidRequestStructure(details: "lajepa: actionSequence must have shape [\(batch), H, \(actionDim)] with H >= 1")
        }
        let goal = try textGoal.map { goal throws(BasaltError) in
            try LAJEPATensorValidation.normalizeTextGoal(goal, textDim: textDim, batch: batch)
        }
        var current = initialLatent.asType(.float32)
        let seqFP32 = actionSequence.asType(.float32)
        for step in 0 ..< seqFP32.dim(1) {
            current = try callAsFunction(stateLatent: current, action: seqFP32[0..., step, 0...], textGoal: goal)
        }
        return current
    }
}

public struct LAJEPAPlanResult {
    public let firstAction: MLXArray
    public let actionSequence: MLXArray
    public let bestCandidateIndex: Int
    public let energy: Float
    public let iterationsExecuted: Int

    public init(firstAction: MLXArray, actionSequence: MLXArray, bestCandidateIndex: Int, energy: Float, iterationsExecuted: Int) {
        self.firstAction = firstAction
        self.actionSequence = actionSequence
        self.bestCandidateIndex = bestCandidateIndex
        self.energy = energy
        self.iterationsExecuted = iterationsExecuted
    }
}

public struct LAJEPAMPCPlanner: Sendable, Codable, Equatable {
    public var horizon: Int = 4
    public var populationSize: Int = 32
    public var eliteCount: Int = 6
    public var iterations: Int = 4
    public var initialStd: Float = 0.5
    public var minStd: Float = 0.05
    public var actionBound: Float = 1.0
    public var actionMode: LAJEPAActionMode = .continuous
    public var cosineEnergyWeight: Float = 0.25

    public init(_ configure: (inout Self) -> Void = { _ in }) { configure(&self) }

    public func validated() throws(BasaltError) -> Self {
        guard horizon >= 1, populationSize >= 2, eliteCount >= 1, eliteCount <= populationSize, iterations >= 1,
              LAJEPATensorValidation.fitsFloatMatrix(populationSize, horizon) else {
            throw .invalidRequestStructure(details: "lajepa: planner requires valid horizon/population/elite/iterations within tensor bounds")
        }
        guard initialStd.isFinite, initialStd > 0.0, minStd.isFinite, minStd > 0.0, minStd <= initialStd,
              actionBound.isFinite, actionBound > 0.0, cosineEnergyWeight.isFinite, cosineEnergyWeight >= 0.0 else {
            throw .invalidRequestStructure(details: "lajepa: planner stds/actionBound must be finite positive with minStd <= initialStd, cosineEnergyWeight >= 0")
        }
        return self
    }

    public func energy(predicted: MLXArray, goal: MLXArray) throws(BasaltError) -> MLXArray {
        let cfg = try validated()
        try LAJEPATensorValidation.validateBatchMatrix(predicted, minRows: 1, label: "predicted")
        let goalRow = try LAJEPATensorValidation.normalizeSingleRow(goal, expectedCols: predicted.dim(1), label: "goal")
        let predFP32 = predicted.asType(.float32)
        let diff = predFP32 - goalRow
        let l2 = MLX.mean(diff * diff, axis: -1)
        guard cfg.cosineEnergyWeight > 0.0 else { return l2 }
        return l2 + MLXArray(cfg.cosineEnergyWeight) * LAJEPAObjective.cosineDistance(predFP32, goalRow)
    }

    public func planFromCandidates(
        predictor: LAJEPAWorldPredictor,
        initialLatent: MLXArray,
        goalLatent: MLXArray,
        candidateSequences: MLXArray,
        textGoal: MLXArray? = nil
    ) throws(BasaltError) -> LAJEPAPlanResult {
        _ = try validated()
        let (initial, goal, goalText) = try preparePlanningInputs(predictor: predictor, initialLatent: initialLatent, goalLatent: goalLatent, textGoal: textGoal)
        let sequences = try normalizeCandidateSequences(candidateSequences, actionDim: predictor.actionDim)
        try LAJEPATensorValidation.assertFinite(sequences)
        let broadcastInitial = MLX.broadcast(initial, to: [sequences.dim(0), predictor.latentDim])
        let terminal = try predictor.rollout(initialLatent: broadcastInitial, actionSequence: sequences, textGoal: goalText)
        let energies = try energy(predicted: terminal, goal: goal)
        MLX.eval(terminal, energies)
        try LAJEPATensorValidation.assertFinite(terminal)
        let energyValues = energies.asArray(Float.self)
        let bestIndex = try Self.rankEnergies(energyValues)[0]
        let bestSeq = sequences[bestIndex]
        return LAJEPAPlanResult(
            firstAction: bestSeq[0 ..< 1, 0...], actionSequence: bestSeq,
            bestCandidateIndex: bestIndex, energy: energyValues[bestIndex], iterationsExecuted: 1
        )
    }

    public func plan(
        predictor: LAJEPAWorldPredictor,
        initialLatent: MLXArray,
        goalLatent: MLXArray,
        textGoal: MLXArray? = nil,
        seed: UInt64 = 42
    ) throws(BasaltError) -> LAJEPAPlanResult {
        let cfg = try validated()
        guard LAJEPATensorValidation.fitsFloatMatrix(cfg.populationSize * cfg.horizon, predictor.actionDim), LAJEPATensorValidation.fitsFloatMatrix(cfg.populationSize, predictor.latentDim) else { throw .invalidRequestStructure(details: "lajepa: planner rollout dimensions exceed tensor bounds") }
        let (initial, goal, goalText) = try cfg.preparePlanningInputs(predictor: predictor, initialLatent: initialLatent, goalLatent: goalLatent, textGoal: textGoal)
        return try cfg.runCEMLoop(predictor: predictor, initial: initial, goal: goal, textGoal: goalText, seed: seed)
    }
}

extension LAJEPAMPCPlanner {
    private func preparePlanningInputs(
        predictor: LAJEPAWorldPredictor,
        initialLatent: MLXArray,
        goalLatent: MLXArray,
        textGoal: MLXArray?
    ) throws(BasaltError) -> (initial: MLXArray, goal: MLXArray, textGoal: MLXArray?) {
        let initial = try LAJEPATensorValidation.normalizeSingleRow(initialLatent, expectedCols: predictor.latentDim, label: "initialLatent")
        let goal = try LAJEPATensorValidation.normalizeSingleRow(goalLatent, expectedCols: predictor.latentDim, label: "goalLatent")
        let goalText = try textGoal.map { goal throws(BasaltError) in
            try LAJEPATensorValidation.normalizeSingleRow(goal, expectedCols: predictor.textDim, label: "textGoal")
        }
        try LAJEPATensorValidation.assertFinite(initial)
        try LAJEPATensorValidation.assertFinite(goal)
        if let goalText { try LAJEPATensorValidation.assertFinite(goalText) }
        return (initial, goal, goalText)
    }

    private func runCEMLoop(
        predictor: LAJEPAWorldPredictor,
        initial: MLXArray,
        goal: MLXArray,
        textGoal: MLXArray?,
        seed: UInt64
    ) throws(BasaltError) -> LAJEPAPlanResult {
        let actionDim = predictor.actionDim
        let broadcastInitial = MLX.broadcast(initial, to: [populationSize, predictor.latentDim])
        var mean = MLXArray.zeros([horizon, actionDim], dtype: .float32)
        var std = MLXArray.ones([horizon, actionDim], dtype: .float32) * MLXArray(initialStd)
        var bestSeq = projectActions(mean)
        var bestEnergy = Float.infinity
        var bestIndex = 0
        for iter in 0 ..< iterations {
            let key = MLXRandom.key(seed &+ UInt64(iter) &* 0x9E37_79B9_7F4A_7C15)
            let noise = MLXRandom.normal([populationSize - 1, horizon, actionDim], dtype: .float32, key: key)
            let meanRow = mean.expandedDimensions(axis: 0)
            let rawCandidates = MLX.concatenated([meanRow, meanRow + noise * std.expandedDimensions(axis: 0)], axis: 0)
            let actionCandidates = projectActions(rawCandidates)
            let terminal = try predictor.rollout(initialLatent: broadcastInitial, actionSequence: actionCandidates, textGoal: textGoal)
            let energyTensor = try energy(predicted: terminal, goal: goal)
            MLX.eval(rawCandidates, actionCandidates, terminal, energyTensor)
            try LAJEPATensorValidation.assertFinite(terminal)
            let energyValues = energyTensor.asArray(Float.self)
            let ranked = try Self.rankEnergies(energyValues)
            if energyValues[ranked[0]] < bestEnergy {
                bestEnergy = energyValues[ranked[0]]
                bestIndex = ranked[0]
                bestSeq = actionCandidates[bestIndex]
            }
            let eliteSource = actionMode == .discrete ? rawCandidates : actionCandidates
            let elites = eliteSource.take(MLXArray(ranked.prefix(eliteCount).map(Int32.init)), axis: 0)
            mean = MLX.mean(elites, axis: 0)
            let centered = elites - mean.expandedDimensions(axis: 0)
            std = MLX.maximum(MLX.sqrt(MLX.mean(centered * centered, axis: 0) + MLXArray(Float(1e-6))), MLXArray(minStd))
            MLX.eval(mean, std)
        }
        return LAJEPAPlanResult(
            firstAction: bestSeq[0 ..< 1, 0...], actionSequence: bestSeq,
            bestCandidateIndex: bestIndex, energy: bestEnergy, iterationsExecuted: iterations
        )
    }

    private func projectActions(_ raw: MLXArray) -> MLXArray {
        switch actionMode {
        case .continuous: MLX.clip(raw, min: -actionBound, max: actionBound)
        case .discrete: MLX.softmax(raw, axis: -1, precise: true)
        }
    }

    private func normalizeCandidateSequences(_ tensor: MLXArray, actionDim: Int) throws(BasaltError) -> MLXArray {
        try LAJEPATensorValidation.validateRealFloat(tensor, label: "candidateSequences")
        if tensor.ndim == 2 {
            guard tensor.dim(0) > 0, tensor.dim(1) == actionDim else {
                throw .invalidRequestStructure(details: "lajepa: 2D candidateSequences must have shape [K, \(actionDim)], got \(tensor.shape)")
            }
            return tensor.asType(.float32).expandedDimensions(axis: 1)
        }
        guard tensor.ndim == 3, tensor.dim(0) > 0, tensor.dim(1) > 0, tensor.dim(2) == actionDim else {
            throw .invalidRequestStructure(details: "lajepa: 3D candidateSequences must have shape [K, H, \(actionDim)], got \(tensor.shape)")
        }
        return tensor.asType(.float32)
    }

    public static func rankEnergies(_ energies: [Float]) throws(BasaltError) -> [Int] {
        guard !energies.isEmpty else {
            throw .invalidRequestStructure(details: "lajepa: energies must contain at least 1 candidate")
        }
        for value in energies where !value.isFinite { throw .nonFiniteLogits }
        return (0 ..< energies.count).sorted { lhs, rhs in
            let leftEnergy = energies[lhs]
            let rightEnergy = energies[rhs]
            if leftEnergy != rightEnergy { return leftEnergy < rightEnergy }
            return lhs < rhs
        }
    }
}

public final class VisualLAJEPAGameAgent: Module {
    public let config: VisualLAJEPAConfig

    @ModuleInfo(key: "vision_encoder") public var visionEncoder: VisionJEPAEncoder
    @ModuleInfo(key: "visual_proj") public var visualProj: Linear
    @ModuleInfo(key: "inverse_dynamics") public var inverseDynamics: LAJEPAInverseDynamics
    @ModuleInfo(key: "world_predictor") public var worldPredictor: LAJEPAWorldPredictor

    public init(config: VisualLAJEPAConfig) throws(BasaltError) {
        let validated = try config.validated()
        self.config = validated
        self._visionEncoder.wrappedValue = try VisionJEPAEncoder(config: validated.visionConfig)
        self._visualProj.wrappedValue = Linear(validated.visionConfig.embedDim, validated.latentDim)
        self._inverseDynamics.wrappedValue = try LAJEPAInverseDynamics(
            latentDim: validated.latentDim, actionDim: validated.actionDim, hiddenDim: validated.hiddenDim,
            actionMode: validated.actionMode, temperature: validated.discreteTemperature
        )
        self._worldPredictor.wrappedValue = try LAJEPAWorldPredictor(
            latentDim: validated.latentDim, actionDim: validated.actionDim, textDim: validated.textDim, hiddenDim: validated.hiddenDim
        )
        super.init(); MLX.eval(self)
    }
}

extension VisualLAJEPAGameAgent {
    public func encodeFrame(_ frames: MLXArray) throws(BasaltError) -> MLXArray {
        try LAJEPATensorValidation.validateRealFloat(frames, label: "frames")
        let patchLatents = try visionEncoder(frames)
        return visualProj(patchLatents.mean(axis: 1).asType(.float32))
    }

    public func inferLatentAction(currentFrames: MLXArray, nextFrames: MLXArray) throws(BasaltError) -> MLXArray {
        let zCurr = try encodeFrame(currentFrames)
        let zNext = try encodeFrame(nextFrames)
        return try inverseDynamics(currentLatent: zCurr, nextLatent: zNext)
    }

    public func predictNextFrameLatent(currentFrames: MLXArray, action: MLXArray, textGoal: MLXArray? = nil) throws(BasaltError) -> MLXArray {
        let zCurr = try encodeFrame(currentFrames)
        return try worldPredictor(stateLatent: zCurr, action: action, textGoal: textGoal)
    }

    public func computeStepLoss(
        currentFrames: MLXArray,
        nextFrames: MLXArray,
        textGoal: MLXArray? = nil,
        objective: LAJEPAObjective = LAJEPAObjective()
    ) throws(BasaltError) -> LAJEPALossOutput {
        let zCurr = try encodeFrame(currentFrames)
        let zNext = try encodeFrame(nextFrames)
        let action = try inverseDynamics(currentLatent: zCurr, nextLatent: zNext)
        let zPred = try worldPredictor(stateLatent: zCurr, action: action, textGoal: textGoal)
        return try objective.compute(predicted: zPred, target: zNext, stopTargetGradient: true)
    }

    public func planAction(
        currentFrame: MLXArray,
        goalFrame: MLXArray,
        textGoal: MLXArray? = nil,
        planner: LAJEPAMPCPlanner = LAJEPAMPCPlanner(),
        seed: UInt64 = 42
    ) throws(BasaltError) -> LAJEPAPlanResult {
        try LAJEPATensorValidation.validateRealFloat(currentFrame, label: "currentFrame")
        try LAJEPATensorValidation.validateRealFloat(goalFrame, label: "goalFrame")
        guard currentFrame.ndim >= 4, currentFrame.dim(0) == 1, goalFrame.ndim >= 4, goalFrame.dim(0) == 1 else {
            throw .invalidRequestStructure(details: "lajepa: planAction expects single-frame batches (B == 1)")
        }
        try LAJEPATensorValidation.assertFinite(currentFrame)
        try LAJEPATensorValidation.assertFinite(goalFrame)
        let zCurr = try encodeFrame(currentFrame)
        let zGoal = try encodeFrame(goalFrame)
        return try planner.plan(predictor: worldPredictor, initialLatent: zCurr, goalLatent: zGoal, textGoal: textGoal, seed: seed)
    }
}

private enum LAJEPATensorValidation {
    static func fitsFloatMatrix(_ rows: Int, _ columns: Int) -> Bool {
        let axis = 1 ... Int(Int32.max)
        return axis.contains(rows) && axis.contains(columns) && rows <= Int.max / MemoryLayout<Float>.stride / columns
    }

    static func validateRealFloat(_ tensor: MLXArray, label: String) throws(BasaltError) {
        switch tensor.dtype {
        case .float16, .bfloat16, .float32: return
        default:
            throw .invalidRequestStructure(details: "lajepa: \(label) dtype must be float16, bfloat16, or float32, got \(tensor.dtype)")
        }
    }

    static func validateBatchMatrix(_ tensor: MLXArray, minRows: Int, label: String) throws(BasaltError) {
        try validateRealFloat(tensor, label: label)
        guard tensor.ndim == 2, tensor.dim(0) >= minRows, tensor.dim(1) >= 1 else {
            throw .invalidRequestStructure(details: "lajepa: \(label) must be 2D [N, D] with N >= \(minRows) and D >= 1, got \(tensor.shape)")
        }
    }

    static func validateMatrix(_ tensor: MLXArray, expectedCols: Int, expectedRows: Int?, label: String) throws(BasaltError) {
        try validateRealFloat(tensor, label: label)
        guard tensor.ndim == 2, tensor.dim(0) > 0, tensor.dim(1) == expectedCols else {
            throw .invalidRequestStructure(details: "lajepa: \(label) must have shape [B, \(expectedCols)], got \(tensor.shape)")
        }
        if let expectedRows, tensor.dim(0) != expectedRows {
            throw .invalidRequestStructure(details: "lajepa: \(label) batch \(tensor.dim(0)) does not match expected \(expectedRows)")
        }
    }

    static func normalizeSingleRow(_ tensor: MLXArray, expectedCols: Int, label: String) throws(BasaltError) -> MLXArray {
        try validateRealFloat(tensor, label: label)
        if tensor.ndim == 1 {
            guard tensor.dim(0) == expectedCols else {
                throw .invalidRequestStructure(details: "lajepa: \(label) must have width \(expectedCols), got \(tensor.shape)")
            }
            return tensor.asType(.float32).reshaped(1, expectedCols)
        }
        guard tensor.ndim == 2, tensor.dim(0) == 1, tensor.dim(1) == expectedCols else {
            throw .invalidRequestStructure(details: "lajepa: \(label) must have shape [1, \(expectedCols)] or [\(expectedCols)], got \(tensor.shape)")
        }
        return tensor.asType(.float32)
    }

    static func normalizeTextGoal(_ tensor: MLXArray, textDim: Int, batch: Int) throws(BasaltError) -> MLXArray {
        try validateRealFloat(tensor, label: "textGoal")
        if tensor.ndim == 1 {
            guard tensor.dim(0) == textDim else {
                throw .invalidRequestStructure(details: "lajepa: textGoal must have width \(textDim), got \(tensor.shape)")
            }
            let row = tensor.asType(.float32).reshaped(1, textDim)
            return batch == 1 ? row : MLX.broadcast(row, to: [batch, textDim])
        }
        guard tensor.ndim == 2, tensor.dim(1) == textDim, tensor.dim(0) == 1 || tensor.dim(0) == batch else {
            throw .invalidRequestStructure(details: "lajepa: textGoal must have shape [1, \(textDim)] or [\(batch), \(textDim)], got \(tensor.shape)")
        }
        let fp32 = tensor.asType(.float32)
        return fp32.dim(0) == batch ? fp32 : MLX.broadcast(fp32, to: [batch, textDim])
    }

    static func assertFinite(_ tensor: MLXArray) throws(BasaltError) {
        let ok = MLX.all(MLX.isFinite(tensor.asType(.float32)))
        MLX.eval(ok)
        guard ok.item(Bool.self) else { throw .nonFiniteLogits }
    }
}
