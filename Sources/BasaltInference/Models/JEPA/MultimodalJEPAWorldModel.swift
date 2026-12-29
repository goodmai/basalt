import BasaltCore
import Foundation
import MLX
import MLXNN

public final class MultimodalJEPAWorldModel: Module {
    public let config: MultimodalJEPAWorldConfig

    @ModuleInfo(key: "vision_encoder") public var visionEncoder: VisionJEPAEncoder
    @ModuleInfo(key: "visual_projection") public var visualProjection: Linear
    @ModuleInfo(key: "state_projection") public var stateProjection: Linear
    @ModuleInfo(key: "action_encoder") public var actionEncoder: Linear
    @ModuleInfo(key: "state_3d_encoder") public var state3DEncoder: Linear
    @ModuleInfo(key: "forward_predictor") public var forwardPredictor: Linear
    @ModuleInfo(key: "text_projection") public var textProjection: Linear

    public init(config: MultimodalJEPAWorldConfig) throws(BasaltError) {
        let validated = try config.validated()
        self.config = validated
        self._visionEncoder.wrappedValue = try VisionJEPAEncoder(config: validated.visionConfig)
        self._visualProjection.wrappedValue = Linear(validated.visionConfig.embedDim, validated.latentDim)
        self._stateProjection.wrappedValue = Linear(validated.latentDim, validated.predictorHiddenDim)
        self._actionEncoder.wrappedValue = Linear(validated.actionDim, validated.predictorHiddenDim)
        self._state3DEncoder.wrappedValue = Linear(validated.state3DDim, validated.predictorHiddenDim)
        self._forwardPredictor.wrappedValue = Linear(validated.predictorHiddenDim, validated.latentDim)
        self._textProjection.wrappedValue = Linear(validated.latentDim, validated.latentDim)
        super.init()
    }

    public func encodeVisual(_ frames: MLXArray) throws(BasaltError) -> MLXArray {
        try Self.validateRealFloatDType(frames, label: "frames")
        let patchLatents = try visionEncoder(frames)
        let pooled = patchLatents.mean(axis: 1).asType(.float32)
        return visualProjection(pooled)
    }

    public func predictNextLatent(
        stateLatent: MLXArray,
        actionVector: MLXArray,
        state3DVector: MLXArray? = nil
    ) throws(BasaltError) -> MLXArray {
        try Self.validateMatrix(stateLatent, expectedCols: config.latentDim, expectedRows: nil, label: "stateLatent")
        let batch = stateLatent.dim(0)
        try Self.validateMatrix(actionVector, expectedCols: config.actionDim, expectedRows: batch, label: "actionVector")
        if let state3DVector {
            try Self.validateMatrix(
                state3DVector,
                expectedCols: config.state3DDim,
                expectedRows: batch,
                label: "state3DVector"
            )
        }
        let stateFP32 = stateLatent.asType(.float32)
        let actionFP32 = actionVector.asType(.float32)
        var fused = stateProjection(stateFP32) + actionEncoder(actionFP32)
        if let state3DVector {
            fused = fused + state3DEncoder(state3DVector.asType(.float32))
        }
        let delta = forwardPredictor(MLXNN.gelu(fused))
        return stateFP32 + delta
    }

    public func projectToTextSpace(_ latent: MLXArray) throws(BasaltError) -> MLXArray {
        try Self.validateMatrix(latent, expectedCols: config.latentDim, expectedRows: nil, label: "latent")
        return textProjection(latent.asType(.float32))
    }

    public func sigRegIsotropicLoss(_ latents: MLXArray) throws(BasaltError) -> MLXArray {
        try Self.validateRealFloatDType(latents, label: "latents")
        guard latents.ndim == 2 || latents.ndim == 3 else {
            throw .invalidRequestStructure(
                details: "multimodal_jepa: sigRegIsotropicLoss expects 2D [N, D] or 3D [B, T, D] latents, got rank \(latents.ndim)"
            )
        }
        for axis in 0 ..< latents.ndim {
            guard latents.dim(axis) > 0 else {
                throw .invalidRequestStructure(details: "multimodal_jepa: latents dimensions must be positive")
            }
        }
        let dim = latents.dim(-1)
        let flat = latents.ndim == 2 ? latents : latents.reshaped(-1, dim)
        let sampleCount = flat.dim(0)
        guard sampleCount >= 2 else {
            throw .invalidRequestStructure(
                details: "multimodal_jepa: sigRegIsotropicLoss requires at least 2 samples, got \(sampleCount)"
            )
        }
        let z = flat.asType(.float32)
        let centered = z - z.mean(axis: 0, keepDims: true)
        let cov = MLX.matmul(centered.transposed(1, 0), centered) / MLXArray(Float(sampleCount - 1))
        let diff = cov - MLXArray.eye(dim, dtype: .float32)
        return (diff * diff).mean()
    }

    public func planActionSequence(
        initialLatent: MLXArray,
        candidateActions: MLXArray,
        goalLatent: MLXArray
    ) throws(BasaltError) -> (bestIndex: Int, energy: Float) {
        let initial = try normalizeSingleLatent(initialLatent, label: "initialLatent")
        let goal = try normalizeSingleLatent(goalLatent, label: "goalLatent")
        let sequences = try normalizeCandidateActions(candidateActions)
        let candidateCount = sequences.dim(0)
        let horizon = sequences.dim(1)
        var current = MLX.broadcast(initial, to: [candidateCount, config.latentDim])
        for step in 0 ..< horizon {
            let stepAction = sequences[0..., step, 0...]
            current = try predictNextLatent(stateLatent: current, actionVector: stepAction, state3DVector: nil)
        }
        let diff = current - goal
        let energies = (diff * diff).mean(axis: -1)
        MLX.eval(energies)
        return try Self.selectLowestEnergy(energies.asArray(Float.self))
    }
}

extension MultimodalJEPAWorldModel {
    public func auditEffectiveRank(
        latents: MLXArray,
        modality: MultimodalWorldModality,
        poolingRule: String = "mean_patch",
        centered: Bool = true
    ) throws(BasaltError) -> EffectiveRankAuditReport {
        try Self.validateRealFloatDType(latents, label: "latents")
        guard latents.ndim == 2, latents.dim(0) > 0, latents.dim(1) > 0 else {
            throw .invalidRequestStructure(
                details: "multimodal_jepa: auditEffectiveRank requires non-empty 2D [N, D] latents, got \(latents.shape)"
            )
        }
        let rows = latents.dim(0)
        let cols = latents.dim(1)
        let fp32 = latents.asType(.float32)
        MLX.eval(fp32)
        let flat = fp32.asArray(Float.self)
        var matrix: [[Double]] = []
        matrix.reserveCapacity(rows)
        for row in 0 ..< rows {
            let start = row * cols
            var values: [Double] = []
            values.reserveCapacity(cols)
            for col in 0 ..< cols {
                values.append(Double(flat[start + col]))
            }
            matrix.append(values)
        }
        return try MultimodalEffectiveRankGate.evaluate(
            embeddings: matrix,
            modality: modality,
            poolingRule: poolingRule,
            centered: centered,
            minEffectiveRankRatio: config.minEffectiveRankRatio
        )
    }

    private func normalizeSingleLatent(_ tensor: MLXArray, label: String) throws(BasaltError) -> MLXArray {
        try Self.validateRealFloatDType(tensor, label: label)
        if tensor.ndim == 1 {
            guard tensor.dim(0) == config.latentDim else {
                throw .invalidRequestStructure(
                    details: "multimodal_jepa: \(label) must have width \(config.latentDim), got \(tensor.shape)"
                )
            }
            return tensor.asType(.float32).reshaped(1, config.latentDim)
        }
        guard tensor.ndim == 2, tensor.dim(0) == 1, tensor.dim(1) == config.latentDim else {
            throw .invalidRequestStructure(
                details: "multimodal_jepa: \(label) must have shape [1, \(config.latentDim)] or [\(config.latentDim)], got \(tensor.shape)"
            )
        }
        return tensor.asType(.float32)
    }

    private func normalizeCandidateActions(_ tensor: MLXArray) throws(BasaltError) -> MLXArray {
        try Self.validateRealFloatDType(tensor, label: "candidateActions")
        if tensor.ndim == 2 {
            guard tensor.dim(0) > 0, tensor.dim(1) == config.actionDim else {
                throw .invalidRequestStructure(
                    details: "multimodal_jepa: 2D candidateActions must have shape [K, \(config.actionDim)], got \(tensor.shape)"
                )
            }
            return tensor.asType(.float32).expandedDimensions(axis: 1)
        }
        guard tensor.ndim == 3,
              tensor.dim(0) > 0,
              tensor.dim(1) > 0,
              tensor.dim(2) == config.actionDim else {
            throw .invalidRequestStructure(
                details: "multimodal_jepa: 3D candidateActions must have shape [K, H, \(config.actionDim)], got \(tensor.shape)"
            )
        }
        return tensor.asType(.float32)
    }

    private static func validateRealFloatDType(_ tensor: MLXArray, label: String) throws(BasaltError) {
        switch tensor.dtype {
        case .float16, .bfloat16, .float32:
            return
        default:
            throw .invalidRequestStructure(
                details: "multimodal_jepa: \(label) dtype must be float16, bfloat16, or float32, got \(tensor.dtype)"
            )
        }
    }

    private static func validateMatrix(
        _ tensor: MLXArray,
        expectedCols: Int,
        expectedRows: Int?,
        label: String
    ) throws(BasaltError) {
        try validateRealFloatDType(tensor, label: label)
        guard tensor.ndim == 2, tensor.dim(0) > 0, tensor.dim(1) == expectedCols else {
            throw .invalidRequestStructure(
                details: "multimodal_jepa: \(label) must have shape [B, \(expectedCols)], got \(tensor.shape)"
            )
        }
        if let expectedRows, tensor.dim(0) != expectedRows {
            throw .invalidRequestStructure(
                details: "multimodal_jepa: \(label) batch \(tensor.dim(0)) does not match expected \(expectedRows)"
            )
        }
    }

    private static func selectLowestEnergy(_ energies: [Float]) throws(BasaltError) -> (bestIndex: Int, energy: Float) {
        guard !energies.isEmpty else {
            throw .invalidRequestStructure(details: "multimodal_jepa: candidateActions must contain at least 1 candidate")
        }
        var bestIndex = 0
        var bestEnergy = Float.infinity
        for (index, energy) in energies.enumerated() {
            guard energy.isFinite else {
                throw .nonFiniteLogits
            }
            if energy < bestEnergy {
                bestEnergy = energy
                bestIndex = index
            }
        }
        return (bestIndex: bestIndex, energy: bestEnergy)
    }
}
