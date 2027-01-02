import BasaltCore
import Foundation
import MLX
import MLXNN
import MLXOptimizers

public final class VisionPatchEmbedder: Module {
    public let config: VisionJEPAConfiguration

    @ModuleInfo(key: "projection") public var projection: Linear
    @ParameterInfo(key: "pos_embed") public var posEmbed: MLXArray

    public init(config: VisionJEPAConfiguration) throws(BasaltError) {
        let validated = try config.validated()
        self.config = validated
        self._projection.wrappedValue = Linear(validated.patchInputDim, validated.embedDim)
        self._posEmbed.wrappedValue = MLXRandom.normal(
            [1, validated.totalPatches, validated.embedDim],
            dtype: .float32
        ) * Float(0.02)
        super.init()
    }

    public func callAsFunction(_ input: MLXArray) throws(BasaltError) -> MLXArray {
        let video5D = try normalizedVideoTensor(input)
        let batch = video5D.dim(0)
        let gT = config.gridT
        let pT = config.tubeletSize
        let gH = config.gridH
        let pH = config.patchSize
        let gW = config.gridW
        let pW = config.patchSize
        let channels = config.inChannels
        let flattened = video5D
            .reshaped(batch, gT, pT, gH, pH, gW, pW, channels)
            .transposed(0, 1, 3, 5, 2, 4, 6, 7)
            .reshaped(batch, config.totalPatches, config.patchInputDim)
        let embedded = projection(flattened)
        return embedded + posEmbed.asType(embedded.dtype)
    }

    private func normalizedVideoTensor(_ input: MLXArray) throws(BasaltError) -> MLXArray {
        if input.ndim == 4 {
            guard config.frameCount == 1 else {
                throw .invalidRequestStructure(
                    details: "vision_jepa: 4D NHWC input requires frameCount == 1, got \(config.frameCount)"
                )
            }
            guard input.dim(0) > 0,
                  input.dim(1) == config.imageHeight,
                  input.dim(2) == config.imageWidth,
                  input.dim(3) == config.inChannels else {
                throw .invalidRequestStructure(
                    details: "vision_jepa: expected 4D [B, \(config.imageHeight), \(config.imageWidth), \(config.inChannels)], got \(input.shape)"
                )
            }
            return input.expandedDimensions(axis: 1)
        }
        guard input.ndim == 5 else {
            throw .invalidRequestStructure(
                details: "vision_jepa: input must be 4D [B, H, W, C] or 5D [B, T, H, W, C], got rank \(input.ndim)"
            )
        }
        guard input.dim(0) > 0,
              input.dim(1) == config.frameCount,
              input.dim(2) == config.imageHeight,
              input.dim(3) == config.imageWidth,
              input.dim(4) == config.inChannels else {
            throw .invalidRequestStructure(
                details: "vision_jepa: expected 5D [B, \(config.frameCount), \(config.imageHeight), \(config.imageWidth), \(config.inChannels)], got \(input.shape)"
            )
        }
        return input
    }
}

public final class VisionJEPABlock: Module {
    public let dim: Int
    public let numHeads: Int
    public let headDim: Int
    public let scale: Float

    @ModuleInfo(key: "norm1") public var norm1: LayerNorm
    @ModuleInfo(key: "q_proj") public var qProj: Linear
    @ModuleInfo(key: "k_proj") public var kProj: Linear
    @ModuleInfo(key: "v_proj") public var vProj: Linear
    @ModuleInfo(key: "o_proj") public var oProj: Linear
    @ModuleInfo(key: "norm2") public var norm2: LayerNorm
    @ModuleInfo(key: "fc1") public var fc1: Linear
    @ModuleInfo(key: "fc2") public var fc2: Linear

    public init(
        dim: Int,
        numHeads: Int,
        mlpRatio: Int = 4,
        layerNormEps: Float = 1e-6
    ) throws(BasaltError) {
        guard dim > 0, numHeads > 0, dim % numHeads == 0 else {
            throw .invalidRequestStructure(
                details: "vision_jepa: dim (\(dim)) must be positive and divisible by numHeads (\(numHeads))"
            )
        }
        guard mlpRatio > 0, layerNormEps.isFinite, layerNormEps > 0 else {
            throw .invalidRequestStructure(
                details: "vision_jepa: mlpRatio must be > 0 and layerNormEps must be finite > 0"
            )
        }
        self.dim = dim
        self.numHeads = numHeads
        self.headDim = dim / numHeads
        self.scale = Float(1.0) / Float(self.headDim).squareRoot()
        self._norm1.wrappedValue = LayerNorm(dimensions: dim, eps: layerNormEps)
        self._qProj.wrappedValue = Linear(dim, dim)
        self._kProj.wrappedValue = Linear(dim, dim)
        self._vProj.wrappedValue = Linear(dim, dim)
        self._oProj.wrappedValue = Linear(dim, dim)
        self._norm2.wrappedValue = LayerNorm(dimensions: dim, eps: layerNormEps)
        self._fc1.wrappedValue = Linear(dim, dim * mlpRatio)
        self._fc2.wrappedValue = Linear(dim * mlpRatio, dim)
        super.init()
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let normed1 = norm1(x)
        let batch = normed1.dim(0)
        let seqLen = normed1.dim(1)
        let q = qProj(normed1).reshaped(batch, seqLen, numHeads, headDim).transposed(0, 2, 1, 3)
        let k = kProj(normed1).reshaped(batch, seqLen, numHeads, headDim).transposed(0, 2, 1, 3)
        let v = vProj(normed1).reshaped(batch, seqLen, numHeads, headDim).transposed(0, 2, 1, 3)
        let attended = MLXFast.scaledDotProductAttention(
            queries: q,
            keys: k,
            values: v,
            scale: scale,
            mask: .none
        ).transposed(0, 2, 1, 3).reshaped(batch, seqLen, dim)
        let mid = x + oProj(attended)
        return mid + fc2(MLXNN.gelu(fc1(norm2(mid))))
    }
}

public final class VisionJEPAEncoder: Module {
    public let config: VisionJEPAConfiguration

    @ModuleInfo(key: "patch_embed") public var patchEmbed: VisionPatchEmbedder
    @ModuleInfo(key: "blocks") public var blocks: [VisionJEPABlock]
    @ModuleInfo(key: "norm") public var norm: LayerNorm

    public init(config: VisionJEPAConfiguration) throws(BasaltError) {
        let validated = try config.validated()
        self.config = validated
        self._patchEmbed.wrappedValue = try VisionPatchEmbedder(config: validated)
        var builtBlocks: [VisionJEPABlock] = []
        builtBlocks.reserveCapacity(validated.encoderLayers)
        for _ in 0 ..< validated.encoderLayers {
            builtBlocks.append(try VisionJEPABlock(dim: validated.embedDim, numHeads: validated.numHeads))
        }
        self._blocks.wrappedValue = builtBlocks
        self._norm.wrappedValue = LayerNorm(dimensions: validated.embedDim, eps: 1e-6)
        super.init()
    }

    public func encode(_ input: MLXArray, patchIndices: [Int]? = nil) throws(BasaltError) -> MLXArray {
        if let indices = patchIndices {
            guard !indices.isEmpty else {
                throw .invalidRequestStructure(details: "vision_jepa: patchIndices must be non-empty")
            }
            for idx in indices {
                guard idx >= 0, idx < config.totalPatches else {
                    throw .invalidRequestStructure(
                        details: "vision_jepa: patch index \(idx) out of range 0..<\(config.totalPatches)"
                    )
                }
            }
        }
        var tokens = try patchEmbed(input)
        if let indices = patchIndices {
            let idxArray = MLXArray(indices.map(Int32.init))
            tokens = tokens.take(idxArray, axis: 1)
        }
        for block in blocks {
            tokens = block(tokens)
        }
        return norm(tokens)
    }

    public func callAsFunction(_ input: MLXArray) throws(BasaltError) -> MLXArray {
        try encode(input, patchIndices: nil)
    }
}

public final class VisionJEPAPredictor: Module {
    public let config: VisionJEPAConfiguration

    @ModuleInfo(key: "input_proj") public var inputProj: Linear
    @ParameterInfo(key: "mask_token") public var maskToken: MLXArray
    @ParameterInfo(key: "pos_embed") public var posEmbed: MLXArray
    @ModuleInfo(key: "blocks") public var blocks: [VisionJEPABlock]
    @ModuleInfo(key: "norm") public var norm: LayerNorm
    @ModuleInfo(key: "output_proj") public var outputProj: Linear

    public init(config: VisionJEPAConfiguration) throws(BasaltError) {
        let validated = try config.validated()
        self.config = validated
        self._inputProj.wrappedValue = Linear(validated.embedDim, validated.predictorDim)
        self._maskToken.wrappedValue = MLXRandom.normal(
            [1, 1, validated.predictorDim],
            dtype: .float32
        ) * Float(0.02)
        self._posEmbed.wrappedValue = MLXRandom.normal(
            [1, validated.totalPatches, validated.predictorDim],
            dtype: .float32
        ) * Float(0.02)
        var builtBlocks: [VisionJEPABlock] = []
        builtBlocks.reserveCapacity(validated.predictorLayers)
        for _ in 0 ..< validated.predictorLayers {
            builtBlocks.append(try VisionJEPABlock(dim: validated.predictorDim, numHeads: validated.numHeads))
        }
        self._blocks.wrappedValue = builtBlocks
        self._norm.wrappedValue = LayerNorm(dimensions: validated.predictorDim, eps: 1e-6)
        self._outputProj.wrappedValue = Linear(validated.predictorDim, validated.embedDim)
        super.init()
    }

    public func callAsFunction(
        _ contextLatents: MLXArray,
        maskPlan: VisionJEPAMaskPlan
    ) throws(BasaltError) -> MLXArray {
        let plan = try maskPlan.validated(totalPatches: config.totalPatches)
        guard contextLatents.ndim == 3,
              contextLatents.dim(1) == plan.contextIndices.count,
              contextLatents.dim(2) == config.embedDim else {
            throw .invalidRequestStructure(
                details: "vision_jepa: contextLatents must have shape [B, \(plan.contextIndices.count), \(config.embedDim)], got \(contextLatents.shape)"
            )
        }
        let batch = contextLatents.dim(0)
        let contextCount = plan.contextIndices.count
        let targetCount = plan.targetIndices.count
        let ctxIdx = MLXArray(plan.contextIndices.map(Int32.init))
        let tgtIdx = MLXArray(plan.targetIndices.map(Int32.init))
        let projected = inputProj(contextLatents)
        let ctxTokens = projected + posEmbed.take(ctxIdx, axis: 1).asType(projected.dtype)
        let tgtPos = posEmbed.take(tgtIdx, axis: 1).asType(projected.dtype)
        let maskTokens = MLX.broadcast(
            maskToken.asType(projected.dtype),
            to: [batch, targetCount, config.predictorDim]
        ) + tgtPos
        var sequence = MLX.concatenated([ctxTokens, maskTokens], axis: 1)
        for block in blocks {
            sequence = block(sequence)
        }
        let predictedSlice = norm(sequence)[0..., contextCount ..< (contextCount + targetCount), 0...]
        return outputProj(predictedSlice)
    }
}

public final class VisionJEPAModel: Module {
    public let config: VisionJEPAConfiguration

    @ModuleInfo(key: "context_encoder") public var contextEncoder: VisionJEPAEncoder
    @ModuleInfo(key: "target_encoder") public var targetEncoder: VisionJEPAEncoder
    @ModuleInfo(key: "predictor") public var predictor: VisionJEPAPredictor

    public init(config: VisionJEPAConfiguration) throws(BasaltError) {
        let validated = try config.validated()
        self.config = validated
        self._contextEncoder.wrappedValue = try VisionJEPAEncoder(config: validated)
        self._targetEncoder.wrappedValue = try VisionJEPAEncoder(config: validated)
        self._predictor.wrappedValue = try VisionJEPAPredictor(config: validated)
        super.init()
        syncTargetEncoderFromContext()
        targetEncoder.freeze()
        MLX.eval(self)
    }

    public func syncTargetEncoderFromContext() {
        let contextFlat = contextEncoder.parameters().flattened()
        var copied: [(String, MLXArray)] = []
        copied.reserveCapacity(contextFlat.count)
        for (key, value) in contextFlat {
            let detached = MLX.stopGradient(value) + MLXArray(Float(0), dtype: value.dtype)
            copied.append((key, detached))
        }
        targetEncoder.update(parameters: ModuleParameters.unflattened(copied))
        MLX.eval(contextEncoder, targetEncoder)
    }

    public func forwardLatents(
        input: MLXArray,
        maskPlan: VisionJEPAMaskPlan
    ) throws(BasaltError) -> (context: MLXArray, predicted: MLXArray, target: MLXArray) {
        let plan = try maskPlan.validated(totalPatches: config.totalPatches)
        let contextLatents = try contextEncoder.encode(input, patchIndices: plan.contextIndices)
        let predictedTargets = try predictor(contextLatents, maskPlan: plan)
        let targetAll = MLX.stopGradient(try targetEncoder.encode(input, patchIndices: nil))
        let targetIdx = MLXArray(plan.targetIndices.map(Int32.init))
        let targetSelected = targetAll.take(targetIdx, axis: 1)
        let targetNormed = MLX.stopGradient(Self.normalizeTargetLatents(targetSelected))
        return (context: contextLatents, predicted: predictedTargets, target: targetNormed)
    }

    public func forwardLoss(
        input: MLXArray,
        maskPlan: VisionJEPAMaskPlan
    ) throws(BasaltError) -> (totalLoss: MLXArray, predictionLoss: MLXArray, varianceTerm: MLXArray) {
        let latents = try forwardLatents(input: input, maskPlan: maskPlan)
        let predictionLoss = Self.smoothL1Loss(latents.predicted, latents.target, beta: config.smoothL1Beta)
        let varianceTerm = Self.varianceRegularization(latents.context)
        let totalLoss = config.sigregWeight > 0
            ? predictionLoss + MLXArray(config.sigregWeight) * varianceTerm
            : predictionLoss
        return (totalLoss: totalLoss, predictionLoss: predictionLoss, varianceTerm: varianceTerm)
    }
}

extension VisionJEPAModel {
    public func updateTargetEncoderEMA(momentum: Float) throws(BasaltError) {
        guard momentum.isFinite, momentum >= 0, momentum <= 1 else {
            throw .invalidRequestStructure(
                details: "vision_jepa: EMA momentum must be finite in [0, 1], got \(momentum)"
            )
        }
        let m = MLXArray(momentum)
        let oneMinusM = MLXArray(Float(1.0) - momentum)
        let contextFlat = Dictionary(uniqueKeysWithValues: contextEncoder.parameters().flattened())
        let targetFlat = targetEncoder.parameters().flattened()
        var blended: [(String, MLXArray)] = []
        blended.reserveCapacity(targetFlat.count)
        for (key, targetVal) in targetFlat {
            guard let contextVal = contextFlat[key] else { continue }
            let next = MLX.stopGradient(
                m.asType(targetVal.dtype) * targetVal + oneMinusM.asType(contextVal.dtype) * contextVal
            )
            blended.append((key, next))
        }
        targetEncoder.update(parameters: ModuleParameters.unflattened(blended))
        MLX.eval(targetEncoder)
    }

    public func trainingStep(
        input: MLXArray,
        maskPlan: VisionJEPAMaskPlan,
        optimizer: some Optimizer
    ) throws(BasaltError) -> (totalLoss: Float, predictionLoss: Float, varianceTerm: Float) {
        let plan = try maskPlan.validated(totalPatches: config.totalPatches)
        _ = try contextEncoder.patchEmbed(input)
        MLX.eval(self)
        let wasTraining = training
        train(true)
        defer { train(wasTraining) }
        let stepFn = valueAndGrad(model: self) { mod, arrays in
            let out = mod.forwardLossUnchecked(input: arrays[0], plan: plan)
            return [out.totalLoss, out.predictionLoss, out.varianceTerm]
        }
        let (values, grads) = stepFn(self, [input])
        MLX.eval(values, grads)
        let total = values[0].item(Float.self)
        let pred = values[1].item(Float.self)
        let variance = values[2].item(Float.self)
        guard total.isFinite, pred.isFinite, variance.isFinite else {
            throw .nonFiniteLogits
        }
        optimizer.update(model: self, gradients: grads)
        MLX.eval(self, optimizer)
        return (totalLoss: total, predictionLoss: pred, varianceTerm: variance)
    }

    private func forwardLossUnchecked(
        input: MLXArray,
        plan: VisionJEPAMaskPlan
    ) -> (totalLoss: MLXArray, predictionLoss: MLXArray, varianceTerm: MLXArray) {
        do {
            return try forwardLoss(input: input, maskPlan: plan)
        } catch {
            preconditionFailure("vision_jepa: pre-validated input and maskPlan failed unexpectedly")
        }
    }

    public static func normalizeTargetLatents(_ latents: MLXArray, eps: Float = 1e-6) -> MLXArray {
        let x = latents.asType(.float32)
        let mean = x.mean(axis: -1, keepDims: true)
        let centered = x - mean
        let variance = (centered * centered).mean(axis: -1, keepDims: true)
        return centered * MLX.rsqrt(variance + MLXArray(eps))
    }

    public static func smoothL1Loss(_ predicted: MLXArray, _ target: MLXArray, beta: Float = 1.0) -> MLXArray {
        let diff = MLX.abs(predicted.asType(.float32) - target.asType(.float32))
        let betaArr = MLXArray(beta)
        let quad = MLXArray(Float(0.5)) * diff * diff / betaArr
        let linear = diff - MLXArray(Float(0.5)) * betaArr
        return MLX.which(diff .< betaArr, quad, linear).mean()
    }

    public static func varianceRegularization(
        _ latents: MLXArray,
        targetStd: Float = 1.0,
        eps: Float = 1e-4
    ) -> MLXArray {
        let flat = latents.asType(.float32).reshaped(-1, latents.dim(-1))
        guard flat.dim(0) >= 2 else { return MLXArray(Float(0)) }
        let centered = flat - flat.mean(axis: 0, keepDims: true)
        let variance = (centered * centered).mean(axis: 0)
        let std = MLX.sqrt(variance + MLXArray(eps))
        return MLX.maximum(MLXArray(targetStd) - std, MLXArray(Float(0))).mean()
    }
}
