import BasaltCore
import Foundation
import MLX
import MLXNN
import MLXOptimizers

final class WaveformConvStage: Module {
    @ModuleInfo(key: "conv") var conv: Conv1d
    @ModuleInfo(key: "group_norm") var groupNorm: GroupNorm?
    @ModuleInfo(key: "layer_norm") var layerNorm: LayerNorm?

    init(
        inChannels: Int,
        outChannels: Int,
        kernelSize: Int,
        stride: Int,
        useGroupNorm: Bool
    ) {
        self._conv.wrappedValue = Conv1d(
            inputChannels: inChannels,
            outputChannels: outChannels,
            kernelSize: kernelSize,
            stride: stride,
            padding: 0,
            bias: false
        )
        self._groupNorm.wrappedValue = useGroupNorm
            ? GroupNorm(groupCount: outChannels, dimensions: outChannels, pytorchCompatible: true)
            : nil
        self._layerNorm.wrappedValue = useGroupNorm ? nil : LayerNorm(dimensions: outChannels)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var hidden = conv(x)
        if let groupNorm {
            hidden = groupNorm(hidden)
        } else if let layerNorm {
            hidden = layerNorm(hidden)
        }
        return MLXNN.gelu(hidden)
    }
}

public final class WaveformConvFeatureEncoder: Module {
    public let config: SelfSupervisedSpeechConfig
    @ModuleInfo(key: "stages") var stages: [WaveformConvStage]
    @ModuleInfo(key: "feature_norm") public var featureNorm: LayerNorm
    @ModuleInfo(key: "feature_proj") public var featureProj: Linear

    public convenience init(config: SelfSupervisedSpeechConfig) throws(BasaltError) {
        let valid = try config.validated()
        self.init(validated: valid)
    }

    init(validated config: SelfSupervisedSpeechConfig) {
        self.config = config
        var built: [WaveformConvStage] = []
        built.reserveCapacity(config.convKernels.count)
        for index in 0 ..< config.convKernels.count {
            built.append(
                WaveformConvStage(
                    inChannels: index == 0 ? 1 : config.convChannels,
                    outChannels: config.convChannels,
                    kernelSize: config.convKernels[index],
                    stride: config.convStrides[index],
                    useGroupNorm: index == 0
                )
            )
        }
        self._stages.wrappedValue = built
        self._featureNorm.wrappedValue = LayerNorm(dimensions: config.convChannels)
        self._featureProj.wrappedValue = Linear(config.convChannels, config.hiddenSize)
        super.init()
        eval(self)
    }

    public func extractConvFeatures(_ waveform: MLXArray) -> MLXArray {
        var hidden = waveform.asType(.float32)
        if hidden.ndim == 2 {
            hidden = hidden.expandedDimensions(axis: -1)
        }
        for stage in stages {
            hidden = stage(hidden)
        }
        return hidden
    }

    public func project(_ convFeatures: MLXArray) -> MLXArray {
        featureProj(featureNorm(convFeatures.asType(.float32)))
    }

    public func callAsFunction(_ waveform: MLXArray) -> MLXArray {
        project(extractConvFeatures(waveform))
    }
}

public struct GumbelQuantizerOutput {
    public let quantized: MLXArray
    public let diversityLoss: MLXArray
    public let perplexity: MLXArray
    public let groupProbabilities: MLXArray
}

public final class GumbelProductQuantizer: Module {
    public let numGroups: Int
    public let numEntries: Int
    public let hiddenSize: Int
    public let groupDim: Int
    @ModuleInfo(key: "weight_proj") public var weightProj: Linear
    @ParameterInfo(key: "codebook") public var codebook: MLXArray

    public convenience init(
        inputDim: Int,
        numGroups: Int,
        numEntries: Int,
        hiddenSize: Int
    ) throws(BasaltError) {
        guard inputDim > 0, numGroups > 0, numEntries >= 2, hiddenSize > 0, hiddenSize % numGroups == 0 else {
            throw .invalidRequestStructure(details: "self-supervised speech: invalid quantizer dimensions")
        }
        self.init(validatedInputDim: inputDim, numGroups: numGroups, numEntries: numEntries, hiddenSize: hiddenSize)
    }

    init(validatedInputDim inputDim: Int, numGroups: Int, numEntries: Int, hiddenSize: Int) {
        let dimPerGroup = hiddenSize / numGroups
        self.numGroups = numGroups
        self.numEntries = numEntries
        self.hiddenSize = hiddenSize
        self.groupDim = dimPerGroup
        self._weightProj.wrappedValue = Linear(inputDim, numGroups * numEntries)
        let scale = Float(1.0 / sqrt(Double(dimPerGroup)))
        self._codebook.wrappedValue = MLXRandom.uniform(
            low: -scale,
            high: scale,
            [numGroups, numEntries, dimPerGroup],
            dtype: .float32
        )
        super.init()
        eval(self)
    }

    public func callAsFunction(
        _ features: MLXArray,
        temperature: Float,
        gumbelNoise: MLXArray? = nil,
        useHard: Bool = true
    ) -> GumbelQuantizerOutput {
        let batch = features.dim(0)
        let frames = features.dim(1)
        let logits = weightProj(features.asType(.float32)).reshaped(batch, frames, numGroups, numEntries)
        let temp = MLXArray(max(temperature, Float(1e-5)), dtype: .float32)
        let perturbed: MLXArray
        if let gumbelNoise {
            perturbed = logits + gumbelNoise.asType(.float32)
        } else if training {
            perturbed = logits + MLXRandom.gumbel([batch, frames, numGroups, numEntries], dtype: .float32)
        } else {
            perturbed = logits
        }
        let soft = MLX.softmax(perturbed / temp, axis: -1, precise: true)
        let indices = stopGradient(argMax(soft, axis: -1).asType(.int32))
        let hard = stopGradient(MLXArray.eye(numEntries, dtype: .float32)[indices])
        let weights = useHard ? (hard - stopGradient(soft) + soft) : soft
        let selected = matmul(
            weights.reshaped(batch * frames, numGroups, 1, numEntries),
            codebook.expandedDimensions(axis: 0)
        ).squeezed(axis: 2)
        let quantized = selected.reshaped(batch, frames, hiddenSize)

        let avgProbs = mean(MLX.softmax(logits, axis: -1, precise: true), axes: [0, 1])
        let safeProbs = maximum(avgProbs, MLXArray(Float(1e-7), dtype: .float32))
        let groupEntropy = -sum(avgProbs * log(safeProbs), axis: -1)
        let perplexity = sum(exp(groupEntropy))
        let maxPerplexity = MLXArray(Float(numGroups * numEntries), dtype: .float32)
        let diversityLoss = (maxPerplexity - perplexity) / maxPerplexity
        return GumbelQuantizerOutput(
            quantized: quantized,
            diversityLoss: diversityLoss,
            perplexity: perplexity,
            groupProbabilities: avgProbs
        )
    }
}

final class StandardSpeechAttention: Module {
    let numHeads: Int
    let headDim: Int
    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "out_proj") var outProj: Linear

    init(hiddenSize: Int, numHeads: Int) {
        self.numHeads = numHeads
        self.headDim = hiddenSize / numHeads
        self._qProj.wrappedValue = Linear(hiddenSize, hiddenSize)
        self._kProj.wrappedValue = Linear(hiddenSize, hiddenSize)
        self._vProj.wrappedValue = Linear(hiddenSize, hiddenSize)
        self._outProj.wrappedValue = Linear(hiddenSize, hiddenSize)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let batch = x.dim(0)
        let frames = x.dim(1)
        let q = qProj(x).reshaped(batch, frames, numHeads, headDim).transposed(0, 2, 1, 3)
        let k = kProj(x).reshaped(batch, frames, numHeads, headDim).transposed(0, 2, 1, 3)
        let v = vProj(x).reshaped(batch, frames, numHeads, headDim).transposed(0, 2, 1, 3)
        let scale = Float(1.0 / sqrt(Double(headDim)))
        let scores = matmul(q, k.transposed(0, 1, 3, 2)) * scale
        let probs = MLX.softmax(scores, axis: -1, precise: true)
        let context = matmul(probs, v).transposed(0, 2, 1, 3).reshaped(batch, frames, numHeads * headDim)
        return outProj(context)
    }
}

public final class WavLMGatedRelPosAttention: Module {
    public let hiddenSize: Int
    public let numHeads: Int
    public let headDim: Int
    public let numBuckets: Int
    @ModuleInfo(key: "q_proj") public var qProj: Linear
    @ModuleInfo(key: "k_proj") public var kProj: Linear
    @ModuleInfo(key: "v_proj") public var vProj: Linear
    @ModuleInfo(key: "out_proj") public var outProj: Linear
    @ModuleInfo(key: "rel_pos_bias") public var relPosBias: Embedding
    @ParameterInfo(key: "r_update") public var rUpdate: MLXArray
    @ParameterInfo(key: "r_reset") public var rReset: MLXArray
    @ParameterInfo(key: "r_scale") public var rScale: MLXArray

    public convenience init(hiddenSize: Int, numHeads: Int, numBuckets: Int) throws(BasaltError) {
        guard hiddenSize > 0, numHeads > 0, hiddenSize % numHeads == 0, numBuckets > 0 else {
            throw .invalidRequestStructure(details: "self-supervised speech: invalid WavLM attention dimensions")
        }
        self.init(validatedHiddenSize: hiddenSize, numHeads: numHeads, numBuckets: numBuckets)
    }

    init(validatedHiddenSize hiddenSize: Int, numHeads: Int, numBuckets: Int) {
        let dim = hiddenSize / numHeads
        self.hiddenSize = hiddenSize
        self.numHeads = numHeads
        self.headDim = dim
        self.numBuckets = numBuckets
        self._qProj.wrappedValue = Linear(hiddenSize, hiddenSize)
        self._kProj.wrappedValue = Linear(hiddenSize, hiddenSize)
        self._vProj.wrappedValue = Linear(hiddenSize, hiddenSize)
        self._outProj.wrappedValue = Linear(hiddenSize, hiddenSize)
        self._relPosBias.wrappedValue = Embedding(embeddingCount: numBuckets, dimensions: numHeads)
        let scale = Float(1.0 / sqrt(Double(dim)))
        self._rUpdate.wrappedValue = MLXRandom.normal([1, numHeads, 1, dim], scale: scale).asType(.float32)
        self._rReset.wrappedValue = MLXRandom.normal([1, numHeads, 1, dim], scale: scale).asType(.float32)
        self._rScale.wrappedValue = MLXArray.ones([1, numHeads, 1, 1], dtype: .float32) * Float(0.5)
        super.init()
        eval(self)
    }

    public static func relativePositionBuckets(
        length: Int,
        numBuckets: Int,
        maxDistance: Int = 128
    ) -> MLXArray {
        let clampedBuckets = max(1, numBuckets)
        var table: [Int32] = []
        table.reserveCapacity(length * length)
        let half = clampedBuckets / 2
        let maxExact = max(1, half / 2)
        let logDenom = log(Double(max(maxDistance, maxExact + 1)) / Double(maxExact))
        for queryIdx in 0 ..< length {
            for keyIdx in 0 ..< length {
                if clampedBuckets == 1 {
                    table.append(0)
                    continue
                }
                let rel = keyIdx - queryIdx
                let offset = rel > 0 ? half : 0
                let dist = abs(rel)
                let bucket: Int
                if dist < maxExact || half <= maxExact {
                    bucket = offset + min(dist, max(0, half - 1))
                } else {
                    let ratio = log(Double(dist) / Double(maxExact)) / logDenom
                    let scaled = maxExact + Int(ratio * Double(half - maxExact))
                    bucket = offset + min(scaled, half - 1)
                }
                table.append(Int32(min(max(bucket, 0), clampedBuckets - 1)))
            }
        }
        return MLXArray(table, [length, length])
    }

    public func attentionLogits(_ x: MLXArray, applyGatedRelPosBias: Bool = true) -> MLXArray {
        let x32 = x.asType(.float32)
        let batch = x32.dim(0)
        let frames = x32.dim(1)
        let q = qProj(x32).reshaped(batch, frames, numHeads, headDim).transposed(0, 2, 1, 3)
        let k = kProj(x32).reshaped(batch, frames, numHeads, headDim).transposed(0, 2, 1, 3)
        let scale = Float(1.0 / sqrt(Double(headDim)))
        let rawScores = matmul(q, k.transposed(0, 1, 3, 2)) * scale
        guard applyGatedRelPosBias else { return rawScores }
        let buckets = Self.relativePositionBuckets(length: frames, numBuckets: numBuckets)
        let baseBias = relPosBias(buckets).asType(.float32).transposed(2, 0, 1).expandedDimensions(axis: 0)
        let updateGate = MLX.sigmoid(sum(q * rUpdate, axis: -1, keepDims: true))
        let resetGate = MLX.sigmoid(sum(q * rReset, axis: -1, keepDims: true))
        let gateScale = MLXArray(Float(2.0), dtype: .float32)
            + updateGate * (resetGate * rScale - MLXArray(Float(1.0), dtype: .float32))
        return rawScores + gateScale * baseBias
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let x32 = x.asType(.float32)
        let batch = x32.dim(0)
        let frames = x32.dim(1)
        let v = vProj(x32).reshaped(batch, frames, numHeads, headDim).transposed(0, 2, 1, 3)
        let scores = attentionLogits(x32, applyGatedRelPosBias: true)
        let probs = MLX.softmax(scores, axis: -1, precise: true)
        let context = matmul(probs, v).transposed(0, 2, 1, 3).reshaped(batch, frames, hiddenSize)
        return outProj(context)
    }
}

final class SelfSupervisedTransformerBlock: Module {
    @ModuleInfo(key: "attn_norm") var attnNorm: LayerNorm
    @ModuleInfo(key: "std_attn") var standardAttn: StandardSpeechAttention?
    @ModuleInfo(key: "wavlm_attn") var wavLMAttn: WavLMGatedRelPosAttention?
    @ModuleInfo(key: "ffn_norm") var ffnNorm: LayerNorm
    @ModuleInfo(key: "fc1") var fc1: Linear
    @ModuleInfo(key: "fc2") var fc2: Linear

    init(validated config: SelfSupervisedSpeechConfig) {
        self._attnNorm.wrappedValue = LayerNorm(dimensions: config.hiddenSize)
        if config.variant == .wavLM {
            self._standardAttn.wrappedValue = nil
            self._wavLMAttn.wrappedValue = WavLMGatedRelPosAttention(
                validatedHiddenSize: config.hiddenSize,
                numHeads: config.numHeads,
                numBuckets: config.gatedRelPosBuckets
            )
        } else {
            self._standardAttn.wrappedValue = StandardSpeechAttention(
                hiddenSize: config.hiddenSize,
                numHeads: config.numHeads
            )
            self._wavLMAttn.wrappedValue = nil
        }
        self._ffnNorm.wrappedValue = LayerNorm(dimensions: config.hiddenSize)
        self._fc1.wrappedValue = Linear(config.hiddenSize, config.hiddenSize * 4)
        self._fc2.wrappedValue = Linear(config.hiddenSize * 4, config.hiddenSize)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let normed = attnNorm(x)
        let attnOut: MLXArray
        if let wavLMAttn {
            attnOut = wavLMAttn(normed)
        } else if let standardAttn {
            attnOut = standardAttn(normed)
        } else {
            attnOut = normed
        }
        let afterAttn = x + attnOut
        return afterAttn + fc2(MLXNN.gelu(fc1(ffnNorm(afterAttn))))
    }
}

public final class SelfSupervisedSpeechModel: Module {
    public let config: SelfSupervisedSpeechConfig
    @ModuleInfo(key: "feature_encoder") public var featureEncoder: WaveformConvFeatureEncoder
    @ModuleInfo(key: "quantizer") public var quantizer: GumbelProductQuantizer?
    @ModuleInfo(key: "target_proj") public var targetProj: Linear?
    @ModuleInfo(key: "context_proj") public var contextProj: Linear?
    @ModuleInfo(key: "cluster_head") public var clusterHead: Linear?
    @ModuleInfo(key: "pos_conv") public var posConv: Conv1d
    @ModuleInfo(key: "encoder_norm") public var encoderNorm: LayerNorm
    @ModuleInfo(key: "layers") var layers: [SelfSupervisedTransformerBlock]
    @ParameterInfo(key: "mask_embedding") public var maskEmbedding: MLXArray

    public init(config: SelfSupervisedSpeechConfig, seed: UInt64 = 816) throws(BasaltError) {
        let valid = try config.validated()
        self.config = valid
        let key = MLXRandom.RandomState(seed: seed)
        let built = withRandomState(key) {
            let fe = WaveformConvFeatureEncoder(validated: valid)
            let q: GumbelProductQuantizer? = valid.variant == .wav2Vec2
                ? GumbelProductQuantizer(
                    validatedInputDim: valid.convChannels,
                    numGroups: valid.numCodebookGroups,
                    numEntries: valid.numCodebookEntries,
                    hiddenSize: valid.hiddenSize
                )
                : nil
            let tProj: Linear? = valid.variant == .wav2Vec2 ? Linear(valid.hiddenSize, valid.hiddenSize) : nil
            let cProj: Linear? = valid.variant == .wav2Vec2 ? Linear(valid.hiddenSize, valid.hiddenSize) : nil
            let cHead: Linear? = valid.variant == .wav2Vec2 ? nil : Linear(valid.hiddenSize, valid.numClusterTargets)
            let pos = Conv1d(
                inputChannels: valid.hiddenSize,
                outputChannels: valid.hiddenSize,
                kernelSize: 3,
                stride: 1,
                padding: 1
            )
            let norm = LayerNorm(dimensions: valid.hiddenSize)
            var blocks: [SelfSupervisedTransformerBlock] = []
            blocks.reserveCapacity(valid.numLayers)
            for _ in 0 ..< valid.numLayers {
                blocks.append(SelfSupervisedTransformerBlock(validated: valid))
            }
            let maskEmb = MLXRandom.normal([1, 1, valid.hiddenSize], scale: 0.02).asType(.float32)
            return (fe, q, tProj, cProj, cHead, pos, norm, blocks, maskEmb)
        }
        self._featureEncoder.wrappedValue = built.0
        self._quantizer.wrappedValue = built.1
        self._targetProj.wrappedValue = built.2
        self._contextProj.wrappedValue = built.3
        self._clusterHead.wrappedValue = built.4
        self._posConv.wrappedValue = built.5
        self._encoderNorm.wrappedValue = built.6
        self._layers.wrappedValue = built.7
        self._maskEmbedding.wrappedValue = built.8
        super.init()
        eval(self)
    }

    public func encode(
        waveform: MLXArray,
        frameMask: MLXArray? = nil
    ) -> (context: MLXArray, convFeatures: MLXArray) {
        let convFeatures = featureEncoder.extractConvFeatures(waveform)
        var hidden = featureEncoder.project(convFeatures)
        if let frameMask {
            let mask3D = frameMask.asType(.bool).expandedDimensions(axis: -1)
            hidden = MLX.which(mask3D, broadcast(maskEmbedding, to: hidden.shape), hidden)
        }
        hidden = hidden + MLXNN.gelu(posConv(hidden))
        for layer in layers {
            hidden = layer(hidden)
        }
        return (context: encoderNorm(hidden), convFeatures: convFeatures)
    }

    public func clusterLogits(waveform: MLXArray, frameMask: MLXArray? = nil) -> MLXArray? {
        guard let clusterHead else { return nil }
        let encoded = encode(waveform: waveform, frameMask: frameMask)
        return clusterHead(encoded.context).asType(.float32)
    }

    public static func cosineSimilarity(_ lhs: MLXArray, _ rhs: MLXArray) -> MLXArray {
        let a32 = lhs.asType(.float32)
        let b32 = rhs.asType(.float32)
        let eps = MLXArray(Float(1e-12), dtype: .float32)
        let aNorm = sqrt(maximum(sum(a32 * a32, axis: -1, keepDims: true), eps))
        let bNorm = sqrt(maximum(sum(b32 * b32, axis: -1, keepDims: true), eps))
        return sum((a32 / aNorm) * (b32 / bNorm), axis: -1)
    }

    public static func contrastiveInfoNCELoss(
        predicted: MLXArray,
        positive: MLXArray,
        negatives: MLXArray,
        temperature: Float
    ) -> MLXArray {
        let temp = MLXArray(max(temperature, Float(1e-5)), dtype: .float32)
        let posSim = cosineSimilarity(predicted, positive).expandedDimensions(axis: -1)
        let predExp = predicted.expandedDimensions(axis: -2)
        let negSim = cosineSimilarity(predExp, negatives)
        let logits = concatenated([posSim, negSim], axis: -1) / temp
        return MLX.logSumExp(logits, axis: -1) - logits[.ellipsis, 0]
    }

    public func wav2Vec2Objective(
        waveform: MLXArray,
        frameMask: MLXArray,
        negativeIndices: MLXArray,
        gumbelNoise: MLXArray? = nil
    ) -> [MLXArray] {
        guard let quantizer, let targetProj, let contextProj else {
            let zero = MLXArray(Float(0), dtype: .float32)
            return [zero, zero, zero, zero]
        }
        let encoded = encode(waveform: waveform, frameMask: frameMask)
        let qOut = quantizer(
            encoded.convFeatures,
            temperature: config.gumbelTemperature,
            gumbelNoise: gumbelNoise
        )
        let predicted = contextProj(encoded.context)
        let targets = targetProj(qOut.quantized)
        let batch = targets.dim(0)
        let frames = targets.dim(1)
        let negCount = negativeIndices.dim(2)
        let dim = targets.dim(2)
        let flatIdx = stopGradient(negativeIndices.reshaped(batch, frames * negCount, 1))
        let negTargets = MLX.takeAlong(targets, flatIdx, axis: 1).reshaped(batch, frames, negCount, dim)
        let perFrame = Self.contrastiveInfoNCELoss(
            predicted: predicted,
            positive: targets,
            negatives: negTargets,
            temperature: config.contrastiveTemperature
        )
        let maskF = frameMask.asType(.float32)
        let denom = maximum(sum(maskF), MLXArray(Float(1), dtype: .float32))
        let contrastive = sum(perFrame * maskF) / denom
        let total = contrastive + MLXArray(config.diversityWeight, dtype: .float32) * qOut.diversityLoss
        return [
            total,
            stopGradient(contrastive),
            stopGradient(qOut.diversityLoss),
            stopGradient(qOut.perplexity),
        ]
    }

    public func maskedClusterObjective(
        waveform: MLXArray,
        frameMask: MLXArray,
        clusterTargets: MLXArray
    ) -> [MLXArray] {
        guard let clusterHead else {
            let zero = MLXArray(Float(0), dtype: .float32)
            return [zero, zero, zero, zero]
        }
        let encoded = encode(waveform: waveform, frameMask: frameMask)
        let logits = clusterHead(encoded.context).asType(.float32)
        let lse = MLX.logSumExp(logits, axis: -1)
        let targetLogits = MLX.takeAlong(
            logits,
            stopGradient(clusterTargets.expandedDimensions(axis: -1)),
            axis: -1
        ).squeezed(axis: -1)
        let perFrame = lse - targetLogits
        let maskF = frameMask.asType(.float32)
        let denom = maximum(sum(maskF), MLXArray(Float(1), dtype: .float32))
        let loss = sum(perFrame * maskF) / denom
        let zero = MLXArray(Float(0), dtype: .float32)
        return [loss, stopGradient(loss), zero, zero]
    }
}
