import BasaltCore
import Foundation
import MLX
import MLXNN

package final class QwenAudioJevConvSubsample: Module {
    @ModuleInfo(key: "conv") var conv: Conv1d

    package init(inChannels: Int, outChannels: Int, kernelSize: Int, stride: Int) {
        let padding = (kernelSize - 1) / 2
        self._conv.wrappedValue = Conv1d(
            inputChannels: inChannels,
            outputChannels: outChannels,
            kernelSize: kernelSize,
            stride: stride,
            padding: padding,
            bias: true
        )
        super.init()
    }

    package func callAsFunction(_ x: MLXArray) -> MLXArray {
        gelu(conv(x))
    }
}

package final class QwenAudioJevSwiGLUMLP: Module, UnaryLayer {
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear

    package init(hiddenSize: Int, intermediateSize: Int) {
        self._gateProj.wrappedValue = Linear(hiddenSize, intermediateSize, bias: false)
        self._upProj.wrappedValue = Linear(hiddenSize, intermediateSize, bias: false)
        self._downProj.wrappedValue = Linear(intermediateSize, hiddenSize, bias: false)
        super.init()
    }

    package func callAsFunction(_ x: MLXArray) -> MLXArray {
        downProj(silu(gateProj(x)) * upProj(x))
    }
}

package final class QwenAudioJevEncoderAttention: Module {
    let numHeads: Int
    let numKVHeads: Int
    let headDim: Int
    let scale: Float
    let rope: RoPE

    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear

    package init(inputDim: Int, numHeads: Int, numKVHeads: Int, headDim: Int, ropeTheta: Float) {
        self.numHeads = numHeads
        self.numKVHeads = numKVHeads
        self.headDim = headDim
        self.scale = pow(Float(headDim), -0.5)
        self.rope = RoPE(dimensions: headDim, traditional: false, base: ropeTheta)
        self._qProj.wrappedValue = Linear(inputDim, numHeads * headDim, bias: false)
        self._kProj.wrappedValue = Linear(inputDim, numKVHeads * headDim, bias: false)
        self._vProj.wrappedValue = Linear(inputDim, numKVHeads * headDim, bias: false)
        self._oProj.wrappedValue = Linear(numHeads * headDim, inputDim, bias: false)
        super.init()
    }

    package func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> MLXArray {
        let (batch, seqLen) = (x.dim(0), x.dim(1))
        let q = rope(qProj(x).reshaped(batch, seqLen, numHeads, headDim).transposed(0, 2, 1, 3))
        let k = rope(kProj(x).reshaped(batch, seqLen, numKVHeads, headDim).transposed(0, 2, 1, 3))
        let v = vProj(x).reshaped(batch, seqLen, numKVHeads, headDim).transposed(0, 2, 1, 3)
        let attended = MLXFast.scaledDotProductAttention(
            queries: q,
            keys: k,
            values: v,
            scale: scale,
            mask: mask
        )
        return oProj(attended.transposed(0, 2, 1, 3).reshaped(batch, seqLen, numHeads * headDim))
    }
}

package final class QwenAudioJevEncoderLayer: Module {
    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: RMSNorm
    @ModuleInfo(key: "self_attn") var selfAttn: QwenAudioJevEncoderAttention
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: RMSNorm
    @ModuleInfo(key: "mlp") var mlp: QwenAudioJevSwiGLUMLP

    package init(_ config: QwenAudioJevAudioConfig) {
        self._inputLayerNorm.wrappedValue = RMSNorm(dimensions: config.encoderDim, eps: config.rmsNormEps)
        self._selfAttn.wrappedValue = QwenAudioJevEncoderAttention(
            inputDim: config.encoderDim,
            numHeads: config.attentionHeads,
            numKVHeads: config.resolvedKVHeads,
            headDim: config.resolvedHeadDim,
            ropeTheta: config.ropeTheta
        )
        self._postAttentionLayerNorm.wrappedValue = RMSNorm(dimensions: config.encoderDim, eps: config.rmsNormEps)
        self._mlp.wrappedValue = QwenAudioJevSwiGLUMLP(
            hiddenSize: config.encoderDim,
            intermediateSize: config.resolvedIntermediateSize
        )
        super.init()
    }

    package init(adaptorHiddenSize: Int, config: QwenAudioJevAudioConfig) {
        let heads = config.resolvedAdaptorAttentionHeads
        self._inputLayerNorm.wrappedValue = RMSNorm(dimensions: adaptorHiddenSize, eps: config.rmsNormEps)
        self._selfAttn.wrappedValue = QwenAudioJevEncoderAttention(
            inputDim: adaptorHiddenSize,
            numHeads: heads,
            numKVHeads: heads,
            headDim: adaptorHiddenSize / heads,
            ropeTheta: config.ropeTheta
        )
        self._postAttentionLayerNorm.wrappedValue = RMSNorm(dimensions: adaptorHiddenSize, eps: config.rmsNormEps)
        self._mlp.wrappedValue = QwenAudioJevSwiGLUMLP(
            hiddenSize: adaptorHiddenSize,
            intermediateSize: config.adaptorFfnDim
        )
        super.init()
    }

    package func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> MLXArray {
        let h = x + selfAttn(inputLayerNorm(x), mask: mask)
        return h + mlp(postAttentionLayerNorm(h))
    }
}

public final class QwenAudioJevAudioEncoder: Module {
    public let config: QwenAudioJevAudioConfig

    @ModuleInfo(key: "conv1") var conv1: QwenAudioJevConvSubsample
    @ModuleInfo(key: "conv2") var conv2: QwenAudioJevConvSubsample
    @ModuleInfo(key: "layers") var layers: [QwenAudioJevEncoderLayer]
    @ModuleInfo(key: "norm") var norm: RMSNorm

    public init(_ config: QwenAudioJevAudioConfig) {
        self.config = config
        self._conv1.wrappedValue = QwenAudioJevConvSubsample(
            inChannels: config.inputSize,
            outChannels: config.resolvedConvDim,
            kernelSize: config.convKernelSize,
            stride: 2
        )
        self._conv2.wrappedValue = QwenAudioJevConvSubsample(
            inChannels: config.resolvedConvDim,
            outChannels: config.encoderDim,
            kernelSize: config.convKernelSize,
            stride: 2
        )
        self._layers.wrappedValue = (0 ..< config.numBlocks).map { _ in QwenAudioJevEncoderLayer(config) }
        self._norm.wrappedValue = RMSNorm(dimensions: config.encoderDim, eps: config.rmsNormEps)
        super.init()
    }

    public func callAsFunction(_ melFeatures: MLXArray) -> MLXArray {
        let was2D = melFeatures.ndim == 2
        let input = was2D ? melFeatures.expandedDimensions(axis: 0) : melFeatures
        var hidden = conv2(conv1(input))
        let mask = Self.attentionMask(
            seqLen: hidden.dim(1),
            blockCausalSize: config.blockCausalSize,
            windowSize: config.windowSize
        )
        for layer in layers {
            hidden = layer(hidden, mask: mask)
        }
        let normalized = norm(hidden)
        return was2D ? normalized.squeezed(axis: 0) : normalized
    }

    package static func attentionMask(
        seqLen: Int,
        blockCausalSize: Int?,
        windowSize: Int
    ) -> MLXFast.ScaledDotProductAttentionMaskMode {
        guard seqLen > 1 else { return .none }
        if let blockSize = blockCausalSize, blockSize > 0 {
            let idx = MLXArray(Int32(0) ..< Int32(seqLen))
            let blocks = MLX.floorDivide(idx, Int32(blockSize))
            var allowed = blocks[.newAxis, 0...] .<= blocks[0..., .newAxis]
            if windowSize > 0, seqLen > windowSize {
                let dist = idx[0..., .newAxis] - idx[.newAxis, 0...]
                allowed = allowed .&& (dist .< Int32(windowSize))
            }
            return .array(allowed)
        }
        if windowSize > 0, seqLen > windowSize {
            let idx = MLXArray(Int32(0) ..< Int32(seqLen))
            let windows = MLX.floorDivide(idx, Int32(windowSize))
            return .array(windows[.newAxis, 0...] .== windows[0..., .newAxis])
        }
        return .none
    }

    public static func logMelSpectrogram(
        _ samples: [Float],
        numMelBins: Int = 128
    ) throws(BasaltError) -> MLXArray {
        guard !samples.isEmpty, samples.count <= AudioChunk.maxResampledSamples, samples.allSatisfy({ $0.isFinite }) else {
            throw .invalidRequestStructure(details: "audio waveform must be non-empty, finite, and within sample bounds")
        }
        let fftSize = QwenAudioJevDecisionCore.fftSize
        let hopLength = QwenAudioJevDecisionCore.hopLength
        let bins = fftSize / 2 + 1
        let filterWeights = try QwenAudioJevDecisionCore.slaneyMelFilterbank(
            numMelBins: numMelBins,
            fftSize: fftSize
        )
        let filters = MLXArray(filterWeights, [numMelBins, bins])
        let frames = max(1, (samples.count - 1) / hopLength + 1)
        let mel = WhisperAudio.logMel(samples[...], filters: filters, frames: frames)
        return mel.asType(.float32).expandedDimensions(axis: 0)
    }
}

public final class QwenAudioJevAdaptor: Module {
    public let downsampleRate: Int
    public let encoderDim: Int
    public let useSiLU: Bool

    @ModuleInfo(key: "linear1") var linear1: Linear
    @ModuleInfo(key: "linear2") var linear2: Linear
    @ModuleInfo(key: "layers") var layers: [QwenAudioJevEncoderLayer]?

    public init(audioConfig: QwenAudioJevAudioConfig, textHiddenSize: Int) {
        self.downsampleRate = audioConfig.adaptorDownsampleRate
        self.encoderDim = audioConfig.encoderDim
        self.useSiLU = audioConfig.hiddenAct.lowercased() == "silu"
        self._linear1.wrappedValue = Linear(
            audioConfig.encoderDim * audioConfig.adaptorDownsampleRate,
            audioConfig.adaptorFfnDim,
            bias: true
        )
        self._linear2.wrappedValue = Linear(
            audioConfig.adaptorFfnDim,
            textHiddenSize,
            bias: true
        )
        self._layers.wrappedValue = audioConfig.adaptorNumLayers > 0
            ? (0 ..< audioConfig.adaptorNumLayers).map { _ in
                QwenAudioJevEncoderLayer(adaptorHiddenSize: textHiddenSize, config: audioConfig)
            }
            : nil
        super.init()
    }

    public func callAsFunction(_ encoded: MLXArray) -> MLXArray {
        let was2D = encoded.ndim == 2
        let input = was2D ? encoded.expandedDimensions(axis: 0) : encoded
        let (batch, frames) = (input.dim(0), input.dim(1))
        let rem = frames % downsampleRate
        let padded: MLXArray = rem == 0
            ? input
            : concatenated(
                [input, MLXArray.zeros([batch, downsampleRate - rem, encoderDim], dtype: input.dtype)],
                axis: 1
            )
        let stacked = padded.reshaped(batch, padded.dim(1) / downsampleRate, encoderDim * downsampleRate)
        let hidden = linear1(stacked)
        var projected = linear2(useSiLU ? silu(hidden) : gelu(hidden))
        if let layers {
            for layer in layers {
                projected = layer(projected, mask: .none)
            }
        }
        return was2D ? projected.squeezed(axis: 0) : projected
    }
}
