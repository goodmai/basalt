import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

final class Qwen3ASRAudioAttention: Module {
    let numHeads: Int
    let headDim: Int
    let dModel: Int
    let scale: Float

    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "out_proj") var outProj: Linear

    init(_ config: Qwen3ASRAudioConfig) {
        self.numHeads = config.encoderAttentionHeads
        self.headDim = config.headDim
        self.dModel = config.dModel
        self.scale = 1 / Float(config.headDim).squareRoot()
        self._qProj.wrappedValue = Linear(dModel, dModel, bias: true)
        self._kProj.wrappedValue = Linear(dModel, dModel, bias: true)
        self._vProj.wrappedValue = Linear(dModel, dModel, bias: true)
        self._outProj.wrappedValue = Linear(dModel, dModel, bias: true)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let batch = x.dim(0)
        let length = x.dim(1)
        let q = qProj(x).reshaped(batch, length, numHeads, headDim).transposed(0, 2, 1, 3)
        let k = kProj(x).reshaped(batch, length, numHeads, headDim).transposed(0, 2, 1, 3)
        let v = vProj(x).reshaped(batch, length, numHeads, headDim).transposed(0, 2, 1, 3)
        let attended = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale, mask: .none)
        return outProj(attended.transposed(0, 2, 1, 3).reshaped(batch, length, dModel))
    }
}

final class Qwen3ASRAudioEncoderLayer: Module {
    let activation: String

    @ModuleInfo(key: "self_attn") var selfAttn: Qwen3ASRAudioAttention
    @ModuleInfo(key: "self_attn_layer_norm") var selfAttnLayerNorm: LayerNorm
    @ModuleInfo(key: "fc1") var fc1: Linear
    @ModuleInfo(key: "fc2") var fc2: Linear
    @ModuleInfo(key: "final_layer_norm") var finalLayerNorm: LayerNorm

    init(_ config: Qwen3ASRAudioConfig) {
        self.activation = config.activationFunction
        self._selfAttn.wrappedValue = Qwen3ASRAudioAttention(config)
        self._selfAttnLayerNorm.wrappedValue = LayerNorm(dimensions: config.dModel, eps: config.layerNormEps)
        self._fc1.wrappedValue = Linear(config.dModel, config.encoderFfnDim, bias: true)
        self._fc2.wrappedValue = Linear(config.encoderFfnDim, config.dModel, bias: true)
        self._finalLayerNorm.wrappedValue = LayerNorm(dimensions: config.dModel, eps: config.layerNormEps)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let attended = x + selfAttn(selfAttnLayerNorm(x))
        let hidden = fc2(Self.activate(fc1(finalLayerNorm(attended)), kind: activation))
        return attended + hidden
    }

    static func activate(_ x: MLXArray, kind: String) -> MLXArray {
        switch kind.lowercased() {
        case "gelu_new", "gelu_pytorch_tanh":
            return MLXNN.geluApproximate(x)
        case "silu":
            return MLXNN.silu(x)
        case "relu":
            return MLXNN.relu(x)
        default:
            return MLXNN.gelu(x)
        }
    }
}

public final class Qwen3ASRAudioProjector: Module {
    let activation: String

    @ModuleInfo(key: "linear_1") public var linear1: Linear
    @ModuleInfo(key: "linear_2") public var linear2: Linear

    public init(_ config: Qwen3ASRAudioConfig) {
        self.activation = config.activationFunction
        self._linear1.wrappedValue = Linear(config.dModel, config.dModel, bias: true)
        self._linear2.wrappedValue = Linear(config.dModel, config.outputDim, bias: true)
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        linear2(Qwen3ASRAudioEncoderLayer.activate(linear1(x), kind: activation))
    }
}

public final class Qwen3ASRAudioTower: Module {
    public let config: Qwen3ASRAudioConfig

    @ModuleInfo(key: "conv2d1") var conv2d1: Conv2d
    @ModuleInfo(key: "conv2d2") var conv2d2: Conv2d
    @ModuleInfo(key: "conv2d3") var conv2d3: Conv2d
    @ModuleInfo(key: "conv_out") var convOut: Linear
    @ModuleInfo(key: "layers") var layers: [Qwen3ASRAudioEncoderLayer]
    @ModuleInfo(key: "ln_post") var lnPost: LayerNorm?
    @ModuleInfo(key: "projector") public var projector: Qwen3ASRAudioProjector

    public init(_ config: Qwen3ASRAudioConfig) {
        self.config = config
        let ch = config.downsampleHiddenSize
        self._conv2d1.wrappedValue = Conv2d(inputChannels: 1, outputChannels: ch, kernelSize: 3, stride: 2, padding: 1, bias: true)
        self._conv2d2.wrappedValue = Conv2d(inputChannels: ch, outputChannels: ch, kernelSize: 3, stride: 2, padding: 1, bias: true)
        self._conv2d3.wrappedValue = Conv2d(inputChannels: ch, outputChannels: ch, kernelSize: 3, stride: 2, padding: 1, bias: true)
        self._convOut.wrappedValue = Linear(config.convOutInputDim, config.dModel, bias: false)
        self._layers.wrappedValue = (0 ..< config.encoderLayers).map { _ in Qwen3ASRAudioEncoderLayer(config) }
        self._lnPost.wrappedValue = LayerNorm(dimensions: config.dModel, eps: config.layerNormEps)
        self._projector.wrappedValue = Qwen3ASRAudioProjector(config)
    }

    public var hasPostLayerNorm: Bool { lnPost != nil }

    public func disablePostLayerNorm() {
        guard lnPost != nil else { return }
        update(modules: ModuleChildren(values: ["ln_post": .none]))
        invalidateCompiledTraces()
    }

    public func enablePostLayerNormIfNeeded() {
        guard lnPost == nil else { return }
        update(modules: ModuleChildren(values: ["ln_post": .value(LayerNorm(dimensions: config.dModel, eps: config.layerNormEps))]))
        invalidateCompiledTraces()
    }

    public func callAsFunction(_ melFeatures: MLXArray) -> MLXArray {
        projector(encodeRaw(melFeatures))
    }

    public func encodeRaw(_ melFeatures: MLXArray) -> MLXArray {
        let mel = normalizeMelInput(melFeatures).asType(conv2d1.weight.dtype)
        let batch = mel.dim(0)
        let timeFrames = mel.dim(2)
        guard timeFrames > 0 else {
            return MLXArray.zeros([batch, 0, config.dModel], dtype: mel.dtype)
        }
        let stemTokens = runChunkedConvStem(mel, batch: batch, timeFrames: timeFrames)
        let encoded = runWindowedTransformer(stemTokens, batch: batch)
        if let lnPost {
            return lnPost(encoded)
        }
        return encoded
    }

    public static func sinusoidalPositionalEmbedding(
        length: Int,
        channels: Int,
        dtype: DType = .float32
    ) -> MLXArray {
        guard length > 0, channels > 0 else {
            return MLXArray.zeros([max(0, length), max(0, channels)], dtype: dtype)
        }
        let half = channels / 2
        let invTimescales: [Float]
        if half > 1 {
            let logIncrement = Foundation.log(10_000.0) / Double(half - 1)
            invTimescales = (0 ..< half).map { Float(Foundation.exp(-logIncrement * Double($0))) }
        } else {
            invTimescales = [1.0]
        }
        let positions = MLXArray(Array(0 ..< length).map(Float.init), [length, 1])
        let scales = MLXArray(invTimescales, [1, half])
        let scaled = positions * scales
        return concatenated([MLX.sin(scaled), MLX.cos(scaled)], axis: 1).asType(dtype)
    }

    private func normalizeMelInput(_ mel: MLXArray) -> MLXArray {
        if mel.ndim == 2 {
            let oriented = (mel.dim(0) != config.numMelBins && mel.dim(1) == config.numMelBins)
                ? mel.transposed(1, 0)
                : mel
            return oriented.expandedDimensions(axis: 0)
        }
        if mel.ndim == 3, mel.dim(1) != config.numMelBins, mel.dim(2) == config.numMelBins {
            return mel.transposed(0, 2, 1)
        }
        return mel
    }

    private func runChunkedConvStem(_ mel: MLXArray, batch: Int, timeFrames: Int) -> MLXArray {
        let chunkFrames = config.convChunkFrames
        let fullChunks = timeFrames / chunkFrames
        let remainder = timeFrames % chunkFrames
        var pieces: [MLXArray] = []
        if fullChunks > 0 {
            let fullMel = mel[0..., 0..., ..<(fullChunks * chunkFrames)]
                .reshaped(batch, config.numMelBins, fullChunks, chunkFrames)
                .transposed(0, 2, 1, 3)
                .reshaped(batch * fullChunks, config.numMelBins, chunkFrames, 1)
            let projected = runConvSubBatches(fullMel)
            let perChunkTokens = projected.dim(1)
            pieces.append(projected.reshaped(batch, fullChunks * perChunkTokens, config.dModel))
        }
        if remainder > 0 {
            let tailMel = mel[0..., 0..., (fullChunks * chunkFrames)...]
                .expandedDimensions(axis: -1)
            pieces.append(runConvBlock(tailMel))
        }
        return pieces.count == 1 ? pieces[0] : concatenated(pieces, axis: 1)
    }

    private func runConvSubBatches(_ chunks: MLXArray) -> MLXArray {
        let total = chunks.dim(0)
        let limit = max(1, config.convChunksize)
        if total <= limit {
            return runConvBlock(chunks)
        }
        var parts: [MLXArray] = []
        var start = 0
        while start < total {
            let end = min(start + limit, total)
            parts.append(runConvBlock(chunks[start ..< end]))
            start = end
        }
        return concatenated(parts, axis: 0)
    }

    private func runConvBlock(_ nhwcInput: MLXArray) -> MLXArray {
        var x = MLXNN.gelu(conv2d1(nhwcInput))
        x = MLXNN.gelu(conv2d2(x))
        x = MLXNN.gelu(conv2d3(x))
        let n = x.dim(0)
        let fOut = x.dim(1)
        let tOut = x.dim(2)
        let cOut = x.dim(3)
        let flattened = x.transposed(0, 2, 3, 1).reshaped(n, tOut, cOut * fOut)
        var projected = convOut(flattened)
        if config.scaleEmbedding {
            projected = projected * Float(config.dModel).squareRoot()
        }
        let pos = Self.sinusoidalPositionalEmbedding(length: tOut, channels: config.dModel, dtype: projected.dtype)
        return projected + pos.expandedDimensions(axis: 0)
    }

    private func runWindowedTransformer(_ tokens: MLXArray, batch: Int) -> MLXArray {
        let totalTokens = tokens.dim(1)
        let windowSize = max(1, config.windowTokenLength)
        if totalTokens <= windowSize {
            return applyLayers(tokens)
        }
        let fullWindows = totalTokens / windowSize
        let remainder = totalTokens % windowSize
        var parts: [MLXArray] = []
        if fullWindows > 0 {
            let batched = tokens[0..., ..<(fullWindows * windowSize), 0...]
                .reshaped(batch * fullWindows, windowSize, config.dModel)
            let encoded = applyLayers(batched)
                .reshaped(batch, fullWindows * windowSize, config.dModel)
            parts.append(encoded)
        }
        if remainder > 0 {
            let tail = tokens[0..., (fullWindows * windowSize)..., 0...]
            parts.append(applyLayers(tail))
        }
        return parts.count == 1 ? parts[0] : concatenated(parts, axis: 1)
    }

    private func applyLayers(_ hidden: MLXArray) -> MLXArray {
        var current = hidden
        for layer in layers {
            current = layer(current)
        }
        return current
    }
}

extension Qwen3ASRAudioTower {
    public static func sanitizeAudioTowerWeights(
        _ weights: [String: MLXArray],
        config: Qwen3ASRAudioConfig
    ) -> [String: MLXArray] {
        var canonicalized: [(String, MLXArray)] = []
        canonicalized.reserveCapacity(weights.count)
        var convShapes: [String: [Int]] = [:]
        for (rawKey, rawValue) in weights {
            let prefixedKey = rawKey.hasPrefix("audio_tower.")
                || rawKey.hasPrefix("model.")
                || rawKey.hasPrefix("thinker.")
                || rawKey.hasPrefix("multi_modal_projector.")
                ? rawKey
                : "audio_tower." + rawKey
            guard let canonical = Qwen3ASRWeightKeyMapper.canonicalize(prefixedKey),
                  canonical.hasPrefix("audio_tower.") else {
                continue
            }
            if canonical.hasPrefix("audio_tower.conv2d"), canonical.hasSuffix(".weight") {
                convShapes[canonical] = rawValue.shape
            }
            canonicalized.append((canonical, rawValue))
        }
        let checkpointIsOIHW = Qwen3ASRWeightKeyMapper.inferConv2dOIHWLayout(
            shapesByCanonicalKey: convShapes,
            audioConfig: config
        )
        var sanitized: [String: MLXArray] = [:]
        sanitized.reserveCapacity(canonicalized.count)
        for (canonical, rawValue) in canonicalized {
            var value = rawValue
            if Qwen3ASRWeightKeyMapper.needsConv2dOIHWToOHWITranspose(
                canonicalKey: canonical,
                tensorShape: value.shape,
                audioConfig: config,
                checkpointIsOIHW: checkpointIsOIHW
            ) {
                value = value.transposed(0, 2, 3, 1)
            }
            let localKey = String(canonical.dropFirst("audio_tower.".count))
            sanitized[localKey] = value
        }
        return sanitized
    }
}
