import BasaltCore
import Foundation
import MLX
import MLXNN

final class Llama4UnfoldConvolution: Module {
    let patchSize: Int
    let numChannels: Int
    @ModuleInfo(key: "linear") var linear: Linear

    init(_ config: Llama4VisionConfig) {
        self.patchSize = config.patchSize
        self.numChannels = config.numChannels
        self._linear.wrappedValue = Linear(
            config.numChannels * config.patchSize * config.patchSize,
            config.hiddenSize,
            bias: false
        )
    }

    func callAsFunction(_ pixelValues: MLXArray) -> (patches: MLXArray, gridH: Int, gridW: Int) {
        var x = pixelValues.ndim == 3 ? pixelValues[.newAxis] : pixelValues
        if x.dim(1) != numChannels, x.dim(-1) == numChannels {
            x = x.transposed(0, 3, 1, 2)
        }
        let (batch, height, width) = (x.dim(0), x.dim(2), x.dim(3))
        let (gridH, gridW) = (height / patchSize, width / patchSize)
        let (hEnd, wEnd) = (gridH * patchSize, gridW * patchSize)
        if hEnd != height || wEnd != width {
            x = x[0..., 0..., 0 ..< hEnd, 0 ..< wEnd]
        }
        let unfolded = x
            .reshaped(batch, numChannels, gridH, patchSize, gridW, patchSize)
            .transposed(0, 2, 4, 1, 3, 5)
            .reshaped(batch, gridH * gridW, numChannels * patchSize * patchSize)
        let rawDType = (linear as? QuantizedLinear)?.scales.dtype ?? linear.weight.dtype
        let dtype = rawDType.isFloatingPoint ? rawDType : unfolded.dtype
        return (linear(unfolded.asType(dtype)), gridH, gridW)
    }
}

enum Llama4VisionRoPE2D {
    static func frequencies(gridH: Int, gridW: Int, headDim: Int, ropeTheta: Float) -> (cos: MLXArray, sin: MLXArray) {
        let freqDim = max(2, headDim / 2)
        let quarter = max(1, freqDim / 2)
        let exponents = MLXArray(0 ..< quarter).asType(.float32) * Float(2.0 / Float(freqDim))
        let invFreq = MLXArray(Float(1.0), dtype: .float32) / pow(MLXArray(ropeTheta, dtype: .float32), exponents)
        let patchCount = gridH * gridW
        let cols = (0 ..< patchCount).map { Float($0 % gridW + 1) } + [Float(0)]
        let rows = (0 ..< patchCount).map { Float($0 / gridW + 1) } + [Float(0)]
        let posX = MLXArray(cols).reshaped(patchCount + 1, 1)
        let posY = MLXArray(rows).reshaped(patchCount + 1, 1)
        let anglesX = posX * invFreq.expandedDimensions(axis: 0)
        let anglesY = posY * invFreq.expandedDimensions(axis: 0)
        let angles = concatenated([anglesX, anglesY], axis: -1)
        return (cos(angles), sin(angles))
    }

    static func apply(_ x: MLXArray, cos cosTable: MLXArray, sin sinTable: MLXArray) -> MLXArray {
        let (batch, heads, seqLen, headDim) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3))
        let halfDim = headDim / 2
        let pairs = x.asType(.float32).reshaped(batch, heads, seqLen, halfDim, 2)
        let real = pairs[.ellipsis, 0]
        let imag = pairs[.ellipsis, 1]
        let c = cosTable.reshaped(1, 1, seqLen, halfDim)
        let s = sinTable.reshaped(1, 1, seqLen, halfDim)
        let rotReal = real * c - imag * s
        let rotImag = real * s + imag * c
        return stacked([rotReal, rotImag], axis: -1)
            .reshaped(batch, heads, seqLen, headDim)
            .asType(x.dtype)
    }
}

final class Llama4VisionAttention: Module {
    let numHeads: Int
    let headDim: Int
    let hiddenSize: Int
    let scale: Float

    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear

    init(_ config: Llama4VisionConfig) {
        self.numHeads = config.numAttentionHeads
        self.headDim = config.headDim
        self.hiddenSize = config.hiddenSize
        self.scale = 1.0 / Float(config.headDim).squareRoot()
        self._qProj.wrappedValue = Linear(config.hiddenSize, config.hiddenSize, bias: true)
        self._kProj.wrappedValue = Linear(config.hiddenSize, config.hiddenSize, bias: true)
        self._vProj.wrappedValue = Linear(config.hiddenSize, config.hiddenSize, bias: true)
        self._oProj.wrappedValue = Linear(config.hiddenSize, config.hiddenSize, bias: true)
    }

    func callAsFunction(_ x: MLXArray, cos: MLXArray, sin: MLXArray) -> MLXArray {
        let (batch, seqLen) = (x.dim(0), x.dim(1))
        var q = qProj(x).reshaped(batch, seqLen, numHeads, headDim).transposed(0, 2, 1, 3)
        var k = kProj(x).reshaped(batch, seqLen, numHeads, headDim).transposed(0, 2, 1, 3)
        let v = vProj(x).reshaped(batch, seqLen, numHeads, headDim).transposed(0, 2, 1, 3)
        q = Llama4VisionRoPE2D.apply(q, cos: cos, sin: sin)
        k = Llama4VisionRoPE2D.apply(k, cos: cos, sin: sin)
        let attended = MLXFast.scaledDotProductAttention(
            queries: q, keys: k, values: v, scale: scale, mask: .none
        )
        return oProj(attended.transposed(0, 2, 1, 3).reshaped(batch, seqLen, hiddenSize))
    }
}

final class Llama4VisionMLP: Module, UnaryLayer {
    @ModuleInfo(key: "fc1") var fc1: Linear
    @ModuleInfo(key: "fc2") var fc2: Linear

    init(_ config: Llama4VisionConfig) {
        self._fc1.wrappedValue = Linear(config.hiddenSize, config.intermediateSize, bias: true)
        self._fc2.wrappedValue = Linear(config.intermediateSize, config.hiddenSize, bias: true)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        fc2(gelu(fc1(x)))
    }
}

final class Llama4VisionEncoderLayer: Module {
    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: LayerNorm
    @ModuleInfo(key: "self_attn") var selfAttn: Llama4VisionAttention
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: LayerNorm
    @ModuleInfo(key: "mlp") var mlp: Llama4VisionMLP

    init(_ config: Llama4VisionConfig) {
        self._inputLayerNorm.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: config.normEps)
        self._selfAttn.wrappedValue = Llama4VisionAttention(config)
        self._postAttentionLayerNorm.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: config.normEps)
        self._mlp.wrappedValue = Llama4VisionMLP(config)
    }

    func callAsFunction(_ x: MLXArray, cos: MLXArray, sin: MLXArray) -> MLXArray {
        let h = x + selfAttn(inputLayerNorm(x), cos: cos, sin: sin)
        return h + mlp(postAttentionLayerNorm(h))
    }
}

final class Llama4VisionTransformer: Module {
    @ModuleInfo(key: "layers") var layers: [Llama4VisionEncoderLayer]

    init(_ config: Llama4VisionConfig) {
        self._layers.wrappedValue = (0 ..< config.numHiddenLayers).map { _ in Llama4VisionEncoderLayer(config) }
    }

    func callAsFunction(_ x: MLXArray, cos: MLXArray, sin: MLXArray) -> MLXArray {
        var hidden = x
        for layer in layers {
            hidden = layer(hidden, cos: cos, sin: sin)
        }
        return hidden
    }
}

final class Llama4VisionMLP2: Module, UnaryLayer {
    @ModuleInfo(key: "fc1") var fc1: Linear
    @ModuleInfo(key: "fc2") var fc2: Linear

    init(inputDim: Int, hiddenDim: Int, outputDim: Int) {
        self._fc1.wrappedValue = Linear(inputDim, hiddenDim, bias: false)
        self._fc2.wrappedValue = Linear(hiddenDim, outputDim, bias: false)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        gelu(fc2(gelu(fc1(x))))
    }
}

public final class Llama4VisionPixelShuffleMLP: Module {
    public let pixelShuffleRatio: Float
    public let shuffleFactor: Int
    @ModuleInfo(key: "mlp") var mlp: Llama4VisionMLP2

    public init(_ config: Llama4VisionConfig) {
        let factor = config.shuffleFactor
        self.pixelShuffleRatio = config.pixelShuffleRatio
        self.shuffleFactor = factor
        self._mlp.wrappedValue = Llama4VisionMLP2(
            inputDim: config.hiddenSize * factor * factor,
            hiddenDim: config.resolvedProjectorInputDim,
            outputDim: config.projectorOutputDim
        )
    }

    public func pixelShuffle(_ patchTokens: MLXArray, gridH: Int, gridW: Int) -> MLXArray {
        let (batch, channels) = (patchTokens.dim(0), patchTokens.dim(-1))
        guard shuffleFactor > 1 else { return patchTokens }
        var grid = patchTokens.reshaped(batch, gridH, gridW, channels)
        let padH = (shuffleFactor - (gridH % shuffleFactor)) % shuffleFactor
        let padW = (shuffleFactor - (gridW % shuffleFactor)) % shuffleFactor
        if padH > 0 || padW > 0 {
            grid = padded(grid, widths: [IntOrPair(0), IntOrPair((0, padH)), IntOrPair((0, padW)), IntOrPair(0)])
        }
        let (outH, outW) = ((gridH + padH) / shuffleFactor, (gridW + padW) / shuffleFactor)
        return grid
            .reshaped(batch, outH, shuffleFactor, outW, shuffleFactor, channels)
            .transposed(0, 1, 3, 2, 4, 5)
            .reshaped(batch, outH * outW, shuffleFactor * shuffleFactor * channels)
    }

    public func callAsFunction(_ patchTokens: MLXArray, gridH: Int, gridW: Int) -> MLXArray {
        mlp(pixelShuffle(patchTokens, gridH: gridH, gridW: gridW))
    }
}

public final class Llama4VisionEncoder: Module {
    public let configuration: Llama4VisionConfig
    let baseGridSide: Int
    let cachedCos: MLXArray
    let cachedSin: MLXArray

    @ModuleInfo(key: "patch_embedding") var patchEmbedding: Llama4UnfoldConvolution
    @ParameterInfo(key: "class_embedding") var classEmbedding: MLXArray
    @ParameterInfo(key: "positional_embedding_vlm") var positionalEmbedding: MLXArray
    @ModuleInfo(key: "layernorm_pre") var layerNormPre: LayerNorm
    @ModuleInfo(key: "model") var model: Llama4VisionTransformer
    @ModuleInfo(key: "layernorm_post") var layerNormPost: LayerNorm
    @ModuleInfo(key: "vision_adapter") public var visionAdapter: Llama4VisionPixelShuffleMLP

    public init(_ config: Llama4VisionConfig) {
        self.configuration = config
        self.baseGridSide = config.gridSide
        let freqs = Llama4VisionRoPE2D.frequencies(
            gridH: config.gridSide, gridW: config.gridSide, headDim: config.headDim, ropeTheta: config.ropeTheta
        )
        self.cachedCos = freqs.cos
        self.cachedSin = freqs.sin
        self._patchEmbedding.wrappedValue = Llama4UnfoldConvolution(config)
        self._classEmbedding.wrappedValue = MLXRandom.normal([config.hiddenSize], dtype: .float32) * Float(0.02)
        self._positionalEmbedding.wrappedValue = MLXRandom.normal(
            [config.gridSide * config.gridSide + 1, config.hiddenSize], dtype: .float32
        ) * Float(0.02)
        self._layerNormPre.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: config.normEps)
        self._model.wrappedValue = Llama4VisionTransformer(config)
        self._layerNormPost.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: config.normEps)
        self._visionAdapter.wrappedValue = Llama4VisionPixelShuffleMLP(config)
    }

    public func encodePatches(_ pixelValues: MLXArray) -> (patches: MLXArray, gridH: Int, gridW: Int) {
        let (patches, gridH, gridW) = patchEmbedding(pixelValues)
        let (batch, dim) = (patches.dim(0), patches.dim(-1))
        let cls = broadcast(classEmbedding.reshaped(1, 1, dim).asType(patches.dtype), to: [batch, 1, dim])
        let pos = resolvedPositionalEmbedding(gridH: gridH, gridW: gridW, dtype: patches.dtype)
        var hidden = concatenated([patches, cls], axis: 1) + pos
        hidden = layerNormPre(hidden)
        let (cosTable, sinTable) = (gridH == baseGridSide && gridW == baseGridSide)
            ? (cachedCos, cachedSin)
            : Llama4VisionRoPE2D.frequencies(
                gridH: gridH, gridW: gridW, headDim: configuration.headDim, ropeTheta: configuration.ropeTheta
            )
        hidden = model(hidden, cos: cosTable, sin: sinTable)
        hidden = layerNormPost(hidden)
        return (hidden[0..., 0 ..< (gridH * gridW), 0...], gridH, gridW)
    }

    public func callAsFunction(_ pixelValues: MLXArray) -> MLXArray {
        let encoded = encodePatches(pixelValues)
        return visionAdapter(encoded.patches, gridH: encoded.gridH, gridW: encoded.gridW)
    }

    private func resolvedPositionalEmbedding(gridH: Int, gridW: Int, dtype: DType) -> MLXArray {
        let pos2D = positionalEmbedding.ndim == 3 ? positionalEmbedding.squeezed(axis: 0) : positionalEmbedding
        let baseCount = baseGridSide * baseGridSide
        if gridH == baseGridSide, gridW == baseGridSide, pos2D.dim(0) == baseCount + 1 {
            return pos2D.asType(dtype)
        }
        let patchPos = pos2D[0 ..< baseCount, 0...].reshaped(1, baseGridSide, baseGridSide, -1).asType(.float32)
        let clsPos = pos2D[baseCount ..< (baseCount + 1), 0...].asType(.float32)
        let resized = Self.bilinearResize(patchPos, targetH: gridH, targetW: gridW).reshaped(gridH * gridW, -1)
        return concatenated([resized, clsPos], axis: 0).asType(dtype)
    }

    private static func bilinearResize(_ grid: MLXArray, targetH: Int, targetW: Int) -> MLXArray {
        let (srcH, srcW) = (grid.dim(1), grid.dim(2))
        let yCoords = MLX.clip(
            (MLXArray(0 ..< targetH).asType(.float32) + Float(0.5)) * (Float(srcH) / Float(targetH)) - Float(0.5),
            min: Float(0), max: Float(srcH - 1)
        )
        let xCoords = MLX.clip(
            (MLXArray(0 ..< targetW).asType(.float32) + Float(0.5)) * (Float(srcW) / Float(targetW)) - Float(0.5),
            min: Float(0), max: Float(srcW - 1)
        )
        let y0 = floor(yCoords).asType(.int32)
        let x0 = floor(xCoords).asType(.int32)
        let y1 = minimum(y0 + Int32(1), Int32(srcH - 1))
        let x1 = minimum(x0 + Int32(1), Int32(srcW - 1))
        let wy = (yCoords - y0.asType(.float32)).reshaped(1, targetH, 1, 1)
        let wx = (xCoords - x0.asType(.float32)).reshaped(1, 1, targetW, 1)
        let (row0, row1) = (grid.take(y0, axis: 1), grid.take(y1, axis: 1))
        let top = (Float(1) - wx) * row0.take(x0, axis: 2) + wx * row0.take(x1, axis: 2)
        let bot = (Float(1) - wx) * row1.take(x0, axis: 2) + wx * row1.take(x1, axis: 2)
        return (Float(1) - wy) * top + wy * bot
    }
}

public final class Llama4MultiModalProjector: Module, UnaryLayer {
    @ModuleInfo(key: "linear_1") public var linear1: Linear

    public init(_ visionConfig: Llama4VisionConfig, textHiddenSize: Int) {
        self._linear1.wrappedValue = Linear(visionConfig.projectorOutputDim, textHiddenSize, bias: false)
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let rawDType = (linear1 as? QuantizedLinear)?.scales.dtype ?? linear1.weight.dtype
        let dtype = rawDType.isFloatingPoint ? rawDType : x.dtype
        return linear1(x.asType(dtype))
    }
}
