import Foundation
import MLX
import MLXNN
import MLXLMCommon

final class DINOv2PatchEmbeddings: Module {
    @ModuleInfo(key: "projection") var projection: Conv2d

    init(_ config: DINOv2ViTConfiguration) {
        self._projection.wrappedValue = Conv2d(
            inputChannels: config.numChannels,
            outputChannels: config.hiddenSize,
            kernelSize: .init(config.patchSize),
            stride: .init(config.patchSize),
            bias: true)
    }

    func callAsFunction(_ pixelValuesNHWC: MLXArray) -> MLXArray {
        projection(pixelValuesNHWC)
    }
}

final class DINOv2ViTEmbeddings: Module {
    let config: DINOv2ViTConfiguration

    @ParameterInfo(key: "cls_token") var clsToken: MLXArray
    @ParameterInfo(key: "position_embeddings") var positionEmbeddings: MLXArray
    @ParameterInfo(key: "register_tokens") var registerTokens: MLXArray?
    @ModuleInfo(key: "patch_embeddings") var patchEmbeddings: DINOv2PatchEmbeddings

    init(_ config: DINOv2ViTConfiguration) {
        self.config = config
        self._clsToken.wrappedValue = zeros([1, 1, config.hiddenSize])
        self._positionEmbeddings.wrappedValue = zeros([1, 1 + config.baseNumPatches, config.hiddenSize])
        self._registerTokens.wrappedValue = config.numRegisterTokens > 0
            ? zeros([1, config.numRegisterTokens, config.hiddenSize])
            : nil
        self._patchEmbeddings.wrappedValue = DINOv2PatchEmbeddings(config)
    }

    func callAsFunction(_ pixelValuesNHWC: MLXArray) -> (hiddenStates: MLXArray, gridHeight: Int, gridWidth: Int) {
        let batchSize = pixelValuesNHWC.dim(0)
        let patchMap = patchEmbeddings(pixelValuesNHWC.asType(clsToken.dtype))
        let gridHeight = patchMap.dim(1)
        let gridWidth = patchMap.dim(2)
        let patches = patchMap.reshaped(batchSize, gridHeight * gridWidth, config.hiddenSize)
        let cls = broadcast(clsToken.asType(patches.dtype), to: [batchSize, 1, config.hiddenSize])
        let posEmb = interpolatedPositionEmbeddings(gridHeight: gridHeight, gridWidth: gridWidth, dtype: patches.dtype)
        let withPos = concatenated([cls, patches], axis: 1) + posEmb
        if let registerTokens {
            let regs = broadcast(
                registerTokens.asType(patches.dtype),
                to: [batchSize, registerTokens.dim(1), config.hiddenSize])
            let combined = concatenated([withPos[0..., 0 ..< 1, 0...], regs, withPos[0..., 1..., 0...]], axis: 1)
            return (combined, gridHeight, gridWidth)
        }
        return (withPos, gridHeight, gridWidth)
    }

    func interpolatedPositionEmbeddings(gridHeight: Int, gridWidth: Int, dtype: DType) -> MLXArray {
        let baseSide = config.baseGridSide
        if gridHeight == baseSide && gridWidth == baseSide {
            return positionEmbeddings.asType(dtype)
        }
        let clsPos = positionEmbeddings[0..., 0 ..< 1, 0...].asType(.float32)
        let patchPos = positionEmbeddings[0, 1..., 0...].reshaped(baseSide, baseSide, config.hiddenSize)
        let resized = VisionImageResampler.resizeHWC(patchPos, height: gridHeight, width: gridWidth, mode: .bicubic)
            .asType(.float32)
            .reshaped(1, gridHeight * gridWidth, config.hiddenSize)
        return concatenated([clsPos, resized], axis: 1).asType(dtype)
    }
}

final class DINOv2ViTAttention: Module {
    let numHeads: Int
    let headDim: Int
    let scale: Float

    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear

    init(_ config: DINOv2ViTConfiguration) {
        self.numHeads = config.numAttentionHeads
        self.headDim = config.hiddenSize / config.numAttentionHeads
        self.scale = 1.0 / sqrt(Float(headDim))
        self._qProj.wrappedValue = Linear(config.hiddenSize, config.hiddenSize, bias: config.qkvBias)
        self._kProj.wrappedValue = Linear(config.hiddenSize, config.hiddenSize, bias: config.qkvBias)
        self._vProj.wrappedValue = Linear(config.hiddenSize, config.hiddenSize, bias: config.qkvBias)
        self._oProj.wrappedValue = Linear(config.hiddenSize, config.hiddenSize, bias: true)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let batch = x.dim(0)
        let seqLen = x.dim(1)
        let q = qProj(x).reshaped(batch, seqLen, numHeads, headDim).transposed(0, 2, 1, 3)
        let k = kProj(x).reshaped(batch, seqLen, numHeads, headDim).transposed(0, 2, 1, 3)
        let v = vProj(x).reshaped(batch, seqLen, numHeads, headDim).transposed(0, 2, 1, 3)
        let out = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale, mask: .none)
        return oProj(out.transposed(0, 2, 1, 3).reshaped(batch, seqLen, numHeads * headDim))
    }
}

final class DINOv2ViTMLP: Module {
    let activation: VisionActivation

    @ModuleInfo(key: "fc1") var fc1: Linear?
    @ModuleInfo(key: "fc2") var fc2: Linear?
    @ModuleInfo(key: "weights_in") var weightsIn: Linear?
    @ModuleInfo(key: "weights_out") var weightsOut: Linear?

    init(_ config: DINOv2ViTConfiguration) {
        self.activation = config.activation
        let hidden = config.mlpHiddenSize
        if config.useSwiGLUFFN {
            self._fc1.wrappedValue = nil
            self._fc2.wrappedValue = nil
            self._weightsIn.wrappedValue = Linear(config.hiddenSize, 2 * hidden, bias: true)
            self._weightsOut.wrappedValue = Linear(hidden, config.hiddenSize, bias: true)
        } else {
            self._fc1.wrappedValue = Linear(config.hiddenSize, hidden, bias: true)
            self._fc2.wrappedValue = Linear(hidden, config.hiddenSize, bias: true)
            self._weightsIn.wrappedValue = nil
            self._weightsOut.wrappedValue = nil
        }
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        if let weightsIn, let weightsOut {
            let parts = split(weightsIn(x), parts: 2, axis: -1)
            return weightsOut(MLXNN.silu(parts[0]) * parts[1])
        }
        guard let fc1, let fc2 else { return x }
        return fc2(activation.apply(fc1(x)))
    }
}

final class DINOv2ViTLayer: Module {
    @ModuleInfo(key: "norm1") var norm1: LayerNorm
    @ModuleInfo(key: "attention") var attention: DINOv2ViTAttention
    @ModuleInfo(key: "layer_scale1") var layerScale1: DINOv3ViTLayerScale
    @ModuleInfo(key: "norm2") var norm2: LayerNorm
    @ModuleInfo(key: "mlp") var mlp: DINOv2ViTMLP
    @ModuleInfo(key: "layer_scale2") var layerScale2: DINOv3ViTLayerScale

    init(_ config: DINOv2ViTConfiguration) {
        self._norm1.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: config.layerNormEps)
        self._attention.wrappedValue = DINOv2ViTAttention(config)
        self._layerScale1.wrappedValue = DINOv3ViTLayerScale(dimensions: config.hiddenSize, initialValue: config.layerScaleValue)
        self._norm2.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: config.layerNormEps)
        self._mlp.wrappedValue = DINOv2ViTMLP(config)
        self._layerScale2.wrappedValue = DINOv3ViTLayerScale(dimensions: config.hiddenSize, initialValue: config.layerScaleValue)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var hidden = x + layerScale1(attention(norm1(x)))
        hidden = hidden + layerScale2(mlp(norm2(hidden)))
        return hidden
    }
}

final class DINOv2ViTEncoder: Module {
    @ModuleInfo(key: "layer") var layers: [DINOv2ViTLayer]

    init(_ config: DINOv2ViTConfiguration) {
        self._layers.wrappedValue = (0 ..< config.numHiddenLayers).map { _ in DINOv2ViTLayer(config) }
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var hidden = x
        for layer in layers {
            hidden = layer(hidden)
        }
        return hidden
    }
}

enum DINOv2Sanitizer {
    static func sanitize(
        _ weights: [String: MLXArray],
        config: DINOv2ViTConfiguration,
        metadata: [String: String]
    ) -> [String: MLXArray] {
        let isMLXFormat = metadata["format"] == "mlx"
        var result: [String: MLXArray] = [:]
        result.reserveCapacity(weights.count)
        for rawKey in weights.keys.sorted() {
            guard let rawValue = weights[rawKey] else { continue }
            let key = normalizedKey(rawKey)
            if shouldSkip(key: key, value: rawValue, config: config) {
                continue
            }
            let transformed = transformedWeight(key: key, value: rawValue, config: config, isMLXFormat: isMLXFormat)
            if result[key] != nil {
                result["__collision__.\(rawKey)"] = transformed
            } else {
                result[key] = transformed
            }
        }
        return result
    }

    private static func normalizedKey(_ rawKey: String) -> String {
        var key = rawKey
        if key.hasPrefix("dinov2.") {
            key = String(key.dropFirst("dinov2.".count))
        }
        while key.hasPrefix("model.") {
            key = String(key.dropFirst("model.".count))
        }
        if key.hasPrefix("layer.") {
            key = "encoder." + key
        }
        if key == "norm.weight" || key == "norm.bias" {
            key = "layernorm." + key.dropFirst("norm.".count)
        }
        if key == "embeddings.patch_embeddings.weight" || key == "embeddings.patch_embeddings.bias" {
            key = key.replacingOccurrences(of: "embeddings.patch_embeddings.", with: "embeddings.patch_embeddings.projection.")
        }
        return remapAttentionKey(key)
    }

    private static func remapAttentionKey(_ key: String) -> String {
        if key.contains(".attention.attention.query.") {
            return key.replacingOccurrences(of: ".attention.attention.query.", with: ".attention.q_proj.")
        }
        if key.contains(".attention.attention.key.") {
            return key.replacingOccurrences(of: ".attention.attention.key.", with: ".attention.k_proj.")
        }
        if key.contains(".attention.attention.value.") {
            return key.replacingOccurrences(of: ".attention.attention.value.", with: ".attention.v_proj.")
        }
        if key.contains(".attention.output.dense.") {
            return key.replacingOccurrences(of: ".attention.output.dense.", with: ".attention.o_proj.")
        }
        return key
    }

    private static func shouldSkip(key: String, value: MLXArray, config: DINOv2ViTConfiguration) -> Bool {
        key == "embeddings.mask_token"
            || (key == "embeddings.register_tokens" && config.numRegisterTokens == 0 && value.size == 0)
    }

    private static func transformedWeight(
        key: String,
        value: MLXArray,
        config: DINOv2ViTConfiguration,
        isMLXFormat: Bool
    ) -> MLXArray {
        guard key == "embeddings.patch_embeddings.projection.weight", value.ndim == 4 else {
            return value
        }
        let isAlreadyNHWC = value.dim(1) == config.patchSize
            && value.dim(2) == config.patchSize
            && value.dim(3) == config.numChannels
            && (config.patchSize != config.numChannels || isMLXFormat)
        return isAlreadyNHWC ? value : value.transposed(0, 2, 3, 1)
    }
}

public final class DINOv2ViTModel: Module, BaseLanguageModel {
    public let config: DINOv2ViTConfiguration

    @ModuleInfo(key: "embeddings") var embeddings: DINOv2ViTEmbeddings
    @ModuleInfo(key: "encoder") var encoder: DINOv2ViTEncoder
    @ModuleInfo(key: "layernorm") var layerNorm: LayerNorm

    public init(_ config: DINOv2ViTConfiguration) {
        self.config = config
        self._embeddings.wrappedValue = DINOv2ViTEmbeddings(config)
        self._encoder.wrappedValue = DINOv2ViTEncoder(config)
        self._layerNorm.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: config.layerNormEps)
    }

    public func forwardFeatures(_ pixelValuesNHWC: MLXArray) -> VisionTokenFeatures {
        let (embedded, gridHeight, gridWidth) = embeddings(pixelValuesNHWC)
        let sequenceOutput = layerNorm(encoder(embedded))
        let clsToken = sequenceOutput[0..., 0, 0...]
        let regCount = config.numRegisterTokens
        let prefixCount = 1 + regCount
        let registers: MLXArray? = regCount > 0 ? sequenceOutput[0..., 1 ..< prefixCount, 0...] : nil
        let patches = sequenceOutput[0..., prefixCount..., 0...]
        let patchGrid = patches.reshaped(pixelValuesNHWC.dim(0), gridHeight, gridWidth, config.hiddenSize)
        return VisionTokenFeatures(
            lastHiddenState: sequenceOutput,
            clsToken: clsToken,
            registerTokens: registers,
            patchTokens: patches,
            patchGrid: patchGrid,
            poolerOutput: clsToken)
    }

    public func forward(_ pixelValuesNHWC: MLXArray) -> (lastHiddenState: MLXArray, poolerOutput: MLXArray) {
        let features = forwardFeatures(pixelValuesNHWC)
        return (features.lastHiddenState, features.poolerOutput)
    }

    public func forwardPatchGrid(_ pixelValuesNHWC: MLXArray) -> MLXArray {
        forwardFeatures(pixelValuesNHWC).patchGrid
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        DINOv2Sanitizer.sanitize(weights, config: config, metadata: [:])
    }

    public func sanitize(weights: [String: MLXArray], metadata: [String: String]) -> [String: MLXArray] {
        DINOv2Sanitizer.sanitize(weights, config: config, metadata: metadata)
    }
}
