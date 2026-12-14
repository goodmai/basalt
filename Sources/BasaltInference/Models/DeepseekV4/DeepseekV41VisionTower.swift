import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXVLM

package final class DeepseekV41VisionEmbeddings: Module {
    let patchSize: Int
    let numChannels: Int
    let baseGridSide: Int

    @ModuleInfo(key: "patch_embedding") var patchEmbedding: Conv2d
    @ModuleInfo(key: "position_embedding") var positionEmbedding: Embedding

    package init(_ config: DeepseekV4VisionConfig) {
        self.patchSize = config.patchSize
        self.numChannels = config.numChannels
        let side = config.gridSide
        self.baseGridSide = side
        self._patchEmbedding.wrappedValue = Conv2d(
            inputChannels: config.numChannels,
            outputChannels: config.hiddenSize,
            kernelSize: IntOrPair(config.patchSize),
            stride: IntOrPair(config.patchSize),
            bias: true
        )
        self._positionEmbedding.wrappedValue = Embedding(
            embeddingCount: side * side,
            dimensions: config.hiddenSize
        )
    }

    package func callAsFunction(_ pixelValues: MLXArray) -> (embeddings: MLXArray, gridH: Int, gridW: Int) {
        var nhwc = normalizeInputRank(pixelValues)
        if nhwc.dim(-1) != numChannels, nhwc.dim(1) == numChannels {
            nhwc = nhwc.transposed(0, 2, 3, 1)
        }
        let patchMap = patchEmbedding(nhwc.asType(patchEmbedding.weight.dtype))
        let (batch, gridH, gridW) = (patchMap.dim(0), patchMap.dim(1), patchMap.dim(2))
        let flat = patchMap.reshaped(batch, gridH * gridW, -1)
        let pos = resolvedPositionEmbedding(gridH: gridH, gridW: gridW, dtype: flat.dtype)
        return (flat + pos, gridH, gridW)
    }

    private func normalizeInputRank(_ pixels: MLXArray) -> MLXArray {
        if pixels.ndim == 3 { return pixels[.newAxis] }
        if pixels.ndim == 5 { return pixels.reshaped(-1, pixels.dim(2), pixels.dim(3), pixels.dim(4)) }
        return pixels
    }

    private func resolvedPositionEmbedding(gridH: Int, gridW: Int, dtype: DType) -> MLXArray {
        let count = baseGridSide * baseGridSide
        let table = positionEmbedding(MLXArray(0 ..< count))
        if gridH == baseGridSide, gridW == baseGridSide {
            return table.reshaped(1, count, -1).asType(dtype)
        }
        let grid = table.reshaped(1, baseGridSide, baseGridSide, -1).asType(.float32)
        return Self.bilinearResize(grid, targetH: gridH, targetW: gridW)
            .reshaped(1, gridH * gridW, -1)
            .asType(dtype)
    }

    private static func bilinearResize(_ grid: MLXArray, targetH: Int, targetW: Int) -> MLXArray {
        let (srcH, srcW) = (grid.dim(1), grid.dim(2))
        let yCoords = srcH <= 1
            ? MLXArray.zeros([targetH], dtype: .float32)
            : MLX.clip((MLXArray(0 ..< targetH).asType(.float32) + Float(0.5)) * (Float(srcH) / Float(targetH)) - Float(0.5), min: Float(0), max: Float(srcH - 1))
        let xCoords = srcW <= 1
            ? MLXArray.zeros([targetW], dtype: .float32)
            : MLX.clip((MLXArray(0 ..< targetW).asType(.float32) + Float(0.5)) * (Float(srcW) / Float(targetW)) - Float(0.5), min: Float(0), max: Float(srcW - 1))
        let y0 = floor(yCoords).asType(.int32)
        let x0 = floor(xCoords).asType(.int32)
        let y1 = minimum(y0 + Int32(1), Int32(max(0, srcH - 1)))
        let x1 = minimum(x0 + Int32(1), Int32(max(0, srcW - 1)))
        let wy = (yCoords - y0.asType(.float32)).reshaped(1, targetH, 1, 1)
        let wx = (xCoords - x0.asType(.float32)).reshaped(1, 1, targetW, 1)
        let (row0, row1) = (grid.take(y0, axis: 1), grid.take(y1, axis: 1))
        let top = (Float(1) - wx) * row0.take(x0, axis: 2) + wx * row0.take(x1, axis: 2)
        let bot = (Float(1) - wx) * row1.take(x0, axis: 2) + wx * row1.take(x1, axis: 2)
        return (Float(1) - wy) * top + wy * bot
    }
}

package final class DeepseekV41VisionAttention: Module {
    let numHeads: Int
    let headDim: Int
    let hiddenSize: Int
    let scale: Float

    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "out_proj") var outProj: Linear

    package init(_ config: DeepseekV4VisionConfig) {
        self.numHeads = config.numAttentionHeads
        self.headDim = config.headDim
        self.hiddenSize = config.hiddenSize
        self.scale = pow(Float(config.headDim), -0.5)
        self._qProj.wrappedValue = Linear(config.hiddenSize, config.hiddenSize, bias: true)
        self._kProj.wrappedValue = Linear(config.hiddenSize, config.hiddenSize, bias: true)
        self._vProj.wrappedValue = Linear(config.hiddenSize, config.hiddenSize, bias: true)
        self._outProj.wrappedValue = Linear(config.hiddenSize, config.hiddenSize, bias: true)
    }

    package func callAsFunction(_ x: MLXArray) -> MLXArray {
        let (batch, length) = (x.dim(0), x.dim(1))
        let q = qProj(x).reshaped(batch, length, numHeads, headDim).transposed(0, 2, 1, 3)
        let k = kProj(x).reshaped(batch, length, numHeads, headDim).transposed(0, 2, 1, 3)
        let v = vProj(x).reshaped(batch, length, numHeads, headDim).transposed(0, 2, 1, 3)
        let attended = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale, mask: .none)
        return outProj(attended.transposed(0, 2, 1, 3).reshaped(batch, length, hiddenSize))
    }
}

package final class DeepseekV41VisionMLP: Module, UnaryLayer {
    @ModuleInfo(key: "fc1") var fc1: Linear
    @ModuleInfo(key: "fc2") var fc2: Linear

    package init(_ config: DeepseekV4VisionConfig) {
        self._fc1.wrappedValue = Linear(config.hiddenSize, config.intermediateSize, bias: true)
        self._fc2.wrappedValue = Linear(config.intermediateSize, config.hiddenSize, bias: true)
    }

    package func callAsFunction(_ x: MLXArray) -> MLXArray {
        fc2(gelu(fc1(x)))
    }
}

package final class DeepseekV41VisionEncoderLayer: Module {
    @ModuleInfo(key: "layer_norm1") var layerNorm1: LayerNorm
    @ModuleInfo(key: "self_attn") var selfAttn: DeepseekV41VisionAttention
    @ModuleInfo(key: "layer_norm2") var layerNorm2: LayerNorm
    @ModuleInfo(key: "mlp") var mlp: DeepseekV41VisionMLP

    package init(_ config: DeepseekV4VisionConfig) {
        self._layerNorm1.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: config.layerNormEps)
        self._selfAttn.wrappedValue = DeepseekV41VisionAttention(config)
        self._layerNorm2.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: config.layerNormEps)
        self._mlp.wrappedValue = DeepseekV41VisionMLP(config)
    }

    package func callAsFunction(_ x: MLXArray) -> MLXArray {
        let h = x + selfAttn(layerNorm1(x))
        return h + mlp(layerNorm2(h))
    }
}

package final class DeepseekV41VisionEncoder: Module {
    @ModuleInfo(key: "layers") var layers: [DeepseekV41VisionEncoderLayer]

    package init(_ config: DeepseekV4VisionConfig) {
        self._layers.wrappedValue = (0 ..< config.numHiddenLayers).map { _ in DeepseekV41VisionEncoderLayer(config) }
    }

    package func callAsFunction(_ x: MLXArray) -> MLXArray {
        var h = x
        for layer in layers { h = layer(h) }
        return h
    }
}

package final class DeepseekV41VisionProjector: Module {
    @ModuleInfo(key: "norm") var norm: LayerNorm
    @ModuleInfo(key: "fc1") var fc1: Linear
    @ModuleInfo(key: "fc2") var fc2: Linear

    package init(inputDim: Int, hiddenDim: Int, outputDim: Int, eps: Float) {
        self._norm.wrappedValue = LayerNorm(dimensions: inputDim, eps: eps)
        self._fc1.wrappedValue = Linear(inputDim, hiddenDim, bias: true)
        self._fc2.wrappedValue = Linear(hiddenDim, outputDim, bias: true)
    }

    package func callAsFunction(_ x: MLXArray) -> MLXArray {
        fc2(gelu(fc1(norm(x))))
    }
}

public final class DeepseekV41VisionTower: Module {
    public let configuration: DeepseekV4VisionConfig
    public let textHiddenSize: Int
    public let spatialMergeSize: Int

    @ModuleInfo(key: "embeddings") var embeddings: DeepseekV41VisionEmbeddings
    @ModuleInfo(key: "encoder") var encoder: DeepseekV41VisionEncoder
    @ModuleInfo(key: "post_layernorm") var postLayerNorm: LayerNorm
    @ModuleInfo(key: "projector") var projector: DeepseekV41VisionProjector

    public init(_ config: DeepseekV4VisionConfig, textHiddenSize: Int) {
        self.configuration = config
        self.textHiddenSize = textHiddenSize
        let merge = max(1, config.spatialMergeSize)
        self.spatialMergeSize = merge
        self._embeddings.wrappedValue = DeepseekV41VisionEmbeddings(config)
        self._encoder.wrappedValue = DeepseekV41VisionEncoder(config)
        self._postLayerNorm.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: config.layerNormEps)
        self._projector.wrappedValue = DeepseekV41VisionProjector(
            inputDim: config.hiddenSize * merge * merge,
            hiddenDim: config.projectionDim ?? textHiddenSize,
            outputDim: textHiddenSize,
            eps: config.layerNormEps
        )
    }

    public func encodePatches(_ pixelValues: MLXArray) -> (patches: MLXArray, gridH: Int, gridW: Int) {
        let embedded = embeddings(pixelValues)
        let encoded = postLayerNorm(encoder(embedded.embeddings))
        return (encoded, embedded.gridH, embedded.gridW)
    }

    public func spatialMerge(_ patchTokens: MLXArray, gridH: Int, gridW: Int) -> MLXArray {
        guard spatialMergeSize > 1 else { return patchTokens }
        let (batch, channels) = (patchTokens.dim(0), patchTokens.dim(-1))
        var grid = patchTokens.reshaped(batch, gridH, gridW, channels)
        let padH = (spatialMergeSize - (gridH % spatialMergeSize)) % spatialMergeSize
        let padW = (spatialMergeSize - (gridW % spatialMergeSize)) % spatialMergeSize
        if padH > 0 || padW > 0 {
            grid = padded(grid, widths: [IntOrPair(0), IntOrPair((0, padH)), IntOrPair((0, padW)), IntOrPair(0)])
        }
        let outH = (gridH + padH) / spatialMergeSize
        let outW = (gridW + padW) / spatialMergeSize
        return grid
            .reshaped(batch, outH, spatialMergeSize, outW, spatialMergeSize, channels)
            .transposed(0, 1, 3, 2, 4, 5)
            .reshaped(batch, outH * outW, spatialMergeSize * spatialMergeSize * channels)
    }

    public func callAsFunction(_ pixelValues: MLXArray) -> MLXArray {
        let encoded = encodePatches(pixelValues)
        let merged = spatialMerge(encoded.patches, gridH: encoded.gridH, gridW: encoded.gridW)
        return projector(merged)
    }

    package static func normalizeVisionWeights(_ weights: inout [String: MLXArray], config: DeepseekV4VisionConfig) {
        let patchKey = "vision_tower.embeddings.patch_embedding.weight"
        if let w = weights[patchKey], w.ndim == 4,
           w.dim(1) == config.numChannels, w.dim(2) == config.patchSize, w.dim(3) == config.patchSize,
           config.numChannels != config.patchSize {
            weights[patchKey] = w.transposed(0, 2, 3, 1)
        }
        let barePosKey = "vision_tower.embeddings.position_embedding"
        let weightPosKey = barePosKey + ".weight"
        if weights[weightPosKey] == nil, let rawPos = weights.removeValue(forKey: barePosKey) {
            weights[weightPosKey] = rawPos.ndim == 3 ? rawPos.squeezed(axis: 0) : rawPos
        }
    }
}

extension DeepseekV4Model: VLMModel {
    public func encodeVision(_ pixelValues: MLXArray) throws -> MLXArray {
        guard let visionTower else {
            throw BasaltError.invalidRequestStructure(details: "deepseek_v41 model has no vision_tower configured")
        }
        return visionTower(pixelValues)
    }

    public func spliceVisionEmbeddings(textIds: MLXArray, imageEmbeddings: MLXArray?) throws -> MLXArray {
        let ids = textIds.ndim == 1 ? textIds[.newAxis] : textIds
        let imageToken = Int32(configuration.resolvedImageTokenId)
        let imageMask = ids .== imageToken
        let safeIds = MLX.where(imageMask, Int32(0), ids)
        let hidden = model.embedTokens(safeIds)
        let count = imageMask.asType(.int32).sum().item(Int.self)
        let flat = imageEmbeddings.map { $0.ndim > 2 ? $0.reshaped(-1, configuration.hiddenSize) : $0 }
        let featCount = flat?.dim(0) ?? 0
        guard count == featCount else {
            throw BasaltError.invalidRequestStructure(
                details: "deepseek_v41 image placeholder count (\(count)) != vision feature tokens (\(featCount))"
            )
        }
        guard count > 0, let flat else { return hidden }
        let idx = maximum(cumsum(imageMask.reshaped(-1).asType(.int32), axis: 0) - 1, 0).reshaped(imageMask.shape)
        return which(imageMask[.ellipsis, .newAxis], flat.take(idx, axis: 0).asType(hidden.dtype), hidden)
    }

    public func prepare(
        _ input: LMInput,
        cache: [KVCache],
        state: LMOutput.State?,
        prefill: PrefillParameters
    ) throws -> PrepareResult {
        guard let image = input.image, image.pixels.size > 0 else {
            return .tokens(try BasaltChunkedPrefill.prefillAllButTail(
                model: self, input: input, cache: cache, state: state, prefill: prefill))
        }
        guard (cache.first?.offset ?? 0) == 0 else {
            throw BasaltError.invalidRequestStructure(
                details: "deepseek_v41 reads image inputs only at the start of a prompt"
            )
        }
        let ids = input.text.tokens.ndim == 1 ? input.text.tokens[.newAxis] : input.text.tokens
        let visionFeatures = image.pixels.ndim == 2
            ? image.pixels
            : try encodeVision(image.pixels).reshaped(-1, configuration.hiddenSize)
        let merged = try spliceVisionEmbeddings(textIds: ids, imageEmbeddings: visionFeatures)
        let total = merged.dim(1)
        guard total > 0 else {
            throw BasaltError.invalidRequestStructure(details: "deepseek_v41 input prompt is empty")
        }
        let processed = try prefill.forEachChunk(total: total) { range in
            _ = model.forwardHidden(merged[0..., range], tokenIDs: ids[0..., range], cache: cache, probe: nil)
            asyncEval(cache)
        }
        if processed > 0 { eval(cache) }
        let hidden = model.forwardHidden(
            merged[0..., processed...],
            tokenIDs: ids[0..., processed...],
            cache: cache,
            probe: currentBasaltForwardProbe
        )
        prefill.progress?(total, total)
        let tail = hidden[0..., (hidden.dim(1) - 1)...]
        return .logits(LMOutput(logits: projectLogits(tail), state: state))
    }

    public func prepare(_ input: LMInput, cache: [KVCache], windowSize: Int?) throws -> PrepareResult {
        try prepare(input, cache: cache, state: nil, prefill: PrefillParameters(stepSize: windowSize ?? 512))
    }

    public static let tinyV41VisionConfigJSON = """
        {"model_type": "deepseek_v41", "vocab_size": 256, "hidden_size": 64, "num_hidden_layers": 4,
         "intermediate_size": 128, "num_attention_heads": 4, "num_key_value_heads": 1, "head_dim": 32,
         "q_lora_rank": 32, "o_lora_rank": 32, "o_groups": 2,
         "sliding_window": 8, "sliding_window_pattern": 2,
         "index_topk": 6, "index_n_heads": 2, "index_head_dim": 16,
         "hc_mult": 4, "hc_sinkhorn_iters": 20, "hc_eps": 1e-6,
         "num_hash_layers": 1, "swiglu_limit": 7.0, "routed_scaling_factor": 2.5,
         "n_routed_experts": 4, "num_experts_per_tok": 2, "n_shared_experts": 1, "moe_intermediate_size": 32,
         "first_k_dense_replace": 0, "moe_layer_freq": 1, "n_group": 2, "topk_group": 1,
         "scoring_func": "sigmoid", "norm_topk_prob": true, "num_nextn_predict_layers": 1,
         "expert_dtype": "bfloat16", "image_token_id": 255,
         "rms_norm_eps": 1e-6, "rope_theta": 1000000.0, "max_position_embeddings": 1024, "tie_word_embeddings": false,
         "vision_config": {"model_type": "siglip_vision_model", "hidden_size": 32, "intermediate_size": 64,
          "num_hidden_layers": 2, "num_attention_heads": 4, "image_size": 16, "patch_size": 4,
          "num_channels": 3, "layer_norm_eps": 1e-6, "spatial_merge_size": 2}}
        """
}
