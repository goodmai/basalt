import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXVLM
import BasaltCore

package final class MuseGlimmerPatchEmbedder: Module {
    @ModuleInfo(key: "patch_embedding") var patchEmbedding: Linear
    @ModuleInfo(key: "position_embedding_table") var positionEmbeddingTable: Embedding
    let side: Int
    let useIJPosEncoding: Bool

    package init(_ config: MuseGlimmerVisionConfiguration, useIJPosEncoding: Bool = false) {
        let patchDim = config.patchTemporal * 3 * config.patchSize * config.patchSize
        self._patchEmbedding.wrappedValue = Linear(patchDim, config.hiddenSize, bias: false)
        self._positionEmbeddingTable.wrappedValue = Embedding(
            embeddingCount: config.positionEmbeddingHeight * config.positionEmbeddingWidth,
            dimensions: config.hiddenSize
        )
        self.side = config.positionEmbeddingHeight
        self.useIJPosEncoding = useIJPosEncoding
        super.init()
    }

    package func callAsFunction(_ pixelValues: MLXArray, grid: [THW]) -> MLXArray {
        let embeddings = patchEmbedding(pixelValues)
        let positions = MuseGlimmerVisionMath.interpolatedPositions(
            grid: grid,
            side: side,
            useIJPosEncoding: useIJPosEncoding
        ) {
            positionEmbeddingTable($0)
        }.asType(embeddings.dtype)
        return embeddings + positions
    }
}

package final class MuseGlimmerVisionAttention: Module {
    @ModuleInfo(key: "q_proj") var queryProj: Linear
    @ModuleInfo(key: "k_proj") var keyProj: Linear
    @ModuleInfo(key: "v_proj") var valueProj: Linear
    @ModuleInfo(key: "proj") var outputProj: Linear

    let heads: Int
    let scale: Float

    package init(_ config: MuseGlimmerVisionConfiguration) {
        self.heads = config.attentionHeads
        let headDim = config.hiddenSize / config.attentionHeads
        self.scale = pow(Float(headDim), -0.5)
        self._queryProj.wrappedValue = Linear(config.hiddenSize, config.hiddenSize, bias: true)
        self._keyProj.wrappedValue = Linear(config.hiddenSize, config.hiddenSize, bias: true)
        self._valueProj.wrappedValue = Linear(config.hiddenSize, config.hiddenSize, bias: true)
        self._outputProj.wrappedValue = Linear(config.hiddenSize, config.hiddenSize, bias: true)
        super.init()
    }

    package func callAsFunction(_ hiddenStates: MLXArray, splitPoints: [Int], cos: MLXArray, sin: MLXArray) -> MLXArray {
        let length = hiddenStates.dim(0)
        var q = queryProj(hiddenStates).reshaped(1, length, heads, -1)
        var k = keyProj(hiddenStates).reshaped(1, length, heads, -1)
        let v = valueProj(hiddenStates).reshaped(1, length, heads, -1)

        let cosExp = expandedDimensions(expandedDimensions(cos, axis: 0), axis: 2)
        let sinExp = expandedDimensions(expandedDimensions(sin, axis: 0), axis: 2)
        q = (q.asType(.float32) * cosExp + MuseGlimmerVisionMath.rotateHalf(q).asType(.float32) * sinExp).asType(q.dtype)
        k = (k.asType(.float32) * cosExp + MuseGlimmerVisionMath.rotateHalf(k).asType(.float32) * sinExp).asType(k.dtype)

        let queries = q.transposed(0, 2, 1, 3)
        let keys = k.transposed(0, 2, 1, 3)
        let values = v.transposed(0, 2, 1, 3)

        let output: MLXArray
        if splitPoints.isEmpty {
            output = MuseGlimmerVisionMath.fusedSDPA(queries, keys, values, scale: scale)
        } else {
            let qs = split(queries, indices: splitPoints, axis: 2)
            let ks = split(keys, indices: splitPoints, axis: 2)
            let vs = split(values, indices: splitPoints, axis: 2)
            output = concatenated(
                (0 ..< qs.count).map { MuseGlimmerVisionMath.fusedSDPA(qs[$0], ks[$0], vs[$0], scale: scale) },
                axis: 2
            )
        }
        return outputProj(output.transposed(0, 2, 1, 3).reshaped(length, -1))
    }
}

package final class MuseGlimmerVisionMLP: Module, UnaryLayer {
    @ModuleInfo(key: "fc1") var fc1: Linear
    @ModuleInfo(key: "fc2") var fc2: Linear

    package init(_ config: MuseGlimmerVisionConfiguration) {
        self._fc1.wrappedValue = Linear(config.hiddenSize, config.intermediateSize, bias: true)
        self._fc2.wrappedValue = Linear(config.intermediateSize, config.hiddenSize, bias: true)
        super.init()
    }

    package func callAsFunction(_ x: MLXArray) -> MLXArray {
        fc2(MLXNN.gelu(fc1(x)))
    }
}

package final class MuseGlimmerVisionBlock: Module {
    @ModuleInfo(key: "norm1") var norm1: LayerNorm
    @ModuleInfo(key: "norm2") var norm2: LayerNorm
    @ModuleInfo(key: "attn") var attention: MuseGlimmerVisionAttention
    @ModuleInfo var mlp: MuseGlimmerVisionMLP

    package init(_ config: MuseGlimmerVisionConfiguration) {
        self._norm1.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: config.layerNormEps)
        self._norm2.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: config.layerNormEps)
        self._attention.wrappedValue = MuseGlimmerVisionAttention(config)
        self._mlp.wrappedValue = MuseGlimmerVisionMLP(config)
        super.init()
    }

    package func callAsFunction(_ x: MLXArray, splitPoints: [Int], cos: MLXArray, sin: MLXArray) -> MLXArray {
        let h = x + attention(norm1(x), splitPoints: splitPoints, cos: cos, sin: sin)
        return h + mlp(norm2(h))
    }
}

package final class MuseGlimmerVisionTower: Module {
    @ModuleInfo(key: "patch_embedder") var patchEmbedder: MuseGlimmerPatchEmbedder
    @ModuleInfo(key: "ln_pre") var lnPre: LayerNorm
    @ModuleInfo var layers: [MuseGlimmerVisionBlock]
    @ModuleInfo(key: "ln_post") var lnPost: LayerNorm

    let config: MuseGlimmerVisionConfiguration
    let visionMetadata: MuseGlimmerVisionMetadata
    private let ropeSpatialDim: Int

    package init(
        _ config: MuseGlimmerVisionConfiguration,
        visionMetadata: MuseGlimmerVisionMetadata = MuseGlimmerVisionMetadata()
    ) {
        self.config = config
        self.visionMetadata = visionMetadata
        self._patchEmbedder.wrappedValue = MuseGlimmerPatchEmbedder(
            config,
            useIJPosEncoding: visionMetadata.useIJPosEncoding
        )
        self._lnPre.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: config.layerNormEps)
        self._layers.wrappedValue = (0 ..< config.hiddenLayers).map { _ in MuseGlimmerVisionBlock(config) }
        self._lnPost.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: config.layerNormEps)
        self.ropeSpatialDim = (config.hiddenSize / config.attentionHeads) / 2
        super.init()
    }

    private func rotary(_ positionIds: MLXArray) -> (MLXArray, MLXArray) {
        let exponent = MLXArray(stride(from: 0, to: ropeSpatialDim, by: 2)).asType(.float32) / Float(ropeSpatialDim)
        let inverseFreq = 1.0 / pow(MLXArray(config.ropeTheta), exponent)
        let freqW = expandedDimensions(positionIds[0..., 0].asType(.float32), axis: -1) * expandedDimensions(inverseFreq, axis: 0)
        let freqH = expandedDimensions(positionIds[0..., 1].asType(.float32), axis: -1) * expandedDimensions(inverseFreq, axis: 0)
        let freqs = concatenated([freqW, freqH, freqW, freqH], axis: -1)
        return (cos(freqs), sin(freqs))
    }

    func preflight(
        _ pixelValues: MLXArray,
        grid: [THW],
        isVideo: Bool = false
    ) throws -> (pool: Int, plan: MuseGlimmerVisionMath.VisionGridPlan) {
        let pool = isVideo ? try visionMetadata.validated().videoPoolFactor : 1
        let plan = try MuseGlimmerVisionMath.validateVisionInput(
            pixelValues: pixelValues,
            grid: grid,
            config: config,
            spatialPoolFactor: pool
        )
        return (pool, plan)
    }

    package func callAsFunction(_ pixelValues: MLXArray, grid: [THW], isVideo: Bool = false) throws -> MLXArray {
        let (pool, _) = try preflight(pixelValues, grid: grid, isVideo: isVideo)
        return try encodeValidated(pixelValues, grid: grid, pool: pool)
    }

    package func encodeValidated(_ pixelValues: MLXArray, grid: [THW], pool: Int) throws -> MLXArray {
        let fullSplit = Array(MuseGlimmerVisionMath.cuSeqlens(grid).dropFirst().dropLast())
        let (windowIndex, windowBounds) = MuseGlimmerVisionMath.windowIndex(grid, windowSize: config.positionEmbeddingHeight)
        let windowSplit = Array(windowBounds.dropFirst().dropLast())

        var hidden = lnPre(patchEmbedder(pixelValues, grid: grid))
        var positions = MuseGlimmerVisionMath.positionIds(grid)
        if let windowIndex {
            hidden = hidden[windowIndex]
            positions = positions[windowIndex]
        }
        let (cosVal, sinVal) = rotary(positions)
        for (index, block) in layers.enumerated() {
            let splitPoints = config.layerTypes[index] == "full_attention" ? fullSplit : windowSplit
            hidden = block(hidden, splitPoints: splitPoints, cos: cosVal, sin: sinVal)
        }
        if let windowIndex {
            hidden = hidden[argSort(windowIndex, axis: 0)]
        }
        return try MuseGlimmerVisionMath.pixelShuffle(
            lnPost(hidden),
            grid: grid,
            mergeSize: config.mergeSize,
            spatialPoolFactor: pool
        )
    }
}

package final class MuseGlimmerVisionAdapter: Module, UnaryLayer {
    @ModuleInfo(key: "fc1") var fc1: Linear
    @ModuleInfo(key: "fc2") var fc2: Linear

    package init(_ config: MuseGlimmerConfiguration) {
        self._fc1.wrappedValue = Linear(config.outHiddenSize, config.projectorHiddenSize, bias: false)
        self._fc2.wrappedValue = Linear(config.projectorHiddenSize, config.projectorHiddenSize, bias: false)
        super.init()
    }

    package func callAsFunction(_ x: MLXArray) -> MLXArray {
        MLXNN.gelu(fc2(MLXNN.gelu(fc1(x))))
    }
}

public final class MuseGlimmerVLM: Module, VLMModel, KVCacheDimensionProvider, LoRAModel {
    @ModuleInfo(key: "language_model") public var languageModel: MuseGlimmerTextModel
    @ModuleInfo(key: "vision_tower") var visionTower: MuseGlimmerVisionTower
    @ModuleInfo(key: "vision_adapter") var visionAdapter: MuseGlimmerVisionAdapter
    @ModuleInfo(key: "vision_projection") var visionProjection: Linear
    @ModuleInfo(key: "perception_emb_norm") var perceptionEmbNorm: MuseGlimmerScalelessRMSNorm

    public let config: MuseGlimmerConfiguration
    public let visionMetadata: MuseGlimmerVisionMetadata

    public var vocabularySize: Int { config.vocabularySize }
    public var kvHeads: [Int] { languageModel.kvHeads }
    public var loraLayers: [Module] { languageModel.loraLayers }
    public var toolCallFormat: ToolCallFormat? { .atem }
    public var reasoningConfig: ReasoningConfig? { languageModel.reasoningConfig }

    public init(
        _ config: MuseGlimmerConfiguration,
        visionMetadata: MuseGlimmerVisionMetadata = MuseGlimmerVisionMetadata()
    ) {
        self.config = config
        self.visionMetadata = visionMetadata
        self._languageModel.wrappedValue = MuseGlimmerTextModel(config.textConfiguration)
        self._visionTower.wrappedValue = MuseGlimmerVisionTower(
            config.visionConfiguration,
            visionMetadata: visionMetadata
        )
        self._visionAdapter.wrappedValue = MuseGlimmerVisionAdapter(config)
        self._visionProjection.wrappedValue = Linear(config.projectorHiddenSize, config.textConfiguration.hiddenSize, bias: false)
        self._perceptionEmbNorm.wrappedValue = MuseGlimmerScalelessRMSNorm(eps: config.textConfiguration.rmsNormEps)
        super.init()
    }
}

extension MuseGlimmerVLM {
    public func prepare() throws {
        try languageModel.prepare()
    }

    public func newCache(parameters: GenerateParameters?) throws -> [any KVCache] {
        try languageModel.newCache(parameters: parameters)
    }

    private func projectVision(_ pixelValues: MLXArray, grid: [THW], pool: Int) throws -> MLXArray {
        let dtype = (visionTower.patchEmbedder.patchEmbedding as? QuantizedLinear)?.scales.dtype
            ?? visionTower.patchEmbedder.patchEmbedding.weight.dtype
        let features = try visionTower.encodeValidated(pixelValues.asType(dtype), grid: grid, pool: pool)
        return perceptionEmbNorm(visionProjection(visionAdapter(features)))
    }

    package func encodeVision(_ pixelValues: MLXArray, grid: [THW], isVideo: Bool = false) throws -> MLXArray {
        let (pool, _) = try visionTower.preflight(pixelValues, grid: grid, isVideo: isVideo)
        return try projectVision(pixelValues, grid: grid, pool: pool)
    }

    private struct ValidatedMedia {
        let mask: MLXArray
        let pixels: MLXArray
        let grid: [THW]
        let pool: Int
        let count: Int
    }

    private func validateMediaSlice(
        pixels: MLXArray?,
        grid: [THW],
        placeholderId: Int,
        isVideo: Bool,
        ids: MLXArray
    ) throws -> ValidatedMedia? {
        let mask = ids .== placeholderId
        let tokenCount = mask.asType(.int32).sum().item(Int.self)
        let label = isVideo ? "Video" : "Image"
        guard let pixels else {
            guard tokenCount == 0 else {
                throw VLMError.processing("\(label) features and \(label.lowercased()) tokens do not match: tokens=\(tokenCount), features=0")
            }
            return nil
        }
        let (pool, plan) = try visionTower.preflight(pixels, grid: grid, isVideo: isVideo)
        guard tokenCount == plan.projectedTokens else {
            throw VLMError.processing("\(label) features and \(label.lowercased()) tokens do not match: tokens=\(tokenCount), features=\(plan.projectedTokens)")
        }
        return ValidatedMedia(mask: mask, pixels: pixels, grid: grid, pool: pool, count: tokenCount)
    }

    private func spliceMedia(_ media: ValidatedMedia, into embeddings: MLXArray) throws -> MLXArray {
        guard media.count > 0 else { return embeddings }
        let projected = try projectVision(media.pixels, grid: media.grid, pool: media.pool).asType(embeddings.dtype)
        let slotIndices = maximum(
            cumsum(media.mask.reshaped(-1).asType(.int32), axis: 0) - 1,
            0
        ).reshaped(media.mask.shape)
        return which(media.mask[.ellipsis, .newAxis], projected.take(slotIndices, axis: 0), embeddings)
    }

    private func inputEmbeddings(
        inputIds: MLXArray,
        image: LMInput.ProcessedImage?,
        video: LMInput.ProcessedVideo?
    ) throws -> MLXArray {
        let ids = inputIds.ndim == 1 ? inputIds.expandedDimensions(axis: 0) : inputIds
        guard ids.ndim == 2 else {
            throw VLMError.processing("Muse Glimmer inputIds must be 1D or 2D, got shape \(inputIds.shape)")
        }
        let hasMedia = image != nil || video != nil
        let imageMedia = hasMedia
            ? try validateMediaSlice(pixels: image?.pixels, grid: image?.frames ?? [], placeholderId: config.imageTokenId, isVideo: false, ids: ids)
            : nil
        let videoMedia = hasMedia
            ? try validateMediaSlice(pixels: video?.pixels, grid: video?.frames ?? [], placeholderId: config.videoTokenId, isVideo: true, ids: ids)
            : nil
        var embeddings = languageModel.model.embedNorm(languageModel.model.embedTokens(ids))
        if embeddings.ndim == 2 { embeddings = embeddings.expandedDimensions(axis: 0) }
        if let imageMedia { embeddings = try spliceMedia(imageMedia, into: embeddings) }
        if let videoMedia { embeddings = try spliceMedia(videoMedia, into: embeddings) }
        return embeddings
    }

    public func prepare(_ input: LMInput, cache: [any KVCache], state: LMOutput.State?, prefill: PrefillParameters) throws -> PrepareResult {
        let converted = cache.compactMap { $0 as KVCache }
        let tokens = input.text.tokens.ndim == 1 ? input.text.tokens.expandedDimensions(axis: 0) : input.text.tokens
        let embeddings = try inputEmbeddings(inputIds: tokens, image: input.image, video: input.video)
        let totalPositions = embeddings.dim(1)
        let processed = try prefill.forEachChunk(total: totalPositions) { range in
            _ = languageModel.forward(inputs: nil, cache: converted, inputEmbedding: embeddings[0..., range, 0...])
            asyncEval(cache)
        }
        if processed > 0 { eval(cache) }
        let logits = languageModel.forward(inputs: nil, cache: converted, inputEmbedding: embeddings[0..., processed..., 0...])
        prefill.progress?(totalPositions, totalPositions)
        return .logits(LMOutput(logits: logits))
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [any KVCache]?) -> MLXArray {
        languageModel(inputs, cache: cache)
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var result = [String: MLXArray](minimumCapacity: weights.count)
        for (rawKey, value) in weights where !rawKey.contains("rotary_emb.inv_freq") {
            var key = rawKey
            if key.hasPrefix("model.language_model.") {
                key = "language_model.model." + key.dropFirst("model.language_model.".count)
            } else if key.hasPrefix("model.") {
                key = String(key.dropFirst("model.".count))
            } else if key.hasPrefix("lm_head.") {
                key = "language_model." + key
            }
            result[key] = value
        }
        return result
    }
}
