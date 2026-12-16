import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXVLM

final class Llama4Attention: Module {
    let layerIdx: Int
    let isChunkedRoPE: Bool
    let numHeads: Int
    let numKVHeads: Int
    let headDim: Int
    let scale: Float
    let chunkSize: Int
    let useQKNorm: Bool
    let rmsNormEps: Float
    let attnTemperatureTuning: Bool
    let floorScale: Float
    let attnScale: Float
    let rope: RoPE?

    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear

    init(_ config: Llama4Configuration, layerIdx: Int) {
        self.layerIdx = layerIdx
        self.isChunkedRoPE = config.isRoPEChunkedLayer(layerIdx)
        self.numHeads = config.numAttentionHeads
        self.numKVHeads = config.numKeyValueHeads
        self.headDim = config.headDim
        self.scale = 1.0 / Float(config.headDim).squareRoot()
        self.chunkSize = config.attentionChunkSize
        self.useQKNorm = config.useQKNorm
        self.rmsNormEps = config.rmsNormEps
        self.attnTemperatureTuning = config.attnTemperatureTuning
        self.floorScale = config.floorScale
        self.attnScale = config.attnScale
        self.rope = isChunkedRoPE ? RoPE(dimensions: config.headDim, traditional: true, base: config.ropeTheta) : nil
        self._qProj.wrappedValue = Linear(config.hiddenSize, config.numAttentionHeads * config.headDim, bias: config.attentionBias)
        self._kProj.wrappedValue = Linear(config.hiddenSize, config.numKeyValueHeads * config.headDim, bias: config.attentionBias)
        self._vProj.wrappedValue = Linear(config.hiddenSize, config.numKeyValueHeads * config.headDim, bias: config.attentionBias)
        self._oProj.wrappedValue = Linear(config.numAttentionHeads * config.headDim, config.hiddenSize, bias: config.attentionBias)
    }

    func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: KVCache?,
        probe: (any ForwardProbe)? = nil
    ) -> MLXArray {
        let (batch, length) = (x.dim(0), x.dim(1))
        let prevOffset = cache?.offset ?? 0
        let ropeOffset = cache?.ropeOffset
        var queries = qProj(x).reshaped(batch, length, numHeads, headDim).transposed(0, 2, 1, 3)
        var keys = kProj(x).reshaped(batch, length, numKVHeads, headDim).transposed(0, 2, 1, 3)
        var values = vProj(x).reshaped(batch, length, numKVHeads, headDim).transposed(0, 2, 1, 3)

        if let rope {
            queries = applyRotaryPosition(rope, to: queries, offset: ropeOffset)
            keys = applyRotaryPosition(rope, to: keys, offset: ropeOffset)
            if useQKNorm {
                queries = l2Norm(queries)
                keys = l2Norm(keys)
            }
        } else if attnTemperatureTuning {
            let pos = MLXArray(Int32(prevOffset) ..< Int32(prevOffset + length)).asType(.float32)
            let attnMultiplier = log(floor(pos / floorScale) + 1.0) * attnScale + 1.0
            queries = (queries.asType(.float32) * attnMultiplier.reshaped(1, 1, length, 1)).asType(queries.dtype)
        }

        if let cache {
            (keys, values) = cache.update(keys: keys, values: values)
        }
        let effectiveMask = resolvedMask(
            baseMask: mask,
            qOffset: prevOffset,
            qLen: length,
            kLen: keys.dim(2),
            cache: cache
        )
        var attended = MLXFast.scaledDotProductAttention(
            queries: queries, keys: keys, values: values, scale: scale, mask: effectiveMask
        )
        if let probe {
            if let hMask = probe.headMask(layer: layerIdx) {
                let perHead = hMask.ndim == 2 ? hMask.transposed().expandedDimensions(axes: [0, 3]) : hMask.reshaped(1, -1, 1, 1)
                attended = attended * perHead.asType(attended.dtype)
            }
            probe.headOutputs(layer: layerIdx, attended)
        }
        return oProj(attended.transposed(0, 2, 1, 3).reshaped(batch, length, -1))
    }

    private func l2Norm(_ x: MLXArray) -> MLXArray {
        let fp32 = x.asType(.float32)
        let inv = rsqrt((fp32 * fp32).mean(axis: -1, keepDims: true) + rmsNormEps)
        return (fp32 * inv).asType(x.dtype)
    }

    private func resolvedMask(
        baseMask: MLXFast.ScaledDotProductAttentionMaskMode,
        qOffset: Int,
        qLen: Int,
        kLen: Int,
        cache: KVCache?
    ) -> MLXFast.ScaledDotProductAttentionMaskMode {
        guard isChunkedRoPE else { return baseMask }
        let totalLen = qOffset + qLen
        guard totalLen > 1 else { return baseMask }
        let effKLen: Int = if case .array(let arr) = baseMask { arr.dim(-1) } else { kLen }
        let chunk = Int32(max(1, chunkSize))
        let (qPos, kPos) = chunkPositions(qOffset: qOffset, qLen: qLen, kLen: effKLen, cache: cache)
        let sameChunk = (qPos / chunk) .== (kPos / chunk)
        if case .array(let arr) = baseMask {
            if arr.dtype == .bool {
                return .array(arr .&& sameChunk)
            }
            return .array(MLX.where(sameChunk, arr, MLXArray(-Float.infinity, dtype: arr.dtype)))
        }
        let allowed = sameChunk .&& (kPos .<= qPos)
        return .array(MLX.where(allowed, MLXArray(Float(0)), MLXArray(-Float.infinity)))
    }

    private func chunkPositions(
        qOffset: Int,
        qLen: Int,
        kLen: Int,
        cache: KVCache?
    ) -> (MLXArray, MLXArray) {
        let totalLen = qOffset + qLen
        let kStart = totalLen - kLen
        if let batchCache = cache as? BatchKVCache {
            let pad = MLXArray(batchCache.leftPadding.map(Int32.init)).reshaped(batchCache.leftPadding.count, 1, 1, 1)
            let qPos = MLXArray(Int32(qOffset) ..< Int32(totalLen)).reshaped(1, 1, qLen, 1) - pad
            let kPos = MLXArray(Int32(kStart) ..< Int32(totalLen)).reshaped(1, 1, 1, kLen) - pad
            return (qPos, kPos)
        }
        if let rotating = cache as? RotatingKVCache, qLen == 1 {
            let meta = rotating.metaState
            if meta.count >= 7, meta[6] == "true", let keep = Int(meta[0]), let idx = Int(meta[4]), kLen > keep {
                var positions = [Int32](repeating: 0, count: kLen)
                for slot in 0 ..< keep { positions[slot] = Int32(slot) }
                let ringLen = kLen - keep
                for slot in keep ..< kLen {
                    let age = (slot - idx + ringLen) % ringLen
                    positions[slot] = Int32(kStart + keep + age)
                }
                let qPos = MLXArray(Int32(qOffset) ..< Int32(totalLen)).reshaped(qLen, 1)
                return (qPos, MLXArray(positions).reshaped(1, kLen))
            }
        }
        let qPos = MLXArray(Int32(qOffset) ..< Int32(totalLen)).reshaped(qLen, 1)
        let kPos = MLXArray(Int32(kStart) ..< Int32(totalLen)).reshaped(1, kLen)
        return (qPos, kPos)
    }
}

final class Llama4MLP: Module, UnaryLayer {
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear

    init(hiddenSize: Int, intermediateSize: Int) {
        self._gateProj.wrappedValue = Linear(hiddenSize, intermediateSize, bias: false)
        self._upProj.wrappedValue = Linear(hiddenSize, intermediateSize, bias: false)
        self._downProj.wrappedValue = Linear(intermediateSize, hiddenSize, bias: false)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        downProj(silu(gateProj(x)) * upProj(x))
    }
}

final class Llama4SwitchGLU: Module {
    @ModuleInfo(key: "gate_proj") var gateProj: SwitchLinear
    @ModuleInfo(key: "up_proj") var upProj: SwitchLinear
    @ModuleInfo(key: "down_proj") var downProj: SwitchLinear

    init(inputDims: Int, hiddenDims: Int, numExperts: Int) {
        self._gateProj.wrappedValue = SwitchLinear(inputDims: inputDims, outputDims: hiddenDims, numExperts: numExperts, bias: false)
        self._upProj.wrappedValue = SwitchLinear(inputDims: inputDims, outputDims: hiddenDims, numExperts: numExperts, bias: false)
        self._downProj.wrappedValue = SwitchLinear(inputDims: hiddenDims, outputDims: inputDims, numExperts: numExperts, bias: false)
    }

    func callAsFunction(_ x: MLXArray, _ indices: MLXArray) -> MLXArray {
        var expanded = MLX.expandedDimensions(x, axes: [-2, -3])
        let doSort = indices.size >= 64
        var idx = indices
        var inverseOrder = MLXArray()
        if doSort { (expanded, idx, inverseOrder) = gatherSort(x: expanded, indices: indices) }
        let up = upProj(expanded, idx, sortedIndices: doSort)
        let activated = silu(gateProj(expanded, idx, sortedIndices: doSort)) * up
        var out = downProj(activated, idx, sortedIndices: doSort)
        if doSort { out = scatterUnsort(x: out, invOrder: inverseOrder, shape: indices.shape) }
        return out.squeezed(axis: -2)
    }
}

final class Llama4MoE: Module {
    let layerIdx: Int
    let topK: Int
    @ModuleInfo(key: "gate") var gate: Linear
    @ModuleInfo(key: "switch_mlp") var switchMLP: Llama4SwitchGLU
    @ModuleInfo(key: "shared_experts") var sharedExperts: Llama4MLP

    init(_ config: Llama4Configuration, layerIdx: Int) {
        self.layerIdx = layerIdx
        self.topK = max(1, min(config.numExpertsPerTok, config.numLocalExperts))
        self._gate.wrappedValue = Linear(config.hiddenSize, config.numLocalExperts, bias: false)
        self._switchMLP.wrappedValue = Llama4SwitchGLU(
            inputDims: config.hiddenSize, hiddenDims: config.intermediateSize, numExperts: config.numLocalExperts
        )
        self._sharedExperts.wrappedValue = Llama4MLP(hiddenSize: config.hiddenSize, intermediateSize: config.intermediateSize)
    }

    func callAsFunction(_ x: MLXArray, probe: (any ForwardProbe)? = nil) -> MLXArray {
        let logits = gate(x).asType(.float32)
        probe?.routerLogits(layer: layerIdx, logits)
        let masked = applyExpertMask(logits, probe: probe)
        let indices = stopGradient(argSort(-masked, axis: -1)[.ellipsis, ..<topK]).asType(.int32)
        let scores = sigmoid(takeAlong(logits, indices, axis: -1))
        probe?.routerTopK(layer: layerIdx, indices: indices, gates: scores)
        let expertOut = switchMLP(x, indices)
        let routed = (expertOut.asType(.float32) * scores.expandedDimensions(axis: -1)).sum(axis: -2).asType(x.dtype)
        return routed + sharedExperts(x)
    }

    private func applyExpertMask(_ logits: MLXArray, probe: (any ForwardProbe)?) -> MLXArray {
        guard let mask = probe?.expertMask(layer: layerIdx) else { return logits }
        return MLX.where(mask .> 0, logits, MLXArray(-Float.infinity, dtype: .float32))
    }
}

final class Llama4DecoderLayer: Module {
    let layerIdx: Int
    @ModuleInfo(key: "self_attn") var selfAttn: Llama4Attention
    @ModuleInfo(key: "mlp") var mlp: Module
    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: RMSNorm

    init(_ config: Llama4Configuration, layerIdx: Int) {
        self.layerIdx = layerIdx
        self._selfAttn.wrappedValue = Llama4Attention(config, layerIdx: layerIdx)
        if config.isMoELayer(layerIdx) {
            self._mlp.wrappedValue = Llama4MoE(config, layerIdx: layerIdx)
        } else {
            self._mlp.wrappedValue = Llama4MLP(hiddenSize: config.hiddenSize, intermediateSize: config.intermediateSizeMLP)
        }
        self._inputLayerNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self._postAttentionLayerNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
    }

    func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?, probe: (any ForwardProbe)? = nil
    ) -> MLXArray {
        let h = x + selfAttn(inputLayerNorm(x), mask: mask, cache: cache, probe: probe)
        let normed = postAttentionLayerNorm(h)
        let mlpOut: MLXArray = if let moe = mlp as? Llama4MoE {
            moe(normed, probe: probe)
        } else if let dense = mlp as? Llama4MLP {
            dense(normed)
        } else {
            preconditionFailure("Llama4DecoderLayer missing MLP module")
        }
        return h + mlpOut
    }
}

public final class Llama4ModelInner: Module {
    @ModuleInfo(key: "embed_tokens") public var embedTokens: Embedding
    @ModuleInfo(key: "layers") var layers: [Llama4DecoderLayer]
    @ModuleInfo(key: "norm") var norm: RMSNorm

    init(_ config: Llama4Configuration) {
        self._embedTokens.wrappedValue = Embedding(embeddingCount: config.vocabSize, dimensions: config.hiddenSize)
        self._layers.wrappedValue = (0 ..< config.numHiddenLayers).map { Llama4DecoderLayer(config, layerIdx: $0) }
        self._norm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
    }

    func callAsFunction(
        _ inputs: MLXArray,
        cache: [KVCache]? = nil,
        inputEmbeddings: MLXArray? = nil,
        probe: (any ForwardProbe)? = nil
    ) -> MLXArray {
        forwardHidden(inputEmbeddings ?? embedTokens(inputs), cache: cache, probe: probe)
    }

    func forwardHidden(
        _ hiddenStates: MLXArray,
        cache: [KVCache]? = nil,
        probe: (any ForwardProbe)? = nil
    ) -> MLXArray {
        var hidden = hiddenStates
        let mask = createAttentionMask(h: hidden, cache: cache?.first)
        for (idx, layer) in layers.enumerated() {
            let layerCache = cache.flatMap { idx < $0.count ? $0[idx] : nil }
            hidden = layer(hidden, mask: mask, cache: layerCache, probe: probe)
            if let probe { hidden = probe.residual(layer: idx, hidden) }
        }
        return norm(hidden)
    }
}

public final class Llama4Model: Module, LLMModel, VLMModel, KVCacheDimensionProvider, LoRAModel, BasaltProbableModel {
    public static let modelType = Llama4Configuration.modelType
    public static let supportedModelTypes = Llama4Configuration.supportedModelTypes

    public let vocabularySize: Int
    public let kvHeads: [Int]
    public let configuration: Llama4Configuration

    @ModuleInfo(key: "model") public var model: Llama4ModelInner
    @ModuleInfo(key: "lm_head") var lmHead: Linear?
    @ModuleInfo(key: "vision_model") public var visionModel: Llama4VisionEncoder?
    @ModuleInfo(key: "multi_modal_projector") public var multiModalProjector: Llama4MultiModalProjector?

    public init(_ config: Llama4Configuration) {
        self.configuration = config
        self.vocabularySize = config.vocabSize
        self.kvHeads = Array(repeating: config.numKeyValueHeads, count: config.numHiddenLayers)
        self._model.wrappedValue = Llama4ModelInner(config)
        if !config.tieWordEmbeddings {
            self._lmHead.wrappedValue = Linear(config.hiddenSize, config.vocabSize, bias: false)
        }
        if let visionConfig = config.visionConfig {
            self._visionModel.wrappedValue = Llama4VisionEncoder(visionConfig)
            self._multiModalProjector.wrappedValue = Llama4MultiModalProjector(
                visionConfig, textHiddenSize: config.hiddenSize
            )
        }
    }

    public var loraLayers: [Module] { model.layers }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        forwardWithProbe(inputs, cache: cache, probe: currentBasaltForwardProbe)
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?, inputEmbeddings: MLXArray?) -> MLXArray {
        if let inputEmbeddings {
            let embeds = inputEmbeddings.ndim == 2 ? inputEmbeddings[.newAxis] : inputEmbeddings
            return projectLogits(model.forwardHidden(embeds, cache: cache, probe: currentBasaltForwardProbe))
        }
        return forwardWithProbe(inputs, cache: cache, probe: currentBasaltForwardProbe)
    }

    public func callAsFunction(_ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?) -> LMOutput {
        LMOutput(logits: forwardWithProbe(input.tokens, cache: cache, probe: currentBasaltForwardProbe), state: state)
    }

    package func forwardWithProbe(_ inputs: MLXArray, cache: [KVCache]?, probe: (any ForwardProbe)?) -> MLXArray {
        let ids = inputs.ndim == 1 ? inputs[.newAxis] : inputs
        let hidden = model(ids, cache: cache, probe: probe ?? currentBasaltForwardProbe)
        return projectLogits(hidden)
    }

    public func prepare(
        _ input: LMInput,
        cache: [KVCache],
        state: LMOutput.State?,
        prefill: PrefillParameters
    ) throws -> PrepareResult {
        guard let image = input.image, image.pixels.size > 0 else {
            return .tokens(try BasaltChunkedPrefill.prefillAllButTail(
                model: self, input: input, cache: cache, state: state, prefill: prefill
            ))
        }
        guard (cache.first?.offset ?? 0) == 0 else {
            throw BasaltError.invalidRequestStructure(
                details: "llama4 reads image inputs only at the start of a prompt"
            )
        }
        let ids = input.text.tokens.ndim == 1 ? input.text.tokens[.newAxis] : input.text.tokens
        let features = try encodeVisionFeatures(image.pixels)
        let merged = try spliceImageEmbeddings(textIds: ids, imageEmbeddings: features)
        guard merged.dim(1) > 0 else {
            throw BasaltError.invalidRequestStructure(details: "llama4 multimodal prompt is empty")
        }
        let processed = try prefill.forEachChunk(total: merged.dim(1)) { range in
            _ = model.forwardHidden(merged[0..., range, 0...], cache: cache, probe: nil)
            asyncEval(cache)
        }
        if processed > 0 { eval(cache) }
        let hidden = model.forwardHidden(
            merged[0..., processed..., 0...], cache: cache, probe: currentBasaltForwardProbe
        )
        prefill.progress?(merged.dim(1), merged.dim(1))
        return .logits(LMOutput(logits: projectLogits(hidden[0..., (hidden.dim(1) - 1)...]), state: state))
    }

    public func newCache(parameters: GenerateParameters?) throws -> [any KVCache] {
        try (0 ..< configuration.numHiddenLayers).map { _ in
            try makeAttentionKVCache(parameters: parameters)
        }
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        let mapped = Llama4Checkpoint.sanitize(weights, config: configuration)
        FlintModel.quantizeModulesMatchingPackedWeights(in: self, weights: mapped)
        return mapped
    }

    private func projectLogits(_ hidden: MLXArray) -> MLXArray {
        lmHead?(hidden) ?? model.embedTokens.asLinear(hidden)
    }
}

extension Llama4Model {
    public convenience init(configurationData data: Data) throws {
        self.init(try JSONDecoder.json5().decode(Llama4Configuration.self, from: data).validated())
    }

    public static func registerAliases() async {
        for type in supportedModelTypes {
            await LLMTypeRegistry.shared.registerModelType(type) { data in try Llama4Model(configurationData: data) }
            await VLMTypeRegistry.shared.registerModelType(type) { data in try Llama4Model(configurationData: data) }
        }
    }

    public func encodeVision(_ pixelValues: MLXArray) throws -> MLXArray {
        guard let visionModel, let multiModalProjector else {
            throw BasaltError.invalidRequestStructure(details: "llama4 vision_model is not configured")
        }
        return multiModalProjector(visionModel(pixelValues))
    }

    package func encodeVisionFeatures(_ pixelValues: MLXArray) throws -> MLXArray {
        if pixelValues.ndim == 2, pixelValues.dim(1) == configuration.hiddenSize {
            return pixelValues
        }
        return try encodeVision(pixelValues).reshaped(-1, configuration.hiddenSize)
    }

    public func spliceImageEmbeddings(textIds: MLXArray, imageEmbeddings: MLXArray) throws -> MLXArray {
        let ids = textIds.ndim == 1 ? textIds[.newAxis] : textIds
        let imageMask = ids .== configuration.imageTokenIndex
        let hidden = model.embedTokens(MLX.where(imageMask, Int32(0), ids))
        let count = imageMask.asType(.int32).sum().item(Int.self)
        let flat = imageEmbeddings.ndim > 2
            ? imageEmbeddings.reshaped(-1, configuration.hiddenSize)
            : imageEmbeddings
        let featCount = flat.dim(0)
        guard count == featCount else {
            throw BasaltError.invalidRequestStructure(
                details: "llama4 image placeholder count (\(count)) != vision tokens (\(featCount))"
            )
        }
        guard count > 0 else { return hidden }
        let idx = maximum(cumsum(imageMask.reshaped(-1).asType(.int32), axis: 0) - 1, 0).reshaped(imageMask.shape)
        return MLX.where(imageMask[.ellipsis, .newAxis], flat.take(idx, axis: 0).asType(hidden.dtype), hidden)
    }

    public static let tinyConfigJSON = """
        {"model_type": "llama4", "image_token_index": 254,
         "text_config": {
           "model_type": "llama4_text", "vocab_size": 256, "hidden_size": 64,
           "intermediate_size": 32, "intermediate_size_mlp": 128, "num_hidden_layers": 4,
           "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
           "attention_bias": false, "rms_norm_eps": 1e-5, "rope_theta": 500000.0,
           "max_position_embeddings": 1024, "attention_chunk_size": 4,
           "no_rope_layers": [1, 1, 1, 0], "use_qk_norm": true,
           "attn_temperature_tuning": true, "floor_scale": 8192.0, "attn_scale": 0.1,
           "num_local_experts": 4, "num_experts_per_tok": 1, "interleave_moe_layer_step": 2,
           "tie_word_embeddings": false
         },
         "vision_config": {"hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1, "num_attention_heads": 2, "image_size": 28, "patch_size": 14, "pixel_shuffle_ratio": 0.5, "projector_output_dim": 64}}
        """
}
