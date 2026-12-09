import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXVLM

package final class DeepseekVLV2Attention: Module {
    let numHeads: Int
    let qLoraRank: Int?
    let qkRopeHeadDim: Int
    let kvLoraRank: Int
    let vHeadDim: Int
    let qkNopeHeadDim: Int
    let qHeadDim: Int
    var scale: Float
    let rope: RoPELayer

    @ModuleInfo(key: "q_proj") var qProj: Linear?
    @ModuleInfo(key: "q_a_proj") var qAProj: Linear?
    @ModuleInfo(key: "q_a_layernorm") var qALayerNorm: RMSNorm?
    @ModuleInfo(key: "q_b_proj") var qBProj: Linear?
    @ModuleInfo(key: "o_proj") var oProj: Linear
    @ModuleInfo(key: "kv_a_proj_with_mqa") var kvAProjWithMqa: Linear
    @ModuleInfo(key: "kv_a_layernorm") var kvALayerNorm: RMSNorm
    @ModuleInfo(key: "kv_b_proj") var kvBProj: Linear

    init(_ config: DeepseekVLV2LanguageConfig) {
        self.numHeads = config.numAttentionHeads
        self.qLoraRank = (config.qLoraRank ?? 0) > 0 ? config.qLoraRank : nil
        self.qkRopeHeadDim = config.qkRopeHeadDim
        self.kvLoraRank = config.kvLoraRank
        self.vHeadDim = config.vHeadDim
        self.qkNopeHeadDim = config.qkNopeHeadDim
        self.qHeadDim = config.qHeadDim
        var computedScale = pow(Float(config.qHeadDim), -0.5)
        if let ropeScaling = config.ropeScaling {
            let mScale = ropeScaling["mscale_all_dim"]?.asFloat() ?? 0.0
            let factor = ropeScaling["factor"]?.asFloat() ?? 1.0
            if mScale != 0, factor > 1 {
                let s = 0.1 * mScale * log(factor) + 1.0
                computedScale *= s * s
            }
        }
        self.scale = computedScale
        if let rank = self.qLoraRank {
            _qAProj.wrappedValue = Linear(config.hiddenSize, rank, bias: config.attentionBias)
            _qALayerNorm.wrappedValue = RMSNorm(dimensions: rank, eps: config.rmsNormEps)
            _qBProj.wrappedValue = Linear(rank, numHeads * config.qHeadDim, bias: false)
        } else {
            _qProj.wrappedValue = Linear(config.hiddenSize, numHeads * config.qHeadDim, bias: false)
        }
        _kvAProjWithMqa.wrappedValue = Linear(config.hiddenSize, config.kvLoraRank + config.qkRopeHeadDim, bias: config.attentionBias)
        _kvALayerNorm.wrappedValue = RMSNorm(dimensions: config.kvLoraRank, eps: config.rmsNormEps)
        _kvBProj.wrappedValue = Linear(config.kvLoraRank, numHeads * (config.qkNopeHeadDim + config.vHeadDim), bias: false)
        _oProj.wrappedValue = Linear(numHeads * config.vHeadDim, config.hiddenSize, bias: config.attentionBias)
        self.rope = initializeRope(
            dims: config.qkRopeHeadDim, base: config.ropeTheta, traditional: true,
            scalingConfig: Self.mlxRoPEScaling(config.ropeScaling), maxPositionEmbeddings: config.maxPositionEmbeddings
        )
    }

    func callAsFunction(_ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?) -> MLXArray {
        let (b, l) = (x.dim(0), x.dim(1))
        let qRaw: MLXArray
        if let qProj {
            qRaw = qProj(x)
        } else if let qAProj, let qALayerNorm, let qBProj {
            qRaw = qBProj(qALayerNorm(qAProj(x)))
        } else {
            return zeros([b, l, oProj.weight.dim(0)], dtype: x.dtype)
        }
        let qParts = split(qRaw.reshaped(b, l, numHeads, qHeadDim).transposed(0, 2, 1, 3), indices: [qkNopeHeadDim], axis: -1)
        let compressedKv = split(kvAProjWithMqa(x), indices: [kvLoraRank], axis: -1)
        let kPeRaw = compressedKv[1].reshaped(b, l, 1, qkRopeHeadDim).transposed(0, 2, 1, 3)
        let kv = kvBProj(kvALayerNorm(compressedKv[0])).reshaped(b, l, numHeads, qkNopeHeadDim + vHeadDim).transposed(0, 2, 1, 3)
        let kvParts = split(kv, indices: [qkNopeHeadDim], axis: -1)
        let offset = cache?.ropeOffset
        let qPe = applyRotaryPosition(rope, to: qParts[1], offset: offset)
        let kPe = repeated(applyRotaryPosition(rope, to: kPeRaw, offset: offset), count: numHeads, axis: 1)
        let output = attentionWithCacheUpdate(
            queries: concatenated([qParts[0], qPe], axis: -1),
            keys: concatenated([kvParts[0], kPe], axis: -1),
            values: kvParts[1], cache: cache, scale: scale, mask: mask
        )
        return oProj(output.transposed(0, 2, 1, 3).reshaped(b, l, -1))
    }

    private static func mlxRoPEScaling(_ raw: [String: DeepseekVLV2ConfigScalar]?) -> [String: StringOrNumber]? {
        raw?.mapValues { scalar in
            switch scalar {
            case .bool(let v): .bool(v)
            case .int(let v): .int(v)
            case .float(let v): .float(v)
            case .ints(let v): .ints(v)
            case .floats(let v): .floats(v)
            case .string(let v): .string(v)
            }
        }
    }
}

package final class DeepseekVLV2MLP: Module, UnaryLayer {
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear

    init(hiddenSize: Int, intermediateSize: Int) {
        _gateProj.wrappedValue = Linear(hiddenSize, intermediateSize, bias: false)
        _upProj.wrappedValue = Linear(hiddenSize, intermediateSize, bias: false)
        _downProj.wrappedValue = Linear(intermediateSize, hiddenSize, bias: false)
    }

    package func callAsFunction(_ x: MLXArray) -> MLXArray {
        downProj(compiledSiluProduct(gateProj(x), upProj(x)))
    }
}

package final class DeepseekVLV2MoEGate: Module {
    let topK: Int
    let nRoutedExperts: Int
    let routedScalingFactor: Float
    let topkMethod: String
    let scoringFunc: String
    let normTopkProb: Bool
    let nGroup: Int
    let topkGroup: Int

    @ParameterInfo(key: "weight") var weight: MLXArray
    @ParameterInfo(key: "e_score_correction_bias") var eScoreCorrectionBias: MLXArray?

    init(_ config: DeepseekVLV2LanguageConfig) {
        self.topK = config.numExpertsPerTok ?? 1
        self.nRoutedExperts = config.nRoutedExperts ?? 1
        self.routedScalingFactor = config.routedScalingFactor
        self.topkMethod = config.topkMethod
        self.scoringFunc = config.scoringFunc
        self.normTopkProb = config.normTopkProb
        self.nGroup = config.nGroup ?? 1
        self.topkGroup = config.topkGroup ?? 1
        _weight.wrappedValue = zeros([nRoutedExperts, config.hiddenSize])
        if config.scoringFunc == "sigmoid" || config.topkMethod == "noaux_tc" {
            _eScoreCorrectionBias.wrappedValue = zeros([nRoutedExperts], dtype: .float32)
        }
    }

    func route(_ x: MLXArray, layerIdx: Int, probe: (any ForwardProbe)? = nil) -> FusedMoERouterOutput {
        var logits = x.matmul(weight.T)
        if let probe {
            probe.routerLogits(layer: layerIdx, logits)
            if let mask = probe.expertMask(layer: layerIdx) {
                logits = MLX.where(mask .> 0, logits, MLXArray(-Float.infinity, dtype: logits.dtype))
            }
        }
        let result = dispatchRouting(logits, canUseKernel: !training && probe?.expertMask(layer: layerIdx) == nil)
        probe?.routerTopK(layer: layerIdx, indices: result.indices, gates: result.weights)
        return result
    }

    private func dispatchRouting(_ logits: MLXArray, canUseKernel: Bool) -> FusedMoERouterOutput {
        let grouped = topkMethod == "group_limited_greedy"
            || (topkMethod == "noaux_tc" && nGroup > 1 && nGroup > topkGroup)
        let out: FusedMoERouterOutput
        if grouped {
            out = routeGrouped(logits)
        } else if scoringFunc == "sigmoid" {
            out = canUseKernel && FlintRouterKernel.supports(logits, expertBias: eScoreCorrectionBias, k: topK)
                ? FlintRouterKernel.route(logits, expertBias: eScoreCorrectionBias, k: topK, normTopkProb: normTopkProb, scoreFunction: "sigmoid", weightDType: .float32)
                : FlintRouterKernel.referenceSigmoid(logits, expertBias: eScoreCorrectionBias, k: topK, normTopkProb: normTopkProb, weightDType: .float32)
        } else {
            out = canUseKernel && FusedMoERouterKernel.supports(logits, k: topK)
                ? FusedMoERouterKernel.route(logits, k: topK, normTopkProb: normTopkProb, softmaxBeforeTopK: true, weightDType: .float32)
                : FusedMoERouterKernel.reference(logits, k: topK, normTopkProb: normTopkProb, softmaxBeforeTopK: true, weightDType: .float32)
        }
        guard routedScalingFactor != 1.0 else { return out }
        return FusedMoERouterOutput(indices: out.indices, weights: out.weights * routedScalingFactor)
    }

    private func routeGrouped(_ logits: MLXArray) -> FusedMoERouterOutput {
        let z = logits.asType(.float32)
        let safeZ = MLX.where(isNaN(z), MLXArray(-Float.infinity, dtype: .float32), z)
        let rawScores = scoringFunc == "sigmoid" ? sigmoid(safeZ) : softmax(safeZ, axis: -1, precise: true)
        var choice = eScoreCorrectionBias.map { rawScores + $0.asType(.float32) } ?? rawScores
        let perGroup = max(1, nRoutedExperts / max(1, nGroup))
        let prefix = Array(choice.shape.dropLast())
        let grouped = choice.reshaped(prefix + [nGroup, perGroup])
        let groupScores = scoringFunc == "sigmoid"
            ? MLX.top(grouped, k: min(2, perGroup), axis: -1).sum(axis: -1, keepDims: true)
            : MLX.max(grouped, axis: -1, keepDims: true)
        let dropCount = max(0, nGroup - topkGroup)
        if dropCount > 0 {
            let dropIdx = stopGradient(argPartition(groupScores, kth: dropCount - 1, axis: -2)[.ellipsis, ..<dropCount, 0...])
            let expanded = broadcast(dropIdx, to: prefix + [dropCount, perGroup])
            choice = putAlong(grouped, expanded, values: MLXArray(-Float.infinity, dtype: .float32), axis: -2).reshaped(choice.shape)
        }
        let inds = stopGradient(argSort(-choice, axis: -1)[.ellipsis, ..<topK]).asType(.int32)
        var weights = takeAlong(rawScores, inds, axis: -1)
        if normTopkProb {
            weights = weights / maximum(weights.sum(axis: -1, keepDims: true), MLXArray(Float(1e-20)))
        }
        return FusedMoERouterOutput(indices: inds, weights: weights)
    }
}

package final class DeepseekVLV2MoE: Module, UnaryLayer {
    let layerIdx: Int
    @ModuleInfo(key: "switch_mlp") var switchMLP: SwitchGLU
    @ModuleInfo(key: "gate") var gate: DeepseekVLV2MoEGate
    @ModuleInfo(key: "shared_experts") var sharedExperts: DeepseekVLV2MLP?

    init(_ config: DeepseekVLV2LanguageConfig, layerIdx: Int) {
        self.layerIdx = layerIdx
        _switchMLP.wrappedValue = SwitchGLU(
            inputDims: config.hiddenSize, hiddenDims: config.moeIntermediateSize, numExperts: config.nRoutedExperts ?? 1
        )
        _gate.wrappedValue = DeepseekVLV2MoEGate(config)
        if let shared = config.nSharedExperts, shared > 0 {
            _sharedExperts.wrappedValue = DeepseekVLV2MLP(hiddenSize: config.hiddenSize, intermediateSize: config.moeIntermediateSize * shared)
        }
    }

    package func callAsFunction(_ x: MLXArray) -> MLXArray { callAsFunction(x, probe: nil) }

    func callAsFunction(_ x: MLXArray, probe: (any ForwardProbe)?) -> MLXArray {
        let routed = gate.route(x, layerIdx: layerIdx, probe: probe)
        let y = weightedExpertSum(switchMLP(x, routed.indices), routed.weights.asType(x.dtype))
        return sharedExperts.map { y + $0(x) } ?? y
    }
}

package final class DeepseekVLV2DecoderLayer: Module {
    @ModuleInfo(key: "self_attn") var selfAttn: DeepseekVLV2Attention
    @ModuleInfo(key: "mlp") var mlp: UnaryLayer
    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: RMSNorm

    init(_ config: DeepseekVLV2LanguageConfig, layerIdx: Int) {
        _selfAttn.wrappedValue = DeepseekVLV2Attention(config)
        _mlp.wrappedValue = config.isMoELayer(layerIdx)
            ? DeepseekVLV2MoE(config, layerIdx: layerIdx)
            : DeepseekVLV2MLP(hiddenSize: config.hiddenSize, intermediateSize: config.intermediateSize)
        _inputLayerNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        _postAttentionLayerNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
    }

    func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?, probe: (any ForwardProbe)?
    ) -> MLXArray {
        let h = x + selfAttn(inputLayerNorm(x), mask: mask, cache: cache)
        let normed = postAttentionLayerNorm(h)
        let mlpOut = (mlp as? DeepseekVLV2MoE)?.callAsFunction(normed, probe: probe) ?? mlp(normed)
        return h + mlpOut
    }
}

package final class DeepseekVLV2LanguageModelInner: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    @ModuleInfo(key: "layers") var layers: [DeepseekVLV2DecoderLayer]
    @ModuleInfo(key: "norm") var norm: RMSNorm

    init(_ config: DeepseekVLV2LanguageConfig) {
        _embedTokens.wrappedValue = Embedding(embeddingCount: config.vocabSize, dimensions: config.hiddenSize)
        _layers.wrappedValue = (0 ..< config.numHiddenLayers).map { DeepseekVLV2DecoderLayer(config, layerIdx: $0) }
        _norm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
    }

    func callAsFunction(
        _ inputs: MLXArray? = nil, inputsEmbeds: MLXArray? = nil, cache: [KVCache]? = nil, probe: (any ForwardProbe)? = nil
    ) -> MLXArray {
        var h = inputsEmbeds ?? embedTokens(inputs ?? MLXArray([Int32(0)])[.newAxis])
        let mask = createAttentionMask(h: h, cache: cache?.first)
        for (i, layer) in layers.enumerated() {
            let layerCache = cache.flatMap { i < $0.count ? $0[i] : nil }
            h = layer(h, mask: mask, cache: layerCache, probe: probe)
            if let probe { h = probe.residual(layer: i, h) }
        }
        return norm(h)
    }
}

package final class DeepseekVLV2LanguageModel: Module {
    @ModuleInfo(key: "model") var model: DeepseekVLV2LanguageModelInner
    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    init(_ config: DeepseekVLV2LanguageConfig) {
        _model.wrappedValue = DeepseekVLV2LanguageModelInner(config)
        if !config.tieWordEmbeddings {
            _lmHead.wrappedValue = Linear(config.hiddenSize, config.vocabSize, bias: false)
        }
    }

    func project(_ hidden: MLXArray) -> MLXArray {
        lmHead?(hidden) ?? model.embedTokens.asLinear(hidden)
    }
}

public final class DeepseekVLV2Model: Module, VLMModel, KVCacheDimensionProvider, BasaltProbableModel {
    public static let modelType = DeepseekVLV2Configuration.modelType
    public static let supportedModelTypes = DeepseekVLV2Configuration.supportedModelTypes

    public let configuration: DeepseekVLV2Configuration
    public let kvHeads: [Int]
    @ModuleInfo(key: "vision_tower") public var visionTower: DeepseekVLV2DeepEncoder
    @ModuleInfo(key: "language_model") package var languageModel: DeepseekVLV2LanguageModel

    public var loraLayers: [Module] { languageModel.model.layers }

    public init(_ config: DeepseekVLV2Configuration) {
        self.configuration = config
        self.kvHeads = Array(repeating: config.languageConfig.numAttentionHeads, count: config.languageConfig.numHiddenLayers)
        _visionTower.wrappedValue = DeepseekVLV2DeepEncoder(config)
        _languageModel.wrappedValue = DeepseekVLV2LanguageModel(config.languageConfig)
    }

    public convenience init(configurationData data: Data) throws {
        self.init(try JSONDecoder.json5().decode(DeepseekVLV2Configuration.self, from: data).validated())
    }

    public func newCache(parameters: GenerateParameters?) throws -> [any KVCache] {
        try (0 ..< configuration.languageConfig.numHiddenLayers).map { _ in try makeAttentionKVCache(parameters: parameters) }
    }

    public func prepare(_ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters) throws -> PrepareResult {
        guard let image = input.image, image.pixels.size > 0 else { return .tokens(input.text) }
        guard (cache.first?.offset ?? 0) == 0 else {
            throw BasaltError.invalidRequestStructure(details: "DeepseekVLV2 reads image inputs only at the start of a prompt")
        }
        let ids = input.text.tokens.ndim == 1 ? input.text.tokens[.newAxis] : input.text.tokens
        let merged = try mergeEmbeddings(inputIds: ids, pixels: image.pixels, frames: Self.resolvedFrames(image))
        let hidden = languageModel.model(inputsEmbeds: merged, cache: cache, probe: currentBasaltForwardProbe)
        prefill.progress?(ids.dim(1), ids.dim(1))
        return .logits(LMOutput(logits: languageModel.project(hidden[0..., (hidden.dim(1) - 1)...]), state: state))
    }

    public func callAsFunction(_ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?) -> LMOutput {
        LMOutput(logits: callAsFunction(input.tokens, cache: cache), state: state)
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        forwardWithProbe(inputs, cache: cache, probe: currentBasaltForwardProbe)
    }

    package func forwardWithProbe(_ inputs: MLXArray, cache: [KVCache]?, probe: (any ForwardProbe)?) -> MLXArray {
        let ids = inputs.ndim == 1 ? inputs[.newAxis] : inputs
        return languageModel.project(languageModel.model(ids, cache: cache, probe: probe ?? currentBasaltForwardProbe))
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        let mapped = DeepseekVLV2CheckpointSanitizer.sanitize(weights, config: configuration)
        FlintModel.quantizeModulesMatchingPackedWeights(in: self, weights: mapped)
        return mapped
    }
}

extension DeepseekVLV2Model {
    package func imageFeatures(pixels: MLXArray, layout: DeepseekVLV2ImageLayout) throws(BasaltError) -> MLXArray {
        try visionTower.encodeImage(pixels: pixels, layout: layout)
    }

    public func mergeEmbeddings(inputIds: MLXArray, pixels: MLXArray, frames: [THW]) throws(BasaltError) -> MLXArray {
        let ids = inputIds.ndim == 1 ? inputIds[.newAxis] : inputIds
        let layouts = try DeepseekVLV2ImageLayout.parse(frames, configuration: configuration)
        let placeholders = ids[0].asArray(Int.self).count { $0 == configuration.imageTokenIndex }
        let expectedTokens = layouts.map(\.tokens).reduce(0, +)
        let expectedValues = layouts.map(\.values).reduce(0, +)
        guard placeholders == expectedTokens, pixels.size == expectedValues else {
            throw .invalidRequestStructure(
                details: "DeepseekVLV2: expected \(expectedTokens) image tokens and \(expectedValues) pixels, got \(placeholders) and \(pixels.size)"
            )
        }
        let flat = pixels.reshaped(-1)
        var offset = 0
        var parts: [MLXArray] = []
        for layout in layouts {
            parts.append(try visionTower.encodeImage(pixels: flat[offset ..< (offset + layout.values)], layout: layout))
            offset += layout.values
        }
        let features = concatenated(parts, axis: 0)
        let embeddings = languageModel.model.embedTokens(ids)
        let mask = ids .== configuration.imageTokenIndex
        let index = maximum(cumsum(mask.asType(.int32), axis: -1) - 1, 0)
        return which(mask[.ellipsis, .newAxis], features.take(index, axis: 0).asType(embeddings.dtype), embeddings)
    }

    public static func registerAliases() async {
        for type in supportedModelTypes {
            await LLMTypeRegistry.shared.registerModelType(type) { data in try DeepseekVLV2Model(configurationData: data) }
            await VLMTypeRegistry.shared.registerModelType(type) { data in try DeepseekVLV2Model(configurationData: data) }
        }
    }

    package static var tinyFixtureConfig: String {
        """
        {"model_type": "deepseek_vl_v2", "image_token_index": 250, "tile_tag": "2D", "global_view_pos": "head",
         "candidate_resolutions": [[128, 128]],
         "language_config": {"vocab_size": 256, "hidden_size": 64, "intermediate_size": 128,
          "moe_intermediate_size": 64, "num_hidden_layers": 3, "num_attention_heads": 4,
          "num_key_value_heads": 4, "n_routed_experts": 4, "n_shared_experts": 1,
          "num_experts_per_tok": 2, "n_group": 2, "topk_group": 1, "topk_method": "greedy",
          "scoring_func": "softmax", "norm_topk_prob": false, "routed_scaling_factor": 1.0,
          "first_k_dense_replace": 1, "moe_layer_freq": 1, "q_lora_rank": null,
          "kv_lora_rank": 32, "qk_nope_head_dim": 24, "qk_rope_head_dim": 8, "v_head_dim": 32,
          "rms_norm_eps": 1e-6, "rope_theta": 10000.0, "max_position_embeddings": 16384},
         "vision_config": {"image_size": 128, "max_num_tiles": 4, "min_num_tiles": 1, "tile_size": 64,
          "width": {"sam_vit_b": {"width": 32, "layers": 2, "heads": 2, "patch_size": 16,
            "window_size": 4, "global_attn_indexes": [1], "neck_channels": 32, "downsample_channels": [64, 64]},
           "clip-l-14-224": {"width": 64, "layers": 2, "heads": 4, "patch_size": 16, "image_size": 64}}},
         "projector_config": {"projector_type": "mlp_gelu", "input_dim": 128, "n_embed": 64, "depth": 2}}
        """
    }

    private static func resolvedFrames(_ image: LMInput.ProcessedImage) -> [THW] {
        if let frames = image.frames, !frames.isEmpty { return frames }
        if image.pixels.ndim == 4 { return [THW(1, image.pixels.dim(1), image.pixels.dim(2))] }
        if image.pixels.ndim == 3 { return [THW(1, image.pixels.dim(0), image.pixels.dim(1))] }
        return []
    }
}

enum DeepseekVLV2CheckpointSanitizer {
    private static let quantParts = ["weight", "scales", "biases", "global_scale"]
    private static let expertProjections = ["gate_proj", "up_proj", "down_proj"]

    static func sanitize(_ weights: [String: MLXArray], config: DeepseekVLV2Configuration) -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        out.reserveCapacity(weights.count)
        let sequentialMap = buildSequentialProjectorMap(weights: weights, config: config)
        for (rawKey, value) in weights {
            guard !isIgnoredKey(rawKey, config: config) else { continue }
            let key = remapProjectorKey(canonicalizeKey(rawKey), sequentialMap: sequentialMap, depth: config.projectorConfig.depth)
            guard !shouldDropCanonical(key, config: config) else { continue }
            out[key] = value
        }
        let lang = config.languageConfig
        for layerIdx in 0 ..< lang.numHiddenLayers where lang.isMoELayer(layerIdx) {
            canonicalizeMoELayer(&out, layerIdx: layerIdx, config: lang)
        }
        return out
    }

    private static func isIgnoredKey(_ key: String, config: DeepseekVLV2Configuration) -> Bool {
        if key.contains("rotary_emb.inv_freq") || key.hasPrefix("mtp.") || key.contains(".mtp.") { return true }
        return config.languageConfig.tieWordEmbeddings && (key.hasSuffix("lm_head.weight") || key.contains("lm_head."))
    }

    private static func canonicalizeKey(_ rawKey: String) -> String {
        if let visionKey = canonicalizeVisionKey(rawKey) { return visionKey }
        if rawKey.hasPrefix("language_model.model.") || rawKey.hasPrefix("language_model.lm_head.") { return rawKey }
        if rawKey.hasPrefix("language_model.") { return "language_model.model." + rawKey.dropFirst("language_model.".count) }
        if rawKey.hasPrefix("language.model.") || rawKey.hasPrefix("language.lm_head.") { return "language_model." + rawKey.dropFirst("language.".count) }
        if rawKey.hasPrefix("language.") { return "language_model.model." + rawKey.dropFirst("language.".count) }
        if rawKey.hasPrefix("lm_head.") || rawKey.hasPrefix("model.") { return "language_model." + rawKey }
        return "language_model.model." + rawKey
    }

    private static func canonicalizeVisionKey(_ rawKey: String) -> String? {
        if rawKey.hasPrefix("vision_tower.") { return rawKey }
        let prefixes: [(String, String)] = [
            ("vision_model.sam_model.", "vision_tower.sam_model."),
            ("model.sam_model.", "vision_tower.sam_model."),
            ("sam_model.", "vision_tower.sam_model."),
            ("vision_model.vision_model.", "vision_tower.vision_model."),
            ("model.vision_model.", "vision_tower.vision_model."),
            ("vision_model.", "vision_tower.vision_model."),
            ("model.projector.", "vision_tower.projector."),
            ("projector.", "vision_tower.projector."),
            ("model.aligner.", "vision_tower.projector."),
            ("aligner.", "vision_tower.projector."),
            ("mm_projector.", "vision_tower.projector."),
            ("model.view_separator", "vision_tower.view_separator"),
            ("view_separator", "vision_tower.view_separator"),
        ]
        for (prefix, target) in prefixes where rawKey.hasPrefix(prefix) {
            return target + rawKey.dropFirst(prefix.count)
        }
        return nil
    }

    private static func buildSequentialProjectorMap(weights: [String: MLXArray], config: DeepseekVLV2Configuration) -> [Int: Int] {
        guard config.projectorConfig.depth > 1 else { return [:] }
        var indices: Set<Int> = []
        let prefix = "vision_tower.projector.layers."
        for raw in weights.keys {
            let key = canonicalizeKey(raw)
            guard key.hasPrefix(prefix) else { continue }
            let rest = key.dropFirst(prefix.count)
            if let dot = rest.firstIndex(of: "."), let idx = Int(rest[..<dot]) { indices.insert(idx) }
        }
        guard indices.contains(where: { $0 >= config.projectorConfig.depth }) else { return [:] }
        return Dictionary(uniqueKeysWithValues: indices.sorted().enumerated().map { ($1, $0) })
    }

    private static func remapProjectorKey(_ key: String, sequentialMap: [Int: Int], depth: Int) -> String {
        let prefix = "vision_tower.projector.layers."
        guard key.hasPrefix(prefix) else { return key }
        let rest = key.dropFirst(prefix.count)
        if depth == 1, rest == "weight" || rest == "bias" { return "\(prefix)0.\(rest)" }
        if let dot = rest.firstIndex(of: "."), let idx = Int(rest[..<dot]), let mapped = sequentialMap[idx] {
            return "\(prefix)\(mapped)\(rest[dot...])"
        }
        return key
    }

    private static func shouldDropCanonical(_ key: String, config: DeepseekVLV2Configuration) -> Bool {
        let parts = key.split(separator: ".", maxSplits: 4)
        return parts.count >= 4 && parts[0] == "language_model" && parts[1] == "model" && parts[2] == "layers"
            && (Int(parts[3]) ?? -1) >= config.languageConfig.numHiddenLayers
    }

    private static func canonicalizeMoELayer(_ out: inout [String: MLXArray], layerIdx: Int, config: DeepseekVLV2LanguageConfig) {
        let mlpPrefix = "language_model.model.layers.\(layerIdx).mlp"
        let (expertsPrefix, switchPrefix) = ("\(mlpPrefix).experts", "\(mlpPrefix).switch_mlp")
        if let gateBias = out.removeValue(forKey: "\(mlpPrefix).gate.expert_bias") ?? out.removeValue(forKey: "\(mlpPrefix).expert_bias") {
            out["\(mlpPrefix).gate.e_score_correction_bias"] = gateBias
        }
        if let count = config.nRoutedExperts, count > 0 {
            for proj in expertProjections {
                for part in quantParts where out["\(expertsPrefix).0.\(proj).\(part)"] != nil {
                    let keys = (0 ..< count).map { "\(expertsPrefix).\($0).\(proj).\(part)" }
                    guard keys.allSatisfy({ out[$0] != nil }) else { continue }
                    out["\(switchPrefix).\(proj).\(part)"] = MLX.stacked(keys.compactMap { out.removeValue(forKey: $0) })
                }
            }
        }
        for proj in expertProjections {
            for part in quantParts {
                if let stacked = out.removeValue(forKey: "\(expertsPrefix).\(proj).\(part)") {
                    out["\(switchPrefix).\(proj).\(part)"] = stacked
                }
            }
        }
    }
}
