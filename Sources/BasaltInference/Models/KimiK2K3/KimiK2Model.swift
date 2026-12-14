import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

extension KimiK2Configuration {
    public func toDeepseekV3Configuration() throws -> BasaltDeepseekV3Configuration {
        let payload: [String: Any?] = [
            "vocab_size": vocabSize,
            "hidden_size": hiddenSize,
            "intermediate_size": intermediateSize,
            "moe_intermediate_size": moeIntermediateSize,
            "num_hidden_layers": numHiddenLayers,
            "num_attention_heads": numAttentionHeads,
            "num_key_value_heads": numKeyValueHeads,
            "n_shared_experts": nSharedExperts,
            "n_routed_experts": nRoutedExperts,
            "routed_scaling_factor": routedScalingFactor,
            "kv_lora_rank": kvLoraRank,
            "q_lora_rank": qLoraRank,
            "qk_rope_head_dim": qkRopeHeadDim,
            "v_head_dim": vHeadDim,
            "qk_nope_head_dim": qkNopeHeadDim,
            "norm_topk_prob": normTopkProb,
            "n_group": nGroup,
            "topk_group": topkGroup,
            "num_experts_per_tok": numExpertsPerTok,
            "moe_layer_freq": moeLayerFreq,
            "first_k_dense_replace": firstKDenseReplace,
            "max_position_embeddings": maxPositionEmbeddings,
            "rms_norm_eps": rmsNormEps,
            "rope_theta": ropeTheta,
            "attention_bias": attentionBias,
        ]
        var dict: [String: Any] = payload.compactMapValues { $0 }
        if let ropeScaling {
            dict["rope_scaling"] = ropeScaling.mapValues { scalar -> Any in
                switch scalar {
                case .bool(let v): v
                case .int(let v): v
                case .float(let v): v
                case .ints(let v): v
                case .floats(let v): v
                case .string(let v): v
                }
            }
        }
        let data = try JSONSerialization.data(withJSONObject: dict)
        return try JSONDecoder().decode(BasaltDeepseekV3Configuration.self, from: data)
    }
}

public final class KimiK2Model: Module, LLMModel, KVCacheDimensionProvider, LoRAModel, LatentMLACacheModel {
    public static let modelType = KimiK2Configuration.modelType
    public static let supportedModelTypes = KimiK2Configuration.supportedModelTypes
    package static let runtimeAliasModelTypes = ["kimi_k2_thinking", "kimi-k2-thinking"]

    public let vocabularySize: Int
    public let kvHeads: [Int]
    public let configuration: KimiK2Configuration
    public let args: BasaltDeepseekV3Configuration

    @ModuleInfo(key: "model") public var model: BasaltDeepseekV3ModelInner
    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    public var latentKVCache: Bool {
        get { model.layers.first?.selfAttn.latentKVCache ?? true }
        set { model.layers.forEach { $0.selfAttn.latentKVCache = newValue } }
    }

    public init(_ configuration: KimiK2Configuration) throws {
        var normalized = configuration
        if Self.runtimeAliasModelTypes.contains(normalized.modelType.lowercased()) {
            normalized.modelType = KimiK2Configuration.modelType
        }
        let validated = try normalized.validated()
        let v3 = try validated.toDeepseekV3Configuration()
        self.configuration = validated
        self.args = v3
        self.vocabularySize = validated.vocabSize
        self.kvHeads = Array(repeating: 1, count: validated.numHiddenLayers)
        self._model.wrappedValue = BasaltDeepseekV3ModelInner(config: v3)
        if !validated.tieWordEmbeddings {
            self._lmHead.wrappedValue = Linear(validated.hiddenSize, validated.vocabSize, bias: false)
        }
    }

    public convenience init(configurationData data: Data) throws {
        try self.init(try JSONDecoder.json5().decode(KimiK2Configuration.self, from: data))
    }

    public var loraLayers: [Module] { model.layers }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]? = nil) -> MLXArray {
        let hidden = model(inputs, cache: cache)
        return lmHead?(hidden) ?? model.embedTokens.asLinear(hidden)
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?, inputEmbeddings: MLXArray?) -> MLXArray {
        let hidden = model(inputs, cache: cache, inputEmbeddings: inputEmbeddings)
        return lmHead?(hidden) ?? model.embedTokens.asLinear(hidden)
    }

    public func prepare() throws {
        for layer in model.layers {
            try layer.selfAttn.projections.validate(args.mla, context: "kimi_k2")
            layer.prepareFusedPacks()
        }
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        let mapped = KimiK2Checkpoint.sanitize(weights, config: configuration)
        for index in 0 ..< configuration.numHiddenLayers where mapped["model.layers.\(index).self_attn.kv_b_proj.weight"] != nil {
            model.layers[index].selfAttn.useCombinedProjection()
        }
        FlintModel.quantizeModulesMatchingPackedWeights(in: self, weights: mapped)
        return mapped
    }

    @discardableResult
    public override func update(
        parameters: ModuleParameters, verify: VerifyUpdate, path: [String] = [], modulePath: [String] = []
    ) throws -> Self {
        invalidateCompiledTraces()
        return try super.update(parameters: parameters, verify: verify, path: path, modulePath: modulePath)
    }

    public override func updateModule(key: String, _ value: Any) throws {
        invalidateCompiledTraces()
        try super.updateModule(key: key, value)
    }
}

extension KimiK2Model {
    public static func registerAliases() async {
        for type in supportedModelTypes + runtimeAliasModelTypes {
            await LLMTypeRegistry.shared.registerModelType(type) { data in try KimiK2Model(configurationData: data) }
        }
    }

    public static let tinyConfigJSON = """
        {"model_type": "kimi_k2", "vocab_size": 256, "hidden_size": 64, "intermediate_size": 128,
         "moe_intermediate_size": 32, "num_hidden_layers": 3, "num_attention_heads": 4, "num_key_value_heads": 4,
         "n_shared_experts": 1, "n_routed_experts": 8, "routed_scaling_factor": 2.827,
         "kv_lora_rank": 32, "q_lora_rank": 24, "qk_rope_head_dim": 8, "v_head_dim": 16, "qk_nope_head_dim": 16,
         "norm_topk_prob": true, "n_group": 1, "topk_group": 1, "num_experts_per_tok": 2,
         "moe_layer_freq": 1, "first_k_dense_replace": 1, "max_position_embeddings": 1024,
         "rms_norm_eps": 1e-6, "rope_theta": 50000.0, "attention_bias": false, "tie_word_embeddings": false}
        """
}

enum KimiK2Checkpoint {
    static func sanitize(_ weights: [String: MLXArray], config: KimiK2Configuration) -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        out.reserveCapacity(weights.count)
        for (rawKey, value) in weights {
            if FrontierSparseMoECheckpoint.isIgnoredRawKey(rawKey, numLayers: config.numHiddenLayers) { continue }
            let key = FrontierSparseMoECheckpoint.normalizeTopLevelPrefix(rawKey)
                .replacingOccurrences(of: ".feed_forward.", with: ".mlp.")
                .replacingOccurrences(of: ".mlp.shared_expert.", with: ".mlp.shared_experts.")
                .replacingOccurrences(of: ".mlp.router.", with: ".mlp.gate.")
                .replacingOccurrences(of: ".mlp.gate.expert_bias", with: ".mlp.gate.e_score_correction_bias")
                .replacingOccurrences(of: ".mlp.expert_bias", with: ".mlp.gate.e_score_correction_bias")
            if config.tieWordEmbeddings && key.hasPrefix("lm_head.") { continue }
            out[key] = value
        }
        let count = config.nRoutedExperts ?? 0
        let moePrefixes = (0 ..< config.numHiddenLayers)
            .filter { count > 0 && $0 >= config.firstKDenseReplace && $0.isMultiple(of: config.moeLayerFreq) }
            .map { ("model.layers.\($0).mlp", count) }
        FrontierSparseMoECheckpoint.dequantizeFP8(
            &out,
            blockSize: config.quantization?.resolvedBlockSize ?? (128, 128),
            moePrefixes: moePrefixes
        )
        for (mlpPrefix, expertCount) in moePrefixes {
            FrontierSparseMoECheckpoint.canonicalizeExperts(&out, mlpPrefix: mlpPrefix, count: expertCount)
            if out["\(mlpPrefix).gate.weight"] != nil, out["\(mlpPrefix).gate.e_score_correction_bias"] == nil {
                out["\(mlpPrefix).gate.e_score_correction_bias"] = MLXArray.zeros([expertCount], dtype: .float32)
            }
        }
        return out
    }
}
