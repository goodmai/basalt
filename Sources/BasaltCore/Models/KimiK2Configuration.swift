import Foundation

public struct KimiK2Configuration: Codable, Sendable, Equatable {
    public static let modelType = "kimi_k2"
    public static let supportedModelTypes = [modelType, "kimi-k2"]

    public var modelType: String = KimiK2Configuration.modelType
    public var vocabSize: Int = 163_840
    public var hiddenSize: Int = 7168
    public var intermediateSize: Int = 18_432
    public var moeIntermediateSize: Int = 2048
    public var numHiddenLayers: Int = 61
    public var numAttentionHeads: Int = 64
    public var numKeyValueHeads: Int = 64
    public var nSharedExperts: Int? = 1
    public var nRoutedExperts: Int? = 384
    public var routedScalingFactor: Float = 2.827
    public var kvLoraRank: Int = 512
    public var qLoraRank: Int? = 1536
    public var qkRopeHeadDim: Int = 64
    public var vHeadDim: Int = 128
    public var qkNopeHeadDim: Int = 128
    public var normTopkProb: Bool = true
    public var nGroup: Int? = 1
    public var topkGroup: Int? = 1
    public var numExpertsPerTok: Int? = 8
    public var moeLayerFreq: Int = 1
    public var firstKDenseReplace: Int = 1
    public var maxPositionEmbeddings: Int = 131_072
    public var rmsNormEps: Float = 1e-6
    public var ropeTheta: Float = 50_000.0
    public var ropeScaling: [String: DeepseekV4ConfigScalar]? = nil
    public var attentionBias: Bool = false
    public var tieWordEmbeddings: Bool = false
    public var quantization: DeepseekV4QuantizationConfig? = nil

    public init(_ configure: (inout Self) -> Void = { _ in }) {
        configure(&self)
    }
}

extension KimiK2Configuration {
    private enum WrapperKeys: String, CodingKey {
        case modelType = "model_type", textConfig = "text_config", quantization, quantizationConfig = "quantization_config"
    }

    private enum CodingKeys: String, CodingKey {
        case modelType = "model_type", vocabSize = "vocab_size", hiddenSize = "hidden_size"
        case intermediateSize = "intermediate_size", moeIntermediateSize = "moe_intermediate_size"
        case numHiddenLayers = "num_hidden_layers", numAttentionHeads = "num_attention_heads"
        case numKeyValueHeads = "num_key_value_heads", nSharedExperts = "n_shared_experts"
        case nRoutedExperts = "n_routed_experts", routedScalingFactor = "routed_scaling_factor"
        case kvLoraRank = "kv_lora_rank", qLoraRank = "q_lora_rank"
        case qkRopeHeadDim = "qk_rope_head_dim", vHeadDim = "v_head_dim", qkNopeHeadDim = "qk_nope_head_dim"
        case normTopkProb = "norm_topk_prob", nGroup = "n_group", topkGroup = "topk_group"
        case numExpertsPerTok = "num_experts_per_tok", moeLayerFreq = "moe_layer_freq"
        case firstKDenseReplace = "first_k_dense_replace", maxPositionEmbeddings = "max_position_embeddings"
        case rmsNormEps = "rms_norm_eps", ropeTheta = "rope_theta", ropeScaling = "rope_scaling"
        case attentionBias = "attention_bias", tieWordEmbeddings = "tie_word_embeddings", quantization
    }

    private enum AliasKeys: String, CodingKey {
        case numExperts = "num_experts", numExpertsPerToken = "num_experts_per_token"
        case numSharedExperts = "num_shared_experts", ropeParameters = "rope_parameters"
        case quantizationConfig = "quantization_config"
    }

    public init(from decoder: any Decoder) throws {
        let wrap = try decoder.container(keyedBy: WrapperKeys.self)
        if wrap.contains(.textConfig) {
            var nested = try wrap.decode(Self.self, forKey: .textConfig)
            if let mt = try wrap.decodeIfPresent(String.self, forKey: .modelType) { nested.modelType = mt }
            nested.quantization = try nested.quantization
                ?? wrap.decodeIfPresent(DeepseekV4QuantizationConfig.self, forKey: .quantization)
                ?? wrap.decodeIfPresent(DeepseekV4QuantizationConfig.self, forKey: .quantizationConfig)
            self = nested
            return
        }
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let a = try decoder.container(keyedBy: AliasKeys.self)
        try decodeFields(c: c, a: a)
    }

    private mutating func decodeFields(c: KeyedDecodingContainer<CodingKeys>, a: KeyedDecodingContainer<AliasKeys>) throws {
        modelType = try c.decodeIfPresent(String.self, forKey: .modelType) ?? Self.modelType
        vocabSize = try c.decodeIfPresent(Int.self, forKey: .vocabSize) ?? 163_840
        hiddenSize = try c.decodeIfPresent(Int.self, forKey: .hiddenSize) ?? 7168
        intermediateSize = try c.decodeIfPresent(Int.self, forKey: .intermediateSize) ?? 18_432
        moeIntermediateSize = try c.decodeIfPresent(Int.self, forKey: .moeIntermediateSize) ?? 2048
        numHiddenLayers = try c.decodeIfPresent(Int.self, forKey: .numHiddenLayers) ?? 61
        numAttentionHeads = try c.decodeIfPresent(Int.self, forKey: .numAttentionHeads) ?? 64
        numKeyValueHeads = try c.decodeIfPresent(Int.self, forKey: .numKeyValueHeads) ?? numAttentionHeads
        nSharedExperts = try c.decodeIfPresent(Int.self, forKey: .nSharedExperts) ?? a.decodeIfPresent(Int.self, forKey: .numSharedExperts) ?? 1
        nRoutedExperts = try c.decodeIfPresent(Int.self, forKey: .nRoutedExperts) ?? a.decodeIfPresent(Int.self, forKey: .numExperts) ?? 384
        routedScalingFactor = try c.decodeIfPresent(Float.self, forKey: .routedScalingFactor) ?? 2.827
        kvLoraRank = try c.decodeIfPresent(Int.self, forKey: .kvLoraRank) ?? 512
        qLoraRank = c.contains(.qLoraRank) ? try c.decodeIfPresent(Int.self, forKey: .qLoraRank) : 1536
        qkRopeHeadDim = try c.decodeIfPresent(Int.self, forKey: .qkRopeHeadDim) ?? 64
        vHeadDim = try c.decodeIfPresent(Int.self, forKey: .vHeadDim) ?? 128
        qkNopeHeadDim = try c.decodeIfPresent(Int.self, forKey: .qkNopeHeadDim) ?? 128
        normTopkProb = try c.decodeIfPresent(Bool.self, forKey: .normTopkProb) ?? true
        nGroup = try c.decodeIfPresent(Int.self, forKey: .nGroup) ?? 1
        topkGroup = try c.decodeIfPresent(Int.self, forKey: .topkGroup) ?? 1
        numExpertsPerTok = try c.decodeIfPresent(Int.self, forKey: .numExpertsPerTok) ?? a.decodeIfPresent(Int.self, forKey: .numExpertsPerToken) ?? 8
        moeLayerFreq = try c.decodeIfPresent(Int.self, forKey: .moeLayerFreq) ?? 1
        firstKDenseReplace = try c.decodeIfPresent(Int.self, forKey: .firstKDenseReplace) ?? 1
        maxPositionEmbeddings = try c.decodeIfPresent(Int.self, forKey: .maxPositionEmbeddings) ?? 131_072
        rmsNormEps = try c.decodeIfPresent(Float.self, forKey: .rmsNormEps) ?? 1e-6
        let rp = try a.decodeIfPresent([String: DeepseekV4ConfigScalar].self, forKey: .ropeParameters)
        ropeScaling = try c.decodeIfPresent([String: DeepseekV4ConfigScalar].self, forKey: .ropeScaling) ?? rp
        ropeTheta = try c.decodeIfPresent(Float.self, forKey: .ropeTheta) ?? rp?["rope_theta"]?.asFloat() ?? 50_000.0
        attentionBias = try c.decodeIfPresent(Bool.self, forKey: .attentionBias) ?? false
        tieWordEmbeddings = try c.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) ?? false
        quantization = try c.decodeIfPresent(DeepseekV4QuantizationConfig.self, forKey: .quantization)
            ?? a.decodeIfPresent(DeepseekV4QuantizationConfig.self, forKey: .quantizationConfig)
    }

    public func validated(path: String = "config.json") throws(BasaltError) -> Self {
        guard Self.supportedModelTypes.contains(modelType.lowercased()) else {
            throw .modelConfigurationInvalid(path: path, reason: "unsupported model_type '\(modelType)' for KimiK2")
        }
        guard vocabSize > 0, hiddenSize > 0, intermediateSize > 0, moeIntermediateSize > 0,
              numHiddenLayers > 0, numAttentionHeads > 0, numKeyValueHeads > 0,
              numAttentionHeads.isMultiple(of: numKeyValueHeads),
              kvLoraRank > 0, qkNopeHeadDim > 0, qkRopeHeadDim > 0, qkRopeHeadDim.isMultiple(of: 2), vHeadDim > 0,
              rmsNormEps.isFinite, rmsNormEps > 0, ropeTheta.isFinite, ropeTheta > 0,
              maxPositionEmbeddings > 0, moeLayerFreq > 0, firstKDenseReplace >= 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "kimi_k2 geometry and dimensions must be valid")
        }
        if let qLoraRank, qLoraRank <= 0 {
            throw .modelConfigurationInvalid(path: path, reason: "kimi_k2 q_lora_rank must be positive when set")
        }
        if let routed = nRoutedExperts, routed > 0 {
            let k = numExpertsPerTok ?? 0
            guard (1 ... routed).contains(k), routedScalingFactor.isFinite, routedScalingFactor > 0 else {
                throw .modelConfigurationInvalid(path: path, reason: "kimi_k2 invalid MoE expert/top-k configuration")
            }
        }
        return self
    }
}
