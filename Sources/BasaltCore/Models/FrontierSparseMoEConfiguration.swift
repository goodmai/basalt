import Foundation

public struct FrontierSparseMoEConfiguration: Codable, Sendable, Equatable {
    public static let modelType = "hy4"
    public static let supportedModelTypes = [
        "deepseek_v32", "deepseek-v3.2",
        "glm5", "glm_5", "glm-5",
        "kimi_k3", "kimi-k3",
        "hy4", "tencent_hy4", "tencent-hy4",
    ]

    public var modelType: String = FrontierSparseMoEConfiguration.modelType
    public var vocabSize: Int = 129_280
    public var hiddenSize: Int = 7168
    public var intermediateSize: Int = 18_432
    public var moeIntermediateSize: Int = 2048
    public var numHiddenLayers: Int = 61
    public var numAttentionHeads: Int = 64
    public var qLoraRank: Int? = 1536
    public var kvLoraRank: Int = 512
    public var qkNopeHeadDim: Int = 128
    public var qkRopeHeadDim: Int = 64
    public var vHeadDim: Int = 128
    public var rmsNormEps: Float = 1e-6
    public var ropeTheta: Float = 1_000_000.0
    public var ropeInterleave: Bool = true
    public var maxPositionEmbeddings: Int = 131_072
    public var attentionBias: Bool = false
    public var outputGate: String = "head_wise"
    public var valueGate: String = "none"
    public var useOutputNorm: Bool = false
    public var indexTopK: Int? = 2048
    public var indexNHeads: Int = 64
    public var indexHeadDim: Int = 128
    public var noRopeLayerIndices: [Int]? = nil
    public var hcVariant: String? = "ihc"
    public var hcExpansionRate: Int = 4
    public var hcSinkhornIterations: Int = 20
    public var hcSinkhornEps: Float = 1e-6
    public var nRoutedExperts: Int = 256
    public var numExpertsPerTok: Int = 8
    public var nSharedExperts: Int = 1
    public var sharedExpertIntermediateSize: Int? = nil
    public var firstKDenseReplace: Int = 1
    public var moeLayerFreq: Int = 1
    public var scoringFunc: String = "sigmoid"
    public var normTopkProb: Bool = true
    public var routedScalingFactor: Float = 2.5
    public var nGroup: Int? = 8
    public var topkGroup: Int? = 4
    public var routerExpertBias: Bool = true
    public var tieWordEmbeddings: Bool = false
    public var quantization: DeepseekV4QuantizationConfig? = nil

    public init(_ configure: (inout Self) -> Void = { _ in }) { configure(&self) }
}

extension FrontierSparseMoEConfiguration {
    private enum WrapperKeys: String, CodingKey {
        case modelType = "model_type", textConfig = "text_config", quantization, quantizationConfig = "quantization_config"
    }

    private enum CodingKeys: String, CodingKey {
        case modelType = "model_type", vocabSize = "vocab_size", hiddenSize = "hidden_size"
        case intermediateSize = "intermediate_size", moeIntermediateSize = "moe_intermediate_size"
        case numHiddenLayers = "num_hidden_layers", numAttentionHeads = "num_attention_heads"
        case qLoraRank = "q_lora_rank", kvLoraRank = "kv_lora_rank"
        case qkNopeHeadDim = "qk_nope_head_dim", qkRopeHeadDim = "qk_rope_head_dim", vHeadDim = "v_head_dim"
        case rmsNormEps = "rms_norm_eps", ropeTheta = "rope_theta", ropeInterleave = "rope_interleave"
        case maxPositionEmbeddings = "max_position_embeddings", attentionBias = "attention_bias"
        case outputGate = "output_gate", valueGate = "value_gate", useOutputNorm = "use_output_norm"
        case indexTopK = "index_topk", indexNHeads = "index_n_heads", indexHeadDim = "index_head_dim"
        case noRopeLayerIndices = "no_rope_layer_indices"
        case hcVariant = "hc_variant", hcExpansionRate = "hc_expansion_rate"
        case hcSinkhornIterations = "hc_sinkhorn_iterations", hcSinkhornEps = "hc_sinkhorn_eps"
        case nRoutedExperts = "n_routed_experts", numExpertsPerTok = "num_experts_per_tok"
        case nSharedExperts = "n_shared_experts", sharedExpertIntermediateSize = "shared_expert_intermediate_size"
        case firstKDenseReplace = "first_k_dense_replace", moeLayerFreq = "moe_layer_freq"
        case scoringFunc = "scoring_func", normTopkProb = "norm_topk_prob"
        case routedScalingFactor = "routed_scaling_factor", nGroup = "n_group", topkGroup = "topk_group"
        case routerExpertBias = "router_expert_bias", tieWordEmbeddings = "tie_word_embeddings", quantization
    }

    private enum AliasKeys: String, CodingKey {
        case numExperts = "num_experts", numExpertsPerToken = "num_experts_per_token"
        case numSharedExperts = "num_shared_experts", quantizationConfig = "quantization_config"
        case ropeParameters = "rope_parameters", indexTopKAlt = "index_top_k"
        case hyperConnectionVariant = "hyper_connection_variant"
        case hcMult = "hc_mult", hcSinkhornIters = "hc_sinkhorn_iters", hcEps = "hc_eps"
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
        try decodeAttentionFields(c: c, a: a)
        try decodeSparseAndHCFields(c: c, a: a)
        try decodeMoEFields(c: c, a: a)
    }

    private mutating func decodeAttentionFields(c: KeyedDecodingContainer<CodingKeys>, a: KeyedDecodingContainer<AliasKeys>) throws {
        modelType = try c.decodeIfPresent(String.self, forKey: .modelType) ?? Self.modelType
        vocabSize = try c.decodeIfPresent(Int.self, forKey: .vocabSize) ?? 129_280
        hiddenSize = try c.decodeIfPresent(Int.self, forKey: .hiddenSize) ?? 7168
        intermediateSize = try c.decodeIfPresent(Int.self, forKey: .intermediateSize) ?? 18_432
        moeIntermediateSize = try c.decodeIfPresent(Int.self, forKey: .moeIntermediateSize) ?? 2048
        numHiddenLayers = try c.decodeIfPresent(Int.self, forKey: .numHiddenLayers) ?? 61
        numAttentionHeads = try c.decodeIfPresent(Int.self, forKey: .numAttentionHeads) ?? 64
        qLoraRank = c.contains(.qLoraRank) ? try c.decodeIfPresent(Int.self, forKey: .qLoraRank) : 1536
        kvLoraRank = try c.decodeIfPresent(Int.self, forKey: .kvLoraRank) ?? 512
        qkNopeHeadDim = try c.decodeIfPresent(Int.self, forKey: .qkNopeHeadDim) ?? 128
        qkRopeHeadDim = try c.decodeIfPresent(Int.self, forKey: .qkRopeHeadDim) ?? 64
        vHeadDim = try c.decodeIfPresent(Int.self, forKey: .vHeadDim) ?? 128
        rmsNormEps = try c.decodeIfPresent(Float.self, forKey: .rmsNormEps) ?? 1e-6
        let rp = try a.decodeIfPresent([String: DeepseekV4ConfigScalar].self, forKey: .ropeParameters)
        ropeTheta = try c.decodeIfPresent(Float.self, forKey: .ropeTheta) ?? rp?["rope_theta"]?.asFloat() ?? 1_000_000.0
        ropeInterleave = try c.decodeIfPresent(Bool.self, forKey: .ropeInterleave) ?? true
        maxPositionEmbeddings = try c.decodeIfPresent(Int.self, forKey: .maxPositionEmbeddings) ?? 131_072
        attentionBias = try c.decodeIfPresent(Bool.self, forKey: .attentionBias) ?? false
    }

    private mutating func decodeSparseAndHCFields(c: KeyedDecodingContainer<CodingKeys>, a: KeyedDecodingContainer<AliasKeys>) throws {
        let lower = modelType.lowercased()
        let defaultGate = (lower.contains("hy4") || lower.contains("kimi")) ? "head_wise" : "none"
        outputGate = (try c.decodeIfPresent(String.self, forKey: .outputGate) ?? defaultGate).lowercased()
        valueGate = (try c.decodeIfPresent(String.self, forKey: .valueGate) ?? "none").lowercased()
        useOutputNorm = try c.decodeIfPresent(Bool.self, forKey: .useOutputNorm) ?? false
        let hasTopK = c.contains(.indexTopK) || a.contains(.indexTopKAlt)
        indexTopK = hasTopK
            ? (try c.decodeIfPresent(Int.self, forKey: .indexTopK) ?? a.decodeIfPresent(Int.self, forKey: .indexTopKAlt))
            : 2048
        indexNHeads = try c.decodeIfPresent(Int.self, forKey: .indexNHeads) ?? 64
        indexHeadDim = try c.decodeIfPresent(Int.self, forKey: .indexHeadDim) ?? 128
        noRopeLayerIndices = try c.decodeIfPresent([Int].self, forKey: .noRopeLayerIndices)
        let hasHC = c.contains(.hcVariant) || a.contains(.hyperConnectionVariant)
        hcVariant = hasHC
            ? (try c.decodeIfPresent(String.self, forKey: .hcVariant) ?? a.decodeIfPresent(String.self, forKey: .hyperConnectionVariant))?.lowercased()
            : (lower.contains("hy4") ? "ihc" : nil)
        hcExpansionRate = try c.decodeIfPresent(Int.self, forKey: .hcExpansionRate) ?? a.decodeIfPresent(Int.self, forKey: .hcMult) ?? 4
        hcSinkhornIterations = try c.decodeIfPresent(Int.self, forKey: .hcSinkhornIterations) ?? a.decodeIfPresent(Int.self, forKey: .hcSinkhornIters) ?? 20
        hcSinkhornEps = try c.decodeIfPresent(Float.self, forKey: .hcSinkhornEps) ?? a.decodeIfPresent(Float.self, forKey: .hcEps) ?? 1e-6
    }

    private mutating func decodeMoEFields(c: KeyedDecodingContainer<CodingKeys>, a: KeyedDecodingContainer<AliasKeys>) throws {
        nRoutedExperts = try c.decodeIfPresent(Int.self, forKey: .nRoutedExperts) ?? a.decodeIfPresent(Int.self, forKey: .numExperts) ?? 256
        numExpertsPerTok = try c.decodeIfPresent(Int.self, forKey: .numExpertsPerTok) ?? a.decodeIfPresent(Int.self, forKey: .numExpertsPerToken) ?? 8
        nSharedExperts = try c.decodeIfPresent(Int.self, forKey: .nSharedExperts) ?? a.decodeIfPresent(Int.self, forKey: .numSharedExperts) ?? 1
        sharedExpertIntermediateSize = try c.decodeIfPresent(Int.self, forKey: .sharedExpertIntermediateSize)
        firstKDenseReplace = try c.decodeIfPresent(Int.self, forKey: .firstKDenseReplace) ?? 1
        moeLayerFreq = try c.decodeIfPresent(Int.self, forKey: .moeLayerFreq) ?? 1
        scoringFunc = (try c.decodeIfPresent(String.self, forKey: .scoringFunc) ?? "sigmoid").lowercased()
        normTopkProb = try c.decodeIfPresent(Bool.self, forKey: .normTopkProb) ?? true
        routedScalingFactor = try c.decodeIfPresent(Float.self, forKey: .routedScalingFactor) ?? 2.5
        nGroup = c.contains(.nGroup) ? try c.decodeIfPresent(Int.self, forKey: .nGroup) : 8
        topkGroup = c.contains(.topkGroup) ? try c.decodeIfPresent(Int.self, forKey: .topkGroup) : 4
        routerExpertBias = try c.decodeIfPresent(Bool.self, forKey: .routerExpertBias) ?? (scoringFunc == "sigmoid")
        tieWordEmbeddings = try c.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) ?? false
        quantization = try c.decodeIfPresent(DeepseekV4QuantizationConfig.self, forKey: .quantization)
            ?? a.decodeIfPresent(DeepseekV4QuantizationConfig.self, forKey: .quantizationConfig)
    }
}

extension FrontierSparseMoEConfiguration {
    private static let supportedOutputGates: Set<String> = ["none", "head_wise", "element_wise"]
    private static let supportedValueGates: Set<String> = ["none", "latent_gate", "value_head_wise", "value_element_wise"]

    public var hyperConnectionSpec: HyperConnectionSpec? {
        guard let raw = hcVariant?.lowercased(), raw != "none", let variant = HyperConnectionVariant(rawValue: raw) else {
            return nil
        }
        return HyperConnectionSpec(
            variant: variant,
            expansionRate: hcExpansionRate,
            sinkhornIterations: hcSinkhornIterations,
            sinkhornEps: hcSinkhornEps
        )
    }

    public func isNoPELayer(_ layerIdx: Int) -> Bool {
        noRopeLayerIndices?.contains(layerIdx) ?? false
    }

    public func isMoELayer(_ layerIdx: Int) -> Bool {
        nRoutedExperts > 0 && moeLayerFreq > 0 && layerIdx >= firstKDenseReplace && layerIdx.isMultiple(of: moeLayerFreq)
    }

    public func validated(path: String = "config.json") throws(BasaltError) -> Self {
        guard Self.supportedModelTypes.contains(modelType.lowercased()) else {
            throw .modelConfigurationInvalid(path: path, reason: "unsupported model_type '\(modelType)' for FrontierSparseMoE")
        }
        try validateGeometry(path: path)
        try validateGatesAndHC(path: path)
        try validateRouting(path: path)
        return self
    }

    private func validateGeometry(path: String) throws(BasaltError) {
        let positiveDims = [
            vocabSize, hiddenSize, intermediateSize, moeIntermediateSize,
            numHiddenLayers, numAttentionHeads, kvLoraRank, vHeadDim,
            maxPositionEmbeddings, moeLayerFreq,
        ]
        guard positiveDims.allSatisfy({ $0 > 0 }), firstKDenseReplace >= 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "frontier sparse MoE geometry must be valid")
        }
        let ropeValid = qkNopeHeadDim >= 0 && qkRopeHeadDim >= 0 && qkRopeHeadDim.isMultiple(of: 2)
            && qkNopeHeadDim + qkRopeHeadDim > 0 && (qLoraRank.map { $0 > 0 } ?? true)
        guard ropeValid, rmsNormEps.isFinite, rmsNormEps > 0, ropeTheta.isFinite, ropeTheta > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "frontier sparse MoE geometry must be valid")
        }
    }

    private func validateGatesAndHC(path: String) throws(BasaltError) {
        guard Self.supportedOutputGates.contains(outputGate.lowercased()),
              Self.supportedValueGates.contains(valueGate.lowercased()) else {
            throw .modelConfigurationInvalid(path: path, reason: "frontier sparse MoE output_gate/value_gate must be supported")
        }
        if let rawHC = hcVariant?.lowercased(), rawHC != "none" {
            guard HyperConnectionVariant(rawValue: rawHC) != nil else {
                throw .modelConfigurationInvalid(path: path, reason: "unsupported hc_variant '\(rawHC)' for FrontierSparseMoE")
            }
            if let hc = hyperConnectionSpec { try hc.validate() }
        }
        if let indexTopK, indexTopK <= 0 || indexNHeads <= 0 || indexHeadDim <= 0 {
            throw .modelConfigurationInvalid(path: path, reason: "frontier sparse MoE DSA indexer parameters must be positive")
        }
    }

    private func validateRouting(path: String) throws(BasaltError) {
        guard nRoutedExperts > 0 else { return }
        guard (1 ... nRoutedExperts).contains(numExpertsPerTok), ["sigmoid", "softmax"].contains(scoringFunc),
              routedScalingFactor.isFinite, routedScalingFactor > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "frontier sparse MoE routing parameters must be valid")
        }
    }
}
