import BasaltCore
import Foundation

public struct Qwen4ExpConfiguration: Codable, Sendable {
    public var base: Qwen4Configuration
    public var numExperts: Int
    public var numExpertsPerToken: Int
    public var moeIntermediateSize: Int
    public var sharedExpertIntermediateSize: Int
    public var normTopkProb: Bool
    public var decoderSparseStep: Int
    public var mlpOnlyLayers: [Int]
    public var pleLayerIdx: Int
    public var pleEmbeddingDim: Int
    public var pleVocabSize: Int
    public var pleNGramSize: Int
    public var pleNumShards: Int
    public var latentSize: Int?
    public var latentGroups: Int
    public var expertLabels: [Int]?

    enum OuterKeys: String, CodingKey {
        case textConfig = "text_config"
    }

    enum MoEAndPLEKeys: String, CodingKey {
        case numExperts = "num_experts"
        case numExpertsPerToken = "num_experts_per_token"
        case moeIntermediateSize = "moe_intermediate_size"
        case sharedExpertIntermediateSize = "shared_expert_intermediate_size"
        case normTopkProb = "norm_topk_prob"
        case decoderSparseStep = "decoder_sparse_step"
        case mlpOnlyLayers = "mlp_only_layers"
        case pleLayerIdx = "ple_layer_idx"
        case pleEmbeddingDim = "ple_embedding_dim"
        case pleVocabSize = "ple_vocab_size"
        case pleNGramSize = "ple_ngram_size"
        case pleNumShards = "ple_num_shards"
        case latentSize = "latent_size"
        case latentGroups = "latent_groups"
        case expertLabels = "expert_labels"
    }

    public init(from decoder: Decoder) throws {
        var decodedBase = try Qwen4Configuration(from: decoder)
        if decodedBase.modelType == "qwen4_vision" || decodedBase.modelType == "qwen4_text" {
            decodedBase.modelType = "qwen4_exp"
        }
        self.base = decodedBase

        let outer = try decoder.container(keyedBy: OuterKeys.self)
        let c = outer.contains(.textConfig)
            ? try outer.nestedContainer(keyedBy: MoEAndPLEKeys.self, forKey: .textConfig)
            : try decoder.container(keyedBy: MoEAndPLEKeys.self)

        self.numExperts = try c.decodeIfPresent(Int.self, forKey: .numExperts) ?? 512
        self.numExpertsPerToken = try c.decodeIfPresent(Int.self, forKey: .numExpertsPerToken) ?? 10
        self.moeIntermediateSize = try c.decodeIfPresent(Int.self, forKey: .moeIntermediateSize) ?? 1024
        self.sharedExpertIntermediateSize = try c.decodeIfPresent(Int.self, forKey: .sharedExpertIntermediateSize)
            ?? 1024
        self.normTopkProb = try c.decodeIfPresent(Bool.self, forKey: .normTopkProb) ?? true
        self.decoderSparseStep = try c.decodeIfPresent(Int.self, forKey: .decoderSparseStep) ?? 1
        self.mlpOnlyLayers = try c.decodeIfPresent([Int].self, forKey: .mlpOnlyLayers) ?? []
        self.pleLayerIdx = try c.decodeIfPresent(Int.self, forKey: .pleLayerIdx) ?? 2
        self.pleEmbeddingDim = try c.decodeIfPresent(Int.self, forKey: .pleEmbeddingDim) ?? 160
        self.pleVocabSize = try c.decodeIfPresent(Int.self, forKey: .pleVocabSize) ?? 0
        self.pleNGramSize = try c.decodeIfPresent(Int.self, forKey: .pleNGramSize) ?? 2
        self.pleNumShards = try c.decodeIfPresent(Int.self, forKey: .pleNumShards) ?? 1
        self.latentSize = try c.decodeIfPresent(Int.self, forKey: .latentSize)
        self.latentGroups = try c.decodeIfPresent(Int.self, forKey: .latentGroups) ?? 1
        self.expertLabels = try c.decodeIfPresent([Int].self, forKey: .expertLabels)
    }

    public func encode(to encoder: Encoder) throws {
        try base.encode(to: encoder)
        var c = encoder.container(keyedBy: MoEAndPLEKeys.self)
        try c.encode(numExperts, forKey: .numExperts)
        try c.encode(numExpertsPerToken, forKey: .numExpertsPerToken)
        try c.encode(moeIntermediateSize, forKey: .moeIntermediateSize)
        try c.encode(sharedExpertIntermediateSize, forKey: .sharedExpertIntermediateSize)
        try c.encode(normTopkProb, forKey: .normTopkProb)
        try c.encode(decoderSparseStep, forKey: .decoderSparseStep)
        try c.encode(mlpOnlyLayers, forKey: .mlpOnlyLayers)
        try c.encode(pleLayerIdx, forKey: .pleLayerIdx)
        try c.encode(pleEmbeddingDim, forKey: .pleEmbeddingDim)
        try c.encode(pleVocabSize, forKey: .pleVocabSize)
        try c.encode(pleNGramSize, forKey: .pleNGramSize)
        try c.encode(pleNumShards, forKey: .pleNumShards)
        try c.encodeIfPresent(latentSize, forKey: .latentSize)
        if latentSize != nil {
            try c.encode(latentGroups, forKey: .latentGroups)
            try c.encodeIfPresent(expertLabels, forKey: .expertLabels)
        }
    }

    public func isMoELayer(_ layerIdx: Int) -> Bool {
        !mlpOnlyLayers.contains(layerIdx)
            && numExperts > 0
            && decoderSparseStep > 0
            && ((layerIdx + 1) % decoderSparseStep == 0)
    }

    public func hasPLE(at layerIdx: Int) -> Bool {
        pleVocabSize > 0 && pleEmbeddingDim > 0 && layerIdx == pleLayerIdx
    }

    public func validated() throws(BasaltError) -> Qwen4ExpConfiguration {
        var copy = self
        copy.base = try base.validated()
        guard numExperts >= 0, decoderSparseStep >= 1 else {
            throw .modelConfigurationInvalid(
                path: base.modelType,
                reason: "qwen4_exp requires num_experts >= 0 and decoder_sparse_step >= 1"
            )
        }
        if numExperts > 0 {
            guard numExpertsPerToken >= 1, numExpertsPerToken <= numExperts, moeIntermediateSize > 0 else {
                throw .modelConfigurationInvalid(
                    path: base.modelType,
                    reason: "qwen4_exp requires 1 <= num_experts_per_token <= num_experts and moe_intermediate_size > 0"
                )
            }
        }
        guard pleLayerIdx >= 0, pleNumShards >= 1, pleNGramSize >= 1 else {
            throw .modelConfigurationInvalid(
                path: base.modelType,
                reason: "qwen4_exp requires ple_layer_idx >= 0, ple_num_shards >= 1, and ple_ngram_size >= 1"
            )
        }
        if let latentSize {
            guard latentSize > 0, latentGroups >= 1 else {
                throw .modelConfigurationInvalid(
                    path: base.modelType,
                    reason: "qwen4_exp_latent requires latent_size > 0 and latent_groups >= 1"
                )
            }
            if let expertLabels {
                guard expertLabels.count == numExperts,
                      expertLabels.allSatisfy({ $0 >= 0 && $0 < latentGroups }) else {
                    throw .modelConfigurationInvalid(
                        path: base.modelType,
                        reason: "qwen4_exp_latent expert_labels must match num_experts in 0..<\(latentGroups)"
                    )
                }
            }
        }
        return copy
    }
}
