import Foundation
import BasaltCore

public enum ModernBERTPoolingStrategy: String, Sendable, Equatable, Codable {
    case mean
    case cls
    case max
    case last
}

public enum ModernBERTActivation: String, Sendable, Equatable {
    case gelu
    case geluPytorchTanh = "gelu_pytorch_tanh"
    case geluNew = "gelu_new"
    case geluFast = "gelu_fast"
    case silu

    public static func parse(_ raw: String, path: String, field: String) throws(BasaltError) -> ModernBERTActivation {
        switch raw.lowercased() {
        case "gelu": return .gelu
        case "gelu_pytorch_tanh": return .geluPytorchTanh
        case "gelu_new": return .geluNew
        case "gelu_fast", "quick_gelu": return .geluFast
        case "silu": return .silu
        default:
            throw .modelConfigurationInvalid(path: path, reason: "unsupported ModernBERT \(field) '\(raw)'")
        }
    }
}

public struct ModernBERTConfiguration: Decodable, Sendable, Equatable {
    public static let modelType = "modernbert"

    public let modelType: String
    public let vocabSize: Int
    public let hiddenSize: Int
    public let intermediateSize: Int
    public let numHiddenLayers: Int
    public let numAttentionHeads: Int
    public let maxPositionEmbeddings: Int
    public let normEps: Float
    public let normBias: Bool
    public let globalAttnEveryNLayers: Int
    public let localAttention: Int
    public let globalRopeTheta: Float
    public let localRopeTheta: Float
    public let attentionBias: Bool
    public let mlpBias: Bool
    public let classifierBias: Bool
    public let classifierActivation: String
    public let classifierPooling: String
    public let decoderBias: Bool
    public let tieWordEmbeddings: Bool
    public let padTokenId: Int
    public let clsTokenId: Int?
    public let sepTokenId: Int?
    public let maskTokenId: Int?
    public let architectures: [String]

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case vocabSize = "vocab_size"
        case hiddenSize = "hidden_size"
        case intermediateSize = "intermediate_size"
        case numHiddenLayers = "num_hidden_layers"
        case numAttentionHeads = "num_attention_heads"
        case maxPositionEmbeddings = "max_position_embeddings"
        case normEps = "norm_eps"
        case layerNormEps = "layer_norm_eps"
        case normBias = "norm_bias"
        case globalAttnEveryNLayers = "global_attn_every_n_layers"
        case localAttention = "local_attention"
        case globalRopeTheta = "global_rope_theta"
        case localRopeTheta = "local_rope_theta"
        case attentionBias = "attention_bias"
        case mlpBias = "mlp_bias"
        case classifierBias = "classifier_bias"
        case classifierActivation = "classifier_activation"
        case classifierPooling = "classifier_pooling"
        case decoderBias = "decoder_bias"
        case tieWordEmbeddings = "tie_word_embeddings"
        case padTokenId = "pad_token_id"
        case clsTokenId = "cls_token_id"
        case sepTokenId = "sep_token_id"
        case maskTokenId = "mask_token_id"
        case architectures
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        modelType = try c.decodeIfPresent(String.self, forKey: .modelType) ?? Self.modelType
        vocabSize = try c.decodeIfPresent(Int.self, forKey: .vocabSize) ?? 50_368
        hiddenSize = try c.decodeIfPresent(Int.self, forKey: .hiddenSize) ?? 768
        intermediateSize = try c.decodeIfPresent(Int.self, forKey: .intermediateSize) ?? 1_152
        numHiddenLayers = try c.decodeIfPresent(Int.self, forKey: .numHiddenLayers) ?? 22
        numAttentionHeads = try c.decodeIfPresent(Int.self, forKey: .numAttentionHeads) ?? 12
        maxPositionEmbeddings = try c.decodeIfPresent(Int.self, forKey: .maxPositionEmbeddings) ?? 8_192
        let decodedNormEps = try c.decodeIfPresent(Float.self, forKey: .normEps)
        let fallbackEps = try c.decodeIfPresent(Float.self, forKey: .layerNormEps)
        normEps = decodedNormEps ?? fallbackEps ?? 1e-5
        normBias = try c.decodeIfPresent(Bool.self, forKey: .normBias) ?? false
        globalAttnEveryNLayers = try c.decodeIfPresent(Int.self, forKey: .globalAttnEveryNLayers) ?? 3
        localAttention = try c.decodeIfPresent(Int.self, forKey: .localAttention) ?? 128
        globalRopeTheta = try c.decodeIfPresent(Float.self, forKey: .globalRopeTheta) ?? 160_000.0
        localRopeTheta = try c.decodeIfPresent(Float.self, forKey: .localRopeTheta) ?? 10_000.0
        attentionBias = try c.decodeIfPresent(Bool.self, forKey: .attentionBias) ?? false
        mlpBias = try c.decodeIfPresent(Bool.self, forKey: .mlpBias) ?? false
        classifierBias = try c.decodeIfPresent(Bool.self, forKey: .classifierBias) ?? false
        classifierActivation = try c.decodeIfPresent(String.self, forKey: .classifierActivation) ?? "gelu"
        classifierPooling = try c.decodeIfPresent(String.self, forKey: .classifierPooling) ?? "cls"
        decoderBias = try c.decodeIfPresent(Bool.self, forKey: .decoderBias) ?? true
        tieWordEmbeddings = try c.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) ?? true
        padTokenId = try c.decodeIfPresent(Int.self, forKey: .padTokenId) ?? 50_283
        clsTokenId = try c.decodeIfPresent(Int.self, forKey: .clsTokenId)
        sepTokenId = try c.decodeIfPresent(Int.self, forKey: .sepTokenId)
        maskTokenId = try c.decodeIfPresent(Int.self, forKey: .maskTokenId)
        architectures = try c.decodeIfPresent([String].self, forKey: .architectures) ?? []
    }

    public var headDim: Int {
        hiddenSize / max(1, numAttentionHeads)
    }

    public var localWindowRadius: Int {
        max(0, localAttention / 2)
    }

    public func isGlobalLayer(_ layerIndex: Int) -> Bool {
        layerIndex % max(1, globalAttnEveryNLayers) == 0
    }

    public func ropeTheta(forLayer layerIndex: Int) -> Float {
        isGlobalLayer(layerIndex) ? globalRopeTheta : localRopeTheta
    }

    public var defaultPoolingStrategy: ModernBERTPoolingStrategy {
        switch classifierPooling.lowercased() {
        case "mean": .mean
        case "max": .max
        case "last": .last
        default: .cls
        }
    }

    public var resolvedClassifierActivation: ModernBERTActivation {
        (try? ModernBERTActivation.parse(classifierActivation, path: "", field: "classifier_activation")) ?? .gelu
    }

    public var hasMaskedLMArchitecture: Bool {
        architectures.contains { $0.localizedCaseInsensitiveContains("ForMaskedLM") }
    }

    public static func decode(from data: Data, path: String) throws(BasaltError) -> ModernBERTConfiguration {
        let config: ModernBERTConfiguration
        do {
            config = try JSONDecoder.json5().decode(ModernBERTConfiguration.self, from: data)
        } catch {
            throw .modelConfigurationInvalid(path: path, reason: "invalid ModernBERT config.json: \(error.localizedDescription)")
        }
        try config.validate(path: path)
        return config
    }

    public func validate(path: String) throws(BasaltError) {
        guard vocabSize > 0, hiddenSize > 0, intermediateSize > 0, numHiddenLayers > 0, numAttentionHeads > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "ModernBERT vocab_size, hidden_size, intermediate_size, num_hidden_layers and num_attention_heads must be positive")
        }
        guard maxPositionEmbeddings > 0, globalAttnEveryNLayers > 0, localAttention > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "ModernBERT max_position_embeddings, global_attn_every_n_layers and local_attention must be positive")
        }
        guard hiddenSize % numAttentionHeads == 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "ModernBERT hidden_size (\(hiddenSize)) must be divisible by num_attention_heads (\(numAttentionHeads))")
        }
        guard (hiddenSize / numAttentionHeads) % 2 == 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "ModernBERT head_dim (\(hiddenSize / numAttentionHeads)) must be even for RoPE")
        }
        guard normEps.isFinite, normEps > 0, globalRopeTheta.isFinite, globalRopeTheta > 0, localRopeTheta.isFinite, localRopeTheta > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "ModernBERT norm_eps, global_rope_theta and local_rope_theta must be positive and finite")
        }
        _ = try ModernBERTActivation.parse(classifierActivation, path: path, field: "classifier_activation")
    }
}
