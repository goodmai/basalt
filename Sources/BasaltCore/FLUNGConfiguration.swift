import Foundation

public struct FLUNGConfiguration: Codable, Sendable, Equatable {
    public static let modelType = "flung"
    public static let supportedModelTypes = ["flung", "flung_8b", "flung-8b"]
    public static let defaultBlockSize = 128
    public static let defaultFlowSteps = 32
    public static let defaultStableStop = 4

    public var modelType: String
    public var vocabSize: Int
    public var hiddenSize: Int
    public var numHiddenLayers: Int
    public var numAttentionHeads: Int
    public var numKeyValueHeads: Int
    public var headDim: Int
    public var intermediateSize: Int
    public var blockSize: Int
    public var flowSteps: Int
    public var stableStop: Int
    public var timeEmbedDim: Int
    public var rmsNormEps: Float
    public var ropeTheta: Float
    public var ropeTraditional: Bool
    public var tieWordEmbeddings: Bool
    public var attentionBias: Bool
    public var maxPositionEmbeddings: Int
    public var eosTokenId: Int?
    public var bosTokenId: Int?

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case vocabSize = "vocab_size"
        case hiddenSize = "hidden_size"
        case numHiddenLayers = "num_hidden_layers"
        case numAttentionHeads = "num_attention_heads"
        case numKeyValueHeads = "num_key_value_heads"
        case headDim = "head_dim"
        case intermediateSize = "intermediate_size"
        case blockSize = "block_size"
        case flowSteps = "flow_steps"
        case stableStop = "stable_stop"
        case timeEmbedDim = "time_embed_dim"
        case rmsNormEps = "rms_norm_eps"
        case ropeTheta = "rope_theta"
        case ropeTraditional = "rope_traditional"
        case tieWordEmbeddings = "tie_word_embeddings"
        case attentionBias = "attention_bias"
        case maxPositionEmbeddings = "max_position_embeddings"
        case eosTokenId = "eos_token_id"
        case bosTokenId = "bos_token_id"
    }

    private enum AliasKeys: String, CodingKey {
        case dModel = "d_model"
        case nLayers = "n_layers"
        case nLayer = "n_layer"
        case nHeads = "n_heads"
        case nKvHeads = "n_kv_heads"
        case mlpHiddenSize = "mlp_hidden_size"
        case flowBlockSize = "flow_block_size"
        case numFlowSteps = "num_flow_steps"
        case numInferenceSteps = "num_inference_steps"
        case steps
        case stableStopSteps = "stable_stop_steps"
        case tEmbedDim = "t_embed_dim"
        case normEps = "norm_eps"
        case ropeBase = "rope_base"
        case tieEmbeddings = "tie_embeddings"
    }

    public init(
        vocabSize: Int = 32_000,
        hiddenSize: Int = 4096,
        numHiddenLayers: Int = 32,
        numAttentionHeads: Int = 32,
        numKeyValueHeads: Int? = nil,
        intermediateSize: Int? = nil
    ) {
        self.modelType = Self.modelType
        self.vocabSize = vocabSize
        self.hiddenSize = hiddenSize
        self.numHiddenLayers = numHiddenLayers
        self.numAttentionHeads = numAttentionHeads
        self.numKeyValueHeads = numKeyValueHeads ?? numAttentionHeads
        self.headDim = numAttentionHeads > 0 ? hiddenSize / numAttentionHeads : 0
        self.intermediateSize = intermediateSize ?? (hiddenSize * 4)
        self.blockSize = Self.defaultBlockSize
        self.flowSteps = Self.defaultFlowSteps
        self.stableStop = Self.defaultStableStop
        self.timeEmbedDim = Self.defaultTimeEmbedDim(hiddenSize: hiddenSize)
        self.rmsNormEps = 1e-5
        self.ropeTheta = 500_000.0
        self.ropeTraditional = false
        self.tieWordEmbeddings = false
        self.attentionBias = false
        self.maxPositionEmbeddings = 32_768
        self.eosTokenId = nil
        self.bosTokenId = nil
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let a = try decoder.container(keyedBy: AliasKeys.self)

        modelType = try c.decodeIfPresent(String.self, forKey: .modelType) ?? Self.modelType
        vocabSize = try c.decode(Int.self, forKey: .vocabSize)
        hiddenSize = try Self.requiredInt(c, .hiddenSize, a, [.dModel])
        numHiddenLayers = try Self.requiredInt(c, .numHiddenLayers, a, [.nLayers, .nLayer])
        numAttentionHeads = try Self.requiredInt(c, .numAttentionHeads, a, [.nHeads])
        numKeyValueHeads = try Self.firstInt(c, [.numKeyValueHeads], a, [.nKvHeads]) ?? numAttentionHeads
        headDim = try Self.decodeHeadDim(c, hiddenSize: hiddenSize, heads: numAttentionHeads)
        intermediateSize = try Self.firstInt(c, [.intermediateSize], a, [.mlpHiddenSize]) ?? (hiddenSize * 4)
        blockSize = try Self.firstInt(c, [.blockSize], a, [.flowBlockSize]) ?? Self.defaultBlockSize
        flowSteps = try Self.firstInt(c, [.flowSteps], a, [.numFlowSteps, .numInferenceSteps, .steps])
            ?? Self.defaultFlowSteps
        stableStop = try Self.firstInt(c, [.stableStop], a, [.stableStopSteps]) ?? Self.defaultStableStop
        timeEmbedDim = try Self.firstInt(c, [.timeEmbedDim], a, [.tEmbedDim])
            ?? Self.defaultTimeEmbedDim(hiddenSize: hiddenSize)
        rmsNormEps = try Self.firstFloat(c, .rmsNormEps, a, .normEps) ?? 1e-5
        ropeTheta = try Self.firstFloat(c, .ropeTheta, a, .ropeBase) ?? 500_000.0
        ropeTraditional = try c.decodeIfPresent(Bool.self, forKey: .ropeTraditional) ?? false
        tieWordEmbeddings = try Self.decodeTieWordEmbeddings(c, a)
        attentionBias = try c.decodeIfPresent(Bool.self, forKey: .attentionBias) ?? false
        maxPositionEmbeddings = try c.decodeIfPresent(Int.self, forKey: .maxPositionEmbeddings) ?? 32_768
        eosTokenId = try Self.decodeEOSTokenId(from: c)
        bosTokenId = try c.decodeIfPresent(Int.self, forKey: .bosTokenId)
    }
}

extension FLUNGConfiguration {
    public var queryDim: Int { numAttentionHeads * headDim }
    public var kvDim: Int { numKeyValueHeads * headDim }
    public var gqaRatio: Int { numKeyValueHeads > 0 ? numAttentionHeads / numKeyValueHeads : 1 }
    public var flowScheduleStepSize: Float { 1.0 / Float(max(1, flowSteps)) }

    public func validated() throws(BasaltError) -> FLUNGConfiguration {
        try validateDimensions()
        try validateAttention()
        try validateFlowAndNumerics()
        return self
    }

    private func validateDimensions() throws(BasaltError) {
        guard vocabSize > 0, hiddenSize > 0, numHiddenLayers > 0,
              intermediateSize > 0, maxPositionEmbeddings > 0 else {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "flung requires positive vocab_size, hidden_size, num_hidden_layers, intermediate_size, and max_position_embeddings"
            )
        }
    }

    private func validateAttention() throws(BasaltError) {
        guard numAttentionHeads > 0, numKeyValueHeads > 0,
              numAttentionHeads.isMultiple(of: numKeyValueHeads),
              headDim > 0, headDim.isMultiple(of: 2) else {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "flung requires positive num_attention_heads divisible by num_key_value_heads and positive even head_dim"
            )
        }
    }

    private func validateFlowAndNumerics() throws(BasaltError) {
        guard blockSize >= 1, flowSteps >= 1, stableStop >= 0 else {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "flung requires block_size >= 1 (\(blockSize)), flow_steps >= 1 (\(flowSteps)), and stable_stop >= 0 (\(stableStop))"
            )
        }
        guard timeEmbedDim >= 2, timeEmbedDim.isMultiple(of: 2),
              rmsNormEps.isFinite, rmsNormEps > 0,
              ropeTheta.isFinite, ropeTheta > 0 else {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "flung requires positive even time_embed_dim (\(timeEmbedDim)) and finite positive rms_norm_eps/rope_theta"
            )
        }
    }

    private static func defaultTimeEmbedDim(hiddenSize: Int) -> Int {
        let target = min(max(hiddenSize, 2), 256)
        return target - (target % 2)
    }

    private static func decodeHeadDim(
        _ primary: KeyedDecodingContainer<CodingKeys>,
        hiddenSize: Int,
        heads: Int
    ) throws -> Int {
        if let explicit = try primary.decodeIfPresent(Int.self, forKey: .headDim) {
            return explicit
        }
        return heads > 0 ? hiddenSize / heads : 0
    }

    private static func firstFloat(
        _ primary: KeyedDecodingContainer<CodingKeys>,
        _ primaryKey: CodingKeys,
        _ alias: KeyedDecodingContainer<AliasKeys>,
        _ aliasKey: AliasKeys
    ) throws -> Float? {
        if let value = try primary.decodeIfPresent(Float.self, forKey: primaryKey) { return value }
        return try alias.decodeIfPresent(Float.self, forKey: aliasKey)
    }

    private static func decodeTieWordEmbeddings(
        _ primary: KeyedDecodingContainer<CodingKeys>,
        _ alias: KeyedDecodingContainer<AliasKeys>
    ) throws -> Bool {
        if let value = try primary.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) { return value }
        return try alias.decodeIfPresent(Bool.self, forKey: .tieEmbeddings) ?? false
    }

    private static func firstInt(
        _ primary: KeyedDecodingContainer<CodingKeys>,
        _ primaryKeys: [CodingKeys],
        _ alias: KeyedDecodingContainer<AliasKeys>,
        _ aliasKeys: [AliasKeys]
    ) throws -> Int? {
        for key in primaryKeys {
            if let value = try primary.decodeIfPresent(Int.self, forKey: key) { return value }
        }
        for key in aliasKeys {
            if let value = try alias.decodeIfPresent(Int.self, forKey: key) { return value }
        }
        return nil
    }

    private static func requiredInt(
        _ primary: KeyedDecodingContainer<CodingKeys>,
        _ primaryKey: CodingKeys,
        _ alias: KeyedDecodingContainer<AliasKeys>,
        _ aliasKeys: [AliasKeys]
    ) throws -> Int {
        if let value = try firstInt(primary, [primaryKey], alias, aliasKeys) {
            return value
        }
        return try primary.decode(Int.self, forKey: primaryKey)
    }

    private static func decodeEOSTokenId(from container: KeyedDecodingContainer<CodingKeys>) throws -> Int? {
        if let single = try? container.decodeIfPresent(Int.self, forKey: .eosTokenId) {
            return single
        }
        if let multiple = try? container.decodeIfPresent([Int].self, forKey: .eosTokenId) {
            return multiple.first
        }
        return nil
    }
}
