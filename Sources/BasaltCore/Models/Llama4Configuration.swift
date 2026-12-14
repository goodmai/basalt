import Foundation

public struct Llama4VisionConfig: Codable, Sendable, Equatable {
    public var hiddenSize: Int = 1408
    public var intermediateSize: Int = 5632
    public var numHiddenLayers: Int = 34
    public var numAttentionHeads: Int = 16
    public var imageSize: Int = 336
    public var patchSize: Int = 14
    public var numChannels: Int = 3
    public var pixelShuffleRatio: Float = 0.5
    public var projectorInputDim: Int? = nil
    public var projectorOutputDim: Int = 4096
    public var normEps: Float = 1e-5
    public var ropeTheta: Float = 10_000.0

    enum CodingKeys: String, CodingKey {
        case hiddenSize = "hidden_size", intermediateSize = "intermediate_size"
        case numHiddenLayers = "num_hidden_layers", numAttentionHeads = "num_attention_heads"
        case imageSize = "image_size", patchSize = "patch_size", numChannels = "num_channels"
        case pixelShuffleRatio = "pixel_shuffle_ratio"
        case projectorInputDim = "projector_input_dim", projectorOutputDim = "projector_output_dim"
        case normEps = "norm_eps", ropeTheta = "rope_theta"
    }

    private enum AliasKeys: String, CodingKey {
        case visionOutputDim = "vision_output_dim", layerNormEps = "layer_norm_eps"
    }

    public var headDim: Int { hiddenSize / max(1, numAttentionHeads) }
    public var gridSide: Int { max(1, imageSize / max(1, patchSize)) }
    public var shuffleFactor: Int {
        guard pixelShuffleRatio.isFinite, pixelShuffleRatio > 0 else { return 1 }
        return max(1, Int((Float(1.0) / max(pixelShuffleRatio, Float(1e-4))).rounded()))
    }
    public var resolvedProjectorInputDim: Int { projectorInputDim ?? projectorOutputDim }

    public init(_ configure: (inout Self) -> Void = { _ in }) { configure(&self) }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let a = try decoder.container(keyedBy: AliasKeys.self)
        hiddenSize = try c.decodeIfPresent(Int.self, forKey: .hiddenSize) ?? 1408
        intermediateSize = try c.decodeIfPresent(Int.self, forKey: .intermediateSize) ?? 5632
        numHiddenLayers = try c.decodeIfPresent(Int.self, forKey: .numHiddenLayers) ?? 34
        numAttentionHeads = try c.decodeIfPresent(Int.self, forKey: .numAttentionHeads) ?? 16
        imageSize = try c.decodeIfPresent(Int.self, forKey: .imageSize) ?? 336
        patchSize = try c.decodeIfPresent(Int.self, forKey: .patchSize) ?? 14
        numChannels = try c.decodeIfPresent(Int.self, forKey: .numChannels) ?? 3
        pixelShuffleRatio = try c.decodeIfPresent(Float.self, forKey: .pixelShuffleRatio) ?? 0.5
        let fallbackProj = hiddenSize == 1408 ? 4096 : intermediateSize
        projectorInputDim = try c.decodeIfPresent(Int.self, forKey: .projectorInputDim)
        projectorOutputDim = try c.decodeIfPresent(Int.self, forKey: .projectorOutputDim)
            ?? a.decodeIfPresent(Int.self, forKey: .visionOutputDim)
            ?? fallbackProj
        normEps = try c.decodeIfPresent(Float.self, forKey: .normEps)
            ?? a.decodeIfPresent(Float.self, forKey: .layerNormEps)
            ?? 1e-5
        ropeTheta = try c.decodeIfPresent(Float.self, forKey: .ropeTheta) ?? 10_000.0
    }

    public func validated(path: String = "config.json") throws(BasaltError) -> Self {
        guard hiddenSize > 0, intermediateSize > 0, numHiddenLayers > 0, numAttentionHeads > 0,
              hiddenSize.isMultiple(of: numAttentionHeads), headDim.isMultiple(of: 4),
              imageSize > 0, patchSize > 0, imageSize >= patchSize, numChannels > 0,
              pixelShuffleRatio.isFinite, pixelShuffleRatio > 0, pixelShuffleRatio <= 1,
              projectorOutputDim > 0, resolvedProjectorInputDim > 0,
              normEps.isFinite, normEps > 0, ropeTheta.isFinite, ropeTheta > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "llama4 vision_config dimensions and shuffle settings must be positive")
        }
        return self
    }
}

public struct Llama4Configuration: Codable, Sendable, Equatable {
    public static let modelType = "llama4"
    public static let textModelType = "llama4_text"
    public static let supportedModelTypes = [modelType, textModelType, "llama-4"]

    public var modelType: String = Llama4Configuration.modelType
    public var vocabSize: Int = 202_048
    public var hiddenSize: Int = 5120
    public var intermediateSize: Int = 8192
    public var intermediateSizeMLP: Int = 16_384
    public var numHiddenLayers: Int = 48
    public var numAttentionHeads: Int = 40
    public var numKeyValueHeads: Int = 8
    public var headDim: Int = 128
    public var attentionBias: Bool = false
    public var rmsNormEps: Float = 1e-5
    public var ropeTheta: Float = 500_000.0
    public var maxPositionEmbeddings: Int = 10_485_760
    public var attentionChunkSize: Int = 8192
    public var noRopeLayers: [Int]? = nil
    public var noRopeLayerInterval: Int = 4
    public var useQKNorm: Bool = true
    public var attnTemperatureTuning: Bool = true
    public var floorScale: Float = 8192.0
    public var attnScale: Float = 0.1
    public var numLocalExperts: Int = 16
    public var numExpertsPerTok: Int = 1
    public var interleaveMoELayerStep: Int = 1
    public var moeLayers: [Int]? = nil
    public var tieWordEmbeddings: Bool = false
    public var imageTokenIndex: Int = 200_092
    public var visionConfig: Llama4VisionConfig? = nil
    public var quantization: DeepseekV4QuantizationConfig? = nil

    public init(_ configure: (inout Self) -> Void = { _ in }) { configure(&self) }
}

extension Llama4Configuration {
    private enum WrapperKeys: String, CodingKey {
        case modelType = "model_type", textConfig = "text_config", visionConfig = "vision_config"
        case imageTokenIndex = "image_token_index", imageTokenId = "image_token_id"
        case quantization, quantizationConfig = "quantization_config"
    }

    private enum CodingKeys: String, CodingKey {
        case modelType = "model_type", vocabSize = "vocab_size", hiddenSize = "hidden_size"
        case intermediateSize = "intermediate_size", intermediateSizeMLP = "intermediate_size_mlp"
        case numHiddenLayers = "num_hidden_layers", numAttentionHeads = "num_attention_heads"
        case numKeyValueHeads = "num_key_value_heads", headDim = "head_dim"
        case attentionBias = "attention_bias", rmsNormEps = "rms_norm_eps", ropeTheta = "rope_theta"
        case maxPositionEmbeddings = "max_position_embeddings", attentionChunkSize = "attention_chunk_size"
        case noRopeLayers = "no_rope_layers", noRopeLayerInterval = "no_rope_layer_interval"
        case useQKNorm = "use_qk_norm", attnTemperatureTuning = "attn_temperature_tuning"
        case floorScale = "floor_scale", attnScale = "attn_scale"
        case numLocalExperts = "num_local_experts", numExpertsPerTok = "num_experts_per_tok"
        case interleaveMoELayerStep = "interleave_moe_layer_step", moeLayers = "moe_layers"
        case tieWordEmbeddings = "tie_word_embeddings", imageTokenIndex = "image_token_index"
        case visionConfig = "vision_config", quantization
    }

    private enum AliasKeys: String, CodingKey {
        case numExperts = "num_experts", quantizationConfig = "quantization_config"
        case ropeParameters = "rope_parameters", imageTokenId = "image_token_id"
    }

    public init(from decoder: any Decoder) throws {
        let wrap = try decoder.container(keyedBy: WrapperKeys.self)
        if wrap.contains(.textConfig) {
            var nested = try wrap.decode(Self.self, forKey: .textConfig)
            if let mt = try wrap.decodeIfPresent(String.self, forKey: .modelType) { nested.modelType = mt }
            if let imgIdx = try wrap.decodeIfPresent(Int.self, forKey: .imageTokenIndex)
                ?? wrap.decodeIfPresent(Int.self, forKey: .imageTokenId) {
                nested.imageTokenIndex = imgIdx
            }
            nested.visionConfig = try nested.visionConfig ?? wrap.decodeIfPresent(Llama4VisionConfig.self, forKey: .visionConfig)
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
        vocabSize = try c.decodeIfPresent(Int.self, forKey: .vocabSize) ?? 202_048
        hiddenSize = try c.decodeIfPresent(Int.self, forKey: .hiddenSize) ?? 5120
        intermediateSize = try c.decodeIfPresent(Int.self, forKey: .intermediateSize) ?? 8192
        intermediateSizeMLP = try c.decodeIfPresent(Int.self, forKey: .intermediateSizeMLP) ?? 16_384
        numHiddenLayers = try c.decodeIfPresent(Int.self, forKey: .numHiddenLayers) ?? 48
        numAttentionHeads = try c.decodeIfPresent(Int.self, forKey: .numAttentionHeads) ?? 40
        numKeyValueHeads = try c.decodeIfPresent(Int.self, forKey: .numKeyValueHeads) ?? 8
        headDim = try c.decodeIfPresent(Int.self, forKey: .headDim) ?? (hiddenSize / max(1, numAttentionHeads))
        attentionBias = try c.decodeIfPresent(Bool.self, forKey: .attentionBias) ?? false
        rmsNormEps = try c.decodeIfPresent(Float.self, forKey: .rmsNormEps) ?? 1e-5
        let rp = try a.decodeIfPresent([String: DeepseekV4ConfigScalar].self, forKey: .ropeParameters)
        ropeTheta = try c.decodeIfPresent(Float.self, forKey: .ropeTheta) ?? rp?["rope_theta"]?.asFloat() ?? 500_000.0
        maxPositionEmbeddings = try c.decodeIfPresent(Int.self, forKey: .maxPositionEmbeddings) ?? 10_485_760
        attentionChunkSize = try c.decodeIfPresent(Int.self, forKey: .attentionChunkSize) ?? 8192
        noRopeLayers = try c.decodeIfPresent([Int].self, forKey: .noRopeLayers)
        noRopeLayerInterval = try c.decodeIfPresent(Int.self, forKey: .noRopeLayerInterval) ?? 4
        useQKNorm = try c.decodeIfPresent(Bool.self, forKey: .useQKNorm) ?? true
        if let flag = try? c.decodeIfPresent(Bool.self, forKey: .attnTemperatureTuning) {
            attnTemperatureTuning = flag
        } else if let intFlag = try? c.decodeIfPresent(Int.self, forKey: .attnTemperatureTuning) {
            attnTemperatureTuning = intFlag != 0
        }
        floorScale = try c.decodeIfPresent(Float.self, forKey: .floorScale) ?? 8192.0
        attnScale = try c.decodeIfPresent(Float.self, forKey: .attnScale) ?? 0.1
        numLocalExperts = try c.decodeIfPresent(Int.self, forKey: .numLocalExperts) ?? a.decodeIfPresent(Int.self, forKey: .numExperts) ?? 16
        numExpertsPerTok = try c.decodeIfPresent(Int.self, forKey: .numExpertsPerTok) ?? 1
        interleaveMoELayerStep = try c.decodeIfPresent(Int.self, forKey: .interleaveMoELayerStep) ?? 1
        moeLayers = try c.decodeIfPresent([Int].self, forKey: .moeLayers)
        tieWordEmbeddings = try c.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) ?? false
        imageTokenIndex = try c.decodeIfPresent(Int.self, forKey: .imageTokenIndex)
            ?? a.decodeIfPresent(Int.self, forKey: .imageTokenId)
            ?? 200_092
        visionConfig = try c.decodeIfPresent(Llama4VisionConfig.self, forKey: .visionConfig)
        quantization = try c.decodeIfPresent(DeepseekV4QuantizationConfig.self, forKey: .quantization)
            ?? a.decodeIfPresent(DeepseekV4QuantizationConfig.self, forKey: .quantizationConfig)
    }

    public func isRoPEChunkedLayer(_ layerIdx: Int) -> Bool {
        if let noRopeLayers, noRopeLayers.indices.contains(layerIdx) {
            return noRopeLayers[layerIdx] != 0
        }
        return !(layerIdx + 1).isMultiple(of: max(1, noRopeLayerInterval))
    }

    public func isMoELayer(_ layerIdx: Int) -> Bool {
        guard numLocalExperts > 0 else { return false }
        if let moeLayers { return moeLayers.contains(layerIdx) }
        guard interleaveMoELayerStep > 0 else { return false }
        return (layerIdx + 1).isMultiple(of: interleaveMoELayerStep)
    }

    public func validated(path: String = "config.json") throws(BasaltError) -> Self {
        guard Self.supportedModelTypes.contains(modelType.lowercased()) else {
            throw .modelConfigurationInvalid(path: path, reason: "unsupported model_type '\(modelType)' for Llama4")
        }
        guard vocabSize > 0, hiddenSize > 0, intermediateSize > 0, intermediateSizeMLP > 0,
              numHiddenLayers > 0, numAttentionHeads > 0, numKeyValueHeads > 0,
              numAttentionHeads.isMultiple(of: numKeyValueHeads), headDim > 0, headDim.isMultiple(of: 2),
              attentionChunkSize > 0, noRopeLayerInterval > 0, interleaveMoELayerStep > 0,
              rmsNormEps.isFinite, rmsNormEps > 0, ropeTheta.isFinite, ropeTheta > 0,
              floorScale.isFinite, floorScale > 0, attnScale.isFinite else {
            throw .modelConfigurationInvalid(path: path, reason: "llama4 dimensions, heads, and iRoPE settings must be positive")
        }
        if let noRopeLayers, noRopeLayers.count != numHiddenLayers {
            throw .modelConfigurationInvalid(path: path, reason: "llama4 no_rope_layers length must match num_hidden_layers")
        }
        if numLocalExperts > 0, !(1 ... numLocalExperts).contains(numExpertsPerTok) {
            throw .modelConfigurationInvalid(path: path, reason: "llama4 num_experts_per_tok must be within 1...num_local_experts")
        }
        if let visionConfig { _ = try visionConfig.validated(path: path) }
        return self
    }
}
