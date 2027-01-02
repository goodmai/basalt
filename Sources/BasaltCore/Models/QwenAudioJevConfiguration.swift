import Foundation

private func decodeOr<T: Decodable, K: CodingKey>(
    _ container: KeyedDecodingContainer<K>,
    _ key: K,
    _ fallback: @autoclosure () -> T
) throws -> T {
    try container.decodeIfPresent(T.self, forKey: key) ?? fallback()
}

public struct QwenAudioJevAudioConfig: Codable, Sendable, Equatable {
    public static let maxBlocks = 256
    public static let maxAdaptorLayers = 64
    public var inputSize: Int = 128
    public var convDim: Int? = nil
    public var encoderDim: Int = 1536
    public var numBlocks: Int = 5
    public var attentionHeads: Int = 16
    public var kvHeads: Int? = nil
    public var headDim: Int? = nil
    public var intermediateSize: Int? = nil
    public var kernelSize: Int = 31
    public var convKernelSize: Int = 3
    public var blockCausalSize: Int? = nil
    public var adaptorDownsampleRate: Int = 4
    public var adaptorNumLayers: Int = 0
    public var adaptorFfnDim: Int = 2048
    public var adaptorAttentionHeads: Int? = nil
    public var windowSize: Int = 6000
    public var rmsNormEps: Float = 1e-6
    public var ropeTheta: Float = 1_000_000.0
    public var hiddenAct: String = "gelu"

    public var resolvedConvDim: Int { convDim ?? encoderDim }
    public var resolvedKVHeads: Int { kvHeads ?? attentionHeads }
    public var resolvedHeadDim: Int { headDim ?? (encoderDim / max(1, attentionHeads)) }
    public var resolvedIntermediateSize: Int {
        if let intermediateSize { return intermediateSize }
        let (prod, overflow) = encoderDim.multipliedReportingOverflow(by: 4)
        return overflow ? 0 : prod
    }
    public var resolvedAdaptorAttentionHeads: Int { adaptorAttentionHeads ?? 8 }
    public var convDownsampleRate: Int { 4 }
    public var totalFrameStride: Int {
        let (prod, overflow) = adaptorDownsampleRate.multipliedReportingOverflow(by: 4)
        return overflow ? 0 : prod
    }

    enum CodingKeys: String, CodingKey {
        case inputSize = "input_size"
        case convDim = "conv_dim"
        case encoderDim = "encoder_dim"
        case numBlocks = "num_blocks"
        case attentionHeads = "attention_heads"
        case kvHeads = "kv_heads"
        case headDim = "head_dim"
        case intermediateSize = "intermediate_size"
        case kernelSize = "kernel_size"
        case convKernelSize = "conv_kernel_size"
        case blockCausalSize = "block_causal_size"
        case adaptorDownsampleRate = "adaptor_downsample_rate"
        case adaptorNumLayers = "adaptor_num_layers"
        case adaptorFfnDim = "adaptor_ffn_dim"
        case adaptorAttentionHeads = "adaptor_attention_heads"
        case windowSize = "window_size"
        case rmsNormEps = "rms_norm_eps"
        case ropeTheta = "rope_theta"
        case hiddenAct = "hidden_act"
    }

    public init() {}

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        inputSize = try decodeOr(c, .inputSize, 128)
        convDim = try c.decodeIfPresent(Int.self, forKey: .convDim)
        encoderDim = try decodeOr(c, .encoderDim, 1536)
        numBlocks = try decodeOr(c, .numBlocks, 5)
        attentionHeads = try decodeOr(c, .attentionHeads, 16)
        kvHeads = try c.decodeIfPresent(Int.self, forKey: .kvHeads)
        headDim = try c.decodeIfPresent(Int.self, forKey: .headDim)
        intermediateSize = try c.decodeIfPresent(Int.self, forKey: .intermediateSize)
        kernelSize = try decodeOr(c, .kernelSize, 31)
        convKernelSize = try decodeOr(c, .convKernelSize, 3)
        blockCausalSize = try c.decodeIfPresent(Int.self, forKey: .blockCausalSize)
        adaptorDownsampleRate = try decodeOr(c, .adaptorDownsampleRate, 4)
        adaptorNumLayers = try decodeOr(c, .adaptorNumLayers, 0)
        adaptorFfnDim = try decodeOr(c, .adaptorFfnDim, 2048)
        adaptorAttentionHeads = try c.decodeIfPresent(Int.self, forKey: .adaptorAttentionHeads)
        windowSize = try decodeOr(c, .windowSize, 6000)
        rmsNormEps = try decodeOr(c, .rmsNormEps, 1e-6)
        ropeTheta = try decodeOr(c, .ropeTheta, 1_000_000.0)
        hiddenAct = try decodeOr(c, .hiddenAct, "gelu")
    }

    public func validated(path: String = "audio_config") throws(BasaltError) -> Self {
        try validateEncoderGeometry(path: path)
        try validateAdaptorAndNorms(path: path)
        return self
    }

    private func validateEncoderGeometry(path: String) throws(BasaltError) {
        let int32Max = Int(Int32.max)
        let positives = [inputSize, resolvedConvDim, encoderDim, numBlocks, attentionHeads, resolvedIntermediateSize]
        guard positives.allSatisfy({ $0 > 0 && $0 <= int32Max }), numBlocks <= Self.maxBlocks else {
            throw .modelConfigurationInvalid(path: path, reason: "audio encoder dimensions must be positive within Int32/layer bounds")
        }
        guard resolvedKVHeads > 0, resolvedKVHeads <= int32Max, attentionHeads.isMultiple(of: resolvedKVHeads) else {
            throw .modelConfigurationInvalid(path: path, reason: "attention_heads (\(attentionHeads)) must be divisible by kv_heads (\(resolvedKVHeads))")
        }
        if headDim == nil, !encoderDim.isMultiple(of: attentionHeads) {
            throw .modelConfigurationInvalid(path: path, reason: "encoder_dim (\(encoderDim)) must be divisible by attention_heads (\(attentionHeads)) when head_dim is omitted")
        }
        guard resolvedHeadDim > 0, resolvedHeadDim <= int32Max, resolvedHeadDim.isMultiple(of: 2) else {
            throw .modelConfigurationInvalid(path: path, reason: "audio encoder head_dim (\(resolvedHeadDim)) must be a positive even integer")
        }
        let (qDim, qOverflow) = attentionHeads.multipliedReportingOverflow(by: resolvedHeadDim)
        let (kvDim, kvOverflow) = resolvedKVHeads.multipliedReportingOverflow(by: resolvedHeadDim)
        guard !qOverflow, !kvOverflow, qDim <= int32Max, kvDim <= int32Max else {
            throw .modelConfigurationInvalid(path: path, reason: "audio encoder attention projection dimensions exceed Int32.max")
        }
        guard kernelSize > 0, kernelSize <= int32Max, !kernelSize.isMultiple(of: 2),
              convKernelSize > 0, convKernelSize <= int32Max, !convKernelSize.isMultiple(of: 2) else {
            throw .modelConfigurationInvalid(path: path, reason: "audio encoder kernel sizes must be positive odd integers within Int32.max")
        }
    }

    private func validateAdaptorAndNorms(path: String) throws(BasaltError) {
        let int32Max = Int(Int32.max)
        if let blockCausalSize {
            guard blockCausalSize >= 0, blockCausalSize <= int32Max else {
                throw .modelConfigurationInvalid(path: path, reason: "block_causal_size must be in 0...\(int32Max)")
            }
        }
        guard adaptorDownsampleRate > 0, adaptorDownsampleRate <= int32Max,
              adaptorNumLayers >= 0, adaptorNumLayers <= Self.maxAdaptorLayers,
              adaptorFfnDim > 0, adaptorFfnDim <= int32Max,
              windowSize > 0, windowSize <= int32Max else {
            throw .modelConfigurationInvalid(path: path, reason: "adaptor downsample_rate, layers, ffn_dim, and window_size out of bounds")
        }
        let (stride, strideOverflow) = adaptorDownsampleRate.multipliedReportingOverflow(by: 4)
        let (adaptorIn, adaptorInOverflow) = encoderDim.multipliedReportingOverflow(by: adaptorDownsampleRate)
        guard !strideOverflow, stride > 0, stride <= int32Max, !adaptorInOverflow, adaptorIn <= int32Max else {
            throw .modelConfigurationInvalid(path: path, reason: "audio adaptor stride or input projection dimension exceeds Int32.max")
        }
        if adaptorNumLayers > 0, resolvedAdaptorAttentionHeads <= 0 || resolvedAdaptorAttentionHeads > int32Max {
            throw .modelConfigurationInvalid(path: path, reason: "adaptor_attention_heads must be positive within Int32.max when adaptor_num_layers > 0")
        }
        guard rmsNormEps.isFinite, rmsNormEps > 0, ropeTheta.isFinite, ropeTheta > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "rms_norm_eps and rope_theta must be finite and positive")
        }
        let act = hiddenAct.lowercased()
        guard act == "gelu" || act == "silu" else {
            throw .modelConfigurationInvalid(path: path, reason: "unsupported audio adaptor activation '\(hiddenAct)'")
        }
    }
}

public struct QwenAudioJevTextConfig: Codable, Sendable, Equatable {
    public static let maxHiddenLayers = 256
    private static let supportedTypes: Set<String> = ["qwen3_5_text", "qwen3_5", "qwen3_next"]
    private static let supportedLayerTypes: Set<String> = ["linear_attention", "full_attention"]

    public var modelType: String = "qwen3_5_text"
    public var vocabSize: Int = 248_320
    public var hiddenSize: Int = 1024
    public var numHiddenLayers: Int = 24
    public var intermediateSize: Int = 3584
    public var numAttentionHeads: Int = 8
    public var numKeyValueHeads: Int = 2
    public var headDim: Int = 256
    public var linearNumKeyHeads: Int = 16
    public var linearNumValueHeads: Int = 16
    public var linearKeyHeadDim: Int = 128
    public var linearValueHeadDim: Int = 128
    public var linearConvKernelDim: Int = 4
    public var fullAttentionInterval: Int = 4
    public var layerTypes: [String]? = nil
    public var rmsNormEps: Float = 1e-6
    public var ropeTheta: Float = 10_000_000.0
    public var partialRotaryFactor: Float = 0.25
    public var maxPositionEmbeddings: Int = 32_768
    public var attentionBias: Bool = false
    public var useCache: Bool = false

    public var rotaryDim: Int {
        guard headDim > 0, partialRotaryFactor.isFinite, partialRotaryFactor > 0 else { return 0 }
        let scaled = Double(headDim) * Double(partialRotaryFactor)
        guard scaled.isFinite, scaled >= 0, scaled < Double(Int.max) else { return 0 }
        return Int(scaled)
    }

    public func isLinearLayer(at index: Int) -> Bool {
        if let layerTypes, index >= 0, index < layerTypes.count {
            return layerTypes[index].lowercased() == "linear_attention"
        }
        return (index + 1) % fullAttentionInterval != 0
    }

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case vocabSize = "vocab_size"
        case hiddenSize = "hidden_size"
        case numHiddenLayers = "num_hidden_layers"
        case intermediateSize = "intermediate_size"
        case numAttentionHeads = "num_attention_heads"
        case numKeyValueHeads = "num_key_value_heads"
        case headDim = "head_dim"
        case linearNumKeyHeads = "linear_num_key_heads"
        case linearNumValueHeads = "linear_num_value_heads"
        case linearKeyHeadDim = "linear_key_head_dim"
        case linearValueHeadDim = "linear_value_head_dim"
        case linearConvKernelDim = "linear_conv_kernel_dim"
        case fullAttentionInterval = "full_attention_interval"
        case layerTypes = "layer_types"
        case rmsNormEps = "rms_norm_eps"
        case ropeTheta = "rope_theta"
        case partialRotaryFactor = "partial_rotary_factor"
        case maxPositionEmbeddings = "max_position_embeddings"
        case attentionBias = "attention_bias"
        case useCache = "use_cache"
    }

    private enum ExtraRopeKey: String, CodingKey {
        case ropeParameters = "rope_parameters"
    }

    private struct RopeParametersPayload: Decodable {
        let ropeTheta: Float?
        let partialRotaryFactor: Float?

        enum CodingKeys: String, CodingKey {
            case ropeTheta = "rope_theta"
            case partialRotaryFactor = "partial_rotary_factor"
        }
    }

    public init() {}

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let extra = try decoder.container(keyedBy: ExtraRopeKey.self)
        let ropeParams = try extra.decodeIfPresent(RopeParametersPayload.self, forKey: .ropeParameters)
        modelType = try decodeOr(c, .modelType, "qwen3_5_text")
        vocabSize = try decodeOr(c, .vocabSize, 248_320)
        hiddenSize = try decodeOr(c, .hiddenSize, 1024)
        numHiddenLayers = try decodeOr(c, .numHiddenLayers, 24)
        let (defaultInter, interOverflow) = hiddenSize.multipliedReportingOverflow(by: 3)
        intermediateSize = try decodeOr(c, .intermediateSize, interOverflow ? 0 : defaultInter)
        numAttentionHeads = try decodeOr(c, .numAttentionHeads, 8)
        numKeyValueHeads = try decodeOr(c, .numKeyValueHeads, 2)
        headDim = try decodeOr(c, .headDim, 256)
        linearNumKeyHeads = try decodeOr(c, .linearNumKeyHeads, 16)
        linearNumValueHeads = try decodeOr(c, .linearNumValueHeads, 16)
        linearKeyHeadDim = try decodeOr(c, .linearKeyHeadDim, 128)
        linearValueHeadDim = try decodeOr(c, .linearValueHeadDim, 128)
        linearConvKernelDim = try decodeOr(c, .linearConvKernelDim, 4)
        fullAttentionInterval = try decodeOr(c, .fullAttentionInterval, 4)
        layerTypes = try c.decodeIfPresent([String].self, forKey: .layerTypes)
        rmsNormEps = try decodeOr(c, .rmsNormEps, 1e-6)
        let defaultTheta: Float = try decodeOr(c, .ropeTheta, 10_000_000.0)
        let defaultPartial: Float = try decodeOr(c, .partialRotaryFactor, 0.25)
        ropeTheta = ropeParams?.ropeTheta ?? defaultTheta
        partialRotaryFactor = ropeParams?.partialRotaryFactor ?? defaultPartial
        maxPositionEmbeddings = try decodeOr(c, .maxPositionEmbeddings, 32_768)
        attentionBias = try decodeOr(c, .attentionBias, false)
        useCache = try decodeOr(c, .useCache, false)
    }

    public func validated(path: String = "text_config") throws(BasaltError) -> Self {
        try validateIdentityAndCoreDims(path: path)
        try validateLinearAndRoPE(path: path)
        return self
    }

    private func validateIdentityAndCoreDims(path: String) throws(BasaltError) {
        let int32Max = Int(Int32.max)
        guard Self.supportedTypes.contains(modelType.lowercased()) else {
            throw .modelConfigurationInvalid(path: path, reason: "unsupported text_config model_type '\(modelType)'")
        }
        let positives = [vocabSize, hiddenSize, numHiddenLayers, intermediateSize, numAttentionHeads, numKeyValueHeads, headDim, maxPositionEmbeddings, fullAttentionInterval]
        guard positives.allSatisfy({ $0 > 0 && $0 <= int32Max }), numHiddenLayers <= Self.maxHiddenLayers else {
            throw .modelConfigurationInvalid(path: path, reason: "text_config dimensions must be positive within Int32/layer bounds")
        }
        guard numAttentionHeads.isMultiple(of: numKeyValueHeads) else {
            throw .modelConfigurationInvalid(path: path, reason: "num_attention_heads must be divisible by num_key_value_heads")
        }
        guard headDim.isMultiple(of: 2) else {
            throw .modelConfigurationInvalid(path: path, reason: "text_config head_dim must be even")
        }
        if let layerTypes {
            guard layerTypes.count == numHiddenLayers,
                  layerTypes.allSatisfy({ Self.supportedLayerTypes.contains($0.lowercased()) }) else {
                throw .modelConfigurationInvalid(path: path, reason: "layer_types must have num_hidden_layers valid entries")
            }
        }
    }

    private func validateLinearAndRoPE(path: String) throws(BasaltError) {
        let int32Max = Int(Int32.max)
        let linearPositives = [linearNumKeyHeads, linearNumValueHeads, linearKeyHeadDim, linearValueHeadDim, linearConvKernelDim]
        guard linearPositives.allSatisfy({ $0 > 0 && $0 <= int32Max }), linearNumValueHeads.isMultiple(of: linearNumKeyHeads) else {
            throw .modelConfigurationInvalid(path: path, reason: "invalid linear_attention head or conv dimensions")
        }
        let (qDim, qOv) = numAttentionHeads.multipliedReportingOverflow(by: headDim)
        let (q2Dim, q2Ov) = qDim.multipliedReportingOverflow(by: 2)
        let (kvDim, kvOv) = numKeyValueHeads.multipliedReportingOverflow(by: headDim)
        let (keyDim, keyOv) = linearNumKeyHeads.multipliedReportingOverflow(by: linearKeyHeadDim)
        let (valDim, valOv) = linearNumValueHeads.multipliedReportingOverflow(by: linearValueHeadDim)
        let (twoKey, twoKeyOv) = keyDim.multipliedReportingOverflow(by: 2)
        let (qkvDim, qkvOv) = twoKey.addingReportingOverflow(valDim)
        let derived = [qDim, q2Dim, kvDim, keyDim, valDim, twoKey, qkvDim]
        guard !qOv, !q2Ov, !kvOv, !keyOv, !valOv, !twoKeyOv, !qkvOv, derived.allSatisfy({ $0 > 0 && $0 <= int32Max }) else {
            throw .modelConfigurationInvalid(path: path, reason: "text_config projection dimensions exceed Int32.max")
        }
        guard rmsNormEps.isFinite, rmsNormEps > 0, ropeTheta.isFinite, ropeTheta > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "text_config rms_norm_eps and rope_theta must be finite and positive")
        }
        guard partialRotaryFactor.isFinite, partialRotaryFactor > 0, partialRotaryFactor <= 1.0,
              rotaryDim >= 2, rotaryDim.isMultiple(of: 2) else {
            throw .modelConfigurationInvalid(path: path, reason: "partial_rotary_factor must yield a positive even rotary dimension")
        }
    }
}

public struct QwenAudioJevConfiguration: Codable, Sendable, Equatable {
    public static let modelType = "qwen_audio_jev"
    public static let architecture = "JevForAudioDecision"
    public static let supportedModelTypes: [String] = ["qwen_audio_jev", "qwen-audio-jev", "qwen_audio_3_1_jev"]

    public var modelType: String = QwenAudioJevConfiguration.modelType
    public var architectures: [String] = [QwenAudioJevConfiguration.architecture]
    public var hiddenSize: Int = 1024
    public var maxChoiceOptions: Int = 64
    public var maxScoreLevels: Int = 10
    public var arHeadRemoved: Bool = true
    public var variant: String? = nil
    public var audioTokenId: Int? = nil
    public var audioConfig: QwenAudioJevAudioConfig = QwenAudioJevAudioConfig()
    public var textConfig: QwenAudioJevTextConfig = QwenAudioJevTextConfig()

    public var isTinyVariant: Bool {
        if let variant { return variant.lowercased() == "tiny" }
        return audioConfig.adaptorNumLayers == 0 && hiddenSize <= 1024
    }

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case architectures
        case hiddenSize = "hidden_size"
        case maxChoiceOptions = "max_choice_options"
        case maxScoreLevels = "max_score_levels"
        case arHeadRemoved = "ar_head_removed"
        case variant
        case audioTokenId = "audio_token_id"
        case audioConfig = "audio_config"
        case textConfig = "text_config"
    }

    public init() {}

    public init(
        audioConfig: QwenAudioJevAudioConfig,
        textConfig: QwenAudioJevTextConfig,
        maxChoiceOptions: Int = 64,
        maxScoreLevels: Int = 10,
        arHeadRemoved: Bool = true,
        variant: String? = nil
    ) {
        self.audioConfig = audioConfig
        self.textConfig = textConfig
        self.hiddenSize = textConfig.hiddenSize
        self.maxChoiceOptions = maxChoiceOptions
        self.maxScoreLevels = maxScoreLevels
        self.arHeadRemoved = arHeadRemoved
        self.variant = variant
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        modelType = try decodeOr(c, .modelType, Self.modelType)
        architectures = try decodeOr(c, .architectures, [Self.architecture])
        textConfig = try decodeOr(c, .textConfig, QwenAudioJevTextConfig())
        audioConfig = try decodeOr(c, .audioConfig, QwenAudioJevAudioConfig())
        hiddenSize = try decodeOr(c, .hiddenSize, textConfig.hiddenSize)
        maxChoiceOptions = try decodeOr(c, .maxChoiceOptions, 64)
        maxScoreLevels = try decodeOr(c, .maxScoreLevels, 10)
        arHeadRemoved = try decodeOr(c, .arHeadRemoved, true)
        variant = try c.decodeIfPresent(String.self, forKey: .variant)
        audioTokenId = try c.decodeIfPresent(Int.self, forKey: .audioTokenId)
    }

    public static func decode(from data: Data, path: String = "config.json") throws(BasaltError) -> Self {
        let decoded: QwenAudioJevConfiguration
        do {
            decoded = try JSONDecoder().decode(QwenAudioJevConfiguration.self, from: data)
        } catch {
            throw .modelConfigurationInvalid(path: path, reason: "invalid qwen_audio_jev config.json: \(error.localizedDescription)")
        }
        return try decoded.validated(path: path)
    }

    public func validated(path: String = "config.json") throws(BasaltError) -> Self {
        guard Self.supportedModelTypes.contains(modelType.lowercased()) else {
            throw .modelConfigurationInvalid(path: path, reason: "unsupported model_type '\(modelType)' for Qwen-Audio-3.1-Jev")
        }
        guard hiddenSize > 0, hiddenSize == textConfig.hiddenSize else {
            throw .modelConfigurationInvalid(path: path, reason: "root hidden_size (\(hiddenSize)) must match positive text_config.hidden_size (\(textConfig.hiddenSize))")
        }
        guard maxChoiceOptions >= 2, maxScoreLevels >= 2 else {
            throw .modelConfigurationInvalid(path: path, reason: "max_choice_options and max_score_levels must each be at least 2")
        }
        if let variant, variant.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            throw .modelConfigurationInvalid(path: path, reason: "variant must not be empty when specified")
        }
        if let audioTokenId, audioTokenId < 0 || audioTokenId >= textConfig.vocabSize {
            throw .modelConfigurationInvalid(path: path, reason: "audio_token_id (\(audioTokenId)) outside vocab_size (\(textConfig.vocabSize))")
        }
        _ = try audioConfig.validated(path: "\(path).audio_config")
        _ = try textConfig.validated(path: "\(path).text_config")
        if audioConfig.adaptorNumLayers > 0 {
            let heads = audioConfig.resolvedAdaptorAttentionHeads
            guard hiddenSize.isMultiple(of: heads), (hiddenSize / heads).isMultiple(of: 2) else {
                throw .modelConfigurationInvalid(path: path, reason: "hidden_size (\(hiddenSize)) must divide evenly into even-dim adaptor_attention_heads (\(heads))")
            }
        }
        return self
    }
}
