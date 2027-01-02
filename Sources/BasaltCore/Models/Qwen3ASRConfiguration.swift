import Foundation

public enum Qwen3ASRTaskMode: String, Codable, Sendable, Equatable {
    case transcribe
    case forcedAlign = "forced_align"
}

public struct Qwen3ASRAudioConfig: Sendable, Equatable {
    public static let supportedModelTypes: Set<String> = Set([
        "qwen3_asr_encoder",
        "qwen3_asr_audio_encoder",
        "qwen3_omni_moe_audio_encoder",
        "qwen3_omni_audio_encoder",
    ]).union(QwenAudio4Variant.audioTowerCompatibleModelTypes)

    public static let maxEncoderLayers = 256
    public static let maxAudioTensorElements = 64_000_000

    public var modelType: String = "qwen3_asr_encoder"
    public var numMelBins: Int = 128
    public var downsampleHiddenSize: Int = 480
    public var dModel: Int = 896
    public var encoderLayers: Int = 18
    public var encoderAttentionHeads: Int = 14
    public var encoderFfnDim: Int = 3584
    public var outputDim: Int = 1024
    public var nWindow: Int = 50
    public var nWindowInfer: Int = 800
    public var convChunksize: Int = 500
    public var maxSourcePositions: Int = 1500
    public var activationFunction: String = "gelu"
    public var layerNormEps: Float = 1e-5
    public var scaleEmbedding: Bool = false

    public init(_ configure: (inout Self) -> Void = { _ in }) {
        configure(&self)
    }

    public var headDim: Int {
        encoderAttentionHeads > 0 ? dModel / encoderAttentionHeads : 0
    }

    public var convChunkFrames: Int {
        nWindow * 2
    }

    public var downsampledMelBins: Int {
        Self.convOutputLength3(numMelBins)
    }

    public var convOutInputDim: Int {
        downsampleHiddenSize * downsampledMelBins
    }

    public var windowTokenLength: Int {
        guard convChunkFrames > 0 else { return 0 }
        let chunksPerWindow = max(1, nWindowInfer / convChunkFrames)
        return Self.convOutputLength3(convChunkFrames) * chunksPerWindow
    }

    public static func convOutputLength(_ inputLength: Int) -> Int {
        guard inputLength > 0 else { return 0 }
        return (inputLength - 1) / 2 + 1
    }

    public static func convOutputLength3(_ inputLength: Int) -> Int {
        convOutputLength(convOutputLength(convOutputLength(inputLength)))
    }

    public func outputTokenCount(forMelFrames melFrames: Int) -> Int {
        guard melFrames > 0, convChunkFrames > 0 else { return 0 }
        let fullChunks = melFrames / convChunkFrames
        let remainder = melFrames % convChunkFrames
        let perFullChunk = Self.convOutputLength3(convChunkFrames)
        return fullChunks * perFullChunk + (remainder > 0 ? Self.convOutputLength3(remainder) : 0)
    }

    public func validated(path: String = Qwen3ASRConfiguration.modelType) throws(BasaltError) -> Qwen3ASRAudioConfig {
        let lowerModel = modelType.lowercased()
        guard lowerModel.isEmpty || Self.supportedModelTypes.contains(lowerModel) else {
            throw .modelConfigurationInvalid(path: path, reason: "unsupported qwen3 audio encoder model_type '\(modelType)'")
        }
        try validateGeometry(path: path)
        try validateWindowsAndActivation(path: path)
        return self
    }

    private static func checkedBoundedProduct(
        _ lhs: Int,
        _ rhs: Int,
        label: String,
        path: String
    ) throws(BasaltError) -> Int {
        let (prod, overflow) = lhs.multipliedReportingOverflow(by: rhs)
        guard !overflow, prod > 0, prod <= maxAudioTensorElements, prod <= Int(Int32.max) else {
            throw .modelConfigurationInvalid(path: path, reason: "qwen3_asr audio \(label) exceeds per-tensor element budget")
        }
        return prod
    }

    private func validateGeometry(path: String) throws(BasaltError) {
        let int32Max = Int(Int32.max)
        guard numMelBins >= 8, numMelBins <= int32Max,
              downsampleHiddenSize > 0, downsampleHiddenSize <= int32Max,
              dModel > 0, dModel <= int32Max,
              outputDim > 0, outputDim <= int32Max,
              encoderFfnDim > 0, encoderFfnDim <= int32Max else {
            throw .modelConfigurationInvalid(path: path, reason: "qwen3_asr audio requires num_mel_bins >= 8 and positive Int32-bounded conv/model/ffn/output dimensions")
        }
        guard dModel.isMultiple(of: 2) else {
            throw .modelConfigurationInvalid(path: path, reason: "qwen3_asr audio d_model (\(dModel)) must be even for sinusoidal positional embeddings")
        }
        guard encoderLayers > 0, encoderLayers <= Self.maxEncoderLayers,
              encoderAttentionHeads > 0, encoderAttentionHeads <= int32Max,
              dModel.isMultiple(of: encoderAttentionHeads) else {
            throw .modelConfigurationInvalid(path: path, reason: "qwen3_asr audio requires encoder_layers in 1...\(Self.maxEncoderLayers) and d_model divisible by encoder_attention_heads")
        }
        let convOutDim = try Self.checkedBoundedProduct(downsampleHiddenSize, downsampledMelBins, label: "conv_out_input_dim", path: path)
        let convSquare = try Self.checkedBoundedProduct(downsampleHiddenSize, downsampleHiddenSize, label: "conv2d channels", path: path)
        _ = try Self.checkedBoundedProduct(convSquare, 9, label: "conv2d kernel", path: path)
        _ = try Self.checkedBoundedProduct(dModel, convOutDim, label: "conv_out", path: path)
        _ = try Self.checkedBoundedProduct(dModel, dModel, label: "self_attn", path: path)
        _ = try Self.checkedBoundedProduct(dModel, encoderFfnDim, label: "ffn", path: path)
        _ = try Self.checkedBoundedProduct(outputDim, dModel, label: "projector", path: path)
    }

    private func validateWindowsAndActivation(path: String) throws(BasaltError) {
        let (chunkFrames, chunkOverflow) = nWindow.multipliedReportingOverflow(by: 2)
        guard nWindow > 0, !chunkOverflow, chunkFrames > 0, nWindowInfer >= chunkFrames, nWindowInfer.isMultiple(of: chunkFrames) else {
            throw .modelConfigurationInvalid(path: path, reason: "qwen3_asr audio requires positive n_window and n_window_infer as a positive multiple of 2 * n_window")
        }
        let chunksPerWindow = nWindowInfer / chunkFrames
        let (_, winOverflow) = Self.convOutputLength3(chunkFrames).multipliedReportingOverflow(by: chunksPerWindow)
        guard !winOverflow, convChunksize > 0, maxSourcePositions > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "qwen3_asr audio window or chunk limits overflowed or are non-positive")
        }
        guard layerNormEps > 0, layerNormEps.isFinite else {
            throw .modelConfigurationInvalid(path: path, reason: "qwen3_asr audio layer_norm_eps must be finite and positive")
        }
        let validActivations: Set<String> = ["gelu", "gelu_new", "gelu_pytorch_tanh", "silu", "relu"]
        guard validActivations.contains(activationFunction.lowercased()) else {
            throw .modelConfigurationInvalid(path: path, reason: "unsupported qwen3_asr audio activation_function '\(activationFunction)'")
        }
    }
}

extension Qwen3ASRAudioConfig: Codable {
    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case numMelBins = "num_mel_bins"
        case downsampleHiddenSize = "downsample_hidden_size"
        case dModel = "d_model"
        case encoderLayers = "encoder_layers"
        case encoderAttentionHeads = "encoder_attention_heads"
        case encoderFfnDim = "encoder_ffn_dim"
        case outputDim = "output_dim"
        case nWindow = "n_window"
        case nWindowInfer = "n_window_infer"
        case convChunksize = "conv_chunksize"
        case maxSourcePositions = "max_source_positions"
        case activationFunction = "activation_function"
        case layerNormEps = "layer_norm_eps"
        case scaleEmbedding = "scale_embedding"
    }

    private static func decodeInto<T: Decodable>(
        _ target: inout T,
        from container: KeyedDecodingContainer<CodingKeys>,
        forKey key: CodingKeys
    ) throws {
        if let value = try container.decodeIfPresent(T.self, forKey: key) {
            target = value
        }
    }

    public init(from decoder: any Decoder) throws {
        self.init()
        let c = try decoder.container(keyedBy: CodingKeys.self)
        try Self.decodeInto(&modelType, from: c, forKey: .modelType)
        try Self.decodeInto(&numMelBins, from: c, forKey: .numMelBins)
        try Self.decodeInto(&downsampleHiddenSize, from: c, forKey: .downsampleHiddenSize)
        try Self.decodeInto(&dModel, from: c, forKey: .dModel)
        try Self.decodeInto(&encoderLayers, from: c, forKey: .encoderLayers)
        try Self.decodeInto(&encoderAttentionHeads, from: c, forKey: .encoderAttentionHeads)
        try Self.decodeInto(&encoderFfnDim, from: c, forKey: .encoderFfnDim)
        try Self.decodeInto(&outputDim, from: c, forKey: .outputDim)
        try Self.decodeInto(&nWindow, from: c, forKey: .nWindow)
        try Self.decodeInto(&nWindowInfer, from: c, forKey: .nWindowInfer)
        try Self.decodeInto(&convChunksize, from: c, forKey: .convChunksize)
        try Self.decodeInto(&maxSourcePositions, from: c, forKey: .maxSourcePositions)
        try Self.decodeInto(&activationFunction, from: c, forKey: .activationFunction)
        try Self.decodeInto(&layerNormEps, from: c, forKey: .layerNormEps)
        try Self.decodeInto(&scaleEmbedding, from: c, forKey: .scaleEmbedding)
    }

    public static func decodeFromModelConfig(data: Data, path: String = Qwen3ASRConfiguration.modelType) throws(BasaltError) -> Qwen3ASRAudioConfig {
        struct AudioWrapper: Decodable {
            struct Thinker: Decodable {
                let audioConfig: Qwen3ASRAudioConfig?
                enum CodingKeys: String, CodingKey { case audioConfig = "audio_config" }
            }
            let audioConfig: Qwen3ASRAudioConfig?
            let thinkerConfig: Thinker?
            enum CodingKeys: String, CodingKey {
                case audioConfig = "audio_config"
                case thinkerConfig = "thinker_config"
            }
        }
        let decoder = JSONDecoder()
        if let wrapped = try? decoder.decode(AudioWrapper.self, from: data),
           let nested = wrapped.audioConfig ?? wrapped.thinkerConfig?.audioConfig {
            return try nested.validated(path: path)
        }
        do {
            return try decoder.decode(Qwen3ASRAudioConfig.self, from: data).validated(path: path)
        } catch let error as BasaltError {
            throw error
        } catch {
            throw .modelConfigurationInvalid(path: path, reason: "failed to decode qwen3 audio config: \(error.localizedDescription)")
        }
    }
}

public struct Qwen3ASRTextConfig: Sendable, Equatable {
    public var modelType: String = "qwen3"
    public var vocabSize: Int = 151_936
    public var hiddenSize: Int = 1024
    public var intermediateSize: Int = 3072
    public var numHiddenLayers: Int = 28
    public var numAttentionHeads: Int = 16
    public var numKeyValueHeads: Int = 8
    public var headDim: Int = 128
    public var rmsNormEps: Float = 1e-6
    public var ropeTheta: Float = 1_000_000.0
    public var maxPositionEmbeddings: Int = 65_536
    public var attentionBias: Bool = false
    public var hiddenAct: String = "silu"
    public var tieWordEmbeddings: Bool = true
    public var bosTokenId: Int? = nil
    public var eosTokenIds: [Int] = [151_645, 151_643]
    public var padTokenId: Int? = nil

    public init(_ configure: (inout Self) -> Void = { _ in }) {
        configure(&self)
    }

    public func validated(path: String = Qwen3ASRConfiguration.modelType) throws(BasaltError) -> Qwen3ASRTextConfig {
        guard vocabSize > 0, hiddenSize > 0, intermediateSize > 0, numHiddenLayers > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "qwen3_asr text requires positive vocab_size, hidden_size, intermediate_size, and num_hidden_layers")
        }
        guard numAttentionHeads > 0, numKeyValueHeads > 0, numAttentionHeads.isMultiple(of: numKeyValueHeads) else {
            throw .modelConfigurationInvalid(path: path, reason: "qwen3_asr text requires positive num_attention_heads divisible by num_key_value_heads")
        }
        guard headDim > 0, headDim.isMultiple(of: 2) else {
            throw .modelConfigurationInvalid(path: path, reason: "qwen3_asr text requires positive even head_dim")
        }
        let (_, qOverflow) = numAttentionHeads.multipliedReportingOverflow(by: headDim)
        let (_, kvOverflow) = numKeyValueHeads.multipliedReportingOverflow(by: headDim)
        guard !qOverflow, !kvOverflow else {
            throw .modelConfigurationInvalid(path: path, reason: "qwen3_asr text attention projection dimensions overflowed")
        }
        guard rmsNormEps > 0, rmsNormEps.isFinite, ropeTheta > 0, ropeTheta.isFinite, maxPositionEmbeddings > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "qwen3_asr text requires finite positive rms_norm_eps, rope_theta, and max_position_embeddings")
        }
        return self
    }
}

extension Qwen3ASRTextConfig: Codable {
    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case vocabSize = "vocab_size"
        case hiddenSize = "hidden_size"
        case intermediateSize = "intermediate_size"
        case numHiddenLayers = "num_hidden_layers"
        case numAttentionHeads = "num_attention_heads"
        case numKeyValueHeads = "num_key_value_heads"
        case headDim = "head_dim"
        case rmsNormEps = "rms_norm_eps"
        case ropeTheta = "rope_theta"
        case ropeParameters = "rope_parameters"
        case maxPositionEmbeddings = "max_position_embeddings"
        case attentionBias = "attention_bias"
        case hiddenAct = "hidden_act"
        case tieWordEmbeddings = "tie_word_embeddings"
        case bosTokenId = "bos_token_id"
        case eosTokenId = "eos_token_id"
        case padTokenId = "pad_token_id"
    }

    private struct RopeParametersEnvelope: Decodable {
        let ropeTheta: Float?
        enum CodingKeys: String, CodingKey { case ropeTheta = "rope_theta" }
    }

    private static func decodeInto<T: Decodable>(
        _ target: inout T,
        from container: KeyedDecodingContainer<CodingKeys>,
        forKey key: CodingKeys
    ) throws {
        if let value = try container.decodeIfPresent(T.self, forKey: key) {
            target = value
        }
    }

    public init(from decoder: any Decoder) throws {
        self.init()
        let c = try decoder.container(keyedBy: CodingKeys.self)
        try Self.decodeInto(&modelType, from: c, forKey: .modelType)
        try Self.decodeInto(&vocabSize, from: c, forKey: .vocabSize)
        try Self.decodeInto(&hiddenSize, from: c, forKey: .hiddenSize)
        try Self.decodeInto(&intermediateSize, from: c, forKey: .intermediateSize)
        try Self.decodeInto(&numHiddenLayers, from: c, forKey: .numHiddenLayers)
        try Self.decodeInto(&numAttentionHeads, from: c, forKey: .numAttentionHeads)
        try Self.decodeInto(&numKeyValueHeads, from: c, forKey: .numKeyValueHeads)
        headDim = (try c.decodeIfPresent(Int.self, forKey: .headDim))
            ?? (numAttentionHeads > 0 ? hiddenSize / numAttentionHeads : 128)
        try Self.decodeInto(&rmsNormEps, from: c, forKey: .rmsNormEps)
        let ropeParams = try c.decodeIfPresent(RopeParametersEnvelope.self, forKey: .ropeParameters)
        ropeTheta = (try c.decodeIfPresent(Float.self, forKey: .ropeTheta)) ?? ropeParams?.ropeTheta ?? ropeTheta
        try Self.decodeInto(&maxPositionEmbeddings, from: c, forKey: .maxPositionEmbeddings)
        try Self.decodeInto(&attentionBias, from: c, forKey: .attentionBias)
        try Self.decodeInto(&hiddenAct, from: c, forKey: .hiddenAct)
        try Self.decodeInto(&tieWordEmbeddings, from: c, forKey: .tieWordEmbeddings)
        bosTokenId = try c.decodeIfPresent(Int.self, forKey: .bosTokenId)
        padTokenId = try c.decodeIfPresent(Int.self, forKey: .padTokenId)
        eosTokenIds = Self.decodeEOSTokens(from: c)
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(modelType, forKey: .modelType)
        try c.encode(vocabSize, forKey: .vocabSize)
        try c.encode(hiddenSize, forKey: .hiddenSize)
        try c.encode(intermediateSize, forKey: .intermediateSize)
        try c.encode(numHiddenLayers, forKey: .numHiddenLayers)
        try c.encode(numAttentionHeads, forKey: .numAttentionHeads)
        try c.encode(numKeyValueHeads, forKey: .numKeyValueHeads)
        try c.encode(headDim, forKey: .headDim)
        try c.encode(rmsNormEps, forKey: .rmsNormEps)
        try c.encode(ropeTheta, forKey: .ropeTheta)
        try c.encode(maxPositionEmbeddings, forKey: .maxPositionEmbeddings)
        try c.encode(attentionBias, forKey: .attentionBias)
        try c.encode(hiddenAct, forKey: .hiddenAct)
        try c.encode(tieWordEmbeddings, forKey: .tieWordEmbeddings)
        try c.encodeIfPresent(bosTokenId, forKey: .bosTokenId)
        try c.encode(eosTokenIds, forKey: .eosTokenId)
        try c.encodeIfPresent(padTokenId, forKey: .padTokenId)
    }

    private static func decodeEOSTokens(from container: KeyedDecodingContainer<CodingKeys>) -> [Int] {
        if let single = try? container.decodeIfPresent(Int.self, forKey: .eosTokenId) {
            return [single]
        }
        if let list = try? container.decodeIfPresent([Int].self, forKey: .eosTokenId) {
            return list
        }
        return [151_645, 151_643]
    }
}

public struct Qwen3ASRConfiguration: Sendable, Equatable {
    public static let modelType = "qwen3_asr"
    public static let supportedModelTypes = [modelType] + QwenAudio4Variant.asrModelTypes

    public var modelType: String = Qwen3ASRConfiguration.modelType
    public var architectures: [String] = ["Qwen3ASRForConditionalGeneration"]
    public var taskMode: Qwen3ASRTaskMode = .transcribe
    public var audioConfig: Qwen3ASRAudioConfig = Qwen3ASRAudioConfig()
    public var textConfig: Qwen3ASRTextConfig = Qwen3ASRTextConfig()
    public var audioTokenId: Int = 151_676
    public var audioStartTokenId: Int? = 151_669
    public var audioEndTokenId: Int? = 151_670
    public var timestampTokenId: Int = 151_705
    public var timestampSegmentTimeMs: Double = 80.0
    public var classifyNum: Int = 5000
    public var supportLanguages: [String] = []

    public init(_ configure: (inout Self) -> Void = { _ in }) {
        configure(&self)
    }

    public func validated(path: String = Qwen3ASRConfiguration.modelType) throws(BasaltError) -> Qwen3ASRConfiguration {
        let validAudio = try audioConfig.validated(path: path)
        let validText = try textConfig.validated(path: path)
        guard validAudio.outputDim == validText.hiddenSize else {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "qwen3_asr audio output_dim (\(validAudio.outputDim)) must equal text hidden_size (\(validText.hiddenSize))"
            )
        }
        try validateTokenAndAlignerBounds(vocabSize: validText.vocabSize, path: path)
        var copy = self
        copy.audioConfig = validAudio
        copy.textConfig = validText
        return copy
    }

    private func validateTokenAndAlignerBounds(vocabSize: Int, path: String) throws(BasaltError) {
        guard (0 ..< vocabSize).contains(audioTokenId) else {
            throw .modelConfigurationInvalid(path: path, reason: "qwen3_asr audio_token_id (\(audioTokenId)) outside text vocab_size (\(vocabSize))")
        }
        if let start = audioStartTokenId, !(0 ..< vocabSize).contains(start) {
            throw .modelConfigurationInvalid(path: path, reason: "qwen3_asr audio_start_token_id (\(start)) outside text vocab_size")
        }
        if let end = audioEndTokenId, !(0 ..< vocabSize).contains(end) {
            throw .modelConfigurationInvalid(path: path, reason: "qwen3_asr audio_end_token_id (\(end)) outside text vocab_size")
        }
        guard timestampSegmentTimeMs > 0, timestampSegmentTimeMs.isFinite else {
            throw .modelConfigurationInvalid(path: path, reason: "qwen3_asr timestamp_segment_time (\(timestampSegmentTimeMs)) must be finite and positive")
        }
        if taskMode == .forcedAlign {
            guard classifyNum > 0, classifyNum <= 1_000_000 else {
                throw .modelConfigurationInvalid(path: path, reason: "qwen3_asr forced aligner requires classify_num in 1...1000000")
            }
            guard (0 ..< vocabSize).contains(timestampTokenId) else {
                throw .modelConfigurationInvalid(path: path, reason: "qwen3_asr forced aligner timestamp_token_id (\(timestampTokenId)) outside text vocab_size")
            }
        }
    }
}

extension Qwen3ASRConfiguration: Codable {
    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case architectures
        case taskMode = "task_mode"
        case audioConfig = "audio_config"
        case textConfig = "text_config"
        case thinkerConfig = "thinker_config"
        case audioTokenId = "audio_token_id"
        case audioStartTokenId = "audio_start_token_id"
        case audioEndTokenId = "audio_end_token_id"
        case timestampTokenId = "timestamp_token_id"
        case timestampSegmentTime = "timestamp_segment_time"
        case classifyNum = "classify_num"
        case numLabels = "num_labels"
        case tieWordEmbeddings = "tie_word_embeddings"
        case supportLanguages = "support_languages"
    }

    private struct ThinkerEnvelope: Decodable {
        let audioConfig: Qwen3ASRAudioConfig?
        let textConfig: Qwen3ASRTextConfig?
        let audioTokenId: Int?
        let audioStartTokenId: Int?
        let audioEndTokenId: Int?
        let timestampTokenId: Int?
        let timestampSegmentTime: Double?
        let classifyNum: Int?
        let numLabels: Int?
        let tieWordEmbeddings: Bool?

        enum CodingKeys: String, CodingKey {
            case audioConfig = "audio_config"
            case textConfig = "text_config"
            case audioTokenId = "audio_token_id"
            case audioStartTokenId = "audio_start_token_id"
            case audioEndTokenId = "audio_end_token_id"
            case timestampTokenId = "timestamp_token_id"
            case timestampSegmentTime = "timestamp_segment_time"
            case classifyNum = "classify_num"
            case numLabels = "num_labels"
            case tieWordEmbeddings = "tie_word_embeddings"
        }
    }

    public init(from decoder: any Decoder) throws {
        self.init()
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let thinker = try c.decodeIfPresent(ThinkerEnvelope.self, forKey: .thinkerConfig)
        modelType = (try c.decodeIfPresent(String.self, forKey: .modelType)) ?? Self.modelType
        architectures = (try c.decodeIfPresent([String].self, forKey: .architectures)) ?? []
        audioConfig = (try c.decodeIfPresent(Qwen3ASRAudioConfig.self, forKey: .audioConfig))
            ?? thinker?.audioConfig ?? audioConfig
        var decodedText = (try c.decodeIfPresent(Qwen3ASRTextConfig.self, forKey: .textConfig))
            ?? thinker?.textConfig ?? textConfig
        if let explicitTie = (try c.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings)) ?? thinker?.tieWordEmbeddings {
            decodedText.tieWordEmbeddings = explicitTie
        }
        textConfig = decodedText
        try applyTokenFields(from: c, thinker: thinker)
    }

    private mutating func applyTokenFields(
        from c: KeyedDecodingContainer<CodingKeys>,
        thinker: ThinkerEnvelope?
    ) throws {
        audioTokenId = (try c.decodeIfPresent(Int.self, forKey: .audioTokenId)) ?? thinker?.audioTokenId ?? audioTokenId
        audioStartTokenId = (try c.decodeIfPresent(Int.self, forKey: .audioStartTokenId)) ?? thinker?.audioStartTokenId
        audioEndTokenId = (try c.decodeIfPresent(Int.self, forKey: .audioEndTokenId)) ?? thinker?.audioEndTokenId
        timestampTokenId = (try c.decodeIfPresent(Int.self, forKey: .timestampTokenId)) ?? thinker?.timestampTokenId ?? timestampTokenId
        let explicitSegment = (try c.decodeIfPresent(Double.self, forKey: .timestampSegmentTime)) ?? thinker?.timestampSegmentTime
        timestampSegmentTimeMs = explicitSegment ?? timestampSegmentTimeMs
        let explicitClassify = try c.decodeIfPresent(Int.self, forKey: .classifyNum)
            ?? thinker?.classifyNum
            ?? c.decodeIfPresent(Int.self, forKey: .numLabels)
            ?? thinker?.numLabels
        classifyNum = explicitClassify ?? classifyNum
        supportLanguages = (try c.decodeIfPresent([String].self, forKey: .supportLanguages)) ?? []
        let explicitMode = try c.decodeIfPresent(Qwen3ASRTaskMode.self, forKey: .taskMode)
        taskMode = explicitMode ?? Self.inferTaskMode(
            architectures: architectures,
            explicitClassify: explicitClassify,
            explicitSegment: explicitSegment
        )
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(modelType, forKey: .modelType)
        try c.encode(architectures, forKey: .architectures)
        try c.encode(taskMode, forKey: .taskMode)
        try c.encode(audioConfig, forKey: .audioConfig)
        try c.encode(textConfig, forKey: .textConfig)
        try c.encode(audioTokenId, forKey: .audioTokenId)
        try c.encodeIfPresent(audioStartTokenId, forKey: .audioStartTokenId)
        try c.encodeIfPresent(audioEndTokenId, forKey: .audioEndTokenId)
        try c.encode(timestampTokenId, forKey: .timestampTokenId)
        try c.encode(timestampSegmentTimeMs, forKey: .timestampSegmentTime)
        try c.encode(classifyNum, forKey: .classifyNum)
        try c.encode(supportLanguages, forKey: .supportLanguages)
    }

    private static func inferTaskMode(
        architectures: [String],
        explicitClassify: Int?,
        explicitSegment: Double?
    ) -> Qwen3ASRTaskMode {
        let isAlignerArch = architectures.contains { arch in
            let lower = arch.lowercased()
            return lower.contains("tokenclassification") || lower.contains("forcedaligner")
        }
        return (isAlignerArch || explicitClassify != nil || explicitSegment != nil) ? .forcedAlign : .transcribe
    }
}
