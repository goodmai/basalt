import Foundation

public enum HYV4FlashAttentionTier: String, Codable, Sendable, Equatable {
    case deepseekSparseAttention, slidingWindowAttention
}

public struct HYV4FlashCompressedIndexerConfig: Codable, Sendable, Equatable {
    public var numHeads: Int = 16
    public var headDim: Int = 128
    public var compressRatio: Int = 4
    public var keyPooling: String = "gated"
    public var groupTopK: Int = 512
    public var candidateTopK: Int = 2048
    public var ropeHeadDim: Int = 64
    public var intraGroupAPE: Bool = true

    enum CodingKeys: String, CodingKey {
        case numHeads = "num_heads", headDim = "head_dim", compressRatio = "compress_ratio"
        case keyPooling = "key_pooling", groupTopK = "group_topk", candidateTopK = "candidate_topk"
        case ropeHeadDim = "rope_head_dim", intraGroupAPE = "intra_group_ape"
    }
    private enum FlatKeys: String, CodingKey {
        case useCompressedIndexer = "use_compressed_indexer"
        case numHeads = "compressed_indexer_num_attention_heads", headDim = "compressed_indexer_head_dim"
        case compressRatio = "compressed_indexer_compress_ratio", keyPooling = "compressed_indexer_key_pooling"
        case groupTopK = "compressed_indexer_group_topk", candidateTopK = "compressed_indexer_candidate_topk"
        case intraGroupAPE = "compressed_indexer_intra_group_ape"
        case indexNHeads = "index_n_heads", indexHeadDim = "index_head_dim", indexTopK = "index_topk", qkRopeHeadDim = "qk_rope_head_dim"
    }
    public init(_ configure: (inout Self) -> Void = { _ in }) { configure(&self) }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let flat = try Self.fromFlat(decoder.container(keyedBy: FlatKeys.self))
        numHeads = try c.decodeIfPresent(Int.self, forKey: .numHeads) ?? flat.numHeads
        headDim = try c.decodeIfPresent(Int.self, forKey: .headDim) ?? flat.headDim
        compressRatio = try c.decodeIfPresent(Int.self, forKey: .compressRatio) ?? flat.compressRatio
        keyPooling = try c.decodeIfPresent(String.self, forKey: .keyPooling) ?? flat.keyPooling
        groupTopK = try c.decodeIfPresent(Int.self, forKey: .groupTopK) ?? flat.groupTopK
        candidateTopK = try c.decodeIfPresent(Int.self, forKey: .candidateTopK) ?? flat.candidateTopK
        ropeHeadDim = try c.decodeIfPresent(Int.self, forKey: .ropeHeadDim) ?? flat.ropeHeadDim
        intraGroupAPE = try c.decodeIfPresent(Bool.self, forKey: .intraGroupAPE) ?? flat.intraGroupAPE
    }

    static func decodeFlatIfPresent(from decoder: any Decoder) throws -> Self? {
        let f = try decoder.container(keyedBy: FlatKeys.self)
        if let enabled = try f.decodeIfPresent(Bool.self, forKey: .useCompressedIndexer), !enabled { return nil }
        let present = (try f.decodeIfPresent(Bool.self, forKey: .useCompressedIndexer)) == true
            || f.contains(.numHeads) || f.contains(.headDim) || f.contains(.compressRatio)
            || f.contains(.keyPooling) || f.contains(.groupTopK) || f.contains(.candidateTopK)
        return present ? try fromFlat(f) : nil
    }

    private static func fromFlat(_ f: KeyedDecodingContainer<FlatKeys>) throws -> Self {
        var cfg = Self()
        cfg.numHeads = try f.decodeIfPresent(Int.self, forKey: .numHeads) ?? f.decodeIfPresent(Int.self, forKey: .indexNHeads) ?? 16
        cfg.headDim = try f.decodeIfPresent(Int.self, forKey: .headDim) ?? f.decodeIfPresent(Int.self, forKey: .indexHeadDim) ?? 128
        cfg.compressRatio = try f.decodeIfPresent(Int.self, forKey: .compressRatio) ?? 4
        cfg.keyPooling = try f.decodeIfPresent(String.self, forKey: .keyPooling) ?? "gated"
        cfg.groupTopK = try f.decodeIfPresent(Int.self, forKey: .groupTopK) ?? 512
        cfg.candidateTopK = try f.decodeIfPresent(Int.self, forKey: .candidateTopK) ?? f.decodeIfPresent(Int.self, forKey: .indexTopK) ?? 2048
        cfg.ropeHeadDim = try f.decodeIfPresent(Int.self, forKey: .qkRopeHeadDim) ?? 64
        cfg.intraGroupAPE = try f.decodeIfPresent(Bool.self, forKey: .intraGroupAPE) ?? true
        return cfg
    }
}

public struct HYV4FlashEngramConfig: Codable, Sendable, Equatable {
    public var rawLayerIDs: [Int] = [2, 12, 22, 32]
    public var maxNgramSize: Int = 3
    public var nHeadPerNgram: Int = 8
    public var nEmbedPerNgram: Int = 768
    public var hcMult: Int = 4
    public var vocabSizesPerHead: [Int] = []
    public var oneBasedLayerIDs: Bool = true

    public var padTokenID: Int32 = 0
    public var seed: UInt64 = 0
    public var lookupTableSize: Int = 120_818
    public var zeroBasedLayerIDs: Set<Int> {
        Set(rawLayerIDs.compactMap { id in
            if !oneBasedLayerIDs { return id }
            return id > 0 ? id - 1 : nil
        })
    }

    enum CodingKeys: String, CodingKey {
        case padTokenID = "engram_pad_id", seed = "engram_seed", lookupTableSize = "engram_lookup_table_size"
        case rawLayerIDs = "raw_layer_ids", maxNgramSize = "max_ngram_size"
        case nHeadPerNgram = "n_head_per_ngram", nEmbedPerNgram = "n_embed_per_ngram"
        case hcMult = "hc_mult", vocabSizesPerHead = "vocab_sizes_per_head", oneBasedLayerIDs = "one_based_layer_ids"
    }
    private enum FlatKeys: String, CodingKey {
        case engramLayerIDs = "engram_layer_ids", layerIDs = "layer_ids"
        case maxNgramSize = "engram_max_ngram_size", nHeadPerNgram = "engram_n_head_per_ngram"
        case nEmbedPerNgram = "engram_n_embed_per_ngram", layerHeadVocabSizes = "engram_layer_head_vocab_sizes", engramVocabSize = "engram_vocab_size"
    }
    public init(_ configure: (inout Self) -> Void = { _ in }) { configure(&self) }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let f = try decoder.container(keyedBy: FlatKeys.self)
        rawLayerIDs = try c.decodeIfPresent([Int].self, forKey: .rawLayerIDs) ?? f.decodeIfPresent([Int].self, forKey: .engramLayerIDs) ?? f.decodeIfPresent([Int].self, forKey: .layerIDs) ?? [2, 12, 22, 32]
        maxNgramSize = try c.decodeIfPresent(Int.self, forKey: .maxNgramSize) ?? f.decodeIfPresent(Int.self, forKey: .maxNgramSize) ?? 3
        nHeadPerNgram = try c.decodeIfPresent(Int.self, forKey: .nHeadPerNgram) ?? f.decodeIfPresent(Int.self, forKey: .nHeadPerNgram) ?? 8
        nEmbedPerNgram = try c.decodeIfPresent(Int.self, forKey: .nEmbedPerNgram) ?? f.decodeIfPresent(Int.self, forKey: .nEmbedPerNgram) ?? 768
        hcMult = try c.decodeIfPresent(Int.self, forKey: .hcMult) ?? 4
        oneBasedLayerIDs = try c.decodeIfPresent(Bool.self, forKey: .oneBasedLayerIDs) ?? true
        padTokenID = try c.decodeIfPresent(Int32.self, forKey: .padTokenID) ?? 0
        seed = try c.decodeIfPresent(UInt64.self, forKey: .seed) ?? 0
        lookupTableSize = try c.decodeIfPresent(Int.self, forKey: .lookupTableSize) ?? 120_818
        if let direct = try c.decodeIfPresent([Int].self, forKey: .vocabSizesPerHead) {
            vocabSizesPerHead = direct
        } else if let perLayer = try f.decodeIfPresent([String: [[Int]]].self, forKey: .layerHeadVocabSizes) {
            try readLayerWidths(perLayer, path: decoder.codingPath)
        } else {
            vocabSizesPerHead = try f.decodeIfPresent([Int].self, forKey: .engramVocabSize) ?? []
        }
    }

    static func decodeFlatIfPresent(from decoder: any Decoder) throws -> Self? {
        let f = try decoder.container(keyedBy: FlatKeys.self)
        guard let ids = try f.decodeIfPresent([Int].self, forKey: .engramLayerIDs), !ids.isEmpty else { return nil }
        return try Self(from: decoder)
    }
}

public struct HYV4FlashVisionConfig: Codable, Sendable, Equatable {
    public var hiddenSize: Int = 1152
    public var intermediateSize: Int = 4304
    public var numHiddenLayers: Int = 27
    public var numAttentionHeads: Int = 16
    public var patchSize: Int = 16
    public var spatialMergeSize: Int = 2
    public var ropeTheta: Float = 10_000
    public var layerNormEps: Float = 1e-6
    public var minResolution: Int = 512
    public var maxResolution: Int = 2048
    public var imageStartTokenId: Int = 120118
    public var imageEndTokenId: Int = 120119
    public var imageTokenId: Int = 120120
    public var imageNewlineTokenId: Int = 120121
    public var videoStartTokenId: Int = 120122
    public var videoEndTokenId: Int = 120123
    public var videoTokenId: Int = 120124

    enum CodingKeys: String, CodingKey {
        case hiddenSize = "hidden_size", intermediateSize = "intermediate_size"
        case numHiddenLayers = "num_hidden_layers", numAttentionHeads = "num_attention_heads"
        case patchSize = "patch_size", spatialMergeSize = "spatial_merge_size"
        case ropeTheta = "rope_theta", layerNormEps = "layer_norm_eps"
        case minResolution = "min_resolution", maxResolution = "max_resolution"
        case imageStartTokenId = "image_start_token_id", imageEndTokenId = "image_end_token_id"
        case imageTokenId = "image_token_id", imageNewlineTokenId = "image_newline_token_id"
        case videoStartTokenId = "video_start_token_id", videoEndTokenId = "video_end_token_id", videoTokenId = "video_token_id"
    }
    private enum AliasKeys: String, CodingKey {
        case rope2DTheta = "rope_2d_theta", rmsNormEps = "rms_norm_eps"
        case minImageSize = "min_image_size", maxImageSize = "max_image_size"
        case anyresMaxImageSize = "anyres_vit_max_image_size", visionStartTokenId = "vision_start_token_id"
    }
    public init(_ configure: (inout Self) -> Void = { _ in }) { configure(&self) }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let a = try decoder.container(keyedBy: AliasKeys.self)
        hiddenSize = try c.decodeIfPresent(Int.self, forKey: .hiddenSize) ?? 1152
        intermediateSize = try c.decodeIfPresent(Int.self, forKey: .intermediateSize) ?? 4304
        numHiddenLayers = try c.decodeIfPresent(Int.self, forKey: .numHiddenLayers) ?? 27
        numAttentionHeads = try c.decodeIfPresent(Int.self, forKey: .numAttentionHeads) ?? 16
        patchSize = try c.decodeIfPresent(Int.self, forKey: .patchSize) ?? 16
        spatialMergeSize = try c.decodeIfPresent(Int.self, forKey: .spatialMergeSize) ?? 2
        ropeTheta = try c.decodeIfPresent(Float.self, forKey: .ropeTheta) ?? a.decodeIfPresent(Float.self, forKey: .rope2DTheta) ?? 10_000
        layerNormEps = try c.decodeIfPresent(Float.self, forKey: .layerNormEps) ?? a.decodeIfPresent(Float.self, forKey: .rmsNormEps) ?? 1e-6
        minResolution = try c.decodeIfPresent(Int.self, forKey: .minResolution) ?? a.decodeIfPresent(Int.self, forKey: .minImageSize) ?? 512
        maxResolution = try c.decodeIfPresent(Int.self, forKey: .maxResolution) ?? a.decodeIfPresent(Int.self, forKey: .maxImageSize) ?? a.decodeIfPresent(Int.self, forKey: .anyresMaxImageSize) ?? 2048
        imageStartTokenId = try c.decodeIfPresent(Int.self, forKey: .imageStartTokenId) ?? a.decodeIfPresent(Int.self, forKey: .visionStartTokenId) ?? 120118
        imageEndTokenId = try c.decodeIfPresent(Int.self, forKey: .imageEndTokenId) ?? 120119
        imageTokenId = try c.decodeIfPresent(Int.self, forKey: .imageTokenId) ?? 120120
        imageNewlineTokenId = try c.decodeIfPresent(Int.self, forKey: .imageNewlineTokenId) ?? 120121
        videoStartTokenId = try c.decodeIfPresent(Int.self, forKey: .videoStartTokenId) ?? 120122
        videoEndTokenId = try c.decodeIfPresent(Int.self, forKey: .videoEndTokenId) ?? 120123
        videoTokenId = try c.decodeIfPresent(Int.self, forKey: .videoTokenId) ?? 120124
    }
}

public struct HYV4FlashDFlyConfig: Codable, Sendable, Equatable {
    public var blockSize: Int = 8
    public var numLayers: Int = 5
    public var targetKVLayers: [Int] = [25, 29, 33, 37, 41]
    public var intermediateSize: Int = 9216
    public var enableIHC: Bool = false
    public var attnCausal: Bool = true
    public var enableLogitCorrection: Bool = true
    public var logitCorrectionIntermediateSize: Int?
    public var confidenceHeadWithLC: Bool = true
    public var logitCorrectionRank: Int = 128
    public var logitCorrectionNumSlots: Int = 7
    public var hasOwnLMHead: Bool = false

    enum CodingKeys: String, CodingKey {
        case blockSize = "block_size", numLayers = "num_layers", targetKVLayers = "target_kv_layers"
        case intermediateSize = "intermediate_size", enableIHC = "enable_ihc", attnCausal = "attn_causal"
        case enableLogitCorrection = "enable_logit_correction", logitCorrectionIntermediateSize = "logit_correction_intermediate_size"
        case confidenceHeadWithLC = "confidence_head_with_lc"
        case logitCorrectionRank = "logit_correction_rank", logitCorrectionNumSlots = "logit_correction_num_slots", hasOwnLMHead = "has_own_lm_head"
    }
    private enum FlatKeys: String, CodingKey, CaseIterable {
        case blockSize = "dfly_block_size", numHiddenLayers = "dfly_num_hidden_layers", numLayers = "dfly_num_layers"
        case targetKVLayers = "dfly_target_kv_layers", intermediateSize = "dfly_intermediate_size"
        case enableIHC = "dfly_enable_ihc", attnCausal = "dfly_attn_causal"
        case enableLogitCorrection = "dfly_enable_logit_correction", logitCorrectionIntermediateSize = "dfly_logit_correction_intermediate_size"
        case confidenceHeadWithLC = "dfly_confidence_head_with_lc"
        case logitCorrectionRank = "dfly_logit_correction_rank", logitCorrectionNumSlots = "dfly_logit_correction_num_slots", hasOwnLMHead = "dfly_has_own_lm_head"
    }
    private enum AliasKeys: String, CodingKey { case numHiddenLayers = "num_hidden_layers" }
    public init(_ configure: (inout Self) -> Void = { _ in }) { configure(&self) }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let flat = try Self.fromFlat(decoder.container(keyedBy: FlatKeys.self))
        let a = try decoder.container(keyedBy: AliasKeys.self)
        blockSize = try c.decodeIfPresent(Int.self, forKey: .blockSize) ?? flat.blockSize
        numLayers = try c.decodeIfPresent(Int.self, forKey: .numLayers) ?? a.decodeIfPresent(Int.self, forKey: .numHiddenLayers) ?? flat.numLayers
        targetKVLayers = try c.decodeIfPresent([Int].self, forKey: .targetKVLayers) ?? flat.targetKVLayers
        intermediateSize = try c.decodeIfPresent(Int.self, forKey: .intermediateSize) ?? flat.intermediateSize
        enableIHC = try c.decodeIfPresent(Bool.self, forKey: .enableIHC) ?? flat.enableIHC
        attnCausal = try c.decodeIfPresent(Bool.self, forKey: .attnCausal) ?? flat.attnCausal
        enableLogitCorrection = try c.decodeIfPresent(Bool.self, forKey: .enableLogitCorrection) ?? flat.enableLogitCorrection
        logitCorrectionIntermediateSize = try c.decodeIfPresent(Int.self, forKey: .logitCorrectionIntermediateSize) ?? flat.logitCorrectionIntermediateSize
        confidenceHeadWithLC = try c.decodeIfPresent(Bool.self, forKey: .confidenceHeadWithLC) ?? flat.confidenceHeadWithLC
        logitCorrectionRank = try c.decodeIfPresent(Int.self, forKey: .logitCorrectionRank) ?? flat.logitCorrectionRank
        logitCorrectionNumSlots = try c.decodeIfPresent(Int.self, forKey: .logitCorrectionNumSlots) ?? flat.logitCorrectionNumSlots
        hasOwnLMHead = try c.decodeIfPresent(Bool.self, forKey: .hasOwnLMHead) ?? flat.hasOwnLMHead
    }

    static func decodeFlatIfPresent(from decoder: any Decoder) throws -> Self? {
        let f = try decoder.container(keyedBy: FlatKeys.self)
        return FlatKeys.allCases.contains(where: { f.contains($0) }) ? try fromFlat(f) : nil
    }

    private static func fromFlat(_ f: KeyedDecodingContainer<FlatKeys>) throws -> Self {
        var cfg = Self()
        cfg.blockSize = try f.decodeIfPresent(Int.self, forKey: .blockSize) ?? 8
        cfg.numLayers = try f.decodeIfPresent(Int.self, forKey: .numHiddenLayers) ?? f.decodeIfPresent(Int.self, forKey: .numLayers) ?? 5
        cfg.targetKVLayers = try f.decodeIfPresent([Int].self, forKey: .targetKVLayers) ?? [25, 29, 33, 37, 41]
        cfg.intermediateSize = try f.decodeIfPresent(Int.self, forKey: .intermediateSize) ?? 9216
        cfg.enableIHC = try f.decodeIfPresent(Bool.self, forKey: .enableIHC) ?? false
        cfg.attnCausal = try f.decodeIfPresent(Bool.self, forKey: .attnCausal) ?? true
        cfg.enableLogitCorrection = try f.decodeIfPresent(Bool.self, forKey: .enableLogitCorrection) ?? true
        cfg.logitCorrectionIntermediateSize = try f.decodeIfPresent(Int.self, forKey: .logitCorrectionIntermediateSize)
        cfg.confidenceHeadWithLC = try f.decodeIfPresent(Bool.self, forKey: .confidenceHeadWithLC) ?? true
        cfg.logitCorrectionRank = try f.decodeIfPresent(Int.self, forKey: .logitCorrectionRank) ?? 128
        cfg.logitCorrectionNumSlots = try f.decodeIfPresent(Int.self, forKey: .logitCorrectionNumSlots) ?? 7
        cfg.hasOwnLMHead = try f.decodeIfPresent(Bool.self, forKey: .hasOwnLMHead) ?? false
        return cfg
    }
}

public struct HYV4FlashConfiguration: Codable, Sendable, Equatable {
    public static let defaultModelType = "hy_v4_flash"
    public static let supportedModelTypes: Set<String> = ["hy_v4_flash", "hy-v4-flash", "hunyuan_v4_flash", "hy4_flash", "hy4.1_flash"]
    public static let defaultDSALayerIndices: [Int] = [0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41]
    public static let defaultSWAPattern: [Int] = { let d = Set(defaultDSALayerIndices); return (0 ..< 42).map { d.contains($0) ? 0 : 1 } }()

    public var modelType: String = HYV4FlashConfiguration.defaultModelType
    public var hiddenSize: Int = 3072
    public var numHiddenLayers: Int = 42
    public var vocabSize: Int = 120832
    public var maxPositionEmbeddings: Int = 1_048_576
    public var rmsNormEps: Float = 1e-5
    public var tieWordEmbeddings: Bool = false
    public var enableLMHeadFP32: Bool = true
    public var sandwichNorm: Bool = true
    public var numAttentionHeads: Int = 32
    public var swaNumAttentionHeads: Int = 64
    public var qLoraRank: Int = 1024
    public var kvLoraRank: Int = 512
    public var qkNopeHeadDim: Int = 192
    public var qkRopeHeadDim: Int = 64
    public var vHeadDim: Int = 256
    public var slidingWindow: Int = 512
    public var ropeTheta: Float = 10_000_000
    public var swaRopeTheta: Float = 10_000
    public var mropeSection: [Int] = [12, 10, 10]
    public var gatedMLA: Bool = true
    public var learnableSink: Bool = true
    public var qkNorm: Bool = true
    public var swaPattern: [Int] = HYV4FlashConfiguration.defaultSWAPattern
    public var enableIHC: Bool = true
    public var hcMult: Int = 4
    public var hcMagnitude: Float = 2.0
    public var hcEps: Float = 1e-6
    public var firstKDenseReplace: Int = 1
    public var intermediateSize: Int = 13824
    public var moeIntermediateSize: Int = 1536
    public var moeLatentSize: Int = 1536
    public var nRoutedExperts: Int = 512
    public var nSharedExperts: Int = 1
    public var numExpertsPerTok: Int = 16
    public var routedScalingFactor: Float = 3.998
    public var normTopkProb: Bool = true
    public var swigluLimit: Float = 10.0
    public var compressedIndexer: HYV4FlashCompressedIndexerConfig? = nil
    public var engram: HYV4FlashEngramConfig? = nil
    public var visionConfig: HYV4FlashVisionConfig? = nil
    public var dflyConfig: HYV4FlashDFlyConfig? = nil

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type", hiddenSize = "hidden_size", numHiddenLayers = "num_hidden_layers"
        case vocabSize = "vocab_size", maxPositionEmbeddings = "max_position_embeddings", rmsNormEps = "rms_norm_eps"
        case tieWordEmbeddings = "tie_word_embeddings", enableLMHeadFP32 = "enable_lm_head_fp32"
        case sandwichNorm = "sandwich_norm", numAttentionHeads = "num_attention_heads"
        case swaNumAttentionHeads = "swa_num_attention_heads", qLoraRank = "q_lora_rank", kvLoraRank = "kv_lora_rank"
        case qkNopeHeadDim = "qk_nope_head_dim", qkRopeHeadDim = "qk_rope_head_dim", vHeadDim = "v_head_dim"
        case slidingWindow = "sliding_window", ropeTheta = "rope_theta", swaRopeTheta = "swa_rope_theta"
        case mropeSection = "mrope_section", gatedMLA = "gated_mla", learnableSink = "learnable_sink"
        case qkNorm = "qk_norm", swaPattern = "swa_pattern", enableIHC = "enable_ihc", hcMult = "hc_mult"
        case hcMagnitude = "hc_magnitude", hcEps = "hc_eps", firstKDenseReplace = "first_k_dense_replace"
        case intermediateSize = "intermediate_size", moeIntermediateSize = "moe_intermediate_size"
        case moeLatentSize = "moe_latent_size", nRoutedExperts = "n_routed_experts", nSharedExperts = "n_shared_experts"
        case numExpertsPerTok = "num_experts_per_tok", routedScalingFactor = "routed_scaling_factor"
        case normTopkProb = "norm_topk_prob", swigluLimit = "swiglu_limit"
        case compressedIndexer = "compressed_indexer", engram, visionConfig = "vision_config", dflyConfig = "dfly_config"
    }

    public init(_ configure: (inout Self) -> Void = { _ in }) { configure(&self) }

    public init(from decoder: any Decoder) throws {
        if let wrapped = try Self.decodeVLMWrapperIfPresent(from: decoder) { self = wrapped; return }
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let a = try decoder.container(keyedBy: AliasKeys.self)
        try decodeCoreAndAttention(c: c, a: a)
        try decodeMoEAndSubconfigs(c: c, a: a, decoder: decoder)
    }
}

fileprivate extension HYV4FlashConfiguration {
    enum WrapperKeys: String, CodingKey {
        case modelType = "model_type", textConfig = "text_config", visionConfig = "vision_config"
        case dflyConfig = "dfly_config", spatialMergeSize = "spatial_merge_size"
        case imageStartTokenId = "image_start_token_id", visionStartTokenId = "vision_start_token_id"
        case imageEndTokenId = "image_end_token_id", imageTokenId = "image_token_id"
        case imageNewlineTokenId = "image_newline_token_id", videoStartTokenId = "video_start_token_id"
        case videoEndTokenId = "video_end_token_id", videoTokenId = "video_token_id"
    }

    enum AliasKeys: String, CodingKey {
        case ropeParameters = "rope_parameters", layerTypes = "layer_types", routedExpertHiddenSize = "routed_expert_hidden_size"
    }

    struct RopeTierParams: Decodable {
        let ropeTheta: Float?
        let mropeSection: [Int]?
        enum CodingKeys: String, CodingKey { case ropeTheta = "rope_theta", mropeSection = "mrope_section" }
    }

    static func decodeVLMWrapperIfPresent(from decoder: any Decoder) throws -> Self? {
        let wrap = try decoder.container(keyedBy: WrapperKeys.self)
        guard wrap.contains(.textConfig), !(try wrap.decodeNil(forKey: .textConfig)) else { return nil }
        var nested = try wrap.decode(Self.self, forKey: .textConfig)
        if let mt = try wrap.decodeIfPresent(String.self, forKey: .modelType) { nested.modelType = mt }
        if var vision = try wrap.decodeIfPresent(HYV4FlashVisionConfig.self, forKey: .visionConfig) ?? nested.visionConfig {
            try applyVisionRootOverrides(&vision, from: wrap)
            nested.visionConfig = vision
        }
        let rootDFly = try wrap.decodeIfPresent(HYV4FlashDFlyConfig.self, forKey: .dflyConfig) ?? HYV4FlashDFlyConfig.decodeFlatIfPresent(from: decoder)
        nested.dflyConfig = rootDFly ?? nested.dflyConfig
        return nested
    }

    static func applyVisionRootOverrides(_ vision: inout HYV4FlashVisionConfig, from wrap: KeyedDecodingContainer<WrapperKeys>) throws {
        if let v = try wrap.decodeIfPresent(Int.self, forKey: .spatialMergeSize) { vision.spatialMergeSize = v }
        if let v = try wrap.decodeIfPresent(Int.self, forKey: .imageStartTokenId) ?? wrap.decodeIfPresent(Int.self, forKey: .visionStartTokenId) { vision.imageStartTokenId = v }
        if let v = try wrap.decodeIfPresent(Int.self, forKey: .imageEndTokenId) { vision.imageEndTokenId = v }
        if let v = try wrap.decodeIfPresent(Int.self, forKey: .imageTokenId) { vision.imageTokenId = v }
        if let v = try wrap.decodeIfPresent(Int.self, forKey: .imageNewlineTokenId) { vision.imageNewlineTokenId = v }
        if let v = try wrap.decodeIfPresent(Int.self, forKey: .videoStartTokenId) { vision.videoStartTokenId = v }
        if let v = try wrap.decodeIfPresent(Int.self, forKey: .videoEndTokenId) { vision.videoEndTokenId = v }
        if let v = try wrap.decodeIfPresent(Int.self, forKey: .videoTokenId) { vision.videoTokenId = v }
    }

    mutating func decodeCoreAndAttention(c: KeyedDecodingContainer<CodingKeys>, a: KeyedDecodingContainer<AliasKeys>) throws {
        modelType = try c.decodeIfPresent(String.self, forKey: .modelType) ?? Self.defaultModelType
        hiddenSize = try c.decodeIfPresent(Int.self, forKey: .hiddenSize) ?? 3072
        numHiddenLayers = try c.decodeIfPresent(Int.self, forKey: .numHiddenLayers) ?? 42
        vocabSize = try c.decodeIfPresent(Int.self, forKey: .vocabSize) ?? 120832
        maxPositionEmbeddings = try c.decodeIfPresent(Int.self, forKey: .maxPositionEmbeddings) ?? 1_048_576
        rmsNormEps = try c.decodeIfPresent(Float.self, forKey: .rmsNormEps) ?? 1e-5
        tieWordEmbeddings = try c.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) ?? false
        enableLMHeadFP32 = try c.decodeIfPresent(Bool.self, forKey: .enableLMHeadFP32) ?? true
        sandwichNorm = try c.decodeIfPresent(Bool.self, forKey: .sandwichNorm) ?? true
        numAttentionHeads = try c.decodeIfPresent(Int.self, forKey: .numAttentionHeads) ?? 32
        swaNumAttentionHeads = try c.decodeIfPresent(Int.self, forKey: .swaNumAttentionHeads) ?? 64
        qLoraRank = try c.decodeIfPresent(Int.self, forKey: .qLoraRank) ?? 1024
        kvLoraRank = try c.decodeIfPresent(Int.self, forKey: .kvLoraRank) ?? 512
        qkNopeHeadDim = try c.decodeIfPresent(Int.self, forKey: .qkNopeHeadDim) ?? 192
        qkRopeHeadDim = try c.decodeIfPresent(Int.self, forKey: .qkRopeHeadDim) ?? 64
        vHeadDim = try c.decodeIfPresent(Int.self, forKey: .vHeadDim) ?? 256
        slidingWindow = try c.decodeIfPresent(Int.self, forKey: .slidingWindow) ?? 512
        gatedMLA = try c.decodeIfPresent(Bool.self, forKey: .gatedMLA) ?? true
        learnableSink = try c.decodeIfPresent(Bool.self, forKey: .learnableSink) ?? true
        qkNorm = try c.decodeIfPresent(Bool.self, forKey: .qkNorm) ?? true
        try decodeRopeAndPattern(c: c, a: a)
    }

    mutating func decodeRopeAndPattern(c: KeyedDecodingContainer<CodingKeys>, a: KeyedDecodingContainer<AliasKeys>) throws {
        let tiered = try? a.decode([String: RopeTierParams].self, forKey: .ropeParameters)
        let flatRope = tiered == nil ? (try? a.decode(RopeTierParams.self, forKey: .ropeParameters)) : nil
        let dsaRope = tiered?["deepseek_sparse_attention"] ?? tiered?["full_attention"] ?? flatRope
        let swaRope = tiered?["sliding_attention"] ?? tiered?["sliding_window_attention"]
        ropeTheta = try c.decodeIfPresent(Float.self, forKey: .ropeTheta) ?? dsaRope?.ropeTheta ?? 10_000_000
        swaRopeTheta = try c.decodeIfPresent(Float.self, forKey: .swaRopeTheta) ?? swaRope?.ropeTheta ?? 10_000
        mropeSection = try c.decodeIfPresent([Int].self, forKey: .mropeSection) ?? dsaRope?.mropeSection ?? swaRope?.mropeSection ?? [12, 10, 10]
        if let pattern = try c.decodeIfPresent([Int].self, forKey: .swaPattern) {
            swaPattern = pattern
        } else if let layerTypes = try a.decodeIfPresent([String].self, forKey: .layerTypes) {
            swaPattern = layerTypes.map {
                switch $0.lowercased() {
                case "deepseek_sparse_attention", "full_attention": 0
                case "sliding_attention", "sliding_window_attention": 1
                default: -1
                }
            }
        } else {
            swaPattern = Self.defaultSWAPattern
        }
    }

    mutating func decodeMoEAndSubconfigs(c: KeyedDecodingContainer<CodingKeys>, a: KeyedDecodingContainer<AliasKeys>, decoder: any Decoder) throws {
        enableIHC = try c.decodeIfPresent(Bool.self, forKey: .enableIHC) ?? true
        hcMult = try c.decodeIfPresent(Int.self, forKey: .hcMult) ?? 4
        hcMagnitude = try c.decodeIfPresent(Float.self, forKey: .hcMagnitude) ?? 2.0
        hcEps = try c.decodeIfPresent(Float.self, forKey: .hcEps) ?? 1e-6
        firstKDenseReplace = try c.decodeIfPresent(Int.self, forKey: .firstKDenseReplace) ?? 1
        intermediateSize = try c.decodeIfPresent(Int.self, forKey: .intermediateSize) ?? 13824
        moeIntermediateSize = try c.decodeIfPresent(Int.self, forKey: .moeIntermediateSize) ?? 1536
        moeLatentSize = try c.decodeIfPresent(Int.self, forKey: .moeLatentSize) ?? a.decodeIfPresent(Int.self, forKey: .routedExpertHiddenSize) ?? 1536
        nRoutedExperts = try c.decodeIfPresent(Int.self, forKey: .nRoutedExperts) ?? 512
        nSharedExperts = try c.decodeIfPresent(Int.self, forKey: .nSharedExperts) ?? 1
        numExpertsPerTok = try c.decodeIfPresent(Int.self, forKey: .numExpertsPerTok) ?? 16
        routedScalingFactor = try c.decodeIfPresent(Float.self, forKey: .routedScalingFactor) ?? 3.998
        normTopkProb = try c.decodeIfPresent(Bool.self, forKey: .normTopkProb) ?? true
        swigluLimit = try c.decodeIfPresent(Float.self, forKey: .swigluLimit) ?? 10.0
        compressedIndexer = try c.decodeIfPresent(HYV4FlashCompressedIndexerConfig.self, forKey: .compressedIndexer) ?? HYV4FlashCompressedIndexerConfig.decodeFlatIfPresent(from: decoder)
        engram = try c.decodeIfPresent(HYV4FlashEngramConfig.self, forKey: .engram) ?? HYV4FlashEngramConfig.decodeFlatIfPresent(from: decoder)
        if var vision = try c.decodeIfPresent(HYV4FlashVisionConfig.self, forKey: .visionConfig) {
            try Self.applyVisionRootOverrides(&vision, from: decoder.container(keyedBy: WrapperKeys.self))
            visionConfig = vision
        }
        dflyConfig = try c.decodeIfPresent(HYV4FlashDFlyConfig.self, forKey: .dflyConfig) ?? HYV4FlashDFlyConfig.decodeFlatIfPresent(from: decoder)
    }
}

extension HYV4FlashConfiguration {
    public static func decodeFlexible(from data: Data) throws -> Self {
        let decoder = JSONDecoder()
        decoder.allowsJSON5 = true
        return try decoder.decode(Self.self, from: data).validated()
    }

    public var dsaLayerIndices: [Int] { (0 ..< max(0, numHiddenLayers)).filter { attentionTier(forLayer: $0) == .deepseekSparseAttention } }
    public var swaLayerIndices: [Int] { (0 ..< max(0, numHiddenLayers)).filter { attentionTier(forLayer: $0) == .slidingWindowAttention } }
    public func attentionTier(forLayer layer: Int) -> HYV4FlashAttentionTier {
        swaPattern.indices.contains(layer) && swaPattern[layer] == 1 ? .slidingWindowAttention : .deepseekSparseAttention
    }
    public func headsForLayer(_ layer: Int) -> Int { attentionTier(forLayer: layer) == .slidingWindowAttention ? swaNumAttentionHeads : numAttentionHeads }
    public func ropeThetaForLayer(_ layer: Int) -> Float { attentionTier(forLayer: layer) == .slidingWindowAttention ? swaRopeTheta : ropeTheta }
    public func isMoELayer(_ layer: Int) -> Bool { nRoutedExperts > 0 && layer >= max(0, firstKDenseReplace) && layer < numHiddenLayers }
    public func hasEngram(atLayer layer: Int) -> Bool { layer >= 0 && layer < numHiddenLayers && (engram?.zeroBasedLayerIDs.contains(layer) ?? false) }
    public func validated(path: String = "config.json") throws(BasaltError) -> Self {
        try validateCoreAndAttention(path: path)
        try validateMoEAndIHC(path: path)
        try validateSubconfigs(path: path)
        return self
    }
    private func invalid(_ path: String, _ reason: String) -> BasaltError { .modelConfigurationInvalid(path: path, reason: "hy_v4_flash " + reason) }

    private func validateCoreAndAttention(path: String) throws(BasaltError) {
        guard Self.supportedModelTypes.contains(modelType.lowercased()) else { throw invalid(path, "unsupported model_type '\(modelType)'") }
        guard hiddenSize > 0, numHiddenLayers > 0, vocabSize > 0, maxPositionEmbeddings > 0, intermediateSize > 0 else { throw invalid(path, "dimensions, layers, and max_position_embeddings must be positive") }
        guard rmsNormEps.isFinite, rmsNormEps > 0, ropeTheta.isFinite, ropeTheta > 0, swaRopeTheta.isFinite, swaRopeTheta > 0 else { throw invalid(path, "rms_norm_eps and rope_theta values must be finite and positive") }
        guard numAttentionHeads > 0, swaNumAttentionHeads > 0, qLoraRank > 0, kvLoraRank > 0,
              qkNopeHeadDim > 0, qkRopeHeadDim > 0, qkRopeHeadDim.isMultiple(of: 2), vHeadDim > 0, slidingWindow > 0 else { throw invalid(path, "MLA/SWA head geometry and sliding_window must be valid") }
        guard swaPattern.count == numHiddenLayers, swaPattern.allSatisfy({ $0 == 0 || $0 == 1 }), mropeSection.allSatisfy({ $0 > 0 }) else { throw invalid(path, "swa_pattern length must match num_hidden_layers (\(numHiddenLayers)) with 0/1 entries and positive mrope_section") }
    }

    private func validateMoEAndIHC(path: String) throws(BasaltError) {
        guard hcMult >= 1, hcMagnitude.isFinite, hcMagnitude > 0, hcEps.isFinite, hcEps > 0 else { throw invalid(path, "hc_mult must be >= 1 with finite positive hc_magnitude and hc_eps") }
        guard swigluLimit.isFinite, swigluLimit > 0 else { throw invalid(path, "swiglu_limit (\(swigluLimit)) must be finite and positive") }
        guard firstKDenseReplace >= 0, firstKDenseReplace <= numHiddenLayers, nRoutedExperts >= 0, nSharedExperts >= 0 else { throw invalid(path, "first_k_dense_replace and expert counts must be valid") }
        if nRoutedExperts > 0 {
            guard moeIntermediateSize > 0, moeLatentSize > 0, (1 ... nRoutedExperts).contains(numExpertsPerTok),
                  routedScalingFactor.isFinite, routedScalingFactor > 0 else { throw invalid(path, "MoE latent/intermediate sizes, top_k, and scaling factor must be valid") }
        }
    }

    private func validateSubconfigs(path: String) throws(BasaltError) {
        if let idx = compressedIndexer {
            guard idx.numHeads > 0, idx.headDim > 0, idx.compressRatio >= 1, idx.groupTopK > 0, idx.candidateTopK > 0,
                  idx.ropeHeadDim >= 0, idx.ropeHeadDim <= idx.headDim, idx.ropeHeadDim.isMultiple(of: 2), !idx.keyPooling.isEmpty else { throw invalid(path, "invalid compressed_indexer configuration") }
        }
        if let eng = engram, !eng.validLayout(layerCount: numHiddenLayers) {
            throw invalid(path, "invalid engram configuration")
        }
        if let vis = visionConfig {
            guard vis.hiddenSize > 0, vis.intermediateSize > 0, vis.numHiddenLayers > 0, vis.numAttentionHeads > 0,
                  vis.hiddenSize.isMultiple(of: vis.numAttentionHeads), vis.patchSize > 0, vis.spatialMergeSize > 0,
                  vis.ropeTheta.isFinite, vis.ropeTheta > 0, vis.layerNormEps.isFinite, vis.layerNormEps > 0,
                  vis.minResolution > 0, vis.maxResolution >= vis.minResolution else { throw invalid(path, "invalid vision_config") }
        }
        if let dfly = dflyConfig {
            guard dfly.blockSize > 0, dfly.numLayers > 0, dfly.intermediateSize > 0, dfly.logitCorrectionRank >= 0,
                  hiddenSize <= Int(Int32.max) / 2, dfly.logitCorrectionRank <= Int(Int32.max) - hiddenSize,
                  (1 ... Int(Int32.max)).contains(dfly.logitCorrectionIntermediateSize ?? hiddenSize),
                  dfly.logitCorrectionNumSlots >= 0, dfly.targetKVLayers.allSatisfy({ (0 ..< numHiddenLayers).contains($0) }) else { throw invalid(path, "invalid dfly_config") }
        }
    }
}

public struct HYV4FlashLayerTierSummary: Sendable, Equatable {
    public let totalLayers: Int
    public let dsaLayerCount: Int
    public let swaLayerCount: Int
    public let denseMLPLayerCount: Int
    public let moeLayerCount: Int
    public let engramLayerCount: Int
    public let dsaHeadCount: Int
    public let swaHeadCount: Int
}

public struct HYV4FlashKVCacheFootprint: Sendable, Equatable {
    public let contextTokens: Int
    public let dsaLayerCount: Int
    public let swaLayerCount: Int
    public let dsaKVBytes: Int64
    public let indexerKeyBytes: Int64
    public let swaKVBytes: Int64
    public let engramGPURAMBytes: Int64
    public let totalGPURAMBytes: Int64
}

public enum HYV4FlashGeometryCore {
    public static func mlaLatentElementsPerToken(for config: HYV4FlashConfiguration) -> Int { config.kvLoraRank + config.qkRopeHeadDim }

    public static func layerTierSummary(for config: HYV4FlashConfiguration) -> HYV4FlashLayerTierSummary {
        let dsaCount = config.dsaLayerIndices.count, swaCount = config.swaLayerIndices.count
        let moeCount = (0 ..< max(0, config.numHiddenLayers)).filter { config.isMoELayer($0) }.count
        let engramCount = (0 ..< max(0, config.numHiddenLayers)).filter { config.hasEngram(atLayer: $0) }.count
        return HYV4FlashLayerTierSummary(
            totalLayers: config.numHiddenLayers, dsaLayerCount: dsaCount, swaLayerCount: swaCount,
            denseMLPLayerCount: max(0, config.numHiddenLayers - moeCount), moeLayerCount: moeCount,
            engramLayerCount: engramCount, dsaHeadCount: config.numAttentionHeads, swaHeadCount: config.swaNumAttentionHeads
        )
    }

    public static func kvCacheFootprint(for config: HYV4FlashConfiguration, contextTokens: Int, bytesPerElement: Int = 2, mmapEngram: Bool = true) -> HYV4FlashKVCacheFootprint {
        let tokens = Int64(max(0, contextTokens)), bpe = Int64(max(1, bytesPerElement))
        let latentDim = Int64(mlaLatentElementsPerToken(for: config))
        let dsaCount = config.dsaLayerIndices.count, swaCount = config.swaLayerIndices.count
        let dsaKV = Int64(dsaCount) * tokens * latentDim * bpe
        let swaKV = Int64(swaCount) * min(tokens, Int64(max(0, config.slidingWindow))) * latentDim * bpe
        let idxBytes: Int64 = config.compressedIndexer.map { idx -> Int64 in
            let ratio = Int64(max(1, idx.compressRatio))
            return Int64(dsaCount) * (tokens > 0 ? (tokens + ratio - 1) / ratio : 0) * Int64(idx.headDim) * bpe
        } ?? 0
        let engramGPU: Int64 = mmapEngram ? 0 : engramResidentBytes(for: config.engram, bytesPerElement: bytesPerElement)
        return HYV4FlashKVCacheFootprint(
            contextTokens: max(0, contextTokens), dsaLayerCount: dsaCount, swaLayerCount: swaCount,
            dsaKVBytes: dsaKV, indexerKeyBytes: idxBytes, swaKVBytes: swaKV,
            engramGPURAMBytes: engramGPU, totalGPURAMBytes: dsaKV + idxBytes + swaKV + engramGPU
        )
    }

    public static func engramResidentBytes(for engram: HYV4FlashEngramConfig?, bytesPerElement: Int = 2) -> Int64 {
        guard let engram, !engram.vocabSizesPerHead.isEmpty else { return 0 }
        let bpe = Int64(max(1, bytesPerElement)), perHeadDim = Int64(max(1, engram.nEmbedPerNgram / max(1, engram.nHeadPerNgram)))
        let layers = max(1, engram.zeroBasedLayerIDs.count), ngrams = max(1, engram.maxNgramSize - 1)
        let sumRows = engram.vocabSizesPerHead.reduce(Int64(0)) { $0 + Int64(max(0, $1)) }
        let count = engram.vocabSizesPerHead.count
        let mult: Int64 = count == layers * ngrams * engram.nHeadPerNgram ? 1
            : count == ngrams * engram.nHeadPerNgram ? Int64(layers)
            : count == ngrams ? Int64(layers * engram.nHeadPerNgram) : 1
        return sumRows * mult * perHeadDim * bpe
    }

    public static func kvCacheGeometry(for config: HYV4FlashConfiguration) -> KVCacheGeometry {
        let dsaCount = config.dsaLayerIndices.count, swaCount = config.swaLayerIndices.count
        let latent = mlaLatentElementsPerToken(for: config)
        let idxPerTok = config.compressedIndexer.map { $0.headDim / max(1, $0.compressRatio) } ?? 0
        let groupSize = KVCacheGeometry.quantizedGroupSize(keyDim: config.kvLoraRank, valueDim: config.qkRopeHeadDim) ?? KVCacheGeometry.defaultQuantizedGroupSize
        return KVCacheGeometry(
            elementsPerToken: Double(dsaCount * (latent + idxPerTok)), keyElementsPerToken: Double(dsaCount * config.kvLoraRank),
            windowedElementsPerToken: Double(swaCount * latent), window: config.slidingWindow, fixedStateBytes: 0, quantizedGroupSize: groupSize
        )
    }
}
