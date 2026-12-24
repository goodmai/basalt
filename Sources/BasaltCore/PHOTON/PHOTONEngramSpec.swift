import Foundation

public struct PHOTONEngramSpec: Codable, Sendable, Equatable, Hashable {
    public static let maxNGramOrder = 16
    public static let maxHashHeads = 64
    public static let maxTableSlots = 16_777_216

    public var ngramOrders: [Int]
    public var hashHeadCount: Int
    public var tableSlots: Int
    public var subDim: Int
    public var frozenAtOneX: Bool
    public var attachToEncoder: Bool
    public var attachToLocalDecoder: Bool

    enum CodingKeys: String, CodingKey {
        case ngramOrders = "ngram_orders"
        case hashHeadCount = "hash_head_count"
        case tableSlots = "table_slots"
        case subDim = "sub_dim"
        case frozenAtOneX = "frozen_at_one_x"
        case frozenAt1X = "frozen_at_1x"
        case attachToEncoder = "attach_to_encoder"
        case attachToLocalDecoder = "attach_to_local_decoder"
    }

    public init(
        ngramOrders: [Int] = [2, 3],
        hashHeadCount: Int = 8,
        tableSlots: Int = 4096,
        subDim: Int = 64,
        frozenAtOneX: Bool = true
    ) {
        self.ngramOrders = ngramOrders
        self.hashHeadCount = hashHeadCount
        self.tableSlots = tableSlots
        self.subDim = subDim
        self.frozenAtOneX = frozenAtOneX
        self.attachToEncoder = true
        self.attachToLocalDecoder = true
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        ngramOrders = try c.decodeIfPresent([Int].self, forKey: .ngramOrders) ?? [2, 3]
        hashHeadCount = try c.decodeIfPresent(Int.self, forKey: .hashHeadCount) ?? 8
        tableSlots = try c.decodeIfPresent(Int.self, forKey: .tableSlots) ?? 4096
        subDim = try c.decodeIfPresent(Int.self, forKey: .subDim) ?? 64
        frozenAtOneX = try c.decodeIfPresent(Bool.self, forKey: .frozenAtOneX)
            ?? c.decodeIfPresent(Bool.self, forKey: .frozenAt1X)
            ?? true
        attachToEncoder = try c.decodeIfPresent(Bool.self, forKey: .attachToEncoder) ?? true
        attachToLocalDecoder = try c.decodeIfPresent(Bool.self, forKey: .attachToLocalDecoder) ?? true
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(ngramOrders, forKey: .ngramOrders)
        try c.encode(hashHeadCount, forKey: .hashHeadCount)
        try c.encode(tableSlots, forKey: .tableSlots)
        try c.encode(subDim, forKey: .subDim)
        try c.encode(frozenAtOneX, forKey: .frozenAtOneX)
        try c.encode(attachToEncoder, forKey: .attachToEncoder)
        try c.encode(attachToLocalDecoder, forKey: .attachToLocalDecoder)
    }
}

extension PHOTONEngramSpec {
    public var tableCount: Int { ngramOrders.count * hashHeadCount }
    public var totalEmbeddingDim: Int { tableCount * subDim }
    public var maxOrder: Int { ngramOrders.max() ?? 1 }

    public func validate(path: String = "photon") throws(BasaltError) {
        guard !ngramOrders.isEmpty else {
            throw .modelConfigurationInvalid(path: path, reason: "photon engram_spec ngram_orders must not be empty")
        }
        guard Set(ngramOrders).count == ngramOrders.count else {
            throw .modelConfigurationInvalid(path: path, reason: "photon engram_spec ngram_orders must be unique")
        }
        for order in ngramOrders {
            guard (1 ... Self.maxNGramOrder).contains(order) else {
                throw .modelConfigurationInvalid(
                    path: path,
                    reason: "photon engram_spec n-gram order (\(order)) must be in 1...\(Self.maxNGramOrder)"
                )
            }
        }
        guard (1 ... Self.maxHashHeads).contains(hashHeadCount) else {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "photon engram_spec hash_head_count (\(hashHeadCount)) must be in 1...\(Self.maxHashHeads)"
            )
        }
        guard (1 ... Self.maxTableSlots).contains(tableSlots) else {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "photon engram_spec table_slots (\(tableSlots)) must be in 1...\(Self.maxTableSlots)"
            )
        }
        guard subDim > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "photon engram_spec sub_dim (\(subDim)) must be positive")
        }
        let (tables, tableOverflow) = ngramOrders.count.multipliedReportingOverflow(by: hashHeadCount)
        let (_, dimOverflow) = tables.multipliedReportingOverflow(by: subDim)
        guard !tableOverflow, !dimOverflow else {
            throw .modelConfigurationInvalid(path: path, reason: "photon engram_spec total embedding dimension overflows Int")
        }
    }
}

public struct PHOTONQwen4MoEBridgeSpec: Codable, Sendable, Equatable, Hashable {
    public static let defaultSourceModelType = "qwen4_moe"

    public var sourceModelType: String
    public var sourceNumLayers: Int
    public var gdnToQsaRatio: Int
    public var hcStreamCount: Int
    public var sourceHiddenDim: Int
    public var numRoutedExperts: Int
    public var numExpertsPerToken: Int
    public var hasSharedExpert: Bool
    public var freezeRoutedExperts: Bool
    public var routedExpertBits: Int
    public var photonCompressionFactor: Int
    public var photonChunkFactors: [Int]

    enum CodingKeys: String, CodingKey {
        case sourceModelType = "source_model_type"
        case sourceNumLayers = "source_num_layers"
        case gdnToQsaRatio = "gdn_to_qsa_ratio"
        case hcStreamCount = "hc_stream_count"
        case sourceHiddenDim = "source_hidden_dim"
        case numRoutedExperts = "num_routed_experts"
        case numExpertsPerToken = "num_experts_per_tok"
        case hasSharedExpert = "has_shared_expert"
        case freezeRoutedExperts = "freeze_routed_experts"
        case routedExpertBits = "routed_expert_bits"
        case photonCompressionFactor = "photon_compression_factor"
        case photonChunkFactors = "photon_chunk_factors"
    }

    public init(
        sourceModelType: String = Self.defaultSourceModelType,
        sourceNumLayers: Int = 40,
        gdnToQsaRatio: Int = 3,
        hcStreamCount: Int = 4,
        sourceHiddenDim: Int = 2048
    ) {
        self.sourceModelType = sourceModelType
        self.sourceNumLayers = sourceNumLayers
        self.gdnToQsaRatio = gdnToQsaRatio
        self.hcStreamCount = hcStreamCount
        self.sourceHiddenDim = sourceHiddenDim
        self.numRoutedExperts = 256
        self.numExpertsPerToken = 8
        self.hasSharedExpert = true
        self.freezeRoutedExperts = true
        self.routedExpertBits = 4
        self.photonCompressionFactor = 16
        self.photonChunkFactors = [4, 4]
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        sourceModelType = try c.decodeIfPresent(String.self, forKey: .sourceModelType) ?? Self.defaultSourceModelType
        sourceNumLayers = try c.decodeIfPresent(Int.self, forKey: .sourceNumLayers) ?? 40
        gdnToQsaRatio = try c.decodeIfPresent(Int.self, forKey: .gdnToQsaRatio) ?? 3
        hcStreamCount = try c.decodeIfPresent(Int.self, forKey: .hcStreamCount) ?? 4
        sourceHiddenDim = try c.decodeIfPresent(Int.self, forKey: .sourceHiddenDim) ?? 2048
        numRoutedExperts = try c.decodeIfPresent(Int.self, forKey: .numRoutedExperts) ?? 256
        numExpertsPerToken = try c.decodeIfPresent(Int.self, forKey: .numExpertsPerToken) ?? 8
        hasSharedExpert = try c.decodeIfPresent(Bool.self, forKey: .hasSharedExpert) ?? true
        freezeRoutedExperts = try c.decodeIfPresent(Bool.self, forKey: .freezeRoutedExperts) ?? true
        routedExpertBits = try c.decodeIfPresent(Int.self, forKey: .routedExpertBits) ?? 4
        photonCompressionFactor = try c.decodeIfPresent(Int.self, forKey: .photonCompressionFactor) ?? 16
        photonChunkFactors = try c.decodeIfPresent([Int].self, forKey: .photonChunkFactors) ?? [4, 4]
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(sourceModelType, forKey: .sourceModelType)
        try c.encode(sourceNumLayers, forKey: .sourceNumLayers)
        try c.encode(gdnToQsaRatio, forKey: .gdnToQsaRatio)
        try c.encode(hcStreamCount, forKey: .hcStreamCount)
        try c.encode(sourceHiddenDim, forKey: .sourceHiddenDim)
        try c.encode(numRoutedExperts, forKey: .numRoutedExperts)
        try c.encode(numExpertsPerToken, forKey: .numExpertsPerToken)
        try c.encode(hasSharedExpert, forKey: .hasSharedExpert)
        try c.encode(freezeRoutedExperts, forKey: .freezeRoutedExperts)
        try c.encode(routedExpertBits, forKey: .routedExpertBits)
        try c.encode(photonCompressionFactor, forKey: .photonCompressionFactor)
        try c.encode(photonChunkFactors, forKey: .photonChunkFactors)
    }
}

extension PHOTONQwen4MoEBridgeSpec {
    public var fullAttentionInterval: Int { gdnToQsaRatio + 1 }
    public var hcFlattenedDim: Int { hcStreamCount * sourceHiddenDim }

    public func sourceLayerTypes() -> [String] {
        let interval = Swift.max(1, fullAttentionInterval)
        return (0 ..< Swift.max(0, sourceNumLayers)).map { idx in
            (idx + 1).isMultiple(of: interval) ? "indexed_attention" : "linear_attention"
        }
    }

    public func validate(path: String = "qwen4_moe") throws(BasaltError) {
        guard sourceNumLayers >= 1, gdnToQsaRatio >= 0, hcStreamCount >= 1, sourceHiddenDim >= 1 else {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "qwen4_moe bridge requires positive layer, HC stream, and hidden dimensions"
            )
        }
        guard numRoutedExperts >= 1, numExpertsPerToken >= 1, numExpertsPerToken <= numRoutedExperts else {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "qwen4_moe bridge num_experts_per_tok (\(numExpertsPerToken)) must be in 1...\(numRoutedExperts)"
            )
        }
        guard (2 ... 16).contains(routedExpertBits) else {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "qwen4_moe bridge routed_expert_bits (\(routedExpertBits)) must be in 2...16"
            )
        }
        guard !photonChunkFactors.isEmpty, photonChunkFactors.allSatisfy({ $0 >= 1 }) else {
            throw .modelConfigurationInvalid(path: path, reason: "qwen4_moe bridge photon_chunk_factors must be non-empty and positive")
        }
        let product = photonChunkFactors.reduce(1, *)
        guard product == photonCompressionFactor else {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "qwen4_moe bridge chunk product (\(product)) must equal photon_compression_factor (\(photonCompressionFactor))"
            )
        }
    }

    public static func isFrozenParameterKey(
        _ key: String,
        freezeRoutedExperts: Bool,
        freezeEngram: Bool
    ) -> Bool {
        if freezeEngram && (key.contains("engram_table.") || key.contains("ngram_embedding.")) {
            return true
        }
        if freezeRoutedExperts && (
            key.contains(".switch_mlp.")
                || key.hasPrefix("switch_mlp.")
                || key.contains(".routed_experts.")
                || key.hasPrefix("routed_experts.")
                || key.contains(".experts.")
                || key.hasPrefix("experts.")
        ) {
            return true
        }
        return false
    }
}
