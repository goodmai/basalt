public struct PHOTONSparseCopySpec: Codable, Equatable, Hashable, Sendable {
    public let enabled: Bool
    public let queryHeads: Int
    public let keyValueHeads: Int
    public let headDimension: Int
    public let convolutionWidth: Int
    public let blockSize: Int
    public let topKBlocks: Int
    public let localWindow: Int
    public let useRoPE: Bool
    public let minimumDistance: Int
    public let hasSink: Bool
    public let perHeadGate: Bool
    public let trainDenseProbability: Float

    public var keyValueWidth: Int { keyValueHeads * headDimension }
    public var queryWidth: Int { queryHeads * headDimension }

    private enum CodingKeys: String, CodingKey {
        case enabled
        case queryHeads = "num_q_heads"
        case keyValueHeads = "num_kv_heads"
        case headDimension = "head_dim"
        case convolutionWidth = "conv_kernel"
        case blockSize = "block_size"
        case topKBlocks = "top_k_blocks"
        case localWindow = "local_window"
        case useRoPE = "use_rope"
        case minimumDistance = "min_copy_distance"
        case hasSink = "has_sink"
        case perHeadGate = "per_head_gate"
        case trainDenseProbability = "train_dense_prob"
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        enabled = try c.decodeIfPresent(Bool.self, forKey: .enabled) ?? false
        queryHeads = try c.decodeIfPresent(Int.self, forKey: .queryHeads) ?? 4
        keyValueHeads = try c.decodeIfPresent(Int.self, forKey: .keyValueHeads) ?? 2
        headDimension = try c.decodeIfPresent(Int.self, forKey: .headDimension) ?? 64
        convolutionWidth = try c.decodeIfPresent(Int.self, forKey: .convolutionWidth) ?? 4
        blockSize = try c.decodeIfPresent(Int.self, forKey: .blockSize) ?? 16
        topKBlocks = try c.decodeIfPresent(Int.self, forKey: .topKBlocks) ?? 8
        localWindow = try c.decodeIfPresent(Int.self, forKey: .localWindow) ?? 32
        useRoPE = try c.decodeIfPresent(Bool.self, forKey: .useRoPE) ?? true
        minimumDistance = try c.decodeIfPresent(Int.self, forKey: .minimumDistance) ?? 1
        hasSink = try c.decodeIfPresent(Bool.self, forKey: .hasSink) ?? false
        perHeadGate = try c.decodeIfPresent(Bool.self, forKey: .perHeadGate) ?? hasSink
        trainDenseProbability = try c.decodeIfPresent(Float.self, forKey: .trainDenseProbability) ?? 0
        try validate()
    }

    private func validate() throws(BasaltError) {
        let path = "sparse_copy_bypass"
        guard (1 ... 256).contains(queryHeads), (1 ... queryHeads).contains(keyValueHeads),
              queryHeads.isMultiple(of: keyValueHeads), (1 ... 512).contains(headDimension),
              !useRoPE || headDimension.isMultiple(of: 2)
        else {
            throw .modelConfigurationInvalid(path: path, reason: "invalid PHOTON sparse copy head dimensions")
        }
        let positions = 1 ... Int(Int32.max)
        let windows = 0 ... Int(Int32.max)
        guard (1 ... 256).contains(convolutionWidth), positions.contains(blockSize),
              windows.contains(topKBlocks), windows.contains(localWindow),
              positions.contains(minimumDistance), (0 ... 1).contains(trainDenseProbability)
        else {
            throw .modelConfigurationInvalid(path: path, reason: "invalid PHOTON sparse copy window or probability")
        }
    }
}
