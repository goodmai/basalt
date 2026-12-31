import Foundation

public enum Dory2LayerKind: String, Codable, Sendable, Equatable, CaseIterable {
    case linearAttention = "linear_attention"
    case fullAttention = "full_attention"
    case mlp = "mlp"
}

public enum Dory2RecurrentKVCacheMode: String, Codable, Sendable, Equatable, CaseIterable {
    case perLoop = "per_loop"
    case lastLoop = "last_loop"
}

public enum Dory2CacheSlotKind: String, Sendable, Equatable {
    case linearAttention
    case fullAttention
}

public struct Dory2CachePlan: Sendable, Equatable {
    public let slots: [Dory2CacheSlotKind]
    public let inputLayerSlots: [Int?]
    public let recurrentLayerSlots: [[Int?]]
    public let outputLayerSlots: [Int?]
    public let kvHeads: [Int]

    public init(config: Dory2Configuration, numLoops: Int? = nil) throws(BasaltError) {
        var config = config
        if let numLoops { config.nRecurrentLoops = numLoops }
        _ = try config.validated()
        let loops = config.nRecurrentLoops
        var builtSlots: [Dory2CacheSlotKind] = []
        var builtHeads: [Int] = []
        self.inputLayerSlots = Self.buildBlockSlots(
            range: 0 ..< config.nInputLayers, config: config, slots: &builtSlots, heads: &builtHeads
        )
        self.recurrentLayerSlots = Self.buildRecurrentSlots(
            loops: loops, config: config, slots: &builtSlots, heads: &builtHeads
        )
        let outStart = config.nInputLayers + config.nRecurrentLayers
        self.outputLayerSlots = Self.buildBlockSlots(
            range: outStart ..< (outStart + config.nOutputLayers), config: config, slots: &builtSlots, heads: &builtHeads
        )
        self.slots = builtSlots
        self.kvHeads = builtHeads
    }

    private static func appendSlot(
        _ kind: Dory2LayerKind,
        config: Dory2Configuration,
        slots: inout [Dory2CacheSlotKind],
        heads: inout [Int]
    ) -> Int? {
        switch kind {
        case .linearAttention:
            let index = slots.count
            slots.append(.linearAttention)
            heads.append(config.linearNumValueHeads)
            return index
        case .fullAttention:
            let index = slots.count
            slots.append(.fullAttention)
            heads.append(config.numKeyValueHeads)
            return index
        case .mlp:
            return nil
        }
    }

    private static func buildBlockSlots(
        range: Range<Int>,
        config: Dory2Configuration,
        slots: inout [Dory2CacheSlotKind],
        heads: inout [Int]
    ) -> [Int?] {
        range.map { appendSlot(config.layerTypes[$0], config: config, slots: &slots, heads: &heads) }
    }

    private static func buildRecurrentSlots(
        loops: Int,
        config: Dory2Configuration,
        slots: inout [Dory2CacheSlotKind],
        heads: inout [Int]
    ) -> [[Int?]] {
        var sharedAttention: [Int: Int] = [:]
        var recSlots: [[Int?]] = []
        recSlots.reserveCapacity(loops)
        for _ in 0 ..< loops {
            var row: [Int?] = []
            row.reserveCapacity(config.nRecurrentLayers)
            for local in 0 ..< config.nRecurrentLayers {
                let kind = config.layerTypes[config.nInputLayers + local]
                if kind == .fullAttention, config.recurrentKvCacheMode == .lastLoop {
                    let slot = sharedAttention[local] ?? appendSlot(.fullAttention, config: config, slots: &slots, heads: &heads)
                    if let slot { sharedAttention[local] = slot }
                    row.append(slot)
                } else {
                    row.append(appendSlot(kind, config: config, slots: &slots, heads: &heads))
                }
            }
            recSlots.append(row)
        }
        return recSlots
    }
}

public struct Dory2Configuration: Codable, Sendable, Equatable {
    public static let defaultModelType = "dory2"
    public static let supportedModelTypes: [String] = ["dory2"]
    public static let architectureName = "Dory2ForCausalLM"
    public static let maxVirtualLayers = 65_536

    public static let releasedLayerPattern = "M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M-M*-M-M-M-M-"
    public static let releasedLayerTypes: [Dory2LayerKind] = releasedLayerPattern.map { symbol in
        switch symbol {
        case "M": .linearAttention
        case "*": .fullAttention
        default: .mlp
        }
    }

    public var modelType: String = Dory2Configuration.defaultModelType
    public var vocabSize: Int = 131_072
    public var hiddenSize: Int = 3072
    public var intermediateSize: Int = 12_288
    public var numHiddenLayers: Int = 52
    public var layerTypes: [Dory2LayerKind] = Dory2Configuration.releasedLayerTypes
    public var nInputLayers: Int = 14
    public var nRecurrentLayers: Int = 24
    public var nOutputLayers: Int = 14
    public var nRecurrentLoops: Int = 4
    public var numAttentionHeads: Int = 24
    public var numKeyValueHeads: Int = 8
    public var headDim: Int = 128
    public var hiddenAct: String = "relu2"
    public var linearNumValueHeads: Int = 96
    public var linearValueHeadDim: Int = 32
    public var linearNumKeyHeads: Int = 8
    public var linearKeyHeadDim: Int = 64
    public var linearConvKernelDim: Int = 4
    public var linearNumHouseholder: Int = 3
    public var loopConditioningHiddenSize: Int = 256
    public var loopConditioningMaxLoops: Int = 4
    public var loopAdapterRank: Int = 256
    public var loopInputMixing: Bool = true
    public var rmsNormEps: Float = 1e-5
    public var maxPositionEmbeddings: Int = 262_144
    public var recurrentKvCacheMode: Dory2RecurrentKVCacheMode = .perLoop
    public var tieWordEmbeddings: Bool = false

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case vocabSize = "vocab_size"
        case hiddenSize = "hidden_size"
        case intermediateSize = "intermediate_size"
        case numHiddenLayers = "num_hidden_layers"
        case layerTypes = "layer_types"
        case nInputLayers = "n_input_layers"
        case nRecurrentLayers = "n_recurrent_layers"
        case nOutputLayers = "n_output_layers"
        case nRecurrentLoops = "n_recurrent_loops"
        case numAttentionHeads = "num_attention_heads"
        case numKeyValueHeads = "num_key_value_heads"
        case headDim = "head_dim"
        case hiddenAct = "hidden_act"
        case linearNumValueHeads = "linear_num_value_heads"
        case linearValueHeadDim = "linear_value_head_dim"
        case linearNumKeyHeads = "linear_num_key_heads"
        case linearKeyHeadDim = "linear_key_head_dim"
        case linearConvKernelDim = "linear_conv_kernel_dim"
        case linearNumHouseholder = "linear_num_householder"
        case loopConditioningHiddenSize = "loop_conditioning_hidden_size"
        case loopConditioningMaxLoops = "loop_conditioning_max_loops"
        case loopAdapterRank = "loop_adapter_rank"
        case loopInputMixing = "loop_input_mixing"
        case rmsNormEps = "rms_norm_eps"
        case maxPositionEmbeddings = "max_position_embeddings"
        case recurrentKvCacheMode = "recurrent_kv_cache_mode"
        case tieWordEmbeddings = "tie_word_embeddings"
    }

    public init(_ configure: (inout Self) -> Void = { _ in }) {
        configure(&self)
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        modelType = try c.decodeIfPresent(String.self, forKey: .modelType) ?? Self.defaultModelType
        vocabSize = try c.decode(Int.self, forKey: .vocabSize)
        hiddenSize = try c.decode(Int.self, forKey: .hiddenSize)
        intermediateSize = try c.decode(Int.self, forKey: .intermediateSize)
        numHiddenLayers = try c.decode(Int.self, forKey: .numHiddenLayers)
        layerTypes = try c.decodeIfPresent([Dory2LayerKind].self, forKey: .layerTypes) ?? Self.releasedLayerTypes
        nInputLayers = try c.decode(Int.self, forKey: .nInputLayers)
        nRecurrentLayers = try c.decode(Int.self, forKey: .nRecurrentLayers)
        nOutputLayers = try c.decode(Int.self, forKey: .nOutputLayers)
        nRecurrentLoops = try c.decodeIfPresent(Int.self, forKey: .nRecurrentLoops) ?? 4
        numAttentionHeads = try c.decode(Int.self, forKey: .numAttentionHeads)
        numKeyValueHeads = try c.decodeIfPresent(Int.self, forKey: .numKeyValueHeads) ?? numAttentionHeads
        headDim = try c.decodeIfPresent(Int.self, forKey: .headDim) ?? (numAttentionHeads > 0 ? hiddenSize / numAttentionHeads : 0)
        hiddenAct = try c.decodeIfPresent(String.self, forKey: .hiddenAct) ?? "relu2"
        linearNumValueHeads = try c.decode(Int.self, forKey: .linearNumValueHeads)
        linearValueHeadDim = try c.decode(Int.self, forKey: .linearValueHeadDim)
        linearNumKeyHeads = try c.decode(Int.self, forKey: .linearNumKeyHeads)
        linearKeyHeadDim = try c.decode(Int.self, forKey: .linearKeyHeadDim)
        linearConvKernelDim = try c.decodeIfPresent(Int.self, forKey: .linearConvKernelDim) ?? 4
        linearNumHouseholder = try c.decodeIfPresent(Int.self, forKey: .linearNumHouseholder) ?? 3
        loopConditioningHiddenSize = try c.decodeIfPresent(Int.self, forKey: .loopConditioningHiddenSize) ?? 256
        loopConditioningMaxLoops = try c.decodeIfPresent(Int.self, forKey: .loopConditioningMaxLoops) ?? 4
        loopAdapterRank = try c.decodeIfPresent(Int.self, forKey: .loopAdapterRank) ?? 256
        loopInputMixing = try c.decodeIfPresent(Bool.self, forKey: .loopInputMixing) ?? true
        rmsNormEps = try c.decodeIfPresent(Float.self, forKey: .rmsNormEps) ?? 1e-5
        maxPositionEmbeddings = try c.decodeIfPresent(Int.self, forKey: .maxPositionEmbeddings) ?? 262_144
        recurrentKvCacheMode = try c.decodeIfPresent(Dory2RecurrentKVCacheMode.self, forKey: .recurrentKvCacheMode) ?? .perLoop
        tieWordEmbeddings = try c.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) ?? false
    }
}

extension Dory2Configuration {
    public var linearKeyDim: Int { linearNumKeyHeads * linearKeyHeadDim }
    public var linearValueDim: Int { linearNumValueHeads * linearValueHeadDim }
    public var linearConvDim: Int { linearNumHouseholder * linearValueDim + (linearNumHouseholder + 1) * linearKeyDim }
    public var normGroupSize: Int { linearValueDim / linearNumKeyHeads }

    public func hasLoopConditioning(at layerIndex: Int) -> Bool {
        layerIndex >= nInputLayers && layerIndex < numHiddenLayers
    }

    public func cachePlan(numLoops: Int? = nil) throws(BasaltError) -> Dory2CachePlan {
        try Dory2CachePlan(config: self, numLoops: numLoops)
    }

    public static func decodeFlexible(from data: Data) throws -> Self {
        let decoder = JSONDecoder()
        decoder.allowsJSON5 = true
        return try decoder.decode(Self.self, from: data).validated()
    }

    public func validated(path: String = "config.json") throws(BasaltError) -> Self {
        try validateCoreGeometry(path: path)
        try validateRecurrencePartition(path: path)
        try validateLinearAndOverflow(path: path)
        return self
    }

    private func invalid(_ path: String, _ reason: String) -> BasaltError {
        .modelConfigurationInvalid(path: path, reason: "dory2 " + reason)
    }

    private func validateCoreGeometry(path: String) throws(BasaltError) {
        guard Self.supportedModelTypes.contains(modelType.lowercased()) else {
            throw invalid(path, "unsupported model_type '\(modelType)'")
        }
        guard hiddenSize > 0, intermediateSize > 0, vocabSize > 0, numHiddenLayers > 0, maxPositionEmbeddings > 0 else {
            throw invalid(path, "dimensions, num_hidden_layers, vocab_size, and max_position_embeddings must be positive")
        }
        guard rmsNormEps.isFinite, rmsNormEps > 0 else {
            throw invalid(path, "rms_norm_eps must be finite and positive")
        }
        guard hiddenAct.lowercased() == "relu2" else {
            throw invalid(path, "hidden_act must be 'relu2', got '\(hiddenAct)'")
        }
        guard numAttentionHeads > 0, numKeyValueHeads > 0, headDim > 0,
              numAttentionHeads.isMultiple(of: numKeyValueHeads) else {
            throw invalid(path, "attention head geometry must be positive with num_attention_heads divisible by num_key_value_heads")
        }
    }

    private func validateRecurrencePartition(path: String) throws(BasaltError) {
        guard nInputLayers >= 0, nRecurrentLayers >= 1, nOutputLayers >= 0 else {
            throw invalid(path, "layer partition counts must be non-negative with n_recurrent_layers >= 1")
        }
        let (inPlusRec, ov1) = nInputLayers.addingReportingOverflow(nRecurrentLayers)
        let (totalLayers, ov2) = inPlusRec.addingReportingOverflow(nOutputLayers)
        guard !ov1, !ov2, totalLayers == numHiddenLayers else {
            throw invalid(path, "n_input_layers + n_recurrent_layers + n_output_layers must equal num_hidden_layers (\(numHiddenLayers))")
        }
        guard layerTypes.count == numHiddenLayers else {
            throw invalid(path, "layer_types count (\(layerTypes.count)) must match num_hidden_layers (\(numHiddenLayers))")
        }
        guard nRecurrentLoops >= 1, loopConditioningMaxLoops >= 1 else {
            throw invalid(path, "n_recurrent_loops and loop_conditioning_max_loops must be >= 1")
        }
        let (loopedRec, ov3) = nRecurrentLayers.multipliedReportingOverflow(by: nRecurrentLoops)
        let (virtualA, ov4) = nInputLayers.addingReportingOverflow(loopedRec)
        let (virtualTotal, ov5) = virtualA.addingReportingOverflow(nOutputLayers)
        guard !ov3, !ov4, !ov5, virtualTotal <= Self.maxVirtualLayers else {
            throw invalid(path, "virtual looped layer count overflows or exceeds \(Self.maxVirtualLayers)")
        }
        guard loopConditioningHiddenSize > 0, loopConditioningHiddenSize.isMultiple(of: 2),
              loopAdapterRank >= 0 else {
            throw invalid(path, "loop_conditioning_hidden_size must be positive even and loop_adapter_rank >= 0")
        }
    }
}

extension Dory2Configuration {
    private func validateLinearAndOverflow(path: String) throws(BasaltError) {
        guard linearNumKeyHeads > 0, linearKeyHeadDim > 0,
              linearNumValueHeads > 0, linearValueHeadDim > 0,
              linearNumValueHeads.isMultiple(of: linearNumKeyHeads) else {
            throw invalid(path, "linear attention head geometry must be positive with value heads divisible by key heads")
        }
        guard linearConvKernelDim >= 1, linearNumHouseholder >= 1 else {
            throw invalid(path, "linear_conv_kernel_dim and linear_num_householder must be >= 1")
        }
        let axes = [vocabSize, hiddenSize, intermediateSize, loopAdapterRank]
        guard axes.allSatisfy({ Int32(exactly: $0) != nil }),
              checkedMultiply(maxPositionEmbeddings, linearNumHouseholder) != nil,
              linearConvKernelDim - 1 <= Int(Int32.max) - maxPositionEmbeddings,
              checkedMultiply(numAttentionHeads, headDim) != nil,
              checkedMultiply(numKeyValueHeads, headDim) != nil,
              checkedMultiply(loopConditioningHiddenSize, 2) != nil,
              let keyDim = checkedMultiply(linearNumKeyHeads, linearKeyHeadDim),
              let valueDim = checkedMultiply(linearNumValueHeads, linearValueHeadDim),
              checkedMultiply(linearKeyHeadDim, valueDim) != nil,
              checkedMultiply(linearNumHouseholder, linearNumValueHeads) != nil,
              let vBlock = checkedMultiply(linearNumHouseholder, valueDim),
              let kBlock = checkedMultiply(linearNumHouseholder + 1, keyDim),
              vBlock <= Int(Int32.max) - kBlock else {
            throw invalid(path, "an MLX tensor dimension exceeds Int32.max")
        }
    }

    private func checkedMultiply(_ lhs: Int, _ rhs: Int) -> Int? {
        let (product, overflow) = lhs.multipliedReportingOverflow(by: rhs)
        return overflow || product > Int(Int32.max) ? nil : product
    }
}
