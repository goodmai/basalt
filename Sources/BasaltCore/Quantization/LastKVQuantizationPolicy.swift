public enum LastKVTensorQuantDecision: String, Sendable, Codable, Equatable, CaseIterable {
    case quantizeLinear = "quantize_linear"
    case preserveFullPrecision = "preserve_full_precision"
}

public struct LastKVTensorClassification: Sendable, Codable, Equatable {
    public let tensorName: String
    public let decision: LastKVTensorQuantDecision
    public let reason: String
    public let layerIndex: Int?
    public let isRecognized: Bool

    public var shouldQuantize: Bool { decision == .quantizeLinear }

    public init(
        tensorName: String,
        decision: LastKVTensorQuantDecision,
        reason: String,
        layerIndex: Int? = nil,
        isRecognized: Bool = true
    ) {
        self.tensorName = tensorName
        self.decision = decision
        self.reason = reason
        self.layerIndex = layerIndex
        self.isRecognized = isRecognized
    }
}

public struct LastKVQuantizationPolicy: Sendable, Codable, Equatable {
    public static let globalTensorCount = 3
    public static let perLayerTensorCount = 13
    public static let perLayerQuantizableLinearCount = 7
    public static let perLayerPreservedCount = 6
    public static let supportedBits: Set<Int> = [2, 3, 4, 5, 6, 8, 16]
    public static let supportedGroupSizes: Set<Int> = [32, 64, 128]

    private static let layerPrefix = "model.layers."

    private static let perLayerSuffixOrder: [String] = [
        "input_layernorm.weight",
        "post_attention_layernorm.weight",
        "self_attn.q_proj.weight",
        "self_attn.k_proj.weight",
        "self_attn.v_proj.weight",
        "self_attn.o_proj.weight",
        "self_attn.q_norm.weight",
        "self_attn.k_norm.weight",
        "self_attn.prev_chunk_alphas",
        "self_attn.deep_v_scale",
        "mlp.gate_proj.weight",
        "mlp.up_proj.weight",
        "mlp.down_proj.weight"
    ]

    private static let quantizableLayerSuffixes: [String: String] = [
        "self_attn.q_proj.weight": "attention_q_proj",
        "self_attn.k_proj.weight": "attention_k_proj",
        "self_attn.v_proj.weight": "attention_v_proj",
        "self_attn.o_proj.weight": "attention_o_proj",
        "mlp.gate_proj.weight": "mlp_gate_proj",
        "mlp.up_proj.weight": "mlp_up_proj",
        "mlp.down_proj.weight": "mlp_down_proj"
    ]

    private static let preservedLayerSuffixes: [String: String] = [
        "self_attn.prev_chunk_alphas": "lastkv_prev_chunk_alphas",
        "self_attn.deep_v_scale": "lastkv_deep_v_scale",
        "self_attn.q_norm.weight": "attention_q_norm",
        "self_attn.k_norm.weight": "attention_k_norm",
        "input_layernorm.weight": "input_layernorm",
        "post_attention_layernorm.weight": "post_attention_layernorm"
    ]

    public let quantizeEmbeddings: Bool

    public init(quantizeEmbeddings: Bool = false) {
        self.quantizeEmbeddings = quantizeEmbeddings
    }

    public static func expectedTensorCount(for config: LastKVConfiguration) -> Int {
        globalTensorCount + perLayerTensorCount * config.numHiddenLayers
    }

    public static func expectedTensorNames(for config: LastKVConfiguration) -> [String] {
        var names: [String] = []
        names.reserveCapacity(expectedTensorCount(for: config))
        names.append("model.embed_tokens.weight")
        for layer in 0 ..< config.numHiddenLayers {
            let prefix = "\(layerPrefix)\(layer)."
            for suffix in perLayerSuffixOrder {
                names.append(prefix + suffix)
            }
        }
        names.append("model.norm.weight")
        names.append("lm_head.weight")
        return names
    }

    public func classify(_ tensorName: String, layerCount: Int? = nil) -> LastKVTensorClassification {
        switch tensorName {
        case "model.embed_tokens.weight":
            return LastKVTensorClassification(
                tensorName: tensorName,
                decision: quantizeEmbeddings ? .quantizeLinear : .preserveFullPrecision,
                reason: quantizeEmbeddings ? "embedding_table_opt_in" : "embedding_table_preserved"
            )
        case "model.norm.weight":
            return LastKVTensorClassification(
                tensorName: tensorName,
                decision: .preserveFullPrecision,
                reason: "final_rms_norm"
            )
        case "lm_head.weight":
            return LastKVTensorClassification(
                tensorName: tensorName,
                decision: .preserveFullPrecision,
                reason: "lm_head_preserved"
            )
        default:
            return classifyLayerTensor(tensorName, layerCount: layerCount)
        }
    }

    public func decision(for tensorName: String, layerCount: Int? = nil) -> LastKVTensorQuantDecision {
        classify(tensorName, layerCount: layerCount).decision
    }

    public func shouldQuantize(_ tensorName: String, layerCount: Int? = nil) -> Bool {
        classify(tensorName, layerCount: layerCount).shouldQuantize
    }

    public func validateManifest(
        tensorNames: [String],
        config: LastKVConfiguration
    ) throws(BasaltError) {
        try Self.validateManifest(tensorNames: tensorNames, config: config)
    }

    public static func validateManifest(
        tensorNames: [String],
        config: LastKVConfiguration
    ) throws(BasaltError) {
        let expected = Set(expectedTensorNames(for: config))
        var seen: Set<String> = []
        seen.reserveCapacity(tensorNames.count)
        for name in tensorNames {
            guard seen.insert(name).inserted else {
                throw .weightsCorrupted(path: "lastkv", reason: "Duplicate LastKV tensor '\(name)' in manifest")
            }
            guard expected.contains(name) else {
                throw .weightsCorrupted(path: "lastkv", reason: "Unexpected LastKV tensor '\(name)' in manifest")
            }
        }
        let missing = expected.subtracting(seen)
        guard missing.isEmpty else {
            let sample = missing.sorted().prefix(5).joined(separator: ", ")
            throw .weightsCorrupted(
                path: "lastkv",
                reason: "Missing \(missing.count) LastKV tensor(s) (expected \(expected.count), got \(seen.count)): \(sample)"
            )
        }
    }

    public func memoryBudget(
        config: LastKVConfiguration,
        bits: Int = 4,
        groupSize: Int = 64,
        contextTokens: Int? = nil
    ) throws(BasaltError) -> MemoryBudgetEstimate {
        try MemoryBudgetEstimate.estimate(
            config: config,
            bits: bits,
            groupSize: groupSize,
            quantizeEmbeddings: quantizeEmbeddings,
            contextTokens: contextTokens
        )
    }
}

extension LastKVQuantizationPolicy {
    private func classifyLayerTensor(_ tensorName: String, layerCount: Int?) -> LastKVTensorClassification {
        guard tensorName.hasPrefix(Self.layerPrefix) else {
            return unrecognized(tensorName)
        }
        let remainder = tensorName.dropFirst(Self.layerPrefix.count)
        guard let dot = remainder.firstIndex(of: "."),
              let layerIndex = Self.parseCanonicalLayerIndex(remainder[..<dot]) else {
            return unrecognized(tensorName)
        }
        if let layerCount {
            guard layerCount > 0, layerIndex < layerCount else {
                return LastKVTensorClassification(
                    tensorName: tensorName,
                    decision: .preserveFullPrecision,
                    reason: "layer_index_out_of_range",
                    layerIndex: layerIndex,
                    isRecognized: false
                )
            }
        }
        let suffix = String(remainder[remainder.index(after: dot)...])
        if let reason = Self.quantizableLayerSuffixes[suffix] {
            return LastKVTensorClassification(
                tensorName: tensorName,
                decision: .quantizeLinear,
                reason: reason,
                layerIndex: layerIndex
            )
        }
        if let reason = Self.preservedLayerSuffixes[suffix] {
            return LastKVTensorClassification(
                tensorName: tensorName,
                decision: .preserveFullPrecision,
                reason: reason,
                layerIndex: layerIndex
            )
        }
        return unrecognized(tensorName)
    }

    private func unrecognized(_ tensorName: String) -> LastKVTensorClassification {
        LastKVTensorClassification(
            tensorName: tensorName,
            decision: .preserveFullPrecision,
            reason: "unrecognized_tensor",
            layerIndex: nil,
            isRecognized: false
        )
    }

    private static func parseCanonicalLayerIndex(_ token: Substring) -> Int? {
        guard !token.isEmpty, token.allSatisfy({ $0.isASCII && $0.isNumber }) else { return nil }
        if token.count > 1, token.first == "0" { return nil }
        return Int(token)
    }
}

extension LastKVQuantizationPolicy {
    public struct MemoryBudgetEstimate: Sendable, Codable, Equatable {
        public let bits: Int
        public let groupSize: Int
        public let quantizeEmbeddings: Bool
        public let contextTokens: Int
        public let totalTensorCount: Int
        public let quantizedTensorCount: Int
        public let preservedTensorCount: Int
        public let totalParameters: Int64
        public let quantizedParameters: Int64
        public let preservedParameters: Int64
        public let bf16WeightBytes: Int64
        public let quantizedPackedBytes: Int64
        public let quantizedGroupParamBytes: Int64
        public let quantizedWeightBytes: Int64
        public let preservedWeightBytes: Int64
        public let totalWeightBytes: Int64
        public let reservedKVBytes: Int64
        public let noAliasKVBytes: Int64
        public let aliasedKVBytes: Int64
        public let totalBytesWithReservedKV: Int64

        public var totalBytesWithNoAliasKV: Int64 {
            totalWeightBytes + noAliasKVBytes
        }

        public var effectiveBitsPerParameter: Double {
            totalParameters > 0 ? (Double(totalWeightBytes) * 8.0) / Double(totalParameters) : 0
        }

        public func fitsOnHost(
            ramBytes: Int64,
            workingSetFraction: Double = 0.75,
            overheadBytes: Int64 = 0
        ) -> Bool {
            guard ramBytes > 0, overheadBytes >= 0,
                  workingSetFraction.isFinite, workingSetFraction > 0, workingSetFraction <= 1.0 else {
                return false
            }
            let required = Int128(totalBytesWithReservedKV) + Int128(overheadBytes)
            if workingSetFraction == 1.0 {
                return required <= Int128(ramBytes)
            }
            let scaled = (Double(ramBytes) * workingSetFraction).rounded(.down)
            guard let budget = Int64(exactly: scaled) else { return false }
            return required <= Int128(min(budget, ramBytes))
        }
    }
}

extension LastKVQuantizationPolicy.MemoryBudgetEstimate {
    private struct ParameterTotals {
        let totalTensors: Int
        let quantizedTensors: Int
        let preservedTensors: Int
        let totalParams: Int128
        let quantizedParams: Int128
        let preservedParams: Int128
        let quantizedGroups: Int128
    }

    public static func estimate(
        config: LastKVConfiguration,
        bits: Int = 4,
        groupSize: Int = 64,
        quantizeEmbeddings: Bool = false,
        contextTokens: Int? = nil
    ) throws(BasaltError) -> Self {
        try validateOptions(config: config, bits: bits, groupSize: groupSize)
        let resolvedContext = contextTokens ?? config.maxPositionEmbeddings
        let kvFootprint = try LastKVChunkPlanCore(config).footprint(seenTokens: resolvedContext)
        let totals = computeParameterTotals(
            config: config,
            bits: bits,
            groupSize: groupSize,
            quantizeEmbeddings: quantizeEmbeddings
        )
        let bf16Bytes128 = totals.totalParams * 2
        let packedBytes128 = bits < 16 ? (totals.quantizedParams * Int128(bits)) / 8 : 0
        let groupBytes128 = bits < 16 ? totals.quantizedGroups * 4 : 0
        let quantBytes128 = packedBytes128 + groupBytes128
        let preservedBytes128 = totals.preservedParams * 2
        let totalWeight128 = quantBytes128 + preservedBytes128
        let totalWithKV128 = totalWeight128 + Int128(kvFootprint.reservedBytes.rawValue)
        return Self(
            bits: bits,
            groupSize: groupSize,
            quantizeEmbeddings: bits < 16 && quantizeEmbeddings,
            contextTokens: resolvedContext,
            totalTensorCount: totals.totalTensors,
            quantizedTensorCount: totals.quantizedTensors,
            preservedTensorCount: totals.preservedTensors,
            totalParameters: try checkedInt64(totals.totalParams, label: "totalParameters"),
            quantizedParameters: try checkedInt64(totals.quantizedParams, label: "quantizedParameters"),
            preservedParameters: try checkedInt64(totals.preservedParams, label: "preservedParameters"),
            bf16WeightBytes: try checkedInt64(bf16Bytes128, label: "bf16WeightBytes"),
            quantizedPackedBytes: try checkedInt64(packedBytes128, label: "quantizedPackedBytes"),
            quantizedGroupParamBytes: try checkedInt64(groupBytes128, label: "quantizedGroupParamBytes"),
            quantizedWeightBytes: try checkedInt64(quantBytes128, label: "quantizedWeightBytes"),
            preservedWeightBytes: try checkedInt64(preservedBytes128, label: "preservedWeightBytes"),
            totalWeightBytes: try checkedInt64(totalWeight128, label: "totalWeightBytes"),
            reservedKVBytes: kvFootprint.reservedBytes.rawValue,
            noAliasKVBytes: kvFootprint.noAliasBytes.rawValue,
            aliasedKVBytes: kvFootprint.aliasedBytes.rawValue,
            totalBytesWithReservedKV: try checkedInt64(totalWithKV128, label: "totalBytesWithReservedKV")
        )
    }

    private static func validateOptions(
        config: LastKVConfiguration,
        bits: Int,
        groupSize: Int
    ) throws(BasaltError) {
        guard LastKVQuantizationPolicy.supportedBits.contains(bits) else {
            throw .invalidRequestStructure(details: "LastKV quantization bits must be one of 2, 3, 4, 5, 6, 8, or 16")
        }
        if bits == 16 {
            guard groupSize > 0 else {
                throw .invalidRequestStructure(details: "LastKV groupSize must be positive")
            }
            return
        }
        guard LastKVQuantizationPolicy.supportedGroupSizes.contains(groupSize) else {
            throw .invalidRequestStructure(details: "LastKV affine groupSize must be one of 32, 64, or 128")
        }
        let qWidth = config.numAttentionHeads * config.headDim
        guard config.hiddenSize.isMultiple(of: groupSize),
              qWidth.isMultiple(of: groupSize),
              config.intermediateSize.isMultiple(of: groupSize) else {
            throw .invalidRequestStructure(
                details: "LastKV linear input dimensions must be multiples of groupSize \(groupSize)"
            )
        }
    }

    private static func computeParameterTotals(
        config: LastKVConfiguration,
        bits: Int,
        groupSize: Int,
        quantizeEmbeddings: Bool
    ) -> ParameterTotals {
        let h = Int128(config.hiddenSize)
        let inter = Int128(config.intermediateSize)
        let layers = Int128(config.numHiddenLayers)
        let qOut = Int128(config.numAttentionHeads) * Int128(config.headDim)
        let kvOut = Int128(config.numKeyValueHeads) * Int128(config.headDim)
        let vocab = Int128(config.vocabSize)
        let embedParams = vocab * h
        let lmHeadParams = vocab * h
        let finalNormParams = h
        let attnLinearParams = (qOut * h) + (2 * kvOut * h) + (h * qOut)
        let mlpLinearParams = (2 * inter * h) + (h * inter)
        let perLayerLinearParams = attnLinearParams + mlpLinearParams
        let perLayerPreservedParams = (2 * h) + (2 * Int128(config.headDim)) + (2 * Int128(config.numKeyValueHeads))
        let totalLinearParams = layers * perLayerLinearParams
        let totalNonLinearParams = embedParams + lmHeadParams + finalNormParams + (layers * perLayerPreservedParams)
        let totalParams = totalLinearParams + totalNonLinearParams
        let totalTensors = LastKVQuantizationPolicy.expectedTensorCount(for: config)
        if bits == 16 {
            return ParameterTotals(
                totalTensors: totalTensors,
                quantizedTensors: 0,
                preservedTensors: totalTensors,
                totalParams: totalParams,
                quantizedParams: 0,
                preservedParams: totalParams,
                quantizedGroups: 0
            )
        }
        let quantParams = totalLinearParams + (quantizeEmbeddings ? embedParams : 0)
        let preservedParams = totalParams - quantParams
        let g = Int128(groupSize)
        let attnGroups = qOut * (h / g) + 2 * kvOut * (h / g) + h * (qOut / g)
        let mlpGroups = 2 * inter * (h / g) + h * (inter / g)
        let perLayerGroups = attnGroups + mlpGroups
        let quantGroups = layers * perLayerGroups + (quantizeEmbeddings ? vocab * (h / g) : 0)
        let quantTensors = LastKVQuantizationPolicy.perLayerQuantizableLinearCount * config.numHiddenLayers + (quantizeEmbeddings ? 1 : 0)
        return ParameterTotals(
            totalTensors: totalTensors,
            quantizedTensors: quantTensors,
            preservedTensors: totalTensors - quantTensors,
            totalParams: totalParams,
            quantizedParams: quantParams,
            preservedParams: preservedParams,
            quantizedGroups: quantGroups
        )
    }

    private static func checkedInt64(_ value: Int128, label: String) throws(BasaltError) -> Int64 {
        guard value >= 0, value <= Int128(Int64.max) else {
            throw .invalidRequestStructure(details: "LastKV \(label) exceeds Int64 capacity")
        }
        return Int64(value)
    }
}
