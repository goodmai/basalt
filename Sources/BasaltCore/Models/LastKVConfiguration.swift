import Foundation

public struct LastKVConfiguration: Decodable, Sendable, Equatable {
    public static let modelType = "custom_recurrent_marin_akv254_reusekv"
    public static let architecture = "CustomRecurrentMarinAKV254ReuseKVForCausalLM"

    public let hiddenSize: Int
    public let intermediateSize: Int
    public let numHiddenLayers: Int
    public let numAttentionHeads: Int
    public let numKeyValueHeads: Int
    public let headDim: Int
    public let vocabSize: Int
    public let maxPositionEmbeddings: Int
    public let chunkSize: Int
    public let vGap: Int
    public let rmsNormEps: Float
    public let ropeTheta: Float
    public let ropeScaling: RopeScaling?
    public let deepVScaleInit: Scale

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type", architectures, mode = "akv254_kv_mode"
        case hiddenSize = "hidden_size", intermediateSize = "intermediate_size"
        case numHiddenLayers = "num_hidden_layers", numAttentionHeads = "num_attention_heads"
        case numKeyValueHeads = "num_key_value_heads", headDim = "head_dim"
        case vocabSize = "vocab_size", maxPositionEmbeddings = "max_position_embeddings"
        case chunkSize = "chunk_size", vGap = "v_gap", rmsNormEps = "rms_norm_eps"
        case ropeTheta = "rope_theta", ropeScaling = "rope_scaling"
        case deepVScaleInit = "deep_v_scale_init", rescaleMode = "deep_rescale_mode"
        case rescale = "deep_kv_rescale", frozen = "deep_scale_frozen"
        case useQKNorm = "use_qk_norm", useNope = "use_nope"
        case attentionBias = "attention_bias", mlpBias = "mlp_bias"
        case hiddenAct = "hidden_act", tied = "tie_word_embeddings"
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        try Self.validateFamily(c)
        hiddenSize = try c.decode(Int.self, forKey: .hiddenSize)
        intermediateSize = try c.decode(Int.self, forKey: .intermediateSize)
        numHiddenLayers = try c.decode(Int.self, forKey: .numHiddenLayers)
        numAttentionHeads = try c.decode(Int.self, forKey: .numAttentionHeads)
        numKeyValueHeads = try c.decode(Int.self, forKey: .numKeyValueHeads)
        headDim = try c.decodeIfPresent(Int.self, forKey: .headDim) ?? hiddenSize / max(1, numAttentionHeads)
        vocabSize = try c.decode(Int.self, forKey: .vocabSize)
        maxPositionEmbeddings = try c.decode(Int.self, forKey: .maxPositionEmbeddings)
        chunkSize = try c.contains(.chunkSize) ? c.decode(Int.self, forKey: .chunkSize) : 1024
        vGap = try c.contains(.vGap) ? c.decode(Int.self, forKey: .vGap) : 95
        rmsNormEps = try c.decodeIfPresent(Float.self, forKey: .rmsNormEps) ?? 1e-6
        ropeTheta = try c.decodeIfPresent(Float.self, forKey: .ropeTheta) ?? 10_000
        ropeScaling = try c.decodeIfPresent(RopeScaling.self, forKey: .ropeScaling)
        deepVScaleInit = try c.contains(.deepVScaleInit) ? c.decode(Scale.self, forKey: .deepVScaleInit) : .constant(1)
        try validateDimensions(c)
    }

    private static func validateFamily(_ c: KeyedDecodingContainer<CodingKeys>) throws {
        guard try c.decode(String.self, forKey: .modelType) == modelType else {
            throw DecodingError.dataCorruptedError(forKey: .modelType, in: c, debugDescription: "Expected LastKV reusekv")
        }
        if c.contains(.architectures), try c.decode([String].self, forKey: .architectures) != [architecture] {
            throw DecodingError.dataCorruptedError(forKey: .architectures, in: c, debugDescription: "Unexpected LastKV architecture")
        }
        let names: [(CodingKeys, String)] = [(.mode, "reusekv"), (.rescaleMode, "v"), (.hiddenAct, "silu")]
        for (key, value) in names where c.contains(key) {
            guard try c.decode(String.self, forKey: key) == value else {
                throw DecodingError.dataCorruptedError(forKey: key, in: c, debugDescription: "Expected \(value)")
            }
        }
        let flags: [(CodingKeys, Bool)] = [
            (.useQKNorm, true), (.useNope, false), (.rescale, true), (.frozen, false),
            (.attentionBias, false), (.mlpBias, false), (.tied, false)
        ]
        for (key, value) in flags where c.contains(key) {
            guard try c.decode(Bool.self, forKey: key) == value else {
                throw DecodingError.dataCorruptedError(forKey: key, in: c, debugDescription: "Expected \(value)")
            }
        }
    }

    private func validateDimensions(_ c: KeyedDecodingContainer<CodingKeys>) throws {
        let widths = [numHiddenLayers, hiddenSize, numAttentionHeads, numKeyValueHeads, headDim]
        let sizes = [intermediateSize, vocabSize, maxPositionEmbeddings, chunkSize]
        guard widths.allSatisfy({ (1 ... KVCacheGeometry.maxDimension).contains($0) }),
              sizes.allSatisfy({ (1 ... Int(Int32.max)).contains($0) }),
              headDim.isMultiple(of: 2), numAttentionHeads * headDim == hiddenSize,
              numAttentionHeads.isMultiple(of: numKeyValueHeads) else {
            throw DecodingError.dataCorruptedError(forKey: .hiddenSize, in: c, debugDescription: "Invalid LastKV dimensions or GQA grouping")
        }
        let rows = Int128(maxPositionEmbeddings) + 2 * Int128(chunkSize) * Int128(numHiddenLayers)
        guard rows * Int128(numKeyValueHeads * headDim * 4) <= Int128(Int64.max) else {
            throw DecodingError.dataCorruptedError(forKey: .chunkSize, in: c, debugDescription: "LastKV cache exceeds addressable storage")
        }
        guard vGap >= numHiddenLayers - 1 else {
            throw DecodingError.dataCorruptedError(forKey: .vGap, in: c, debugDescription: "Only final-layer KV reuse is supported")
        }
        guard rmsNormEps.isFinite, rmsNormEps > 0, ropeTheta.isFinite, ropeTheta > 0, ropeScaling?.isValid != false else {
            throw DecodingError.dataCorruptedError(forKey: .ropeScaling, in: c, debugDescription: "Invalid LastKV normalization or rotary parameters")
        }
        guard deepVScaleInit.isValid(layers: numHiddenLayers, heads: numKeyValueHeads) else {
            throw DecodingError.dataCorruptedError(forKey: .deepVScaleInit, in: c, debugDescription: "Expected one finite scale per layer and KV head")
        }
    }
}

extension LastKVConfiguration {
    public struct RopeScaling: Decodable, Equatable, Sendable {
        public let ropeType: String
        public let factor: Float
        public let lowFreqFactor: Float
        public let highFreqFactor: Float
        public let originalMaxPositionEmbeddings: Int

        enum CodingKeys: String, CodingKey {
            case ropeType = "rope_type", factor, lowFreqFactor = "low_freq_factor", highFreqFactor = "high_freq_factor"
            case originalMaxPositionEmbeddings = "original_max_position_embeddings"
        }

        fileprivate var isValid: Bool {
            ropeType == "llama3" && factor.isFinite && factor >= 1
                && lowFreqFactor > 0 && highFreqFactor.isFinite && highFreqFactor > lowFreqFactor
                && (1 ... Int(Int32.max)).contains(originalMaxPositionEmbeddings)
        }
    }

    public enum Scale: Decodable, Sendable, Equatable {
        case constant(Float)
        case perLayer([Float])
        case perHead([[Float]])

        public init(from decoder: any Decoder) throws {
            let c = try decoder.singleValueContainer()
            if let value = try? c.decode(Float.self) { self = .constant(value) }
            else if let values = try? c.decode([Float].self) { self = .perLayer(values) }
            else { self = .perHead(try c.decode([[Float]].self)) }
        }

        fileprivate func isValid(layers: Int, heads: Int) -> Bool {
            switch self {
            case .constant(let value): value.isFinite
            case .perLayer(let rows): rows.count == layers && rows.allSatisfy(\.isFinite)
            case .perHead(let rows):
                rows.count == layers && rows.allSatisfy { $0.count == heads && $0.allSatisfy(\.isFinite) }
            }
        }
    }

    public func deepVScale(forLayer layer: Int) -> [Float]? {
        guard (0 ..< numHiddenLayers).contains(layer) else { return nil }
        switch deepVScaleInit {
        case .constant(let value): return Array(repeating: value, count: numKeyValueHeads)
        case .perLayer(let values): return Array(repeating: values[layer], count: numKeyValueHeads)
        case .perHead(let values): return values[layer]
        }
    }
}

extension LastKVConfiguration {
    static func identifies(_ raw: [String: Any]) -> Bool {
        raw["model_type"] as? String == modelType || (raw["architectures"] as? [String])?.contains(architecture) == true
    }

    static func read(_ raw: [String: Any], root: [String: Any]) -> Self? {
        var config = raw
        if config["model_type"] == nil { config["model_type"] = root["model_type"] }
        guard JSONSerialization.isValidJSONObject(config),
              let data = try? JSONSerialization.data(withJSONObject: config) else { return nil }
        return try? JSONDecoder().decode(Self.self, from: data)
    }
}
