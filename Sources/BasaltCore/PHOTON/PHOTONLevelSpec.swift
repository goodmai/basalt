import Foundation

public struct PHOTONLevelSpec: Codable, Sendable, Equatable, Hashable {
    public var encoderLayerTypes: [String]
    public var decoderLayerTypes: [String]

    enum CodingKeys: String, CodingKey {
        case encoderLayerTypes = "encoder_layer_types"
        case decoderLayerTypes = "decoder_layer_types"
    }

    public init(encoderLayerTypes: [String] = [], decoderLayerTypes: [String] = []) {
        self.encoderLayerTypes = encoderLayerTypes
        self.decoderLayerTypes = decoderLayerTypes
    }
}

public struct PHOTONGemma4Options: Codable, Sendable, Equatable, Hashable {
    public var donorArchitecture: String? = nil
    public var numGlobalKeyValueHeads: Int? = nil
    public var globalHeadDim: Int? = nil
    public var attentionKEqV: Bool = false
    public var slidingWindow: Int? = nil
    public var hiddenActivation: String? = nil
    public var finalLogitSoftcapping: Float? = nil
    public var fullRopeTheta: Float? = nil
    public var fullPartialRotaryFactor: Float? = nil
    public var vNorm: Bool = false
    public var layerScalar: Bool = false
    public var fourNormBlock: Bool = false
    public var useEncoderBOSLatent: Bool = false
    public var levelSpecs: [PHOTONLevelSpec]? = nil

    enum CodingKeys: String, CodingKey {
        case donorArchitecture = "donor_architecture"
        case numGlobalKeyValueHeads = "num_global_key_value_heads"
        case globalHeadDim = "global_head_dim"
        case attentionKEqV = "attention_k_eq_v"
        case slidingWindow = "sliding_window"
        case hiddenActivation = "hidden_activation"
        case finalLogitSoftcapping = "final_logit_softcapping"
        case fullRopeTheta = "full_rope_theta"
        case fullPartialRotaryFactor = "full_partial_rotary_factor"
        case vNorm = "v_norm"
        case layerScalar = "layer_scalar"
        case fourNormBlock = "four_norm_block"
        case useEncoderBOSLatent = "use_encoder_bos_latent"
        case levelSpecs = "level_specs"
    }

    public init() {}

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        donorArchitecture = try c.decodeIfPresent(String.self, forKey: .donorArchitecture)
        numGlobalKeyValueHeads = try c.decodeIfPresent(Int.self, forKey: .numGlobalKeyValueHeads)
        globalHeadDim = try c.decodeIfPresent(Int.self, forKey: .globalHeadDim)
        attentionKEqV = try c.decodeIfPresent(Bool.self, forKey: .attentionKEqV) ?? false
        slidingWindow = try c.decodeIfPresent(Int.self, forKey: .slidingWindow)
        hiddenActivation = try c.decodeIfPresent(String.self, forKey: .hiddenActivation)
        finalLogitSoftcapping = try c.decodeIfPresent(Float.self, forKey: .finalLogitSoftcapping)
        fullRopeTheta = try c.decodeIfPresent(Float.self, forKey: .fullRopeTheta)
        fullPartialRotaryFactor = try c.decodeIfPresent(Float.self, forKey: .fullPartialRotaryFactor)
        vNorm = try c.decodeIfPresent(Bool.self, forKey: .vNorm) ?? false
        layerScalar = try c.decodeIfPresent(Bool.self, forKey: .layerScalar) ?? false
        fourNormBlock = try c.decodeIfPresent(Bool.self, forKey: .fourNormBlock) ?? false
        useEncoderBOSLatent = try c.decodeIfPresent(Bool.self, forKey: .useEncoderBOSLatent) ?? false
        levelSpecs = try c.decodeIfPresent([PHOTONLevelSpec].self, forKey: .levelSpecs)
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encodeIfPresent(donorArchitecture, forKey: .donorArchitecture)
        try c.encodeIfPresent(numGlobalKeyValueHeads, forKey: .numGlobalKeyValueHeads)
        try c.encodeIfPresent(globalHeadDim, forKey: .globalHeadDim)
        if attentionKEqV { try c.encode(true, forKey: .attentionKEqV) }
        try c.encodeIfPresent(slidingWindow, forKey: .slidingWindow)
        try c.encodeIfPresent(hiddenActivation, forKey: .hiddenActivation)
        try c.encodeIfPresent(finalLogitSoftcapping, forKey: .finalLogitSoftcapping)
        try c.encodeIfPresent(fullRopeTheta, forKey: .fullRopeTheta)
        try c.encodeIfPresent(fullPartialRotaryFactor, forKey: .fullPartialRotaryFactor)
        if vNorm { try c.encode(true, forKey: .vNorm) }
        if layerScalar { try c.encode(true, forKey: .layerScalar) }
        if fourNormBlock { try c.encode(true, forKey: .fourNormBlock) }
        if useEncoderBOSLatent { try c.encode(true, forKey: .useEncoderBOSLatent) }
        try c.encodeIfPresent(levelSpecs, forKey: .levelSpecs)
    }

    public var isGemma4Donor: Bool {
        donorArchitecture == "gemma4_unified_text" || fourNormBlock
    }

    public var useGeluTanhActivation: Bool {
        hiddenActivation == "gelu_pytorch_tanh"
    }

    public func encoderLayerTypes(at levelIndex: Int, defaultCount: Int) -> [String] {
        guard let levelSpecs, levelIndex >= 0, levelIndex < levelSpecs.count else {
            return Array(repeating: "full_attention", count: defaultCount)
        }
        let types = levelSpecs[levelIndex].encoderLayerTypes
        return types.isEmpty ? Array(repeating: "full_attention", count: defaultCount) : types
    }

    public func decoderLayerTypes(at levelIndex: Int, defaultCount: Int) -> [String] {
        guard let levelSpecs, levelIndex >= 0, levelIndex < levelSpecs.count else {
            return Array(repeating: "full_attention", count: defaultCount)
        }
        let types = levelSpecs[levelIndex].decoderLayerTypes
        return types.isEmpty ? Array(repeating: "full_attention", count: defaultCount) : types
    }

    public func validate(levels: Int, modelType: String) throws(BasaltError) {
        if let globalHeadDim, globalHeadDim <= 0 || !globalHeadDim.isMultiple(of: 2) {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "photon global_head_dim (\(globalHeadDim)) must be positive and even"
            )
        }
        if let slidingWindow, slidingWindow <= 0 {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "photon sliding_window (\(slidingWindow)) must be positive"
            )
        }
        if let levelSpecs, levelSpecs.count != levels {
            throw .modelConfigurationInvalid(
                path: modelType,
                reason: "photon level_specs count (\(levelSpecs.count)) must match levels (\(levels))"
            )
        }
    }
}
