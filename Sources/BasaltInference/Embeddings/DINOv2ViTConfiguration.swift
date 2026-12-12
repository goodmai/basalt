import Foundation
import MLX
import BasaltCore

public struct VisionTokenFeatures {
    public let lastHiddenState: MLXArray
    public let clsToken: MLXArray
    public let registerTokens: MLXArray?
    public let patchTokens: MLXArray
    public let patchGrid: MLXArray
    public let poolerOutput: MLXArray
}

public struct ExtractedVisionFeatures: Sendable, Equatable {
    public let clsVector: [Float]
    public let registerVectors: [[Float]]
    public let patchVectors: [[Float]]
    public let gridHeight: Int
    public let gridWidth: Int

    public init(
        clsVector: [Float],
        registerVectors: [[Float]],
        patchVectors: [[Float]],
        gridHeight: Int,
        gridWidth: Int
    ) {
        self.clsVector = clsVector
        self.registerVectors = registerVectors
        self.patchVectors = patchVectors
        self.gridHeight = gridHeight
        self.gridWidth = gridWidth
    }
}

public struct DINOv2ViTConfiguration: Decodable, Sendable, Equatable {
    public static let supportedModelTypes: [String] = ["dinov2", "dinov2_with_registers"]

    public let modelType: String
    public let hiddenSize: Int
    public let numHiddenLayers: Int
    public let numAttentionHeads: Int
    public let mlpRatio: Int
    public let intermediateSize: Int?
    public let hiddenAct: String
    public let layerNormEps: Float
    public let layerScaleValue: Float
    public let imageSize: Int
    public let patchSize: Int
    public let numChannels: Int
    public let qkvBias: Bool
    public let useSwiGLUFFN: Bool
    public let numRegisterTokens: Int

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case hiddenSize = "hidden_size"
        case numHiddenLayers = "num_hidden_layers"
        case numAttentionHeads = "num_attention_heads"
        case mlpRatio = "mlp_ratio"
        case intermediateSize = "intermediate_size"
        case hiddenAct = "hidden_act"
        case layerNormEps = "layer_norm_eps"
        case layerScaleValue = "layerscale_value"
        case imageSize = "image_size"
        case patchSize = "patch_size"
        case numChannels = "num_channels"
        case qkvBias = "qkv_bias"
        case useSwiGLUFFN = "use_swiglu_ffn"
        case numRegisterTokens = "num_register_tokens"
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let decodedType = try c.decodeIfPresent(String.self, forKey: .modelType) ?? "dinov2"
        modelType = decodedType
        hiddenSize = try c.decodeIfPresent(Int.self, forKey: .hiddenSize) ?? 768
        numHiddenLayers = try c.decodeIfPresent(Int.self, forKey: .numHiddenLayers) ?? 12
        numAttentionHeads = try c.decodeIfPresent(Int.self, forKey: .numAttentionHeads) ?? 12
        mlpRatio = try c.decodeIfPresent(Int.self, forKey: .mlpRatio) ?? 4
        intermediateSize = try c.decodeIfPresent(Int.self, forKey: .intermediateSize)
        hiddenAct = try c.decodeIfPresent(String.self, forKey: .hiddenAct) ?? "gelu"
        layerNormEps = try c.decodeIfPresent(Float.self, forKey: .layerNormEps) ?? 1e-6
        layerScaleValue = try c.decodeIfPresent(Float.self, forKey: .layerScaleValue) ?? 1.0
        imageSize = try VisionIntOrPair.decode(from: c, forKey: .imageSize, defaultValue: 518)
        patchSize = try VisionIntOrPair.decode(from: c, forKey: .patchSize, defaultValue: 14)
        numChannels = try c.decodeIfPresent(Int.self, forKey: .numChannels) ?? 3
        qkvBias = try c.decodeIfPresent(Bool.self, forKey: .qkvBias) ?? true
        useSwiGLUFFN = try c.decodeIfPresent(Bool.self, forKey: .useSwiGLUFFN) ?? false
        let defaultRegisters = decodedType == "dinov2_with_registers" ? 4 : 0
        numRegisterTokens = try c.decodeIfPresent(Int.self, forKey: .numRegisterTokens) ?? defaultRegisters
    }

    public var baseGridSide: Int {
        max(1, imageSize / max(1, patchSize))
    }

    public var baseNumPatches: Int {
        baseGridSide * baseGridSide
    }

    public var mlpHiddenSize: Int {
        if let intermediateSize {
            return intermediateSize
        }
        let expanded = hiddenSize * mlpRatio
        if useSwiGLUFFN {
            return ((Int(Double(expanded) * 2.0 / 3.0) + 7) / 8) * 8
        }
        return expanded
    }

    var activation: VisionActivation {
        (try? VisionActivation.parse(hiddenAct, path: "", field: "hidden_act")) ?? .gelu
    }

    public static func decode(from data: Data, path: String) throws(BasaltError) -> DINOv2ViTConfiguration {
        let config: DINOv2ViTConfiguration
        do {
            config = try JSONDecoder.json5().decode(DINOv2ViTConfiguration.self, from: data)
        } catch {
            throw .modelConfigurationInvalid(path: path, reason: "invalid DINOv2 config.json: \(error.localizedDescription)")
        }
        try config.validate(path: path)
        return config
    }

    public func validate(path: String) throws(BasaltError) {
        guard hiddenSize > 0, numHiddenLayers > 0, numAttentionHeads > 0, mlpRatio > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "DINOv2 hidden_size, num_hidden_layers, num_attention_heads and mlp_ratio must be positive")
        }
        if let intermediateSize, intermediateSize <= 0 {
            throw .modelConfigurationInvalid(path: path, reason: "DINOv2 intermediate_size must be positive")
        }
        guard numChannels == 3 else {
            throw .modelConfigurationInvalid(path: path, reason: "DINOv2 num_channels must be 3, got \(numChannels)")
        }
        guard imageSize > 0, patchSize > 0, imageSize % patchSize == 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "DINOv2 image_size (\(imageSize)) must be a positive multiple of patch_size (\(patchSize))")
        }
        guard numRegisterTokens >= 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "DINOv2 num_register_tokens cannot be negative")
        }
        guard layerNormEps.isFinite, layerNormEps > 0, layerScaleValue.isFinite, layerScaleValue > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "DINOv2 layer_norm_eps and layerscale_value must be positive and finite")
        }
        guard hiddenSize % numAttentionHeads == 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "DINOv2 hidden_size (\(hiddenSize)) must be divisible by num_attention_heads (\(numAttentionHeads))")
        }
        _ = try VisionActivation.parse(hiddenAct, path: path, field: "hidden_act")
    }
}
