import BasaltCore
import Foundation
import MLX
import MLXNN

public struct Ideogram46Configuration: Codable, Sendable, Equatable {
    public static let modelType = "ideogram_4_6"
    public static let supportedModelTypes: [String] = [
        "ideogram_4_6",
        "ideogram-4.6",
        "ideogram_4_6_dev",
        "ideogram46",
        "ideogram46pipeline",
        "ideogram46transformer2dmodel",
    ]

    public var modelType: String
    public var vocabSize: Int
    public var hiddenSize: Int
    public var numHiddenLayers: Int
    public var numSingleLayers: Int
    public var numAttentionHeads: Int
    public var intermediateSize: Int
    public var latentChannels: Int
    public var outChannels: Int
    public var patchSize: Int
    public var textEmbedDim: Int
    public var pooledProjectionDim: Int
    public var flowShift: Float
    public var guidanceEmbeds: Bool
    public var magicPromptLoraRank: Int

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case className = "_class_name"
        case vocabSize = "vocab_size"
        case hiddenSize = "hidden_size"
        case dim
        case numHiddenLayers = "num_hidden_layers"
        case numLayers = "num_layers"
        case numSingleLayers = "num_single_layers"
        case numAttentionHeads = "num_attention_heads"
        case numHeads = "num_heads"
        case attentionHeadDim = "attention_head_dim"
        case intermediateSize = "intermediate_size"
        case ffnHiddenSize = "ffn_hidden_size"
        case latentChannels = "latent_channels"
        case inChannels = "in_channels"
        case outChannels = "out_channels"
        case patchSize = "patch_size"
        case textEmbedDim = "text_embed_dim"
        case jointAttentionDim = "joint_attention_dim"
        case captionProjectionDim = "caption_projection_dim"
        case pooledProjectionDim = "pooled_projection_dim"
        case flowShift = "flow_shift"
        case guidanceEmbeds = "guidance_embeds"
        case magicPromptLoraRank = "magic_prompt_lora_rank"
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let cls = try c.decodeIfPresent(String.self, forKey: .className)
        self.modelType = try c.decodeIfPresent(String.self, forKey: .modelType) ?? cls ?? Self.modelType
        self.vocabSize = try c.decodeIfPresent(Int.self, forKey: .vocabSize) ?? 256
        let heads = try c.decodeIfPresent(Int.self, forKey: .numAttentionHeads)
            ?? c.decodeIfPresent(Int.self, forKey: .numHeads)
            ?? 4
        let headDim = try c.decodeIfPresent(Int.self, forKey: .attentionHeadDim)
        let derivedHidden = headDim.map { $0 * heads }
        self.hiddenSize = try c.decodeIfPresent(Int.self, forKey: .hiddenSize)
            ?? c.decodeIfPresent(Int.self, forKey: .dim)
            ?? derivedHidden
            ?? 64
        self.numHiddenLayers = try c.decodeIfPresent(Int.self, forKey: .numHiddenLayers)
            ?? c.decodeIfPresent(Int.self, forKey: .numLayers)
            ?? 2
        self.numSingleLayers = try c.decodeIfPresent(Int.self, forKey: .numSingleLayers) ?? 0
        self.numAttentionHeads = heads
        self.intermediateSize = try c.decodeIfPresent(Int.self, forKey: .intermediateSize)
            ?? c.decodeIfPresent(Int.self, forKey: .ffnHiddenSize)
            ?? (self.hiddenSize * 2)
        let inCh = try c.decodeIfPresent(Int.self, forKey: .latentChannels)
            ?? c.decodeIfPresent(Int.self, forKey: .inChannels)
            ?? 16
        self.latentChannels = inCh
        self.outChannels = try c.decodeIfPresent(Int.self, forKey: .outChannels) ?? inCh
        self.patchSize = try c.decodeIfPresent(Int.self, forKey: .patchSize) ?? 2
        self.textEmbedDim = try c.decodeIfPresent(Int.self, forKey: .textEmbedDim)
            ?? c.decodeIfPresent(Int.self, forKey: .jointAttentionDim)
            ?? c.decodeIfPresent(Int.self, forKey: .captionProjectionDim)
            ?? self.hiddenSize
        self.pooledProjectionDim = try c.decodeIfPresent(Int.self, forKey: .pooledProjectionDim) ?? self.hiddenSize
        self.flowShift = try c.decodeIfPresent(Float.self, forKey: .flowShift) ?? 3.0
        self.guidanceEmbeds = try c.decodeIfPresent(Bool.self, forKey: .guidanceEmbeds) ?? true
        self.magicPromptLoraRank = try c.decodeIfPresent(Int.self, forKey: .magicPromptLoraRank) ?? 16
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(modelType, forKey: .modelType)
        try c.encode(vocabSize, forKey: .vocabSize)
        try c.encode(hiddenSize, forKey: .hiddenSize)
        try c.encode(numHiddenLayers, forKey: .numHiddenLayers)
        try c.encode(numSingleLayers, forKey: .numSingleLayers)
        try c.encode(numAttentionHeads, forKey: .numAttentionHeads)
        try c.encode(intermediateSize, forKey: .intermediateSize)
        try c.encode(latentChannels, forKey: .latentChannels)
        try c.encode(outChannels, forKey: .outChannels)
        try c.encode(patchSize, forKey: .patchSize)
        try c.encode(textEmbedDim, forKey: .textEmbedDim)
        try c.encode(pooledProjectionDim, forKey: .pooledProjectionDim)
        try c.encode(flowShift, forKey: .flowShift)
        try c.encode(guidanceEmbeds, forKey: .guidanceEmbeds)
        try c.encode(magicPromptLoraRank, forKey: .magicPromptLoraRank)
    }

    public var totalBlocks: Int { max(1, numHiddenLayers + numSingleLayers) }

    public func validated() -> Ideogram46Configuration {
        var copy = self
        copy.vocabSize = max(16, vocabSize)
        copy.numAttentionHeads = max(1, numAttentionHeads)
        let minHead = max(4, (max(16, hiddenSize) / copy.numAttentionHeads / 4) * 4)
        copy.hiddenSize = copy.numAttentionHeads * max(4, minHead)
        copy.numHiddenLayers = max(1, numHiddenLayers)
        copy.numSingleLayers = max(0, numSingleLayers)
        copy.intermediateSize = max(16, intermediateSize)
        copy.latentChannels = max(4, latentChannels)
        copy.outChannels = max(4, outChannels)
        copy.patchSize = max(1, patchSize)
        copy.textEmbedDim = max(8, textEmbedDim)
        copy.pooledProjectionDim = max(8, pooledProjectionDim)
        return copy
    }

    public static let tinyConfigJSON: String = """
        {"model_type":"ideogram_4_6","vocab_size":256,"hidden_size":64,"num_hidden_layers":2,"num_single_layers":0,"num_attention_heads":4,"intermediate_size":128,"latent_channels":8,"out_channels":8,"patch_size":2,"text_embed_dim":64,"pooled_projection_dim":64,"flow_shift":3.0,"guidance_embeds":true,"magic_prompt_lora_rank":8}
        """
}
