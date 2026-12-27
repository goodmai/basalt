extension GlimmerRooflineModel.Architecture {
    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        try self.init(
            numLayers: c.decode(Int.self, forKey: .numLayers),
            hiddenSize: c.decode(Int.self, forKey: .hiddenSize),
            intermediateSize: c.decode(Int.self, forKey: .intermediateSize),
            vocabSize: c.decode(Int.self, forKey: .vocabSize),
            tiedEmbeddings: c.decode(Bool.self, forKey: .tiedEmbeddings),
            attention: c.decode(GlimmerRooflineModel.AttentionShape.self, forKey: .attention)
        )
    }
}

extension GlimmerRooflineModel.AttentionShape {
    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        try self.init(
            attentionHeads: c.decode(Int.self, forKey: .attentionHeads),
            kvHeads: c.decode(Int.self, forKey: .kvHeads),
            headDim: c.decode(Int.self, forKey: .headDim),
            slidingAttentionLayers: c.decode(Int.self, forKey: .slidingAttentionLayers),
            slidingWindow: c.decode(Int.self, forKey: .slidingWindow)
        )
    }
}
