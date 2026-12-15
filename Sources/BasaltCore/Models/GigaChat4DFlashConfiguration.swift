import Foundation

public struct GigaChat4QuantizationConfig: Codable, Sendable, Equatable {
    public var bits: Int = 4
    public var groupSize: Int = 64
    public var mode: String = "affine"
    public var weightBlockSize: [Int]? = nil

    enum CodingKeys: String, CodingKey {
        case bits
        case groupSize = "group_size"
        case mode
        case quantMethod = "quant_method"
        case weightBlockSize = "weight_block_size"
    }

    public init(bits: Int = 4, groupSize: Int = 64, mode: String = "affine", weightBlockSize: [Int]? = nil) {
        self.bits = bits
        self.groupSize = groupSize
        self.mode = mode
        self.weightBlockSize = weightBlockSize
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let rawMode = try c.decodeIfPresent(String.self, forKey: .mode)
            ?? c.decodeIfPresent(String.self, forKey: .quantMethod)
            ?? "affine"
        mode = rawMode == "mlx" ? "affine" : rawMode.lowercased()
        let defaultBits = (mode == "fp8" || mode == "mxfp8") ? 8 : 4
        bits = try c.decodeIfPresent(Int.self, forKey: .bits) ?? defaultBits
        groupSize = try c.decodeIfPresent(Int.self, forKey: .groupSize) ?? 64
        weightBlockSize = try c.decodeIfPresent([Int].self, forKey: .weightBlockSize)
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(bits, forKey: .bits)
        try c.encode(groupSize, forKey: .groupSize)
        try c.encode(mode, forKey: .mode)
        try c.encodeIfPresent(weightBlockSize, forKey: .weightBlockSize)
    }

    public var resolvedBlockSize: (Int, Int) {
        guard let weightBlockSize, weightBlockSize.count >= 2 else { return (128, 128) }
        return (max(1, weightBlockSize[0]), max(1, weightBlockSize[1]))
    }

    public var hasValidBlockSize: Bool {
        guard let weightBlockSize else { return true }
        return weightBlockSize.count >= 2 && weightBlockSize[0] > 0 && weightBlockSize[1] > 0
    }

    public var bytesPerWeight: Double {
        let overhead = mode == "affine" ? 32.0 / Double(max(1, groupSize)) : 8.0 / Double(max(1, groupSize))
        return (Double(bits) + overhead) / 8.0
    }
}

public struct GigaChat4DFlashConfig: Codable, Sendable, Equatable {
    public var numDraftLayers: Int = 5
    public var blockSize: Int = 16
    public var targetLayerIds: [Int] = []
    public var hiddenSize: Int? = nil
    public var intermediateSize: Int? = nil
    public var numAttentionHeads: Int? = nil
    public var numKeyValueHeads: Int? = nil
    public var vocabSize: Int? = nil
    public var rmsNormEps: Float? = nil
    public var ropeTheta: Float? = nil
    public var maskTokenId: Int = 0
    public var convKernelSize: Int? = nil
    public var convGroupSize: Int? = nil
    public var selectorRank: Int? = nil
    public var selectorTopK: Int? = nil
    public var finalLogitSoftcapping: Float? = nil
    public var shiftLabel: Bool = true

    enum CodingKeys: String, CodingKey {
        case numDraftLayers = "num_draft_layers"
        case numHiddenLayers = "num_hidden_layers"
        case numLayers = "num_layers"
        case blockSize = "block_size"
        case targetLayerIds = "target_layer_ids"
        case hiddenSize = "hidden_size"
        case intermediateSize = "intermediate_size"
        case numAttentionHeads = "num_attention_heads"
        case numHeads = "num_heads"
        case numKeyValueHeads = "num_key_value_heads"
        case vocabSize = "vocab_size"
        case rmsNormEps = "rms_norm_eps"
        case ropeTheta = "rope_theta"
        case maskTokenId = "mask_token_id"
        case convKernelSize = "conv_kernel_size"
        case convGroupSize = "conv_group_size"
        case selectorRank = "selector_rank"
        case selectorTopK = "selector_top_k"
        case finalLogitSoftcapping = "final_logit_softcapping"
        case shiftLabel = "shift_label"
    }

    public init(_ configure: (inout Self) -> Void = { _ in }) {
        configure(&self)
    }

    public init(
        blockSize: Int,
        numLayers: Int = 5,
        numHeads: Int? = nil,
        hiddenSize: Int? = nil,
        intermediateSize: Int? = nil,
        maskTokenId: Int = 0
    ) {
        self.blockSize = blockSize
        self.numDraftLayers = numLayers
        self.numAttentionHeads = numHeads
        self.hiddenSize = hiddenSize
        self.intermediateSize = intermediateSize
        self.maskTokenId = maskTokenId
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        numDraftLayers = try c.decodeIfPresent(Int.self, forKey: .numDraftLayers)
            ?? c.decodeIfPresent(Int.self, forKey: .numHiddenLayers)
            ?? c.decodeIfPresent(Int.self, forKey: .numLayers) ?? 5
        blockSize = try c.decodeIfPresent(Int.self, forKey: .blockSize) ?? 16
        targetLayerIds = try c.decodeIfPresent([Int].self, forKey: .targetLayerIds) ?? []
        hiddenSize = try c.decodeIfPresent(Int.self, forKey: .hiddenSize)
        intermediateSize = try c.decodeIfPresent(Int.self, forKey: .intermediateSize)
        numAttentionHeads = try c.decodeIfPresent(Int.self, forKey: .numAttentionHeads)
            ?? c.decodeIfPresent(Int.self, forKey: .numHeads)
        numKeyValueHeads = try c.decodeIfPresent(Int.self, forKey: .numKeyValueHeads)
        vocabSize = try c.decodeIfPresent(Int.self, forKey: .vocabSize)
        rmsNormEps = try c.decodeIfPresent(Float.self, forKey: .rmsNormEps)
        ropeTheta = try c.decodeIfPresent(Float.self, forKey: .ropeTheta)
        maskTokenId = try c.decodeIfPresent(Int.self, forKey: .maskTokenId) ?? 0
        convKernelSize = try c.decodeIfPresent(Int.self, forKey: .convKernelSize)
        convGroupSize = try c.decodeIfPresent(Int.self, forKey: .convGroupSize)
        selectorRank = try c.decodeIfPresent(Int.self, forKey: .selectorRank)
        selectorTopK = try c.decodeIfPresent(Int.self, forKey: .selectorTopK)
        finalLogitSoftcapping = try c.decodeIfPresent(Float.self, forKey: .finalLogitSoftcapping)
        shiftLabel = try c.decodeIfPresent(Bool.self, forKey: .shiftLabel) ?? true
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(numDraftLayers, forKey: .numDraftLayers)
        try c.encode(blockSize, forKey: .blockSize)
        try c.encode(targetLayerIds, forKey: .targetLayerIds)
        try c.encodeIfPresent(hiddenSize, forKey: .hiddenSize)
        try c.encodeIfPresent(intermediateSize, forKey: .intermediateSize)
        try c.encodeIfPresent(numAttentionHeads, forKey: .numAttentionHeads)
        try c.encodeIfPresent(numKeyValueHeads, forKey: .numKeyValueHeads)
        try c.encodeIfPresent(vocabSize, forKey: .vocabSize)
        try c.encodeIfPresent(rmsNormEps, forKey: .rmsNormEps)
        try c.encodeIfPresent(ropeTheta, forKey: .ropeTheta)
        try c.encode(maskTokenId, forKey: .maskTokenId)
        try c.encodeIfPresent(convKernelSize, forKey: .convKernelSize)
        try c.encodeIfPresent(convGroupSize, forKey: .convGroupSize)
        try c.encodeIfPresent(selectorRank, forKey: .selectorRank)
        try c.encodeIfPresent(selectorTopK, forKey: .selectorTopK)
        try c.encodeIfPresent(finalLogitSoftcapping, forKey: .finalLogitSoftcapping)
        try c.encode(shiftLabel, forKey: .shiftLabel)
    }

    public var numLayers: Int {
        get { numDraftLayers }
        set { numDraftLayers = newValue }
    }

    public var numHeads: Int? {
        get { numAttentionHeads }
        set { numAttentionHeads = newValue }
    }

    public var hasValidDimensions: Bool {
        if let hiddenSize, hiddenSize <= 0 { return false }
        if let numAttentionHeads, numAttentionHeads <= 0 { return false }
        if let numKeyValueHeads, numKeyValueHeads <= 0 { return false }
        if let intermediateSize, intermediateSize <= 0 { return false }
        if let rmsNormEps, !(rmsNormEps.isFinite && rmsNormEps > 0) { return false }
        if let ropeTheta, !(ropeTheta.isFinite && ropeTheta > 0) { return false }
        return true
    }
}

public struct ResolvedGigaChat4DFlashSpec: Sendable, Equatable {
    public let blockSize: Int
    public let numLayers: Int
    public let numHeads: Int
    public let numKVHeads: Int
    public let hiddenSize: Int
    public let targetHiddenSize: Int
    public let intermediateSize: Int
    public let vocabSize: Int
    public let rmsNormEps: Float
    public let ropeTheta: Float
    public let maskTokenId: Int
    public let targetLayerIds: [Int]

    public var headDim: Int { max(1, hiddenSize / max(1, numHeads)) }
    public var featureCount: Int { max(1, targetLayerIds.count) }
    public var contextInputDim: Int { targetHiddenSize * featureCount }
}

extension GigaChat4DFlashConfig {
    public func resolved(against base: GigaChat4Configuration) -> ResolvedGigaChat4DFlashSpec {
        let resolvedHidden = max(1, hiddenSize ?? base.hiddenSize)
        let resolvedHeads = Self.resolveHeads(requested: numAttentionHeads ?? base.numAttentionHeads, hidden: resolvedHidden)
        let rawKV = max(1, min(resolvedHeads, numKeyValueHeads ?? resolvedHeads))
        let resolvedKV = resolvedHeads.isMultiple(of: rawKV) ? rawKV : resolvedHeads
        return ResolvedGigaChat4DFlashSpec(
            blockSize: max(1, blockSize),
            numLayers: max(0, numDraftLayers),
            numHeads: resolvedHeads,
            numKVHeads: resolvedKV,
            hiddenSize: resolvedHidden,
            targetHiddenSize: base.hiddenSize,
            intermediateSize: max(1, intermediateSize ?? (resolvedHidden * 2)),
            vocabSize: max(1, vocabSize ?? base.vocabSize),
            rmsNormEps: rmsNormEps ?? base.rmsNormEps,
            ropeTheta: ropeTheta ?? base.ropeTheta,
            maskTokenId: maskTokenId,
            targetLayerIds: targetLayerIds
        )
    }

    private static func resolveHeads(requested: Int, hidden: Int) -> Int {
        let clamped = max(1, requested)
        guard hidden >= 2 else { return 1 }
        let half = hidden / 2
        let capped = min(clamped, half)
        return half.isMultiple(of: capped) ? capped : greatestDivisor(half, capped)
    }

    private static func greatestDivisor(_ a: Int, _ b: Int) -> Int {
        var x = max(1, a)
        var y = max(1, b)
        while y != 0 {
            let r = x % y
            x = y
            y = r
        }
        return max(1, x)
    }
}
