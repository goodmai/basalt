import Foundation

public enum HNetModality: String, Codable, Sendable, Equatable, Hashable, CaseIterable {
    case text1D = "text_1d"
    case image2D = "image_2d"
    case video3D = "video_3d"

    public init(from decoder: any Decoder) throws {
        let container = try decoder.singleValueContainer()
        let raw = try container.decode(String.self)
        switch raw.lowercased() {
        case "1d", "text", "text1d", "text_1d":
            self = .text1D
        case "2d", "image", "image2d", "image_2d":
            self = .image2D
        case "3d", "video", "video3d", "video_3d":
            self = .video3D
        default:
            throw DecodingError.dataCorruptedError(
                in: container,
                debugDescription: "Unsupported H-Net modality '\(raw)'"
            )
        }
    }
}

public struct HNetLayerSpec: Sendable, Codable, Equatable, Hashable {
    public let isSSM: Bool
    public let count: Int

    public init(isSSM: Bool, count: Int) {
        self.isSSM = isSSM
        self.count = count
    }

    public static func parse(_ token: String) throws(BasaltError) -> [HNetLayerSpec] {
        let trimmed = token.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            throw BasaltError.modelConfigurationInvalid(
                path: "arch_layout",
                reason: "H-Net arch_layout token must not be empty"
            )
        }
        var remaining = HNetConfiguration.maxExpandedLayers
        var specs: [HNetLayerSpec] = []
        let chars = Array(trimmed)
        var idx = 0
        while idx < chars.count {
            let kind = chars[idx]
            let isSSM: Bool
            switch kind {
            case "m", "M", "s", "S":
                isSSM = true
            case "t", "T":
                isSSM = false
            default:
                throw BasaltError.modelConfigurationInvalid(
                    path: "arch_layout",
                    reason: "Unsupported H-Net layer kind '\(kind)' in '\(trimmed)'"
                )
            }
            idx += 1
            var digits = ""
            while idx < chars.count, chars[idx].isNumber {
                digits.append(chars[idx])
                idx += 1
            }
            let count = digits.isEmpty ? 1 : (Int(digits) ?? 0)
            guard count > 0, count <= remaining else {
                throw BasaltError.modelConfigurationInvalid(
                    path: "arch_layout",
                    reason: "Invalid layer count in H-Net arch_layout token '\(trimmed)'"
                )
            }
            remaining -= count
            specs.append(HNetLayerSpec(isSSM: isSSM, count: count))
        }
        return specs
    }
}

public struct HNetConfiguration: Codable, Sendable, Equatable {
    public static let modelType = "hnet"
    public static let supportedModelTypes = ["hnet", "cartesia_hnet"]
    public static let defaultProtectedWeightSubstrings = [
        "routing_module",
        "residual_proj",
        "in_proj_ba",
        "dt_proj",
    ]

    public var modelType: String
    public var stages: Int
    public var dModel: [Int]
    public var dIntermediate: [Int]
    public var archLayout: [String]
    public var numHeads: [Int]
    public var numKVHeads: [Int]
    public var targetRatios: [Double]
    public var vocabSize: Int
    public var isByteLevel: Bool
    public var rmsNormEps: Float
    public var ropeTheta: Float
    public var modality: HNetModality
    public var ratioLossWeight: Double
    public var protectedWeightSubstrings: [String]
    public var tieWordEmbeddings: Bool
    public var dConv: Int

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case stages
        case dModel = "d_model"
        case dIntermediate = "d_intermediate"
        case archLayout = "arch_layout"
        case numHeads = "num_heads"
        case numKVHeads = "num_key_value_heads"
        case numKVHeadsShort = "num_kv_heads"
        case targetRatios = "target_ratios"
        case vocabSize = "vocab_size"
        case isByteLevel = "is_byte_level"
        case rmsNormEps = "rms_norm_eps"
        case ropeTheta = "rope_theta"
        case modality
        case ratioLossWeight = "ratio_loss_weight"
        case protectedWeightSubstrings = "protected_weight_substrings"
        case tieWordEmbeddings = "tie_word_embeddings"
        case tieEmbeddings = "tie_embeddings"
        case attentionConfig = "attn_cfg"
        case ssmConfig = "ssm_cfg"
        case dConv = "d_conv"
    }

    public init(
        stages: Int = 1,
        dModel: [Int]? = nil,
        dIntermediate: [Int]? = nil,
        archLayout: [String]? = nil,
        vocabSize: Int = 256,
        modality: HNetModality = .text1D
    ) {
        let clampedStages = Swift.max(1, Swift.min(2, stages))
        let resolvedDModel = dModel ?? (clampedStages == 1 ? [512, 1024] : [512, 1024, 1536])
        let resolvedIntermediate = dIntermediate ?? resolvedDModel.map { $0 > 0 && $0 <= Int.max / 2 ? $0 * 2 : 0 }
        let resolvedLayout = archLayout ?? (clampedStages == 1 ? ["m4", "T12", "m4"] : ["m4", "m4", "T12", "m4", "m4"])
        let resolvedHeads = resolvedDModel.map { Swift.max(1, $0 / 64) }
        self.modelType = Self.modelType
        self.stages = stages
        self.dModel = resolvedDModel
        self.dIntermediate = resolvedIntermediate
        self.archLayout = resolvedLayout
        self.numHeads = resolvedHeads
        self.numKVHeads = resolvedHeads
        self.targetRatios = clampedStages == 1 ? [4.0] : [4.0, 2.0]
        self.vocabSize = vocabSize
        self.isByteLevel = true
        self.rmsNormEps = 1e-5
        self.ropeTheta = 10_000.0
        self.modality = modality
        self.ratioLossWeight = 0.03
        self.protectedWeightSubstrings = Self.defaultProtectedWeightSubstrings
        self.tieWordEmbeddings = false
        self.dConv = 4
    }

    public func encoderLayout(at stage: Int) -> [HNetLayerSpec] {
        guard stage >= 0, stage < stages, stage < archLayout.count else { return [] }
        return (try? HNetLayerSpec.parse(archLayout[stage])) ?? []
    }

    public func decoderLayout(at stage: Int) -> [HNetLayerSpec] {
        guard (1...2).contains(stages), stage >= 0, stage < stages else { return [] }
        let index = archLayout.count == 2 * stages + 1 ? (2 * stages - stage) : stage
        guard index >= 0, index < archLayout.count else { return [] }
        return (try? HNetLayerSpec.parse(archLayout[index])) ?? []
    }

    public func trunkLayout() -> [HNetLayerSpec] {
        guard stages >= 0, stages < archLayout.count else { return [] }
        return (try? HNetLayerSpec.parse(archLayout[stages])) ?? []
    }
}

private enum HNetArchLayoutNode: Decodable {
    case token(String)
    case nested([HNetArchLayoutNode])

    init(from decoder: any Decoder) throws {
        if let single = try? decoder.singleValueContainer(),
           let str = try? single.decode(String.self)
        {
            self = .token(str)
            return
        }
        var unkeyed = try decoder.unkeyedContainer()
        var children: [HNetArchLayoutNode] = []
        while !unkeyed.isAtEnd {
            children.append(try unkeyed.decode(HNetArchLayoutNode.self))
        }
        self = .nested(children)
    }

    func flattened() -> [String] {
        switch self {
        case .token(let token):
            return [token]
        case .nested(let nodes):
            return nodes.flatMap { $0.flattened() }
        }
    }
}

extension HNetConfiguration {
    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let decodedDModel = try c.decodeIfPresent([Int].self, forKey: .dModel)
        let inferredStages = decodedDModel.map { Swift.max(1, $0.count - 1) } ?? 1
        let decodedStages = try c.decodeIfPresent(Int.self, forKey: .stages) ?? inferredStages
        let decodedIntermediate = try c.decodeIfPresent([Int].self, forKey: .dIntermediate)
        let decodedLayout = try Self.decodeArchLayout(from: c)
        let decodedVocab = try c.decodeIfPresent(Int.self, forKey: .vocabSize) ?? 256
        let decodedModality = try c.decodeIfPresent(HNetModality.self, forKey: .modality) ?? .text1D
        self.init(
            stages: decodedStages,
            dModel: decodedDModel,
            dIntermediate: decodedIntermediate,
            archLayout: decodedLayout,
            vocabSize: decodedVocab,
            modality: decodedModality
        )
        self.modelType = try c.decodeIfPresent(String.self, forKey: .modelType) ?? Self.modelType
        let attention = try Self.section(.attentionConfig, from: c)
        let ssm = try Self.section(.ssmConfig, from: c)
        if let heads = try c.decodeIfPresent([Int].self, forKey: .numHeads)
            ?? attention?.decodeIfPresent([Int].self, forKey: .numHeads)
        {
            self.numHeads = heads
            self.numKVHeads = heads
        }
        if let kvHeads = try c.decodeIfPresent([Int].self, forKey: .numKVHeads)
            ?? c.decodeIfPresent([Int].self, forKey: .numKVHeadsShort)
            ?? attention?.decodeIfPresent([Int].self, forKey: .numKVHeads)
            ?? attention?.decodeIfPresent([Int].self, forKey: .numKVHeadsShort)
        {
            self.numKVHeads = kvHeads
        }
        if let ratios = try c.decodeIfPresent([Double].self, forKey: .targetRatios) {
            self.targetRatios = ratios
        }
        self.isByteLevel = try c.decodeIfPresent(Bool.self, forKey: .isByteLevel) ?? true
        self.rmsNormEps = try c.decodeIfPresent(Float.self, forKey: .rmsNormEps) ?? 1e-5
        self.ropeTheta = try c.decodeIfPresent(Float.self, forKey: .ropeTheta) ?? 10_000.0
        self.ratioLossWeight = try c.decodeIfPresent(Double.self, forKey: .ratioLossWeight) ?? 0.03
        self.protectedWeightSubstrings = try c.decodeIfPresent([String].self, forKey: .protectedWeightSubstrings)
            ?? Self.defaultProtectedWeightSubstrings
        self.tieWordEmbeddings = try c.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings)
            ?? c.decodeIfPresent(Bool.self, forKey: .tieEmbeddings) ?? false
        self.dConv = try c.decodeIfPresent(Int.self, forKey: .dConv)
            ?? ssm?.decodeIfPresent(Int.self, forKey: .dConv) ?? 4
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(modelType, forKey: .modelType)
        try c.encode(stages, forKey: .stages)
        try c.encode(dModel, forKey: .dModel)
        try c.encode(dIntermediate, forKey: .dIntermediate)
        try c.encode(archLayout, forKey: .archLayout)
        try c.encode(numHeads, forKey: .numHeads)
        try c.encode(numKVHeads, forKey: .numKVHeads)
        try c.encode(targetRatios, forKey: .targetRatios)
        try c.encode(vocabSize, forKey: .vocabSize)
        try c.encode(isByteLevel, forKey: .isByteLevel)
        try c.encode(rmsNormEps, forKey: .rmsNormEps)
        try c.encode(ropeTheta, forKey: .ropeTheta)
        try c.encode(modality, forKey: .modality)
        try c.encode(ratioLossWeight, forKey: .ratioLossWeight)
        try c.encode(protectedWeightSubstrings, forKey: .protectedWeightSubstrings)
        try c.encode(tieWordEmbeddings, forKey: .tieWordEmbeddings)
        try c.encode(dConv, forKey: .dConv)
    }

    private static func section(
        _ key: CodingKeys,
        from container: KeyedDecodingContainer<CodingKeys>
    ) throws -> KeyedDecodingContainer<CodingKeys>? {
        guard container.contains(key), try !container.decodeNil(forKey: key) else { return nil }
        return try container.nestedContainer(keyedBy: CodingKeys.self, forKey: key)
    }

    private static func decodeArchLayout(from container: KeyedDecodingContainer<CodingKeys>) throws -> [String]? {
        if let flat = try? container.decodeIfPresent([String].self, forKey: .archLayout) {
            return flat
        }
        if let nested = try container.decodeIfPresent(HNetArchLayoutNode.self, forKey: .archLayout) {
            return nested.flattened()
        }
        return nil
    }
}

extension HNetConfiguration {
    fileprivate static let maxExpandedLayers = 4096
    package static let maxLayerMatrixElements = 268_435_456

    public func validated() throws(BasaltError) -> HNetConfiguration {
        guard stages == 1 || stages == 2 else {
            throw invalid("stages must be 1 or 2, got \(stages)")
        }
        let expectedLen = stages + 1
        guard dModel.count == expectedLen else {
            throw invalid("d_model length \(dModel.count) must equal stages + 1 (\(expectedLen))")
        }
        guard dIntermediate.count == expectedLen else {
            throw invalid("d_intermediate length \(dIntermediate.count) must equal stages + 1 (\(expectedLen))")
        }
        guard numHeads.count == expectedLen, numKVHeads.count == expectedLen else {
            throw invalid("num_heads and num_key_value_heads must have length \(expectedLen)")
        }
        guard targetRatios.count == stages else {
            throw invalid("target_ratios length \(targetRatios.count) must equal stages (\(stages))")
        }
        try validateDimensions()
        try validateScalarsAndLayout()
        try validateAllocations()
        return self
    }

    private func validateDimensions() throws(BasaltError) {
        for idx in 0 ..< dModel.count {
            guard (1 ... HNetSpatialConfig.maxDModel).contains(dModel[idx]),
                  (0 ... Int(Int32.max)).contains(dIntermediate[idx]) else {
                throw invalid("d_model or d_intermediate at depth \(idx) is outside the supported range")
            }
            guard numHeads[idx] > 0, numKVHeads[idx] > 0 else {
                throw invalid("num_heads and num_key_value_heads at depth \(idx) must be positive")
            }
            guard numHeads[idx].isMultiple(of: numKVHeads[idx]) else {
                throw invalid("num_heads (\(numHeads[idx])) must be a multiple of num_kv_heads (\(numKVHeads[idx]))")
            }
            guard dModel[idx].isMultiple(of: numHeads[idx]) else {
                throw invalid("d_model (\(dModel[idx])) must be divisible by num_heads (\(numHeads[idx]))")
            }
            let headDim = dModel[idx] / numHeads[idx]
            guard headDim >= 2, headDim.isMultiple(of: 2) else {
                throw invalid("head_dim (\(headDim)) at depth \(idx) must be an even integer >= 2")
            }
        }
    }

    private func validateScalarsAndLayout() throws(BasaltError) {
        for ratio in targetRatios {
            guard HNetRoutingCore.isSupportedRatio(ratio) else {
                throw invalid("every target_ratio must exceed 1 and fit in Float, got \(ratio)")
            }
        }
        guard vocabSize > 0 else {
            throw invalid("vocab_size must be positive, got \(vocabSize)")
        }
        if isByteLevel, vocabSize < 256 {
            throw invalid("byte-level H-Net requires vocab_size >= 256, got \(vocabSize)")
        }
        guard rmsNormEps.isFinite, rmsNormEps > 0 else {
            throw invalid("rms_norm_eps must be finite and positive")
        }
        guard ropeTheta.isFinite, ropeTheta > 0 else {
            throw invalid("rope_theta must be finite and positive")
        }
        guard ratioLossWeight.isFinite, ratioLossWeight >= 0 else {
            throw invalid("ratio_loss_weight must be finite and non-negative")
        }
        guard (1 ... Int(Int32.max)).contains(dConv) else {
            throw invalid("d_conv must be a positive MLX dimension, got \(dConv)")
        }
        guard archLayout.count == stages + 1 || archLayout.count == 2 * stages + 1 else {
            throw invalid("arch_layout length \(archLayout.count) must be \(stages + 1) or \(2 * stages + 1)")
        }
    }

    private func validateAllocations() throws(BasaltError) {
        guard vocabSize <= Int(Int32.max) / dModel[0] else {
            throw invalid("vocab_size × d_model[0] exceeds the embedding element limit")
        }
        let compact = archLayout.count == stages + 1
        var remaining = Self.maxExpandedLayers
        for (index, token) in archLayout.enumerated() {
            let depth = index <= stages ? index : 2 * stages - index
            let copies = compact && depth < stages ? 2 : 1
            if dIntermediate[depth] == 0, token.contains(where: { $0.isLetter && $0 != "m" }) {
                throw invalid("zero d_intermediate at depth \(depth) requires only lowercase m blocks")
            }
            let width = dModel[depth]
            let maxColumns = Self.maxLayerMatrixElements / width
            guard width <= maxColumns else {
                throw invalid("square projection at depth \(depth) exceeds the layer matrix limit")
            }
            for spec in try HNetLayerSpec.parse(token) {
                guard spec.count <= remaining / copies else {
                    throw invalid("arch_layout expands beyond \(Self.maxExpandedLayers) layers")
                }
                remaining -= copies * spec.count
                if spec.isSSM {
                    guard width <= maxColumns / 2, dConv <= 1024, dConv <= maxColumns else {
                        throw invalid("SSM projection or d_conv at depth \(depth) exceeds the supported limit")
                    }
                } else if dIntermediate[depth] > maxColumns {
                    throw invalid("MLP projection at depth \(depth) exceeds the layer matrix limit")
                }
            }
        }
    }

    private func invalid(_ reason: String) -> BasaltError {
        BasaltError.modelConfigurationInvalid(path: "hnet_config", reason: reason)
    }
}

public struct HNetByteTokenizer: Sendable, Equatable {
    public let vocabSize: Int
    public let bosTokenID: Int32
    public let eosTokenID: Int32

    public init(vocabSize: Int = 256, bosTokenID: Int32 = 254, eosTokenID: Int32 = 255) {
        self.vocabSize = Swift.max(256, vocabSize)
        self.bosTokenID = bosTokenID
        self.eosTokenID = eosTokenID
    }

    public func encode(_ text: String, addBOS: Bool = true, addEOS: Bool = false) -> [Int32] {
        var ids: [Int32] = []
        ids.reserveCapacity(text.utf8.count + (addBOS ? 1 : 0) + (addEOS ? 1 : 0))
        if addBOS {
            ids.append(bosTokenID)
        }
        for byte in text.utf8 {
            ids.append(Int32(byte))
        }
        if addEOS {
            ids.append(eosTokenID)
        }
        return ids
    }

    public func decode(_ ids: [Int32], skipSpecialTokens: Bool = true) -> String {
        var bytes: [UInt8] = []
        bytes.reserveCapacity(ids.count)
        for tokenID in ids {
            if skipSpecialTokens, tokenID == bosTokenID || tokenID == eosTokenID {
                continue
            }
            if tokenID >= 0 && tokenID <= 255 {
                bytes.append(UInt8(tokenID))
            }
        }
        return String(decoding: bytes, as: UTF8.self)
    }
}

public enum HNetDetectionCore: Sendable {
    public static func isHNetConfig(jsonObject: [String: Any]) -> Bool {
        if let modelType = jsonObject["model_type"] as? String,
           HNetConfiguration.supportedModelTypes.contains(modelType.lowercased())
        {
            return true
        }
        if jsonObject["arch_layout"] != nil, jsonObject["d_model"] != nil {
            return true
        }
        return false
    }

    public static func isHNetConfig(data: Data) -> Bool {
        guard let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return false
        }
        return isHNetConfig(jsonObject: object)
    }

    public static func isHNetCheckpointFileName(_ name: String) -> Bool {
        let lower = name.lowercased()
        return lower.hasPrefix("hnet_") && lower.hasSuffix(".pt")
    }

    public static func isHNetDirectory(fileNames: [String], configData: Data? = nil) -> Bool {
        if let configData, isHNetConfig(data: configData) {
            return true
        }
        return fileNames.contains(where: isHNetCheckpointFileName)
    }

    public static func detectDirectory(at url: URL) -> Bool {
        let resolved = url.resolvingSymlinksInPath()
        let configURL = resolved.appendingPathComponent("config.json")
        let configData = try? Data(contentsOf: configURL)
        let entries = (try? FileManager.default.contentsOfDirectory(atPath: resolved.path)) ?? []
        return isHNetDirectory(fileNames: entries, configData: configData)
    }
}
