import Darwin
import Foundation

public enum NemotronAttentionLayout: String, Codable, Sendable, CaseIterable {
    case stateSeesOwnQuestion = "state_sees_own_question"
    case stateSeesNoQuestions = "state_sees_no_questions"
    case stateSeesAllQuestions = "state_sees_all_questions"
}

public struct NemotronRopeParameters: Codable, Sendable, Equatable {
    public var ropeType: String? = "yarn"
    public var factor: Float? = 16.0
    public var originalMaxPositionEmbeddings: Int? = 16_384
    public var ropeTheta: Float? = 5_000_000.0
    public var betaFast: Float? = 32.0
    public var betaSlow: Float? = 1.0
    public var mscale: Float? = 1.0
    public var mscaleAllDim: Float? = 1.0
    public var attentionFactor: Float?
    public var llama4ScalingBeta: Float? = 0.1

    enum CodingKeys: String, CodingKey {
        case ropeType = "rope_type"
        case type
        case factor
        case originalMaxPositionEmbeddings = "original_max_position_embeddings"
        case ropeTheta = "rope_theta"
        case betaFast = "beta_fast"
        case betaSlow = "beta_slow"
        case mscale
        case mscaleAllDim = "mscale_all_dim"
        case attentionFactor = "attention_factor"
        case llama4ScalingBeta = "llama_4_scaling_beta"
    }

    public init(
        ropeType: String? = "yarn",
        factor: Float? = 16.0,
        originalMaxPositionEmbeddings: Int? = 16_384,
        ropeTheta: Float? = 5_000_000.0,
        llama4ScalingBeta: Float? = 0.1
    ) {
        self.ropeType = ropeType
        self.factor = factor
        self.originalMaxPositionEmbeddings = originalMaxPositionEmbeddings
        self.ropeTheta = ropeTheta
        self.llama4ScalingBeta = llama4ScalingBeta
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        ropeType = try container.decodeIfPresent(String.self, forKey: .ropeType)
            ?? container.decodeIfPresent(String.self, forKey: .type)
        factor = try container.decodeIfPresent(Float.self, forKey: .factor)
        originalMaxPositionEmbeddings = try container.decodeIfPresent(Int.self, forKey: .originalMaxPositionEmbeddings)
        ropeTheta = try container.decodeIfPresent(Float.self, forKey: .ropeTheta)
        betaFast = try container.decodeIfPresent(Float.self, forKey: .betaFast)
        betaSlow = try container.decodeIfPresent(Float.self, forKey: .betaSlow)
        mscale = try container.decodeIfPresent(Float.self, forKey: .mscale)
        mscaleAllDim = try container.decodeIfPresent(Float.self, forKey: .mscaleAllDim)
        attentionFactor = try container.decodeIfPresent(Float.self, forKey: .attentionFactor)
        llama4ScalingBeta = try container.decodeIfPresent(Float.self, forKey: .llama4ScalingBeta)
    }

    public func encode(to encoder: any Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encodeIfPresent(ropeType, forKey: .ropeType)
        try container.encodeIfPresent(factor, forKey: .factor)
        try container.encodeIfPresent(originalMaxPositionEmbeddings, forKey: .originalMaxPositionEmbeddings)
        try container.encodeIfPresent(ropeTheta, forKey: .ropeTheta)
        try container.encodeIfPresent(betaFast, forKey: .betaFast)
        try container.encodeIfPresent(betaSlow, forKey: .betaSlow)
        try container.encodeIfPresent(mscale, forKey: .mscale)
        try container.encodeIfPresent(mscaleAllDim, forKey: .mscaleAllDim)
        try container.encodeIfPresent(attentionFactor, forKey: .attentionFactor)
        try container.encodeIfPresent(llama4ScalingBeta, forKey: .llama4ScalingBeta)
    }
}

public struct NemotronDecisionConfig: Codable, Sendable, Equatable {
    public var architectures: [String]? = ["NemotronForDecision"]
    public var modelType: String = "ministral3"
    public var isCausal: Bool = false
    public var useCache: Bool = false
    public var hiddenSize: Int
    public var hiddenLayers: Int
    public var intermediateSize: Int
    public var attentionHeads: Int
    public var kvHeads: Int
    public var headDim: Int?
    public var rmsNormEps: Float = 1e-5
    public var hiddenAct: String = "silu"
    public var vocabSize: Int
    public var tieWordEmbeddings: Bool = false
    public var bosTokenId: Int? = 1
    public var eosTokenId: Int? = 11
    public var maskTokenId: Int = 100
    public var stateEndTokenId: Int = 101
    public var maxPositionEmbeddings: Int? = 262_144
    public var modelMaxLength: Int? = 131_073
    public var ropeTheta: Float = 5_000_000.0
    public var ropeParameters: NemotronRopeParameters? = NemotronRopeParameters()

    public var resolvedHeadDim: Int {
        headDim ?? (hiddenSize / max(1, attentionHeads))
    }

    public var effectiveRopeTheta: Float {
        ropeParameters?.ropeTheta ?? ropeTheta
    }

    public var effectiveMaxLength: Int {
        modelMaxLength ?? maxPositionEmbeddings ?? 131_073
    }

    enum CodingKeys: String, CodingKey {
        case architectures
        case modelType = "model_type"
        case isCausal = "is_causal"
        case useCache = "use_cache"
        case hiddenSize = "hidden_size"
        case hiddenLayers = "num_hidden_layers"
        case intermediateSize = "intermediate_size"
        case attentionHeads = "num_attention_heads"
        case kvHeads = "num_key_value_heads"
        case headDim = "head_dim"
        case rmsNormEps = "rms_norm_eps"
        case hiddenAct = "hidden_act"
        case vocabSize = "vocab_size"
        case tieWordEmbeddings = "tie_word_embeddings"
        case bosTokenId = "bos_token_id"
        case eosTokenId = "eos_token_id"
        case maskTokenId = "mask_token_id"
        case stateEndTokenId = "state_end_token_id"
        case maxPositionEmbeddings = "max_position_embeddings"
        case modelMaxLength = "model_max_length"
        case ropeTheta = "rope_theta"
        case ropeParameters = "rope_parameters"
    }

    public init(
        hiddenSize: Int,
        hiddenLayers: Int,
        intermediateSize: Int,
        attentionHeads: Int,
        kvHeads: Int,
        vocabSize: Int
    ) {
        self.hiddenSize = hiddenSize
        self.hiddenLayers = hiddenLayers
        self.intermediateSize = intermediateSize
        self.attentionHeads = attentionHeads
        self.kvHeads = kvHeads
        self.vocabSize = vocabSize
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        architectures = try c.decodeIfPresent([String].self, forKey: .architectures)
        modelType = try c.decodeIfPresent(String.self, forKey: .modelType) ?? "ministral3"
        isCausal = try c.decodeIfPresent(Bool.self, forKey: .isCausal) ?? true
        useCache = try c.decodeIfPresent(Bool.self, forKey: .useCache) ?? true
        hiddenSize = try c.decode(Int.self, forKey: .hiddenSize)
        hiddenLayers = try c.decode(Int.self, forKey: .hiddenLayers)
        intermediateSize = try c.decode(Int.self, forKey: .intermediateSize)
        attentionHeads = try c.decode(Int.self, forKey: .attentionHeads)
        kvHeads = try c.decodeIfPresent(Int.self, forKey: .kvHeads) ?? attentionHeads
        headDim = try c.decodeIfPresent(Int.self, forKey: .headDim)
        rmsNormEps = try c.decodeIfPresent(Float.self, forKey: .rmsNormEps) ?? 1e-5
        hiddenAct = try c.decodeIfPresent(String.self, forKey: .hiddenAct) ?? "silu"
        vocabSize = try c.decode(Int.self, forKey: .vocabSize)
        tieWordEmbeddings = try c.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) ?? false
        bosTokenId = try c.decodeIfPresent(Int.self, forKey: .bosTokenId)
        eosTokenId = Self.decodeEOS(from: c)
        maskTokenId = try c.decodeIfPresent(Int.self, forKey: .maskTokenId) ?? 100
        stateEndTokenId = try c.decodeIfPresent(Int.self, forKey: .stateEndTokenId) ?? 101
        maxPositionEmbeddings = try c.decodeIfPresent(Int.self, forKey: .maxPositionEmbeddings)
        modelMaxLength = try c.decodeIfPresent(Int.self, forKey: .modelMaxLength)
        ropeTheta = try c.decodeIfPresent(Float.self, forKey: .ropeTheta) ?? 5_000_000.0
        ropeParameters = try c.decodeIfPresent(NemotronRopeParameters.self, forKey: .ropeParameters)
    }

    private static func decodeEOS(from container: KeyedDecodingContainer<CodingKeys>) -> Int? {
        if let single = try? container.decodeIfPresent(Int.self, forKey: .eosTokenId) {
            return single
        }
        return (try? container.decodeIfPresent([Int].self, forKey: .eosTokenId))?.first
    }
}

extension NemotronDecisionConfig {
    public static func describes(_ json: [String: Any], decisionFileExists: Bool) -> Bool {
        if let archs = json["architectures"] as? [String], archs.contains("NemotronForDecision") {
            return true
        }
        return (json["is_causal"] as? Bool) == false && decisionFileExists
    }

    public static func isBundle(at directory: URL) -> Bool {
        guard let config = ModelCache.config(at: directory) else { return false }
        let decisionPath = directory.appending(component: NemotronDecisionManifest.fileName).path
        return describes(config, decisionFileExists: FileManager.default.fileExists(atPath: decisionPath))
    }

    public static func decode(from data: Data, path: String) throws(BasaltError) -> NemotronDecisionConfig {
        let decoded: NemotronDecisionConfig
        do {
            decoded = try JSONDecoder().decode(NemotronDecisionConfig.self, from: data)
        } catch {
            throw .modelConfigurationInvalid(path: path, reason: "invalid NemotronDecision config.json: \(error.localizedDescription)")
        }
        try decoded.validate(path: path)
        return decoded
    }

    public func validate(path: String) throws(BasaltError) {
        guard (1 ... 65_536).contains(hiddenSize),
              (1 ... 256).contains(hiddenLayers),
              (1 ... 262_144).contains(intermediateSize),
              (1 ... 1_048_576).contains(vocabSize) else {
            throw .modelConfigurationInvalid(path: path, reason: "model dimensions out of supported bounds")
        }
        guard (1 ... 512).contains(attentionHeads),
              (1 ... attentionHeads).contains(kvHeads),
              attentionHeads.isMultiple(of: kvHeads),
              (2 ... 1024).contains(resolvedHeadDim),
              resolvedHeadDim.isMultiple(of: 2),
              attentionHeads * resolvedHeadDim <= 65_536 else {
            throw .modelConfigurationInvalid(path: path, reason: "attention geometry out of supported bounds")
        }
        guard rmsNormEps.isFinite, rmsNormEps > 0, effectiveRopeTheta.isFinite, effectiveRopeTheta > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "rms_norm_eps and rope_theta must be finite and positive")
        }
        guard (0 ..< vocabSize).contains(maskTokenId), (0 ..< vocabSize).contains(stateEndTokenId) else {
            throw .modelConfigurationInvalid(path: path, reason: "mask_token_id and state_end_token_id must lie within vocab_size")
        }
        if let bosTokenId, !(0 ..< vocabSize).contains(bosTokenId) {
            throw .modelConfigurationInvalid(path: path, reason: "bos_token_id must lie within vocab_size")
        }
        if let modelMaxLength, modelMaxLength <= 0 {
            throw .modelConfigurationInvalid(path: path, reason: "model_max_length must be positive")
        }
        if let maxPositionEmbeddings, maxPositionEmbeddings <= 0 {
            throw .modelConfigurationInvalid(path: path, reason: "max_position_embeddings must be positive")
        }
        guard (1 ... 2_097_152).contains(effectiveMaxLength) else {
            throw .modelConfigurationInvalid(path: path, reason: "effective max length out of supported bounds")
        }
        try validateRopeParameters(path: path)
    }

    private func validateRopeParameters(path: String) throws(BasaltError) {
        guard let rope = ropeParameters else { return }
        if let factor = rope.factor, (!factor.isFinite || factor <= 0) {
            throw .modelConfigurationInvalid(path: path, reason: "rope_parameters.factor must be finite and positive")
        }
        if let orig = rope.originalMaxPositionEmbeddings, orig <= 0 {
            throw .modelConfigurationInvalid(path: path, reason: "rope_parameters.original_max_position_embeddings must be positive")
        }
        let optionals = [rope.ropeTheta, rope.betaFast, rope.betaSlow, rope.mscale, rope.mscaleAllDim, rope.attentionFactor, rope.llama4ScalingBeta]
        if optionals.contains(where: { $0.map { !$0.isFinite } ?? false }) {
            throw .modelConfigurationInvalid(path: path, reason: "rope_parameters numeric fields must be finite")
        }
    }
}

public enum NemotronDecisionLabel: Codable, Sendable, Equatable {
    case id(Int)
    case text(String)

    public init(from decoder: any Decoder) throws {
        let container = try decoder.singleValueContainer()
        if let tokenID = try? container.decode(Int.self) {
            self = .id(tokenID)
        } else {
            self = .text(try container.decode(String.self))
        }
    }

    public func encode(to encoder: any Encoder) throws {
        var container = encoder.singleValueContainer()
        switch self {
        case .id(let tokenID): try container.encode(tokenID)
        case .text(let value): try container.encode(value)
        }
    }
}

public struct NemotronDecisionManifest: Codable, Sendable, Equatable {
    public static let fileName = "decision.json"

    public var labels: [SystemOneKind: [NemotronDecisionLabel]]
    public var temperatures: [SystemOneKind: Double]
    public var layout: NemotronAttentionLayout

    enum CodingKeys: String, CodingKey {
        case labels
        case temperature
        case temperatures
        case layout
        case decisionAttentionLayout = "decision_attention_layout"
    }

    public init(
        labels: [SystemOneKind: [NemotronDecisionLabel]] = [:],
        temperatures: [SystemOneKind: Double] = [:],
        layout: NemotronAttentionLayout = .stateSeesOwnQuestion
    ) {
        self.labels = labels
        self.temperatures = temperatures
        self.layout = layout
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let rawLabels = try container.decodeIfPresent([String: [NemotronDecisionLabel]].self, forKey: .labels) ?? [:]
        var parsedLabels: [SystemOneKind: [NemotronDecisionLabel]] = [:]
        for (key, value) in rawLabels {
            if let kind = SystemOneKind(rawValue: key.lowercased()) {
                parsedLabels[kind] = value
            }
        }
        labels = parsedLabels
        temperatures = try Self.decodeTemperatures(from: container)
        let explicitLayout = try container.decodeIfPresent(NemotronAttentionLayout.self, forKey: .decisionAttentionLayout)
        let fallbackLayout = try container.decodeIfPresent(NemotronAttentionLayout.self, forKey: .layout)
        layout = explicitLayout ?? fallbackLayout ?? .stateSeesOwnQuestion
    }

    public func encode(to encoder: any Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        var rawLabels: [String: [NemotronDecisionLabel]] = [:]
        for (kind, value) in labels { rawLabels[kind.rawValue] = value }
        var rawTemps: [String: Double] = [:]
        for (kind, value) in temperatures { rawTemps[kind.rawValue] = value }
        try container.encode(rawLabels, forKey: .labels)
        try container.encode(rawTemps, forKey: .temperature)
        try container.encode(layout, forKey: .layout)
    }

    public func temperature(for kind: SystemOneKind) -> Double {
        temperatures[kind] ?? 1.0
    }

    public func labels(for kind: SystemOneKind) -> [NemotronDecisionLabel] {
        labels[kind] ?? []
    }

    public func validate(path: String) throws(BasaltError) {
        for (kind, value) in temperatures where !value.isFinite || value <= 0 {
            throw .modelConfigurationInvalid(path: path, reason: "decision.json temperature for \(kind.rawValue) must be finite and positive")
        }
    }

    public static func load(from directory: URL) throws(BasaltError) -> NemotronDecisionManifest {
        let fileURL = directory.appending(component: fileName)
        var st = stat()
        guard Darwin.lstat(fileURL.path, &st) == 0 else {
            guard errno == ENOENT else {
                throw .modelConfigurationInvalid(path: fileURL.path, reason: "could not inspect decision.json: errno \(errno)")
            }
            return NemotronDecisionManifest()
        }
        let data = try HubPathContainment.readContainedFile(fileURL, under: directory)
        return try decode(from: data, path: fileURL.path)
    }

    public static func decode(from data: Data, path: String) throws(BasaltError) -> NemotronDecisionManifest {
        let manifest: NemotronDecisionManifest
        do {
            manifest = try JSONDecoder().decode(NemotronDecisionManifest.self, from: data)
        } catch {
            throw .modelConfigurationInvalid(path: path, reason: "invalid decision.json: \(error.localizedDescription)")
        }
        try manifest.validate(path: path)
        return manifest
    }

    private static func decodeTemperatures(from container: KeyedDecodingContainer<CodingKeys>) throws -> [SystemOneKind: Double] {
        let hasTemp = container.contains(.temperature) && !((try? container.decodeNil(forKey: .temperature)) ?? false)
        let hasTemps = container.contains(.temperatures) && !((try? container.decodeNil(forKey: .temperatures)) ?? false)
        if hasTemp {
            if let scalar = try? container.decode(Double.self, forKey: .temperature) {
                return Dictionary(uniqueKeysWithValues: SystemOneKind.allCases.map { ($0, scalar) })
            }
            return try mapTemperatures(container.decode([String: Double].self, forKey: .temperature))
        }
        if hasTemps {
            return try mapTemperatures(container.decode([String: Double].self, forKey: .temperatures))
        }
        return [:]
    }

    private static func mapTemperatures(_ map: [String: Double]) -> [SystemOneKind: Double] {
        var result: [SystemOneKind: Double] = [:]
        for (key, value) in map {
            if let kind = SystemOneKind(rawValue: key.lowercased()) {
                result[kind] = value
            }
        }
        return result
    }
}

public struct NemotronPackedSequence: Sendable, Equatable {
    public let tokenIDs: [Int]
    public let positions: [Int]
    public let owners: [Int]
    public let stateRanges: [Range<Int>]
    public let questionRanges: [Range<Int>]
    public let marks: [Int]
    public let layout: NemotronAttentionLayout

    public var hasSequentialPositions: Bool {
        for idx in positions.indices where positions[idx] != idx {
            return false
        }
        return true
    }
}

public enum NemotronDecisionCore {
    public static func formatQuestion(_ question: SystemOneQuestion) -> String {
        let (keys, descriptions) = SystemOneCore.options(question)
        let lines = zip(keys, descriptions).map { "\($0): \($1)" }.joined(separator: "\n")
        return "Question (\(question.type.rawValue)): \(question.instructions)\n\(lines)\nAnswer:"
    }

    public static func pack(
        stateTokens: [Int],
        questionTokens: [[Int]],
        config: NemotronDecisionConfig,
        layout: NemotronAttentionLayout = .stateSeesOwnQuestion
    ) -> NemotronPackedSequence {
        guard !questionTokens.isEmpty else {
            return NemotronPackedSequence(tokenIDs: [], positions: [], owners: [], stateRanges: [], questionRanges: [], marks: [], layout: layout)
        }
        let stateSeg = buildStateSegment(stateTokens, config: config)
        let questionSegs = questionTokens.map { buildQuestionSegment($0, maskTokenId: config.maskTokenId) }
        if layout == .stateSeesOwnQuestion {
            return packIsolated(stateSeg: stateSeg, questionSegs: questionSegs, layout: layout)
        }
        return packSharedState(stateSeg: stateSeg, questionSegs: questionSegs, layout: layout)
    }

    public static func attentionMask(for packed: NemotronPackedSequence) -> [Bool] {
        let length = packed.tokenIDs.count
        guard length > 0 else { return [] }
        var mask = Array(repeating: false, count: length * length)
        let stateSeesSharedQuestions = packed.layout == .stateSeesAllQuestions
            || (packed.layout == .stateSeesOwnQuestion && packed.questionRanges.count == 1)
        for query in 0 ..< length {
            let row = query * length
            let qi = packed.owners[query]
            for key in 0 ..< length {
                let kj = packed.owners[key]
                let allowed: Bool
                if qi == kj {
                    allowed = true
                } else if qi > 0 && kj == 0 {
                    allowed = true
                } else if qi == 0 && kj > 0 {
                    allowed = stateSeesSharedQuestions
                } else {
                    allowed = false
                }
                mask[row + key] = allowed
            }
        }
        return mask
    }

    public static func calibrate(logits: [Double], temperature: Double) -> [Double] {
        guard !logits.isEmpty else { return [] }
        let safeTemp = temperature.isFinite && temperature > 0 ? temperature : 1.0
        let scaled = logits.map { $0 / safeTemp }
        let peak = scaled.max() ?? 0
        let weights = scaled.map { exp($0 - peak) }
        let total = weights.reduce(0, +)
        guard total.isFinite, total > 0 else {
            return Array(repeating: 1.0 / Double(logits.count), count: logits.count)
        }
        return weights.map { $0 / total }
    }

    public static func decodeAnswer(
        question: SystemOneQuestion,
        scores: [Double],
        manifest: NemotronDecisionManifest,
        calibrated: Bool
    ) -> SystemOneAnswer {
        let temperature = calibrated ? manifest.temperature(for: question.type) : 1.0
        return SystemOneCore.answer(question, scores: scores, temperature: temperature)
    }

    public static func validatePacked(_ packed: NemotronPackedSequence, maxLength: Int) throws(BasaltError) {
        let length = packed.tokenIDs.count
        guard length == packed.positions.count, length == packed.owners.count else {
            throw .invalidRequestStructure(details: "nemotron decision: packed token/position/owner lengths mismatch")
        }
        if length > maxLength {
            throw .contextLengthExceeded(maxTokens: maxLength, requested: length)
        }
        for mark in packed.marks where !(1 ... max(1, length)).contains(mark) {
            throw .invalidRequestStructure(details: "nemotron decision: readout mark \(mark) outside sequence 1...\(length)")
        }
    }

    private static func buildStateSegment(_ tokens: [Int], config: NemotronDecisionConfig) -> [Int] {
        var result: [Int] = []
        result.reserveCapacity(tokens.count + 2)
        if let bos = config.bosTokenId, tokens.first != bos {
            result.append(bos)
        }
        result.append(contentsOf: tokens)
        if result.last != config.stateEndTokenId {
            result.append(config.stateEndTokenId)
        }
        return result
    }

    private static func buildQuestionSegment(_ tokens: [Int], maskTokenId: Int) -> [Int] {
        var result = tokens
        if result.last != maskTokenId {
            result.append(maskTokenId)
        }
        return result
    }

    private static func packIsolated(
        stateSeg: [Int],
        questionSegs: [[Int]],
        layout: NemotronAttentionLayout
    ) -> NemotronPackedSequence {
        var ids: [Int] = []
        var positions: [Int] = []
        var owners: [Int] = []
        var stateRanges: [Range<Int>] = []
        var questionRanges: [Range<Int>] = []
        var marks: [Int] = []
        for (index, qSeg) in questionSegs.enumerated() {
            let owner = index + 1
            let stateStart = ids.count
            ids.append(contentsOf: stateSeg)
            positions.append(contentsOf: 0 ..< stateSeg.count)
            owners.append(contentsOf: repeatElement(owner, count: stateSeg.count))
            stateRanges.append(stateStart ..< ids.count)

            let qStart = ids.count
            ids.append(contentsOf: qSeg)
            positions.append(contentsOf: stateSeg.count ..< (stateSeg.count + qSeg.count))
            owners.append(contentsOf: repeatElement(owner, count: qSeg.count))
            questionRanges.append(qStart ..< ids.count)
            marks.append(ids.count)
        }
        return NemotronPackedSequence(
            tokenIDs: ids, positions: positions, owners: owners,
            stateRanges: stateRanges, questionRanges: questionRanges, marks: marks, layout: layout)
    }

    private static func packSharedState(
        stateSeg: [Int],
        questionSegs: [[Int]],
        layout: NemotronAttentionLayout
    ) -> NemotronPackedSequence {
        var ids = stateSeg
        var positions = Array(0 ..< stateSeg.count)
        var owners = Array(repeating: 0, count: stateSeg.count)
        let stateRanges = [0 ..< stateSeg.count]
        var questionRanges: [Range<Int>] = []
        var marks: [Int] = []
        for (index, qSeg) in questionSegs.enumerated() {
            let qStart = ids.count
            ids.append(contentsOf: qSeg)
            positions.append(contentsOf: qStart ..< ids.count)
            owners.append(contentsOf: repeatElement(index + 1, count: qSeg.count))
            questionRanges.append(qStart ..< ids.count)
            marks.append(ids.count)
        }
        return NemotronPackedSequence(
            tokenIDs: ids, positions: positions, owners: owners,
            stateRanges: stateRanges, questionRanges: questionRanges, marks: marks, layout: layout)
    }
}
