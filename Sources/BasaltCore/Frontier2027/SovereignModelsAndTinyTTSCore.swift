import Foundation

public enum SovereignModelFamily: String, Sendable, Codable, CaseIterable, Equatable {
    case minervaE = "minerva_e"
    case villanova2B = "villanova_2b"
    case bielik11Bv32 = "bielik_11b_v3_2"

    public var displayName: String {
        switch self {
        case .minervaE: "MinervaE"
        case .villanova2B: "Villanova-2B"
        case .bielik11Bv32: "Bielik 11B v3.2"
        }
    }
    public var arxivID: String {
        switch self {
        case .minervaE: "2612.27322"
        case .villanova2B: "2612.31152"
        case .bielik11Bv32: "2612.10041"
        }
    }
    public var primaryLanguageCode: String { self == .bielik11Bv32 ? "pl" : "it" }
    public var defaultRepoID: String {
        switch self {
        case .minervaE: "sapienzanlp/MinervaE"
        case .villanova2B: "villanova/Villanova-2B"
        case .bielik11Bv32: "speakleash/Bielik-11B-v3.2-Instruct"
        }
    }
    public var defaultModelType: String { rawValue }
    public var defaultMaxTokens: Int { self == .villanova2B ? 4_096 : 8_192 }
    public var isMoE: Bool { self == .minervaE }
    public var supportsDualPivotRouting: Bool { self == .minervaE }
    public var defaultQuantizationSpec: String { "affine:4:64" }
    public var defaultPivotRouting: SovereignPivotRoutingSpec? {
        supportsDualPivotRouting ? SovereignPivotRoutingSpec(pivotLanguageCodes: ["en", "it"], expertCount: 8, topK: 2, pivotExpertBias: 0.0, pivotExpertIndices: [0, 1]) : nil
    }
    public var thinkingMarkers: ThinkingMarkers {
        self == .minervaE ? ThinkingMarkers(open: ["<think>"], close: ["</think>"]) : .none
    }
}

public struct SovereignPivotRoutingSpec: Sendable, Codable, Equatable {
    public var pivotLanguageCodes: [String]
    public var expertCount: Int
    public var topK: Int
    public var pivotExpertBias: Float
    public var pivotExpertIndices: [Int]

    public init(pivotLanguageCodes: [String] = ["en", "it"], expertCount: Int, topK: Int, pivotExpertBias: Float = 0.0, pivotExpertIndices: [Int] = []) {
        (self.pivotLanguageCodes, self.expertCount, self.topK, self.pivotExpertBias, self.pivotExpertIndices) = (pivotLanguageCodes, expertCount, topK, pivotExpertBias, pivotExpertIndices)
    }

    public func validate() throws(BasaltError) {
        guard (1 ... 4_096).contains(expertCount) else { throw .invalidRequestStructure(details: "pivot routing: expertCount must be in 1...4096") }
        guard (1 ... expertCount).contains(topK) else { throw .invalidRequestStructure(details: "pivot routing: topK \(topK) out of 1...\(expertCount)") }
        guard pivotExpertBias.isFinite, !pivotLanguageCodes.isEmpty else {
            throw .invalidRequestStructure(details: "pivot routing: bias must be finite and languages non-empty")
        }
        var seenLangs: Set<String> = []
        for code in pivotLanguageCodes {
            let valid = code.unicodeScalars.allSatisfy { ($0.value >= 0x61 && $0.value <= 0x7A) || $0.value == 0x2D }
            guard (2 ... 8).contains(code.count), valid, seenLangs.insert(code).inserted else {
                throw .invalidRequestStructure(details: "pivot routing: invalid or duplicate language code '\(code)'")
            }
        }
        var seenIdx: Set<Int> = []
        for idx in pivotExpertIndices {
            guard (0 ..< expertCount).contains(idx), seenIdx.insert(idx).inserted else {
                throw .invalidRequestStructure(details: "pivot routing: invalid or duplicate pivot expert index \(idx)")
            }
        }
    }

    public func biasVector() throws(BasaltError) -> [Float] {
        try validate()
        var bias = [Float](repeating: 0.0, count: expertCount)
        for index in pivotExpertIndices { bias[index] += pivotExpertBias }
        return bias
    }

    public func selectTopKExperts(logits: [Float], applyPivotBias: Bool = true) throws(BasaltError) -> [Int] {
        try validate()
        guard logits.count == expertCount else {
            throw .invalidRequestStructure(details: "pivot routing: expected \(expertCount) logits, got \(logits.count)")
        }
        var candidates: [(index: Int, score: Float)] = []
        candidates.reserveCapacity(expertCount)
        let pivotSet = applyPivotBias ? Set(pivotExpertIndices) : []
        for idx in 0 ..< expertCount {
            let raw = logits[idx]
            let adjusted = pivotSet.contains(idx) ? (raw + pivotExpertBias) : raw
            guard raw.isFinite, adjusted.isFinite else {
                throw .invalidRequestStructure(details: "pivot routing: non-finite logit at expert \(idx)")
            }
            candidates.append((index: idx, score: adjusted))
        }
        candidates.sort { $0.score != $1.score ? $0.score > $1.score : $0.index < $1.index }
        return Array(candidates.prefix(topK).map(\.index))
    }
}

public struct SovereignModelProfile: ModelProfile, Sendable, Codable, Equatable {
    public static let maxAllowedTokens = 1_048_576
    public let family: SovereignModelFamily
    public let name: String
    public let repoId: String
    public let modelType: String
    public let quantizationTarget: QuantizationTarget
    public let defaultMaxTokens: Int
    public let pivotRouting: SovereignPivotRoutingSpec?

    public init(
        family: SovereignModelFamily, repoId: String, modelType: String? = nil,
        quantizationSpec: String? = nil, defaultMaxTokens: Int? = nil, pivotRouting: SovereignPivotRoutingSpec? = nil
    ) throws(BasaltError) {
        let validRepo = try Self.validateRepoId(repoId)
        let resolvedType = (modelType ?? family.defaultModelType).trimmingCharacters(in: .whitespacesAndNewlines)
        guard !resolvedType.isEmpty, resolvedType.utf8.count <= 128, resolvedType.unicodeScalars.allSatisfy({ $0.value >= 0x21 && $0.value <= 0x7E }) else {
            throw .invalidRequestStructure(details: "sovereign profile: invalid modelType '\(resolvedType)'")
        }
        let target = try QuantizationTarget.parse(quantizationSpec ?? family.defaultQuantizationSpec)
        let maxTokens = defaultMaxTokens ?? family.defaultMaxTokens
        guard (1 ... Self.maxAllowedTokens).contains(maxTokens) else {
            throw .invalidRequestStructure(details: "sovereign profile: defaultMaxTokens \(maxTokens) out of range")
        }
        if let pivotRouting {
            guard family.supportsDualPivotRouting else {
                throw .invalidRequestStructure(details: "sovereign profile: \(family.displayName) does not support dual-pivot routing")
            }
            try pivotRouting.validate()
        }
        (self.family, self.name, self.repoId, self.modelType) = (family, family.rawValue, validRepo, resolvedType)
        (self.quantizationTarget, self.defaultMaxTokens, self.pivotRouting) = (target, maxTokens, pivotRouting ?? family.defaultPivotRouting)
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let family = try c.decode(SovereignModelFamily.self, forKey: .family)
        let repoId = try c.decode(String.self, forKey: .repoId)
        let modelType = try c.decodeIfPresent(String.self, forKey: .modelType)
        let target = try c.decodeIfPresent(QuantizationTarget.self, forKey: .quantizationTarget)
        let maxTokens = try c.decodeIfPresent(Int.self, forKey: .defaultMaxTokens)
        let pivot = try c.decodeIfPresent(SovereignPivotRoutingSpec.self, forKey: .pivotRouting)
        try self.init(family: family, repoId: repoId, modelType: modelType, quantizationSpec: target?.specString, defaultMaxTokens: maxTokens, pivotRouting: pivot)
    }

    public var thinkingMarkers: ThinkingMarkers { family.thinkingMarkers }
    public var defaultMinP: Float? { nil }

    public func templateContext(for reasoning: ReasoningPolicy) -> [String: any Sendable] {
        switch (family, reasoning) {
        case (.minervaE, .disabled): ["enable_thinking": false]
        case (.minervaE, .effort(let level)): ["reasoning_effort": level]
        default: [:]
        }
    }

    public func isCompatible(modelType candidateType: String?, numExperts: Int?) -> Bool {
        let normalized = candidateType?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        guard !normalized.isEmpty, normalized == modelType.lowercased() else { return false }
        return family.isMoE ? (numExperts ?? 0) >= 1 : (numExperts ?? 0) == 0
    }
}

extension SovereignModelProfile {
    public static func validateRepoId(_ repoId: String) throws(BasaltError) -> String {
        let parts = repoId.split(separator: "/", omittingEmptySubsequences: false)
        guard parts.count == 2, HuggingFaceHub.isRepoId(repoId), !parts[0].contains(".."), !parts[1].contains("..") else {
            throw .invalidRequestStructure(details: "sovereign profile: invalid Hugging Face repoId '\(repoId)'")
        }
        return repoId
    }

    public static func detect(repoIdOrPath: String? = nil, modelType: String? = nil, architectures: [String] = []) -> SovereignModelFamily? {
        for text in ([modelType, repoIdOrPath].compactMap { $0 } + architectures).map({ $0.lowercased() }) {
            if text.contains("minerva_e") || text.contains("minerva-e") || text.contains("minervae") { return .minervaE }
            if text.contains("villanova_2b") || text.contains("villanova-2b") || text.contains("villanova2b") { return .villanova2B }
            if text.contains("bielik_11b_v3_2") || text.contains("bielik-11b-v3.2") || text.contains("bielik-11b-v3-2") || text.contains("bielik11bv32") {
                return .bielik11Bv32
            }
        }
        return nil
    }

    public static func fromConfigJSON(_ data: Data, repoId: String, quantizationSpec: String? = nil) throws(BasaltError) -> SovereignModelProfile {
        let validRepo = try validateRepoId(repoId)
        guard let raw = (try? JSONSerialization.jsonObject(with: data, options: .json5Allowed)) as? [String: Any] else {
            throw .modelConfigurationInvalid(path: validRepo, reason: "config.json must be a JSON object")
        }
        let modelType = ((raw["model_type"] as? String) ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        let architectures = (raw["architectures"] as? [String]) ?? []
        guard let family = detect(repoIdOrPath: validRepo, modelType: modelType, architectures: architectures) else {
            throw .modelConfigurationInvalid(path: validRepo, reason: "unrecognized sovereign model config '\(modelType)'")
        }
        var maxTokens: Int?
        if let rawMax = raw["max_position_embeddings"], !(rawMax is NSNull) {
            guard let maxPos = strictInt(rawMax), maxPos > 0 else {
                throw .modelConfigurationInvalid(path: validRepo, reason: "max_position_embeddings must be a positive integer")
            }
            maxTokens = min(maxPos, family.defaultMaxTokens)
        }
        let pivot = try parsePivotRouting(from: raw, family: family, path: validRepo)
        return try SovereignModelProfile(family: family, repoId: validRepo, modelType: modelType.isEmpty ? family.defaultModelType : modelType, quantizationSpec: quantizationSpec, defaultMaxTokens: maxTokens, pivotRouting: pivot)
    }

    private static func parsePivotRouting(from json: [String: Any], family: SovereignModelFamily, path: String) throws(BasaltError) -> SovereignPivotRoutingSpec? {
        guard family.supportsDualPivotRouting else { return nil }
        let rawExp = (json["num_experts"] is NSNull ? nil : json["num_experts"]) ?? json["n_routed_experts"]
        let hasExp = rawExp != nil && !(rawExp is NSNull)
        guard let experts = strictInt(rawExp) ?? (!hasExp ? family.defaultPivotRouting?.expertCount : nil) else {
            throw .modelConfigurationInvalid(path: path, reason: "num_experts must be an integer")
        }
        let rawTopK = json["num_experts_per_tok"]
        let hasTopK = rawTopK != nil && !(rawTopK is NSNull)
        guard let topK = strictInt(rawTopK) ?? (!hasTopK ? min(2, max(1, experts)) : nil) else {
            throw .modelConfigurationInvalid(path: path, reason: "num_experts_per_tok must be an integer")
        }
        let langs = try parseOptionalStrings(json["pivot_language_codes"], key: "pivot_language_codes", path: path) ?? ["en", "it"]
        let bias = try parseOptionalFloat(json["pivot_expert_bias"], key: "pivot_expert_bias", path: path) ?? 0.0
        let indices = try parseOptionalInts(json["pivot_expert_indices"], key: "pivot_expert_indices", path: path) ?? (experts >= 2 ? [0, 1] : [0])
        return SovereignPivotRoutingSpec(pivotLanguageCodes: langs, expertCount: experts, topK: topK, pivotExpertBias: bias, pivotExpertIndices: indices)
    }

    private static func parseOptionalStrings(_ raw: Any?, key: String, path: String) throws(BasaltError) -> [String]? {
        guard let raw, !(raw is NSNull) else { return nil }
        guard let arr = raw as? [String] else { throw .modelConfigurationInvalid(path: path, reason: "\(key) must be an array of strings") }
        return arr
    }

    private static func parseOptionalFloat(_ raw: Any?, key: String, path: String) throws(BasaltError) -> Float? {
        guard let raw, !(raw is NSNull) else { return nil }
        guard let num = raw as? NSNumber, CFGetTypeID(num) != CFBooleanGetTypeID(), num.floatValue.isFinite else {
            throw .modelConfigurationInvalid(path: path, reason: "\(key) must be a finite number")
        }
        return num.floatValue
    }

    private static func parseOptionalInts(_ raw: Any?, key: String, path: String) throws(BasaltError) -> [Int]? {
        guard let raw, !(raw is NSNull) else { return nil }
        guard let arr = raw as? [Any] else { throw .modelConfigurationInvalid(path: path, reason: "\(key) must be an array of integers") }
        var out: [Int] = []
        for item in arr {
            guard let val = strictInt(item) else { throw .modelConfigurationInvalid(path: path, reason: "\(key) must contain integers only") }
            out.append(val)
        }
        return out
    }

    private static func strictInt(_ value: Any?) -> Int? {
        guard let num = value as? NSNumber, CFGetTypeID(num) != CFBooleanGetTypeID() else { return nil }
        let dv = num.doubleValue
        guard dv.isFinite, dv >= Double(Int.min), dv < 9_223_372_036_854_775_808.0 else { return nil }
        return dv == Double(num.intValue) ? num.intValue : nil
    }
}

public struct TinyTTSCodecArchitecture: Sendable, Codable, Equatable {
    public var numQuantizers: Int
    public var codebookSize: Int
    public var codeDim: Int
    public var hiddenChannels: Int
    public var kernelSize: Int
    public var numResidualBlocks: Int

    public init(numQuantizers: Int = 4, codebookSize: Int = 1024, codeDim: Int = 64, hiddenChannels: Int = 128, kernelSize: Int = 3, numResidualBlocks: Int = 2) {
        (self.numQuantizers, self.codebookSize, self.codeDim, self.hiddenChannels, self.kernelSize, self.numResidualBlocks) = (numQuantizers, codebookSize, codeDim, hiddenChannels, kernelSize, numResidualBlocks)
    }
}

public struct TinyTTSCodecConfig: Sendable, Codable, Equatable {
    public static let maxParameters = 4_600_000
    public static let defaultSampleRate = 24_000
    public static let defaultHopSamples = 240
    public var sampleRate: Int
    public var hopSamples: Int
    public var architecture: TinyTTSCodecArchitecture
    public var maxChunkFrames: Int
    public var maxStreamFrames: Int

    public init(sampleRate: Int = TinyTTSCodecConfig.defaultSampleRate, hopSamples: Int = TinyTTSCodecConfig.defaultHopSamples, architecture: TinyTTSCodecArchitecture = TinyTTSCodecArchitecture(), maxChunkFrames: Int = 256, maxStreamFrames: Int? = nil) {
        (self.sampleRate, self.hopSamples, self.architecture, self.maxChunkFrames) = (sampleRate, hopSamples, architecture, maxChunkFrames)
        self.maxStreamFrames = maxStreamFrames ?? (hopSamples > 0 ? max(1, AudioChunk.maxResampledSamples / hopSamples) : 1)
    }

    public var numQuantizers: Int { architecture.numQuantizers }
    public var codebookSize: Int { architecture.codebookSize }
    public var codeDim: Int { architecture.codeDim }
    public var hiddenChannels: Int { architecture.hiddenChannels }
    public var kernelSize: Int { architecture.kernelSize }
    public var numResidualBlocks: Int { architecture.numResidualBlocks }

    public func estimatedParameterCount() throws(BasaltError) -> Int {
        guard numQuantizers >= 1, codebookSize >= 1, codeDim >= 1, hiddenChannels >= 1, kernelSize >= 1, numResidualBlocks >= 0, hopSamples >= 1 else {
            throw .invalidRequestStructure(details: "tiny tts: architecture dimensions must be positive")
        }
        let rvq = try checkedMul(try checkedMul(numQuantizers, codebookSize), codeDim)
        let inProj = try checkedAdd(try checkedMul(try checkedMul(hiddenChannels, kernelSize), codeDim), hiddenChannels)
        let perRes = try checkedAdd(try checkedMul(try checkedMul(hiddenChannels, kernelSize), hiddenChannels), hiddenChannels)
        let resTotal = try checkedMul(numResidualBlocks, perRes)
        let outProj = try checkedAdd(try checkedMul(try checkedMul(hopSamples, kernelSize), hiddenChannels), hopSamples)
        return try checkedAdd(try checkedAdd(rvq, inProj), try checkedAdd(resTotal, outProj))
    }

    public func validate() throws(BasaltError) {
        guard AudioChunk.validSampleRateRange.contains(sampleRate) else {
            throw .invalidRequestStructure(details: "tiny tts: sampleRate \(sampleRate) outside \(AudioChunk.validSampleRateRange)")
        }
        guard hopSamples > 0, hopSamples <= AudioChunk.maxResampledSamples, maxChunkFrames >= 1, maxStreamFrames >= 1 else {
            throw .invalidRequestStructure(details: "tiny tts: hopSamples and frame limits must be positive and bounded")
        }
        let maxSamples = try checkedMul(maxStreamFrames, hopSamples)
        guard maxSamples <= AudioChunk.maxResampledSamples else {
            throw .invalidRequestStructure(details: "tiny tts: max stream samples \(maxSamples) exceeds \(AudioChunk.maxResampledSamples)")
        }
        let params = try estimatedParameterCount()
        guard params <= Self.maxParameters else {
            throw .invalidRequestStructure(details: "tiny tts: parameter count \(params) exceeds cap \(Self.maxParameters)")
        }
    }

    package func checkedAdd(_ lhs: Int, _ rhs: Int) throws(BasaltError) -> Int {
        let (value, overflow) = lhs.addingReportingOverflow(rhs)
        guard !overflow else { throw .invalidRequestStructure(details: "tiny tts: integer overflow in size calculation") }
        return value
    }

    package func checkedMul(_ lhs: Int, _ rhs: Int) throws(BasaltError) -> Int {
        let (value, overflow) = lhs.multipliedReportingOverflow(by: rhs)
        guard !overflow else { throw .invalidRequestStructure(details: "tiny tts: integer overflow in size calculation") }
        return value
    }
}

public struct TinyTTSStreamChunkPlan: Sendable, Codable, Equatable {
    public let chunkIndex: Int
    public let frameRange: Range<Int>
    public let sampleOffset: Int
    public let sampleCount: Int
    public let targetSampleRate: Int
    public let projectedOutputSamples: Int
    public let isFinal: Bool
    public let historyFramesRetained: Int
}

public struct TinyTTSStreamPlanner: Sendable, Equatable {
    public let config: TinyTTSCodecConfig
    public private(set) var emittedFrames: Int
    public private(set) var emittedChunks: Int
    public private(set) var emittedProjectedSamples: Int
    public private(set) var isClosed: Bool

    public init(config: TinyTTSCodecConfig) throws(BasaltError) {
        try config.validate()
        (self.config, self.emittedFrames, self.emittedChunks, self.emittedProjectedSamples, self.isClosed) = (config, 0, 0, 0, false)
    }

    public mutating func planNextChunk(frameCount: Int, targetSampleRate: Int? = nil, isFinal: Bool = false) throws(BasaltError) -> TinyTTSStreamChunkPlan {
        guard !isClosed else { throw .invalidRequestStructure(details: "tiny tts planner: stream is already closed") }
        guard frameCount > 0, frameCount <= config.maxChunkFrames else {
            throw .invalidRequestStructure(details: "tiny tts planner: frameCount \(frameCount) outside 1...\(config.maxChunkFrames)")
        }
        let outRate = targetSampleRate ?? config.sampleRate
        guard AudioChunk.validSampleRateRange.contains(outRate) else {
            throw .invalidRequestStructure(details: "tiny tts planner: targetSampleRate \(outRate) outside \(AudioChunk.validSampleRateRange)")
        }
        let nextFrames = try config.checkedAdd(emittedFrames, frameCount)
        let sampleOffset = try config.checkedMul(emittedFrames, config.hopSamples)
        let sampleCount = try config.checkedMul(frameCount, config.hopSamples)
        let endSample = try config.checkedAdd(sampleOffset, sampleCount)
        guard nextFrames <= config.maxStreamFrames, endSample <= AudioChunk.maxResampledSamples else {
            throw .invalidRequestStructure(details: "tiny tts planner: stream exceeds frame or sample budget")
        }
        guard let projected = AudioChunk.projectedSampleCount(inputSamples: sampleCount, sourceRate: config.sampleRate, targetRate: outRate),
              projected <= AudioChunk.maxResampledSamples else {
            throw .invalidRequestStructure(details: "tiny tts planner: projected chunk samples exceed \(AudioChunk.maxResampledSamples)")
        }
        let nextProjected = try config.checkedAdd(emittedProjectedSamples, projected)
        guard nextProjected <= AudioChunk.maxResampledSamples else {
            throw .invalidRequestStructure(details: "tiny tts planner: total projected samples \(nextProjected) exceed cap")
        }
        let plan = TinyTTSStreamChunkPlan(
            chunkIndex: emittedChunks, frameRange: emittedFrames ..< nextFrames, sampleOffset: sampleOffset,
            sampleCount: sampleCount, targetSampleRate: outRate, projectedOutputSamples: projected,
            isFinal: isFinal, historyFramesRetained: config.kernelSize - 1
        )
        (emittedFrames, emittedChunks, emittedProjectedSamples, isClosed) = (nextFrames, emittedChunks + 1, nextProjected, isFinal)
        return plan
    }

    public mutating func reset() {
        (emittedFrames, emittedChunks, emittedProjectedSamples, isClosed) = (0, 0, 0, false)
    }

    public func planAllChunks(totalFrames: Int, chunkFrames: Int, targetSampleRate: Int? = nil) throws(BasaltError) -> [TinyTTSStreamChunkPlan] {
        guard totalFrames > 0, chunkFrames > 0 else {
            throw .invalidRequestStructure(details: "tiny tts planner: totalFrames and chunkFrames must be > 0")
        }
        var scratch = try TinyTTSStreamPlanner(config: config)
        var plans: [TinyTTSStreamChunkPlan] = []
        var remaining = totalFrames
        while remaining > 0 {
            let take = min(remaining, chunkFrames)
            remaining -= take
            plans.append(try scratch.planNextChunk(frameCount: take, targetSampleRate: targetSampleRate, isFinal: remaining == 0))
        }
        return plans
    }
}

public struct TinyTTSConv1dWeights: Sendable, Equatable {
    public let weight: [Float]
    public let bias: [Float]
    public let inChannels: Int
    public let outChannels: Int
    public let kernelSize: Int

    public init(weight: [Float], bias: [Float], inChannels: Int, outChannels: Int, kernelSize: Int) {
        (self.weight, self.bias, self.inChannels, self.outChannels, self.kernelSize) = (weight, bias, inChannels, outChannels, kernelSize)
    }

    public func validate(expectedIn: Int, expectedOut: Int, expectedKernel: Int) throws(BasaltError) {
        guard inChannels == expectedIn, outChannels == expectedOut, kernelSize == expectedKernel,
              weight.count == expectedOut * expectedKernel * expectedIn, bias.count == expectedOut,
              weight.allSatisfy(\.isFinite), bias.allSatisfy(\.isFinite) else {
            throw .invalidRequestStructure(details: "tiny tts: invalid conv1d weights or shape mismatch")
        }
    }
}

public struct TinyTTSCodecWeights: Sendable, Equatable {
    public let config: TinyTTSCodecConfig
    public let codebooks: [[Float]]
    public let inProj: TinyTTSConv1dWeights
    public let resBlocks: [TinyTTSConv1dWeights]
    public let outProj: TinyTTSConv1dWeights

    public init(config: TinyTTSCodecConfig, codebooks: [[Float]], inProj: TinyTTSConv1dWeights, resBlocks: [TinyTTSConv1dWeights], outProj: TinyTTSConv1dWeights) {
        (self.config, self.codebooks, self.inProj, self.resBlocks, self.outProj) = (config, codebooks, inProj, resBlocks, outProj)
    }

    public var totalParameterCount: Int {
        var total = inProj.weight.count + inProj.bias.count + outProj.weight.count + outProj.bias.count
        for cb in codebooks { total += cb.count }
        for block in resBlocks { total += block.weight.count + block.bias.count }
        return total
    }

    public func validate() throws(BasaltError) {
        try config.validate()
        let expectedCB = config.codebookSize * config.codeDim
        guard codebooks.count == config.numQuantizers, resBlocks.count == config.numResidualBlocks else {
            throw .invalidRequestStructure(details: "tiny tts: codebook or residual block count mismatch")
        }
        for cb in codebooks {
            guard cb.count == expectedCB, cb.allSatisfy(\.isFinite) else {
                throw .invalidRequestStructure(details: "tiny tts: invalid codebook payload")
            }
        }
        try inProj.validate(expectedIn: config.codeDim, expectedOut: config.hiddenChannels, expectedKernel: config.kernelSize)
        for block in resBlocks {
            try block.validate(expectedIn: config.hiddenChannels, expectedOut: config.hiddenChannels, expectedKernel: config.kernelSize)
        }
        try outProj.validate(expectedIn: config.hiddenChannels, expectedOut: config.hopSamples, expectedKernel: config.kernelSize)
    }

    public static func seeded(config: TinyTTSCodecConfig, seed: UInt64) throws(BasaltError) -> TinyTTSCodecWeights {
        try config.validate()
        var rng = SplitMix64(seed: seed)
        var codebooks: [[Float]] = []
        for _ in 0 ..< config.numQuantizers { codebooks.append(randomFloats(rng: &rng, count: config.codebookSize * config.codeDim, scale: 0.2)) }
        let inProj = makeConv(rng: &rng, inC: config.codeDim, outC: config.hiddenChannels, kernel: config.kernelSize)
        var blocks: [TinyTTSConv1dWeights] = []
        for _ in 0 ..< config.numResidualBlocks { blocks.append(makeConv(rng: &rng, inC: config.hiddenChannels, outC: config.hiddenChannels, kernel: config.kernelSize)) }
        let outProj = makeConv(rng: &rng, inC: config.hiddenChannels, outC: config.hopSamples, kernel: config.kernelSize)
        return TinyTTSCodecWeights(config: config, codebooks: codebooks, inProj: inProj, resBlocks: blocks, outProj: outProj)
    }

    private static func makeConv(rng: inout SplitMix64, inC: Int, outC: Int, kernel: Int) -> TinyTTSConv1dWeights {
        let scale = 0.25 / Float(max(1, inC * kernel)).squareRoot()
        return TinyTTSConv1dWeights(weight: randomFloats(rng: &rng, count: outC * kernel * inC, scale: scale), bias: randomFloats(rng: &rng, count: outC, scale: 0.05), inChannels: inC, outChannels: outC, kernelSize: kernel)
    }

    private static func randomFloats(rng: inout SplitMix64, count: Int, scale: Float) -> [Float] {
        (0 ..< count).map { _ in (Float(Double(rng.next() >> 40) / Double(1 << 24)) * 2.0 - 1.0) * scale }
    }
}

public struct TinyTTSReferenceStreamState: Sendable, Equatable {
    public var histories: [[[Float]]]
    public var processedFrames: Int

    public static func initial(config: TinyTTSCodecConfig) throws(BasaltError) -> TinyTTSReferenceStreamState {
        try config.validate()
        let pad = config.kernelSize - 1
        var histories = [Array(repeating: [Float](repeating: 0.0, count: config.codeDim), count: pad)]
        for _ in 0 ... config.numResidualBlocks {
            histories.append(Array(repeating: [Float](repeating: 0.0, count: config.hiddenChannels), count: pad))
        }
        return TinyTTSReferenceStreamState(histories: histories, processedFrames: 0)
    }
}

public struct TinyTTSReferenceCodec: Sendable {
    public let weights: TinyTTSCodecWeights

    public init(weights: TinyTTSCodecWeights) throws(BasaltError) {
        try weights.validate()
        self.weights = weights
    }

    public static func validateRVQIndices(_ indices: [[Int]], config: TinyTTSCodecConfig) throws(BasaltError) {
        guard indices.count == config.numQuantizers else {
            throw .invalidRequestStructure(details: "tiny tts: expected \(config.numQuantizers) RVQ rows, got \(indices.count)")
        }
        guard let frames = indices.first?.count, frames >= 1, frames <= config.maxStreamFrames else {
            throw .invalidRequestStructure(details: "tiny tts: RVQ frame count outside 1...\(config.maxStreamFrames)")
        }
        for rowIdx in 0 ..< indices.count {
            let row = indices[rowIdx]
            guard row.count == frames else { throw .invalidRequestStructure(details: "tiny tts: ragged RVQ row \(rowIdx)") }
            for colIdx in 0 ..< row.count where !(0 ..< config.codebookSize).contains(row[colIdx]) {
                throw .invalidRequestStructure(details: "tiny tts: RVQ index \(row[colIdx]) at [\(rowIdx), \(colIdx)] out of bounds")
            }
        }
    }

    public func decodeBatch(indices: [[Int]]) throws(BasaltError) -> [Float] {
        var state = try TinyTTSReferenceStreamState.initial(config: weights.config)
        return try decodeChunk(indices: indices, state: &state)
    }

    public func decodeChunk(indices: [[Int]], state: inout TinyTTSReferenceStreamState) throws(BasaltError) -> [Float] {
        let cfg = weights.config
        try Self.validateRVQIndices(indices, config: cfg)
        try validateState(state, config: cfg)
        let frames = indices[0].count
        let nextFrames = try cfg.checkedAdd(state.processedFrames, frames)
        guard nextFrames <= cfg.maxStreamFrames else { throw .invalidRequestStructure(details: "tiny tts: stream exceeds maxStreamFrames") }
        var nextState = state
        let inStep = causalConv(embedRVQ(indices: indices, frames: frames), weights: weights.inProj, history: nextState.histories[0])
        nextState.histories[0] = inStep.nextHistory
        var hidden = inStep.output.map { $0.map { tanhf($0) } }
        for idx in 0 ..< weights.resBlocks.count {
            let step = causalConv(hidden, weights: weights.resBlocks[idx], history: nextState.histories[idx + 1])
            nextState.histories[idx + 1] = step.nextHistory
            for t in 0 ..< hidden.count {
                for c in 0 ..< hidden[t].count { hidden[t][c] += tanhf(step.output[t][c]) }
            }
        }
        let outIdx = weights.resBlocks.count + 1
        let outStep = causalConv(hidden, weights: weights.outProj, history: nextState.histories[outIdx])
        nextState.histories[outIdx] = outStep.nextHistory
        nextState.processedFrames = nextFrames
        var waveform: [Float] = []
        waveform.reserveCapacity(frames * cfg.hopSamples)
        for row in outStep.output { for val in row { waveform.append(tanhf(val)) } }
        state = nextState
        return waveform
    }

    private func validateState(_ state: TinyTTSReferenceStreamState, config: TinyTTSCodecConfig) throws(BasaltError) {
        let expectedLayers = config.numResidualBlocks + 2; let pad = config.kernelSize - 1
        guard state.histories.count == expectedLayers, state.processedFrames >= 0 else { throw .invalidRequestStructure(details: "tiny tts: invalid CPU streaming state") }
        for idx in 0 ..< expectedLayers {
            let expectedC = idx == 0 ? config.codeDim : config.hiddenChannels
            guard state.histories[idx].count == pad, state.histories[idx].allSatisfy({ $0.count == expectedC && $0.allSatisfy(\.isFinite) }) else {
                throw .invalidRequestStructure(details: "tiny tts: invalid CPU streaming history at layer \(idx)")
            }
        }
    }

    private func embedRVQ(indices: [[Int]], frames: Int) -> [[Float]] {
        let dim = weights.config.codeDim
        var out = Array(repeating: [Float](repeating: 0.0, count: dim), count: frames)
        for q in 0 ..< weights.config.numQuantizers {
            let table = weights.codebooks[q]; let row = indices[q]
            for t in 0 ..< frames { let base = row[t] * dim; for c in 0 ..< dim { out[t][c] += table[base + c] } }
        }
        return out
    }

    private func causalConv(_ input: [[Float]], weights layer: TinyTTSConv1dWeights, history: [[Float]]) -> (output: [[Float]], nextHistory: [[Float]]) {
        let seq = history + input; let frames = input.count; let pad = layer.kernelSize - 1
        var out = Array(repeating: [Float](repeating: 0.0, count: layer.outChannels), count: frames)
        for t in 0 ..< frames {
            for oc in 0 ..< layer.outChannels {
                var acc = layer.bias[oc]; let wOutBase = oc * layer.kernelSize * layer.inChannels
                for k in 0 ..< layer.kernelSize {
                    let frame = seq[t + k]; let wBase = wOutBase + k * layer.inChannels
                    for ic in 0 ..< layer.inChannels { acc += frame[ic] * layer.weight[wBase + ic] }
                }
                out[t][oc] = acc
            }
        }
        return (out, pad > 0 ? Array(seq.suffix(pad)) : [])
    }
}
