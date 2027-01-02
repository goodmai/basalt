import Foundation

public struct MarlinSoftDecodeOptions: Sendable, Codable, Equatable, Hashable {
    public var topK: Int
    public var temperature: Float
    public var matchEmbeddingRMS: Bool
    public var referenceRMS: Float?
    public var eps: Float

    public init(
        topK: Int = MarlinModelPreset.defaultTopK,
        temperature: Float = MarlinModelPreset.defaultTemperature,
        matchEmbeddingRMS: Bool = true,
        referenceRMS: Float? = nil,
        eps: Float = 1e-12
    ) {
        self.topK = topK
        self.temperature = temperature
        self.matchEmbeddingRMS = matchEmbeddingRMS
        self.referenceRMS = referenceRMS
        self.eps = eps
    }

    public func validated() throws(BasaltError) -> MarlinSoftDecodeOptions {
        guard topK >= 1 else {
            throw .invalidRequestStructure(details: "marlin topK must be >= 1, got \(topK)")
        }
        guard temperature.isFinite, temperature > 0 else {
            throw .invalidRequestStructure(details: "marlin temperature must be finite and > 0, got \(temperature)")
        }
        guard eps.isFinite, eps > 0 else {
            throw .invalidRequestStructure(details: "marlin eps must be finite and > 0, got \(eps)")
        }
        if let referenceRMS, !referenceRMS.isFinite || referenceRMS <= 0 {
            throw .invalidRequestStructure(details: "marlin referenceRMS must be finite and > 0, got \(referenceRMS)")
        }
        return self
    }
}

public struct MarlinLoopedMemoryConfig: Sendable, Codable, Equatable, Hashable {
    public static let minLoops = 1
    public static let maxLoops = 16
    public static let minVirtualSlots = 1
    public static let maxVirtualSlots = 512

    public static let disabled = MarlinLoopedMemoryConfig(loops: 1)

    public var loops: Int
    public var virtualSlots: Int
    public var topK: Int
    public var temperature: Float
    public var matchEmbeddingRMS: Bool
    public var bosCount: Int
    public var boundedThinkingBudget: Int

    public init(
        loops: Int = 1,
        virtualSlots: Int = MarlinModelPreset.defaultVirtualSlots,
        topK: Int = MarlinModelPreset.defaultTopK,
        temperature: Float = MarlinModelPreset.defaultTemperature,
        matchEmbeddingRMS: Bool = true,
        bosCount: Int = 1
    ) {
        self.loops = loops
        self.virtualSlots = virtualSlots
        self.topK = topK
        self.temperature = temperature
        self.matchEmbeddingRMS = matchEmbeddingRMS
        self.bosCount = bosCount
        self.boundedThinkingBudget = MarlinModelPreset.defaultBoundedThinkingBudget
    }

    public init(
        loops: Int,
        virtualSlots: Int = MarlinModelPreset.defaultVirtualSlots,
        softDecode: MarlinSoftDecodeOptions,
        bosCount: Int = 1,
        boundedThinkingBudget: Int = MarlinModelPreset.defaultBoundedThinkingBudget
    ) {
        self.loops = loops
        self.virtualSlots = virtualSlots
        self.topK = softDecode.topK
        self.temperature = softDecode.temperature
        self.matchEmbeddingRMS = softDecode.matchEmbeddingRMS
        self.bosCount = bosCount
        self.boundedThinkingBudget = boundedThinkingBudget
    }

    enum CodingKeys: String, CodingKey {
        case loops
        case virtualSlots = "virtual_slots"
        case topK = "top_k"
        case temperature
        case matchEmbeddingRMS = "match_embedding_rms"
        case bosCount = "bos_count"
        case boundedThinkingBudget = "bounded_thinking_budget"
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.loops = try container.decodeIfPresent(Int.self, forKey: .loops) ?? 1
        self.virtualSlots = try container.decodeIfPresent(Int.self, forKey: .virtualSlots) ?? MarlinModelPreset.defaultVirtualSlots
        self.topK = try container.decodeIfPresent(Int.self, forKey: .topK) ?? MarlinModelPreset.defaultTopK
        self.temperature = try container.decodeIfPresent(Float.self, forKey: .temperature) ?? MarlinModelPreset.defaultTemperature
        self.matchEmbeddingRMS = try container.decodeIfPresent(Bool.self, forKey: .matchEmbeddingRMS) ?? true
        self.bosCount = try container.decodeIfPresent(Int.self, forKey: .bosCount) ?? 1
        self.boundedThinkingBudget = try container.decodeIfPresent(Int.self, forKey: .boundedThinkingBudget) ?? MarlinModelPreset.defaultBoundedThinkingBudget
    }

    public var isActive: Bool {
        loops > 1
    }

    public var softDecodeOptions: MarlinSoftDecodeOptions {
        MarlinSoftDecodeOptions(
            topK: topK,
            temperature: temperature,
            matchEmbeddingRMS: matchEmbeddingRMS
        )
    }

    public func withBoundedThinkingBudget(_ budget: Int) -> MarlinLoopedMemoryConfig {
        var copy = self
        copy.boundedThinkingBudget = budget
        return copy
    }

    public var cacheTag: String {
        guard isActive else { return "marlin:k1" }
        return String(
            format: "marlin:k=%d,m=%d,tk=%d,tau=%.4f,rms=%d,bos=%d",
            loops,
            virtualSlots,
            topK,
            temperature,
            matchEmbeddingRMS ? 1 : 0,
            bosCount
        )
    }

    public func validated() throws(BasaltError) -> MarlinLoopedMemoryConfig {
        guard (Self.minLoops ... Self.maxLoops).contains(loops) else {
            throw .invalidRequestStructure(
                details: "marlin loops must be in \(Self.minLoops)...\(Self.maxLoops), got \(loops)"
            )
        }
        guard (Self.minVirtualSlots ... Self.maxVirtualSlots).contains(virtualSlots) else {
            throw .invalidRequestStructure(
                details: "marlin virtualSlots must be in \(Self.minVirtualSlots)...\(Self.maxVirtualSlots), got \(virtualSlots)"
            )
        }
        _ = try softDecodeOptions.validated()
        guard bosCount >= 0, bosCount <= Int(Int32.max) - virtualSlots else {
            throw .invalidRequestStructure(details: "marlin bosCount \(bosCount) + virtualSlots \(virtualSlots) out of Int32 bounds")
        }
        guard boundedThinkingBudget >= 0 else {
            throw .invalidRequestStructure(
                details: "marlin boundedThinkingBudget must be >= 0, got \(boundedThinkingBudget)"
            )
        }
        return self
    }
}

public struct MarlinLoopTelemetry: Sendable, Codable, Equatable {
    public let loopsExecuted: Int
    public let virtualSlots: Int
    public let promptTokens: Int
    public let effectivePrefixLength: Int
    public let referenceEmbeddingRMS: Float?
    public let lastSlotRMS: Float?

    public var stockBypass: Bool {
        loopsExecuted <= 1 && virtualSlots == 0
    }

    public init(
        loopsExecuted: Int,
        virtualSlots: Int,
        promptTokens: Int,
        effectivePrefixLength: Int,
        referenceEmbeddingRMS: Float? = nil,
        lastSlotRMS: Float? = nil
    ) {
        self.loopsExecuted = loopsExecuted
        self.virtualSlots = virtualSlots
        self.promptTokens = promptTokens
        self.effectivePrefixLength = effectivePrefixLength
        self.referenceEmbeddingRMS = referenceEmbeddingRMS
        self.lastSlotRMS = lastSlotRMS
    }
}

public enum MarlinModelPreset: String, Sendable, Codable, Equatable, CaseIterable {
    case marlin4B = "marlin-4b"
    case marlin9B = "marlin-9b"
    case marlin4BDory = "marlin-4b-dory"

    public static let defaultSystemPrompt = "Think concisely and directly inside <think>. Give a clear final answer."
    public static let defaultBoundedThinkingBudget = 512
    public static let defaultLoops = 4
    public static let defaultVirtualSlots = 8
    public static let defaultTopK = 128
    public static let defaultTemperature: Float = 1.0
    public static let upstreamRevision = "92fcf688d3b65357bf94021405d896c50af8ff53"

    public var repoID: String {
        switch self {
        case .marlin4B: "SimeronAI/Marlin-4B"
        case .marlin9B: "SimeronAI/Marlin-9B"
        case .marlin4BDory: "SimeronAI/Marlin-4B-Dory"
        }
    }

    public var modelType: String {
        self == .marlin4BDory ? Dory2Configuration.defaultModelType : "qwen3_5_text"
    }

    public var architecture: String {
        self == .marlin4BDory ? Dory2Configuration.architectureName : "Qwen3_5ForCausalLM"
    }

    public var numHiddenLayers: Int { self == .marlin4BDory ? 52 : 32 }
    public var linearAttentionLayers: Int { self == .marlin4BDory ? 23 : 24 }
    public var fullAttentionLayers: Int { self == .marlin4BDory ? 6 : 8 }
    public var vocabSize: Int { self == .marlin4BDory ? 131_072 : 248_320 }
    public var maxPositionEmbeddings: Int { 262_144 }
    public var mtpNumHiddenLayers: Int { self == .marlin4BDory ? 0 : 1 }
    public var tieWordEmbeddings: Bool { self == .marlin4B }
    public var eosTokenID: Int { self == .marlin4BDory ? 11 : 248_044 }
    public var systemPrompt: String { Self.defaultSystemPrompt }
    public var boundedThinkingBudget: Int { Self.defaultBoundedThinkingBudget }

    public var hiddenSize: Int {
        switch self {
        case .marlin4B: 2560
        case .marlin9B: 4096
        case .marlin4BDory: 3072
        }
    }

    public func defaultConfig(
        loops: Int = MarlinModelPreset.defaultLoops,
        virtualSlots: Int = MarlinModelPreset.defaultVirtualSlots
    ) -> MarlinLoopedMemoryConfig {
        MarlinLoopedMemoryConfig(
            loops: loops,
            virtualSlots: virtualSlots,
            softDecode: MarlinSoftDecodeOptions(
                topK: Self.defaultTopK,
                temperature: Self.defaultTemperature,
                matchEmbeddingRMS: true
            ),
            bosCount: 1,
            boundedThinkingBudget: boundedThinkingBudget
        )
    }

    public static func detect(modelID: String) -> MarlinModelPreset? {
        let lower = modelID.lowercased()
        if lower.contains("marlin-4b-dory") || lower.contains("marlin_4b_dory") {
            return .marlin4BDory
        }
        if lower.contains("marlin-4b") || lower.contains("marlin_4b") {
            return .marlin4B
        }
        if lower.contains("marlin-9b") || lower.contains("marlin_9b") {
            return .marlin9B
        }
        return nil
    }
}

extension MarlinModelPreset {
    public static func cpuReferenceEmbeddingRMS(
        embeddings: [[Float]],
        eps: Float = 1e-12
    ) throws(BasaltError) -> Float {
        guard !embeddings.isEmpty, let dim = embeddings.first?.count, dim > 0 else {
            throw .invalidRequestStructure(details: "marlin cpuReferenceEmbeddingRMS requires non-empty [V, D] embeddings")
        }
        guard eps.isFinite, eps > 0 else {
            throw .invalidRequestStructure(details: "marlin eps must be finite and > 0")
        }
        var rmsSum: Double = 0
        for row in embeddings {
            guard row.count == dim else {
                throw .invalidRequestStructure(details: "marlin cpuReferenceEmbeddingRMS found ragged embedding row")
            }
            var sqSum: Double = 0
            for v in row {
                let d = Double(v)
                sqSum += d * d
            }
            let meanSq = sqSum / Double(dim)
            rmsSum += sqrt(max(meanSq, Double(eps)))
        }
        return Float(rmsSum / Double(embeddings.count))
    }

    public static func cpuSoftDecodeTopK(
        hidden: [Float],
        outputWeights: [[Float]],
        inputEmbeddings: [[Float]],
        options: MarlinSoftDecodeOptions = MarlinSoftDecodeOptions()
    ) throws(BasaltError) -> [Float] {
        _ = try options.validated()
        let vocabSize = outputWeights.count
        let dim = hidden.count
        guard vocabSize > 0, dim > 0, inputEmbeddings.count == vocabSize else {
            throw .invalidRequestStructure(details: "marlin cpuSoftDecodeTopK shape mismatch")
        }
        var logits = [Float](repeating: 0, count: vocabSize)
        for v in 0 ..< vocabSize {
            let row = outputWeights[v]
            guard row.count == dim else {
                throw .invalidRequestStructure(details: "marlin outputWeights row \(v) dim mismatch")
            }
            var dot: Double = 0
            for d in 0 ..< dim {
                dot += Double(hidden[d]) * Double(row[d])
            }
            logits[v] = Float(dot)
        }
        return try cpuSoftDecodeTopK(logits: logits, inputEmbeddings: inputEmbeddings, options: options)
    }

    public static func cpuSoftDecodeTopK(
        logits: [Float],
        inputEmbeddings: [[Float]],
        options: MarlinSoftDecodeOptions = MarlinSoftDecodeOptions()
    ) throws(BasaltError) -> [Float] {
        let valid = try options.validated()
        let vocabSize = logits.count
        guard vocabSize > 0, inputEmbeddings.count == vocabSize, let dim = inputEmbeddings.first?.count, dim > 0 else {
            throw .invalidRequestStructure(details: "marlin cpuSoftDecodeTopK logits/embeddings mismatch")
        }
        guard inputEmbeddings.allSatisfy({ $0.count == dim }) else {
            throw .invalidRequestStructure(details: "marlin inputEmbeddings contains ragged row")
        }
        guard logits.allSatisfy(\.isFinite) else {
            throw .nonFiniteLogits
        }
        let kEff = min(valid.topK, vocabSize)
        let ranked = (0 ..< vocabSize).sorted { lhs, rhs in
            logits[lhs] != logits[rhs] ? logits[lhs] > logits[rhs] : lhs < rhs
        }
        let topIndices = ranked.prefix(kEff)
        let invTau = 1.0 / Double(valid.temperature)
        var maxScaled = -Double.infinity
        for idx in topIndices {
            maxScaled = max(maxScaled, Double(logits[idx]) * invTau)
        }
        var weights = [Double]()
        weights.reserveCapacity(kEff)
        var weightSum: Double = 0
        for idx in topIndices {
            let w = exp(Double(logits[idx]) * invTau - maxScaled)
            weights.append(w)
            weightSum += w
        }
        guard weightSum.isFinite, weightSum > 0 else {
            throw .nonFiniteLogits
        }
        var z = [Double](repeating: 0, count: dim)
        for (pos, idx) in topIndices.enumerated() {
            let prob = weights[pos] / weightSum
            let embRow = inputEmbeddings[idx]
            for d in 0 ..< dim {
                z[d] += prob * Double(embRow[d])
            }
        }
        guard z.allSatisfy(\.isFinite) else {
            throw .nonFiniteLogits
        }
        if valid.matchEmbeddingRMS {
            let refRMS: Double
            if let explicit = valid.referenceRMS {
                refRMS = Double(explicit)
            } else {
                refRMS = Double(try cpuReferenceEmbeddingRMS(embeddings: inputEmbeddings, eps: valid.eps))
            }
            let meanSq = z.reduce(0.0) { $0 + $1 * $1 } / Double(dim)
            let scale = refRMS / sqrt(max(meanSq, Double(valid.eps)))
            for d in 0 ..< dim { z[d] *= scale }
        }
        return z.map(Float.init)
    }
}

extension MarlinModelPreset {
    public static func cpuInjectVirtualPrefix(
        promptEmbeds: [[Float]],
        memorySlots: [[Float]],
        bosCount: Int = 1,
        attentionMask: [Int]? = nil,
        leftPadding: Bool = false
    ) throws(BasaltError) -> (embeddings: [[Float]], attentionMask: [Int]?) {
        let promptLen = promptEmbeds.count
        let slotCount = memorySlots.count
        guard promptLen > 0, slotCount > 0, bosCount >= 0 else {
            throw .invalidRequestStructure(details: "marlin cpuInjectVirtualPrefix invalid lengths or bosCount")
        }
        let dim = promptEmbeds[0].count
        guard dim > 0, promptEmbeds.allSatisfy({ $0.count == dim }), memorySlots.allSatisfy({ $0.count == dim }) else {
            throw .invalidRequestStructure(details: "marlin cpuInjectVirtualPrefix hidden dim mismatch")
        }
        if let mask = attentionMask, mask.count != promptLen {
            throw .invalidRequestStructure(details: "marlin cpuInjectVirtualPrefix mask length mismatch")
        }
        let padLen = (leftPadding ? attentionMask?.prefix(while: { $0 <= 0 }).count : nil) ?? 0
        let insertAt = padLen + min(bosCount, promptLen - padLen)
        let outEmbeds = Array(promptEmbeds[..<insertAt]) + memorySlots + Array(promptEmbeds[insertAt...])
        let outMask = attentionMask.map { mask in
            Array(mask[..<insertAt]) + Array(repeating: 1, count: slotCount) + Array(mask[insertAt...])
        }
        return (outEmbeds, outMask)
    }

    public static func cpuOverwriteRegisterSlots(
        currentPrefix: [[Float]],
        newSlots: [[Float]],
        bosCount: Int = 1,
        attentionMask: [Int]? = nil,
        leftPadding: Bool = false
    ) throws(BasaltError) -> [[Float]] {
        let prefixLen = currentPrefix.count
        let slotCount = newSlots.count
        guard prefixLen > 0, slotCount > 0, bosCount >= 0, prefixLen >= slotCount else {
            throw .invalidRequestStructure(details: "marlin cpuOverwriteRegisterSlots invalid prefix or slot count")
        }
        let dim = currentPrefix[0].count
        guard dim > 0, currentPrefix.allSatisfy({ $0.count == dim }), newSlots.allSatisfy({ $0.count == dim }) else {
            throw .invalidRequestStructure(details: "marlin cpuOverwriteRegisterSlots hidden dim mismatch")
        }
        if let mask = attentionMask, mask.count != prefixLen {
            throw .invalidRequestStructure(details: "marlin cpuOverwriteRegisterSlots mask length mismatch")
        }
        let slotStart: Int
        if leftPadding, let mask = attentionMask {
            let limit = prefixLen - slotCount
            let padLen = min(mask.prefix(while: { $0 <= 0 }).count, limit)
            slotStart = padLen + min(bosCount, limit - padLen)
        } else {
            guard bosCount <= prefixLen - slotCount else {
                throw .invalidRequestStructure(
                    details: "marlin cpuOverwriteRegisterSlots prefix length \(prefixLen) < bosCount \(bosCount) + slots \(slotCount)"
                )
            }
            slotStart = bosCount
        }
        var updated = currentPrefix
        for idx in 0 ..< slotCount {
            updated[slotStart + idx] = newSlots[idx]
        }
        return updated
    }
}

public struct MarlinExecutionModeState: Sendable, Equatable {
    public var fwemEnabled = false
    public var explicitMTP = false
    public var explicitDFlash = false
    public var explicitBatchSlots = 1
    public var explicitSpeculativeLookup = false
    public var dllmEnabled = false
    public var ringShards: Int? = nil
    public var pagedKVEnabled = false
    public var lastKVRetentionEnabled = false

    public init() {}

    public func validate(marlin: MarlinLoopedMemoryConfig?) throws(BasaltError) {
        guard let marlin, marlin.isActive else { return }
        let conflicts: [(Bool, String)] = [
            (fwemEnabled, "explicit FWEM (--fwem-adapter)"),
            (explicitMTP || explicitDFlash, "explicit MTP or DFlash drafting"),
            (explicitBatchSlots > 1, "batched decode (--batch-slots > 1)"),
            (explicitSpeculativeLookup, "explicit speculative lookup"),
            (dllmEnabled, "masked diffusion decoding (--experimental-dllm)"),
            (ringShards != nil, "ring attention (--experimental-ring-attention)"),
            (pagedKVEnabled, "paged KV (--experimental-paged-kv)"),
            (lastKVRetentionEnabled, "LastKV retention"),
        ]
        if let hit = conflicts.first(where: { $0.0 }) {
            throw .invalidRequestStructure(
                details: "marlin looped prefill (loops > 1) cannot be combined with \(hit.1)"
            )
        }
    }
}

extension GenerationRequest {
    public func applyingMarlinThinkingBudget(
        _ marlin: MarlinLoopedMemoryConfig?,
        defaultReasoningEffort: String? = nil,
        reservesThinking: Bool = false
    ) -> GenerationRequest {
        guard let marlin, marlin.boundedThinkingBudget > 0, thinkingBudget == nil else {
            return self
        }
        let effectiveEffort = reasoningEffort ?? defaultReasoningEffort
        let disabled = enableThinking == false || ReasoningPolicy(rawValue: effectiveEffort) == .disabled
        guard !disabled else { return self }
        var copy = self
        if let limit = maxTokens, answerTokenLimit == nil, !reservesThinking {
            let available = limit - Self.thinkingAnswerReserve(maxTokens: limit) - Self.thinkingTransitionHeadroom
            guard available > 0 else { return self }
            copy.thinkingBudget = min(marlin.boundedThinkingBudget, available)
            return copy
        }
        if let limit = maxTokens, let answer = answerTokenLimit {
            let available = limit - answer - Self.thinkingTransitionHeadroom
            guard available > 0 else { return self }
            copy.thinkingBudget = min(marlin.boundedThinkingBudget, available)
            return copy
        }
        copy.thinkingBudget = marlin.boundedThinkingBudget
        return copy
    }
}
