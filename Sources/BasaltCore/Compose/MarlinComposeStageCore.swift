import Foundation

public struct MarlinComposeStageSpec: Sendable, Codable, Equatable, Hashable {
    public var model: String
    public var preset: MarlinModelPreset?
    public var loops: Int
    public var virtualSlots: Int
    public var boundedThinkingBudget: Int
    public var topK: Int
    public var temperature: Float
    public var subspanQuery: String?
    public var bosCount: Int
    public var matchEmbeddingRMS: Bool

    public init(
        model: String,
        preset: MarlinModelPreset? = nil,
        loops: Int = MarlinModelPreset.defaultLoops,
        virtualSlots: Int = MarlinModelPreset.defaultVirtualSlots,
        boundedThinkingBudget: Int = MarlinModelPreset.defaultBoundedThinkingBudget,
        subspanQuery: String? = nil
    ) {
        self.model = model
        self.preset = preset
        self.loops = loops
        self.virtualSlots = virtualSlots
        self.boundedThinkingBudget = boundedThinkingBudget
        self.topK = MarlinModelPreset.defaultTopK
        self.temperature = MarlinModelPreset.defaultTemperature
        self.subspanQuery = subspanQuery
        self.bosCount = 1
        self.matchEmbeddingRMS = true
    }

    public static func forPreset(
        _ preset: MarlinModelPreset,
        loops: Int = MarlinModelPreset.defaultLoops,
        virtualSlots: Int = MarlinModelPreset.defaultVirtualSlots,
        boundedThinkingBudget: Int = MarlinModelPreset.defaultBoundedThinkingBudget,
        subspanQuery: String? = nil
    ) -> MarlinComposeStageSpec {
        MarlinComposeStageSpec(
            model: preset.repoID,
            preset: preset,
            loops: loops,
            virtualSlots: virtualSlots,
            boundedThinkingBudget: boundedThinkingBudget,
            subspanQuery: subspanQuery
        )
    }

    public enum CodingKeys: String, CodingKey {
        case model
        case preset
        case loops
        case virtualSlots = "virtual_slots"
        case boundedThinkingBudget = "bounded_thinking_budget"
        case topK = "top_k"
        case temperature
        case subspanQuery = "subspan_query"
        case bosCount = "bos_count"
        case matchEmbeddingRMS = "match_embedding_rms"
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.model = try container.decode(String.self, forKey: .model)
        if let rawPreset = try container.decodeIfPresent(String.self, forKey: .preset) {
            guard let parsed = MarlinComposeStageCore.parsePreset(rawPreset) else {
                throw DecodingError.dataCorruptedError(
                    forKey: .preset,
                    in: container,
                    debugDescription: "unknown marlin preset '\(rawPreset)'; expected marlin4B, marlin9B, or marlin4BDory"
                )
            }
            self.preset = parsed
        } else {
            self.preset = nil
        }
        self.loops = try container.decodeIfPresent(Int.self, forKey: .loops) ?? MarlinModelPreset.defaultLoops
        self.virtualSlots = try container.decodeIfPresent(Int.self, forKey: .virtualSlots) ?? MarlinModelPreset.defaultVirtualSlots
        self.boundedThinkingBudget = try container.decodeIfPresent(Int.self, forKey: .boundedThinkingBudget) ?? MarlinModelPreset.defaultBoundedThinkingBudget
        self.topK = try container.decodeIfPresent(Int.self, forKey: .topK) ?? MarlinModelPreset.defaultTopK
        self.temperature = try container.decodeIfPresent(Float.self, forKey: .temperature) ?? MarlinModelPreset.defaultTemperature
        self.subspanQuery = try container.decodeIfPresent(String.self, forKey: .subspanQuery)
        self.bosCount = try container.decodeIfPresent(Int.self, forKey: .bosCount) ?? 1
        self.matchEmbeddingRMS = try container.decodeIfPresent(Bool.self, forKey: .matchEmbeddingRMS) ?? true
    }

    public func withSampling(
        topK: Int,
        temperature: Float,
        matchEmbeddingRMS: Bool = true
    ) -> MarlinComposeStageSpec {
        var copy = self
        copy.topK = topK
        copy.temperature = temperature
        copy.matchEmbeddingRMS = matchEmbeddingRMS
        return copy
    }

    public func withBosCount(_ count: Int) -> MarlinComposeStageSpec {
        var copy = self
        copy.bosCount = count
        return copy
    }

    public var issues: [ComposeSpec.Issue] {
        MarlinComposeStageCore.validate(self)
    }

    public func validated() throws(BasaltError) -> MarlinComposeStageSpec {
        if let first = issues.first {
            throw .invalidRequestStructure(details: "\(first.path): \(first.message)")
        }
        return self
    }

    public func toLoopedMemoryConfig() throws(BasaltError) -> MarlinLoopedMemoryConfig {
        let valid = try validated()
        let config = MarlinLoopedMemoryConfig(
            loops: valid.loops,
            virtualSlots: valid.virtualSlots,
            softDecode: MarlinSoftDecodeOptions(
                topK: valid.topK,
                temperature: valid.temperature,
                matchEmbeddingRMS: valid.matchEmbeddingRMS
            ),
            bosCount: valid.bosCount,
            boundedThinkingBudget: valid.boundedThinkingBudget
        )
        return try config.validated()
    }
}

public struct MarlinComposeStagePlan: Sendable, Codable, Equatable {
    public let model: String
    public let resolvedPreset: MarlinModelPreset?
    public let memoryConfig: MarlinLoopedMemoryConfig
    public let systemPrompt: String
    public let subspanQuery: String?

    public init(
        model: String,
        resolvedPreset: MarlinModelPreset?,
        memoryConfig: MarlinLoopedMemoryConfig,
        systemPrompt: String,
        subspanQuery: String?
    ) {
        self.model = model
        self.resolvedPreset = resolvedPreset
        self.memoryConfig = memoryConfig
        self.systemPrompt = systemPrompt
        self.subspanQuery = subspanQuery
    }

    public enum CodingKeys: String, CodingKey {
        case model
        case resolvedPreset = "resolved_preset"
        case memoryConfig = "memory_config"
        case systemPrompt = "system_prompt"
        case subspanQuery = "subspan_query"
    }

    public var isSilentReasoningActive: Bool {
        memoryConfig.isActive
    }

    public var cacheTag: String {
        memoryConfig.cacheTag
    }
}

public enum MarlinComposeStageCore: Sendable {
    public static let sectionName = "marlin"
    public static let maxThinkingBudget = MarlinModelPreset.marlin4B.maxPositionEmbeddings
    public static let validPresetAliases: [String] = [
        "marlin4B",
        "marlin9B",
        "marlin4BDory",
        "marlin-4b",
        "marlin-9b",
        "marlin-4b-dory",
    ]

    public static func parsePreset(_ raw: String) -> MarlinModelPreset? {
        let normalized = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        switch normalized {
        case "marlin4b", "marlin-4b", "marlin_4b", "simeronai/marlin-4b":
            return .marlin4B
        case "marlin9b", "marlin-9b", "marlin_9b", "simeronai/marlin-9b":
            return .marlin9B
        case "marlin4bdory", "marlin-4b-dory", "marlin_4b_dory", "simeronai/marlin-4b-dory":
            return .marlin4BDory
        default:
            return nil
        }
    }

    public static func validate(
        _ stage: MarlinComposeStageSpec,
        declaredModels: Set<String>? = nil
    ) -> [ComposeSpec.Issue] {
        validateIdentity(stage, declaredModels: declaredModels)
            + validateLoopBounds(stage)
            + validateSampling(stage)
    }

    public static func plan(
        _ stage: MarlinComposeStageSpec,
        declaredModels: Set<String>? = nil
    ) throws(BasaltError) -> MarlinComposeStagePlan {
        let issues = validate(stage, declaredModels: declaredModels)
        if let first = issues.first {
            throw .invalidRequestStructure(details: "\(first.path): \(first.message)")
        }
        let memoryConfig = try stage.toLoopedMemoryConfig()
        let trimmedModel = stage.model.trimmingCharacters(in: .whitespacesAndNewlines)
        let resolvedPreset = stage.preset ?? MarlinModelPreset.detect(modelID: trimmedModel)
        let trimmedQuery = stage.subspanQuery?.trimmingCharacters(in: .whitespacesAndNewlines)
        return MarlinComposeStagePlan(
            model: trimmedModel,
            resolvedPreset: resolvedPreset,
            memoryConfig: memoryConfig,
            systemPrompt: resolvedPreset?.systemPrompt ?? MarlinModelPreset.defaultSystemPrompt,
            subspanQuery: trimmedQuery
        )
    }

    private static func validateIdentity(
        _ stage: MarlinComposeStageSpec,
        declaredModels: Set<String>?
    ) -> [ComposeSpec.Issue] {
        var out: [ComposeSpec.Issue] = []
        let trimmedModel = stage.model.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmedModel.isEmpty {
            out.append(ComposeSpec.Issue("marlin.model", "must be a non-empty model identifier"))
        } else if let declaredModels, !declaredModels.contains(trimmedModel) {
            out.append(ComposeSpec.Issue("marlin.model", "model '\(trimmedModel)' is not declared in models"))
        }
        if let query = stage.subspanQuery, query.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            out.append(ComposeSpec.Issue("marlin.subspan_query", "must not be empty or whitespace when provided"))
        }
        return out
    }

    private static func validateLoopBounds(_ stage: MarlinComposeStageSpec) -> [ComposeSpec.Issue] {
        var out: [ComposeSpec.Issue] = []
        let loopRange = MarlinLoopedMemoryConfig.minLoops ... MarlinLoopedMemoryConfig.maxLoops
        if !loopRange.contains(stage.loops) {
            out.append(ComposeSpec.Issue("marlin.loops", "must be in \(loopRange)"))
        }
        let slotRange = MarlinLoopedMemoryConfig.minVirtualSlots ... MarlinLoopedMemoryConfig.maxVirtualSlots
        if !slotRange.contains(stage.virtualSlots) {
            out.append(ComposeSpec.Issue("marlin.virtual_slots", "must be in \(slotRange)"))
        }
        if stage.boundedThinkingBudget < 0 || stage.boundedThinkingBudget > maxThinkingBudget {
            out.append(ComposeSpec.Issue("marlin.bounded_thinking_budget", "must be in 0...\(maxThinkingBudget)"))
        }
        let clampedSlots = min(max(stage.virtualSlots, 0), Int(Int32.max))
        if stage.bosCount < 0 || stage.bosCount > Int(Int32.max) - clampedSlots {
            out.append(ComposeSpec.Issue("marlin.bos_count", "must be in 0...\(Int(Int32.max) - clampedSlots)"))
        }
        return out
    }

    private static func validateSampling(_ stage: MarlinComposeStageSpec) -> [ComposeSpec.Issue] {
        var out: [ComposeSpec.Issue] = []
        if stage.topK < 1 {
            out.append(ComposeSpec.Issue("marlin.top_k", "must be >= 1"))
        }
        if !stage.temperature.isFinite || stage.temperature <= 0 {
            out.append(ComposeSpec.Issue("marlin.temperature", "must be finite and > 0"))
        }
        return out
    }
}
