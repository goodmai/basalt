import Foundation

public enum HFEModality: String, Sendable, Codable, Equatable, CaseIterable {
    case text
    case image
}

public enum HFEModalityFilter: String, Sendable, Codable, Equatable, CaseIterable {
    case all
    case text
    case image

    public func matches(_ modality: HFEModality) -> Bool {
        switch self {
        case .all: true
        case .text: modality == .text
        case .image: modality == .image
        }
    }
}

public enum HFEGradingKind: String, Sendable, Codable, Equatable, CaseIterable {
    case exactMatch = "exact_match"
    case numeric
    case orderedList = "ordered_list"
    case normalizedText = "normalized_text"
    case llmJudge = "llm_judge"
}

public enum HFECompletenessStatus: String, Sendable, Codable, Equatable {
    case fullOfficial = "full_official"
    case textOnlyOfficial = "text_only_official"
    case imageOnlyOfficial = "image_only_official"
    case partialSubset = "partial_subset"

    public var isOfficialFull: Bool { self == .fullOfficial }
}

public struct HFEPromptItem: Sendable, Codable, Equatable {
    public var promptID: String
    public var familyID: String
    public var variantIndex: Int
    public var modality: HFEModality
    public var capability: String
    public var prompt: String
    public var expectedAnswer: String
    public var imagePath: String?
    public var gradingKind: HFEGradingKind
    public var rubric: String?
    public var acceptedAliases: [String]

    public init(
        promptID: String,
        familyID: String,
        prompt: String,
        expectedAnswer: String,
        modality: HFEModality = .text,
        capability: String = "general"
    ) {
        self.promptID = promptID
        self.familyID = familyID
        self.variantIndex = 0
        self.modality = modality
        self.capability = capability
        self.prompt = prompt
        self.expectedAnswer = expectedAnswer
        self.imagePath = nil
        self.gradingKind = .normalizedText
        self.rubric = nil
        self.acceptedAliases = []
    }

    enum CodingKeys: String, CodingKey {
        case promptID = "prompt_id"
        case familyID = "family_id"
        case variantIndex = "variant_index"
        case modality
        case capability
        case prompt
        case expectedAnswer = "expected_answer"
        case imagePath = "image_path"
        case gradingKind = "grading_kind"
        case rubric
        case acceptedAliases = "accepted_aliases"
    }
}

public struct HFEFamily: Sendable, Codable, Equatable {
    public var familyID: String
    public var modality: HFEModality
    public var capability: String
    public var variants: [HFEPromptItem]

    public init(familyID: String, modality: HFEModality, capability: String, variants: [HFEPromptItem]) {
        self.familyID = familyID
        self.modality = modality
        self.capability = capability
        self.variants = variants
    }
}

public struct HFEDrawResult: Sendable, Codable, Equatable {
    public var promptID: String
    public var familyID: String
    public var variantIndex: Int
    public var modality: HFEModality
    public var capability: String
    public var drawIndex: Int
    public var seed: UInt64
    public var rawResponse: String
    public var finalAnswer: String
    public var reasoningTrace: String?
    public var passed: Bool
    public var gradeSource: String
    public var latencyMs: Double
    public var ttftMs: Double?
    public var promptTokens: Int
    public var completionTokens: Int

    public init(
        promptID: String,
        familyID: String,
        modality: HFEModality = .text,
        drawIndex: Int,
        seed: UInt64,
        passed: Bool
    ) {
        self.promptID = promptID
        self.familyID = familyID
        self.variantIndex = 0
        self.modality = modality
        self.capability = "general"
        self.drawIndex = drawIndex
        self.seed = seed
        self.rawResponse = ""
        self.finalAnswer = ""
        self.reasoningTrace = nil
        self.passed = passed
        self.gradeSource = "deterministic"
        self.latencyMs = 0
        self.ttftMs = nil
        self.promptTokens = 0
        self.completionTokens = 0
    }

    enum CodingKeys: String, CodingKey {
        case promptID = "prompt_id"
        case familyID = "family_id"
        case variantIndex = "variant_index"
        case modality, capability
        case drawIndex = "draw_index"
        case seed
        case rawResponse = "raw_response"
        case finalAnswer = "final_answer"
        case reasoningTrace = "reasoning_trace"
        case passed
        case gradeSource = "grade_source"
        case latencyMs = "latency_ms"
        case ttftMs = "ttft_ms"
        case promptTokens = "prompt_tokens"
        case completionTokens = "completion_tokens"
    }
}

public struct HFEPromptScore: Sendable, Codable, Equatable {
    public var promptID: String
    public var familyID: String
    public var variantIndex: Int
    public var modality: HFEModality
    public var capability: String
    public var drawCount: Int
    public var successCount: Int
    public var passPowK: Double
    public var passAtK: Double

    enum CodingKeys: String, CodingKey {
        case promptID = "prompt_id"
        case familyID = "family_id"
        case variantIndex = "variant_index"
        case modality, capability
        case drawCount = "draw_count"
        case successCount = "success_count"
        case passPowK = "pass_pow_k"
        case passAtK = "pass_at_k"
    }
}

public struct HFEFamilyScore: Sendable, Codable, Equatable {
    public var familyID: String
    public var modality: HFEModality
    public var capability: String
    public var variantCount: Int
    public var passPowK: Double
    public var passAtK: Double
    public var reliabilityGap: Double
    public var meanPromptPassPowK: Double
    public var meanPromptPassAtK: Double
    public var promptScores: [HFEPromptScore]

    enum CodingKeys: String, CodingKey {
        case familyID = "family_id"
        case modality, capability
        case variantCount = "variant_count"
        case passPowK = "pass_pow_k"
        case passAtK = "pass_at_k"
        case reliabilityGap = "reliability_gap"
        case meanPromptPassPowK = "mean_prompt_pass_pow_k"
        case meanPromptPassAtK = "mean_prompt_pass_at_k"
        case promptScores = "prompt_scores"
    }
}

public struct HFECapabilityScore: Sendable, Codable, Equatable {
    public var capability: String
    public var familyCount: Int
    public var promptCount: Int
    public var familyPassPowK: Double
    public var familyPassAtK: Double
    public var reliabilityGap: Double

    enum CodingKeys: String, CodingKey {
        case capability
        case familyCount = "family_count"
        case promptCount = "prompt_count"
        case familyPassPowK = "family_pass_pow_k"
        case familyPassAtK = "family_pass_at_k"
        case reliabilityGap = "reliability_gap"
    }
}

public struct HFEScorecard: Sendable, Codable, Equatable {
    public var k: Int
    public var drawsPerPrompt: Int
    public var totalFamilies: Int
    public var totalPrompts: Int
    public var totalDraws: Int
    public var textPrompts: Int
    public var imagePrompts: Int
    public var familyPassPow4: Double
    public var familyPassAt4: Double
    public var reliabilityGap: Double
    public var promptPassPow4: Double
    public var promptPassAt4: Double
    public var textFamilyPassPow4: Double?
    public var textFamilyPassAt4: Double?
    public var imageFamilyPassPow4: Double?
    public var imageFamilyPassAt4: Double?
    public var textPromptPassPow4: Double?
    public var imagePromptPassPow4: Double?
    public var completeness: HFECompletenessStatus
    public var subsetTag: String
    public var capabilities: [HFECapabilityScore]
    public var families: [HFEFamilyScore]

    enum CodingKeys: String, CodingKey {
        case k
        case drawsPerPrompt = "draws_per_prompt"
        case totalFamilies = "total_families"
        case totalPrompts = "total_prompts"
        case totalDraws = "total_draws"
        case textPrompts = "text_prompts"
        case imagePrompts = "image_prompts"
        case familyPassPow4 = "family_pass_pow4"
        case familyPassAt4 = "family_pass_at4"
        case reliabilityGap = "reliability_gap"
        case promptPassPow4 = "prompt_pass_pow4"
        case promptPassAt4 = "prompt_pass_at4"
        case textFamilyPassPow4 = "text_family_pass_pow4"
        case textFamilyPassAt4 = "text_family_pass_at4"
        case imageFamilyPassPow4 = "image_family_pass_pow4"
        case imageFamilyPassAt4 = "image_family_pass_at4"
        case textPromptPassPow4 = "text_prompt_pass_pow4"
        case imagePromptPassPow4 = "image_prompt_pass_pow4"
        case completeness
        case subsetTag = "subset_tag"
        case capabilities
        case families
    }
}

public enum HFEBenchmarkCore {
    public static let officialPromptCount = 544
    public static let officialFamilyCount = 136
    public static let officialVariantsPerFamily = 4
    public static let officialTextPromptCount = 228
    public static let officialTextFamilyCount = 57
    public static let officialImagePromptCount = 316
    public static let officialImageFamilyCount = 79
    public static let officialDefaultDraws = 6
    public static let officialPassK = 4
    public static let officialDefaultTemperature = 1.0

    public static func binomial(_ n: Int, _ k: Int) -> Double {
        guard n >= 0, k >= 0, k <= n else { return 0.0 }
        let m = min(k, n - k)
        if m == 0 { return 1.0 }
        var acc = 1.0
        for step in 1 ... m {
            acc = (acc * Double(n - m + step)) / Double(step)
        }
        return acc
    }

    public static func promptPassPow(successes c: Int, draws n: Int, k: Int = officialPassK) -> Double {
        guard k > 0, n >= k else { return 0.0 }
        let clamped = max(0, min(n, c))
        guard clamped >= k else { return 0.0 }
        let denom = binomial(n, k)
        guard denom > 0, denom.isFinite else { return 0.0 }
        return binomial(clamped, k) / denom
    }

    public static func promptPassAt(successes c: Int, draws n: Int, k: Int = officialPassK) -> Double {
        guard k > 0, n >= k else { return 0.0 }
        let clamped = max(0, min(n, c))
        let failures = n - clamped
        if failures < k { return 1.0 }
        let denom = binomial(n, k)
        guard denom > 0, denom.isFinite else { return 0.0 }
        return max(0.0, min(1.0, 1.0 - (binomial(failures, k) / denom)))
    }

    public static func drawSeed(baseSeed: UInt64, promptIndex: Int, drawIndex: Int) -> UInt64 {
        var x = baseSeed &+ 0x9E37_79B9_7F4A_7C15
        x ^= UInt64(bitPattern: Int64(promptIndex)) &* 0xBF58_476D_1CE4_E5B9
        x = (x ^ (x >> 30)) &* 0xBF58_476D_1CE4_E5B9
        x ^= UInt64(bitPattern: Int64(drawIndex)) &* 0x94D0_49BB_1331_11EB
        x = (x ^ (x >> 27)) &* 0x94D0_49BB_1331_11EB
        return (x ^ (x >> 31)) & UInt64(Int64.max)
    }

    public static func groupFamilies(_ prompts: [HFEPromptItem]) -> [HFEFamily] {
        let grouped = Dictionary(grouping: prompts, by: \.familyID)
        return grouped.keys.sorted().compactMap { fid in
            guard let items = grouped[fid], !items.isEmpty else { return nil }
            let sorted = items.sorted { lhs, rhs in
                if lhs.variantIndex != rhs.variantIndex { return lhs.variantIndex < rhs.variantIndex }
                return lhs.promptID < rhs.promptID
            }
            let modality: HFEModality = sorted.contains(where: { $0.modality == .image }) ? .image : .text
            return HFEFamily(
                familyID: fid,
                modality: modality,
                capability: sorted[0].capability,
                variants: sorted
            )
        }
    }

    public static func score(
        draws: [HFEDrawResult],
        k: Int = officialPassK,
        expectedDrawsPerPrompt: Int? = nil,
        explicitSubsetTag: String? = nil
    ) -> HFEScorecard {
        let promptScores = buildPromptScores(draws: draws, k: k)
        let familyScores = buildFamilyScores(promptScores: promptScores)
        let capabilities = buildCapabilityScores(familyScores: familyScores)
        let drawsPerPrompt = expectedDrawsPerPrompt ?? promptScores.map(\.drawCount).min() ?? 0
        let textPrompts = promptScores.filter { $0.modality == .text }
        let imagePrompts = promptScores.filter { $0.modality == .image }
        let textFamilies = familyScores.filter { $0.modality == .text }
        let imageFamilies = familyScores.filter { $0.modality == .image }
        let completeness = classifyCompleteness(
            families: familyScores,
            prompts: promptScores,
            drawsPerPrompt: drawsPerPrompt,
            k: k
        )
        let subsetTag = explicitSubsetTag ?? defaultSubsetTag(for: completeness, textCount: textPrompts.count, imageCount: imagePrompts.count)
        let familyPow = mean(familyScores.map(\.passPowK))
        let familyAt = mean(familyScores.map(\.passAtK))
        return HFEScorecard(
            k: k,
            drawsPerPrompt: drawsPerPrompt,
            totalFamilies: familyScores.count,
            totalPrompts: promptScores.count,
            totalDraws: draws.count,
            textPrompts: textPrompts.count,
            imagePrompts: imagePrompts.count,
            familyPassPow4: familyPow,
            familyPassAt4: familyAt,
            reliabilityGap: max(0.0, familyAt - familyPow),
            promptPassPow4: mean(promptScores.map(\.passPowK)),
            promptPassAt4: mean(promptScores.map(\.passAtK)),
            textFamilyPassPow4: textFamilies.isEmpty ? nil : mean(textFamilies.map(\.passPowK)),
            textFamilyPassAt4: textFamilies.isEmpty ? nil : mean(textFamilies.map(\.passAtK)),
            imageFamilyPassPow4: imageFamilies.isEmpty ? nil : mean(imageFamilies.map(\.passPowK)),
            imageFamilyPassAt4: imageFamilies.isEmpty ? nil : mean(imageFamilies.map(\.passAtK)),
            textPromptPassPow4: textPrompts.isEmpty ? nil : mean(textPrompts.map(\.passPowK)),
            imagePromptPassPow4: imagePrompts.isEmpty ? nil : mean(imagePrompts.map(\.passPowK)),
            completeness: completeness,
            subsetTag: subsetTag,
            capabilities: capabilities,
            families: familyScores
        )
    }

    public static func metricsDictionary(from scorecard: HFEScorecard) -> [String: Double] {
        var metrics: [String: Double] = [
            "accuracy": scorecard.familyPassPow4,
            "hfe_family_pass_pow4": scorecard.familyPassPow4,
            "hfe_family_pass_at4": scorecard.familyPassAt4,
            "hfe_reliability_gap": scorecard.reliabilityGap,
            "hfe_prompt_pass_pow4": scorecard.promptPassPow4,
            "hfe_prompt_pass_at4": scorecard.promptPassAt4,
            "hfe_families": Double(scorecard.totalFamilies),
            "hfe_prompts": Double(scorecard.totalPrompts),
            "hfe_draws": Double(scorecard.totalDraws),
        ]
        if let v = scorecard.textFamilyPassPow4 { metrics["hfe_text_family_pass_pow4"] = v }
        if let v = scorecard.textFamilyPassAt4 { metrics["hfe_text_family_pass_at4"] = v }
        if let v = scorecard.imageFamilyPassPow4 { metrics["hfe_image_family_pass_pow4"] = v }
        if let v = scorecard.imageFamilyPassAt4 { metrics["hfe_image_family_pass_at4"] = v }
        if let v = scorecard.textPromptPassPow4 { metrics["hfe_text_prompt_pass_pow4"] = v }
        if let v = scorecard.imagePromptPassPow4 { metrics["hfe_image_prompt_pass_pow4"] = v }
        return metrics
    }
}

private extension HFEBenchmarkCore {
    static func buildPromptScores(draws: [HFEDrawResult], k: Int) -> [HFEPromptScore] {
        let grouped = Dictionary(grouping: draws, by: \.promptID)
        return grouped.keys.sorted().compactMap { pid -> HFEPromptScore? in
            guard let list = grouped[pid], let first = list.first else { return nil }
            let successes = list.filter(\.passed).count
            let n = list.count
            return HFEPromptScore(
                promptID: pid,
                familyID: first.familyID,
                variantIndex: first.variantIndex,
                modality: first.modality,
                capability: first.capability,
                drawCount: n,
                successCount: successes,
                passPowK: promptPassPow(successes: successes, draws: n, k: k),
                passAtK: promptPassAt(successes: successes, draws: n, k: k)
            )
        }
    }

    static func buildFamilyScores(promptScores: [HFEPromptScore]) -> [HFEFamilyScore] {
        let grouped = Dictionary(grouping: promptScores, by: \.familyID)
        return grouped.keys.sorted().compactMap { fid -> HFEFamilyScore? in
            guard let items = grouped[fid], !items.isEmpty else { return nil }
            let ordered = items.sorted { lhs, rhs in
                if lhs.variantIndex != rhs.variantIndex { return lhs.variantIndex < rhs.variantIndex }
                return lhs.promptID < rhs.promptID
            }
            let famPow = ordered.reduce(1.0) { $0 * $1.passPowK }
            let famAt = ordered.reduce(1.0) { $0 * $1.passAtK }
            let modality: HFEModality = ordered.contains(where: { $0.modality == .image }) ? .image : .text
            return HFEFamilyScore(
                familyID: fid,
                modality: modality,
                capability: ordered[0].capability,
                variantCount: ordered.count,
                passPowK: famPow,
                passAtK: famAt,
                reliabilityGap: max(0.0, famAt - famPow),
                meanPromptPassPowK: mean(ordered.map(\.passPowK)),
                meanPromptPassAtK: mean(ordered.map(\.passAtK)),
                promptScores: ordered
            )
        }
    }

    static func buildCapabilityScores(familyScores: [HFEFamilyScore]) -> [HFECapabilityScore] {
        let grouped = Dictionary(grouping: familyScores, by: \.capability)
        return grouped.keys.sorted().compactMap { cap -> HFECapabilityScore? in
            guard let fams = grouped[cap], !fams.isEmpty else { return nil }
            let famPow = mean(fams.map(\.passPowK))
            let famAt = mean(fams.map(\.passAtK))
            return HFECapabilityScore(
                capability: cap,
                familyCount: fams.count,
                promptCount: fams.reduce(0) { $0 + $1.variantCount },
                familyPassPowK: famPow,
                familyPassAtK: famAt,
                reliabilityGap: max(0.0, famAt - famPow)
            )
        }
    }

    static func classifyCompleteness(
        families: [HFEFamilyScore],
        prompts: [HFEPromptScore],
        drawsPerPrompt: Int,
        k: Int
    ) -> HFECompletenessStatus {
        guard k == officialPassK,
              drawsPerPrompt == officialDefaultDraws,
              !prompts.isEmpty,
              prompts.allSatisfy({ $0.drawCount == officialDefaultDraws }),
              families.allSatisfy({ $0.variantCount == officialVariantsPerFamily }) else {
            return .partialSubset
        }
        let textCount = prompts.filter { $0.modality == .text }.count
        let imageCount = prompts.filter { $0.modality == .image }.count
        if prompts.count == officialPromptCount,
           families.count == officialFamilyCount,
           textCount == officialTextPromptCount,
           imageCount == officialImagePromptCount {
            return .fullOfficial
        }
        if prompts.count == officialTextPromptCount,
           families.count == officialTextFamilyCount,
           imageCount == 0 {
            return .textOnlyOfficial
        }
        if prompts.count == officialImagePromptCount,
           families.count == officialImageFamilyCount,
           textCount == 0 {
            return .imageOnlyOfficial
        }
        return .partialSubset
    }

    static func defaultSubsetTag(for status: HFECompletenessStatus, textCount: Int, imageCount: Int) -> String {
        switch status {
        case .fullOfficial: return "hfe-full"
        case .textOnlyOfficial: return "hfe-text-only"
        case .imageOnlyOfficial: return "hfe-image-only"
        case .partialSubset:
            if imageCount == 0 && textCount > 0 { return "hfe-text-subset" }
            if textCount == 0 && imageCount > 0 { return "hfe-image-subset" }
            return "hfe-partial"
        }
    }

    static func mean(_ values: [Double]) -> Double {
        let finite = values.filter(\.isFinite)
        guard !finite.isEmpty else { return 0.0 }
        return finite.reduce(0.0, +) / Double(finite.count)
    }
}
