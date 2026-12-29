import BasaltCore
import Foundation

public struct FrontierBadgeCopy: Sendable, Equatable, Hashable, Codable {
    public let titleKey: String
    public let summaryKey: String
    public let badgeKeys: [String]

    public init(titleKey: String, summaryKey: String, badgeKeys: [String]) {
        self.titleKey = titleKey
        self.summaryKey = summaryKey
        self.badgeKeys = badgeKeys
    }

    public var localizationKeys: [String] {
        [titleKey, summaryKey] + badgeKeys
    }
}

public struct FrontierMemoryHint: Sendable, Equatable, Hashable, Codable {
    public let tier: ComposeMemoryTier
    public let hintKey: String

    public init(tier: ComposeMemoryTier, hintKey: String) {
        self.tier = tier
        self.hintKey = hintKey
    }
}

public struct FrontierLicenseProvenance: Sendable, Equatable, Hashable, Codable {
    public let licenseIdentifier: String
    public let isApache2Compatible: Bool
    public let badgeKey: String
    public let noticeKey: String

    public init(
        licenseIdentifier: String,
        isApache2Compatible: Bool,
        badgeKey: String,
        noticeKey: String
    ) {
        self.licenseIdentifier = licenseIdentifier
        self.isApache2Compatible = isApache2Compatible
        self.badgeKey = badgeKey
        self.noticeKey = noticeKey
    }

    public var requiresNonApacheWarning: Bool {
        !isApache2Compatible
    }

    public var localizationKeys: [String] {
        [badgeKey, noticeKey]
    }

    public static let apache2 = FrontierLicenseProvenance(
        licenseIdentifier: "Apache-2.0",
        isApache2Compatible: true,
        badgeKey: "model.license.apache2.badge",
        noticeKey: "model.license.apache2.notice"
    )

    public static let fermionCommunity1_1 = FrontierLicenseProvenance(
        licenseIdentifier: "Fermion Community License 1.1",
        isApache2Compatible: false,
        badgeKey: "model.license.non_apache.fermion_1_1.badge",
        noticeKey: "model.license.non_apache.fermion_1_1.notice"
    )

    public static let tencentHy = FrontierLicenseProvenance(
        licenseIdentifier: "Tencent Hy License",
        isApache2Compatible: false,
        badgeKey: "model.license.non_apache.tencent_hy.badge",
        noticeKey: "model.license.non_apache.tencent_hy.notice"
    )
}

public enum FrontierModelFamilyID: String, Sendable, Equatable, Hashable, Codable, CaseIterable, Identifiable {
    case hyV4Flash = "hy_v4_flash"
    case neutrino2 = "neutrino2"
    case caleCartridgeMLXv1 = "cale_cartridge_mlx_v1"
    case qwen4Exp = "qwen4_exp"
    case museGlimmer = "muse_glimmer"
    case photon = "photon"

    public var id: String { rawValue }
}

public struct FrontierModelBadgeEntry: Sendable, Equatable, Hashable, Codable, Identifiable {
    public let family: FrontierModelFamilyID
    public let aliases: [String]
    public let copy: FrontierBadgeCopy
    public let memory: FrontierMemoryHint
    public let license: FrontierLicenseProvenance

    public init(
        family: FrontierModelFamilyID,
        aliases: [String],
        copy: FrontierBadgeCopy,
        memory: FrontierMemoryHint,
        license: FrontierLicenseProvenance
    ) {
        self.family = family
        self.aliases = aliases
        self.copy = copy
        self.memory = memory
        self.license = license
    }

    public var id: String { family.rawValue }
    public var titleKey: String { copy.titleKey }
    public var summaryKey: String { copy.summaryKey }
    public var badgeKeys: [String] { copy.badgeKeys }
    public var memoryTier: ComposeMemoryTier { memory.tier }
    public var memoryTierHintKey: String { memory.hintKey }

    public var allLocalizationKeys: [String] {
        copy.localizationKeys + [memory.hintKey] + license.localizationKeys
    }
}

public enum FrontierRecipeCategory: String, Sendable, Equatable, Hashable, Codable, CaseIterable, Identifiable {
    case monograph10 = "m10"
    case cale = "cale"
    case worlds = "worlds"

    public var id: String { rawValue }
}

public struct FrontierRecipeBadgeEntry: Sendable, Equatable, Hashable, Codable, Identifiable {
    public let id: String
    public let category: FrontierRecipeCategory
    public let copy: FrontierBadgeCopy
    public let memory: FrontierMemoryHint

    public init(
        id: String,
        category: FrontierRecipeCategory,
        copy: FrontierBadgeCopy,
        memory: FrontierMemoryHint
    ) {
        self.id = id
        self.category = category
        self.copy = copy
        self.memory = memory
    }

    public var titleKey: String { copy.titleKey }
    public var summaryKey: String { copy.summaryKey }
    public var badgeKeys: [String] { copy.badgeKeys }
    public var memoryTier: ComposeMemoryTier { memory.tier }
    public var memoryTierHintKey: String { memory.hintKey }

    public var allLocalizationKeys: [String] {
        copy.localizationKeys + [memory.hintKey]
    }
}

public enum FrontierModelBadgeCatalog: Sendable {
    static let hyV4FlashEntry = FrontierModelBadgeEntry(
        family: .hyV4Flash,
        aliases: ["hy4.1-flash", "hy4_flash", "hunyuan_v4_flash"],
        copy: FrontierBadgeCopy(
            titleKey: "model.family.hy_v4_flash.title",
            summaryKey: "model.family.hy_v4_flash.summary",
            badgeKeys: ["model.family.hy_v4_flash.badge.engram", "model.family.hy_v4_flash.badge.dfly"]
        ),
        memory: FrontierMemoryHint(tier: .gb48, hintKey: "model.family.hy_v4_flash.memory_tier"),
        license: .tencentHy
    )

    static let neutrino2Entry = FrontierModelBadgeEntry(
        family: .neutrino2,
        aliases: ["fv51", "inkling2_loop", "neutrino-2"],
        copy: FrontierBadgeCopy(
            titleKey: "model.family.neutrino2.title",
            summaryKey: "model.family.neutrino2.summary",
            badgeKeys: ["model.family.neutrino2.badge.fv51", "model.family.neutrino2.badge.fermion_kv"]
        ),
        memory: FrontierMemoryHint(tier: .gb16, hintKey: "model.family.neutrino2.memory_tier"),
        license: .fermionCommunity1_1
    )

    static let caleCartridgeEntry = FrontierModelBadgeEntry(
        family: .caleCartridgeMLXv1,
        aliases: ["cale", "cale-cartridge", "cale_cartridge"],
        copy: FrontierBadgeCopy(
            titleKey: "model.family.cale_cartridge_mlx_v1.title",
            summaryKey: "model.family.cale_cartridge_mlx_v1.summary",
            badgeKeys: [
                "cale.badge.ragged_moe",
                "cale.badge.cartridge_swap",
                "cale.badge.carve",
                "cale.badge.micro_jev",
            ]
        ),
        memory: FrontierMemoryHint(tier: .gb24, hintKey: "model.family.cale_cartridge_mlx_v1.memory_tier"),
        license: .apache2
    )

    static let qwen4ExpEntry = FrontierModelBadgeEntry(
        family: .qwen4Exp,
        aliases: ["qwen4_exp_latent", "qwen4-exp"],
        copy: FrontierBadgeCopy(
            titleKey: "model.family.qwen4_exp.title",
            summaryKey: "model.family.qwen4_exp.summary",
            badgeKeys: ["model.family.qwen4_exp.badge.hybrid", "model.family.qwen4_exp.badge.moe"]
        ),
        memory: FrontierMemoryHint(tier: .gb36, hintKey: "model.family.qwen4_exp.memory_tier"),
        license: .apache2
    )

    static let museGlimmerEntry = FrontierModelBadgeEntry(
        family: .museGlimmer,
        aliases: ["muse_glimmer_text", "muse-glimmer"],
        copy: FrontierBadgeCopy(
            titleKey: "model.family.muse_glimmer.title",
            summaryKey: "model.family.muse_glimmer.summary",
            badgeKeys: ["model.family.muse_glimmer.badge.dflash2", "model.family.muse_glimmer.badge.q4k"]
        ),
        memory: FrontierMemoryHint(tier: .gb24, hintKey: "model.family.muse_glimmer.memory_tier"),
        license: .apache2
    )

    static let photonEntry = FrontierModelBadgeEntry(
        family: .photon,
        aliases: ["photon_lm"],
        copy: FrontierBadgeCopy(
            titleKey: "model.family.photon.title",
            summaryKey: "model.family.photon.summary",
            badgeKeys: ["model.family.photon.badge.hierarchical", "model.family.photon.badge.distilled"]
        ),
        memory: FrontierMemoryHint(tier: .gb16, hintKey: "model.family.photon.memory_tier"),
        license: .apache2
    )

    public static let modelFamilies: [FrontierModelBadgeEntry] = [
        hyV4FlashEntry,
        neutrino2Entry,
        caleCartridgeEntry,
        qwen4ExpEntry,
        museGlimmerEntry,
        photonEntry,
    ]

    public static let cutsceneStageKeys: [String] = [
        "worlds.cutscene.stage.master",
        "worlds.cutscene.stage.keyframes",
        "worlds.cutscene.stage.segments",
        "worlds.cutscene.stage.interpolate",
        "worlds.cutscene.stage.mastering",
    ]

    public static let caleActionKeys: [String] = [
        "cale.action.swap_cartridge",
        "cale.action.carve_cartridge",
    ]
}

extension FrontierModelBadgeCatalog {
    public static let recipes: [FrontierRecipeBadgeEntry] = [
        FrontierRecipeBadgeEntry(
            id: "m10.governance",
            category: .monograph10,
            copy: FrontierBadgeCopy(
                titleKey: "m10.profile.governance.title",
                summaryKey: "m10.profile.governance.summary",
                badgeKeys: ["m10.badge.compose_v24", "m10.badge.governance"]
            ),
            memory: FrontierMemoryHint(tier: .gb16, hintKey: "m10.memory_tier.governance")
        ),
        FrontierRecipeBadgeEntry(
            id: "m10.steering",
            category: .monograph10,
            copy: FrontierBadgeCopy(
                titleKey: "m10.profile.steering.title",
                summaryKey: "m10.profile.steering.summary",
                badgeKeys: ["m10.badge.compose_v24", "m10.badge.steering"]
            ),
            memory: FrontierMemoryHint(tier: .gb24, hintKey: "m10.memory_tier.steering")
        ),
        FrontierRecipeBadgeEntry(
            id: "m10.surgery",
            category: .monograph10,
            copy: FrontierBadgeCopy(
                titleKey: "m10.profile.surgery.title",
                summaryKey: "m10.profile.surgery.summary",
                badgeKeys: ["m10.badge.compose_v24", "m10.badge.surgery"]
            ),
            memory: FrontierMemoryHint(tier: .gb36, hintKey: "m10.memory_tier.surgery")
        ),
        FrontierRecipeBadgeEntry(
            id: "m10.quant",
            category: .monograph10,
            copy: FrontierBadgeCopy(
                titleKey: "m10.profile.quant.title",
                summaryKey: "m10.profile.quant.summary",
                badgeKeys: ["m10.badge.compose_v24", "m10.badge.quant"]
            ),
            memory: FrontierMemoryHint(tier: .gb24, hintKey: "m10.memory_tier.quant")
        ),
        FrontierRecipeBadgeEntry(
            id: "cale.ragged_moe",
            category: .cale,
            copy: FrontierBadgeCopy(
                titleKey: "cale.recipe.title",
                summaryKey: "cale.recipe.summary",
                badgeKeys: [
                    "cale.badge.ragged_moe",
                    "cale.badge.cartridge_swap",
                    "cale.badge.carve",
                    "cale.badge.micro_jev",
                ]
            ),
            memory: FrontierMemoryHint(tier: .gb24, hintKey: "cale.memory_tier.ragged_moe")
        ),
        FrontierRecipeBadgeEntry(
            id: "worlds.cutscene",
            category: .worlds,
            copy: FrontierBadgeCopy(
                titleKey: "worlds.cutscene.title",
                summaryKey: "worlds.cutscene.summary",
                badgeKeys: ["worlds.cutscene.badge.pipeline", "worlds.cutscene.badge.idr_verified"]
            ),
            memory: FrontierMemoryHint(tier: .gb24, hintKey: "worlds.cutscene.memory_tier")
        ),
        FrontierRecipeBadgeEntry(
            id: "worlds.simready",
            category: .worlds,
            copy: FrontierBadgeCopy(
                titleKey: "worlds.simready.title",
                summaryKey: "worlds.simready.summary",
                badgeKeys: ["worlds.simready.badge"]
            ),
            memory: FrontierMemoryHint(tier: .gb36, hintKey: "worlds.simready.memory_tier")
        ),
        FrontierRecipeBadgeEntry(
            id: "worlds.lajepa",
            category: .worlds,
            copy: FrontierBadgeCopy(
                titleKey: "worlds.lajepa.title",
                summaryKey: "worlds.lajepa.summary",
                badgeKeys: ["worlds.lajepa.badge"]
            ),
            memory: FrontierMemoryHint(tier: .gb24, hintKey: "worlds.lajepa.memory_tier")
        ),
    ]
}

extension FrontierModelBadgeCatalog {
    private static let identifierDelimiters = CharacterSet(charactersIn: "/-_ .:")

    public static var allLocalizationKeys: [String] {
        let combined = modelFamilies.flatMap(\.allLocalizationKeys)
            + recipes.flatMap(\.allLocalizationKeys)
            + cutsceneStageKeys
            + caleActionKeys
        var seen: Set<String> = []
        return combined.filter { seen.insert($0).inserted }
    }

    public static var nonApacheModelFamilies: [FrontierModelBadgeEntry] {
        modelFamilies.filter(\.license.requiresNonApacheWarning)
    }

    public static func entry(for family: FrontierModelFamilyID) -> FrontierModelBadgeEntry {
        switch family {
        case .hyV4Flash: hyV4FlashEntry
        case .neutrino2: neutrino2Entry
        case .caleCartridgeMLXv1: caleCartridgeEntry
        case .qwen4Exp: qwen4ExpEntry
        case .museGlimmer: museGlimmerEntry
        case .photon: photonEntry
        }
    }

    public static func resolve(identifier: String) -> FrontierModelBadgeEntry? {
        let normalized = normalizeIdentifier(identifier)
        guard !normalized.isEmpty else { return nil }
        if let exact = modelFamilies.first(where: { matchesExact($0, normalized: normalized) }) {
            return exact
        }
        let slug = canonicalSlug(normalized)
        let tokens = Set(normalized.components(separatedBy: identifierDelimiters).filter { !$0.isEmpty })
        return modelFamilies.first { matchesComposite($0, slug: slug, tokens: tokens) }
    }

    public static func recipe(id: String) -> FrontierRecipeBadgeEntry? {
        let key = normalizeIdentifier(id)
        return recipes.first { $0.id == key }
    }

    public static func recipes(in category: FrontierRecipeCategory) -> [FrontierRecipeBadgeEntry] {
        recipes.filter { $0.category == category }
    }

    public static func localized(_ key: String, bundle: Bundle = .main) -> String {
        NSLocalizedString(key, bundle: bundle, comment: "")
    }

    private static func normalizeIdentifier(_ raw: String) -> String {
        raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    }

    private static func canonicalSlug(_ value: String) -> String {
        value
            .replacingOccurrences(of: "-", with: "_")
            .replacingOccurrences(of: ".", with: "_")
    }

    private static func matchesExact(_ entry: FrontierModelBadgeEntry, normalized: String) -> Bool {
        let slug = canonicalSlug(normalized)
        if entry.family.rawValue == normalized || entry.family.rawValue == slug {
            return true
        }
        return entry.aliases.contains { alias in
            alias == normalized || canonicalSlug(alias) == slug
        }
    }

    private static func matchesComposite(
        _ entry: FrontierModelBadgeEntry,
        slug: String,
        tokens: Set<String>
    ) -> Bool {
        let candidates = [entry.family.rawValue] + entry.aliases
        return candidates.contains { candidate in
            let candidateSlug = canonicalSlug(candidate)
            if candidateSlug.contains("_") {
                return slug.contains(candidateSlug)
            }
            return tokens.contains(candidateSlug)
        }
    }
}
