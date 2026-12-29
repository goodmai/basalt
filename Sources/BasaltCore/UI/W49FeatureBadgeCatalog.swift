import Foundation

public enum W49FeatureID: String, Sendable, Codable, Equatable, Hashable, CaseIterable, Identifiable {
    case caleCartridges = "cale_cartridges"
    case microJevGuardrail = "micro_jev_guardrail"
    case m1fEpistemicSensor = "m1f_epistemic_sensor"
    case lastKVRetention = "lastkv_retention"
    case prefillTailBridge = "prefill_tail_bridge"
    case monograph10ComposeV24 = "monograph10_compose_v24"

    public var id: String { rawValue }
}

public enum W49FeatureCategory: String, Sendable, Codable, Equatable, Hashable, CaseIterable, Identifiable {
    case moeRuntime = "moe_runtime"
    case safetyGuardrail = "safety_guardrail"
    case kvAndPrefill = "kv_and_prefill"
    case composeControlPlane = "compose_control_plane"

    public var id: String { rawValue }
}

public enum W49Locale: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case en
    case ru
}

public struct W49LocalizedText: Sendable, Codable, Equatable, Hashable {
    public let key: String
    public let en: String
    public let ru: String

    public init(key: String, en: String, ru: String) {
        self.key = key
        self.en = en
        self.ru = ru
    }

    public func value(for locale: W49Locale) -> String {
        switch locale {
        case .en: en
        case .ru: ru
        }
    }
}

public struct W49BadgeCopy: Sendable, Codable, Equatable, Hashable {
    public let title: W49LocalizedText
    public let summary: W49LocalizedText
    public let badge: W49LocalizedText
    public let memoryTierHint: W49LocalizedText

    public init(
        title: W49LocalizedText,
        summary: W49LocalizedText,
        badge: W49LocalizedText,
        memoryTierHint: W49LocalizedText
    ) {
        self.title = title
        self.summary = summary
        self.badge = badge
        self.memoryTierHint = memoryTierHint
    }

    public var localizedTexts: [W49LocalizedText] {
        [title, summary, badge, memoryTierHint]
    }
}

public struct W49FeatureBadgeDescriptor: Sendable, Codable, Equatable, Hashable, Identifiable {
    public let feature: W49FeatureID
    public let category: W49FeatureCategory
    public let aliases: [String]
    public let copy: W49BadgeCopy
    public let memoryTier: ComposeMemoryTier
    public let symbolName: String

    public init(
        feature: W49FeatureID,
        category: W49FeatureCategory,
        aliases: [String],
        copy: W49BadgeCopy,
        memoryTier: ComposeMemoryTier,
        symbolName: String
    ) {
        self.feature = feature
        self.category = category
        self.aliases = aliases
        self.copy = copy
        self.memoryTier = memoryTier
        self.symbolName = symbolName
    }

    public var id: String { feature.rawValue }
    public var title: W49LocalizedText { copy.title }
    public var summary: W49LocalizedText { copy.summary }
    public var badge: W49LocalizedText { copy.badge }
    public var memoryTierHint: W49LocalizedText { copy.memoryTierHint }
    public var localizedTexts: [W49LocalizedText] { copy.localizedTexts }
    public var allLocalizationKeys: [String] { copy.localizedTexts.map(\.key) }
}

public enum W49FeatureBadgeCatalog: Sendable {
    static let caleCartridgesDescriptor = W49FeatureBadgeDescriptor(
        feature: .caleCartridges,
        category: .moeRuntime,
        aliases: ["cale", "cale-cartridges", "ragged_moe_cartridges"],
        copy: W49BadgeCopy(
            title: W49LocalizedText(
                key: "w49.feature.cale_cartridges.title",
                en: "Cale Cartridges",
                ru: "Картриджи Cale"
            ),
            summary: W49LocalizedText(
                key: "w49.feature.cale_cartridges.summary",
                en: "Hot-swappable ragged MoE expert cartridges with zero-overlap audits and sub-neuron carving.",
                ru: "Горячая замена картриджей экспертов Ragged MoE с аудитом непересечения и нарезкой субнейронов."
            ),
            badge: W49LocalizedText(
                key: "w49.feature.cale_cartridges.badge",
                en: "Cale Cartridges · Ragged MoE",
                ru: "Картриджи Cale · Ragged MoE"
            ),
            memoryTierHint: W49LocalizedText(
                key: "w49.feature.cale_cartridges.memory_tier",
                en: "24 GB+ UMA · Swappable MoE Cartridges",
                ru: "24 ГБ+ UMA · Сменные картриджи MoE"
            )
        ),
        memoryTier: .gb24,
        symbolName: "shippingbox.fill"
    )

    static let microJevGuardrailDescriptor = W49FeatureBadgeDescriptor(
        feature: .microJevGuardrail,
        category: .safetyGuardrail,
        aliases: ["micro-jev", "micro_jev", "microjev_guardrail"],
        copy: W49BadgeCopy(
            title: W49LocalizedText(
                key: "w49.feature.micro_jev_guardrail.title",
                en: "Micro-Jev Guardrail",
                ru: "Защитный контур Micro-Jev"
            ),
            summary: W49LocalizedText(
                key: "w49.feature.micro_jev_guardrail.summary",
                en: "Sub-millisecond fail-closed classifier guardrail for shell injection, legal risk, and intent routing.",
                ru: "Субмиллисекундный классификатор с отказобезопасной блокировкой инъекций, юридических рисков и маршрутизации."
            ),
            badge: W49LocalizedText(
                key: "w49.feature.micro_jev_guardrail.badge",
                en: "Micro-Jev Guardrail · Fail-Closed",
                ru: "Контур Micro-Jev · Отказобезопасный"
            ),
            memoryTierHint: W49LocalizedText(
                key: "w49.feature.micro_jev_guardrail.memory_tier",
                en: "16 GB+ UMA · Low-Latency Guardrail",
                ru: "16 ГБ+ UMA · Низколатентный контур"
            )
        ),
        memoryTier: .gb16,
        symbolName: "shield.lefthalf.filled"
    )

    static let m1fEpistemicSensorDescriptor = W49FeatureBadgeDescriptor(
        feature: .m1fEpistemicSensor,
        category: .safetyGuardrail,
        aliases: ["m1f", "epistemic-sensor", "belnap_sensor"],
        copy: W49BadgeCopy(
            title: W49LocalizedText(
                key: "w49.feature.m1f_epistemic_sensor.title",
                en: "M1f Epistemic Sensor",
                ru: "Эпистемический сенсор M1f"
            ),
            summary: W49LocalizedText(
                key: "w49.feature.m1f_epistemic_sensor.summary",
                en: "Four-valued Belnap epistemic sensor tracking support, refutation, and entropy ceilings per step.",
                ru: "Четырёхзначный эпистемический сенсор Белнапа, отслеживающий подтверждение, опровержение и пороги энтропии."
            ),
            badge: W49LocalizedText(
                key: "w49.feature.m1f_epistemic_sensor.badge",
                en: "M1f Epistemic · Belnap Sensor",
                ru: "Сенсор M1f · Логика Белнапа"
            ),
            memoryTierHint: W49LocalizedText(
                key: "w49.feature.m1f_epistemic_sensor.memory_tier",
                en: "16 GB+ UMA · Epistemic Telemetry",
                ru: "16 ГБ+ UMA · Эпистемическая телеметрия"
            )
        ),
        memoryTier: .gb16,
        symbolName: "waveform.path.ecg"
    )

    static let lastKVRetentionDescriptor = W49FeatureBadgeDescriptor(
        feature: .lastKVRetention,
        category: .kvAndPrefill,
        aliases: ["lastkv", "last-kv", "last_kv_retention"],
        copy: W49BadgeCopy(
            title: W49LocalizedText(
                key: "w49.feature.lastkv_retention.title",
                en: "LastKV Retention",
                ru: "Удержание кэша LastKV"
            ),
            summary: W49LocalizedText(
                key: "w49.feature.lastkv_retention.summary",
                en: "Chunked deep-layer KV retention with ring-buffer planning and quantized budget caps.",
                ru: "Чанковое удержание KV-кэша глубоких слоёв с кольцевым планированием и квантованным бюджетом памяти."
            ),
            badge: W49LocalizedText(
                key: "w49.feature.lastkv_retention.badge",
                en: "LastKV · Deep KV Retention",
                ru: "LastKV · Глубокое удержание KV"
            ),
            memoryTierHint: W49LocalizedText(
                key: "w49.feature.lastkv_retention.memory_tier",
                en: "24 GB+ UMA · Bounded KV Ring",
                ru: "24 ГБ+ UMA · Ограниченное кольцо KV"
            )
        ),
        memoryTier: .gb24,
        symbolName: "memorychip"
    )
}

extension W49FeatureBadgeCatalog {
    static let prefillTailBridgeDescriptor = W49FeatureBadgeDescriptor(
        feature: .prefillTailBridge,
        category: .kvAndPrefill,
        aliases: ["prefilltail", "prefill-tail", "prefill_tail"],
        copy: W49BadgeCopy(
            title: W49LocalizedText(
                key: "w49.feature.prefill_tail_bridge.title",
                en: "PrefillTail Bridge",
                ru: "Мост префилла PrefillTail"
            ),
            summary: W49LocalizedText(
                key: "w49.feature.prefill_tail_bridge.summary",
                en: "Balanced-stride recurrent prefill checkpointing bridging hybrid GDN, SSM, and SWA caches.",
                ru: "Сбалансированное пошаговое сохранение чекпоинтов префилла для гибридных кэшей GDN, SSM и SWA."
            ),
            badge: W49LocalizedText(
                key: "w49.feature.prefill_tail_bridge.badge",
                en: "PrefillTail · Hybrid Bridge",
                ru: "PrefillTail · Гибридный мост"
            ),
            memoryTierHint: W49LocalizedText(
                key: "w49.feature.prefill_tail_bridge.memory_tier",
                en: "32–36 GB+ UMA · Hybrid Checkpoint Bridge",
                ru: "32–36 ГБ+ UMA · Мост гибридных чекпоинтов"
            )
        ),
        memoryTier: .gb36,
        symbolName: "arrow.triangle.branch"
    )

    static let monograph10ComposeV24Descriptor = W49FeatureBadgeDescriptor(
        feature: .monograph10ComposeV24,
        category: .composeControlPlane,
        aliases: ["monograph10", "compose-v2.4", "compose_v24", "m10_compose"],
        copy: W49BadgeCopy(
            title: W49LocalizedText(
                key: "w49.feature.monograph10_compose_v24.title",
                en: "Monograph 10 Compose v2.4",
                ru: "Монография 10 · Compose v2.4"
            ),
            summary: W49LocalizedText(
                key: "w49.feature.monograph10_compose_v24.summary",
                en: "Unified Compose v2.4 control plane for governance gates, closed-loop steering, surgery, and quant parity.",
                ru: "Единая плоскость управления Compose v2.4 для гейтов управления, стиринга, хирургии весов и паритета квантования."
            ),
            badge: W49LocalizedText(
                key: "w49.feature.monograph10_compose_v24.badge",
                en: "Monograph 10 · Compose v2.4",
                ru: "Монография 10 · Compose v2.4"
            ),
            memoryTierHint: W49LocalizedText(
                key: "w49.feature.monograph10_compose_v24.memory_tier",
                en: "24 GB+ UMA · Compose v2.4 Control Plane",
                ru: "24 ГБ+ UMA · Управление Compose v2.4"
            )
        ),
        memoryTier: .gb24,
        symbolName: "square.stack.3d.up"
    )

    public static let features: [W49FeatureBadgeDescriptor] = [
        caleCartridgesDescriptor,
        microJevGuardrailDescriptor,
        m1fEpistemicSensorDescriptor,
        lastKVRetentionDescriptor,
        prefillTailBridgeDescriptor,
        monograph10ComposeV24Descriptor,
    ]

    public static var allLocalizationKeys: [String] {
        var seen: Set<String> = []
        return features.flatMap(\.allLocalizationKeys).filter { seen.insert($0).inserted }
    }

    public static var enStrings: [String: String] {
        stringsTable(for: .en)
    }

    public static var ruStrings: [String: String] {
        stringsTable(for: .ru)
    }

    public static func descriptor(for feature: W49FeatureID) -> W49FeatureBadgeDescriptor {
        switch feature {
        case .caleCartridges: caleCartridgesDescriptor
        case .microJevGuardrail: microJevGuardrailDescriptor
        case .m1fEpistemicSensor: m1fEpistemicSensorDescriptor
        case .lastKVRetention: lastKVRetentionDescriptor
        case .prefillTailBridge: prefillTailBridgeDescriptor
        case .monograph10ComposeV24: monograph10ComposeV24Descriptor
        }
    }

    public static func descriptors(in category: W49FeatureCategory) -> [W49FeatureBadgeDescriptor] {
        features.filter { $0.category == category }
    }

    public static func localized(_ key: String, locale: W49Locale) -> String? {
        stringsTable(for: locale)[key]
    }
}

extension W49FeatureBadgeCatalog {
    private static let delimiters = CharacterSet(charactersIn: "/-_ .:")

    public static func resolve(identifier: String) -> W49FeatureBadgeDescriptor? {
        let normalized = normalize(identifier)
        guard !normalized.isEmpty else { return nil }
        let slug = canonicalSlug(normalized)
        if let exact = features.first(where: { matchesExact($0, normalized: normalized, slug: slug) }) {
            return exact
        }
        let tokens = Set(normalized.components(separatedBy: delimiters).filter { !$0.isEmpty })
        return features.first { matchesTokens($0, slug: slug, tokens: tokens) }
    }

    public static func verifyParity() throws(BasaltError) {
        let featureSet = Set(features.map(\.feature))
        guard featureSet.count == features.count, featureSet == Set(W49FeatureID.allCases) else {
            throw .invalidRequestStructure(details: "w49_badges: feature catalog must cover every W49FeatureID uniquely")
        }
        var seenKeys: Set<String> = []
        for entry in features {
            for text in entry.localizedTexts {
                guard !text.key.isEmpty, seenKeys.insert(text.key).inserted else {
                    throw .invalidRequestStructure(details: "w49_badges: duplicate or empty key '\(text.key)'")
                }
                let en = text.en.trimmingCharacters(in: .whitespacesAndNewlines)
                let ru = text.ru.trimmingCharacters(in: .whitespacesAndNewlines)
                guard !en.isEmpty, !ru.isEmpty, en != text.key, ru != text.key, en != ru else {
                    throw .invalidRequestStructure(details: "w49_badges: invalid or identical EN/RU copy for '\(text.key)'")
                }
                guard ru.unicodeScalars.contains(where: { (0x0400 ... 0x04FF).contains($0.value) }) else {
                    throw .invalidRequestStructure(details: "w49_badges: RU copy missing Cyrillic for '\(text.key)'")
                }
            }
        }
        guard Set(enStrings.keys) == Set(ruStrings.keys), enStrings.count == seenKeys.count else {
            throw .invalidRequestStructure(details: "w49_badges: EN/RU string table key mismatch")
        }
    }

    private static func stringsTable(for locale: W49Locale) -> [String: String] {
        var table: [String: String] = [:]
        for entry in features {
            for text in entry.localizedTexts {
                table[text.key] = text.value(for: locale)
            }
        }
        return table
    }

    private static func normalize(_ raw: String) -> String {
        raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    }

    private static func canonicalSlug(_ value: String) -> String {
        value.replacingOccurrences(of: "-", with: "_").replacingOccurrences(of: ".", with: "_")
    }

    private static func matchesExact(_ entry: W49FeatureBadgeDescriptor, normalized: String, slug: String) -> Bool {
        if entry.feature.rawValue == normalized || entry.feature.rawValue == slug {
            return true
        }
        return entry.aliases.contains { $0 == normalized || canonicalSlug($0) == slug }
    }

    private static func matchesTokens(_ entry: W49FeatureBadgeDescriptor, slug: String, tokens: Set<String>) -> Bool {
        let candidates = [entry.feature.rawValue] + entry.aliases
        return candidates.contains { candidate in
            let candidateSlug = canonicalSlug(candidate)
            return candidateSlug.contains("_") ? slug.contains(candidateSlug) : tokens.contains(candidateSlug)
        }
    }
}
