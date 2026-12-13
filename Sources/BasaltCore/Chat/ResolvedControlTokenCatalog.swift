import Foundation

public enum ControlTokenSource: String, Sendable, Equatable, Hashable, Codable {
    case staticCatalog = "static"
    case dynamicTokenizer = "dynamic"
    case merged
}

public struct ControlTokenCatalogCounts: Sendable, Equatable, Hashable, Codable {
    public let staticTokenCount: Int
    public let dynamicTokenCount: Int
    public let dynamicDiscoveredOnlyCount: Int

    public static let zero = ControlTokenCatalogCounts(
        staticTokenCount: 0, dynamicTokenCount: 0, dynamicDiscoveredOnlyCount: 0
    )

    public init(staticTokenCount: Int, dynamicTokenCount: Int, dynamicDiscoveredOnlyCount: Int) {
        self.staticTokenCount = staticTokenCount
        self.dynamicTokenCount = dynamicTokenCount
        self.dynamicDiscoveredOnlyCount = dynamicDiscoveredOnlyCount
    }
}

public struct ResolvedControlTokenEntry: Sendable, Equatable, Hashable, Codable {
    public let token: String
    public let tokenId: Int?
    public let family: ControlTokenFamily
    public let kind: ControlTokenKind
    public let source: ControlTokenSource
    public let requiresWordBoundary: Bool
    public let familyScopedOnly: Bool

    public init(
        _ entry: ControlTokenEntry,
        tokenId: Int? = nil,
        source: ControlTokenSource
    ) {
        self.token = entry.token
        self.tokenId = tokenId
        self.family = entry.family
        self.kind = entry.kind
        self.source = source
        self.requiresWordBoundary = entry.requiresWordBoundary
        self.familyScopedOnly = entry.familyScopedOnly
    }

    public var catalogEntry: ControlTokenEntry {
        ControlTokenEntry(
            token: token,
            family: family,
            kind: kind,
            requiresWordBoundary: requiresWordBoundary,
            familyScopedOnly: familyScopedOnly
        )
    }

    enum CodingKeys: String, CodingKey {
        case token
        case tokenId = "token_id"
        case family
        case kind
        case source
        case requiresWordBoundary = "requires_word_boundary"
        case familyScopedOnly = "family_scoped_only"
    }
}

public struct ResolvedControlTokenCatalog: Sendable, Equatable, Codable {
    public let activeFamily: ControlTokenFamily
    public let families: [ControlTokenFamily]
    public let entries: [ResolvedControlTokenEntry]
    public let staticTokenCount: Int
    public let dynamicTokenCount: Int
    public let dynamicDiscoveredOnlyCount: Int
    public let fimTriplet: FIMTokenTriplet?
    public let reasoningMode: String
    public private(set) var policy: ControlTokenPolicy?

    public static let empty = ResolvedControlTokenCatalog(
        activeFamily: .generic,
        families: [.generic],
        entries: [],
        counts: .zero
    )

    public init(
        activeFamily: ControlTokenFamily,
        families: [ControlTokenFamily],
        entries: [ResolvedControlTokenEntry],
        counts: ControlTokenCatalogCounts,
        fimTriplet: FIMTokenTriplet? = nil,
        reasoningMode: String = "none"
    ) {
        self.activeFamily = activeFamily
        self.families = families
        self.entries = entries
        self.staticTokenCount = counts.staticTokenCount
        self.dynamicTokenCount = counts.dynamicTokenCount
        self.dynamicDiscoveredOnlyCount = counts.dynamicDiscoveredOnlyCount
        self.fimTriplet = fimTriplet
        self.reasoningMode = reasoningMode
        self.policy = nil
    }

    public func withPolicy(_ policy: ControlTokenPolicy?) -> ResolvedControlTokenCatalog {
        var copy = self
        copy.policy = policy
        return copy
    }

    public static func resolve(
        family: ControlTokenFamily,
        discoveredTokens: [DiscoveredControlToken] = [],
        policy: ControlTokenPolicy? = nil
    ) -> ResolvedControlTokenCatalog {
        let staticEntries = ControlTokenCatalog.entries(for: family)
        var byToken: [String: ResolvedControlTokenEntry] = [:]
        for entry in staticEntries {
            byToken[entry.token] = ResolvedControlTokenEntry(entry, source: .staticCatalog)
        }
        var familySet: Set<ControlTokenFamily> = [family]
        let (dynamicMatched, dynamicOnly) = mergeDiscovered(
            discoveredTokens, family: family, into: &byToken, familySet: &familySet)
        let sortedEntries = byToken.values.sorted { lhs, rhs in
            lhs.token.count != rhs.token.count ? lhs.token.count > rhs.token.count : lhs.token < rhs.token
        }
        let orderedFamilies = [family] + familySet.filter { $0 != family }.sorted { $0.rawValue < $1.rawValue }
        let tokenSet = Set(sortedEntries.map(\.token))
        let counts = ControlTokenCatalogCounts(
            staticTokenCount: staticEntries.count,
            dynamicTokenCount: dynamicMatched,
            dynamicDiscoveredOnlyCount: dynamicOnly
        )
        return ResolvedControlTokenCatalog(
            activeFamily: family, families: orderedFamilies, entries: sortedEntries,
            counts: counts,
            fimTriplet: ControlTokenCatalog.fimTriplet(for: family) ?? ControlTokenCatalog.fimTriplet(in: tokenSet),
            reasoningMode: ControlTokenCatalog.reasoningMode(for: family, tokens: tokenSet)
        ).withPolicy(policy)
    }

    private static func mergeDiscovered(
        _ discoveredTokens: [DiscoveredControlToken],
        family: ControlTokenFamily,
        into byToken: inout [String: ResolvedControlTokenEntry],
        familySet: inout Set<ControlTokenFamily>
    ) -> (matched: Int, discoveredOnly: Int) {
        var matched = 0
        var discoveredOnly = 0
        for discovered in discoveredTokens {
            guard let normalized = ControlTokenCatalog.normalizedMarkup(discovered.token) else { continue }
            matched += 1
            if let existing = byToken[normalized] {
                byToken[normalized] = ResolvedControlTokenEntry(
                    existing.catalogEntry, tokenId: discovered.tokenId ?? existing.tokenId, source: .merged
                )
            } else {
                discoveredOnly += 1
                let known = ControlTokenCatalog.lookup(normalized, preferredFamily: family)
                let resolvedFamily = known?.family ?? family
                familySet.insert(resolvedFamily)
                let entry = ControlTokenEntry(
                    token: normalized, family: resolvedFamily, kind: known?.kind ?? .reservedControl,
                    requiresWordBoundary: known?.requiresWordBoundary ?? false
                )
                byToken[normalized] = ResolvedControlTokenEntry(
                    entry, tokenId: discovered.tokenId, source: .dynamicTokenizer
                )
            }
        }
        return (matched, discoveredOnly)
    }

    public static func resolve(
        modelDirectory: URL,
        profileName: String? = nil,
        modelType: String? = nil,
        modelID: String? = nil,
        policy: ControlTokenPolicy? = nil
    ) -> ResolvedControlTokenCatalog {
        let discovered = TokenizerControlTokenExtractor.extract(from: modelDirectory)
        let resolvedModelType = modelType ?? TokenizerControlTokenExtractor.readConfigModelType(in: modelDirectory)
        let resolvedModelID = modelID ?? modelDirectory.lastPathComponent
        let family = ControlTokenFamily.detect(
            modelType: resolvedModelType,
            modelID: resolvedModelID,
            profileName: profileName,
            addedTokens: discovered.map(\.token)
        )
        return resolve(family: family, discoveredTokens: discovered, policy: policy)
    }

    enum CodingKeys: String, CodingKey {
        case activeFamily = "active_family"
        case families
        case entries
        case staticTokenCount = "static_token_count"
        case dynamicTokenCount = "dynamic_token_count"
        case dynamicDiscoveredOnlyCount = "dynamic_discovered_only_count"
        case fimTriplet = "fim_triplet"
        case reasoningMode = "reasoning_mode"
        case policy
    }
}

public struct ControlTokenTelemetry: Sendable, Codable, Equatable {
    public var total: Int
    public var byFamily: [String: Int]
    public var byKind: [String: Int]
    public var byAction: [String: Int]

    public init(
        total: Int = 0,
        byFamily: [String: Int] = [:],
        byKind: [String: Int] = [:],
        byAction: [String: Int] = [:]
    ) {
        self.total = max(0, total)
        self.byFamily = byFamily
        self.byKind = byKind
        self.byAction = byAction
    }

    public var isEmpty: Bool { total == 0 }

    public mutating func record(_ report: ControlTokenScanReport) {
        for detection in report.detections {
            record(family: detection.family, kind: detection.kind, action: detection.actionTaken)
        }
    }

    public mutating func record(
        family: ControlTokenFamily,
        kind: ControlTokenKind,
        action: ControlTokenAction,
        count: Int = 1
    ) {
        guard count > 0 else { return }
        total += count
        byFamily[family.rawValue, default: 0] += count
        byKind[kind.rawValue, default: 0] += count
        byAction[action.rawValue, default: 0] += count
    }

    public mutating func merge(_ other: ControlTokenTelemetry) {
        guard !other.isEmpty else { return }
        total += other.total
        for (key, value) in other.byFamily { byFamily[key, default: 0] += value }
        for (key, value) in other.byKind { byKind[key, default: 0] += value }
        for (key, value) in other.byAction { byAction[key, default: 0] += value }
    }
}

extension ModelOrchestratorActor {
    public var controlTokenCatalog: ResolvedControlTokenCatalog {
        get async { await engine.controlTokenCatalog }
    }
}
