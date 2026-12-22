import Foundation

public enum CorpusLanguage: String, CaseIterable, Codable, Sendable, Equatable, Hashable, Identifiable {
    case en
    case fr
    case es
    case ru
    case zh
    case ar
    case de
    case ja
    case ko
    case pt
    case multilingual

    public var id: String { rawValue }

    public static var targetTen: [CorpusLanguage] {
        [.en, .fr, .es, .ru, .zh, .ar, .de, .ja, .ko, .pt]
    }

    public var bcp47Code: String {
        switch self {
        case .en: "eng_Latn"
        case .fr: "fra_Latn"
        case .es: "spa_Latn"
        case .ru: "rus_Cyrl"
        case .zh: "cmn_Hani"
        case .ar: "arb_Arab"
        case .de: "deu_Latn"
        case .ja: "jpn_Jpan"
        case .ko: "kor_Hang"
        case .pt: "por_Latn"
        case .multilingual: "mul"
        }
    }
}

public enum CorpusDomain: String, CaseIterable, Codable, Sendable, Equatable, Hashable, Identifiable {
    case science
    case code
    case math
    case general
    case agent
    case biomedical
    case qa

    public var id: String { rawValue }
}

public enum CorpusStage: String, CaseIterable, Codable, Sendable, Equatable, Hashable, Identifiable {
    case pretrain
    case midtrain
    case sft
    case cot
    case rl

    public var id: String { rawValue }
}

public enum CorpusFormat: String, CaseIterable, Codable, Sendable, Equatable, Hashable, Identifiable {
    case parquet
    case webdataset
    case jsonl
    case swhid
    case xmlJATS = "xml_jats"
    case latex
    case warc

    public var id: String { rawValue }
}

public enum CorpusPlatform: String, CaseIterable, Codable, Sendable, Equatable, Hashable, Identifiable {
    case huggingFace
    case modelScope
    case softwareHeritage
    case openAlex
    case s2orc
    case core
    case pmcAWS
    case arXiv
    case niiGitLab
    case openDataLab
    case aiHub
    case kluePortal
    case commonCrawl
    case local

    public var id: String { rawValue }
}

public enum CorpusAdapterKind: String, CaseIterable, Codable, Sendable, Equatable, Hashable, Identifiable {
    case hfDatasetsServerBounded = "hf-datasets-server-bounded"
    case pmcOABounded = "pmc-oa-bounded"
    case arxivMetadataBounded = "arxiv-metadata-bounded"
    case swhidCodeBounded = "swhid-code-bounded"
    case localContainedJSONL = "local-contained-jsonl"
    case aiHubPortal = "ai-hub-portal"
    case klueGatedPortal = "klue-gated-portal"
    case commonCrawlRawWARC = "commoncrawl-raw-warc"
    case c4RawWARC = "c4-raw-warc"

    public static let unavailablePortalReason = "interactive_portal_or_warc_adapter_not_bundled"
    public static let unavailableSchemaReason = "real_api_schema_parser_not_bundled"
    public static let unavailableConfigSchemaReason = "dataset_config_schema_not_bundled"

    public var id: String { rawValue }

    public var isAvailable: Bool {
        switch self {
        case .hfDatasetsServerBounded, .localContainedJSONL:
            true
        case .pmcOABounded, .arxivMetadataBounded, .swhidCodeBounded,
             .aiHubPortal, .klueGatedPortal, .commonCrawlRawWARC, .c4RawWARC:
            false
        }
    }

    public var unavailableReason: String? {
        switch self {
        case .hfDatasetsServerBounded, .localContainedJSONL:
            nil
        case .pmcOABounded, .arxivMetadataBounded, .swhidCodeBounded:
            Self.unavailableSchemaReason
        case .aiHubPortal, .klueGatedPortal, .commonCrawlRawWARC, .c4RawWARC:
            Self.unavailablePortalReason
        }
    }
}

public enum CorpusLicenseClass: String, CaseIterable, Codable, Sendable, Equatable, Hashable, Identifiable {
    case cleanOpen
    case databaseAttribution
    case swhidPointer
    case mixedPerRecord
    case nonCommercialOnly
    case proprietaryTeacherToS
    case unknown

    public var id: String { rawValue }

    public var isCommercialMetadataEligible: Bool {
        switch self {
        case .cleanOpen, .databaseAttribution, .swhidPointer, .mixedPerRecord:
            true
        case .nonCommercialOnly, .proprietaryTeacherToS, .unknown:
            false
        }
    }
}

public enum PerRecordRightsRequirement: String, CaseIterable, Codable, Sendable, Equatable, Hashable {
    case none
    case requiresPerRecordCommercialFlag
    case requiresSWHIDAgreementAndOptOutCheck
    case prohibitedForCommercial
}

public struct CorpusSourceIdentity: Sendable, Codable, Equatable {
    public let id: String
    public let repoID: String
    public let platform: CorpusPlatform
    public let adapterKind: CorpusAdapterKind
    public let defaultSplit: String
    public let defaultSubset: String?

    public init(
        id: String,
        repoID: String,
        platform: CorpusPlatform,
        adapterKind: CorpusAdapterKind,
        defaultSplit: String = "train",
        defaultSubset: String? = nil
    ) {
        self.id = id
        self.repoID = repoID
        self.platform = platform
        self.adapterKind = adapterKind
        self.defaultSplit = defaultSplit
        self.defaultSubset = defaultSubset
    }
}

public struct CorpusTaxonomy: Sendable, Codable, Equatable {
    public let languages: [CorpusLanguage]
    public let domain: CorpusDomain
    public let stage: CorpusStage
    public let format: CorpusFormat
    public let tokenEstimateBillions: Double
    public let pinnedRevision: String

    public init(
        languages: [CorpusLanguage],
        domain: CorpusDomain,
        stage: CorpusStage,
        format: CorpusFormat,
        tokenEstimateBillions: Double,
        pinnedRevision: String = "main"
    ) {
        self.languages = languages
        self.domain = domain
        self.stage = stage
        self.format = format
        self.tokenEstimateBillions = tokenEstimateBillions
        self.pinnedRevision = pinnedRevision
    }
}

public struct CorpusRightsProfile: Sendable, Codable, Equatable {
    public let catalogMetadataLicenseSPDX: String
    public let licenseClass: CorpusLicenseClass
    public let perRecordRightsRequirement: PerRecordRightsRequirement
    public let gated: Bool
    public let requiresExternalAgreement: Bool
    public let attributionNotice: String

    public init(
        catalogMetadataLicenseSPDX: String,
        licenseClass: CorpusLicenseClass,
        perRecordRightsRequirement: PerRecordRightsRequirement,
        gated: Bool = false,
        requiresExternalAgreement: Bool = false,
        attributionNotice: String
    ) {
        self.catalogMetadataLicenseSPDX = catalogMetadataLicenseSPDX
        self.licenseClass = licenseClass
        self.perRecordRightsRequirement = perRecordRightsRequirement
        self.gated = gated
        self.requiresExternalAgreement = requiresExternalAgreement
        self.attributionNotice = attributionNotice
    }
}

public struct CorpusCatalogEntry: Sendable, Codable, Equatable, Identifiable {
    private static let defaultUnavailableReason = CorpusAdapterKind.unavailablePortalReason
    public let id: String
    public let repoID: String
    public let platform: CorpusPlatform
    public let adapterKind: CorpusAdapterKind
    public let available: Bool
    public let unavailableReason: String?
    public let languages: [CorpusLanguage]
    public let domain: CorpusDomain
    public let stage: CorpusStage
    public let format: CorpusFormat
    public let tokenEstimateBillions: Double
    public let catalogMetadataLicenseSPDX: String
    public let licenseClass: CorpusLicenseClass
    public let perRecordRightsRequirement: PerRecordRightsRequirement
    public let commercialMetadataEligible: Bool
    public let gated: Bool
    public let requiresExternalAgreement: Bool
    public let defaultSplit: String
    public let defaultSubset: String?
    public let pinnedRevision: String
    public let attributionNotice: String

    public init(
        identity: CorpusSourceIdentity,
        taxonomy: CorpusTaxonomy,
        rights: CorpusRightsProfile,
        availableOverride: Bool? = nil,
        unavailableReasonOverride: String? = nil
    ) {
        self.id = identity.id
        self.repoID = identity.repoID
        self.platform = identity.platform
        self.adapterKind = identity.adapterKind
        let effectiveAvailable = availableOverride ?? identity.adapterKind.isAvailable
        self.available = effectiveAvailable
        self.unavailableReason = effectiveAvailable ? nil : (unavailableReasonOverride ?? identity.adapterKind.unavailableReason ?? Self.defaultUnavailableReason)
        self.languages = taxonomy.languages
        self.domain = taxonomy.domain
        self.stage = taxonomy.stage
        self.format = taxonomy.format
        self.tokenEstimateBillions = taxonomy.tokenEstimateBillions
        self.catalogMetadataLicenseSPDX = rights.catalogMetadataLicenseSPDX
        self.licenseClass = rights.licenseClass
        self.perRecordRightsRequirement = rights.perRecordRightsRequirement
        self.commercialMetadataEligible = rights.licenseClass.isCommercialMetadataEligible
            && rights.perRecordRightsRequirement != .prohibitedForCommercial
        self.gated = rights.gated
        self.requiresExternalAgreement = rights.requiresExternalAgreement
        self.defaultSplit = identity.defaultSplit
        self.defaultSubset = identity.defaultSubset
        self.pinnedRevision = taxonomy.pinnedRevision
        self.attributionNotice = rights.attributionNotice
    }
}

public struct CorpusCatalogQuery: Sendable, Codable, Equatable {
    public var language: CorpusLanguage?
    public var domain: CorpusDomain?
    public var stage: CorpusStage?
    public var platform: CorpusPlatform?
    public var commercialOnly: Bool
    public var availableOnly: Bool
    public var searchText: String?

    public init(
        language: CorpusLanguage? = nil,
        domain: CorpusDomain? = nil,
        stage: CorpusStage? = nil,
        platform: CorpusPlatform? = nil,
        commercialOnly: Bool = false,
        searchText: String? = nil
    ) {
        self.language = language
        self.domain = domain
        self.stage = stage
        self.platform = platform
        self.commercialOnly = commercialOnly
        self.availableOnly = false
        self.searchText = searchText
    }
}

public enum GlobalCorpusCatalog {
    public static var entries: [CorpusCatalogEntry] {
        globalScienceEntries + globalCodeEntries + europeanAndRussianEntries + asianAndArabicEntries + unavailableEntries
    }

    public static func entry(id: String) -> CorpusCatalogEntry? {
        let normalized = id.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return entries.first { $0.id.lowercased() == normalized || $0.repoID.lowercased() == normalized }
    }

    public static func filter(
        _ query: CorpusCatalogQuery,
        in source: [CorpusCatalogEntry] = entries
    ) -> [CorpusCatalogEntry] {
        let needle = query.searchText?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        return source.filter { entry in
            matches(entry, query: query, needle: needle)
        }
    }

    private static func matches(
        _ entry: CorpusCatalogEntry,
        query: CorpusCatalogQuery,
        needle: String
    ) -> Bool {
        if let lang = query.language, !entry.languages.contains(lang) && !entry.languages.contains(.multilingual) {
            return false
        }
        if let domain = query.domain, entry.domain != domain { return false }
        if let stage = query.stage, entry.stage != stage { return false }
        if let platform = query.platform, entry.platform != platform { return false }
        if query.commercialOnly && !entry.commercialMetadataEligible { return false }
        if query.availableOnly && !entry.available { return false }
        if !needle.isEmpty {
            let haystack = "\(entry.id) \(entry.repoID) \(entry.catalogMetadataLicenseSPDX) \(entry.attributionNotice)".lowercased()
            return haystack.contains(needle)
        }
        return true
    }
}
