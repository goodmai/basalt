import Foundation

extension GlobalCorpusCatalog {
    static let globalScienceEntries: [CorpusCatalogEntry] = [
        CorpusCatalogEntry(
            identity: CorpusSourceIdentity(
                id: "finepdfs-edu", repoID: "HuggingFaceFW/finepdfs-edu",
                platform: .huggingFace, adapterKind: .hfDatasetsServerBounded, defaultSplit: "train"
            ),
            taxonomy: CorpusTaxonomy(
                languages: [.multilingual, .en], domain: .science, stage: .pretrain,
                format: .parquet, tokenEstimateBillions: 350.0, pinnedRevision: "rev-finepdfs-edu-v1"
            ),
            rights: CorpusRightsProfile(
                catalogMetadataLicenseSPDX: "ODC-By-1.0", licenseClass: .databaseAttribution,
                perRecordRightsRequirement: .requiresPerRecordCommercialFlag,
                attributionNotice: "ODC-By-1.0 covers database curation only; verify per-record commercial rights."
            )
        ),
        CorpusCatalogEntry(
            identity: CorpusSourceIdentity(
                id: "dolma3-pool", repoID: "allenai/dolma3_pool",
                platform: .huggingFace, adapterKind: .hfDatasetsServerBounded, defaultSplit: "train"
            ),
            taxonomy: CorpusTaxonomy(
                languages: [.en], domain: .science, stage: .pretrain,
                format: .jsonl, tokenEstimateBillions: 972.0, pinnedRevision: "rev-dolma3-2025"
            ),
            rights: CorpusRightsProfile(
                catalogMetadataLicenseSPDX: "ODC-By-1.0", licenseClass: .databaseAttribution,
                perRecordRightsRequirement: .requiresPerRecordCommercialFlag,
                attributionNotice: "AllenAI Dolma3 ODC-By-1.0 database attribution; per-record content rights required."
            )
        ),
        CorpusCatalogEntry(
            identity: CorpusSourceIdentity(
                id: "common-corpus", repoID: "PleIAs/common_corpus",
                platform: .huggingFace, adapterKind: .hfDatasetsServerBounded, defaultSplit: "train"
            ),
            taxonomy: CorpusTaxonomy(
                languages: [.multilingual, .en, .fr, .de], domain: .science, stage: .pretrain,
                format: .parquet, tokenEstimateBillions: 564.4, pinnedRevision: "rev-common-corpus-v1"
            ),
            rights: CorpusRightsProfile(
                catalogMetadataLicenseSPDX: "CC-BY-4.0", licenseClass: .cleanOpen,
                perRecordRightsRequirement: .none,
                attributionNotice: "PleIAs Common Corpus open/public-domain scientific and code publications."
            )
        ),
        CorpusCatalogEntry(
            identity: CorpusSourceIdentity(
                id: "proof-pile-2", repoID: "EleutherAI/proof-pile-2",
                platform: .huggingFace, adapterKind: .hfDatasetsServerBounded, defaultSplit: "train"
            ),
            taxonomy: CorpusTaxonomy(
                languages: [.en], domain: .math, stage: .midtrain,
                format: .jsonl, tokenEstimateBillions: 55.0, pinnedRevision: "rev-proof-pile-2"
            ),
            rights: CorpusRightsProfile(
                catalogMetadataLicenseSPDX: "NOASSERTION", licenseClass: .mixedPerRecord,
                perRecordRightsRequirement: .requiresPerRecordCommercialFlag,
                attributionNotice: "Mixed upstream source licenses; per-record commercial license verification required."
            )
        ),
        CorpusCatalogEntry(
            identity: CorpusSourceIdentity(
                id: "swallow-math-v2", repoID: "tokyotech-llm/swallow-math-v2",
                platform: .huggingFace, adapterKind: .hfDatasetsServerBounded, defaultSplit: "train"
            ),
            taxonomy: CorpusTaxonomy(
                languages: [.en, .ja], domain: .math, stage: .midtrain,
                format: .parquet, tokenEstimateBillions: 32.0, pinnedRevision: "rev-swallow-math-v2"
            ),
            rights: CorpusRightsProfile(
                catalogMetadataLicenseSPDX: "Apache-2.0", licenseClass: .cleanOpen,
                perRecordRightsRequirement: .none,
                attributionNotice: "TokyoTech Swallow Math v2 licensed under Apache-2.0."
            )
        ),
        CorpusCatalogEntry(
            identity: CorpusSourceIdentity(
                id: "pmc-oa-jats", repoID: "pmc/open-access-jats",
                platform: .pmcAWS, adapterKind: .pmcOABounded, defaultSplit: "train"
            ),
            taxonomy: CorpusTaxonomy(
                languages: [.en, .multilingual], domain: .biomedical, stage: .pretrain,
                format: .xmlJATS, tokenEstimateBillions: 48.0, pinnedRevision: "rev-pmc-oa-2026"
            ),
            rights: CorpusRightsProfile(
                catalogMetadataLicenseSPDX: "NOASSERTION", licenseClass: .mixedPerRecord,
                perRecordRightsRequirement: .requiresPerRecordCommercialFlag,
                attributionNotice: "PubMed Central Open Access; filter per-article commercial_use flag before commercial use."
            )
        ),
        CorpusCatalogEntry(
            identity: CorpusSourceIdentity(
                id: "arxiv-metadata-oai", repoID: "arxiv/oai-metadata",
                platform: .arXiv, adapterKind: .arxivMetadataBounded, defaultSplit: "train"
            ),
            taxonomy: CorpusTaxonomy(
                languages: [.en], domain: .science, stage: .pretrain,
                format: .latex, tokenEstimateBillions: 85.0, pinnedRevision: "rev-arxiv-oai-2026"
            ),
            rights: CorpusRightsProfile(
                catalogMetadataLicenseSPDX: "CC0-1.0", licenseClass: .mixedPerRecord,
                perRecordRightsRequirement: .requiresPerRecordCommercialFlag,
                attributionNotice: "arXiv metadata is CC0-1.0; article full-text rights vary per record."
            )
        ),
    ]
}

extension GlobalCorpusCatalog {
    static let globalCodeEntries: [CorpusCatalogEntry] = [
        CorpusCatalogEntry(
            identity: CorpusSourceIdentity(
                id: "the-stack-v2", repoID: "bigcode/the-stack-v2",
                platform: .softwareHeritage, adapterKind: .swhidCodeBounded, defaultSplit: "train"
            ),
            taxonomy: CorpusTaxonomy(
                languages: [.multilingual, .en], domain: .code, stage: .pretrain,
                format: .swhid, tokenEstimateBillions: 900.0, pinnedRevision: "rev-stack-v2"
            ),
            rights: CorpusRightsProfile(
                catalogMetadataLicenseSPDX: "ODC-By-1.0", licenseClass: .swhidPointer,
                perRecordRightsRequirement: .requiresSWHIDAgreementAndOptOutCheck,
                gated: true, requiresExternalAgreement: true,
                attributionNotice: "BigCode The Stack v2 SWHID pointers require Software Heritage agreement and opt-out check."
            )
        ),
        CorpusCatalogEntry(
            identity: CorpusSourceIdentity(
                id: "opencode-instruct", repoID: "nvidia/OpenCodeInstruct",
                platform: .huggingFace, adapterKind: .hfDatasetsServerBounded, defaultSplit: "train"
            ),
            taxonomy: CorpusTaxonomy(
                languages: [.en], domain: .code, stage: .sft,
                format: .parquet, tokenEstimateBillions: 6.5, pinnedRevision: "rev-opencode-instruct-v1"
            ),
            rights: CorpusRightsProfile(
                catalogMetadataLicenseSPDX: "CC-BY-4.0", licenseClass: .cleanOpen,
                perRecordRightsRequirement: .none,
                attributionNotice: "NVIDIA OpenCodeInstruct licensed under CC-BY-4.0."
            ),
            availableOverride: false,
            unavailableReasonOverride: CorpusAdapterKind.unavailableConfigSchemaReason
        ),
        CorpusCatalogEntry(
            identity: CorpusSourceIdentity(
                id: "openscience-reasoning-2", repoID: "nvidia/OpenScienceReasoning-2",
                platform: .huggingFace, adapterKind: .hfDatasetsServerBounded, defaultSplit: "train"
            ),
            taxonomy: CorpusTaxonomy(
                languages: [.en], domain: .science, stage: .cot,
                format: .parquet, tokenEstimateBillions: 4.2, pinnedRevision: "rev-openscience-r2"
            ),
            rights: CorpusRightsProfile(
                catalogMetadataLicenseSPDX: "CC-BY-4.0", licenseClass: .cleanOpen,
                perRecordRightsRequirement: .none,
                attributionNotice: "NVIDIA OpenScienceReasoning-2 licensed under CC-BY-4.0."
            )
        ),
        CorpusCatalogEntry(
            identity: CorpusSourceIdentity(
                id: "swe-gym", repoID: "SWE-Gym/SWE-Gym",
                platform: .huggingFace, adapterKind: .hfDatasetsServerBounded, defaultSplit: "train"
            ),
            taxonomy: CorpusTaxonomy(
                languages: [.en], domain: .agent, stage: .rl,
                format: .jsonl, tokenEstimateBillions: 1.5, pinnedRevision: "rev-swe-gym-v1"
            ),
            rights: CorpusRightsProfile(
                catalogMetadataLicenseSPDX: "MIT", licenseClass: .cleanOpen,
                perRecordRightsRequirement: .none,
                attributionNotice: "SWE-Gym trajectories licensed under MIT."
            )
        ),
        CorpusCatalogEntry(
            identity: CorpusSourceIdentity(
                id: "institutional-books-hl", repoID: "institutional/institutional-books-hl",
                platform: .huggingFace, adapterKind: .hfDatasetsServerBounded, defaultSplit: "train"
            ),
            taxonomy: CorpusTaxonomy(
                languages: [.en, .multilingual], domain: .general, stage: .pretrain,
                format: .parquet, tokenEstimateBillions: 242.0, pinnedRevision: "rev-inst-books-1"
            ),
            rights: CorpusRightsProfile(
                catalogMetadataLicenseSPDX: "CC-BY-NC-4.0", licenseClass: .nonCommercialOnly,
                perRecordRightsRequirement: .prohibitedForCommercial,
                attributionNotice: "Institutional Books 1.0 non-commercial research only."
            )
        ),
        CorpusCatalogEntry(
            identity: CorpusSourceIdentity(
                id: "local-jsonl", repoID: "local/contained-jsonl",
                platform: .local, adapterKind: .localContainedJSONL, defaultSplit: "train"
            ),
            taxonomy: CorpusTaxonomy(
                languages: [.multilingual], domain: .general, stage: .sft,
                format: .jsonl, tokenEstimateBillions: 0.1, pinnedRevision: "local"
            ),
            rights: CorpusRightsProfile(
                catalogMetadataLicenseSPDX: "CC-BY-4.0", licenseClass: .cleanOpen,
                perRecordRightsRequirement: .none,
                attributionNotice: "User-provided root-contained local JSONL corpus."
            )
        ),
    ]
}

extension GlobalCorpusCatalog {
    static let europeanAndRussianEntries: [CorpusCatalogEntry] = [
        CorpusCatalogEntry(
            identity: CorpusSourceIdentity(
                id: "french-science-commons", repoID: "PleIAs/French-Science-Commons",
                platform: .huggingFace, adapterKind: .hfDatasetsServerBounded
            ),
            taxonomy: CorpusTaxonomy(
                languages: [.fr], domain: .science, stage: .pretrain,
                format: .parquet, tokenEstimateBillions: 18.0, pinnedRevision: "rev-fr-sci-v1"
            ),
            rights: CorpusRightsProfile(
                catalogMetadataLicenseSPDX: "CC-BY-4.0", licenseClass: .cleanOpen,
                perRecordRightsRequirement: .none,
                attributionNotice: "PleIAs French Science Commons under CC-BY-4.0."
            )
        ),
        CorpusCatalogEntry(
            identity: CorpusSourceIdentity(
                id: "alia-es-biomedical", repoID: "SINAI/ALIA-es-biomedical",
                platform: .huggingFace, adapterKind: .hfDatasetsServerBounded
            ),
            taxonomy: CorpusTaxonomy(
                languages: [.es], domain: .biomedical, stage: .pretrain,
                format: .parquet, tokenEstimateBillions: 9.5, pinnedRevision: "rev-alia-es-v1"
            ),
            rights: CorpusRightsProfile(
                catalogMetadataLicenseSPDX: "CC-BY-4.0", licenseClass: .cleanOpen,
                perRecordRightsRequirement: .none,
                attributionNotice: "SINAI ALIA Spanish biomedical corpus under CC-BY-4.0."
            )
        ),
        CorpusCatalogEntry(
            identity: CorpusSourceIdentity(
                id: "evol-instruct-spanish", repoID: "FreedomIntelligence/evol-instruct-spanish",
                platform: .huggingFace, adapterKind: .hfDatasetsServerBounded
            ),
            taxonomy: CorpusTaxonomy(
                languages: [.es], domain: .qa, stage: .sft,
                format: .jsonl, tokenEstimateBillions: 0.2, pinnedRevision: "rev-evol-es-v1"
            ),
            rights: CorpusRightsProfile(
                catalogMetadataLicenseSPDX: "Apache-2.0", licenseClass: .proprietaryTeacherToS,
                perRecordRightsRequirement: .prohibitedForCommercial,
                requiresExternalAgreement: true,
                attributionNotice: "Distilled from proprietary teacher outputs carrying competitive ToS restrictions."
            )
        ),
        CorpusCatalogEntry(
            identity: CorpusSourceIdentity(
                id: "russian-pd", repoID: "PleIAs/Russian-PD",
                platform: .huggingFace, adapterKind: .hfDatasetsServerBounded
            ),
            taxonomy: CorpusTaxonomy(
                languages: [.ru], domain: .science, stage: .pretrain,
                format: .parquet, tokenEstimateBillions: 14.0, pinnedRevision: "rev-ru-pd-v1"
            ),
            rights: CorpusRightsProfile(
                catalogMetadataLicenseSPDX: "CC0-1.0", licenseClass: .cleanOpen,
                perRecordRightsRequirement: .none,
                attributionNotice: "PleIAs Russian Public Domain corpus under CC0-1.0."
            )
        ),
        CorpusCatalogEntry(
            identity: CorpusSourceIdentity(
                id: "german-commons", repoID: "coral-nlp/german-commons",
                platform: .huggingFace, adapterKind: .hfDatasetsServerBounded
            ),
            taxonomy: CorpusTaxonomy(
                languages: [.de], domain: .science, stage: .pretrain,
                format: .parquet, tokenEstimateBillions: 28.0, pinnedRevision: "rev-de-commons-v1"
            ),
            rights: CorpusRightsProfile(
                catalogMetadataLicenseSPDX: "CC-BY-4.0", licenseClass: .cleanOpen,
                perRecordRightsRequirement: .none,
                attributionNotice: "Coral-NLP German Commons open corpus under CC-BY-4.0."
            )
        ),
        CorpusCatalogEntry(
            identity: CorpusSourceIdentity(
                id: "ptbr-scielo", repoID: "dataseek/ptbr-scielo",
                platform: .huggingFace, adapterKind: .hfDatasetsServerBounded
            ),
            taxonomy: CorpusTaxonomy(
                languages: [.pt], domain: .science, stage: .pretrain,
                format: .parquet, tokenEstimateBillions: 4.5, pinnedRevision: "rev-ptbr-scielo-v1"
            ),
            rights: CorpusRightsProfile(
                catalogMetadataLicenseSPDX: "CC-BY-4.0", licenseClass: .cleanOpen,
                perRecordRightsRequirement: .none,
                attributionNotice: "SciELO Portuguese scientific publications under CC-BY-4.0."
            )
        ),
        CorpusCatalogEntry(
            identity: CorpusSourceIdentity(
                id: "corpus-carolina", repoID: "carolina-c4ai/corpus-carolina",
                platform: .huggingFace, adapterKind: .hfDatasetsServerBounded
            ),
            taxonomy: CorpusTaxonomy(
                languages: [.pt], domain: .general, stage: .pretrain,
                format: .parquet, tokenEstimateBillions: 0.8, pinnedRevision: "rev-carolina-v1"
            ),
            rights: CorpusRightsProfile(
                catalogMetadataLicenseSPDX: "CC-BY-NC-SA-4.0", licenseClass: .nonCommercialOnly,
                perRecordRightsRequirement: .prohibitedForCommercial,
                attributionNotice: "Corpus Carolina is CC-BY-NC-SA-4.0 (non-commercial share-alike)."
            )
        ),
    ]
}

extension GlobalCorpusCatalog {
    static let asianAndArabicEntries: [CorpusCatalogEntry] = [
        CorpusCatalogEntry(
            identity: CorpusSourceIdentity(
                id: "openscience-zh-sft", repoID: "zake7749/OpenScience-Chinese-Reasoning-SFT",
                platform: .huggingFace, adapterKind: .hfDatasetsServerBounded
            ),
            taxonomy: CorpusTaxonomy(
                languages: [.zh], domain: .science, stage: .cot,
                format: .jsonl, tokenEstimateBillions: 2.1, pinnedRevision: "rev-zh-sci-v1"
            ),
            rights: CorpusRightsProfile(
                catalogMetadataLicenseSPDX: "Apache-2.0", licenseClass: .cleanOpen,
                perRecordRightsRequirement: .none,
                attributionNotice: "OpenScience Chinese Reasoning SFT under Apache-2.0."
            )
        ),
        CorpusCatalogEntry(
            identity: CorpusSourceIdentity(
                id: "ascat-arabic-sci", repoID: "NAMAA-Space/ASCAT-Arabic-Scientific-Translation",
                platform: .huggingFace, adapterKind: .hfDatasetsServerBounded
            ),
            taxonomy: CorpusTaxonomy(
                languages: [.ar], domain: .science, stage: .sft,
                format: .parquet, tokenEstimateBillions: 1.8, pinnedRevision: "rev-ascat-ar-v1"
            ),
            rights: CorpusRightsProfile(
                catalogMetadataLicenseSPDX: "CC-BY-4.0", licenseClass: .cleanOpen,
                perRecordRightsRequirement: .none,
                attributionNotice: "NAMAA-Space Arabic Scientific Translation under CC-BY-4.0."
            )
        ),
        CorpusCatalogEntry(
            identity: CorpusSourceIdentity(
                id: "swallow-code-ja", repoID: "tokyotech-llm/swallow-code",
                platform: .huggingFace, adapterKind: .hfDatasetsServerBounded
            ),
            taxonomy: CorpusTaxonomy(
                languages: [.ja, .en], domain: .code, stage: .midtrain,
                format: .parquet, tokenEstimateBillions: 16.0, pinnedRevision: "rev-swallow-code-v1"
            ),
            rights: CorpusRightsProfile(
                catalogMetadataLicenseSPDX: "Apache-2.0", licenseClass: .cleanOpen,
                perRecordRightsRequirement: .none,
                attributionNotice: "TokyoTech Swallow Code under Apache-2.0."
            )
        ),
        CorpusCatalogEntry(
            identity: CorpusSourceIdentity(
                id: "kocommercial-ko", repoID: "MarkrAI/KoCommercial-Dataset",
                platform: .huggingFace, adapterKind: .hfDatasetsServerBounded
            ),
            taxonomy: CorpusTaxonomy(
                languages: [.ko], domain: .qa, stage: .sft,
                format: .parquet, tokenEstimateBillions: 1.2, pinnedRevision: "rev-kocommercial-v1"
            ),
            rights: CorpusRightsProfile(
                catalogMetadataLicenseSPDX: "Apache-2.0", licenseClass: .cleanOpen,
                perRecordRightsRequirement: .none,
                attributionNotice: "MarkrAI KoCommercial Korean dataset under Apache-2.0."
            )
        ),
    ]
}

extension GlobalCorpusCatalog {
    static let unavailableEntries: [CorpusCatalogEntry] = [
        CorpusCatalogEntry(
            identity: CorpusSourceIdentity(
                id: "ai-hub-korean", repoID: "aihub/korean-portal-corpus",
                platform: .aiHub, adapterKind: .aiHubPortal
            ),
            taxonomy: CorpusTaxonomy(
                languages: [.ko], domain: .science, stage: .pretrain,
                format: .jsonl, tokenEstimateBillions: 35.0, pinnedRevision: "portal-unbundled"
            ),
            rights: CorpusRightsProfile(
                catalogMetadataLicenseSPDX: "LicenseRef-AIHub-NonRedistributable",
                licenseClass: .nonCommercialOnly,
                perRecordRightsRequirement: .prohibitedForCommercial,
                gated: true, requiresExternalAgreement: true,
                attributionNotice: "AI-Hub requires interactive NIA portal login and prohibits redistribution."
            )
        ),
        CorpusCatalogEntry(
            identity: CorpusSourceIdentity(
                id: "klue-gated", repoID: "klue/klue-gated-portal",
                platform: .kluePortal, adapterKind: .klueGatedPortal
            ),
            taxonomy: CorpusTaxonomy(
                languages: [.ko], domain: .qa, stage: .sft,
                format: .jsonl, tokenEstimateBillions: 0.3, pinnedRevision: "portal-unbundled"
            ),
            rights: CorpusRightsProfile(
                catalogMetadataLicenseSPDX: "CC-BY-SA-4.0", licenseClass: .nonCommercialOnly,
                perRecordRightsRequirement: .prohibitedForCommercial,
                gated: true, requiresExternalAgreement: true,
                attributionNotice: "KLUE gated portal downloads are not bundled."
            )
        ),
        CorpusCatalogEntry(
            identity: CorpusSourceIdentity(
                id: "commoncrawl-raw-warc", repoID: "commoncrawl/raw-warc",
                platform: .commonCrawl, adapterKind: .commonCrawlRawWARC
            ),
            taxonomy: CorpusTaxonomy(
                languages: [.multilingual], domain: .general, stage: .pretrain,
                format: .warc, tokenEstimateBillions: 12000.0, pinnedRevision: "warc-unbundled"
            ),
            rights: CorpusRightsProfile(
                catalogMetadataLicenseSPDX: "ODC-By-1.0", licenseClass: .databaseAttribution,
                perRecordRightsRequirement: .requiresPerRecordCommercialFlag,
                attributionNotice: "Raw CommonCrawl WARC ingestion is not bundled."
            )
        ),
        CorpusCatalogEntry(
            identity: CorpusSourceIdentity(
                id: "c4-raw-warc", repoID: "allenai/c4-raw-warc",
                platform: .commonCrawl, adapterKind: .c4RawWARC
            ),
            taxonomy: CorpusTaxonomy(
                languages: [.en], domain: .general, stage: .pretrain,
                format: .warc, tokenEstimateBillions: 156.0, pinnedRevision: "warc-unbundled"
            ),
            rights: CorpusRightsProfile(
                catalogMetadataLicenseSPDX: "ODC-By-1.0", licenseClass: .databaseAttribution,
                perRecordRightsRequirement: .requiresPerRecordCommercialFlag,
                attributionNotice: "Raw C4 WARC reconstruction is not bundled."
            )
        ),
    ]
}
