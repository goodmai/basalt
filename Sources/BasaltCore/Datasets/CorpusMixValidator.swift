import Foundation

public struct CorpusMixSourceSelection: Sendable, Codable, Equatable {
    public var sourceID: String
    public var weight: Double
    public var split: String?
    public var revision: String?
    public var localPath: String?
    public var contentDigest: CorpusContentDigest?

    public init(
        sourceID: String,
        weight: Double,
        split: String? = nil,
        revision: String? = nil,
        localPath: String? = nil,
        contentDigest: CorpusContentDigest? = nil
    ) {
        self.sourceID = sourceID
        self.weight = weight
        self.split = split
        self.revision = revision
        self.localPath = localPath
        self.contentDigest = contentDigest
    }
}

public struct CorpusContentDigest: Sendable, Codable, Equatable {
    public let sha256: String
    public let byteLength: Int

    public init(sha256: String, byteLength: Int) {
        self.sha256 = sha256
        self.byteLength = byteLength
    }
}

public struct CorpusSamplerAlgorithm: Sendable, Codable, Equatable {
    public let samplerID: String
    public let orderingRule: String

    public static let defaultAlgorithm = CorpusSamplerAlgorithm(
        samplerID: "splitmix64-quota-v1",
        orderingRule: "source-id-asc-then-row-id-asc-seeded-shuffle"
    )

    public init(samplerID: String, orderingRule: String) {
        self.samplerID = samplerID
        self.orderingRule = orderingRule
    }
}

public struct CorpusSamplingSpec: Sendable, Codable, Equatable {
    public static let defaultTokenizerID = "default"
    public static let supportedTokenizerIDs: Set<String> = ["default", "approx-whitespace-unicode-v1"]

    public var split: String
    public var tokenizerID: String
    public var seed: UInt64
    public var rowBudget: Int
    public var tokenBudget: Int
    public var algorithm: CorpusSamplerAlgorithm

    public init(
        split: String = "train",
        tokenizerID: String = defaultTokenizerID,
        seed: UInt64 = 42,
        rowBudget: Int = 512,
        tokenBudget: Int = 262_144,
        algorithm: CorpusSamplerAlgorithm = .defaultAlgorithm
    ) {
        self.split = split
        self.tokenizerID = tokenizerID
        self.seed = seed
        self.rowBudget = rowBudget
        self.tokenBudget = tokenBudget
        self.algorithm = algorithm
    }
}

public struct CorpusMixRequest: Sendable, Codable, Equatable {
    public var sources: [CorpusMixSourceSelection]
    public var compliance: CorpusComplianceConfig
    public var sampling: CorpusSamplingSpec

    public init(
        sources: [CorpusMixSourceSelection],
        compliance: CorpusComplianceConfig = CorpusComplianceConfig(),
        sampling: CorpusSamplingSpec = CorpusSamplingSpec()
    ) {
        self.sources = sources
        self.compliance = compliance
        self.sampling = sampling
    }
}

public struct ResolvedCorpusSource: Sendable, Codable, Equatable {
    public let sourceID: String
    public let repoID: String
    public let adapterKind: CorpusAdapterKind
    public let weight: Double
    public let split: String
    public let pinnedRevision: String
    public let catalogMetadataLicenseSPDX: String
    public let licenseClass: CorpusLicenseClass
    public let perRecordRightsRequirement: PerRecordRightsRequirement
    public let localPath: String?
    public let contentDigest: CorpusContentDigest?

    public var immutableRevisionOrContentSHA256: String {
        if let contentDigest {
            return "sha256:\(contentDigest.sha256):bytes:\(contentDigest.byteLength)"
        }
        return pinnedRevision
    }

    public init(
        entry: CorpusCatalogEntry,
        selection: CorpusMixSourceSelection,
        defaultSplit: String
    ) {
        self.sourceID = entry.id
        self.repoID = entry.repoID
        self.adapterKind = entry.adapterKind
        self.weight = selection.weight
        let chosenSplit = selection.split?.trimmingCharacters(in: .whitespacesAndNewlines)
        self.split = (chosenSplit?.isEmpty == false ? chosenSplit : nil) ?? defaultSplit
        let chosenRev = selection.revision?.trimmingCharacters(in: .whitespacesAndNewlines)
        self.pinnedRevision = (chosenRev?.isEmpty == false ? chosenRev : nil) ?? entry.pinnedRevision
        self.catalogMetadataLicenseSPDX = entry.catalogMetadataLicenseSPDX
        self.licenseClass = entry.licenseClass
        self.perRecordRightsRequirement = entry.perRecordRightsRequirement
        self.localPath = selection.localPath
        self.contentDigest = selection.contentDigest
    }

    public func withContentDigest(_ digest: CorpusContentDigest) -> ResolvedCorpusSource {
        ResolvedCorpusSource(
            identity: CorpusSourceIdentity(
                id: sourceID, repoID: repoID, platform: .local,
                adapterKind: adapterKind, defaultSplit: split
            ),
            rights: CorpusRightsProfile(
                catalogMetadataLicenseSPDX: catalogMetadataLicenseSPDX,
                licenseClass: licenseClass,
                perRecordRightsRequirement: perRecordRightsRequirement,
                attributionNotice: ""
            ),
            weight: weight,
            pinnedRevision: pinnedRevision,
            localPath: localPath,
            contentDigest: digest
        )
    }

    public init(
        identity: CorpusSourceIdentity,
        rights: CorpusRightsProfile,
        weight: Double,
        pinnedRevision: String,
        localPath: String? = nil,
        contentDigest: CorpusContentDigest? = nil
    ) {
        self.sourceID = identity.id
        self.repoID = identity.repoID
        self.adapterKind = identity.adapterKind
        self.weight = weight
        self.split = identity.defaultSplit
        self.pinnedRevision = pinnedRevision
        self.catalogMetadataLicenseSPDX = rights.catalogMetadataLicenseSPDX
        self.licenseClass = rights.licenseClass
        self.perRecordRightsRequirement = rights.perRecordRightsRequirement
        self.localPath = localPath
        self.contentDigest = contentDigest
    }
}

public struct CorpusMixIdentity: Sendable, Codable, Equatable {
    public let mixID: String
    public let manifestSHA256: String
    public let selectedRowsFingerprintSHA256: String?

    public init(
        mixID: String,
        manifestSHA256: String,
        selectedRowsFingerprintSHA256: String? = nil
    ) {
        self.mixID = mixID
        self.manifestSHA256 = manifestSHA256
        self.selectedRowsFingerprintSHA256 = selectedRowsFingerprintSHA256
    }
}

public struct CorpusMixPolicySnapshot: Sendable, Codable, Equatable {
    public let commercialOnly: Bool
    public let perRecordRightsPolicy: PerRecordRightsPolicy
    public let optInAcknowledgements: [String]
    public let swhidExclusions: [String]
    public let redactPII: Bool
    public let licenseGatePassed: Bool

    public init(
        commercialOnly: Bool,
        perRecordRightsPolicy: PerRecordRightsPolicy,
        optInAcknowledgements: [String],
        swhidExclusions: [String],
        redactPII: Bool,
        licenseGatePassed: Bool = true
    ) {
        self.commercialOnly = commercialOnly
        self.perRecordRightsPolicy = perRecordRightsPolicy
        self.optInAcknowledgements = optInAcknowledgements
        self.swhidExclusions = swhidExclusions
        self.redactPII = redactPII
        self.licenseGatePassed = licenseGatePassed
    }
}

public struct EUAIActProvenanceManifest: Sendable, Codable, Equatable {
    public let schemaVersion: String
    public let mixID: String
    public let manifestSHA256: String
    public let selectedRowsFingerprintSHA256: String?
    public let commercialOnly: Bool
    public let perRecordRightsPolicy: PerRecordRightsPolicy
    public let sources: [ResolvedCorpusSource]
    public let optInAcknowledgements: [String]
    public let swhidExclusionsCount: Int
    public let swhidExclusionsDigest: String
    public let sampling: CorpusSamplingSpec
    public let piiRedactionEnabled: Bool

    public init(
        identity: CorpusMixIdentity,
        policy: CorpusMixPolicySnapshot,
        sources: [ResolvedCorpusSource],
        swhidExclusionsDigest: String,
        sampling: CorpusSamplingSpec,
        schemaVersion: String = "eu-ai-act-provenance-v1"
    ) {
        self.schemaVersion = schemaVersion
        self.mixID = identity.mixID
        self.manifestSHA256 = identity.manifestSHA256
        self.selectedRowsFingerprintSHA256 = identity.selectedRowsFingerprintSHA256
        self.commercialOnly = policy.commercialOnly
        self.perRecordRightsPolicy = policy.perRecordRightsPolicy
        self.sources = sources
        self.optInAcknowledgements = policy.optInAcknowledgements
        self.swhidExclusionsCount = policy.swhidExclusions.count
        self.swhidExclusionsDigest = swhidExclusionsDigest
        self.sampling = sampling
        self.piiRedactionEnabled = policy.redactPII
    }

    public func canonicalJSONData() throws(BasaltError) -> Data {
        try CanonicalManifestDigest.canonicalJSONData(self)
    }
}

public struct ValidatedCorpusMix: Sendable, Codable, Equatable {
    public let mixID: String
    public let manifestSHA256: String
    public let selectedRowsFingerprintSHA256: String?
    public let resolvedSources: [ResolvedCorpusSource]
    public let optInAcknowledgements: [String]
    public let perRecordRightsPolicy: PerRecordRightsPolicy
    public let commercialOnly: Bool
    public let licenseGatePassed: Bool
    public let swhidExclusions: [String]
    public let redactPII: Bool
    public let sampling: CorpusSamplingSpec
    public let warnings: [String]
    public let provenance: EUAIActProvenanceManifest

    public init(
        identity: CorpusMixIdentity,
        policy: CorpusMixPolicySnapshot,
        resolvedSources: [ResolvedCorpusSource],
        sampling: CorpusSamplingSpec,
        warnings: [String],
        provenance: EUAIActProvenanceManifest
    ) {
        self.mixID = identity.mixID
        self.manifestSHA256 = identity.manifestSHA256
        self.selectedRowsFingerprintSHA256 = identity.selectedRowsFingerprintSHA256
        self.resolvedSources = resolvedSources
        self.optInAcknowledgements = policy.optInAcknowledgements
        self.perRecordRightsPolicy = policy.perRecordRightsPolicy
        self.commercialOnly = policy.commercialOnly
        self.licenseGatePassed = policy.licenseGatePassed
        self.swhidExclusions = policy.swhidExclusions
        self.redactPII = policy.redactPII
        self.sampling = sampling
        self.warnings = warnings
        self.provenance = provenance
    }

    public func verifyIntegrity() throws(BasaltError) {
        guard licenseGatePassed else {
            throw .invalidRequestStructure(details: "mix_license_gate_not_passed")
        }
        let policy = CorpusMixPolicySnapshot(
            commercialOnly: commercialOnly,
            perRecordRightsPolicy: perRecordRightsPolicy,
            optInAcknowledgements: optInAcknowledgements,
            swhidExclusions: swhidExclusions,
            redactPII: redactPII,
            licenseGatePassed: licenseGatePassed
        )
        let recomputed = try CorpusMixValidator.computeManifestSHA256(
            resolvedSources: resolvedSources,
            policy: policy,
            sampling: sampling,
            selectedRowsFingerprintSHA256: selectedRowsFingerprintSHA256
        )
        guard recomputed == manifestSHA256,
              provenance.manifestSHA256 == manifestSHA256,
              provenance.mixID == mixID,
              provenance.selectedRowsFingerprintSHA256 == selectedRowsFingerprintSHA256 else {
            throw .invalidRequestStructure(details: "mix_manifest_integrity_mismatch")
        }
    }

    public func sealed(
        resolvedSources updatedSources: [ResolvedCorpusSource],
        selectedRowsFingerprintSHA256 fingerprint: String
    ) throws(BasaltError) -> ValidatedCorpusMix {
        let canonical = updatedSources.sorted { $0.sourceID.lowercased() < $1.sourceID.lowercased() }
        let policy = CorpusMixPolicySnapshot(
            commercialOnly: commercialOnly,
            perRecordRightsPolicy: perRecordRightsPolicy,
            optInAcknowledgements: optInAcknowledgements,
            swhidExclusions: swhidExclusions,
            redactPII: redactPII,
            licenseGatePassed: licenseGatePassed
        )
        return try CorpusMixValidator.buildValidatedMix(
            resolvedSources: canonical,
            policy: policy,
            sampling: sampling,
            warnings: warnings,
            selectedRowsFingerprintSHA256: fingerprint
        )
    }
}

public struct SampledCorpusRow: Sendable, Codable, Equatable, Identifiable {
    public let id: String
    public let sourceID: String
    public let text: String
    public let tokenCount: Int
    public let split: String

    public init(id: String, sourceID: String, text: String, tokenCount: Int, split: String) {
        self.id = id
        self.sourceID = sourceID
        self.text = text
        self.tokenCount = tokenCount
        self.split = split
    }
}

public struct SampledCorpusBatch: Sendable, Codable, Equatable {
    public let mixID: String
    public let manifestSHA256: String
    public let rows: [SampledCorpusRow]
    public let totalTokens: Int
    public let rejectedCounts: [String: Int]
    public let selectedRowsFingerprintSHA256: String

    public var rowMembershipSHA256: String { selectedRowsFingerprintSHA256 }

    public init(
        mixID: String,
        manifestSHA256: String,
        rows: [SampledCorpusRow],
        totalTokens: Int,
        rejectedCounts: [String: Int],
        selectedRowsFingerprintSHA256: String
    ) {
        self.mixID = mixID
        self.manifestSHA256 = manifestSHA256
        self.rows = rows
        self.totalTokens = totalTokens
        self.rejectedCounts = rejectedCounts
        self.selectedRowsFingerprintSHA256 = selectedRowsFingerprintSHA256
    }
}

public struct CorpusInspectResult: Sendable, Codable, Equatable {
    public let mixID: String
    public let manifestSHA256: String
    public let selectedRowsFingerprintSHA256: String
    public let sealedMix: ValidatedCorpusMix
    public let totalRows: Int
    public let totalTokens: Int
    public let rejectedCounts: [String: Int]
    public let tokenLengthHistogram: [Int]
    public let previewRows: [SampledCorpusRow]
    public let provenance: EUAIActProvenanceManifest

    public var rowMembershipSHA256: String { selectedRowsFingerprintSHA256 }

    public init(batch: SampledCorpusBatch, sealedMix: ValidatedCorpusMix, maxPreviewRows: Int) {
        self.mixID = sealedMix.mixID
        self.manifestSHA256 = sealedMix.manifestSHA256
        self.selectedRowsFingerprintSHA256 = batch.selectedRowsFingerprintSHA256
        self.sealedMix = sealedMix
        self.totalRows = batch.rows.count
        self.totalTokens = batch.totalTokens
        self.rejectedCounts = batch.rejectedCounts
        self.tokenLengthHistogram = CorpusRowBudgetSampler.histogram(for: batch.rows)
        self.previewRows = Array(batch.rows.prefix(max(0, min(maxPreviewRows, 64))))
        self.provenance = sealedMix.provenance
    }
}

public protocol CorpusExecutionHost: Sendable {
    func inspectMix(
        _ mix: ValidatedCorpusMix,
        maxPreviewRows: Int
    ) async throws(BasaltError) -> CorpusInspectResult

    func verifyMixBeforeRun(_ mix: ValidatedCorpusMix) async throws(BasaltError) -> SampledCorpusBatch

    func materializeForTraining(
        mix: ValidatedCorpusMix,
        expectedManifestSHA256: String
    ) async throws(BasaltError) -> SampledCorpusBatch
}

public struct UnavailableCorpusExecutionHost: CorpusExecutionHost {
    public init() {}

    public func inspectMix(
        _ mix: ValidatedCorpusMix,
        maxPreviewRows: Int
    ) async throws(BasaltError) -> CorpusInspectResult {
        throw .inferenceHardwareFailure(reason: "hostUnavailable: corpus execution host is not configured")
    }

    public func verifyMixBeforeRun(_ mix: ValidatedCorpusMix) async throws(BasaltError) -> SampledCorpusBatch {
        throw .inferenceHardwareFailure(reason: "hostUnavailable: corpus execution host is not configured")
    }

    public func materializeForTraining(
        mix: ValidatedCorpusMix,
        expectedManifestSHA256: String
    ) async throws(BasaltError) -> SampledCorpusBatch {
        throw .inferenceHardwareFailure(reason: "hostUnavailable: corpus execution host is not configured")
    }
}
