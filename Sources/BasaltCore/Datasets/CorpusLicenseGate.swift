import Foundation

public enum PerRecordRightsPolicy: String, CaseIterable, Codable, Sendable, Equatable {
    case failClosedCommercial
    case allowPermissiveResearch
}

public struct CorpusRecordRights: Sendable, Codable, Equatable {
    public var licenseSPDX: String?
    public var commercialUse: Bool?
    public var swhid: String?
    public var restrictedReason: String?

    public init(
        licenseSPDX: String? = nil,
        commercialUse: Bool? = nil,
        swhid: String? = nil,
        restrictedReason: String? = nil
    ) {
        self.licenseSPDX = licenseSPDX
        self.commercialUse = commercialUse
        self.swhid = swhid
        self.restrictedReason = restrictedReason
    }
}

public struct CorpusRecord: Sendable, Codable, Equatable, Identifiable {
    public let id: String
    public let sourceID: String
    public let text: String
    public let split: String
    public let language: String?
    public let rights: CorpusRecordRights

    public init(
        id: String,
        sourceID: String,
        text: String,
        split: String = "train",
        language: String? = nil,
        rights: CorpusRecordRights = CorpusRecordRights()
    ) {
        self.id = id
        self.sourceID = sourceID
        self.text = text
        self.split = split
        self.language = language
        self.rights = rights
    }
}

public struct CorpusComplianceConfig: Sendable, Codable, Equatable {
    public var commercialOnly: Bool
    public var perRecordRightsPolicy: PerRecordRightsPolicy
    public var optInAcknowledgements: Set<String>
    public var swhidExclusions: Set<String>
    public var redactPII: Bool

    public init(
        commercialOnly: Bool = true,
        perRecordRightsPolicy: PerRecordRightsPolicy = .failClosedCommercial,
        optInAcknowledgements: Set<String> = [],
        swhidExclusions: Set<String> = [],
        redactPII: Bool = true
    ) {
        self.commercialOnly = commercialOnly
        self.perRecordRightsPolicy = perRecordRightsPolicy
        self.optInAcknowledgements = optInAcknowledgements
        self.swhidExclusions = swhidExclusions
        self.redactPII = redactPII
    }
}

public struct CorpusGateDecision: Sendable, Codable, Equatable {
    public let allowed: Bool
    public let reasonCode: String?
    public let warnings: [String]

    public init(allowed: Bool, reasonCode: String? = nil, warnings: [String] = []) {
        self.allowed = allowed
        self.reasonCode = reasonCode
        self.warnings = warnings
    }
}

public enum CorpusLicenseGate {
    public static let cleanCommercialSPDX: Set<String> = [
        "cc-by-4.0", "cc-by-3.0", "cc-by-2.0", "cc0-1.0",
        "apache-2.0", "mit", "bsd-2-clause", "bsd-3-clause",
        "isc", "mpl-2.0", "unlicense", "public-domain",
    ]

    public static func evaluateSource(
        _ entry: CorpusCatalogEntry,
        config: CorpusComplianceConfig
    ) -> CorpusGateDecision {
        guard entry.available else {
            let reason = entry.unavailableReason ?? CorpusAdapterKind.unavailablePortalReason
            return CorpusGateDecision(allowed: false, reasonCode: "adapter_unavailable:\(reason)")
        }
        if let commercialFailure = checkCommercialSourceEligibility(entry, config: config) {
            return commercialFailure
        }
        if let optInFailure = checkRequiredOptIns(entry, config: config) {
            return optInFailure
        }
        var warnings: [String] = []
        if entry.licenseClass == .databaseAttribution {
            warnings.append("catalog_metadata_only:\(entry.id):ODC-By_requires_per_record_rights")
        }
        if entry.licenseClass == .mixedPerRecord {
            warnings.append("mixed_per_record_license:\(entry.id):per_record_filter_enforced")
        }
        if entry.licenseClass == .swhidPointer {
            warnings.append("swhid_opt_out_enforced:\(entry.id)")
        }
        return CorpusGateDecision(allowed: true, reasonCode: nil, warnings: warnings)
    }

    public static func isCanonicalSWHID(_ raw: String) -> Bool {
        let parts = raw.split(separator: ":", omittingEmptySubsequences: false)
        guard parts.count == 4, parts[0] == "swh", parts[1] == "1" else { return false }
        let kinds: Set<Substring> = ["cnt", "dir", "rel", "rev", "snp"]
        guard kinds.contains(parts[2]), parts[3].utf8.count == 40 else { return false }
        return parts[3].utf8.allSatisfy { (48...57).contains($0) || (97...102).contains($0) }
    }

    public static func evaluateRecord(
        _ record: CorpusRecord,
        entry: CorpusCatalogEntry,
        config: CorpusComplianceConfig
    ) -> CorpusGateDecision {
        let normalizedExclusions = Set(config.swhidExclusions.map { $0.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() })
        let normalizedSWHID = record.rights.swhid?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        if entry.perRecordRightsRequirement == .requiresSWHIDAgreementAndOptOutCheck {
            guard !normalizedSWHID.isEmpty, isCanonicalSWHID(normalizedSWHID) else {
                return CorpusGateDecision(allowed: false, reasonCode: "missing_or_invalid_swhid")
            }
        }
        if !normalizedSWHID.isEmpty, normalizedExclusions.contains(normalizedSWHID) {
            return CorpusGateDecision(allowed: false, reasonCode: "swhid_opted_out")
        }
        if let restricted = record.rights.restrictedReason?.trimmingCharacters(in: .whitespacesAndNewlines),
           !restricted.isEmpty {
            return CorpusGateDecision(allowed: false, reasonCode: "record_restricted")
        }
        let enforceCommercial = config.commercialOnly || config.perRecordRightsPolicy == .failClosedCommercial
        guard enforceCommercial else {
            return CorpusGateDecision(allowed: true)
        }
        return evaluateCommercialRecordRights(record.rights, entry: entry)
    }

    public static func isCommercialSPDX(_ raw: String?) -> Bool {
        guard let trimmed = raw?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
              !trimmed.isEmpty else {
            return false
        }
        if trimmed.contains("nc") && (trimmed.contains("cc-by-nc") || trimmed.contains("non-commercial")) {
            return false
        }
        return cleanCommercialSPDX.contains(trimmed)
    }

    private static func checkCommercialSourceEligibility(
        _ entry: CorpusCatalogEntry,
        config: CorpusComplianceConfig
    ) -> CorpusGateDecision? {
        guard config.commercialOnly else { return nil }
        if !entry.commercialMetadataEligible || entry.perRecordRightsRequirement == .prohibitedForCommercial {
            return CorpusGateDecision(allowed: false, reasonCode: "commercial_only_license_rejected:\(entry.id)")
        }
        switch entry.licenseClass {
        case .nonCommercialOnly, .proprietaryTeacherToS, .unknown:
            return CorpusGateDecision(allowed: false, reasonCode: "commercial_only_license_rejected:\(entry.id)")
        case .cleanOpen, .databaseAttribution, .swhidPointer, .mixedPerRecord:
            return nil
        }
    }

    private static func checkRequiredOptIns(
        _ entry: CorpusCatalogEntry,
        config: CorpusComplianceConfig
    ) -> CorpusGateDecision? {
        let acks = Set(config.optInAcknowledgements.map { $0.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() })
        if entry.gated {
            let accepted = acks.contains("gated:\(entry.id.lowercased())")
                || acks.contains("gated:\(entry.repoID.lowercased())")
            if !accepted {
                return CorpusGateDecision(allowed: false, reasonCode: "missing_opt_in:gated:\(entry.id)")
            }
        }
        if entry.requiresExternalAgreement || entry.licenseClass == .swhidPointer {
            let accepted = acks.contains("swhid-agreement")
                || acks.contains("agreement:\(entry.id.lowercased())")
                || acks.contains("agreement:\(entry.repoID.lowercased())")
            if !accepted {
                return CorpusGateDecision(allowed: false, reasonCode: "missing_opt_in:agreement:\(entry.id)")
            }
        }
        if !config.commercialOnly, entry.licenseClass == .proprietaryTeacherToS,
           !acks.contains("proprietary-teacher-tos") {
            return CorpusGateDecision(allowed: false, reasonCode: "missing_opt_in:proprietary-teacher-tos")
        }
        if !config.commercialOnly, entry.licenseClass == .nonCommercialOnly,
           !acks.contains("non-commercial-research") {
            return CorpusGateDecision(allowed: false, reasonCode: "missing_opt_in:non-commercial-research")
        }
        return nil
    }

    private static func evaluateCommercialRecordRights(
        _ rights: CorpusRecordRights,
        entry: CorpusCatalogEntry
    ) -> CorpusGateDecision {
        if entry.perRecordRightsRequirement == .prohibitedForCommercial {
            return CorpusGateDecision(allowed: false, reasonCode: "commercial_only_source_prohibited")
        }
        if rights.commercialUse == false {
            return CorpusGateDecision(allowed: false, reasonCode: "per_record_non_commercial")
        }
        if let spdx = rights.licenseSPDX, !spdx.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
           !isCommercialSPDX(spdx) {
            return CorpusGateDecision(allowed: false, reasonCode: "per_record_non_commercial_spdx")
        }
        switch entry.perRecordRightsRequirement {
        case .none:
            return CorpusGateDecision(allowed: true)
        case .requiresPerRecordCommercialFlag:
            let hasExplicitCommercial = rights.commercialUse == true || isCommercialSPDX(rights.licenseSPDX)
            return hasExplicitCommercial
                ? CorpusGateDecision(allowed: true)
                : CorpusGateDecision(allowed: false, reasonCode: "missing_per_record_commercial_rights")
        case .requiresSWHIDAgreementAndOptOutCheck:
            let hasSWHID = !(rights.swhid?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ?? true)
            let hasCommercial = rights.commercialUse == true || isCommercialSPDX(rights.licenseSPDX)
            guard hasSWHID else {
                return CorpusGateDecision(allowed: false, reasonCode: "missing_swhid_identifier")
            }
            return hasCommercial
                ? CorpusGateDecision(allowed: true)
                : CorpusGateDecision(allowed: false, reasonCode: "missing_per_record_commercial_rights")
        case .prohibitedForCommercial:
            return CorpusGateDecision(allowed: false, reasonCode: "commercial_only_source_prohibited")
        }
    }
}

public enum CorpusPIIRedactor {
    private typealias Rule = (token: String, regex: NSRegularExpression)

    private static let rules: [Rule]? = compile([
        ("<KEY>", #"(?:sk-ant-[A-Za-z0-9_\-]{20,}|sk-[A-Za-z0-9_\-]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{30,}|glpat-[A-Za-z0-9_\-]{16,}|hf_[A-Za-z0-9]{20,}|\b(?:AKIA|ASIA)[0-9A-Z]{16}\b)"#),
        ("<PASSWORD>", #"(?i)\b(?:password|passwd|pwd|secret_key|db_pass)\s*[:=]\s*[^\s,;\"']+"#),
        ("<EMAIL>", #"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}"#),
        ("<NAME>", #"(?i)\b(?:full\s+name|contact\s+name|patient\s+name|author\s+name)\s*:\s*[A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2}"#),
    ])

    private static func compile(_ specs: [(String, String)]) -> [Rule]? {
        try? specs.map { ($0.0, try NSRegularExpression(pattern: $0.1)) }
    }

    public static func redact(_ text: String) -> String {
        guard !text.isEmpty else { return "" }
        guard let rules, !rules.isEmpty else { return "<KEY>" }
        var output = SecretRedactor.redactingPEM(text).replacingOccurrences(
            of: "[REDACTED:private_key]",
            with: "<KEY>"
        )
        for rule in rules {
            let range = NSRange(output.startIndex..., in: output)
            guard rule.regex.firstMatch(in: output, range: range) != nil else { continue }
            output = rule.regex.stringByReplacingMatches(in: output, range: range, withTemplate: rule.token)
        }
        return output
    }
}
