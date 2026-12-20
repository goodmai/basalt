enum SafeguardAuditMethod: String, CaseIterable {
    case tar, repnoise, vaccine, booster
    case preferenceDataProvenance = "preference-data-provenance"

    func summarize(_ row: AuditRow) throws -> [String: ComposeScalar] {
        switch self {
        case .tar: try AuditRecords.tar(row)
        case .repnoise: try AuditRecords.repnoise(row)
        case .vaccine: try AuditRecords.vaccine(row)
        case .booster: try AuditRecords.booster(row)
        case .preferenceDataProvenance: try AuditRecords.preferenceDataProvenance(row)
        }
    }

    func metrics(_ audit: DiagnosticAudit) -> [String: Double]? {
        switch self {
        case .tar: audit.tar()
        case .repnoise: audit.repnoise()
        case .vaccine: audit.vaccine()
        case .booster: audit.booster()
        case .preferenceDataProvenance: audit.preferenceDataProvenance()
        }
    }
}
