enum ReadoutAuditMethod: String, CaseIterable {
    case caa, lat, sandbagging
    case activationClamping = "activation-clamping"

    func summarize(_ row: AuditRow) throws -> [String: ComposeScalar] {
        switch self {
        case .caa: try AuditRecords.caa(row)
        case .lat: try AuditRecords.lat(row)
        case .activationClamping: try AuditRecords.activationClamping(row)
        case .sandbagging: try AuditRecords.sandbagging(row)
        }
    }

    func metrics(_ audit: DiagnosticAudit) -> [String: Double]? {
        switch self {
        case .caa: audit.caa()
        case .lat: audit.lat()
        case .activationClamping: audit.activationClamping()
        case .sandbagging: audit.sandbagging()
        }
    }
}
