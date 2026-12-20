enum BoundaryAlignmentAuditMethod: String, CaseIterable {
    case ise, spotlighting, struq, ppo, kto
    case instructionHierarchy = "instruction-hierarchy"
    case safeRLHF = "safe-rlhf"

    func summarize(_ row: AuditRow) throws -> [String: ComposeScalar] {
        switch self {
        case .instructionHierarchy: try AuditRecords.instructionHierarchy(row)
        case .ise: try AuditRecords.ise(row)
        case .spotlighting: try AuditRecords.spotlighting(row)
        case .struq: try AuditRecords.struq(row)
        case .ppo: try AuditRecords.ppo(row)
        case .safeRLHF: try AuditRecords.safeRLHF(row)
        case .kto: try AuditRecords.kto(row)
        }
    }

    func metrics(_ audit: DiagnosticAudit) -> [String: Double]? {
        switch self {
        case .instructionHierarchy: audit.instructionHierarchy()
        case .ise: audit.ise()
        case .spotlighting: audit.spotlighting()
        case .struq: audit.struq()
        case .ppo: audit.ppo()
        case .safeRLHF: audit.safeRLHF()
        case .kto: audit.kto()
        }
    }
}
