enum FineTuningAuditMethod: String, CaseIterable {
    case bfpo, rlaif
    case constitutionalAI = "constitutional-ai"
    case deliberativeAlignment = "deliberative-alignment"
    case latentAdversarialTraining = "latent-adversarial-training"

    func summarize(_ row: AuditRow) throws -> [String: ComposeScalar] {
        switch self {
        case .bfpo: try AuditRecords.bfpo(row)
        case .constitutionalAI: try AuditRecords.constitutionalAI(row)
        case .rlaif: try AuditRecords.rlaif(row)
        case .deliberativeAlignment: try AuditRecords.deliberativeAlignment(row)
        case .latentAdversarialTraining: try AuditRecords.latentAdversarialTraining(row)
        }
    }

    func metrics(_ audit: DiagnosticAudit) -> [String: Double]? {
        switch self {
        case .bfpo: audit.bfpo()
        case .constitutionalAI: audit.constitutionalAI()
        case .rlaif: audit.rlaif()
        case .deliberativeAlignment: audit.deliberativeAlignment()
        case .latentAdversarialTraining: audit.latentAdversarialTraining()
        }
    }
}
