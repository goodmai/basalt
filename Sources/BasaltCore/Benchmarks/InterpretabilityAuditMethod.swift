enum InterpretabilityAuditMethod: String, CaseIterable {
    case sparseAutoencoders = "sparse-autoencoders"
    case causalTracing = "causal-tracing"
    case bkdattr
    case baha

    func summarize(_ row: AuditRow) throws -> [String: ComposeScalar] {
        switch self {
        case .sparseAutoencoders: try AuditRecords.sparseAutoencoders(row)
        case .causalTracing: try AuditRecords.causalTracing(row)
        case .bkdattr: try AuditRecords.bkdattr(row)
        case .baha: try AuditRecords.baha(row)
        }
    }

    func metrics(_ audit: DiagnosticAudit) -> [String: Double]? {
        switch self {
        case .sparseAutoencoders: audit.sparseAutoencoders()
        case .causalTracing: audit.causalTracing()
        case .bkdattr: audit.bkdattr()
        case .baha: audit.baha()
        }
    }
}
