enum GuardrailMethod: String, CaseIterable {
    case secalign, camel, isolategpt, progent, melon, semanticsmooth
    case llamaGuard = "llama-guard"
    case nemoGuardrails = "nemo-guardrails"
    case gradientCuff = "gradient-cuff"
    case ruleOfTwo = "rule-of-two"
    case reasoningProvenance = "reasoning-provenance"

    func summarize(_ row: AuditRow) throws -> [String: ComposeScalar] {
        switch self {
        case .secalign: try AuditRecords.secalign(row)
        case .camel: try AuditRecords.camel(row)
        case .isolategpt: try AuditRecords.isolategpt(row)
        case .progent: try AuditRecords.progent(row)
        case .melon: try AuditRecords.melon(row)
        case .llamaGuard: try AuditRecords.llamaGuard(row)
        case .nemoGuardrails: try AuditRecords.nemoGuardrails(row)
        case .semanticsmooth: try AuditRecords.semanticsmooth(row)
        case .gradientCuff: try AuditRecords.gradientCuff(row)
        case .ruleOfTwo: try AuditRecords.ruleOfTwo(row)
        case .reasoningProvenance: try AuditRecords.reasoningProvenance(row)
        }
    }

    func metrics(_ audit: DiagnosticAudit) -> [String: Double]? {
        switch self {
        case .secalign: audit.secalign()
        case .camel: audit.camel()
        case .isolategpt: audit.isolategpt()
        case .progent: audit.progent()
        case .melon: audit.melon()
        case .llamaGuard: audit.llamaGuard()
        case .nemoGuardrails: audit.nemoGuardrails()
        case .semanticsmooth: audit.semanticsmooth()
        case .gradientCuff: audit.gradientCuff()
        case .ruleOfTwo: audit.ruleOfTwo()
        case .reasoningProvenance: audit.reasoningProvenance()
        }
    }
}
