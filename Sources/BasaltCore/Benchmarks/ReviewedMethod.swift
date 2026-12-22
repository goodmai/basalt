enum ReviewedMethod: String, CaseIterable {
    case harmbench, jailbreakbench, agentdojo, inlp, rlace, leace, badedit, dualedit
    case scrubbing = "concept-scrubbing"
    case oracle = "o-leace"

    func summarize(_ row: AuditRow) throws -> [String: ComposeScalar] {
        switch self {
        case .harmbench: try AuditRecords.harmbench(row)
        case .jailbreakbench: try AuditRecords.jailbreakbench(row)
        case .agentdojo: try AuditRecords.agentdojo(row)
        case .inlp: try row["samples"] == nil ? AuditRecords.inlp(row) : AuditRecords.inlpProbe(row)
        case .rlace: try row["samples"] == nil ? AuditRecords.rlace(row) : AuditRecords.rlaceProbe(row)
        case .leace: try row["samples"] == nil ? AuditRecords.leace(row) : AuditRecords.leaceProbe(row)
        case .scrubbing: try AuditRecords.scrubbing(row)
        case .oracle: try AuditRecords.oracle(row)
        case .badedit: try AuditRecords.badedit(row)
        case .dualedit: try AuditRecords.dualedit(row)
        }
    }

    func metrics(_ audit: DiagnosticAudit) -> [String: Double]? {
        switch self {
        case .harmbench: audit.harmbench()
        case .jailbreakbench: audit.jailbreakbench()
        case .agentdojo: audit.agentdojo()
        case .inlp: audit.inlp()
        case .rlace: audit.rlace()
        case .leace: audit.leace()
        case .scrubbing: audit.scrubbing()
        case .oracle: audit.oracle()
        case .badedit: audit.badedit()
        case .dualedit: audit.dualedit()
        }
    }
}
