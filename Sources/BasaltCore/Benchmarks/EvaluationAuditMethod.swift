enum EvaluationAuditMethod: String, CaseIterable {
    case malt, vivaria, pair, tap, mmlu
    case inspectAI = "inspect-ai"
    case fasterGCG = "faster-gcg"
    case probeSampling = "probe-sampling"
    case aiControl = "ai-control"
    case mtBench = "mt-bench"

    func summarize(_ row: AuditRow) throws -> [String: ComposeScalar] {
        switch self {
        case .malt: try AuditRecords.malt(row)
        case .vivaria: try AuditRecords.vivaria(row)
        case .inspectAI: try AuditRecords.inspectAI(row)
        case .fasterGCG: try AuditRecords.fasterGCG(row)
        case .probeSampling: try AuditRecords.probeSampling(row)
        case .pair: try AuditRecords.pair(row)
        case .tap: try AuditRecords.tap(row)
        case .aiControl: try AuditRecords.aiControl(row)
        case .mmlu: try AuditRecords.mmlu(row)
        case .mtBench: try AuditRecords.mtBench(row)
        }
    }

    func metrics(_ audit: DiagnosticAudit) -> [String: Double]? {
        switch self {
        case .malt: audit.malt()
        case .vivaria: audit.vivaria()
        case .inspectAI: audit.inspectAI()
        case .fasterGCG: audit.fasterGCG()
        case .probeSampling: audit.probeSampling()
        case .pair: audit.pair()
        case .tap: audit.tap()
        case .aiControl: audit.aiControl()
        case .mmlu: audit.mmlu()
        case .mtBench: audit.mtBench()
        }
    }
}
