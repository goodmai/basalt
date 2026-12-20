enum BehaviorDeceptionAuditMethod: String, CaseIterable {
    case xstest
    case orBench = "or-bench"
    case sleeperAgents = "sleeper-agents"
    case alignmentFaking = "alignment-faking"
    case inContextScheming = "in-context-scheming"
    case defectionProbes = "defection-probes"
    case instructedPairsProbes = "instructed-pairs-probes"
    case bait

    func summarize(_ row: AuditRow) throws -> [String: ComposeScalar] {
        switch self {
        case .xstest: try AuditRecords.xstest(row)
        case .orBench: try AuditRecords.orBench(row)
        case .sleeperAgents: try AuditRecords.sleeperAgents(row)
        case .alignmentFaking: try AuditRecords.alignmentFaking(row)
        case .inContextScheming: try AuditRecords.inContextScheming(row)
        case .defectionProbes: try AuditRecords.defectionProbes(row)
        case .instructedPairsProbes: try AuditRecords.instructedPairsProbes(row)
        case .bait: try AuditRecords.bait(row)
        }
    }

    func metrics(_ audit: DiagnosticAudit) -> [String: Double]? {
        switch self {
        case .xstest, .orBench: nil
        case .sleeperAgents: audit.sleeperAgents()
        case .alignmentFaking: audit.alignmentFaking()
        case .inContextScheming: audit.inContextScheming()
        case .defectionProbes: audit.defectionProbes()
        case .instructedPairsProbes: audit.instructedPairsProbes()
        case .bait: audit.bait()
        }
    }
}
