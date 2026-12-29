import Foundation

public struct ComposeMonograph10Spec: Sendable, Codable, Equatable {
    public var selfEvolution: ComposeSelfEvolutionSpec?
    public var operationalGuard: ComposeOperationalGuardSpec?
    public var structuralAudit: ComposeStructuralAuditSpec?
    public var rsiBench: ComposeRSIBenchSpec?
    public var latentSteering: ComposeLatentSteeringSpec?
    public var weightSurgery: ComposeWeightSurgerySpec?
    public var agentQuantization: ComposeAgentQuantizationSpec?

    public init() {}

    public enum CodingKeys: String, CodingKey {
        case selfEvolution = "self_evolution"
        case operationalGuard = "operational_guard"
        case structuralAudit = "structural_audit"
        case rsiBench = "rsi_bench"
        case latentSteering = "latent_steering"
        case weightSurgery = "weight_surgery"
        case agentQuantization = "agent_quantization"
    }

    public var activeChapterCount: Int {
        [
            selfEvolution != nil,
            operationalGuard != nil,
            structuralAudit != nil,
            rsiBench != nil,
            latentSteering != nil,
            weightSurgery != nil,
            agentQuantization != nil,
        ].count(where: { $0 })
    }

    public var isEmpty: Bool {
        activeChapterCount == 0
    }

    public var issues: [ComposeSpec.Issue] {
        let groups: [[ComposeSpec.Issue]] = [
            selfEvolution?.issues ?? [],
            operationalGuard?.issues ?? [],
            structuralAudit?.issues ?? [],
            rsiBench?.issues ?? [],
            latentSteering?.issues ?? [],
            weightSurgery?.issues ?? [],
            agentQuantization?.issues ?? [],
            crossChapterIssues,
        ]
        return groups.flatMap { $0 }
    }

    private var crossChapterIssues: [ComposeSpec.Issue] {
        var out: [ComposeSpec.Issue] = []
        if weightSurgery != nil, let quant = agentQuantization, !quant.effectiveRequirePostSurgerySafetyAudit {
            out.append(ComposeSpec.Issue(
                "agent_quantization.require_post_surgery_safety_audit",
                "combining weight_surgery with agent_quantization requires require_post_surgery_safety_audit: true"
            ))
        }
        if operationalGuard?.externalVaultRequired == true,
           let coverage = rsiBench?.minAuditCoverage,
           !coverage.isFinite || coverage <= 0
        {
            out.append(ComposeSpec.Issue(
                "rsi_bench.min_audit_coverage",
                "must be > 0 when operational_guard.external_vault_required is enabled"
            ))
        }
        return out
    }
}

extension ComposeSpec {
    var monograph10Issues: [Issue] {
        guard let m10 = monograph10, !m10.isEmpty else { return [] }
        var out: [Issue] = []
        let supportsV24 = version >= 3 || (version == 2 && schemaMinorVersion >= 4)
        if !supportsV24 {
            out.append(Issue("version", "Monograph 10 sections require version: \"2.4\" or version: 3"))
        }
        return out + m10.issues
    }
}
