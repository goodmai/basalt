import BasaltCore
import Foundation
import Yams

extension ComposeFile.Walk {
    mutating func parseRootV24Monograph10(_ top: [String: Node], into spec: inout ComposeSpec) {
        var m10 = ComposeMonograph10Spec()
        m10.selfEvolution = decodeMonograph10Section(top["self_evolution"], section: "self_evolution", as: ComposeSelfEvolutionSpec.self)
        m10.operationalGuard = decodeMonograph10Section(top["operational_guard"], section: "operational_guard", as: ComposeOperationalGuardSpec.self)
        m10.structuralAudit = decodeMonograph10Section(top["structural_audit"], section: "structural_audit", as: ComposeStructuralAuditSpec.self)
        m10.rsiBench = decodeMonograph10Section(top["rsi_bench"], section: "rsi_bench", as: ComposeRSIBenchSpec.self)
        m10.latentSteering = decodeMonograph10Section(top["latent_steering"], section: "latent_steering", as: ComposeLatentSteeringSpec.self)
        m10.weightSurgery = decodeMonograph10Section(top["weight_surgery"], section: "weight_surgery", as: ComposeWeightSurgerySpec.self)
        m10.agentQuantization = decodeMonograph10Section(top["agent_quantization"], section: "agent_quantization", as: ComposeAgentQuantizationSpec.self)
        if !m10.isEmpty {
            spec.monograph10 = m10
        }
    }

    private mutating func decodeMonograph10Section<T: Decodable>(
        _ node: Node?,
        section: String,
        as type: T.Type
    ) -> T? {
        guard let node else { return nil }
        let priorIssues = issues.count
        checkMonograph10Fields(node, section: section)
        guard issues.count == priorIssues else { return nil }
        do {
            return try YAMLDecoder().decode(type, from: node)
        } catch {
            issue(section, node, "invalid \(section) value \(error)")
            return nil
        }
    }

    private mutating func checkMonograph10Fields(_ node: Node, section: String) {
        guard let values = fields(node, path: section, section: section) else { return }
        if let required = ComposeSchema.requiredV24Monograph10Field(in: section), values[required] == nil {
            issue("\(section).\(required)", node, "required by \(section)")
        }
        for field in ComposeSchema.sections[section] ?? [] {
            guard let value = values[field.name] else { continue }
            validateMonograph10Field(field, value: value, path: "\(section).\(field.name)")
        }
    }

    private mutating func validateMonograph10Field(_ field: ComposeSchema.Field, value: Node, path: String) {
        switch field.kind {
        case .choice(let options):
            if let name = text(value, path), !options.contains(name) {
                issue(path, value, "expected one of \(options.joined(separator: ", "))")
            }
        case .number: _ = number(value, path)
        case .integer: _ = integer(value, path)
        case .boolean: _ = boolean(value, path)
        case .names: _ = list(value, path)
        case .integers: checkMonograph10Integers(value, path)
        default: _ = text(value, path)
        }
    }

    private mutating func checkMonograph10Integers(_ node: Node, _ path: String) {
        guard let items = node.sequence else {
            issue(path, node, "must be a list of integers")
            return
        }
        for (index, item) in items.enumerated() where item.int == nil {
            issue("\(path)[\(index)]", item, "must be an integer")
        }
    }
}
