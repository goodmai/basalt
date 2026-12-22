import Foundation

enum ComposeBlockYAMLCompiler {
    private struct CompiledModels {
        let primaryModelID: String?
        let routerModelIDs: [String: String]
        let entries: [(id: String, source: String)]
    }

    static func compile(
        name: String,
        ordered: [ComposeBlockNode],
        edges: [ComposeBlockEdge],
        distillation: DistillationStudioConfig?
    ) throws(ComposeBlockCompileError) -> (yaml: String, primaryModel: String?) {
        let models = try resolveModels(ordered)
        if ordered.contains(where: { $0.kind == .output }), models.primaryModelID == nil {
            throw .missingModelNode
        }
        var lines = [
            "version: 3",
            "name: \(ComposeBlockYAMLEscaper.scalar(sanitizeSystemName(name)))",
        ]
        if let distillation {
            lines.append(contentsOf: renderVariables(distillation))
        }
        lines.append(contentsOf: renderModels(models.entries))
        lines.append(contentsOf: try renderGraph(ordered, edges: edges, models: models))
        let yaml = lines.joined(separator: "\n") + "\n"
        guard SecretRedactor.redact(yaml) == yaml else { throw .containsSecret }
        return (yaml, models.entries.first { $0.id == models.primaryModelID }?.source)
    }

    static func sanitizeSystemName(_ raw: String) -> String {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return "compose-pipeline" }
        let allowed = CharacterSet.alphanumerics.union(CharacterSet(charactersIn: "._-"))
        let sanitized = String(trimmed.unicodeScalars.map { allowed.contains($0) ? Character($0) : "-" })
        guard ComposeSpec.isValidSystemName(sanitized) else { return "compose-pipeline" }
        return sanitized
    }

    private static func resolveModels(_ ordered: [ComposeBlockNode]) throws(ComposeBlockCompileError) -> CompiledModels {
        var entries: [(id: String, source: String)] = []
        var takenIDs: Set<String> = []
        var primaryModelID: String?
        var routerModelIDs: [String: String] = [:]
        for node in ordered where node.kind == .model {
            let source = try validateLocalModelSource(node)
            if primaryModelID == nil { primaryModelID = node.id }
            entries.append((id: node.id, source: source))
            takenIDs.insert(node.id)
        }
        for node in ordered where node.kind == .router {
            let source = try validateLocalModelSource(node)
            let deciderID = "\(node.id)_decider"
            guard !takenIDs.contains(deciderID) else {
                throw .invalidNodeReference(nodeID: node.id, reason: "router decider id collides with '\(deciderID)'")
            }
            takenIDs.insert(deciderID)
            routerModelIDs[node.id] = deciderID
            entries.append((id: deciderID, source: source))
        }
        return CompiledModels(primaryModelID: primaryModelID, routerModelIDs: routerModelIDs, entries: entries)
    }

    private static func validateLocalModelSource(_ node: ComposeBlockNode) throws(ComposeBlockCompileError) -> String {
        let trimmed = node.modelOrRef.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            throw .invalidNodeReference(nodeID: node.id, reason: "model source must not be empty")
        }
        guard !trimmed.contains("${") else {
            throw .invalidNodeReference(nodeID: node.id, reason: "model source must be literal")
        }
        guard !trimmed.hasPrefix("./"), !trimmed.hasPrefix("../") else {
            throw .invalidNodeReference(nodeID: node.id, reason: "a relative model path needs a Compose file location")
        }
        guard !trimmed.hasPrefix("cloud:") else {
            throw .invalidNodeReference(nodeID: node.id, reason: "cloud model references are not supported in block builder")
        }
        return trimmed
    }

    private static func renderVariables(_ cfg: DistillationStudioConfig) -> [String] {
        [
            "variables:",
            "  distillation_teacher: \(ComposeBlockYAMLEscaper.scalar(cfg.teacherModel))",
            "  distillation_student: \(ComposeBlockYAMLEscaper.scalar(cfg.studentModel))",
            "  distillation_loss_kl: \(ComposeBlockYAMLEscaper.scalar(String(cfg.objective.lossWeights.kl)))",
            "  distillation_loss_jsd: \(ComposeBlockYAMLEscaper.scalar(String(cfg.objective.lossWeights.jsd)))",
            "  distillation_loss_srkl: \(ComposeBlockYAMLEscaper.scalar(String(cfg.objective.lossWeights.srkl)))",
            "  distillation_temperature: \(ComposeBlockYAMLEscaper.scalar(String(cfg.objective.temperature)))",
            "  distillation_on_policy_fraction: \(ComposeBlockYAMLEscaper.scalar(String(cfg.objective.onPolicyFraction)))",
            "  distillation_photon_mode: \(ComposeBlockYAMLEscaper.scalar(cfg.features.photonMode.rawValue))",
            "  distillation_jepa_alignment: \(ComposeBlockYAMLEscaper.scalar(String(cfg.features.jepaAlignmentEnabled)))",
            "  distillation_sparse_copy_bank: \(ComposeBlockYAMLEscaper.scalar(String(cfg.features.sparseCopyBankEnabled)))",
            "  distillation_colab_accelerator: \(ComposeBlockYAMLEscaper.scalar(cfg.colab.accelerator.rawValue))",
            "  distillation_diloco_inner_steps: \(ComposeBlockYAMLEscaper.scalar(String(cfg.colab.dilocoInnerSteps)))",
        ]
    }

    private static func renderModels(_ entries: [(id: String, source: String)]) -> [String] {
        guard !entries.isEmpty else { return ["models: {}"] }
        var lines = ["models:"]
        for entry in entries {
            lines.append("  \(ComposeBlockYAMLEscaper.key(entry.id)):")
            lines.append("    source: \(ComposeBlockYAMLEscaper.scalar(entry.source))")
        }
        return lines
    }

    private static func renderGraph(
        _ ordered: [ComposeBlockNode],
        edges: [ComposeBlockEdge],
        models: CompiledModels
    ) throws(ComposeBlockCompileError) -> [String] {
        var incoming: [String: [ComposeBlockEdge]] = [:]
        for edge in edges { incoming[edge.to, default: []].append(edge) }
        var lines = ["graphs:", "  default:", "    steps:"]
        for node in ordered {
            lines.append("      - id: \(ComposeBlockYAMLEscaper.scalar(node.id))")
            lines.append("        type: \(node.kind.composeStepType.rawValue)")
            try appendStepFields(for: node, models: models, into: &lines)
            let deps = (incoming[node.id] ?? []).sorted { $0.from < $1.from }
            if !deps.isEmpty {
                lines.append("        needs: [\(deps.map { ComposeBlockYAMLEscaper.scalar($0.from) }.joined(separator: ", "))]")
                if let whenLine = try renderWhenClause(from: deps, targetNodeID: node.id) {
                    lines.append(whenLine)
                }
            }
        }
        let outputID = ordered.first(where: { $0.kind == .output })?.id ?? ordered.last?.id ?? ""
        lines.append("    output: \(ComposeBlockYAMLEscaper.scalar(outputID))")
        return lines
    }

    private static func appendReply(id: String, thinking: Bool?, output: String, into lines: inout [String]) {
        lines.append("        model: \(ComposeBlockYAMLEscaper.scalar(id))")
        if let thinking { lines.append("        enable_thinking: \(thinking)") }
        lines.append("        out: \(output.isEmpty ? "text" : output)")
    }

    private static func appendStepFields(
        for node: ComposeBlockNode,
        models: CompiledModels,
        into lines: inout [String]
    ) throws(ComposeBlockCompileError) {
        let trimmed = node.modelOrRef.trimmingCharacters(in: .whitespacesAndNewlines)
        switch node.kind {
        case .model:
            appendReply(id: node.id, thinking: node.enableThinking, output: "text", into: &lines)
        case .output:
            guard let primaryID = models.primaryModelID else { throw .missingModelNode }
            guard ["", "text", "json"].contains(trimmed) else {
                throw .invalidNodeReference(nodeID: node.id, reason: "output must be text or json")
            }
            appendReply(id: primaryID, thinking: node.enableThinking, output: trimmed, into: &lines)
        case .router:
            guard let deciderID = models.routerModelIDs[node.id] else {
                throw .invalidNodeReference(nodeID: node.id, reason: "missing router decider model")
            }
            lines.append("        cascade: [\(ComposeBlockYAMLEscaper.scalar(deciderID))]")
            lines.append("        out: decision")
        case .tool:
            guard !trimmed.isEmpty, !trimmed.contains(":"), !trimmed.contains("${"),
                  !trimmed.contains(where: \.isWhitespace) else {
                throw .invalidNodeReference(nodeID: node.id, reason: "tool must be a non-empty in-process name without ':' or whitespace")
            }
            lines.append("        tool: \(ComposeBlockYAMLEscaper.scalar(trimmed))")
            lines.append("        out: json")
        case .rag:
            guard GraphMemoryStore(rawValue: trimmed) != nil else {
                throw .invalidNodeReference(nodeID: node.id, reason: "rag store must be a valid GraphMemoryStore")
            }
            lines.append("        store: \(trimmed)")
            lines.append("        operation: lookup")
            lines.append("        in: { query: \"$input.text\" }")
            lines.append("        out: text")
        case .guardrail:
            guard trimmed.isEmpty || trimmed == "default-policy" else {
                throw .invalidNodeReference(nodeID: node.id, reason: "custom approval policies cannot be represented")
            }
            lines.append("        out: approval")
        }
    }
}

fileprivate extension ComposeBlockYAMLCompiler {
    static func renderWhenClause(
        from deps: [ComposeBlockEdge],
        targetNodeID: String
    ) throws(ComposeBlockCompileError) -> String? {
        var seenKeys: Set<String> = []
        var pairs: [String] = []
        for dep in deps {
            guard let rawCondition = dep.condition else { continue }
            pairs.append(try condition(rawCondition, targetNodeID: targetNodeID, keys: &seenKeys))
        }
        guard !pairs.isEmpty else { return nil }
        return "        when: { decide: { \(pairs.joined(separator: ", ")) } }"
    }

    static func condition(
        _ rawCondition: String, targetNodeID: String, keys seenKeys: inout Set<String>
    ) throws(ComposeBlockCompileError) -> String {
        guard rawCondition.rangeOfCharacter(from: .newlines) == nil, !rawCondition.contains("${") else {
            throw .invalidNodeReference(nodeID: targetNodeID, reason: "edge condition must be a single-line literal")
        }
        let raw = rawCondition.trimmingCharacters(in: .whitespaces)
        guard !raw.isEmpty else {
            throw .invalidNodeReference(nodeID: targetNodeID, reason: "edge condition must not be blank")
        }
        let pair = try parseEdgeCondition(raw, targetNodeID: targetNodeID)
        guard seenKeys.insert(pair.key).inserted else {
            throw .invalidNodeReference(nodeID: targetNodeID, reason: "duplicate condition key '\(pair.key)'")
        }
        return "\(ComposeBlockYAMLEscaper.key(pair.key)): \(ComposeBlockYAMLEscaper.scalar(pair.value))"
    }

    static func parseEdgeCondition(
        _ raw: String,
        targetNodeID: String
    ) throws(ComposeBlockCompileError) -> (key: String, value: String) {
        guard let eq = raw.firstIndex(of: "=") else {
            return ("route", raw)
        }
        let key = String(raw[..<eq]).trimmingCharacters(in: .whitespaces)
        let value = String(raw[raw.index(after: eq)...]).trimmingCharacters(in: .whitespaces)
        guard ComposeGraphValidator.isValidMappingKey(key), !value.isEmpty else {
            throw .invalidNodeReference(nodeID: targetNodeID, reason: "invalid edge condition")
        }
        return (key, value)
    }
}

extension ComposeBlockGraph {
    package func invalidConditionIndex(targetID: String) -> Int? {
        var seen: Set<String> = []
        let indices = edges.indices.filter { edges[$0].to == targetID && edges[$0].condition != nil }
        for index in indices.sorted(by: { edges[$0].from < edges[$1].from }) {
            guard let raw = edges[index].condition else { continue }
            do {
                _ = try ComposeBlockYAMLCompiler.condition(raw, targetNodeID: targetID, keys: &seen)
            } catch {
                return index
            }
        }
        return nil
    }
}
