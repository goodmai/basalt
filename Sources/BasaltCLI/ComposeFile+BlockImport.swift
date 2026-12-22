import BasaltCore
import Foundation
import Yams

extension ComposeFile {
    static func importBlocks(_ yaml: String) throws(ComposeBlockImportError) -> ComposeBlockDocument {
        let (root, spec, graph) = try parsedBlocks(yaml)
        return try ComposeBlockDocument(
            yaml: yaml, name: spec.name,
            graph: importGraph(graph, models: spec.models),
            distillation: importDistillation(root.mapping?["variables"])
        )
    }

    static func validateBlocks(_ yaml: String) throws(ComposeBlockImportError) {
        _ = try parsedBlocks(yaml)
    }

    private static func parsedBlocks(
        _ yaml: String
    ) throws(ComposeBlockImportError) -> (Node, ComposeSpec, ComposeGraphSpec) {
        guard yaml.utf8.count <= ServeConfigFile.maxBytes else { throw .tooLarge }
        guard yaml.hasPrefix("version: 3\n"), !yaml.contains("${"), BlockSyntaxLimits.admits(yaml) else {
            throw .unsupported
        }
        let root = try blockRoot(yaml)
        try checkBlockKeys(root, depth: 0)
        for (key, _) in root.mapping ?? [:] {
            guard let name = key.scalar?.string, ["version", "name", "variables", "models", "graphs"].contains(name) else {
                throw .wouldChangeSource
            }
        }
        guard let graphs = root.mapping?["graphs"]?.mapping, graphs.count == 1, graphs["default"] != nil else {
            throw .unsupported
        }
        let spec: ComposeSpec
        do {
            spec = try parse(yaml, file: "blocks")
        } catch {
            if case .invalid(_, let issues) = error {
                throw .invalid(line: issues.first?.line, column: issues.first?.column)
            }
            throw .invalid(line: nil, column: nil)
        }
        guard spec.version == 3, !spec.hasPipeline, spec.graphs.count == 1,
              let graph = spec.graphs["default"] else { throw .unsupported }
        return (root, spec, graph)
    }

    private static func blockRoot(_ yaml: String) throws(ComposeBlockImportError) -> Node {
        let root: Node?
        do {
            root = try Yams.compose(yaml: yaml)
        } catch YamlError.duplicatedKeysInMapping(_, let context) {
            throw .duplicateKey(line: context.mark.line > 0 ? context.mark.line : nil)
        } catch YamlError.scanner(_, _, let mark, _),
                YamlError.parser(_, _, let mark, _),
                YamlError.composer(_, _, let mark, _) {
            throw .invalid(line: mark.line, column: mark.column)
        } catch {
            throw .invalid(line: nil, column: nil)
        }
        guard let root else { throw .invalid(line: nil, column: nil) }
        return root
    }

    private static func checkBlockKeys(_ node: Node, depth: Int) throws(ComposeBlockImportError) {
        guard depth <= 12 else { throw .unsupported }
        if let mapping = node.mapping {
            var keys: Set<String> = []
            for (key, value) in mapping {
                guard let name = key.scalar?.string else { throw .unsupported }
                guard keys.insert(name).inserted else { throw .duplicateKey(line: key.mark?.line) }
                try checkBlockKeys(value, depth: depth + 1)
            }
        }
        if let sequence = node.sequence {
            for item in sequence { try checkBlockKeys(item, depth: depth + 1) }
        }
    }

    private static func importGraph(
        _ graph: ComposeGraphSpec, models: [String: ComposeSpec.Model]
    ) throws(ComposeBlockImportError) -> ComposeBlockGraph {
        var result = ComposeBlockGraph()
        for step in graph.steps {
            let node = try importNode(step, models: models)
            result.nodes.append(node)
            var condition: String?
            if let when = step.when {
                guard step.needs.count == 1, when.decide.count == 1, let pair = when.decide.first else {
                    throw .ambiguousCondition(id: step.id)
                }
                condition = pair.key + "=" + pair.value
            }
            for dependency in step.needs {
                result.edges.append(ComposeBlockEdge(from: dependency, to: step.id, condition: condition))
            }
        }
        return result
    }

    private static func importNode(
        _ step: GraphStepSpec, models: [String: ComposeSpec.Model]
    ) throws(ComposeBlockImportError) -> ComposeBlockNode {
        let kind: ComposeBlockKind
        let reference: String
        switch step.type {
        case .model where step.model != step.id:
            kind = .output
            reference = step.out?.rawValue ?? ""
        case .model, .decide:
            kind = step.type == .model ? .model : .router
            let key = step.type == .model ? step.model : step.cascade.first
            guard let key, let model = models[key], case .local(let source) = model.source,
                  !source.hasPrefix("./"), !source.hasPrefix("../") else { throw .unsupportedStep(id: step.id) }
            reference = source
        case .tool:
            kind = .tool
            reference = step.tool ?? ""
        case .approve:
            kind = .guardrail
            reference = ""
        case .memory:
            kind = .rag
            reference = step.store ?? ""
        case .perceive, .graph:
            throw .unsupportedStep(id: step.id)
        }
        return ComposeBlockNode(id: step.id, kind: kind, label: step.id, modelOrRef: reference)
    }

    private static func importDistillation(_ node: Node?) throws(ComposeBlockImportError) -> DistillationStudioConfig? {
        guard let node else { return nil }
        var resolved = Resolved(text: "")
        let values = variables(node, into: &resolved)
        guard resolved.issues.isEmpty, values.count == 12,
              let teacher = values["distillation_teacher"], let student = values["distillation_student"],
              let kl = values["distillation_loss_kl"].flatMap(Double.init),
              let jsd = values["distillation_loss_jsd"].flatMap(Double.init),
              let srkl = values["distillation_loss_srkl"].flatMap(Double.init),
              let temperature = values["distillation_temperature"].flatMap(Double.init),
              let fraction = values["distillation_on_policy_fraction"].flatMap(Double.init),
              let mode = values["distillation_photon_mode"].flatMap(PHOTONCompressionMode.init(rawValue:)),
              let jepa = values["distillation_jepa_alignment"].flatMap(Bool.init),
              let sparse = values["distillation_sparse_copy_bank"].flatMap(Bool.init),
              let accelerator = values["distillation_colab_accelerator"].flatMap(ColabAccelerator.init(rawValue:)),
              let steps = values["distillation_diloco_inner_steps"].flatMap(Int.init) else { throw .unsupported }
        return DistillationStudioConfig(
            teacherModel: teacher,
            studentModel: student,
            objective: .init(lossWeights: .init(kl: kl, jsd: jsd, srkl: srkl), temperature: temperature, onPolicyFraction: fraction),
            features: .init(photonMode: mode, jepaAlignmentEnabled: jepa, sparseCopyBankEnabled: sparse),
            colab: .init(accelerator: accelerator, dilocoInnerSteps: steps)
        )
    }
}

private enum BlockSyntaxLimits {
    static func admits(_ source: String) -> Bool {
        guard !source.unicodeScalars.contains(where: {
            $0 != "\n" && CharacterSet.newlines.contains($0)
        }) else { return false }
        for line in source.split(separator: "\n") {
            let indent = line.prefix(while: { $0 == " " }).count
            guard indent <= 8, admitsLine(line.dropFirst(indent)) else { return false }
        }
        return true
    }

    private static func admitsLine(_ line: Substring) -> Bool {
        let body = line.hasPrefix("- id: ") ? line.dropFirst(2) : line
        var depth = 0
        var quoted = false
        var escaped = false
        var previous: Unicode.Scalar = " "
        for c in body.unicodeScalars {
            if quoted {
                if escaped { escaped = false }
                else if c == "\\" { escaped = true }
                else if c == "\"" { quoted = false }
            } else if c == "#" && previous == " " {
                break
            } else if !bounded(c, after: previous, quoted: &quoted, depth: &depth) {
                return false
            }
            previous = c
        }
        return depth == 0 && !quoted
    }

    private static func bounded(
        _ c: Unicode.Scalar, after previous: Unicode.Scalar, quoted: inout Bool, depth: inout Int
    ) -> Bool {
        switch c {
        case "\"":
            guard previous == " " || previous == "[" else { return false }
            quoted = true
        case "[", "{":
            depth += 1
        case "]", "}":
            depth -= 1
        case " ":
            if previous == "-" { return false }
        case "a"..."z", "A"..."Z", "0"..."9", "-", "_", ".", ":", ",": break
        default: return false
        }
        return (0...3).contains(depth)
    }
}
