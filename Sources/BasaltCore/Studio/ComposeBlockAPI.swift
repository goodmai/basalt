package enum ComposeBlockAPI {
    package struct Source: Codable, Sendable {
        package let yaml: String

        package init(yaml: String) {
            self.yaml = yaml
        }
    }

    package struct Blocks: Codable, Sendable {
        package let name: String
        package let graph: ComposeBlockGraph
        package let distillation: DistillationStudioConfig?

        package init(name: String, graph: ComposeBlockGraph, distillation: DistillationStudioConfig?) {
            (self.name, self.graph, self.distillation) = (name, graph, distillation)
        }

        package func document(for source: String) throws(ComposeBlockImportError) -> ComposeBlockDocument {
            try ComposeBlockDocument(yaml: source, name: name, graph: graph, distillation: distillation)
        }
    }

    package struct Compilation: Codable, Sendable {
        package let yaml: String
        package let topologicalOrder: [String]
        package let warnings: [String]

        package init(yaml: String, topologicalOrder: [String], warnings: [String]) {
            (self.yaml, self.topologicalOrder, self.warnings) = (yaml, topologicalOrder, warnings)
        }
    }

    package struct Preview: Codable, Sendable, Equatable {
        package enum Status: String, Codable, Sendable {
            case ready, refused, restart
        }

        package let status: Status
        package let added: Int
        package let removed: Int
        package let reloaded: Int
        package let kept: Int
        package let pipelines: Int
        package let switchesChat: Bool

        package init(_ diff: ComposeDiff) {
            if diff.refusal != nil { status = .refused }
            else if diff.restart != nil { status = .restart }
            else { status = .ready }
            added = diff.added.count
            removed = diff.removed.count
            reloaded = diff.reloaded.count
            kept = diff.kept.count
            pipelines = diff.pipelines.count
            switchesChat = diff.chat != nil
        }
    }

    package struct Rejection: Codable, Sendable {
        package let error: String
        package let line: Int?
        package let column: Int?

        package init(_ failure: ComposeBlockImportError) {
            switch failure {
            case .tooLarge: (error, line, column) = ("too_large", nil, nil)
            case .invalid(let row, let col): (error, line, column) = ("invalid_yaml", row, col)
            case .duplicateKey(let row): (error, line, column) = ("duplicate_key", row, nil)
            case .unsupported: (error, line, column) = ("unsupported", nil, nil)
            case .unsupportedStep: (error, line, column) = ("unsupported_step", nil, nil)
            case .ambiguousCondition: (error, line, column) = ("ambiguous_condition", nil, nil)
            case .wouldChangeSource: (error, line, column) = ("would_change_source", nil, nil)
            }
        }
    }
}
