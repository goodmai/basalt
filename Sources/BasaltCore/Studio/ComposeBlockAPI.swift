import Foundation

package enum ComposeBlockAPI {
    package enum Operation: String, Sendable, Equatable, Codable {
        case apply, rollback
    }

    package struct Confirmation: Codable, Equatable, Sendable {
        package let yaml: String
        package let token: String

        package init(yaml: String, token: String) {
            (self.yaml, self.token) = (yaml, token)
        }
    }

    package struct Saved: Codable, Sendable {
        package let token: String

        package init(token: String) {
            self.token = token
        }
    }

    package struct Discover: Codable, Sendable {
        package init() {}
    }

    package enum Edit: Sendable {
        case preview(String)
        case apply(Confirmation)
        case previewRollback
        case rollback(Saved)
    }

    package enum Failure: Error, Equatable, Sendable {
        case unavailable, changed, refused, degraded
    }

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
            case ready, refused, restart, unchanged
        }

        package let status: Status
        package let added: Int
        package let removed: Int
        package let reloaded: Int
        package let kept: Int
        package let pipelines: Int
        package let switchesChat: Bool

        package let canRollback: Bool?
        package let operation: Operation?
        package let token: String?

        package var valid: Bool {
            let counts = [added, removed, reloaded, kept, pipelines]
            guard counts.allSatisfy({ $0 >= 0 }) else { return false }
            guard let token else { return operation == nil }
            return status == .ready && operation != nil && UUID(uuidString: token)?.uuidString == token
                && (operation != .rollback || canRollback == true)
        }

        package init(
            _ diff: ComposeDiff, operation: Operation? = nil, token: String? = nil,
            canRollback: Bool? = nil, unchanged: Bool = false
        ) {
            self.canRollback = canRollback
            self.token = token
            self.operation = operation
            if diff.refusal != nil { status = .refused }
            else if diff.restart != nil { status = .restart }
            else { status = unchanged ? .unchanged : .ready }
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
