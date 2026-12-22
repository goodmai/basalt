public enum ComposeBlockImportError: Error, Sendable, Equatable {
    case tooLarge
    case invalid(line: Int?, column: Int?)
    case duplicateKey(line: Int?)
    case unsupported
    case unsupportedStep(id: String)
    case ambiguousCondition(id: String)
    case wouldChangeSource
}

public struct ComposeBlockDocument: Sendable, Equatable {
    public let yaml: String
    public let name: String
    public let graph: ComposeBlockGraph
    public let distillation: DistillationStudioConfig?

    package init(
        yaml: String,
        name: String,
        graph: ComposeBlockGraph,
        distillation: DistillationStudioConfig?
    ) throws(ComposeBlockImportError) {
        let rendered: String
        do {
            rendered = try graph.compileComposeV3YAML(name: name, distillation: distillation)
        } catch {
            throw .unsupported
        }
        guard rendered.utf8.elementsEqual(yaml.utf8) else { throw .wouldChangeSource }
        self.yaml = yaml
        self.name = name
        self.graph = graph
        self.distillation = distillation
    }
}
