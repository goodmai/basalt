import Foundation

public struct ComposeGraphCapabilityCatalog: Sendable, Equatable, Codable {
    public struct ModelInfo: Sendable, Equatable, Codable {
        public var name: String
        public var source: String
        public var isCloud: Bool

        public init(name: String, source: String, isCloud: Bool) {
            (self.name, self.source, self.isCloud) = (name, source, isCloud)
        }
    }

    public static let defaultInProcessTools: [String] = [
        "status",
        "check_hardware",
        "inspect_model",
        "switch_model",
        "basalt_generate",
        "basalt_status",
        "basalt_add_knowledge",
        "basalt_transcribe",
        "basalt_systemone_decide",
        "basalt_ocr",
        "basalt_pipeline",
        "harness_validate",
        "harness_library_query",
        "harness_optimize",
        "introspect",
        "telemetry_query",
    ]

    public var models: [ModelInfo]
    public var adapters: [String] = []
    public var documentPerceivers: [String] = [ComposeSpec.appleVision]
    public var audioPerceivers: [String] = [ComposeSpec.speechAnalyzer]
    public var tools: [String]
    public var memoryStores: [String] = GraphMemoryStore.allCases.map(\.rawValue)
    public var memoryOperations: [String] = GraphMemoryOperation.allCases.map(\.rawValue)
    public var subgraphs: [String] = []

    public init(
        models: [ModelInfo],
        tools: [String] = defaultInProcessTools,
        adapters: [String] = [],
        documentPerceivers: [String] = [ComposeSpec.appleVision],
        audioPerceivers: [String] = [ComposeSpec.speechAnalyzer],
        subgraphs: [String] = []
    ) {
        self.models = models
        self.tools = tools
        self.adapters = adapters
        self.documentPerceivers = documentPerceivers
        self.audioPerceivers = audioPerceivers
        self.subgraphs = subgraphs
    }

    public var modelNames: [String] { models.map(\.name) }

    public static func from(
        spec: ComposeSpec?,
        defaultModelId: String = "chat",
        tools: [String] = defaultInProcessTools
    ) -> ComposeGraphCapabilityCatalog {
        guard let spec else {
            return ComposeGraphCapabilityCatalog(
                models: [ModelInfo(name: "chat", source: defaultModelId, isCloud: false)],
                tools: tools
            )
        }
        let sortedModels: [ModelInfo] = spec.models.keys.sorted().compactMap { name in
            guard let model = spec.models[name] else { return nil }
            let sourceText: String = switch model.source {
            case .local(let local): local
            case .cloud(let provider, let id): "cloud:\(provider)/\(id)"
            }
            return ModelInfo(name: name, source: sourceText, isCloud: model.isCloud)
        }
        let localNames = sortedModels.filter { !$0.isCloud }.map(\.name)
        return ComposeGraphCapabilityCatalog(
            models: sortedModels,
            tools: tools,
            adapters: spec.adapters.keys.sorted(),
            documentPerceivers: [ComposeSpec.appleVision] + localNames,
            audioPerceivers: [ComposeSpec.speechAnalyzer] + localNames,
            subgraphs: spec.graphs.keys.sorted()
        )
    }

    public func validationSpec(
        graphName: String,
        graph: ComposeGraphSpec,
        baseSpec: ComposeSpec?
    ) -> ComposeSpec {
        var spec = baseSpec ?? synthesizedSpec()
        spec.version = max(spec.version, 3)
        if baseSpec == nil {
            spec.hasPipeline = false
        } else if spec.hasPipeline {
            let lifted = ComposeGraphLifter.lift(spec)
            spec.hasPipeline = false
            spec.pipelines = [:]
            spec.graphs.merge(lifted) { existing, _ in existing }
        }
        spec.graphs[graphName] = graph
        if baseSpec == nil {
            let referenced = spec.graphReferencedModels
            if !referenced.isEmpty {
                spec.models = spec.models.filter { referenced.contains($0.key) }
            }
        }
        if spec.answer.isEmpty {
            spec.answer = spec.firstLocalGraphModel ?? ""
        }
        return spec
    }

    private func synthesizedSpec() -> ComposeSpec {
        var mapped: [String: ComposeSpec.Model] = [:]
        for entry in models {
            mapped[entry.name] = ComposeSpec.Model(source: ComposeSpec.Source(entry.source))
        }
        let firstLocal = models.first(where: { !$0.isCloud })?.name ?? models.first?.name ?? ""
        return ComposeSpec(name: "generated-compose", models: mapped, answer: firstLocal)
    }
}

public enum ComposeGraphGeneratorCore {
    public static let maxStepsPerGraph = 64

    public struct Request: Sendable, Codable, Equatable {
        public var prompt: String
        public var graphName: String
        public var maxAttempts: Int
        public var maxTokens: Int
        public var temperature: Double
        public var seed: UInt64?

        public init(
            prompt: String,
            graphName: String = ComposeSpec.defaultPipeline,
            maxAttempts: Int = 3,
            maxTokens: Int = 2048,
            temperature: Double = 0.0,
            seed: UInt64? = nil
        ) {
            self.prompt = prompt
            self.graphName = graphName
            self.maxAttempts = min(max(maxAttempts, 1), 6)
            self.maxTokens = max(maxTokens, 64)
            self.temperature = max(temperature, 0.0)
            self.seed = seed
        }
    }

    public struct Outcome: Sendable, Equatable {
        public var graphName: String
        public var graph: ComposeGraphSpec
        public var spec: ComposeSpec
        public var yaml: String
        public var json: String
        public var diagnostics: [String]
        public var attempts: Int { diagnostics.count + 1 }

        public init(
            graphName: String,
            graph: ComposeGraphSpec,
            spec: ComposeSpec,
            yaml: String,
            json: String,
            diagnostics: [String]
        ) {
            self.graphName = graphName
            self.graph = graph
            self.spec = spec
            self.yaml = yaml
            self.json = json
            self.diagnostics = diagnostics
        }
    }

    public struct ValidationFailure: Error, Sendable, Equatable {
        public let issues: [ComposeSpec.Issue]

        public init(issues: [ComposeSpec.Issue]) {
            self.issues = issues
        }

        public var summary: String {
            issues.map { "\($0.path): \($0.message)" }.joined(separator: "; ")
        }
    }

    public static func generate(
        request: Request,
        catalog: ComposeGraphCapabilityCatalog,
        baseSpec: ComposeSpec? = nil,
        runGeneration: @Sendable (GenerationRequest) async throws(BasaltError) -> GenerationResponse
    ) async throws(BasaltError) -> Outcome {
        let trimmed = request.prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            throw .invalidRequestStructure(details: "compose generate requires a non-empty prompt")
        }
        let schema = ComposeGraphSchemaBuilder.jsonSchema(for: catalog)
        do {
            _ = try JSONSchemaGate.prepare(schema, strict: true)
        } catch {
            throw .invalidRequestStructure(details: "compose generate schema invalid: \(error.message)")
        }
        let systemPrompt = buildSystemPrompt(catalog: catalog, graphName: request.graphName)
        var previousOutput: String?
        var lastIssues: [ComposeSpec.Issue] = []
        var diagnostics: [String] = []
        for _ in 1 ... request.maxAttempts {
            if Task.isCancelled { throw .cancelled }
            let userPrompt = buildUserPrompt(task: trimmed, graphName: request.graphName, previousOutput: previousOutput, issues: lastIssues)
            var genRequest = GenerationRequest(
                prompt: userPrompt,
                maxTokens: request.maxTokens,
                temperature: request.temperature,
                messages: [
                    ChatMessageInput(role: .system, text: systemPrompt),
                    ChatMessageInput(role: .user, text: userPrompt),
                ]
            )
            genRequest.enableThinking = false
            genRequest.isServiceRequest = true
            genRequest.seed = request.seed
            genRequest.responseFormat = .jsonSchema(schema, strict: true)
            let response = try await runGeneration(genRequest)
            switch parseAndValidate(jsonText: response.generatedText, graphName: request.graphName, catalog: catalog, baseSpec: baseSpec) {
            case .success(let valid):
                return Outcome(
                    graphName: request.graphName,
                    graph: valid.graph,
                    spec: valid.spec,
                    yaml: valid.yaml,
                    json: stripMarkdownFence(response.generatedText),
                    diagnostics: diagnostics
                )
            case .failure(let failure):
                diagnostics.append(failure.summary)
                previousOutput = response.generatedText
                lastIssues = failure.issues
            }
        }
        throw .invalidRequestStructure(
            details: "compose generate failed validation after \(request.maxAttempts) attempt(s): \(diagnostics.last ?? "invalid graph")"
        )
    }
}

extension ComposeGraphGeneratorCore {
    public static func buildSystemPrompt(
        catalog: ComposeGraphCapabilityCatalog,
        graphName: String
    ) -> String {
        let modelLines = catalog.models.map {
            "- \($0.name) (\($0.isCloud ? "cloud" : "local")): \($0.source)"
        }
        let docList = catalog.documentPerceivers.joined(separator: ", ")
        let audioList = catalog.audioPerceivers.joined(separator: ", ")
        let toolList = catalog.tools.joined(separator: ", ")
        let storeList = catalog.memoryStores.joined(separator: ", ")
        let opList = catalog.memoryOperations.joined(separator: ", ")
        let inputList = ComposeGraphValidator.validInputFields.sorted().map { "$input.\($0)" }.joined(separator: ", ")
        var sections = [
            "You generate a valid Basalt Compose v3 step graph JSON object for graph '\(graphName)'.",
            "Available models:\n" + (modelLines.isEmpty ? "- (none)" : modelLines.joined(separator: "\n")),
            "Available perceivers: documents=[\(docList)], audio=[\(audioList)].",
            "Available in-process MCP tools: [\(toolList)].",
            "Available memory stores: [\(storeList)] with operations [\(opList)].",
        ]
        if !catalog.adapters.isEmpty {
            sections.append("Available adapters: [\(catalog.adapters.joined(separator: ", "))].")
        }
        if !catalog.subgraphs.isEmpty {
            sections.append("Available subgraphs: [\(catalog.subgraphs.joined(separator: ", "))].")
        }
        sections.append("""
        Graph rules:
        - Step types: perceive (out: text), decide (out: decision, local-ending cascade), model (out: text|json), tool (out: json), memory (out: text), approve (out: approval), graph.
        - steps must be topologically ordered: needs may reference earlier step ids only (no cycles or forward refs).
        - Templates {{step_id}} or {{step_id.field}} in 'in' require step_id in needs (or its ancestors). Input vars: \(inputList).
        - output must name one of the declared step ids.
        - on_error may be fail, skip, or a later step id that does not depend on this step.
        - budget fields (max_model_calls, max_tokens, max_seconds, usd_max) must be positive when set.
        Return JSON matching the schema only.
        """)
        return sections.joined(separator: "\n\n")
    }

    public static func buildUserPrompt(
        task: String,
        graphName: String,
        previousOutput: String? = nil,
        issues: [ComposeSpec.Issue] = []
    ) -> String {
        let base = "Task: \(task)\nTarget graph name: \(graphName)"
        guard !issues.isEmpty else { return base }
        let formatted = issues.map { "- \($0.path): \($0.message)" }.joined(separator: "\n")
        let snippet = previousOutput.map { String($0.prefix(1200)) } ?? ""
        return """
        \(base)

        The previous graph JSON failed validation:
        \(formatted)

        Previous JSON:
        \(snippet)

        Emit a corrected Compose v3 graph JSON that resolves every validation issue.
        """
    }

    public static func parseAndValidate(
        jsonText: String,
        graphName: String = ComposeSpec.defaultPipeline,
        catalog: ComposeGraphCapabilityCatalog,
        baseSpec: ComposeSpec? = nil
    ) -> Swift::Result<(graph: ComposeGraphSpec, spec: ComposeSpec, yaml: String), ValidationFailure> {
        let cleaned = stripMarkdownFence(jsonText)
        let graph: ComposeGraphSpec
        do {
            let draft = try JSONDecoder().decode(ComposeGraphDraft.self, from: Data(cleaned.utf8))
            graph = try draft.toSpec()
        } catch {
            return .failure(ValidationFailure(issues: [.init("json", "failed to decode graph JSON: \(error.localizedDescription)")]))
        }
        let spec = catalog.validationSpec(graphName: graphName, graph: graph, baseSpec: baseSpec)
        let issues = collectIssues(graphName: graphName, graph: graph, spec: spec, catalog: catalog, baseSpec: baseSpec)
        guard issues.isEmpty else {
            return .failure(ValidationFailure(issues: issues))
        }
        let emittedSpec = prunedForYAML(spec)
        return .success((graph, emittedSpec, ComposeGraphLifter.liftYAML(emittedSpec)))
    }

    private static func prunedForYAML(_ spec: ComposeSpec) -> ComposeSpec {
        var copy = spec
        let used = copy.graphReferencedModels
            .union(copy.benchmarkModels)
            .union(copy.adapterBaseModels)
            .union(copy.v22ReferencedModels)
        if !used.isEmpty {
            copy.models = copy.models.filter { used.contains($0.key) }
        }
        return copy
    }

    private static func collectIssues(
        graphName: String,
        graph: ComposeGraphSpec,
        spec: ComposeSpec,
        catalog: ComposeGraphCapabilityCatalog,
        baseSpec: ComposeSpec?
    ) -> [ComposeSpec.Issue] {
        var issues = ComposeGraphValidator.validateGraph(name: graphName, graph: graph, spec: spec)
        issues += ComposeGraphValidator.validateGraphCalls(spec.graphs)
        if graph.steps.count > maxStepsPerGraph {
            issues.append(.init("graphs.\(graphName).steps", "step count \(graph.steps.count) exceeds limit \(maxStepsPerGraph)"))
        }
        if !catalog.tools.isEmpty {
            let allowedTools = Set(catalog.tools)
            for (index, step) in graph.steps.enumerated() where step.type == .tool {
                if let tool = step.tool, !tool.isEmpty, !allowedTools.contains(tool) {
                    issues.append(.init("graphs.\(graphName).steps[\(index)].tool", "tool '\(tool)' is not an available in-process MCP tool"))
                }
            }
        }
        if baseSpec == nil && graphName == ComposeSpec.defaultPipeline {
            issues += ComposeGraphValidator.validate(spec)
        }
        return issues.reduce(into: [ComposeSpec.Issue]()) { unique, issue in
            if !unique.contains(issue) { unique.append(issue) }
        }
    }

    private static func stripMarkdownFence(_ text: String) -> String {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.hasPrefix("```") else { return trimmed }
        let lines = trimmed.split(separator: "\n", omittingEmptySubsequences: false)
        guard lines.count >= 2, lines.last?.trimmingCharacters(in: .whitespaces).hasPrefix("```") == true else {
            return trimmed
        }
        return lines.dropFirst().dropLast().joined(separator: "\n").trimmingCharacters(in: .whitespacesAndNewlines)
    }
}
