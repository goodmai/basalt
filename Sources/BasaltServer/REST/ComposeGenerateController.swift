import Foundation
import Hummingbird
import BasaltCore

struct ComposeGenerateController: Sendable {
    static let path = "/v1/compose/generate"

    struct RequestBody: Decodable, Sendable {
        let prompt: String
        let graphName: String?
        let model: String?
        let models: [String: String]?
        let adapters: [String]?
        let tools: [String]?
        let yaml: String?
        let base: String?
        let variables: [String: String]?
        let profiles: [String]?
        let maxAttempts: Int?
        let maxTokens: Int?
        let temperature: Double?
        let seed: UInt64?

        enum CodingKeys: String, CodingKey {
            case prompt, model, models, adapters, tools, yaml, base, variables, profiles, temperature, seed
            case graphName = "graph_name"
            case maxAttempts = "max_attempts"
            case maxTokens = "max_tokens"
        }
    }

    struct ResponseBodyPayload: Encodable, Sendable {
        let graphName: String
        let yaml: String
        let json: String
        let attempts: Int
        let stepsCount: Int
        let output: String
        let diagnostics: [String]

        enum CodingKeys: String, CodingKey {
            case yaml, json, attempts, output, diagnostics
            case graphName = "graph_name"
            case stepsCount = "steps_count"
        }
    }

    let orchestrator: any ModelOrchestrating
    let defaultModelId: String
    let compose: ComposeControl?
    let toolNames: [String]

    init(
        orchestrator: any ModelOrchestrating,
        defaultModelId: String,
        compose: ComposeControl? = nil,
        toolNames: [String] = ComposeGraphCapabilityCatalog.defaultInProcessTools
    ) {
        self.orchestrator = orchestrator
        self.defaultModelId = defaultModelId
        self.compose = compose
        self.toolNames = toolNames
    }

    func add(to group: RouterGroup<BasicRequestContext>) {
        group.post("/compose/generate") { request, _ in await self.generate(request) }
    }

    func generate(_ request: Request) async -> Response {
        do {
            let data = Data(try await request.body.collect(upTo: ComposeController.bodyLimit).readableBytesView)
            guard let body = try? JSONDecoder().decode(RequestBody.self, from: data) else {
                throw BasaltError.invalidRequestStructure(
                    details: "\(Self.path) takes {\"prompt\", \"graph_name\"?, \"model\"?, \"models\"?, \"yaml\"?, \"max_attempts\"?, \"max_tokens\"?, \"temperature\"?}"
                )
            }
            let validated = try validate(body)
            let (baseSpec, catalog) = try await resolveCatalog(body)
            let targetModel = body.model
            let outcome = try await ComposeGraphGeneratorCore.generate(
                request: validated,
                catalog: catalog,
                baseSpec: baseSpec
            ) { genRequest throws(BasaltError) in
                try await orchestrator.generate(request: genRequest, modelId: targetModel)
            }
            let payload = ResponseBodyPayload(
                graphName: outcome.graphName,
                yaml: outcome.yaml,
                json: outcome.json,
                attempts: outcome.attempts,
                stepsCount: outcome.graph.steps.count,
                output: outcome.graph.output,
                diagnostics: outcome.diagnostics
            )
            return ComposeController.json(payload)
        } catch {
            return ProviderErrorResponse.response(for: error, path: Self.path)
        }
    }

    private func validate(_ body: RequestBody) throws(BasaltError) -> ComposeGraphGeneratorCore.Request {
        let prompt = body.prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !prompt.isEmpty else {
            throw .invalidRequestStructure(details: "\(Self.path): prompt must not be empty")
        }
        let graphName = body.graphName ?? ComposeSpec.defaultPipeline
        guard graphName == ComposeSpec.defaultPipeline
                || (!graphName.isEmpty && graphName.allSatisfy({ $0.isLowercase || $0.isNumber || $0 == "-" }))
        else {
            throw .invalidRequestStructure(details: "\(Self.path): graph_name uses lowercase letters, digits and -")
        }
        if let maxAttempts = body.maxAttempts, !(1 ... 6).contains(maxAttempts) {
            throw .invalidRequestStructure(details: "\(Self.path): max_attempts must lie between 1 and 6")
        }
        if let maxTokens = body.maxTokens, maxTokens <= 0 {
            throw .invalidRequestStructure(details: "\(Self.path): max_tokens must be positive")
        }
        if let temperature = body.temperature, !temperature.isFinite || temperature < 0 {
            throw .invalidRequestStructure(details: "\(Self.path): temperature must be non-negative")
        }
        return ComposeGraphGeneratorCore.Request(
            prompt: prompt,
            graphName: graphName,
            maxAttempts: body.maxAttempts ?? 3,
            maxTokens: body.maxTokens ?? 2048,
            temperature: body.temperature ?? 0.0,
            seed: body.seed
        )
    }

    private func resolveCatalog(
        _ body: RequestBody
    ) async throws(BasaltError) -> (ComposeSpec?, ComposeGraphCapabilityCatalog) {
        let availableTools = body.tools ?? toolNames
        if let yaml = body.yaml {
            guard let parseSpec = compose?.parseSpec else {
                throw .invalidRequestStructure(details: "\(Self.path): yaml requires a compose-enabled server; pass models instead")
            }
            let apply = ComposeApply(yaml: yaml, base: body.base, variables: body.variables, profiles: body.profiles)
            let spec = try await parseSpec(apply)
            return (spec, ComposeGraphCapabilityCatalog.from(spec: spec, defaultModelId: defaultModelId, tools: availableTools))
        }
        if let explicitModels = body.models, !explicitModels.isEmpty {
            let models = explicitModels.mapValues { ComposeSpec.Model(source: ComposeSpec.Source($0)) }
            let firstLocal = models.first(where: { !$0.value.isCloud })?.key ?? explicitModels.keys.sorted().first ?? ""
            var spec = ComposeSpec(name: "generated-compose", models: models, answer: firstLocal)
            spec.version = 3
            spec.hasPipeline = false
            var catalog = ComposeGraphCapabilityCatalog.from(spec: spec, defaultModelId: defaultModelId, tools: availableTools)
            if let adapters = body.adapters { catalog.adapters = adapters.sorted() }
            return (nil, catalog)
        }
        if let compose {
            let status = await compose.status()
            if !status.models.isEmpty {
                let modelInfos = status.models.map {
                    ComposeGraphCapabilityCatalog.ModelInfo(name: $0.name, source: $0.source, isCloud: $0.source.hasPrefix("cloud:"))
                }
                let localNames = modelInfos.filter { !$0.isCloud }.map(\.name)
                return (
                    nil,
                    ComposeGraphCapabilityCatalog(
                        models: modelInfos,
                        tools: availableTools,
                        adapters: body.adapters?.sorted() ?? [],
                        documentPerceivers: [ComposeSpec.appleVision] + localNames,
                        audioPerceivers: [ComposeSpec.speechAnalyzer] + localNames
                    )
                )
            }
        }
        var catalog = ComposeGraphCapabilityCatalog.from(
            spec: nil,
            defaultModelId: body.model ?? defaultModelId,
            tools: availableTools
        )
        if let adapters = body.adapters { catalog.adapters = adapters.sorted() }
        return (nil, catalog)
    }
}
