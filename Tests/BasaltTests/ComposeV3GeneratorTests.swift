import Testing
import Foundation
import Synchronization
import Hummingbird
import HummingbirdTesting
import HTTPTypes
import NIOCore
import MLXLMCommon
import MLXGuidedGeneration
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer
@testable import BasaltCLI

@Suite("Compose v3 P3 constrained text-to-graph generator, validator retry, CLI, and REST (#898)", .serialized, .timeLimit(.minutes(2)))
struct ComposeV3GeneratorTests {
    static func mockResponse(_ text: String) -> GenerationResponse {
        GenerationResponse(
            generatedText: text,
            promptTokens: 16,
            completionTokens: 24,
            tokensPerSecond: 50,
            generationTime: 0.4,
            timeToFirstToken: 0.05,
            memory: GenerationResponse.MemoryUsage(peakBytes: 0, activeBytes: 0, cacheBytes: 0),
            finishReason: .stop
        )
    }

    static let sampleComposeYAML = """
        version: 3
        name: desk
        models:
          chat:
            source: mlx-community/gemma-4-12B-it-qat-4bit
          jev:
            source: cloud:openrouter/openai/gpt-5-mini
            api_key_env: OPENROUTER_API_KEY
        graphs:
          default:
            steps:
              - { id: route, type: decide, cascade: [jev, chat], in: { state: "$input.text" } }
              - { id: seed, type: model, model: chat, needs: [route], in: { prompt: "{{$input.text}}" } }
            output: seed
        """

    static let validGraphJSON = #"""
        {
          "budget": { "max_model_calls": 6, "max_tokens": 4096, "max_seconds": 90, "usd_max": 0.05 },
          "steps": [
            { "id": "read", "type": "perceive", "documents": ["apple-vision"], "in": { "files": "$input.attachments" }, "out": "text" },
            { "id": "route", "type": "decide", "cascade": ["jev", "chat"], "escalate_below": 0.6, "in": { "state": "$input.text" }, "out": "decision" },
            { "id": "facts", "type": "memory", "store": "semantic_cache", "operation": "lookup", "in": { "query": "$input.text" }, "out": "text" },
            { "id": "info", "type": "tool", "needs": ["read"], "tool": "status", "out": "json", "timeout": 30, "retry": { "max": 1 }, "on_error": "skip" },
            { "id": "ok", "type": "approve", "needs": ["route"], "when": { "decide": { "kind": "code" } }, "timeout": 300 },
            { "id": "answer", "type": "model", "needs": ["read", "route", "facts"], "model": "chat", "in": { "prompt": "{{read}}\n{{facts}}\n{{$input.text}}" }, "out": "text", "max_tokens": 512, "temperature": 0.2 }
          ],
          "output": "answer"
        }
        """#

    @Test("Catalog builder and JSON Schema pass strict JSONSchemaGate and XGrammar compilation")
    func catalogPromptAndStrictXGrammarSchema() throws {
        let baseSpec = try ComposeFile.parse(Self.sampleComposeYAML, file: "desk.yaml")
        let catalog = ComposeGraphCapabilityCatalog.from(spec: baseSpec, tools: ["status", "basalt_ocr"])
        #expect(catalog.modelNames == ["chat", "jev"])
        #expect(catalog.documentPerceivers == ["apple-vision", "chat"])
        #expect(catalog.audioPerceivers == ["speech-analyzer", "chat"])
        #expect(catalog.tools == ["status", "basalt_ocr"])

        let schema = ComposeGraphSchemaBuilder.jsonSchema(for: catalog)
        let prepared = try JSONSchemaGate.prepare(schema, strict: true)
        #expect(prepared.relaxations.isEmpty)
        _ = try GrammarConstraint(tokenizer: SchemaCheck.bytes, jsonSchema: prepared.schema)
        #expect(try SchemaCheck.accepts(schema, Self.validGraphJSON, strict: true))
        #expect(try !SchemaCheck.accepts(schema, #"{"steps":[]}"#, strict: true))
        #expect(try !SchemaCheck.accepts(schema, #"{"steps":[{"id":"a","type":"bogus"}],"output":"a"}"#, strict: true))

        let prompt = ComposeGraphGeneratorCore.buildSystemPrompt(catalog: catalog, graphName: "default")
        #expect(prompt.contains("chat (local)"))
        #expect(prompt.contains("jev (cloud)"))
        #expect(prompt.contains("apple-vision"))
        #expect(prompt.contains("basalt_ocr"))
        #expect(prompt.contains("semantic_cache"))
        #expect(prompt.contains("needs may reference earlier step ids only"))
    }

    @Test("Valid generated JSON converts to ComposeGraphSpec and round-trips through ComposeFile.parse")
    func validGraphRoundTrips() throws {
        let baseSpec = try ComposeFile.parse(Self.sampleComposeYAML, file: "desk.yaml")
        let catalog = ComposeGraphCapabilityCatalog.from(spec: baseSpec, tools: ["status", "basalt_ocr"])
        let parsed = try ComposeGraphGeneratorCore.parseAndValidate(
            jsonText: Self.validGraphJSON,
            graphName: "default",
            catalog: catalog,
            baseSpec: baseSpec
        ).get()
        #expect(parsed.graph.steps.count == 6)
        #expect(parsed.graph.output == "answer")
        #expect(parsed.graph.budget?.maxModelCalls == 6)
        #expect(parsed.graph.steps[3].timeoutSeconds == 30)
        #expect(parsed.graph.steps[3].retry?.max == 1)
        #expect(parsed.graph.steps[3].onError == .skip)
        let reparsed = try ComposeFile.parse(parsed.yaml, file: "generated.yaml")
        #expect(reparsed.issues.isEmpty)
        #expect(reparsed.graphs["default"]?.steps.count == 6)
    }

    @Test("Validator rejects cyclic/backward needs, missing models, unknown tools, bad templates, bad budgets, and missing outputs", arguments: [
        (#"{"steps":[{"id":"a","type":"model","model":"chat","needs":["b"]},{"id":"b","type":"model","model":"chat"}],"output":"b"}"#, "must be an earlier step"),
        (#"{"steps":[{"id":"a","type":"model","model":"chat","needs":["a"]}],"output":"a"}"#, "must be an earlier step"),
        (#"{"steps":[{"id":"a","type":"model","model":"ghost"}],"output":"a"}"#, "not a model declared"),
        (#"{"steps":[{"id":"a","type":"tool","tool":"ext:bad"}],"output":"a"}"#, "in-process basalt MCP tool name"),
        (#"{"steps":[{"id":"a","type":"tool","tool":"unknown_tool"}],"output":"a"}"#, "not an available in-process MCP tool"),
        (#"{"steps":[{"id":"a","type":"model","model":"chat"},{"id":"b","type":"model","model":"chat","in":{"prompt":"{{a}}"}}],"output":"b"}"#, "must appear in needs"),
        (#"{"steps":[{"id":"a","type":"model","model":"chat","in":{"prompt":"{{$input.nope}}"}}],"output":"a"}"#, "unknown input field"),
        (#"{"budget":{"max_model_calls":0},"steps":[{"id":"a","type":"model","model":"chat"}],"output":"a"}"#, "must be positive"),
        (#"{"steps":[{"id":"a","type":"model","model":"chat"}],"output":"missing"}"#, "is not a step declared"),
        (#"{"steps":[{"id":"a","type":"model","model":"chat","on_error":"b"},{"id":"b","type":"model","model":"chat","needs":["a"]}],"output":"b"}"#, "cannot depend on"),
        (#"not-json"#, "failed to decode graph JSON"),
    ])
    func rejectsInvalidGraphs(_ json: String, _ expectedDiagnostic: String) throws {
        let baseSpec = try ComposeFile.parse(Self.sampleComposeYAML, file: "desk.yaml")
        let catalog = ComposeGraphCapabilityCatalog.from(spec: baseSpec, tools: ["status"])
        let result = ComposeGraphGeneratorCore.parseAndValidate(jsonText: json, graphName: "default", catalog: catalog, baseSpec: baseSpec)
        switch result {
        case .success:
            Issue.record("expected validation failure for \(json)")
        case .failure(let failure):
            #expect(failure.summary.contains(expectedDiagnostic), "expected '\(expectedDiagnostic)' in '\(failure.summary)'")
        }
    }

    @Test("ComposeGraphGenerator retries with validation diagnostics and accepts corrected graph")
    func retryWithValidationFeedback() async throws {
        let baseSpec = try ComposeFile.parse(Self.sampleComposeYAML, file: "desk.yaml")
        let catalog = ComposeGraphCapabilityCatalog.from(spec: baseSpec, tools: ["status"])
        let seenRequests = Mutex<[GenerationRequest]>([])
        let badJSON = #"{"steps":[{"id":"read","type":"perceive","documents":["apple-vision"],"in":{"files":"$input.attachments"}},{"id":"answer","type":"model","model":"chat","in":{"prompt":"{{read}}"}}],"output":"answer"}"#
        let fixedJSON = #"{"steps":[{"id":"read","type":"perceive","documents":["apple-vision"],"in":{"files":"$input.attachments"}},{"id":"answer","type":"model","model":"chat","needs":["read"],"in":{"prompt":"{{read}}\n{{$input.text}}"}}],"output":"answer"}"#

        let generator = ComposeGraphGenerator { request throws(BasaltError) in
            let attempt = seenRequests.withLock {
                $0.append(request)
                return $0.count
            }
            return Self.mockResponse(attempt == 1 ? badJSON : fixedJSON)
        }

        let outcome = try await generator.generate(
            ComposeGraphGeneratorCore.Request(
                prompt: "Read attachments and answer",
                maxAttempts: 3,
                seed: 7
            ),
            catalog: catalog,
            baseSpec: baseSpec
        )
        #expect(outcome.attempts == 2)
        #expect(outcome.diagnostics.count == 1)
        #expect(outcome.diagnostics[0].contains("must appear in needs"))

        let recorded = seenRequests.withLock { $0 }
        #expect(recorded.count == 2)
        if case .jsonSchema(_, let strict)? = recorded[0].responseFormat {
            #expect(strict)
        } else {
            Issue.record("expected .jsonSchema responseFormat")
        }
        #expect(recorded[0].enableThinking == false)
        #expect(recorded[0].seed == 7)
        #expect(recorded[1].prompt.contains("must appear in needs"))

        let reparsed = try ComposeFile.parse(outcome.yaml, file: "retry.yaml")
        #expect(reparsed.issues.isEmpty)
        #expect(reparsed.graphs["default"]?.steps.count == 2)
    }

    @Test("ComposeGraphGenerator fails cleanly when validation attempts are exhausted")
    func exhaustsRetries() async throws {
        let generator = ComposeGraphGenerator { _ throws(BasaltError) in
            Self.mockResponse(#"{"steps":[{"id":"a","type":"model","model":"missing"}],"output":"a"}"#)
        }
        do {
            _ = try await generator.generate(prompt: "Answer a question", maxAttempts: 2)
            Issue.record("expected ComposeGraphGenerator to throw after exhausting retries")
        } catch {
            guard case .invalidRequestStructure(let details) = error else {
                Issue.record("expected invalidRequestStructure, got \(error)")
                return
            }
            #expect(details.contains("2 attempt(s)"))
            #expect(details.contains("not a model declared"))
        }
    }
}

extension ComposeV3GeneratorTests {
    @Test("TinyModel engine compiles Compose v3 graph schema into XGrammar and generates constrained JSON")
    func tinyModelXGrammarGeneration() async throws {
        let engine = try await ConstrainedModel.engine()
        let catalog = ComposeGraphCapabilityCatalog.from(spec: nil, defaultModelId: "tiny-qwen3", tools: ["status"])
        let schema = ComposeGraphSchemaBuilder.jsonSchema(for: catalog)
        let prepared = try JSONSchemaGate.prepare(schema, strict: true)
        let vocabulary = try await engine.loadedGrammarVocabulary().get()
        _ = try GrammarConstraint(tokenizer: vocabulary.tokenizer, jsonSchema: prepared.schema)

        var req = GenerationRequest(prompt: "Build a one-step chat graph.", maxTokens: 48, temperature: 0)
        req.enableThinking = false
        req.responseFormat = .jsonSchema(schema, strict: true)
        let response = try await engine.generate(request: req)
        #expect(!response.generatedText.isEmpty)
        if response.finishReason == .stop {
            #expect(try SchemaCheck.accepts(schema, response.generatedText, strict: true))
        } else {
            #expect(response.generatedText.first == "{")
        }

        let generator = ComposeGraphGenerator(engine: engine)
        do {
            let outcome = try await generator.generate(
                ComposeGraphGeneratorCore.Request(prompt: "Answer with chat", maxAttempts: 1, maxTokens: 48, temperature: 0),
                catalog: catalog
            )
            #expect(!outcome.yaml.isEmpty)
        } catch {
            #expect("\(error)".contains("failed validation after 1 attempt(s)"))
        }
    }
}

extension ComposeV3GeneratorTests {

    @Test("CLI compose generate validates options, parses --file, and writes Compose v3 YAML to --out")
    func cliGenerateCommand() async throws {
        let parsed = try ComposeCommand.Generate.parse([
            "--prompt", "Summarize documents",
            "--file", "desk.yaml",
            "--out", "out.yaml",
            "--graph", "side-graph",
            "--max-attempts", "4",
        ])
        #expect(parsed.prompt == "Summarize documents")
        #expect(parsed.file == "desk.yaml")
        #expect(parsed.out == "out.yaml")
        #expect(parsed.graphName == "side-graph")
        #expect(parsed.maxAttempts == 4)

        #expect(throws: (any Error).self) { _ = try ComposeCommand.Generate.parse(["--prompt", "   "]) }
        #expect(throws: (any Error).self) { _ = try ComposeCommand.Generate.parse(["--prompt", "ok", "--max-attempts", "0"]) }
        #expect(throws: (any Error).self) { _ = try ComposeCommand.Generate.parse(["--prompt", "ok", "--max-attempts", "7"]) }
        #expect(throws: (any Error).self) { _ = try ComposeCommand.Generate.parse(["--prompt", "ok", "--max-tokens", "0"]) }
        #expect(throws: (any Error).self) { _ = try ComposeCommand.Generate.parse(["--prompt", "ok", "--temperature", "-0.1"]) }
        #expect(throws: (any Error).self) { _ = try ComposeCommand.Generate.parse(["--prompt", "ok", "--set", "broken"]) }

        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("compose-gen-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let inputFile = dir.appendingPathComponent("compose.yaml")
        let outputFile = dir.appendingPathComponent("generated.yaml")
        try Self.sampleComposeYAML.write(to: inputFile, atomically: true, encoding: .utf8)

        let generator = ComposeGraphGenerator { _ throws(BasaltError) in
            Self.mockResponse(Self.validGraphJSON)
        }
        let command = try ComposeCommand.Generate.parse([
            "--prompt", "Build research desk",
            "--file", inputFile.path,
            "--out", outputFile.path,
        ])
        let yaml = try await command.execute(generator: generator)
        try yaml.write(to: outputFile, atomically: true, encoding: .utf8)
        let written = try String(contentsOf: outputFile, encoding: .utf8)
        let reparsed = try ComposeFile.parse(written, file: outputFile.path)
        #expect(reparsed.issues.isEmpty)
        #expect(reparsed.graphs["default"]?.steps.count == 6)
    }

    @Test("REST POST /v1/compose/generate generates validated YAML, retries failures, checks auth, and aligns middleware limits")
    func restComposeGenerate() async throws {
        let engine = MockInferenceEngine()
        let count = Mutex(0)
        await engine.setResponder { request in
            let n = count.withLock {
                $0 += 1
                return $0
            }
            if case .jsonSchema = request.responseFormat {} else {
                return "not constrained"
            }
            if n == 1 {
                return #"{"steps":[{"id":"a","type":"model","model":"missing"}],"output":"a"}"#
            }
            return #"{"steps":[{"id":"a","type":"model","model":"chat","in":{"prompt":"{{$input.text}}"}}],"output":"a"}"#
        }
        let orchestrator = ModelOrchestratorActor(engine: engine)
        try await orchestrator.loadModel(path: "mock")

        var control = ComposeControl(
            status: { ComposeStatus(name: "desk", pipelines: ["default"], models: [], spentToday: 0) },
            apply: { _ throws(BasaltError) in ComposeDiff() }
        )
        control.parseSpec = { apply throws(BasaltError) in
            try ComposeHost.parse(apply)
        }
        let config = try ServerConfig(
            modelPath: "mock",
            apiKey: "admin-secret",
            access: .init(virtualKeys: [VirtualKey(key: "vk-secret", id: "vk1")])
        )
        let server = RESTServer(orchestrator: orchestrator, config: config)
            .withPipelines(nil, compose: control)

        let body = try JSONSerialization.data(withJSONObject: [
            "prompt": "Answer user question with chat",
            "yaml": Self.sampleComposeYAML,
            "max_attempts": 3,
        ])

        try await Application(router: server.makeRouter()).test(.router) { client in
            try await client.execute(
                uri: "/v1/compose/generate",
                method: .post,
                headers: [.contentType: "application/json", .authorization: "Bearer vk-secret"],
                body: ByteBuffer(bytes: body)
            ) { res in
                #expect(res.status == .forbidden)
            }

            try await client.execute(
                uri: "/v1/compose/generate",
                method: .post,
                headers: [.contentType: "application/json", .authorization: "Bearer admin-secret"],
                body: ByteBuffer(bytes: body)
            ) { res in
                #expect(res.status == .ok)
                let obj = try #require(try JSONSerialization.jsonObject(with: Data(buffer: res.body)) as? [String: Any])
                #expect(obj["graph_name"] as? String == "default")
                #expect(obj["attempts"] as? Int == 2)
                #expect(obj["steps_count"] as? Int == 1)
                #expect(obj["output"] as? String == "a")
                let yaml = try #require(obj["yaml"] as? String)
                let reparsed = try ComposeFile.parse(yaml, file: "rest.yaml")
                #expect(reparsed.issues.isEmpty)
            }

            let badPayload = try JSONSerialization.data(withJSONObject: ["prompt": "  "])
            try await client.execute(
                uri: "/v1/compose/generate",
                method: .post,
                headers: [.contentType: "application/json", .authorization: "Bearer admin-secret"],
                body: ByteBuffer(bytes: badPayload)
            ) { res in
                #expect(res.status == .badRequest)
            }
        }

        #expect(JSONNestingLimitMiddleware<BasicRequestContext>.bodyLimit(for: "/v1/compose/generate") == ComposeController.bodyLimit)
        #expect(JSONNestingLimitMiddleware<BasicRequestContext>.bodyLimit(for: "/api/v1/compose/generate") == ComposeController.bodyLimit)
    }
}
