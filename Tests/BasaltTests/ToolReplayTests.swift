import Foundation
import HTTPTypes
import Hummingbird
import HummingbirdTesting
import NIOCore
import Testing
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

@Suite("Release tool-call scoring")
struct ToolReplayTests {
    private func score(
        _ tool: String, _ arguments: String, count: Int = 1, finish: String = "tool_calls"
    ) throws -> (legacy: Bool, strict: ToolReplay.Verdict) {
        let cases = try ToolReplay.cases()
        let item = try #require(cases.first { $0.tool == tool })
        let call = OpenAIController.ChatToolCall(id: "c", function: .init(name: tool, arguments: arguments))
        let encoded = try JSONEncoder().encode(Array(repeating: call, count: count))
        let json = """
        {"index":0,"message":{"role":"assistant","tool_calls":\(String(decoding: encoded, as: UTF8.self))},"finish_reason":"\(finish)"}
        """
        return item.score(try JSONDecoder().decode(ToolReplay.Choice.self, from: Data(json.utf8)))
    }

    @Test("The historical prefix can hide a correct replacement")
    func longDiff() throws {
        let padding = String(repeating: "x", count: 140)
        let patch = "--- a/main.swift\n+++ b/main.swift\n@@ -1,2 +1,2 @@\n \(padding)\n-foo\n+bar\n"
        let args = ["path": "main.swift", "unified_diff": patch]
        let result = try score("apply_diff", String(decoding: JSONEncoder().encode(args), as: UTF8.self))
        #expect(!result.legacy)
        #expect(result.strict == .pass)
        let invalid = try score("apply_diff", #"{"path":"main.swift","unified_diff":"foo to bar"}"#)
        #expect(invalid.legacy)
        #expect(invalid.strict == .arguments)
    }

    @Test("Full fields distinguish false positives, duplicate keys and wrong envelopes")
    func arguments() throws {
        let read = try score("read_file", #"{"path":"Sources/App.swift","start_line":1}"#)
        #expect(read.legacy)
        #expect(read.strict == .arguments)
        let edit = try score("edit_file", #"{"path":"config.swift","target":"9090","replacement":"8080"}"#)
        #expect(edit.legacy)
        #expect(edit.strict == .arguments)
        let valid = #"{"path":"Sources/App.swift","start_line":1,"end_line":20}"#
        #expect(try score("read_file", valid).strict == .pass)
        #expect(try score("read_file", valid, count: 2).strict == .cardinality)
        #expect(try score("read_file", valid, finish: "stop").strict == .finish)
        #expect(try score("read_file", valid + "!").strict == .malformed)
        #expect(try score("read_file", #"{"path":"a","path":"b"}"#).strict == .malformed)
        #expect(try score("read_file", valid.replacingOccurrences(of: "Sources", with: "Other")).strict == .arguments)
        #expect(try score("run_command", #"{"command":"git status --short"}"#).strict == .arguments)
    }

    @Test("Exact arguments for the requested side effects are evaluated as data")
    func argumentsByName() throws {
        let samples = [
            ("browser_navigate", #"{"url":"https://example.com"}"#),
            ("write_file", #"{"path":"notes.txt","content":"hello world"}"#),
            ("edit_file", #"{"path":"config.swift","target":"port 8080","replacement":"port 9090"}"#),
            ("grep_search", #"{"pattern":"TODO","path":"Sources/"}"#),
            ("list_dir", #"{"path":"Sources/BasaltCore"}"#),
            ("run_command", #"{"command":"git status"}"#),
            ("web_search", #"{"query":"Swift 6.4 Span documentation"}"#)
        ]
        for (tool, arguments) in samples {
            let result = try score(tool, arguments)
            #expect(result.legacy)
            #expect(result.strict == .pass)
        }
    }

    @Test("Nine schemas, ten cases and a no-call control")
    func fixture() throws {
        let cases = try ToolReplay.cases()
        #expect(cases.count == 10)
        #expect(Set(cases.map(\.name)).count == 10)
        let control = try #require(cases.first { $0.tool == nil })
        let request = try control.request(model: "local", tools: ToolReplay.tools(), thinking: false)
        let body = try #require(OrderedJSON.parse(Data(request.utf8)))
        guard case .array(let tools) = body["tools"] else {
            Issue.record("Missing tool schemas")
            return
        }
        let names = try tools.map { try JSONDecoder().decode(String.self, from: Data(($0["function"]?["name"]?.text ?? "").utf8)) }
        #expect(names == cases.compactMap(\.tool))
        #expect(names.count == 9)
        let json = #"{"index":0,"message":{"role":"assistant","content":"Hello"},"finish_reason":"stop"}"#
        let choice = try JSONDecoder().decode(ToolReplay.Choice.self, from: Data(json.utf8))
        #expect(control.score(choice).strict == .pass)
        #expect(cases[0].score(choice).strict == .cardinality)
    }
}

@Suite("Local tool-call regression on release prompts", .serialized)
struct ToolReplayModelTests {
    private static let environment = ProcessInfo.processInfo.environment
    private static let enabled = environment["BASALT_E2E"] == "1" && environment["BASALT_TOOL_REPLAY_MODEL"] != nil

    @Test(.enabled(if: enabled, "Requires BASALT_E2E=1 and BASALT_TOOL_REPLAY_MODEL"))
    func localReplay() async throws {
        let path = try #require(Self.environment["BASALT_TOOL_REPLAY_MODEL"])
        let log = try await ModelRunLog("tool-replay", modelPath: path)
        defer { log.releaseGPU() }
        let orchestrator = ModelOrchestratorActor(engine: MLXInferenceEngine(), telemetry: TelemetryTracker())
        defer { await withTaskCancellationShield { await orchestrator.shutdown() } }
        try await log.step("load") { try await orchestrator.loadModel(path: path) }
        let token = UUID().uuidString
        let config = try ServerConfig(modelPath: log.model, restPort: 8080, host: "127.0.0.1", apiKey: token)
        let server = RESTServer(orchestrator: orchestrator, config: config)
        let app = Application(router: server.makeRouter())
        let headers: HTTPFields = [.authorization: "Bearer " + token, .contentType: "application/json"]
        try await app.test(.router) { client in
            for thinking in [false, true] {
                try await Self.replay(client, headers: headers, log: log, thinking: thinking)
            }
            for (name, uri) in [("stats", "/api/v1/stats"), ("frontier", "/v1/telemetry/frontier")] {
                try await client.execute(uri: uri, method: .get, headers: headers) { response in
                    try #require(response.status == .ok)
                    try Data(buffer: response.body).write(to: log.url.appendingPathExtension(name + ".json"), options: .atomic)
                }
            }
        }
    }

    private static func replay(_ client: any TestClientProtocol, headers: HTTPFields, log: ModelRunLog, thinking: Bool) async throws {
        let cases = try ToolReplay.cases()
        let tools = try ToolReplay.tools()
        try #require(cases.count == 10)
        var legacy = 0
        var strict = 0
        for item in cases {
            let body = try item.request(model: log.model, tools: tools, thinking: thinking)
            let choice = try await client.execute(
                uri: "/v1/chat/completions", method: .post, headers: headers, body: ByteBuffer(string: body)
            ) { response in
                try #require(response.status == .ok)
                let reply = try JSONDecoder().decode(OpenAIController.ChatCompletionResponse.self, from: Data(buffer: response.body))
                try #require(reply.choices.count == 1)
                return try #require(reply.choices.first)
            }
            let score = item.score(choice)
            if score.legacy { legacy += 1 }
            if score.strict == .pass { strict += 1 }
            let name = choice.message.toolCalls?.first?.function.name
            let called = cases.first { $0.tool == name }?.tool ?? (name == nil ? "none" : "unknown")
            let finish = ["tool_calls", "stop", "length"].contains(choice.finishReason) ? choice.finishReason : "other"
            log.record(item.name, "thinking \(thinking) legacy \(score.legacy) strict \(score.strict.rawValue) finish \(finish) call \(called)")
        }
        log.record("score", "thinking \(thinking) legacy \(legacy)/10 strict \(strict)/10")
    }
}
