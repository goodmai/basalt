import Darwin
import Foundation
import HTTPTypes
import Hummingbird
import HummingbirdTesting
import NIOCore
import Testing
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

private enum ToolReplayEvidence {
    static func save(stats: Data, frontier: Data, model: String, to url: URL) throws {
        let observed = try JSONDecoder().decode(FrontierTelemetryResponse.self, from: frontier)
        guard observed.loaded, !model.isEmpty, observed.modelId == model else {
            throw BasaltError.invalidRequestStructure(details: "Tool replay telemetry does not identify the loaded checkpoint")
        }
        let directory = try PosixIO.openDirectory(path: url.deletingLastPathComponent().path)
        let statsName = url.lastPathComponent + ".stats.json"
        let frontierName = url.lastPathComponent + ".frontier.json"
        let exclusive = O_CREAT | O_WRONLY | O_EXCL
        var committed = false
        let statsFile = try PosixIO.openAt(directory: directory, name: statsName, flags: exclusive, mode: 0o600)
        defer { if !committed { rollback(statsFile, in: directory, name: statsName) } }
        let frontierFile = try PosixIO.openAt(directory: directory, name: frontierName, flags: exclusive, mode: 0o600)
        defer { if !committed { rollback(frontierFile, in: directory, name: frontierName) } }
        try statsFile.writeAll(stats)
        try frontierFile.writeAll(frontier)
        committed = true
    }

    private static func rollback(
        _ file: borrowing PosixFileDescriptor, in directory: borrowing PosixFileDescriptor, name: String
    ) {
        var opened = Darwin.stat()
        var current = Darwin.stat()
        guard fstat(file.rawValue, &opened) == 0,
              fstatat(directory.rawValue, name, &current, AT_SYMLINK_NOFOLLOW) == 0,
              opened.st_dev == current.st_dev, opened.st_ino == current.st_ino else { return }
        _ = unlinkat(directory.rawValue, name, 0)
    }
}

@Suite("Tool replay evidence", TrainingScratch())
struct ToolReplayEvidenceTests {
    @Test
    func checkpointLabels() {
        let id = UUID()
        let revision = String(repeating: "a", count: 40)
        let hub = URL(fileURLWithPath: "/cache/models--org--name/snapshots/" + revision)
        let known = ModelRunLog.replayIdentity(for: hub, id: id)
        #expect(known.model == "org/name")
        #expect(known.revision == revision)
        for path in [
            "/Users/example/Models/private-checkpoint", "/private/user/work/model",
            "/cache/models--org--name/other/" + revision, "/cache/models--org--name/snapshots/local",
            "/cache/models--..--name/snapshots/" + revision,
            "/cache/models--wrong--models--org--name/snapshots/" + revision,
            "/cache/models--org--name/snapshots/" + String(repeating: "Ａ", count: 40)
        ] {
            let local = ModelRunLog.replayIdentity(for: URL(fileURLWithPath: path), id: id)
            #expect(local.model == "local-" + id.uuidString)
            #expect(local.revision == "unverified")
        }
    }

    @Test
    func ordinaryLocalRunHidesParentDirectory() {
        let folder = URL(fileURLWithPath: "/Users/example/Models/private-checkpoint")
        let local = ModelRunLog.replayIdentity(for: folder)
        #expect(local.model.hasPrefix("local-"))
        #expect(UUID(uuidString: String(local.model.dropFirst(6))) != nil)
        #expect(local.revision == "unverified")
    }

    @Test
    func differentOrMissingModel() throws {
        let dir = try TrainingScratch.make()
        let url = dir.appending(component: "replay")
        for (loaded, id) in [(true, ""), (false, "test"), (true, "other")] {
            let frontier = try JSONEncoder().encode(FrontierTelemetryResponse(loaded: loaded, modelId: id))
            #expect(throws: BasaltError.self) {
                try ToolReplayEvidence.save(stats: Data(), frontier: frontier, model: "test", to: url)
            }
        }
        #expect(try FileManager.default.contentsOfDirectory(atPath: dir.path).isEmpty)
    }

    @Test
    func restoreAfterFrontierConflict() throws {
        let url = try TrainingScratch.make().appending(component: "replay")
        let existing = url.appendingPathExtension("frontier.json")
        let sentinel = Data("preserve".utf8)
        try sentinel.write(to: existing, options: .withoutOverwriting)
        let frontier = try JSONEncoder().encode(FrontierTelemetryResponse(loaded: true, modelId: "test"))
        #expect(throws: BasaltError.self) {
            try ToolReplayEvidence.save(stats: Data(), frontier: frontier, model: "test", to: url)
        }
        #expect(try Data(contentsOf: existing) == sentinel)
        #expect(!FileManager.default.fileExists(atPath: url.appendingPathExtension("stats.json").path))
    }

    @Test
    func neverReplace() throws {
        let url = try TrainingScratch.make().appending(component: "replay")
        let frontier = try JSONEncoder().encode(FrontierTelemetryResponse(loaded: true, modelId: "test"))
        let stats = Data("{}".utf8)
        try ToolReplayEvidence.save(stats: stats, frontier: frontier, model: "test", to: url)
        #expect(throws: BasaltError.self) {
            try ToolReplayEvidence.save(stats: Data(), frontier: frontier, model: "test", to: url)
        }
        #expect(try Data(contentsOf: url.appendingPathExtension("stats.json")) == stats)
        #expect(try Data(contentsOf: url.appendingPathExtension("frontier.json")) == frontier)
    }
}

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
        let log = try await ModelRunLog("tool-replay", modelPath: path, replayID: UUID())
        defer { log.releaseGPU() }
        let orchestrator = ModelOrchestratorActor(engine: MLXInferenceEngine(), telemetry: TelemetryTracker())
        defer { await withTaskCancellationShield { await orchestrator.shutdown() } }
        try await log.step("load") { try await orchestrator.loadModel(path: path) }
        await orchestrator.setModelId(log.model)
        await orchestrator.telemetry.setModel(log.model)
        let token = UUID().uuidString
        let config = try ServerConfig(modelPath: log.model, restPort: 8080, host: "127.0.0.1", apiKey: token)
        let server = RESTServer(orchestrator: orchestrator, config: config)
        let app = Application(router: server.makeRouter())
        let headers: HTTPFields = [.authorization: "Bearer " + token, .contentType: "application/json"]
        try await app.test(.router) { client in
            for thinking in [false, true] {
                try await Self.replay(client, headers: headers, log: log, thinking: thinking)
            }
            let stats = try await Self.fetch("/api/v1/stats", client: client, headers: headers)
            let frontier = try await Self.fetch("/v1/telemetry/frontier", client: client, headers: headers)
            let snapshot = try JSONDecoder().decode(ServerTelemetrySnapshot.self, from: stats)
            let health = try #require(snapshot.health)
            let matches = health.drift.keys.allSatisfy { $0 == log.model }
            try #require(matches, "Tool replay drift includes another model")
            try ToolReplayEvidence.save(stats: stats, frontier: frontier, model: log.model, to: log.url)
        }
    }

    private static func fetch(_ uri: String, client: any TestClientProtocol, headers: HTTPFields) async throws -> Data {
        try await client.execute(uri: uri, method: .get, headers: headers) { response in
            try #require(response.status == .ok)
            return Data(buffer: response.body)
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
