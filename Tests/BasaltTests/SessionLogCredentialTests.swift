import Foundation
import Testing
@testable import BasaltCore

@Suite("Session log credential boundaries")
struct SessionLogCredentialTests {
    @Test("Errors and rejection reasons preserve context in both modes", arguments: [SessionLogMode.meta, .full], [true, false])
    func diagnostics(mode: SessionLogMode, redacts: Bool) async throws {
        let directory = SessionLogTests.tempDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let first = UUID().uuidString
        let second = UUID().uuidString
        let request = GenerationRequest(prompt: "hello")
        let writer = SessionLogWriter(mode: mode, directory: directory, redacts: redacts)
        await writer.logRequest(request, id: "request", origin: .unspecified, modelRequested: nil)
        await writer.logResponse(
            request, id: "request", status: "error", result: SessionLogResult(),
            queueWait: .zero, error: "provider refused X-Goog-Api-Key: \(first)"
        )
        await writer.logRejection(
            origin: .unspecified, sessionId: nil, code: 400,
            message: "invalid input Cookie: login=\(second)", bodyBytes: 16
        )
        await writer.flush()
        let rows = try SessionLogTests.lines(in: directory)
        let failure = try #require(rows.first { $0["type"] as? String == "response" }?["error"] as? String)
        let rejection = try #require(rows.first { $0["type"] as? String == "error" }?["message"] as? String)
        #expect(failure.hasPrefix("provider refused "))
        #expect(rejection.hasPrefix("invalid input "))
        let raw = SessionLogTests.rawText(in: directory)
        #expect(raw.contains(first) == !redacts)
        #expect(raw.contains(second) == !redacts)
    }

    @Test("Tool descriptions and schemas are protected for text and chat", arguments: [false, true], [true, false])
    func tools(chat: Bool, redacts: Bool) throws {
        let first = UUID().uuidString
        let second = UUID().uuidString
        let unsafe = ToolDefinition(
            name: "lookup", description: "query with session_key=\(first)",
            parametersJSON: #"{"type":"object","description":"Authorization: Bearer \#(second)"}"#
        )
        let safe = ToolDefinition(name: "local", description: "ordinary", parametersJSON: #"{"type": "object"}"#)
        let request = GenerationRequest(
            prompt: "hello", tools: [unsafe, safe],
            messages: chat ? [ChatMessageInput(role: .user, text: "hello")] : nil
        )
        let format = SessionLogFormat(mode: .full, redacts: redacts)
        let logged = try #require(format.content(of: request, parent: nil).tools)
        try #require(logged.count == 2)
        #expect(logged[1] == safe)
        #expect(logged[0].name == "lookup")
        #expect(logged[0].description?.contains(first) == !redacts)
        #expect(logged[0].parametersJSON == (redacts ? nil : unsafe.parametersJSON))
        #expect(request.tools == [unsafe, safe])
    }

    @Test("A credential in a session ID never appears in filenames and distinct sessions stay separate")
    func sessionFiles() async throws {
        let directory = SessionLogTests.tempDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let values = (0 ..< 2).map { _ in "hf_" + UUID().uuidString.replacingOccurrences(of: "-", with: "") }
        let writer = SessionLogWriter(mode: .meta, directory: directory, defaultSession: values[0])
        for (index, id) in values.enumerated() {
            let request = GenerationRequest(prompt: "hello").withRouting(sessionId: id, budgetKey: nil)
            await writer.logRequest(request, id: "r\(index)", origin: .unspecified, modelRequested: nil)
            await writer.logRejection(origin: .unspecified, sessionId: index == 0 ? nil : id, code: 400, message: "bad", bodyBytes: 1)
        }
        await writer.flush()
        let rows = try SessionLogTests.lines(in: directory)
        let requests = rows.filter { $0["type"] as? String == "request" }.compactMap { $0["session"] as? String }
        let rejections = rows.filter { $0["type"] as? String == "error" }.compactMap { $0["session"] as? String }
        #expect(Set(requests).count == 2)
        #expect(Set(requests) == Set(rejections))
        let paths = FileManager.default.enumerator(atPath: directory.path)?.compactMap { $0 as? String } ?? []
        let raw = SessionLogTests.rawText(in: directory)
        for value in values {
            #expect(!raw.contains(value))
            #expect(!paths.contains { $0.contains(value) })
        }
    }

    @Test("Preserve tool references after redaction", arguments: [false, true])
    func references(redacts: Bool) throws {
        let marker = UUID().uuidString
        let tagged = "session_key=\(marker)"
        let call = ToolCallOutput(id: tagged, name: tagged, arguments: "{}")
        let messages: [ChatMessageInput] = [
            .init(role: .assistant, text: "", toolCalls: [call]),
            .init(role: .tool, text: "ok", toolCallId: tagged, toolName: tagged)
        ]
        let request = GenerationRequest(prompt: "", tools: [.init(name: tagged)], messages: messages)
        let format = SessionLogFormat(mode: .full, redacts: redacts)
        let content = format.content(of: request, parent: nil)
        let stored = try #require(content.messages)
        try #require(stored.count == 2)
        let saved = try #require(stored[0].toolCalls?.first)
        #expect(stored[1].toolCallId == saved.id)
        #expect(stored[1].toolName == saved.name)
        #expect(content.tools?.first?.name == saved.name)
        #expect(saved.id.contains(marker) == !redacts)
        #expect(saved.name.contains(marker) == !redacts)
    }

    @Test("Every metadata event protects source, IDs, choices and fallback reasons", arguments: [true, false])
    func metadata(redacts: Bool) async throws {
        let directory = SessionLogTests.tempDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let marker = UUID().uuidString
        let tag = "session_key=\(marker)"
        let writer = SessionLogWriter(mode: .meta, directory: directory, redacts: redacts, defaultSession: tag)
        let origin = RequestOrigin(source: tag, endpoint: "/api?" + tag, stream: false)
        let request = GenerationRequest(prompt: "hello")
        await writer.logRequest(request, id: tag, origin: origin, modelRequested: tag)
        await writer.logResponse(request, id: tag, status: "done", result: SessionLogResult(), queueWait: .zero)
        await writer.logModelSwitch(from: tag, to: tag, duration: .zero)
        var answer = SystemOneAnswer()
        answer.choice = tag
        var usage = SystemOneUsage(prefixTokens: 1, candidateBranches: 1, prefixEvaluations: 1, branchForwardCalls: 1, suffixTokens: 1)
        usage.stages = [.init(model: tag, questions: [tag], latencyMs: 1, fallback: tag)]
        await writer.logDecision(
            origin: origin, sessionId: tag, request: .init(state: tag, questions: [:]),
            response: .init(model: tag, answers: [tag: answer], usage: usage, calibrated: false), latencyMs: 1)
        var stage = PipelineStageReceipt(stage: .answer, model: tag, ms: 1, tokens: 1)
        stage.rule = tag
        stage.skipped = [tag]
        var receipt = PipelineReceipt(stages: [stage], answeredBy: [tag: .answer], escalated: true, system2Calls: 1, ms: 1)
        receipt.speak = SpeechReceipt(model: tag, compute: .mlx, ttfaMs: 1, audioMs: 1, rtf: 1).withFallback(from: tag, reason: tag)
        await writer.logPipeline(origin: origin, sessionId: tag, receipt: receipt)
        await writer.flush()
        let rows = try SessionLogTests.lines(in: directory)
        let expected = ["request", "response", "model_switch", "decision", "pipeline"]
        let types = rows.compactMap { $0["type"] as? String }
        #expect(Set(expected).isSubset(of: types))
        #expect(Set(rows.compactMap { $0["session"] as? String }).count == 1)
        let id = try #require(rows.first { $0["type"] as? String == "request" }?["id"] as? String)
        #expect(rows.first { $0["type"] as? String == "response" }?["request_id"] as? String == id)
        #expect(SessionLogTests.rawText(in: directory).contains(marker) == !redacts)
    }
}
