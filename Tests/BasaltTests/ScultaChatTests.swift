import Foundation
import Testing
@testable import BasaltAppCore
@testable import BasaltCore

@Suite("Sculta chat wire, revisions and orbit")
struct ScultaChatTests {
    static let base = #"{"parts":[[0,48,30,4,0,0,2],[1,16,16,12,0,0,10]]}"#
    static let changed = #"{"parts":[[0,48,30,4,0,0,2],[1,16,16,24,0,0,16],[2,18,18,18,0,0,37]]}"#

    static func message(_ content: String) -> MessageSnapshot {
        var item = MessageSnapshot(id: MessageID(), role: .assistant, parts: [.text(content)])
        var receipt = Receipt(model: "local/cad")
        receipt.observedModel = "local/cad-v1"
        receipt.finishReason = "stop"
        receipt.elapsedSeconds = 1.24
        receipt.completionTokens = 83
        receipt.sculta = true
        item.receipt = receipt
        return item
    }

    @Test func editOnlySelectedPlan() throws {
        var chat = ConversationSnapshot(id: ConversationID())
        chat.systemPrompt = "Keep the camera axis"
        chat.messages = [
            Self.message(Self.base), Self.message(Self.changed),
            MessageSnapshot(id: MessageID(), role: .user, parts: [.text("/sculta " + Self.base + "\nResize the base")])
        ]
        let request = ChatRequest(chat)
        let json = try #require(JSONSerialization.jsonObject(with: request.chatBody()) as? [String: Any])
        let turns = try #require(json["messages"] as? [[String: String]])
        #expect(turns.count == 2)
        #expect(turns.first?["content"] == chat.systemPrompt)
        let payload = try #require(turns.last?["content"])
        #expect(payload.contains("Part 1: box, width 48, depth 30, height 4, centre x=0 y=0 z=2."))
        #expect(payload.contains("Part 2: cylinder, width 16, depth 16, height 12, centre x=0 y=0 z=10."))
        #expect(!payload.contains("ellipsoid, width 18"))
        #expect(!payload.contains(Self.changed))
        #expect(payload.contains("Resize the base"))
        #expect(request.messages.count == 4)
        for blank in ["", "\n", "\r\n   "] {
            chat.messages = [MessageSnapshot(id: MessageID(), role: .user, parts: [.text("/sculta " + Self.base + blank)])]
            #expect(throws: EngineError.self) { try ChatRequest(chat).chatBody() }
        }
    }

    @Test func wire() throws {
        var chat = ConversationSnapshot(id: ConversationID())
        chat.messages = [MessageSnapshot(id: MessageID(), role: .user, parts: [.text("/sculta build a stack")])]
        let request = ChatRequest(chat)
        let body = try #require(JSONSerialization.jsonObject(with: request.chatBody()) as? [String: Any])
        let format = try #require(body["response_format"] as? [String: Any])
        let schema = try #require(format["json_schema"] as? [String: Any])
        #expect(schema["strict"] as? Bool == true)
        #expect(body["enable_thinking"] as? Bool == false)
        let turns = try #require(body["messages"] as? [[String: String]])
        #expect(turns.last?["content"]?.contains("/sculta") == false)
        #expect(schema["schema"] is [String: Any])
        chat.messages.append(Self.message(Self.base))
        chat.messages.append(MessageSnapshot(id: MessageID(), role: .user, parts: [.text("ordinary")]))
        let normal = ChatRequest(chat)
        let actual = try #require(JSONSerialization.jsonObject(with: normal.chatBody()) as? NSDictionary)
        let expected = try #require(JSONSerialization.jsonObject(with: JSONEncoder().encode(normal)) as? NSDictionary)
        #expect(actual == expected)
    }

    @Test func imageRequest() throws {
        var state = ChatState(conversation: ConversationSnapshot(id: ConversationID()))
        let pixel = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
        let data = try #require(Data(base64Encoded: pixel))
        state.attachments = [try #require(ChatAttachment(name: "ref.png", data: data))]
        #expect(!state.canDraftSculta)
        state.draft = "/sculta model this"
        let effects = ChatReducer.reduce(&state, .send(message: MessageID(), reply: MessageID(), run: RunID()))
        guard case .start(_, let request) = effects.last else {
            Issue.record("Expected a VLM chat request")
            return
        }
        let body = try #require(JSONSerialization.jsonObject(with: request.chatBody()) as? [String: Any])
        let turns = try #require(body["messages"] as? [[String: Any]])
        let content = try #require(turns.last?["content"] as? [[String: Any]])
        let image = try #require(content.last?["image_url"] as? [String: String])
        #expect(image["url"] == "data:image/png;base64," + pixel)
    }

    @Test("An empty Sculta reply cannot redirect an attachment-only turn", arguments: [false, true])
    func attachmentAfterSculta(failed: Bool) throws {
        var state = ChatState(conversation: ConversationSnapshot(id: ConversationID()))
        let previous = RunID()
        state.draft = "/sculta make a pedestal"
        _ = ChatReducer.reduce(&state, .send(message: MessageID(), reply: MessageID(), run: previous))
        _ = ChatReducer.reduce(&state, failed ? .failed(previous, .notRunning) : .stop)
        let attachment = try #require(ChatAttachment(name: "notes.pdf", data: Data([1])))
        _ = ChatReducer.reduce(&state, .attach(attachment))
        let run = RunID()
        let effects = ChatReducer.reduce(&state, .send(message: MessageID(), reply: MessageID(), run: run))
        let call = PipelineCall(attachments: [attachment], task: "Summarize the attached files.")
        #expect(effects.last == .perceive(run, call))
        #expect(state.conversation.messages.last?.receipt?.sculta == nil)
        #expect(ChatRequest(state.conversation).isSculta == false)
    }

    @Test("Sculta relays model changes once even when the final frame omits the model")
    func observedModels() async throws {
        let wire = [
            #"{"model":"engine-v1","choices":[{"delta":{"content":"1"}}]}"#,
            #"{"model":"engine-v1","choices":[{"delta":{"content":"2"}}]}"#,
            #"{"model":"engine-v2","choices":[{"delta":{"content":"3"}}]}"#,
            #"{"choices":[{"finish_reason":"stop"}]}"#,
            "[DONE]",
        ].map { "data: \($0)\n\n" }.joined()
        let host = StubURLProtocol.host { _, _ in (200, ["Content-Type": "text/event-stream"], Data(wire.utf8)) }
        let session = URLSession(configuration: StubURLProtocol.configuration)
        defer {
            session.invalidateAndCancel()
            StubURLProtocol.setHandler(for: host, nil)
        }
        let url = try #require(URL(string: "http://\(host)"))
        let client = EngineClient.http(EngineEndpoint(base: url), session: session)
        var chat = ConversationSnapshot(id: ConversationID())
        chat.messages = [MessageSnapshot(id: MessageID(), role: .user, parts: [.text("/sculta make a pedestal")])]
        var output: [ChatDelta] = []
        for try await delta in client.chat(ChatRequest(chat)) { output.append(delta) }
        #expect(output == [
            .observedModel("engine-v1"), .text("1"), .text("2"),
            .observedModel("engine-v2"), .text("3"), .finish("stop"),
        ])
    }

    @Test("Sculta records a model even when only the first frame names it")
    func earlyModel() throws {
        let event = SSEEvent(data: #"{"model":"engine-v1","choices":[{"delta":{"content":"part"}}]}"#)
        var calls: [Int: String] = [:]
        let metadata = try ChatDeltaDecoder.decode(event, toolCallIDs: &calls, sculta: true)
        #expect(metadata == .deltas([.observedModel("engine-v1"), .text("part")]))
        #expect(try ChatDeltaDecoder.decode(event) == .deltas([.text("part")]))
    }

    @Test func stream() throws {
        let event = SSEEvent(data: #"{"model":"engine-v1","choices":[{"finish_reason":"stop"}]}"#)
        var calls: [Int: String] = [:]
        let normal = try ChatDeltaDecoder.decode(event)
        #expect(normal == .deltas([.finish("stop")]))
        let metadata = try ChatDeltaDecoder.decode(event, toolCallIDs: &calls, sculta: true)
        #expect(metadata == .deltas([.observedModel("engine-v1"), .finish("stop")]))
        var state = ChatState(conversation: ConversationSnapshot(id: ConversationID(), model: "chosen"))
        let run = RunID()
        state.draft = "/sculta make a pedestal"
        _ = ChatReducer.reduce(&state, .send(message: MessageID(), reply: MessageID(), run: run))
        for delta in [ChatDelta.text(Self.base), .observedModel("engine-v1"), .finish("stop")] {
            _ = ChatReducer.reduce(&state, .delta(run, delta))
        }
        let timing = RunTiming(timeToFirstToken: .milliseconds(500), streaming: .seconds(2))
        _ = ChatReducer.reduce(&state, .finished(run, timing))
        let item = try #require(state.conversation.messages.last.flatMap(ScultaArtifact.init))
        #expect(item.receipt.elapsedSeconds == 2.5)
        #expect(item.receipt.observedModel == "engine-v1")
        #expect(state.scultaDraft(editing: item)?.contains(Self.base) == true)
        state.draft = "do not replace"
        #expect(state.scultaDraft(editing: item) == nil)
        state.draft = ""
        state.conversation.messages.removeAll()
        #expect(state.scultaDraft(editing: item) == nil)
        let old = try JSONDecoder().decode(Receipt.self, from: Data(#"{"promptTokens":1,"completionTokens":2}"#.utf8))
        #expect(old.completionTokens == 2 && old.sculta == nil)
    }

    @Test func rejectIncomplete() {
        var item = Self.message(Self.base)
        for state in [MessageSnapshot.State.stopped, .failed, .streaming] {
            item.state = state
            #expect(ScultaArtifact(item) == nil)
        }
        item.state = .complete
        for reason in ["length", "error", nil] {
            item.receipt?.finishReason = reason
            #expect(ScultaArtifact(item) == nil)
        }
        #expect(ScultaArtifact(Self.message("invalid")) == nil)
    }

    @Test func fractionalOrbit() {
        var continuous = ScultaCamera()
        var single = continuous
        for _ in 0..<120 {
            let previous = continuous
            continuous.orbit(dx: 0.125, dy: -0.0625)
            #expect(continuous.yaw > previous.yaw)
            #expect(continuous.pitch < previous.pitch)
        }
        single.orbit(dx: 15, dy: -7.5)
        #expect(abs(continuous.yaw - single.yaw) < 0.00001)
        #expect(abs(continuous.pitch - single.pitch) < 0.00001)
    }

    @Test func meshAndCamera() throws {
        let a = try ScultaScene.parse(Data(Self.base.utf8))
        let b = try ScultaScene.parse(Data(Self.changed.utf8))
        #expect(try ScultaScene.parse(Data(b.json.utf8)) == b)
        #expect(ScultaMesh(a).triangleCount == 108)
        #expect(ScultaMesh(b).triangleCount == 636)
        let common = ScultaFrame(a, comparing: b)
        #expect(common == ScultaFrame(b, comparing: a))
        #expect(common.center.z == 23)
        var orbit = ScultaCamera()
        orbit.orbit(dx: 30, dy: 4000)
        #expect(orbit.pitch == 1.54)
        orbit.magnify(40)
        #expect(orbit.zoom == 6)
        orbit.magnify(0.001)
        #expect(orbit.zoom == 0.25)
        let last = orbit
        orbit.orbit(dx: .infinity, dy: 0)
        #expect(orbit == last)
    }
}
