import BasaltCore
import Foundation
import SwiftUI
import Testing
@testable import BasaltApp
@testable import BasaltAppCore

@Suite("Native Simple promotion and new chats", .serialized)
@MainActor
struct SimpleNativeTests {
    private let chosen = SimpleSelection(kind: .adapter, modelID: "org/base", id: "math", revision: "weights-v2")
    private let key = "test-account"

    private var state: SimpleSelectionState {
        .init(version: "v2", current: chosen, previous: nil, canRollback: true)
    }

    private var preview: SimpleSelectionPreview {
        .init(version: "v2", token: UUID().uuidString, current: chosen, proposed: nil, rollback: true)
    }

    private var scope: SimpleSelectionScope {
        .init(base: EngineEndpoint.loopback(port: 4000, token: nil).base, epoch: 1, account: key)
    }

    @Test("Rollback to no default needs explicit confirmation and a stale task cannot finish twice", arguments: [false, true])
    func rollback(confirm: Bool) {
        var flow = SimplePromotion()
        flow.receive(.ready(state), for: 0, scope: scope)
        flow.preview(nil)
        #expect(flow.phase == .working(.preview(nil, state)))
        flow.receive(.failed(.offline), for: 0, scope: nil)
        let ticket = preview
        flow.receive(.preview(ticket), for: 1, scope: scope)
        #expect(flow.phase == .preview(ticket))
        flow.finish(confirm: confirm)
        flow.finish(confirm: !confirm)
        #expect(flow.generation == 2 && flow.phase == .working(.finish(ticket, confirm: confirm)))
        let empty = SimpleSelectionState(version: "v3", current: nil, previous: nil, canRollback: false)
        let final: SimplePromotion.Phase = confirm ? .saved(empty) : .cancelled
        flow.receive(final, for: 2, scope: scope)
        flow.receive(.failed(.offline), for: 2, scope: nil)
        #expect(flow.phase == final)
    }

    @Test("Changing server while reviewing a proposal requires a fresh read")
    func staleScope() {
        var flow = SimplePromotion()
        flow.receive(.ready(state), for: 0, scope: scope)
        flow.preview(nil)
        let other = SimpleSelectionScope(base: scope.base, epoch: 2, account: key)
        flow.receive(.preview(preview), for: 1, scope: other)
        #expect(flow.phase == .failed(.changed))
        flow.finish(confirm: true)
        #expect(flow.generation == 1)
        flow.refresh()
        #expect(flow.generation == 2 && flow.phase == .working(.read))
    }

    @Test("Failure and cancellation keep the selected chat, draft and running stores")
    func noSwitch() async throws {
        let model = try AppViewRenderTests.model()
        model.newConversation(mode: .advanced)
        let id = try #require(model.selection)
        let old = try #require(model.chats[id])
        old.send(.draftChanged("stay"))
        let training = model.studioStores.fineTuning
        let labs = model.studioStores.labs
        model.startConversation(text: "next", mode: .simple)
        await model.simpleOpening.task?.value
        #expect(model.simpleOpening.failure == .offline)
        #expect(model.simpleOpening.draft?.text == "next")
        #expect(model.selection == id && model.chats.count == 1)
        #expect(old.state.draft == "stay")
        model.simpleOpening.begin(SimpleChatDraft()) { .checked(nil) } accept: { _ in
            Issue.record("Cancelled resolution replaced the chat")
        }
        let pending = model.simpleOpening.task
        model.simpleOpening.clear()
        await pending?.value
        let route = SimpleChatRoute(selection: chosen, version: state.version, account: key)
        model.createChat(SimpleChatDraft(), route: route)
        let newID = try #require(model.selection)
        let chat = try #require(model.chats[newID])
        #expect(newID != id && chat.state.conversation.model == chosen.modelID)
        #expect(chat.state.conversation.simpleRoute == route)
        #expect(model.chats[id] === old && old.state.draft == "stay")
        #expect(model.studioStores.fineTuning === training && model.studioStores.labs === labs)
    }

    @Test("Saved adapter is conversation-local, never encoded in the message body, and requires the same account")
    func persisted() async throws {
        let repo = ConversationRepository(modelContainer: try ConversationRepository.container(at: nil))
        var conversation = ConversationSnapshot(id: ConversationID(), model: chosen.modelID)
        let route = SimpleChatRoute(selection: chosen, version: state.version, account: key)
        conversation.simpleRoute = route
        conversation.messages = [MessageSnapshot(id: MessageID(), role: .user, parts: [.text("hello")])]
        try await repo.save(conversation)
        let loaded = try await repo.load(conversation.id)
        let request = ChatRequest(try #require(loaded))
        #expect(request.simpleRoute == route)
        let body = String(decoding: try request.chatBody(), as: UTF8.self)
        #expect(!body.contains(key) && !body.contains(chosen.revision) && !body.contains("simpleRoute"))
        let other = EngineEndpoint.loopback(port: 1, token: "different")
        var call = other.request("v1/chat/completions")
        route.apply(to: &call)
        #expect(call.value(forHTTPHeaderField: "X-Basalt-Adapter") == chosen.id)
        await #expect(throws: SimpleSelectionProblem.access.engineError) {
            try await route.check(other, session: .engine, attachments: false)
        }
    }

    @Test("Unsupported attachments keep the draft and never use the default pipeline")
    func attachments() throws {
        var conversation = ConversationSnapshot(id: ConversationID(), model: chosen.modelID)
        conversation.simpleRoute = SimpleChatRoute(selection: chosen, version: state.version, account: key)
        var chat = ChatState(conversation: conversation)
        chat.draft = "keep"
        chat.attachments = [try #require(ChatAttachment(name: "report.pdf", data: Data([1])))]
        let effects = ChatReducer.reduce(&chat, .send(message: MessageID(), reply: MessageID(), run: RunID()))
        #expect(effects.isEmpty && chat.draft == "keep" && chat.attachments.count == 1)
        #expect(chat.conversation.messages.isEmpty)
    }

    @Test("Compose uses the pipeline response and never falls through to plain chat on a failed graph")
    func compose() throws {
        var conversation = ConversationSnapshot(id: ConversationID(), model: chosen.modelID)
        conversation.messages = [
            MessageSnapshot(id: MessageID(), role: .assistant, parts: [.text("first")]),
            MessageSnapshot(id: MessageID(), role: .user, parts: [.text("next")])
        ]
        let data = try SimpleChatRoute.composeBody(ChatRequest(conversation))
        let fields = try JSONDecoder().decode([String: String].self, from: data)
        #expect(fields["text"] == "assistant: first\nuser: next" && fields["task"] == "next")
        var graph = GraphRunResponse(graph: "live", outputStep: "final", output: .init(text: "answer"), steps: [], ms: 1)
        let answer = try SimpleChatRoute.answer(JSONEncoder().encode(graph))
        #expect(answer == "answer")
        graph.cancelled = true
        #expect(throws: EngineError.malformed("compose")) { try SimpleChatRoute.answer(JSONEncoder().encode(graph)) }
    }

    @Test("Labs graduation only acknowledges an earned preset after a server confirmation")
    func labs() async throws {
        var state = LabsQuestState()
        for spec in LabsQuestCatalog.quests(in: .grandmastersForge) {
            try state.engine.lockHypothesis("Hypothesis for \(spec.id)", for: spec.id)
            try state.engine.recordRun(summary: spec.copy.defaultRunSummary, for: spec.id)
            try state.engine.recordTakeaway("Takeaway for \(spec.id)", for: spec.id)
        }
        let payload = try #require(state.engine.graduationPayload())
        #expect(SimplePromotionSource.labs(payload).preset == .compose(name: payload.presetID, source: nil))
        var stale = LabsQuestState()
        _ = LabsQuestReducer.reduce(&stale, .graduationSucceeded(payload))
        #expect(stale.mode == .labs && stale.graduatedPayload == nil)
        let store = Store(state, reduce: LabsQuestReducer.reduce, handle: LabsQuestReducer.localHandler())
        store.send(.requestGraduation)
        await store.settle()
        #expect(store.state.mode == .labs && store.state.graduatedPayload == nil)
        store.send(.graduationSucceeded(payload))
        #expect(store.state.mode == .simple && store.state.graduatedPayload == payload)
    }

    @Test("Closing the sheet ignores late completion without sending the confirmation again")
    func stopWaiting() {
        var flow = SimplePromotion()
        flow.receive(.ready(state), for: 0, scope: scope)
        flow.preview(nil)
        flow.receive(.preview(preview), for: 1, scope: scope)
        flow.finish(confirm: true)
        let issued = flow.generation
        flow.stopWaiting()
        flow.receive(.saved(state), for: issued, scope: scope)
        flow.finish(confirm: true)
        #expect(flow.generation == issued + 1 && flow.phase == .cancelled)
    }

    @Test("Narrow native promotion panel in four locales and color schemes", arguments: [
        TraitVariant.lightStandard, TraitVariant.darkStandard, Wave17StudioVisualTests.lightRussian, TraitVariant.darkRussian
    ])
    func render(_ variant: TraitVariant) async throws {
        var flow = SimplePromotion()
        let launch = HelperLaunch(executable: URL(fileURLWithPath: "/usr/bin/false"), arguments: [])
        let supervisor = EngineSupervisor(launch: launch, environment: .live, token: "")
        await supervisor.send(.adopted(port: 1))
        let ready = await supervisor.state
        do {
            _ = try await supervisor.promotionClient(for: ready)
            Issue.record("A keyless engine should show the access notice")
            return
        } catch {
            let problem = SimpleSelectionProblem(error)
            #expect(problem == .access)
            flow.receive(.failed(problem), for: 0, scope: nil)
        }
        try renderPanel(flow, name: "access", variant: variant)
        flow.refresh()
        flow.receive(.ready(state), for: 1, scope: scope)
        try renderPanel(flow, name: "ready", variant: variant)
        flow.preview(nil)
        flow.receive(.preview(preview), for: 2, scope: scope)
        try renderPanel(flow, name: "rollback", variant: variant)
        flow.finish(confirm: true)
        try renderPanel(flow, name: "waiting", variant: variant)
    }

    private func renderPanel(_ flow: SimplePromotion, name: String, variant: TraitVariant) throws {
        let spec = VisualSceneSpec(id: VisualSceneID("simple.panel.\(name)"), width: 380, height: 640, scale: 2)
        let bitmap = try OffscreenSceneRenderer.render(
            SimplePromotionPanel(source: .studio, flow: .constant(flow)), spec: spec, variant: variant
        )
        #expect(bitmap.width == 760 && bitmap.height == 1280)
        if let directory = Wave17StudioVisualTests.exportDirectory {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            let file = directory.appending(component: "simple_\(name)__\(variant.slug).png")
            try bitmap.png.write(to: file, options: .atomic)
        }
    }
}
