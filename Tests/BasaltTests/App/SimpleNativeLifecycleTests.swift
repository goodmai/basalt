import BasaltCore
import Foundation
import Testing
@testable import BasaltApp
@testable import BasaltAppCore

@Suite("Native Simple selection lifecycle", .serialized)
@MainActor
struct SimpleNativeLifecycleTests {
    @Test("Stop and same-epoch failures invalidate pending selection without replacing the old chat",
          arguments: [EngineState.Phase.stopped, .backingOff(attempt: 1), .failed(log: [])])
    func lifecycle(_ phase: EngineState.Phase) async throws {
        let model = try AppViewRenderTests.model()
        model.newConversation(mode: .advanced)
        let previous = try #require(model.selection)
        var ready = EngineState()
        ready.phase = .ready(port: 4000)
        await model.engineChanged(ready)
        let opening = model.simpleOpening
        let connection = opening.connection
        let gate = AsyncStream.makeStream(of: Void.self)
        opening.begin(SimpleChatDraft(text: "next")) {
            for await _ in gate.stream { break }
            return .checked(nil)
        } accept: { _ in
            Issue.record("A late reply from an invalidated server replaced the chat")
        }
        let task = opening.task
        if phase == .stopped {
            await model.stop()
        } else {
            var broken = ready
            broken.phase = phase
            await model.engineChanged(broken)
            #expect(model.engine.epoch == ready.epoch)
        }
        gate.continuation.finish()
        await task?.value
        #expect(opening.connection != connection && opening.draft == nil && opening.task == nil)
        #expect(model.selection == previous && model.chats.count == 1)
    }

    @Test("Pinned calls ignore caches and reject cross-endpoint replies")
    func requestIdentity() throws {
        let selection = SimpleSelection(kind: .model, modelID: "org/base", id: "org/base", revision: "v1")
        let route = SimpleChatRoute(selection: selection, version: "v1", account: "fixture")
        let endpoint = EngineEndpoint.loopback(port: 4000, token: "fixture")
        var request = endpoint.request("v1/chat/completions", method: "POST")
        request.setValue("unrelated", forHTTPHeaderField: "X-Basalt-Adapter")
        route.apply(to: &request)
        #expect(request.cachePolicy == .reloadIgnoringLocalCacheData)
        #expect(request.value(forHTTPHeaderField: "Cache-Control") == "no-store")
        let field = request.value(forHTTPHeaderField: "X-Basalt-Adapter")
        #expect(field == nil)
        let fingerprint = HarnessRequestFingerprint(explicitAdapterHeader: field)
        #expect(HarnessRoute.resolve(fingerprint, table: .empty).adapterName == nil)
        let other = endpoint.base.appending(path: "v1/other")
        let response = try #require(HTTPURLResponse(url: other, statusCode: 200, httpVersion: nil, headerFields: nil))
        #expect(throws: SimpleSelectionProblem.access.engineError) { try route.verify(response, for: request) }
    }

    @Test("The Compose promotion control requires a compiled, valid graph and uses the existing model reference")
    func composeCandidate() throws {
        let model = try AppViewRenderTests.model()
        model.studioStores.syncMode(.advanced)
        let store = model.studioStores.composeBuilder
        store.send(.loadStarterTemplate)
        store.send(.updateNodeDetails(id: "primary_llm", label: "Answer", modelOrRef: "org/base"))
        var state = store.state
        let source = SimpleComposeControl(model: model, state: state, name: " live ", title: "Test").candidate
        #expect(source?.preset == .compose(name: "live", source: "org/base"))
        state.compiledYAML = ""
        #expect(SimpleComposeControl(model: model, state: state, name: "live", title: "Test").candidate == nil)
        store.send(.removeNode(id: "final_out"))
        #expect(SimpleComposeControl(model: model, state: store.state, name: "live", title: "Test").candidate == nil)
    }
}
