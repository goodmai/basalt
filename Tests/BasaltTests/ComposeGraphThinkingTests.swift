import Foundation
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltServer

@Suite("Thinking policy for a direct Compose model step")
struct ComposeGraphThinkingTests {
    private struct Echo: AnswerTarget {
        func answer(_ request: GenerationRequest) async throws(BasaltError) -> AnswerReply {
            AnswerReply(text: request.enableThinking == false ? "direct" : "default", model: "nano", tokens: 1)
        }
    }

    private func preset() throws -> String {
        try #require(ComposeFile.bundled["24gb-nemotron-stack"])
    }

    @Test(arguments: [false, true])
    func roundTripAndDispatch(_ enabled: Bool) async throws {
        let yaml = try preset().replacingOccurrences(of: "enable_thinking: false", with: "enable_thinking: \(enabled)")
        let spec = try ComposeFile.parse(yaml, file: "stack.yaml")
        let lifted = try ComposeFile.parse(ComposeGraphLifter.liftYAML(spec), file: "lifted.yaml")
        var step = try #require(lifted.graphs["default"]?.steps.last)
        #expect(step.enableThinking == enabled)
        step.needs = []
        let graph = ComposeGraphSpec(steps: [step], output: step.id)
        let system = GraphRuntimeSystem(spec: graph, targets: ["nano": Echo()])
        let (_, chat) = try await PipelineAPITests.chat()
        let response = try await GraphRunner(chat: chat, system: system).run(
            GraphInput(text: "status"),
            origin: RequestOrigin(source: "test", endpoint: "/v1/graphs/default", stream: false),
            sessionId: nil
        )
        #expect(response.output?.text == (enabled ? "default" : "direct"))
    }

    @Test
    func generatorAndSearch() throws {
        let data = Data(#"{"id":"answer","type":"model","model":"nano","enable_thinking":false}"#.utf8)
        let draft = try JSONDecoder().decode(ComposeGraphStepDraft.self, from: data).asStepSpec()
        let search = try JSONDecoder().decode(ComposeSearchStepDTO.self, from: data).toSpec()
        #expect(draft.enableThinking == false)
        #expect(search.enableThinking == false)
        let graph = ComposeGraphSpec(steps: [draft], output: draft.id)
        var inherited = graph
        inherited.steps[0].enableThinking = nil
        #expect(ComposeGraphMutator.signature(of: graph) != ComposeGraphMutator.signature(of: inherited))
    }

    @Test
    func rejectsIgnoredAndInvalidPolicies() throws {
        let base = try preset()
        let invalid = base.replacingOccurrences(of: "enable_thinking: false", with: "enable_thinking: invalid")
        let other = base.replacingOccurrences(of: "type: decide", with: "type: decide\n        enable_thinking: false")
        let pipeline = base.replacingOccurrences(of: "prompt:", with: "task:")
        for yaml in [invalid, other, pipeline] {
            #expect(throws: ServeConfigError.self) {
                try ComposeFile.parse(yaml, file: "stack.yaml")
            }
        }
    }
}
