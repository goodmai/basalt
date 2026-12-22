import Testing
@testable import BasaltCore
@testable import BasaltServer

@Suite("Compose direct model output admission")
struct ComposeGraphResponseTests {
    private struct Reply: AnswerTarget {
        let text: String
        var isCloud = false

        func answer(_ request: GenerationRequest) async throws(BasaltError) -> AnswerReply {
            AnswerReply(text: text, model: "primary", tokens: 74, cost: 0.02)
        }
    }

    private func run(
        _ reply: Reply,
        kind: GraphOutputKind? = nil,
        onError: GraphOnError = .fail,
        budget: GraphBudgetSpec? = nil
    ) async throws -> GraphRunResponse {
        let (_, chat) = try await PipelineAPITests.chat { _ in "visible" }
        var primary = GraphStepSpec(id: "respond", type: .model)
        primary.model = "primary"
        primary.out = kind
        primary.onError = onError
        primary.retry = GraphRetrySpec(max: 1)
        var steps = [primary]
        if case .fallback(let id) = onError {
            var next = GraphStepSpec(id: id, type: .model)
            next.model = "chat"
            steps.append(next)
        }
        let spec = ComposeGraphSpec(budget: budget, steps: steps, output: primary.id)
        let system = GraphRuntimeSystem(spec: spec, targets: ["primary": reply, "chat": LocalAnswer(chat)])
        return try await GraphRunner(chat: chat, system: system).run(
            GraphInput(text: "status"),
            origin: RequestOrigin(source: "test", endpoint: "/v1/graphs/default", stream: false),
            sessionId: nil
        )
    }

    @Test(arguments: ["", "  \t\n", "\u{00a0}\u{2003}"])
    func rejectsInvisibleText(_ text: String) async throws {
        let response = try await run(Reply(text: text))
        let step = try #require(response.steps.first)
        #expect(step.status == .failed)
        #expect(step.error?.contains("empty text") == true)
        #expect(step.attempt == 1 && step.tokens == 74 && step.modelCalls == 1)
        #expect(step.model == "primary" && step.cost == 0.02)
        #expect(response.output == nil)
    }

    @Test
    func preservesVisibleText() async throws {
        let response = try await run(Reply(text: " 0\n"), kind: .text)
        #expect(response.steps.first?.status == .ok)
        #expect(response.output?.text == " 0\n")
    }

    @Test
    func retrySkipAndFallback() async throws {
        let retried = try await run(Reply(text: "", isCloud: true), kind: .text, onError: .skip)
        #expect(retried.steps.first?.attempt == 2)
        #expect(retried.steps.first?.status == .skipped)
        let fallback = try await run(Reply(text: "\n"), kind: .text, onError: .fallback("safe"))
        #expect(fallback.steps.map(\.status) == [.failed, .ok])
        #expect(fallback.output?.text == "visible")
    }

    @Test
    func chargesRejectedRepliesBeforeRetry() async throws {
        let candidate = Reply(text: "broken", isCloud: true)
        let response = try await run(candidate, kind: .json, budget: GraphBudgetSpec(maxTokens: 73))
        #expect(response.cancelled)
        #expect(response.error == "budget exceeded: max_tokens")
        #expect(response.steps.first?.tokens == 74)
        #expect(response.steps.first?.attempt == 1)
        #expect(response.steps.first?.status == .failed)
    }
}
