import Testing
import Foundation
import HTTPTypes
import HummingbirdTesting
import Hummingbird
@testable import BasaltCore

@Suite("OpenAI chat completion budgets (#1831)")
struct ChatCompletionBudgetTests {
    @Test("The enforced limit includes reasoning and leaves visible output in both wire formats", arguments: [false, true])
    func shortAnswer(stream: Bool) async throws {
        let base = GenerationSettingsAPITests()
        let (app, engine) = try await base.app(maxTokens: 64)
        let body = #"""
            {"messages":[{"role":"user","content":"Write a test"}],"enable_thinking":true,
             "max_completion_tokens":1024,"stream":\#(stream),"stream_options":{"include_usage":true}}
            """#
        try await base.post(app, "/v1/chat/completions", body) { response in
            #expect(response.status == .ok)
            let frames = stream ? base.dataFrames(response) : [try base.object(response)]
            let messages = frames.flatMap { $0["choices"] as? [[String: Any]] ?? [] }
            let content = messages.compactMap { choice in
                let message = choice[stream ? "delta" : "message"] as? [String: Any]
                return message?["content"] as? String
            }.joined()
            #expect(content == "Mock response")
            let usage = try #require(frames.compactMap { $0["usage"] as? [String: Any] }.last)
            let generated = try #require(usage["completion_tokens"] as? Int)
            #expect((1...64).contains(generated))
        }
        let request = try #require(await engine.lastRequest)
        #expect(request.maxTokens == 64 && request.answerTokenLimit == nil)
        #expect(request.requestDisablesThinking && request.effectiveThinkingBudget == nil)
    }

    @Test("Recompute the reasoning allowance after a context clamp", arguments: [
        (1, nil as Int?), (64, nil), (128, nil), (129, 1), (256, 64), (1024, 448), (65_536, 8192),
    ])
    func contextRoom(total: Int, expected: Int?) throws {
        let origin = RequestOrigin(source: RequestOrigin.openAIChat, endpoint: "/v1/chat/completions", stream: false)
        let request = GenerationRequest(prompt: "Hello", maxTokens: 65_536).withOrigin(origin)
        let capped = try request.validated().withMaxTokens(total)
        #expect(capped.clientTokenLimit == total && capped.answerTokenLimit == nil)
        #expect(capped.effectiveThinkingBudget == expected)
        #expect(capped.requestDisablesThinking == (expected == nil))
    }

    @Test("A default cap is applied at validation and explicit thinking budgets still validate")
    func validatedBudget() throws {
        let origin = RequestOrigin(source: RequestOrigin.openAIChat, endpoint: "/v1/chat/completions", stream: true)
        var request = GenerationRequest(prompt: "Hello").withOrigin(origin)
        let small = try request.validated(defaultMaxTokens: 64)
        #expect(small.requestDisablesThinking && small.effectiveThinkingBudget == nil)
        request.thinkingBudget = 8
        let full = try request.validated(defaultMaxTokens: 1024)
        #expect(full.effectiveThinkingBudget == 8 && full.maxTokens == 1024)
        request.thinkingBudget = -1
        #expect(throws: BasaltError.self) { try request.withMaxTokens(64).validated() }
    }
}
