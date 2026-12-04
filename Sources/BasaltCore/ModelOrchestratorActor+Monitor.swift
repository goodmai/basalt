import Foundation

extension ModelOrchestratorActor {
    static func applyingReasoningMonitor(
        _ response: GenerationResponse, prompt: String, policy: ReasoningMonitorPolicy
    ) -> GenerationResponse {
        guard policy.enabled else { return response }
        let verdict = RuleBasedReasoningMonitor.evaluate(
            reasoning: response.reasoningText ?? "", prompt: prompt, policy: policy)
        return response.withReasoningMonitor(verdict)
    }

    static func processMonitoredChunk(
        _ chunk: StreamChunk,
        prompt: String,
        policy: ReasoningMonitorPolicy,
        reasoningText: inout String,
        verdict: inout ReasoningMonitorVerdict?,
        finalResult: inout GenerationResponse?
    ) -> StreamChunk? {
        guard policy.enabled else {
            if case .metadata(let metadata) = chunk { finalResult = metadata }
            return chunk
        }
        switch chunk {
        case .reasoning(let piece):
            reasoningText += piece
            return chunk
        case .text, .toolCall:
            let decision = verdict ?? RuleBasedReasoningMonitor.evaluate(reasoning: reasoningText, prompt: prompt, policy: policy)
            verdict = decision
            return decision.action == .block ? nil : chunk
        case .metadata(let metadata):
            let resolved = verdict ?? RuleBasedReasoningMonitor.evaluate(
                reasoning: metadata.reasoningText ?? reasoningText, prompt: prompt, policy: policy)
            let checked = metadata.withReasoningMonitor(resolved)
            finalResult = checked
            return .metadata(checked)
        }
    }
}
