import Foundation

public struct TerminalUsageSnapshot: Sendable, Equatable, Codable {
    public struct Details: Sendable, Equatable, Codable {
        public var reasoningTokens: Int?
        public var draftTokens: Int?
        public var acceptedDraftTokens: Int?
        public var promptMs: Double?
        public var predictedMs: Double?
        public var choicesCount: Int?

        public init(
            reasoningTokens: Int? = nil,
            draftTokens: Int? = nil,
            acceptedDraftTokens: Int? = nil,
            promptMs: Double? = nil,
            predictedMs: Double? = nil,
            choicesCount: Int? = nil
        ) {
            self.reasoningTokens = reasoningTokens
            self.draftTokens = draftTokens
            self.acceptedDraftTokens = acceptedDraftTokens
            self.promptMs = promptMs
            self.predictedMs = predictedMs
            self.choicesCount = choicesCount
        }
    }

    public var promptTokens: Int
    public var cachedTokens: Int
    public var uncachedPromptTokens: Int
    public var completionTokens: Int
    public var totalTokens: Int
    public var reasoningTokens: Int?
    public var draftTokens: Int?
    public var acceptedDraftTokens: Int?
    public var promptMs: Double?
    public var predictedMs: Double?
    public var choicesCount: Int?

    public init(
        promptTokens: Int,
        cachedTokens: Int = 0,
        uncachedPromptTokens: Int? = nil,
        completionTokens: Int,
        totalTokens: Int,
        details: Details = Details()
    ) {
        self.promptTokens = promptTokens
        self.cachedTokens = cachedTokens
        self.uncachedPromptTokens = uncachedPromptTokens ?? (promptTokens - cachedTokens)
        self.completionTokens = completionTokens
        self.totalTokens = totalTokens
        self.reasoningTokens = details.reasoningTokens
        self.draftTokens = details.draftTokens
        self.acceptedDraftTokens = details.acceptedDraftTokens
        self.promptMs = details.promptMs
        self.predictedMs = details.predictedMs
        self.choicesCount = details.choicesCount
    }

    public init(response: GenerationResponse) {
        let details = Details(
            reasoningTokens: response.reasoningTokens,
            draftTokens: response.draftTokens,
            acceptedDraftTokens: response.acceptedDraftTokens,
            promptMs: response.prefillSeconds.map { $0 * 1000.0 },
            predictedMs: response.generationTime * 1000.0
        )
        self.init(
            promptTokens: response.promptTokens,
            cachedTokens: response.cachedPromptTokens,
            uncachedPromptTokens: response.promptTokens - response.cachedPromptTokens,
            completionTokens: response.completionTokens,
            totalTokens: response.promptTokens + response.completionTokens,
            details: details
        )
    }
}

public enum TerminalTelemetryInvariant: Sendable {
    public static func violations(for snapshot: TerminalUsageSnapshot) -> [String] {
        var issues: [String] = []
        if snapshot.promptTokens < 0 { issues.append("prompt_tokens (\(snapshot.promptTokens)) must be >= 0") }
        if snapshot.cachedTokens < 0 { issues.append("cached_tokens (\(snapshot.cachedTokens)) must be >= 0") }
        if snapshot.uncachedPromptTokens < 0 { issues.append("prompt_n (\(snapshot.uncachedPromptTokens)) must be >= 0") }
        if snapshot.completionTokens < 0 { issues.append("completion_tokens (\(snapshot.completionTokens)) must be >= 0") }
        if snapshot.totalTokens < 0 { issues.append("total_tokens (\(snapshot.totalTokens)) must be >= 0") }
        if snapshot.totalTokens != snapshot.promptTokens + snapshot.completionTokens {
            issues.append("total_tokens (\(snapshot.totalTokens)) != prompt_tokens (\(snapshot.promptTokens)) + completion_tokens (\(snapshot.completionTokens))")
        }
        if snapshot.promptTokens != snapshot.cachedTokens + snapshot.uncachedPromptTokens {
            issues.append("prompt_tokens (\(snapshot.promptTokens)) != cached_tokens (\(snapshot.cachedTokens)) + prompt_n (\(snapshot.uncachedPromptTokens))")
        }
        if snapshot.cachedTokens > snapshot.promptTokens {
            issues.append("cached_tokens (\(snapshot.cachedTokens)) exceeds prompt_tokens (\(snapshot.promptTokens))")
        }
        if let reasoning = snapshot.reasoningTokens, reasoning < 0 {
            issues.append("reasoning_tokens (\(reasoning)) must be >= 0")
        }
        appendDraftViolations(snapshot, into: &issues)
        appendTimingAndChoicesViolations(snapshot, into: &issues)
        return issues
    }

    public static func validate(_ snapshot: TerminalUsageSnapshot) throws(BasaltError) {
        let issues = violations(for: snapshot)
        guard issues.isEmpty else {
            throw .invalidRequestStructure(details: "terminal telemetry invariant failed: \(issues.joined(separator: "; "))")
        }
    }

    public static func validate(response: GenerationResponse) throws(BasaltError) {
        try validate(TerminalUsageSnapshot(response: response))
    }

    public static func validateOpenAIChatJSON(_ data: Data) throws(BasaltError) {
        let object = try parseJSONObject(data, context: "chat completion")
        guard let usage = object["usage"] as? [String: Any] else {
            throw .invalidRequestStructure(details: "terminal telemetry: missing usage object")
        }
        try validate(snapshotFromOpenAIUsage(usage, choicesCount: nil))
    }

    public static func validateOpenAIResponsesJSON(_ data: Data) throws(BasaltError) {
        let object = try parseJSONObject(data, context: "responses")
        guard let usage = object["usage"] as? [String: Any] else {
            throw .invalidRequestStructure(details: "terminal telemetry: missing responses usage")
        }
        try validate(snapshotFromResponsesUsage(usage))
    }

    public static func validateAnthropicMessagesJSON(_ data: Data) throws(BasaltError) {
        let object = try parseJSONObject(data, context: "anthropic messages")
        guard let usage = object["usage"] as? [String: Any] else {
            throw .invalidRequestStructure(details: "terminal telemetry: missing anthropic usage")
        }
        try validate(snapshotFromAnthropicUsage(usage))
    }

    public static func validateOpenAISSE(frames: [String], expectUsage: Bool) throws(BasaltError) {
        var sawFinish = false
        var sawDone = false
        var sawError = false
        var usageFrames = 0
        for raw in frames {
            let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.contains("event: error") {
                sawError = true
                continue
            }
            for payload in extractSSEPayloads(from: raw) {
                if payload == "[DONE]" {
                    guard !sawDone else {
                        throw .invalidRequestStructure(details: "terminal telemetry: duplicate [DONE] frame")
                    }
                    sawDone = true
                    continue
                }
                let object = try parseJSONObject(Data(payload.utf8), context: "SSE chunk")
                try validateSSEFrame(object, sawFinish: &sawFinish, usageFrames: &usageFrames)
            }
        }
        if !sawError {
            guard sawDone else {
                throw .invalidRequestStructure(details: "terminal telemetry: stream ended without [DONE]")
            }
            if expectUsage, usageFrames != 1 {
                throw .invalidRequestStructure(details: "terminal telemetry: expected 1 usage frame, got \(usageFrames)")
            }
        }
    }
}

extension TerminalTelemetryInvariant {
    private static func validateSSEFrame(
        _ object: [String: Any],
        sawFinish: inout Bool,
        usageFrames: inout Int
    ) throws(BasaltError) {
        let choices = object["choices"] as? [[String: Any]] ?? []
        if let usage = object["usage"] as? [String: Any] {
            usageFrames += 1
            guard usageFrames == 1 else {
                throw .invalidRequestStructure(details: "terminal telemetry: duplicate usage frame")
            }
            try validate(snapshotFromOpenAIUsage(usage, choicesCount: choices.count))
        }
        for choice in choices {
            let delta = choice["delta"] as? [String: Any] ?? [:]
            let hasDelta = delta["content"] != nil || delta["tool_calls"] != nil || delta["reasoning"] != nil
            if sawFinish && hasDelta {
                throw .invalidRequestStructure(details: "terminal telemetry: delta emitted after finish_reason")
            }
            if let reason = choice["finish_reason"] as? String, !reason.isEmpty {
                sawFinish = true
            }
        }
    }

    private static func appendDraftViolations(_ snapshot: TerminalUsageSnapshot, into issues: inout [String]) {
        if let draft = snapshot.draftTokens, draft < 0 {
            issues.append("draft_n (\(draft)) must be >= 0")
        }
        if let accepted = snapshot.acceptedDraftTokens {
            if accepted < 0 {
                issues.append("draft_n_accepted (\(accepted)) must be >= 0")
            }
            if let draft = snapshot.draftTokens {
                if accepted > draft {
                    issues.append("draft_n_accepted (\(accepted)) exceeds draft_n (\(draft))")
                }
            } else if accepted > 0 {
                issues.append("draft_n_accepted (\(accepted)) present without draft_n")
            }
        }
    }

    private static func appendTimingAndChoicesViolations(_ snapshot: TerminalUsageSnapshot, into issues: inout [String]) {
        if let promptMs = snapshot.promptMs, (!promptMs.isFinite || promptMs < 0) {
            issues.append("prompt_ms (\(promptMs)) must be finite and >= 0")
        }
        if let predictedMs = snapshot.predictedMs, (!predictedMs.isFinite || predictedMs < 0) {
            issues.append("predicted_ms (\(predictedMs)) must be finite and >= 0")
        }
        if let choicesCount = snapshot.choicesCount, choicesCount != 0 {
            issues.append("terminal usage frame choices count (\(choicesCount)) must be 0")
        }
    }

    private static func snapshotFromOpenAIUsage(_ usage: [String: Any], choicesCount: Int?) throws(BasaltError) -> TerminalUsageSnapshot {
        guard let prompt = usage["prompt_tokens"] as? Int,
              let completion = usage["completion_tokens"] as? Int,
              let total = usage["total_tokens"] as? Int else {
            throw .invalidRequestStructure(details: "terminal telemetry: missing integer token counts in usage")
        }
        let promptDetails = usage["prompt_tokens_details"] as? [String: Any]
        let cached = promptDetails?["cached_tokens"] as? Int ?? 0
        let compDetails = usage["completion_tokens_details"] as? [String: Any]
        let reasoning = compDetails?["reasoning_tokens"] as? Int
        return TerminalUsageSnapshot(
            promptTokens: prompt,
            cachedTokens: cached,
            uncachedPromptTokens: prompt - cached,
            completionTokens: completion,
            totalTokens: total,
            details: .init(reasoningTokens: reasoning, choicesCount: choicesCount)
        )
    }

    private static func snapshotFromResponsesUsage(_ usage: [String: Any]) throws(BasaltError) -> TerminalUsageSnapshot {
        guard let input = usage["input_tokens"] as? Int,
              let output = usage["output_tokens"] as? Int,
              let total = usage["total_tokens"] as? Int else {
            throw .invalidRequestStructure(details: "terminal telemetry: missing integer token counts in responses usage")
        }
        let details = usage["input_tokens_details"] as? [String: Any]
        let cached = details?["cached_tokens"] as? Int ?? 0
        let outDetails = usage["output_tokens_details"] as? [String: Any]
        let reasoning = outDetails?["reasoning_tokens"] as? Int
        return TerminalUsageSnapshot(
            promptTokens: input,
            cachedTokens: cached,
            uncachedPromptTokens: input - cached,
            completionTokens: output,
            totalTokens: total,
            details: .init(reasoningTokens: reasoning)
        )
    }

    private static func snapshotFromAnthropicUsage(_ usage: [String: Any]) throws(BasaltError) -> TerminalUsageSnapshot {
        guard let uncached = usage["input_tokens"] as? Int,
              let output = usage["output_tokens"] as? Int else {
            throw .invalidRequestStructure(details: "terminal telemetry: missing integer token counts in anthropic usage")
        }
        let cached = usage["cache_read_input_tokens"] as? Int ?? 0
        let prompt = uncached + cached
        return TerminalUsageSnapshot(
            promptTokens: prompt,
            cachedTokens: cached,
            uncachedPromptTokens: uncached,
            completionTokens: output,
            totalTokens: prompt + output
        )
    }

    private static func parseJSONObject(_ data: Data, context: String) throws(BasaltError) -> [String: Any] {
        guard let obj = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] else {
            throw .invalidRequestStructure(details: "terminal telemetry: malformed JSON in \(context)")
        }
        return obj
    }

    private static func extractSSEPayloads(from raw: String) -> [String] {
        raw.components(separatedBy: "\n").compactMap { line in
            line.hasPrefix("data: ") ? String(line.dropFirst(6)) : nil
        }
    }
}

public struct StandardBenchmarkTiming: Sendable, Codable, Equatable {
    public let prefillTPS: Double
    public let decodeTPS: Double
    public let firstAnswerSeconds: Double
    public let reasoningTokens: Int
    public let decodeTokens: Int

    public init(
        prefillTPS: Double,
        decodeTPS: Double,
        firstAnswerSeconds: Double,
        reasoningTokens: Int,
        decodeTokens: Int
    ) {
        self.prefillTPS = prefillTPS
        self.decodeTPS = decodeTPS
        self.firstAnswerSeconds = firstAnswerSeconds
        self.reasoningTokens = reasoningTokens
        self.decodeTokens = decodeTokens
    }
}

extension TerminalTelemetryInvariant {
    public static func timingViolations(
        timing: StandardBenchmarkTiming,
        completionTokens: Int,
        prefillSeconds: Double
    ) -> [String] {
        var issues: [String] = []
        if !timing.firstAnswerSeconds.isFinite || timing.firstAnswerSeconds < prefillSeconds {
            issues.append("first_answer_s (\(timing.firstAnswerSeconds)) must be finite and >= prefill_s (\(prefillSeconds))")
        }
        if timing.decodeTokens < 0 || timing.decodeTokens > completionTokens {
            issues.append("decode_tokens (\(timing.decodeTokens)) must be in 0...\(completionTokens)")
        }
        if timing.reasoningTokens < 0 || timing.reasoningTokens > completionTokens {
            issues.append("reasoning_tokens (\(timing.reasoningTokens)) must be in 0...\(completionTokens)")
        }
        if timing.decodeTokens > 0 && (!timing.decodeTPS.isFinite || timing.decodeTPS <= 0) {
            issues.append("decode_tps (\(timing.decodeTPS)) must be positive when decode_tokens > 0")
        }
        return issues
    }
}
