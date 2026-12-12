import Foundation
import BasaltCore

public enum HFEJudgeMode: Sendable, Equatable {
    case none
    case local(model: String)
    case remote(url: URL, model: String, apiKey: String?)

    public var label: String {
        switch self {
        case .none: "none"
        case .local(let model): "local:\(model)"
        case .remote(let url, let model, _): "url:\(url.absoluteString)#\(model)"
        }
    }
}

public struct HFEJudgeClient: Sendable {
    public let mode: HFEJudgeMode
    public let endpoint: BenchmarkEndpoint?

    public init(mode: HFEJudgeMode, localEndpoint: BenchmarkEndpoint? = nil) {
        self.mode = mode
        switch mode {
        case .none:
            self.endpoint = nil
        case .local:
            self.endpoint = localEndpoint
        case .remote(let url, _, let apiKey):
            self.endpoint = BenchmarkEndpoint.live(baseURL: url, apiKey: apiKey)
        }
    }

    public init(mode: HFEJudgeMode, endpoint: BenchmarkEndpoint?) {
        self.mode = mode
        self.endpoint = endpoint
    }

    public func grade(
        item: HFEPromptItem,
        finalAnswer: String,
        reasoningTrace: String?,
        seed: UInt64
    ) async throws -> HFEGradeVerdict {
        let model: String
        switch mode {
        case .none:
            return HFEGradeVerdict(
                passed: false,
                finalAnswer: finalAnswer,
                reasoningTrace: reasoningTrace,
                gradeSource: "judge_unavailable"
            )
        case .local(let m): model = m
        case .remote(_, let m, _): model = m
        }
        guard let endpoint else {
            return HFEGradeVerdict(
                passed: false,
                finalAnswer: finalAnswer,
                reasoningTrace: reasoningTrace,
                gradeSource: "judge_unavailable"
            )
        }
        let rubricLine = item.rubric.map { "\nRubric: \($0)" } ?? ""
        let userContent = """
        Grade strictly whether the candidate's final user-facing answer matches the reference answer.
        Reply ONLY with JSON {"verdict":"correct"} or {"verdict":"incorrect"}.

        Question: \(item.prompt)
        Reference Answer: \(item.expectedAnswer)\(rubricLine)
        Candidate Final Answer: \(finalAnswer)
        """
        let payload: [String: Any] = [
            "model": model,
            "messages": [["role": "user", "content": userContent]],
            "max_tokens": 64,
            "temperature": 0.0,
            "seed": seed,
            "enable_thinking": false,
            "reasoning_effort": "none",
        ]
        let (json, _) = try await endpoint.postJSON("/v1/chat/completions", payload: payload)
        let rawReply = BenchmarkStats.extractChatContent(json)
        let parsed = Self.parseVerdict(rawReply)
        return HFEGradeVerdict(
            passed: parsed.passed,
            finalAnswer: finalAnswer,
            reasoningTrace: reasoningTrace,
            gradeSource: parsed.source
        )
    }

    public static func parseVerdict(_ rawReply: String) -> (passed: Bool, source: String) {
        let stripped = EditEditorTurn.stripThinkingBlocks(rawReply)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        if let open = stripped.firstIndex(of: "{"),
           let close = stripped.lastIndex(of: "}"),
           open < close {
            let slice = String(stripped[open ... close])
            if let obj = try? JSONSerialization.jsonObject(with: Data(slice.utf8)) as? [String: Any] {
                if let verdict = obj["verdict"] as? String {
                    let norm = verdict.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
                    if norm == "correct" || norm == "pass" || norm == "yes" {
                        return (true, "llm_judge:json")
                    }
                    if norm == "incorrect" || norm == "fail" || norm == "no" {
                        return (false, "llm_judge:json")
                    }
                }
                if let passed = obj["passed"] as? Bool {
                    return (passed, "llm_judge:json")
                }
            }
        }
        let firstToken = stripped
            .split(whereSeparator: \.isWhitespace)
            .first
            .map { $0.trimmingCharacters(in: CharacterSet(charactersIn: ".,:;\"'")).lowercased() }
        if firstToken == "correct" { return (true, "llm_judge:token") }
        if firstToken == "incorrect" { return (false, "llm_judge:token") }
        return (false, "llm_judge:parse_failed")
    }
}
