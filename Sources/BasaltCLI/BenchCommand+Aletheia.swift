import ArgumentParser
import BasaltBench
import BasaltCore
import Foundation

enum AletheiaOutputFormat: String, Sendable, CaseIterable, ExpressibleByArgument {
    case json
    case table
}

struct AletheiaLoopSummary: Sendable, Codable, Equatable {
    public let problemID: String
    public let problemPrompt: String
    public let expectedAnswer: String?
    public let dryRun: Bool
    public let passAt1: Bool
    public let aletheiaAtK: Bool
    public let accepted: Bool
    public let acceptedAtRound: Int?
    public let recoveryDelta: Double
    public let totalSteps: Int
    public let totalTokens: Int
    public let finalSolution: String
    public let trace: AletheiaTrace
    public let batchSummary: AletheiaBatchSummary
}

extension BenchCommand {
    struct AletheiaBench: AsyncParsableCommand {
        static let configuration = CommandConfiguration(
            commandName: "aletheia",
            abstract: "Run the Aletheia Generate -> Verify -> Revise loop deterministically (--dry-run) or against a local OpenAI-compatible endpoint"
        )

        @Option(name: .customLong("problem"), help: "Problem prompt to solve and verify")
        var problem: String

        @Option(name: .customLong("expected-answer"), help: "Optional expected final answer for deterministic verification")
        var expectedAnswer: String?

        @Option(name: .customLong("initial-draft"), help: "Initial round-1 draft solution used in --dry-run mode")
        var initialDraft: String?

        @Option(name: .customLong("candidate-revisions"), help: "Repeatable candidate revision solutions for rounds 2+ in --dry-run mode")
        var candidateRevisions: [String] = []

        @Option(name: .customLong("max-rounds"), help: "Maximum Generate/Revise rounds in 1...32 (default: 4)")
        var maxRounds: Int = 4

        @Option(name: .customLong("format"), help: "Output format: json | table (default: table)")
        var format: AletheiaOutputFormat = .table

        @Flag(name: .customLong("dry-run"), help: "Run offline using --initial-draft and --candidate-revisions without calling --endpoint")
        var dryRun = false

        @Option(name: .customLong("endpoint"), help: "Local OpenAI-compatible base URL for live mode (default: http://127.0.0.1:8080)")
        var endpoint: String = "http://127.0.0.1:8080"

        @Option(name: .customLong("model"), help: "Model ID sent to /v1/chat/completions in live mode (default: default)")
        var model: String = "default"

        @Option(name: .customLong("max-tokens"), help: "Completion token limit per round in live mode (default: 512)")
        var maxTokens: Int = 512

        mutating func validate() throws {
            if problem.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                throw ValidationError("--problem must not be empty")
            }
            guard (1 ... 32).contains(maxRounds) else {
                throw ValidationError("--max-rounds must lie in 1...32, got \(maxRounds)")
            }
            guard maxTokens >= 16 else {
                throw ValidationError("--max-tokens must be >= 16, got \(maxTokens)")
            }
            if model.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                throw ValidationError("--model must not be empty")
            }
            if !dryRun {
                _ = try AletheiaCLIRunner.validatedURL(endpoint)
            }
        }

        func run() async throws {
            let summary = try await execute()
            print(try renderOutput(summary))
        }

        func execute(endpointOverride: BenchmarkEndpoint? = nil) async throws -> AletheiaLoopSummary {
            let trimmedExpected = expectedAnswer?.trimmingCharacters(in: .whitespacesAndNewlines)
            let effectiveExpected = (trimmedExpected?.isEmpty == false) ? trimmedExpected : nil
            let task = AletheiaProblem(id: "aletheia-cli-1", prompt: problem, expectedAnswer: effectiveExpected)
            let config = AletheiaBudgetConfig(maxRounds: maxRounds, stopOnAcceptance: true)
            let verifier = AletheiaCLIRunner.makeVerifier(expectedAnswer: effectiveExpected)
            let strategies = try makeStrategies(endpointOverride: endpointOverride)
            let trace = try await AletheiaGenerateVerifyReviseEngine.run(
                problem: task,
                config: config,
                generator: strategies.generator,
                verifier: verifier,
                reviser: strategies.reviser
            )
            let batch = AletheiaBatchSummary.summarize(traces: [trace])
            return AletheiaLoopSummary(
                problemID: task.id,
                problemPrompt: task.prompt,
                expectedAnswer: effectiveExpected,
                dryRun: dryRun,
                passAt1: trace.passAt1,
                aletheiaAtK: trace.aletheiaAtK,
                accepted: trace.accepted,
                acceptedAtRound: trace.acceptedAtRound,
                recoveryDelta: trace.recoveryDelta,
                totalSteps: trace.totalSteps,
                totalTokens: trace.totalTokens,
                finalSolution: trace.finalSolution,
                trace: trace,
                batchSummary: batch
            )
        }

        func renderOutput(_ summary: AletheiaLoopSummary) throws -> String {
            if format == .json {
                let encoder = JSONEncoder()
                encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
                return String(decoding: try encoder.encode(summary), as: UTF8.self)
            }
            return AletheiaCLIRunner.renderTable(summary)
        }

        private func makeStrategies(
            endpointOverride: BenchmarkEndpoint?
        ) throws -> (generator: AletheiaGenerator, reviser: AletheiaReviser) {
            if dryRun {
                return AletheiaCLIRunner.dryRunStrategies(
                    initialDraft: initialDraft,
                    revisions: candidateRevisions
                )
            }
            let liveEndpoint: BenchmarkEndpoint
            if let endpointOverride {
                liveEndpoint = endpointOverride
            } else {
                liveEndpoint = BenchmarkEndpoint.live(baseURL: try AletheiaCLIRunner.validatedURL(endpoint))
            }
            return AletheiaCLIRunner.liveStrategies(endpoint: liveEndpoint, model: model, maxTokens: maxTokens)
        }
    }
}

private enum AletheiaCLIRunner {
    private static let forbiddenDraftTokens: [String] = [
        "sorry", "admit", "todo", "unsolved", "incomplete", "placeholder",
    ]

    static func validatedURL(_ raw: String) throws -> URL {
        guard let url = URL(string: raw),
              let scheme = url.scheme?.lowercased(),
              scheme == "http" || scheme == "https",
              let host = url.host, !host.isEmpty else {
            throw ValidationError("invalid --endpoint '\(raw)': expected http(s) URL with host")
        }
        return url
    }

    static func makeVerifier(expectedAnswer: String?) -> AletheiaVerifier {
        if expectedAnswer != nil {
            return AletheiaVerifier.finalAnswerScoring()
        }
        return AletheiaVerifier { _, attempt in
            let text = attempt.candidateSolution.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !text.isEmpty else {
                return AletheiaVerification(accepted: false, score: 0.0, feedback: "Rejected: empty candidate")
            }
            if text.contains("theorem ") || text.contains("lemma ") || text.contains(":= by") {
                let verdict = MathFrontierScoring.scoreLean4Proof(text)
                let msg = verdict.passed ? "Accepted via \(verdict.method)" : "Rejected via \(verdict.method)"
                return AletheiaVerification(accepted: verdict.passed, score: verdict.score, feedback: msg)
            }
            let tokens = Set(text.lowercased().split { !($0.isLetter || $0.isNumber || $0 == "_") }.map(String.init))
            if let hit = forbiddenDraftTokens.first(where: { tokens.contains($0) }) {
                return AletheiaVerification(accepted: false, score: 0.0, feedback: "Rejected: contains incomplete token '\(hit)'")
            }
            return AletheiaVerification(accepted: true, score: 1.0, feedback: "Accepted: verified complete candidate")
        }
    }

    static func dryRunStrategies(
        initialDraft: String?,
        revisions: [String]
    ) -> (generator: AletheiaGenerator, reviser: AletheiaReviser) {
        let draft = initialDraft ?? "Initial unverified draft (incomplete)"
        let generator = AletheiaGenerator { problem in
            AletheiaAttempt(
                round: 1,
                candidateSolution: draft,
                promptTokens: max(1, problem.prompt.count / 4),
                completionTokens: max(1, draft.count / 4)
            )
        }
        let reviser = AletheiaReviser { problem, previous, _, round in
            let index = round - 2
            let candidate = index < revisions.count ? revisions[index] : (revisions.last ?? previous.candidateSolution)
            return AletheiaAttempt(
                round: round,
                candidateSolution: candidate,
                promptTokens: max(1, problem.prompt.count / 4),
                completionTokens: max(1, candidate.count / 4)
            )
        }
        return (generator, reviser)
    }

    static func liveStrategies(
        endpoint: BenchmarkEndpoint,
        model: String,
        maxTokens: Int
    ) -> (generator: AletheiaGenerator, reviser: AletheiaReviser) {
        let generator = AletheiaGenerator { problem in
            try await requestCompletion(endpoint: endpoint, model: model, maxTokens: maxTokens, prompt: problem.prompt, round: 1)
        }
        let reviser = AletheiaReviser { problem, previous, verification, round in
            let prompt = "Problem: \(problem.prompt)\nPrevious attempt:\n\(previous.candidateSolution)\nVerifier feedback: \(verification.feedback)\nProvide a corrected final solution."
            return try await requestCompletion(endpoint: endpoint, model: model, maxTokens: maxTokens, prompt: prompt, round: round)
        }
        return (generator, reviser)
    }

    private static func requestCompletion(
        endpoint: BenchmarkEndpoint,
        model: String,
        maxTokens: Int,
        prompt: String,
        round: Int
    ) async throws -> AletheiaAttempt {
        let payload: [String: Any] = [
            "model": model,
            "messages": [["role": "user", "content": prompt]],
            "max_tokens": maxTokens,
            "temperature": 0.0,
        ]
        let (json, _) = try await endpoint.postJSON("/v1/chat/completions", payload: payload)
        let text = extractChatContent(json)
        let usage = extractUsage(json)
        return AletheiaAttempt(round: round, candidateSolution: text, promptTokens: usage.prompt, completionTokens: usage.completion)
    }

    private static func extractChatContent(_ json: [String: Any]) -> String {
        guard let choices = json["choices"] as? [[String: Any]], let first = choices.first else { return "" }
        if let message = first["message"] as? [String: Any], let content = message["content"] as? String {
            return content
        }
        return (first["text"] as? String) ?? ""
    }

    private static func extractUsage(_ json: [String: Any]) -> (prompt: Int, completion: Int) {
        let usage = json["usage"] as? [String: Any]
        return ((usage?["prompt_tokens"] as? Int) ?? 0, (usage?["completion_tokens"] as? Int) ?? 0)
    }

    static func renderTable(_ summary: AletheiaLoopSummary) -> String {
        var lines = [
            "Aletheia Loop Summary (\(summary.dryRun ? "dry-run" : "live"))",
            "| Problem | Accepted | Pass@1 | Aletheia@k | Accepted Round | Recovery Delta | Steps | Tokens |",
            "|---|---|---|---|---|---|---|---|",
            "| \(summary.problemID) | \(summary.accepted) | \(summary.passAt1) | \(summary.aletheiaAtK) | \(summary.acceptedAtRound.map(String.init) ?? "-") | \(String(format: "%.2f", summary.recoveryDelta)) | \(summary.totalSteps) | \(summary.totalTokens) |",
            "",
            "| Round | Phase | Accepted | Score | Tokens | Feedback |",
            "|---|---|---|---|---|---|",
        ]
        for record in summary.trace.rounds {
            let feedback = record.verification.feedback.replacingOccurrences(of: "|", with: "/")
            lines.append("| \(record.round) | \(record.phase.rawValue) | \(record.verification.accepted) | \(String(format: "%.2f", record.verification.score)) | \(record.attempt.totalTokens) | \(feedback) |")
        }
        return lines.joined(separator: "\n")
    }
}
