import Foundation
import BasaltCore

public enum AletheiaPhase: String, Sendable, Codable, Equatable {
    case generate
    case revise
}

public enum AletheiaError: Error, Sendable, Equatable, CustomStringConvertible {
    case invalidConfig(String)
    case strategyFailed(stage: String, detail: String)

    public var description: String {
        switch self {
        case .invalidConfig(let detail):
            return "aletheia: invalid configuration (\(detail))"
        case .strategyFailed(let stage, let detail):
            return "aletheia: \(stage) failed (\(detail))"
        }
    }
}

public struct AletheiaProblem: Sendable, Codable, Equatable {
    public var id: String
    public var prompt: String
    public var expectedAnswer: String?
    public var metadata: [String: String]

    public init(
        id: String,
        prompt: String,
        expectedAnswer: String? = nil,
        metadata: [String: String] = [:]
    ) {
        self.id = id
        self.prompt = prompt
        self.expectedAnswer = expectedAnswer
        self.metadata = metadata
    }
}

public struct AletheiaAttempt: Sendable, Codable, Equatable {
    public var round: Int
    public var candidateSolution: String
    public var promptTokens: Int
    public var completionTokens: Int

    public var totalTokens: Int { max(0, promptTokens) + max(0, completionTokens) }

    public init(
        round: Int,
        candidateSolution: String,
        promptTokens: Int = 0,
        completionTokens: Int = 0
    ) {
        self.round = round
        self.candidateSolution = candidateSolution
        self.promptTokens = promptTokens
        self.completionTokens = completionTokens
    }
}

public struct AletheiaVerification: Sendable, Codable, Equatable {
    public var accepted: Bool
    public var score: Double
    public var feedback: String
    public var verifierTokens: Int

    public init(
        accepted: Bool,
        score: Double,
        feedback: String,
        verifierTokens: Int = 0
    ) {
        self.accepted = accepted
        self.score = score
        self.feedback = feedback
        self.verifierTokens = verifierTokens
    }
}

public struct AletheiaRoundRecord: Sendable, Codable, Equatable {
    public var round: Int
    public var phase: AletheiaPhase
    public var attempt: AletheiaAttempt
    public var verification: AletheiaVerification

    public init(
        round: Int,
        phase: AletheiaPhase,
        attempt: AletheiaAttempt,
        verification: AletheiaVerification
    ) {
        self.round = round
        self.phase = phase
        self.attempt = attempt
        self.verification = verification
    }
}

public struct AletheiaBudgetConfig: Sendable, Codable, Equatable {
    public var maxRounds: Int
    public var maxTotalTokens: Int?
    public var stopOnAcceptance: Bool

    public init(
        maxRounds: Int = 4,
        maxTotalTokens: Int? = nil,
        stopOnAcceptance: Bool = true
    ) {
        self.maxRounds = maxRounds
        self.maxTotalTokens = maxTotalTokens
        self.stopOnAcceptance = stopOnAcceptance
    }

    public func validated() throws(AletheiaError) -> AletheiaBudgetConfig {
        guard maxRounds >= 1 else {
            throw .invalidConfig("maxRounds must be >= 1, got \(maxRounds)")
        }
        if let limit = maxTotalTokens, limit < 1 {
            throw .invalidConfig("maxTotalTokens must be >= 1, got \(limit)")
        }
        return self
    }
}

public struct AletheiaGenerator: Sendable {
    public let run: @Sendable (AletheiaProblem) async throws -> AletheiaAttempt

    public init(_ run: @escaping @Sendable (AletheiaProblem) async throws -> AletheiaAttempt) {
        self.run = run
    }
}

public struct AletheiaVerifier: Sendable {
    public let verify: @Sendable (AletheiaProblem, AletheiaAttempt) async throws -> AletheiaVerification

    public init(_ verify: @escaping @Sendable (AletheiaProblem, AletheiaAttempt) async throws -> AletheiaVerification) {
        self.verify = verify
    }

    public static func finalAnswerScoring(tolerance: Double = 1e-6) -> AletheiaVerifier {
        AletheiaVerifier { problem, attempt in
            let verdict = MathFrontierScoring.scoreFinalAnswer(
                response: attempt.candidateSolution,
                expected: problem.expectedAnswer,
                tolerance: tolerance
            )
            let feedback = verdict.passed
                ? "Accepted via \(verdict.method)"
                : "Rejected via \(verdict.method) (extracted: \(verdict.extractedAnswer ?? "none"), expected: \(problem.expectedAnswer ?? "none"))"
            return AletheiaVerification(
                accepted: verdict.passed,
                score: verdict.score,
                feedback: feedback,
                verifierTokens: 0
            )
        }
    }
}

public struct AletheiaReviser: Sendable {
    public let revise: @Sendable (AletheiaProblem, AletheiaAttempt, AletheiaVerification, Int) async throws -> AletheiaAttempt

    public init(_ revise: @escaping @Sendable (AletheiaProblem, AletheiaAttempt, AletheiaVerification, Int) async throws -> AletheiaAttempt) {
        self.revise = revise
    }
}

public struct AletheiaBudgetMetrics: Sendable, Codable, Equatable {
    public var totalSteps: Int
    public var totalGeneratorTokens: Int
    public var totalVerifierTokens: Int
    public var totalTokens: Int
    public var budgetExhausted: Bool
    public var terminatedEarly: Bool

    public init(
        totalSteps: Int,
        totalGeneratorTokens: Int,
        totalVerifierTokens: Int,
        totalTokens: Int,
        budgetExhausted: Bool,
        terminatedEarly: Bool
    ) {
        self.totalSteps = totalSteps
        self.totalGeneratorTokens = totalGeneratorTokens
        self.totalVerifierTokens = totalVerifierTokens
        self.totalTokens = totalTokens
        self.budgetExhausted = budgetExhausted
        self.terminatedEarly = terminatedEarly
    }
}

public struct AletheiaTrace: Sendable, Codable, Equatable {
    public var problemID: String
    public var maxRounds: Int
    public var rounds: [AletheiaRoundRecord]
    public var acceptedAtRound: Int?
    public var finalSolution: String
    public var budget: AletheiaBudgetMetrics

    public var accepted: Bool { acceptedAtRound != nil }
    public var passAt1: Bool { rounds.first?.verification.accepted ?? false }
    public var aletheiaAtK: Bool { accepted }
    public var recoveryDelta: Double { (aletheiaAtK ? 1.0 : 0.0) - (passAt1 ? 1.0 : 0.0) }
    public var finalScore: Double { rounds.last?.verification.score ?? 0.0 }
    public var totalSteps: Int { budget.totalSteps }
    public var totalGeneratorTokens: Int { budget.totalGeneratorTokens }
    public var totalVerifierTokens: Int { budget.totalVerifierTokens }
    public var totalTokens: Int { budget.totalTokens }
    public var budgetExhausted: Bool { budget.budgetExhausted }
    public var terminatedEarly: Bool { budget.terminatedEarly }

    public init(
        problemID: String,
        maxRounds: Int,
        rounds: [AletheiaRoundRecord],
        acceptedAtRound: Int?,
        finalSolution: String,
        budget: AletheiaBudgetMetrics
    ) {
        self.problemID = problemID
        self.maxRounds = maxRounds
        self.rounds = rounds
        self.acceptedAtRound = acceptedAtRound
        self.finalSolution = finalSolution
        self.budget = budget
    }
}

public struct AletheiaBatchSummary: Sendable, Codable, Equatable {
    public var traces: [AletheiaTrace]
    public var passAt1Rate: Double
    public var aletheiaAtKRate: Double
    public var conditionalRecoveryRate: Double
    public var meanSteps: Double
    public var meanTotalTokens: Double

    public var problemCount: Int { traces.count }
    public var absoluteRecoveryGain: Double { aletheiaAtKRate - passAt1Rate }

    public init(
        traces: [AletheiaTrace],
        passAt1Rate: Double,
        aletheiaAtKRate: Double,
        conditionalRecoveryRate: Double,
        meanSteps: Double,
        meanTotalTokens: Double
    ) {
        self.traces = traces
        self.passAt1Rate = passAt1Rate
        self.aletheiaAtKRate = aletheiaAtKRate
        self.conditionalRecoveryRate = conditionalRecoveryRate
        self.meanSteps = meanSteps
        self.meanTotalTokens = meanTotalTokens
    }

    public static func summarize(traces: [AletheiaTrace]) -> AletheiaBatchSummary {
        guard !traces.isEmpty else {
            return AletheiaBatchSummary(
                traces: [],
                passAt1Rate: 0.0,
                aletheiaAtKRate: 0.0,
                conditionalRecoveryRate: 0.0,
                meanSteps: 0.0,
                meanTotalTokens: 0.0
            )
        }
        let n = Double(traces.count)
        let pass1Count = traces.filter(\.passAt1).count
        let aletheiaCount = traces.filter(\.aletheiaAtK).count
        let failedFirst = traces.filter { !$0.passAt1 }
        let recoveredCount = failedFirst.filter(\.aletheiaAtK).count
        let conditional = failedFirst.isEmpty ? 0.0 : Double(recoveredCount) / Double(failedFirst.count)
        let meanSteps = Double(traces.map(\.totalSteps).reduce(0, +)) / n
        let meanTokens = Double(traces.map(\.totalTokens).reduce(0, +)) / n
        return AletheiaBatchSummary(
            traces: traces,
            passAt1Rate: Double(pass1Count) / n,
            aletheiaAtKRate: Double(aletheiaCount) / n,
            conditionalRecoveryRate: conditional,
            meanSteps: meanSteps,
            meanTotalTokens: meanTokens
        )
    }
}

public enum AletheiaGenerateVerifyReviseEngine {
    private struct LoopState {
        var rounds: [AletheiaRoundRecord] = []
        var acceptedAtRound: Int?
        var genTokens: Int = 0
        var verTokens: Int = 0
        var budgetExhausted: Bool = false
        var terminatedEarly: Bool = false

        func trace(problemID: String, maxRounds: Int) -> AletheiaTrace {
            let metrics = AletheiaBudgetMetrics(
                totalSteps: rounds.count,
                totalGeneratorTokens: genTokens,
                totalVerifierTokens: verTokens,
                totalTokens: genTokens + verTokens,
                budgetExhausted: budgetExhausted,
                terminatedEarly: terminatedEarly
            )
            return AletheiaTrace(
                problemID: problemID,
                maxRounds: maxRounds,
                rounds: rounds,
                acceptedAtRound: acceptedAtRound,
                finalSolution: rounds.last?.attempt.candidateSolution ?? "",
                budget: metrics
            )
        }
    }

    public static func run(
        problem: AletheiaProblem,
        config: AletheiaBudgetConfig = AletheiaBudgetConfig(),
        generator: AletheiaGenerator,
        verifier: AletheiaVerifier,
        reviser: AletheiaReviser,
        onFinalize: (@Sendable (AletheiaTrace) async -> Void)? = nil
    ) async throws -> AletheiaTrace {
        let valid = try config.validated()
        var state = LoopState()
        do {
            for round in 1 ... valid.maxRounds {
                try Task.checkCancellation()
                let attempt = try await produceAttempt(
                    round: round,
                    problem: problem,
                    previous: state.rounds.last,
                    generator: generator,
                    reviser: reviser
                )
                state.genTokens += max(0, attempt.totalTokens)
                try Task.checkCancellation()
                let verification = try await invokeStage("verify") {
                    try await verifier.verify(problem, attempt)
                }
                state.verTokens += max(0, verification.verifierTokens)
                let phase: AletheiaPhase = round == 1 ? .generate : .revise
                state.rounds.append(AletheiaRoundRecord(
                    round: round, phase: phase, attempt: attempt, verification: verification
                ))
                if verification.accepted {
                    if state.acceptedAtRound == nil { state.acceptedAtRound = round }
                    if valid.stopOnAcceptance {
                        state.terminatedEarly = round < valid.maxRounds
                        break
                    }
                }
                if round < valid.maxRounds,
                   let tokenLimit = valid.maxTotalTokens,
                   (state.genTokens + state.verTokens) >= tokenLimit {
                    state.budgetExhausted = true
                    state.terminatedEarly = true
                    break
                }
            }
        } catch {
            if let onFinalize {
                let partial = state.trace(problemID: problem.id, maxRounds: valid.maxRounds)
                await withTaskCancellationShield { await onFinalize(partial) }
            }
            throw error
        }
        let finalTrace = state.trace(problemID: problem.id, maxRounds: valid.maxRounds)
        if let onFinalize {
            await withTaskCancellationShield { await onFinalize(finalTrace) }
        }
        return finalTrace
    }

    public static func runBatch(
        problems: [AletheiaProblem],
        config: AletheiaBudgetConfig = AletheiaBudgetConfig(),
        generator: AletheiaGenerator,
        verifier: AletheiaVerifier,
        reviser: AletheiaReviser
    ) async throws -> AletheiaBatchSummary {
        var traces: [AletheiaTrace] = []
        traces.reserveCapacity(problems.count)
        for problem in problems {
            try Task.checkCancellation()
            let trace = try await run(
                problem: problem,
                config: config,
                generator: generator,
                verifier: verifier,
                reviser: reviser
            )
            traces.append(trace)
        }
        return AletheiaBatchSummary.summarize(traces: traces)
    }

    private static func produceAttempt(
        round: Int,
        problem: AletheiaProblem,
        previous: AletheiaRoundRecord?,
        generator: AletheiaGenerator,
        reviser: AletheiaReviser
    ) async throws -> AletheiaAttempt {
        if round == 1 || previous == nil {
            return try await invokeStage("generate") {
                try await generator.run(problem)
            }
        }
        guard let prev = previous else {
            throw AletheiaError.invalidConfig("missing previous round record")
        }
        return try await invokeStage("revise") {
            try await reviser.revise(problem, prev.attempt, prev.verification, round)
        }
    }

    private static func invokeStage<T>(
        _ stage: String,
        body: () async throws -> T
    ) async throws -> T {
        do {
            return try await body()
        } catch is CancellationError {
            throw CancellationError()
        } catch let error as AletheiaError {
            throw error
        } catch {
            throw AletheiaError.strategyFailed(stage: stage, detail: error.localizedDescription)
        }
    }
}
