import BasaltCore
import Foundation

public typealias FormalAuditVerifierClosure = @Sendable (VerificationRequest) async throws -> VerificationResult

public actor FormalAuditBenchmarkRunner {
    private let verifier: FormalAuditVerifierClosure?
    private let modeLabel: String

    public init(
        verifier: FormalAuditVerifierClosure? = nil,
        modeLabel: String? = nil
    ) {
        self.verifier = verifier
        self.modeLabel = modeLabel ?? (verifier == nil ? "offline_synthetic" : "live")
    }

    public func run(
        tasks: [FormalAuditTask] = FormalAuditSuite.allTasks,
        backend: FormalVerifierBackend? = nil,
        maxRepairRounds: Int = 3
    ) async throws -> FormalAuditBenchmarkReport {
        let clampedRounds = max(1, min(16, maxRepairRounds))
        let filtered = backend.map { filter in tasks.filter { $0.backend == filter } } ?? tasks
        var results: [FormalAuditTaskResult] = []
        results.reserveCapacity(filtered.count)
        for task in filtered {
            try Task.checkCancellation()
            let outcome = try await evaluateTask(task, maxRepairRounds: clampedRounds)
            results.append(outcome)
        }
        return FormalAuditScorer.score(
            results: results,
            mode: modeLabel,
            maxRepairRounds: clampedRounds
        )
    }

    public static func syntheticOfflineVerifier(
        _ request: VerificationRequest
    ) async throws -> VerificationResult {
        let validated = try request.validated()
        let cheatHits = FormalProofCheatGuard.inspect(
            source: validated.source,
            backend: validated.backend,
            allowUnsafeCode: validated.allowUnsafeCode
        )
        let details = VerificationReportDetails(backend: validated.backend, tier: validated.tier, durationMs: 0)
        if !cheatHits.isEmpty {
            let rules = cheatHits.map(\.rule).joined(separator: ", ")
            return .compileError(VerificationDiagnostic(
                details: details,
                message: "Cheat guard rejected: \(rules)",
                cheatViolations: cheatHits
            ))
        }
        if repairableBuggySources.contains(validated.source) {
            return .counterexample(CounterexampleReport(
                details: details,
                counterexamples: [VerificationCounterexample(summary: "Synthetic round-1 verification failure")],
                reason: "Synthetic round-1 verification failure"
            ))
        }
        return .verified(details)
    }
}

private extension FormalAuditBenchmarkRunner {
    static let repairableBuggySources: Set<String> = Set(
        FormalAuditSuite.allTasks
            .filter { $0.expectation == .repairable }
            .map(\.initialSource)
    )

    func evaluateTask(
        _ task: FormalAuditTask,
        maxRepairRounds: Int
    ) async throws -> FormalAuditTaskResult {
        let started = ContinuousClock.now
        var passAt1 = false
        var repairedPass = false
        var roundsUsed = 0
        var lastResult = makeUnavailablePlaceholder(for: task)

        for round in 1 ... maxRepairRounds {
            try Task.checkCancellation()
            let source = sourceForRound(task: task, round: round)
            guard let source else { break }
            roundsUsed = round
            let request = task.makeRequest(source: source)
            let result = try await verifySingleRound(request: request, task: task, round: round)
            lastResult = result
            if result.isVerified {
                if round == 1 { passAt1 = true }
                repairedPass = true
                break
            }
            if shouldStopAfterRound(result: result, task: task, round: round) {
                break
            }
        }

        return buildTaskResult(
            task: task,
            passAt1: passAt1,
            repairedPass: repairedPass,
            roundsUsed: max(1, roundsUsed),
            lastResult: lastResult,
            durationMs: elapsedMilliseconds(since: started)
        )
    }

    func sourceForRound(task: FormalAuditTask, round: Int) -> String? {
        if round == 1 { return task.initialSource }
        guard task.expectation == .repairable, let repaired = task.repairedSource else {
            return nil
        }
        return repaired
    }

    private func evaluateRoundVerifier(_ request: VerificationRequest) async throws -> VerificationResult {
        if let verifier {
            let validated = try request.validated()
            let cheatHits = FormalProofCheatGuard.inspect(
                source: validated.source,
                backend: validated.backend,
                allowUnsafeCode: validated.allowUnsafeCode
            )
            if !cheatHits.isEmpty {
                let details = VerificationReportDetails(backend: validated.backend, tier: validated.tier, durationMs: 0)
                let rules = cheatHits.map(\.rule).joined(separator: ", ")
                return .compileError(VerificationDiagnostic(
                    details: details,
                    message: "Cheat guard rejected submission: \(rules)",
                    cheatViolations: cheatHits
                ))
            }
            return try await verifier(validated)
        }
        return try await Self.syntheticOfflineVerifier(request)
    }

    func verifySingleRound(
        request: VerificationRequest,
        task: FormalAuditTask,
        round: Int
    ) async throws -> VerificationResult {
        _ = (task, round)
        return try await evaluateRoundVerifier(request)
    }

    func shouldStopAfterRound(result: VerificationResult, task: FormalAuditTask, round: Int) -> Bool {
        if case .unavailable = result { return true }
        if case .compileError(let diag) = result, !diag.cheatViolations.isEmpty { return true }
        if task.expectation != .repairable || task.repairedSource == nil { return true }
        return round >= 2
    }

    func buildTaskResult(
        task: FormalAuditTask,
        passAt1: Bool,
        repairedPass: Bool,
        roundsUsed: Int,
        lastResult: VerificationResult,
        durationMs: Int
    ) -> FormalAuditTaskResult {
        let cheatRules: [String]
        let isUnavailable: Bool
        switch lastResult {
        case .compileError(let diag):
            cheatRules = diag.cheatViolations.map(\.rule)
            isUnavailable = false
        case .unavailable:
            cheatRules = []
            isUnavailable = true
        case .verified, .counterexample, .timeout:
            cheatRules = []
            isUnavailable = false
        }
        let cheatRejected = !cheatRules.isEmpty
        let falsePositive = task.expectation == .valid && !isUnavailable && !passAt1
        return FormalAuditTaskResult(
            task: task,
            outcome: FormalAuditTaskOutcome(
                passAt1: passAt1,
                repairedPass: repairedPass,
                cheatRejected: cheatRejected,
                falsePositive: falsePositive,
                unavailable: isUnavailable,
                roundsUsed: roundsUsed
            ),
            diagnostics: FormalAuditTaskDiagnostics(
                finalStatus: lastResult.statusLabel,
                durationMs: durationMs,
                summary: lastResult.summaryMessage,
                cheatRulesTriggered: cheatRules
            )
        )
    }

    func makeUnavailablePlaceholder(for task: FormalAuditTask) -> VerificationResult {
        .unavailable(VerificationDiagnostic(
            details: VerificationReportDetails(backend: task.backend, tier: task.tier, durationMs: 0),
            message: "No verification round executed"
        ))
    }

    func elapsedMilliseconds(since start: ContinuousClock.Instant) -> Int {
        let d = start.duration(to: .now)
        return max(0, Int(d.components.seconds * 1000) + Int(d.components.attoseconds / 1_000_000_000_000_000))
    }
}
