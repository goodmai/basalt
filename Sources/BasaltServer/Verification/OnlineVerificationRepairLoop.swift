import BasaltCore
import Foundation

public enum VerificationRepairPhase: String, Sendable, Codable, Equatable {
    case verify
    case repair
}

public struct VerificationRepairConfig: Sendable, Codable, Equatable {
    public var maxRounds: Int
    public var stopOnVerified: Bool
    public var maxTotalSourceBytes: Int?

    public init(maxRounds: Int = 3, stopOnVerified: Bool = true, maxTotalSourceBytes: Int? = nil) {
        self.maxRounds = maxRounds
        self.stopOnVerified = stopOnVerified
        self.maxTotalSourceBytes = maxTotalSourceBytes
    }

    public func validated() throws(FormalVerificationError) -> VerificationRepairConfig {
        guard (1 ... 16).contains(maxRounds) else {
            throw .invalidRequest("maxRounds must be in 1...16")
        }
        if let cap = maxTotalSourceBytes, cap < 1 {
            throw .invalidRequest("maxTotalSourceBytes must be >= 1")
        }
        return self
    }
}

public struct VerificationRepairRound: Sendable, Codable, Equatable {
    public let round: Int
    public let phase: VerificationRepairPhase
    public let source: String
    public let result: VerificationResult
}

public struct VerificationRepairTrace: Sendable, Codable, Equatable {
    public let backend: FormalVerifierBackend
    public let tier: FormalVerificationTier
    public let rounds: [VerificationRepairRound]
    public let verifiedAtRound: Int?
    public let finalSource: String
    public let finalResult: VerificationResult
    public let terminatedEarly: Bool
    public let budgetExhausted: Bool

    public var verified: Bool { verifiedAtRound != nil }
    public var passAt1: Bool { rounds.first?.result.isVerified ?? false }
    public var totalSteps: Int { rounds.count }
}

public struct VerificationSourceReviser: Sendable {
    public let revise: @Sendable (_ round: Int, _ previousSource: String, _ previousResult: VerificationResult) async throws -> String
    public init(_ revise: @escaping @Sendable (_ round: Int, _ previousSource: String, _ previousResult: VerificationResult) async throws -> String) {
        self.revise = revise
    }
}

public enum OnlineVerificationRepairLoop {
    public static func run(
        initialRequest: VerificationRequest,
        config: VerificationRepairConfig = VerificationRepairConfig(),
        verifier: SandboxedFormalVerifierActor,
        reviser: VerificationSourceReviser,
        onFinalize: (@Sendable (VerificationRepairTrace) async -> Void)? = nil
    ) async throws -> VerificationRepairTrace {
        let validConfig = try config.validated()
        var currentRequest = try initialRequest.validated()
        var rounds: [VerificationRepairRound] = []
        var verifiedAtRound: Int?
        var terminatedEarly = false
        var budgetExhausted = false
        var cumulativeBytes = 0
        for round in 1 ... validConfig.maxRounds {
            try Task.checkCancellation()
            if round > 1, let last = rounds.last {
                let nextSource = try await reviser.revise(round, currentRequest.source, last.result)
                currentRequest = VerificationRequest(
                    backend: currentRequest.backend,
                    tier: currentRequest.tier,
                    source: nextSource,
                    additionalFiles: currentRequest.additionalFiles,
                    options: currentRequest.options
                )
            }
            cumulativeBytes += currentRequest.source.utf8.count
            let result = try await verifier.verify(currentRequest)
            rounds.append(VerificationRepairRound(round: round, phase: round == 1 ? .verify : .repair, source: currentRequest.source, result: result))
            if result.isVerified {
                if verifiedAtRound == nil { verifiedAtRound = round }
                if validConfig.stopOnVerified { terminatedEarly = round < validConfig.maxRounds; break }
            }
            if case .unavailable = result { terminatedEarly = round < validConfig.maxRounds; break }
            if round < validConfig.maxRounds, let cap = validConfig.maxTotalSourceBytes, cumulativeBytes >= cap {
                budgetExhausted = true; terminatedEarly = true; break
            }
        }
        let fallback = VerificationResult.unavailable(VerificationDiagnostic(
            details: VerificationReportDetails(backend: initialRequest.backend, tier: initialRequest.tier, durationMs: 0),
            message: "No verification rounds executed"
        ))
        let trace = VerificationRepairTrace(
            backend: initialRequest.backend, tier: initialRequest.tier, rounds: rounds, verifiedAtRound: verifiedAtRound,
            finalSource: rounds.last?.source ?? initialRequest.source, finalResult: rounds.last?.result ?? fallback,
            terminatedEarly: terminatedEarly, budgetExhausted: budgetExhausted
        )
        if let onFinalize { await withTaskCancellationShield { await onFinalize(trace) } }
        return trace
    }
}
