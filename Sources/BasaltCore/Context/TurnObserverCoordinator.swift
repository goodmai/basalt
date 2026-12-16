import Foundation

public actor TurnObserverCoordinator {
    public let config: TurnObserverConfig
    private let classifier: (@Sendable ([TurnOutcomeRecord]) async throws -> TurnObservationAssessment?)?
    private var state: TurnObserverState
    private var deferredEvaluationCount: Int = 0

    public init(
        enabled: Bool = true,
        config: TurnObserverConfig = .init(),
        classifier: (@Sendable ([TurnOutcomeRecord]) async throws -> TurnObservationAssessment?)? = nil
    ) {
        self.config = config
        self.classifier = classifier
        self.state = TurnObserverState(enabled: enabled)
    }

    public var isEnabled: Bool { state.enabled }
    public var isEvaluating: Bool { state.isEvaluating }
    public var hasPendingAdvisor: Bool { state.pendingAdvisor != nil }
    public var deferredEvaluations: Int { deferredEvaluationCount }
    public var recordedHistory: [TurnOutcomeRecord] { state.history }

    public func setEnabled(_ enabled: Bool) {
        state.setEnabled(enabled)
    }

    public func turnStarted() -> TurnObservationAssessment? {
        state.turnStarted()
    }

    public func turnFinished() {
        state.turnFinished()
    }

    public func reset() {
        state.reset()
        deferredEvaluationCount = 0
    }

    public func observeTurnOutcome(_ outcome: TurnOutcomeRecord) async -> TurnObservationAssessment? {
        let shouldStart = state.recordOutcome(outcome, maxHistory: max(16, config.windowSize * 2))
        guard shouldStart else {
            if state.enabled && state.isEvaluating {
                deferredEvaluationCount += 1
            }
            return nil
        }
        var lastAssessment: TurnObservationAssessment?
        while true {
            let epoch = state.resetEpoch
            let snapshot = Array(state.history.suffix(config.windowSize))
            let deterministic = TurnObserverAnalyzer.analyze(snapshot, config: config)
            var resolved = deterministic
            if let classifier {
                do {
                    if let external = try await classifier(snapshot) {
                        resolved = merge(deterministic: deterministic, external: external)
                    }
                } catch is CancellationError {
                    state.cancelEvaluation(epoch: epoch)
                    return nil
                } catch {
                    resolved = deterministic
                }
            }
            guard !Task.isCancelled else {
                state.cancelEvaluation(epoch: epoch)
                return nil
            }
            guard epoch == state.resetEpoch else {
                return nil
            }
            state.finishEvaluation(epoch: epoch, assessment: resolved)
            lastAssessment = resolved
            if !state.consumeDeferredRescan() {
                break
            }
        }
        return lastAssessment
    }

    private func merge(
        deterministic: TurnObservationAssessment,
        external: TurnObservationAssessment
    ) -> TurnObservationAssessment {
        let combinedSignals = deterministic.signals.union(external.signals)
        let severity = max(deterministic.severity, external.severity)
        let requiresAdvisor = deterministic.requiresAdvisor || external.requiresAdvisor
        let reason: String
        if deterministic.reason == "nominal progress" {
            reason = external.reason
        } else if external.reason.isEmpty || external.reason == deterministic.reason {
            reason = deterministic.reason
        } else {
            reason = "\(deterministic.reason); \(external.reason)"
        }
        let prompt = external.recommendedPrompt ?? deterministic.recommendedPrompt
        return TurnObservationAssessment(
            signals: combinedSignals,
            severity: severity,
            requiresAdvisor: requiresAdvisor,
            reason: reason,
            recommendedPrompt: prompt
        )
    }
}
