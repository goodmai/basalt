import Foundation

public actor AgenticCompactionCoordinator {
    public let config: CompactionConfig
    private var state = CompactionState()

    public init(config: CompactionConfig = .init()) {
        self.config = config
    }

    public var phase: CompactionPhase { state.phase }
    public var epoch: UInt64 { state.epoch }
    public var isTurnActive: Bool { state.isTurnActive }

    public func turnStarted() {
        state.turnStarted()
    }

    public func turnFinished() -> CompactionOutcome? {
        state.turnFinished()
    }

    public func reset() {
        state.reset()
    }

    public func plan(for messages: [ChatMessageInput]) -> CompactionPlan {
        CompactionCore.plan(messages: messages, config: config)
    }

    public func compactIfNeeded(
        messages: [ChatMessageInput],
        modelId: String,
        adapterSHA: String? = nil,
        runCompactionTurn: @Sendable (CompactionTurnRequest) async throws -> CompactionSummaryPayload?
    ) async throws -> CompactionOutcome? {
        let plan = CompactionCore.plan(messages: messages, config: config)
        guard plan.shouldCompact else { return nil }
        let callEpoch = state.beginCompaction()
        let request = CompactionCore.buildCompactionTurnRequest(messages: messages, plan: plan)
        var attempts = 0
        var validPayload: CompactionSummaryPayload?
        for attempt in 1...config.maxCompactionAttempts {
            attempts = attempt
            do {
                try Task.checkCancellation()
                if let candidate = try await runCompactionTurn(request), candidate.isValid {
                    validPayload = candidate
                    break
                }
            } catch is CancellationError {
                state.cancelIfEpoch(callEpoch)
                throw CancellationError()
            } catch {
                continue
            }
        }
        if Task.isCancelled {
            state.cancelIfEpoch(callEpoch)
            throw CancellationError()
        }
        let target = CompactionCacheTarget(modelId: modelId, adapterSHA: adapterSHA)
        let outcome = buildOutcome(
            messages: messages,
            plan: plan,
            payload: validPayload,
            attempts: max(1, attempts),
            target: target
        )
        return state.finishCompaction(epoch: callEpoch, outcome: outcome)
    }

    private func buildOutcome(
        messages: [ChatMessageInput],
        plan: CompactionPlan,
        payload: CompactionSummaryPayload?,
        attempts: Int,
        target: CompactionCacheTarget
    ) -> CompactionOutcome {
        if let payload, payload.isValid {
            return CompactionCore.applySummary(
                messages: messages,
                plan: plan,
                payload: payload,
                target: target,
                attempts: attempts
            )
        }
        return CompactionCore.applyFallbackTail(
            messages: messages,
            plan: plan,
            config: config,
            target: target,
            attempts: attempts
        )
    }
}
