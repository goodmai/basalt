import Foundation

public struct CooperativeSchedulerBookkeeping: Sendable, Equatable {
    public var yieldCounts: [String: Int] = [:]
    public var arrivalTimestamps: [String: Double] = [:]
    public var activePrefillID: String?
    public var lastPrefillArrivalTimestamp: Double?
    public var pendingLeadInDecodeMs: Double = 0
    public var parkedPrefillTokens: [String: Int] = [:]

    public init() {}
}

extension ForwardFairnessState {
    public mutating func enqueueWithCooperativeMetadata(
        id: String,
        promptTokens: Int,
        at timestampSeconds: Double,
        cooperative: CooperativePrefillPolicy,
        bookkeeping: inout CooperativeSchedulerBookkeeping
    ) {
        enqueue(id: id, promptTokens: promptTokens)
        bookkeeping.arrivalTimestamps[id] = timestampSeconds
        if promptTokens > 0,
           let previous = bookkeeping.lastPrefillArrivalTimestamp,
           (timestampSeconds - previous) <= cooperative.backToBackLeadInWindowSeconds {
            bookkeeping.pendingLeadInDecodeMs = max(
                bookkeeping.pendingLeadInDecodeMs,
                cooperative.leadInDecodeBudgetMs
            )
        }
        if promptTokens > 0 {
            bookkeeping.lastPrefillArrivalTimestamp = timestampSeconds
        }
    }

    public mutating func nextCooperativeDecision(
        cooperative: CooperativePrefillPolicy,
        bookkeeping: inout CooperativeSchedulerBookkeeping,
        now: Double,
        lastChunkDurationMs: Double
    ) -> CooperativeFairnessDecision {
        let active = activeNonFinishedSlots()
        guard !active.isEmpty else {
            bookkeeping.activePrefillID = nil
            return .idle
        }
        if policy.enableB1FastPath, active.count == 1 {
            return mapFastPathDecision(nextDecision(), bookkeeping: &bookkeeping)
        }
        let decoding = active.filter {
            if case .decode = $0.phase { return true }
            return false
        }.sorted { $0.arrivalSequence < $1.arrivalSequence }
        let prefilling = cooperative.rankWaitingPrefills(
            active.filter {
                if case .prefill = $0.phase { return true }
                return false
            },
            currentTime: now,
            arrivalTimes: bookkeeping.arrivalTimestamps
        )
        if let yieldDecision = evaluateYieldPrefill(
            prefilling: prefilling,
            cooperative: cooperative,
            bookkeeping: &bookkeeping
        ) {
            return yieldDecision
        }
        if !decoding.isEmpty, shouldDispatchCooperativeDecode(
            decoding: decoding,
            prefilling: prefilling,
            bookkeeping: bookkeeping
        ) {
            let budget = resolvedDecodeBudget(
                lastChunkDurationMs: lastChunkDurationMs,
                cooperative: cooperative,
                bookkeeping: &bookkeeping
            )
            _ = nextDecision()
            bookkeeping.activePrefillID = nil
            return .decodeSlice(ids: decoding.map(\.id), budgetMs: budget)
        }
        if let target = prefilling.first {
            return dispatchCooperativePrefill(target: target, bookkeeping: &bookkeeping)
        }
        let budget = resolvedDecodeBudget(
            lastChunkDurationMs: lastChunkDurationMs,
            cooperative: cooperative,
            bookkeeping: &bookkeeping
        )
        _ = nextDecision()
        bookkeeping.activePrefillID = nil
        return .decodeSlice(ids: decoding.map(\.id), budgetMs: budget)
    }

    private func activeNonFinishedSlots() -> [ScheduledRequestSlot] {
        slots.values.filter {
            if case .finished = $0.phase { return false }
            return true
        }
    }
}

extension ForwardFairnessState {
    private func mapFastPathDecision(
        _ decision: ForwardFairnessDecision,
        bookkeeping: inout CooperativeSchedulerBookkeeping
    ) -> CooperativeFairnessDecision {
        switch decision {
        case .idle:
            bookkeeping.activePrefillID = nil
            return .idle
        case .fastPathSingle(let id, let isDecode, let chunkTokens):
            bookkeeping.activePrefillID = isDecode ? nil : id
            return .fastPathSingle(id: id, isDecode: isDecode, chunkTokens: chunkTokens)
        case .decodeStep(let ids):
            bookkeeping.activePrefillID = nil
            return .decodeSlice(ids: ids, budgetMs: 0)
        case .prefillChunk(let id, let tokens):
            bookkeeping.activePrefillID = id
            return .prefillChunk(id: id, tokens: tokens)
        }
    }

    private mutating func evaluateYieldPrefill(
        prefilling: [ScheduledRequestSlot],
        cooperative: CooperativePrefillPolicy,
        bookkeeping: inout CooperativeSchedulerBookkeeping
    ) -> CooperativeFairnessDecision? {
        guard let activeID = bookkeeping.activePrefillID,
              let activeSlot = slots[activeID],
              case .prefill(let remaining) = activeSlot.phase,
              let shortest = prefilling.first(where: { $0.id != activeID }) else {
            return nil
        }
        let yields = bookkeeping.yieldCounts[activeID, default: 0]
        guard cooperative.shouldYieldPrefill(
            activeRemainingTokens: remaining,
            activeYieldCount: yields,
            waitingPromptTokens: shortest.initialPromptTokens
        ) else {
            return nil
        }
        bookkeeping.yieldCounts[activeID] = yields + 1
        bookkeeping.parkedPrefillTokens[activeID] = remaining
        bookkeeping.activePrefillID = shortest.id
        return .yieldPrefillToSlot(
            id: activeID,
            nextShortId: shortest.id,
            parkedRemainingTokens: remaining
        )
    }

    private func shouldDispatchCooperativeDecode(
        decoding: [ScheduledRequestSlot],
        prefilling: [ScheduledRequestSlot],
        bookkeeping: CooperativeSchedulerBookkeeping
    ) -> Bool {
        if prefilling.isEmpty { return true }
        if bookkeeping.pendingLeadInDecodeMs > 0 { return true }
        return consecutivePrefillTicks >= policy.maxConsecutivePrefillTicks
            || consecutiveDecodeTicks < policy.decodeBurstTicks
    }

    private func resolvedDecodeBudget(
        lastChunkDurationMs: Double,
        cooperative: CooperativePrefillPolicy,
        bookkeeping: inout CooperativeSchedulerBookkeeping
    ) -> Double {
        if bookkeeping.pendingLeadInDecodeMs > 0 {
            let leadIn = bookkeeping.pendingLeadInDecodeMs
            bookkeeping.pendingLeadInDecodeMs = 0
            return leadIn
        }
        return cooperative.decodeBudgetMs(forChunkDurationMs: lastChunkDurationMs)
    }

    private mutating func dispatchCooperativePrefill(
        target: ScheduledRequestSlot,
        bookkeeping: inout CooperativeSchedulerBookkeeping
    ) -> CooperativeFairnessDecision {
        var updated = target
        let chunk: Int
        if case .prefill(let remaining) = updated.phase {
            chunk = min(remaining, policy.prefillChunkTokens)
            let left = remaining - chunk
            updated.phase = left > 0 ? .prefill(remainingTokens: left) : .decode(generatedTokens: 0)
            if left == 0 {
                bookkeeping.parkedPrefillTokens.removeValue(forKey: updated.id)
            }
        } else {
            chunk = 0
        }
        updated.waitedTicks = 0
        updated.waitedDuration = .zero
        slots[updated.id] = updated
        bookkeeping.activePrefillID = updated.id
        return .prefillChunk(id: updated.id, tokens: chunk)
    }
}
