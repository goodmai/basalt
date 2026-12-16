import Foundation

extension ForwardFairnessState {
    public mutating func recordObservedDuration(id: String, isDecode: Bool, elapsed: Duration) {
        let clamped = elapsed > .zero ? elapsed : .zero
        if isDecode {
            totalDecodeDuration += clamped
            decodeDebt = decodeDebt > clamped ? (decodeDebt - clamped) : .zero
        } else {
            totalPrefillDuration += clamped
            let sum = decodeDebt + clamped
            decodeDebt = sum > policy.maxDecodeDebt ? policy.maxDecodeDebt : sum
        }
        applyElapsed(clamped, toTargetID: id, isDecode: isDecode)
    }

    public mutating func recordObservedStep(decision: ForwardFairnessDecision, elapsed: Duration) {
        switch decision {
        case .idle:
            break
        case .fastPathSingle(let id, let isDecode, _):
            recordObservedDuration(id: id, isDecode: isDecode, elapsed: elapsed)
        case .decodeStep(let ids):
            let clamped = elapsed > .zero ? elapsed : .zero
            totalDecodeDuration += clamped
            decodeDebt = decodeDebt > clamped ? (decodeDebt - clamped) : .zero
            for id in ids {
                applyElapsed(clamped, toTargetID: id, isDecode: true, creditDebt: false)
            }
            addWaitingDuration(clamped, excluding: Set(ids))
        case .prefillChunk(let id, _):
            recordObservedDuration(id: id, isDecode: false, elapsed: elapsed)
        }
    }

    public mutating func markPreempted(id: String) {
        guard var slot = slots[id] else { return }
        slot.preemptionDebt += 1
        slot.isInProtectedRecovery = true
        slots[id] = slot
    }

    public mutating func clearProtectedRecovery(id: String) {
        guard var slot = slots[id] else { return }
        slot.isInProtectedRecovery = false
        slots[id] = slot
    }

    public func victimCandidates(
        exclusiveBytesByID: [String: Int64] = [:],
        outputBlockedIDs: Set<String> = [],
        replayedTokensByID: [String: Int] = [:]
    ) -> [PreemptionVictimCandidate] {
        slots.values.compactMap { slot -> PreemptionVictimCandidate? in
            if case .finished = slot.phase { return nil }
            let defaultTokens: Int
            switch slot.phase {
            case .prefill(let remaining):
                defaultTokens = max(0, slot.initialPromptTokens - remaining)
            case .decode:
                defaultTokens = slot.initialPromptTokens
            case .finished:
                defaultTokens = 0
            }
            return PreemptionVictimCandidate(
                id: slot.id,
                isOutputBlocked: outputBlockedIDs.contains(slot.id),
                preemptionDebt: slot.preemptionDebt,
                exclusiveBytes: exclusiveBytesByID[slot.id] ?? 0,
                replayedInputTokens: replayedTokensByID[slot.id] ?? defaultTokens,
                accumulatedService: slot.totalServiceDuration
            ).withProtectedRecovery(slot.isInProtectedRecovery)
        }
    }

    private mutating func applyElapsed(
        _ elapsed: Duration,
        toTargetID id: String,
        isDecode: Bool,
        creditDebt: Bool = true
    ) {
        if var slot = slots[id] {
            if isDecode {
                slot.accumulatedDecodeDuration += elapsed
            } else {
                slot.accumulatedPrefillDuration += elapsed
            }
            slot.waitedDuration = .zero
            slots[id] = slot
        }
        if creditDebt {
            addWaitingDuration(elapsed, excluding: [id])
        }
    }

    private mutating func addWaitingDuration(_ elapsed: Duration, excluding activeIDs: Set<String>) {
        guard elapsed > .zero else { return }
        for (id, var slot) in slots where !activeIDs.contains(id) {
            if case .finished = slot.phase { continue }
            slot.waitedDuration += elapsed
            slots[id] = slot
        }
    }
}

extension ForwardFairnessCoordinator {
    public func recordObservedDuration(id: String, isDecode: Bool, elapsed: Duration) {
        state.recordObservedDuration(id: id, isDecode: isDecode, elapsed: elapsed)
    }

    public func recordObservedStep(decision: ForwardFairnessDecision, elapsed: Duration) {
        state.recordObservedStep(decision: decision, elapsed: elapsed)
    }

    public func markPreempted(id: String) {
        state.markPreempted(id: id)
    }

    public func clearProtectedRecovery(id: String) {
        state.clearProtectedRecovery(id: id)
    }

    public func victimCandidates(
        exclusiveBytesByID: [String: Int64] = [:],
        outputBlockedIDs: Set<String> = [],
        replayedTokensByID: [String: Int] = [:]
    ) -> [PreemptionVictimCandidate] {
        state.victimCandidates(
            exclusiveBytesByID: exclusiveBytesByID,
            outputBlockedIDs: outputBlockedIDs,
            replayedTokensByID: replayedTokensByID
        )
    }
}
