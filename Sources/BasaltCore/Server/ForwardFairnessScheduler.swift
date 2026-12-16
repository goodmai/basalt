import Foundation

public struct ForwardFairnessPolicy: Sendable, Equatable {
    public let prefillChunkTokens: Int
    public let maxConsecutivePrefillTicks: Int
    public let decodeBurstTicks: Int
    public let enableB1FastPath: Bool
    public var maxDecodeDebt: Duration
    public var maxPrefillStarvationWait: Duration

    public init(
        prefillChunkTokens: Int = 512,
        maxConsecutivePrefillTicks: Int = 1,
        decodeBurstTicks: Int = 4,
        enableB1FastPath: Bool = true
    ) {
        self.prefillChunkTokens = max(16, prefillChunkTokens)
        self.maxConsecutivePrefillTicks = max(1, maxConsecutivePrefillTicks)
        self.decodeBurstTicks = max(1, decodeBurstTicks)
        self.enableB1FastPath = enableB1FastPath
        self.maxDecodeDebt = .seconds(10)
        self.maxPrefillStarvationWait = .seconds(2)
    }

    public func withDebtBounds(
        maxDecodeDebt: Duration = .seconds(10),
        maxPrefillStarvationWait: Duration = .seconds(2)
    ) -> ForwardFairnessPolicy {
        var copy = self
        copy.maxDecodeDebt = maxDecodeDebt > .zero ? maxDecodeDebt : .zero
        copy.maxPrefillStarvationWait = maxPrefillStarvationWait > .zero ? maxPrefillStarvationWait : .zero
        return copy
    }
}

public enum ScheduledWorkPhase: Sendable, Equatable {
    case prefill(remainingTokens: Int)
    case decode(generatedTokens: Int)
    case finished
}

public struct ScheduledRequestSlot: Sendable, Equatable {
    public let id: String
    public var phase: ScheduledWorkPhase
    public var arrivalSequence: UInt64
    public var waitedTicks: Int
    public let initialPromptTokens: Int
    public var waitedDuration: Duration
    public var accumulatedPrefillDuration: Duration
    public var accumulatedDecodeDuration: Duration
    public var preemptionDebt: Int
    public var isInProtectedRecovery: Bool

    public var totalServiceDuration: Duration {
        accumulatedPrefillDuration + accumulatedDecodeDuration
    }

    public init(id: String, promptTokens: Int, arrivalSequence: UInt64) {
        let safePrompt = max(0, promptTokens)
        self.id = id
        self.phase = safePrompt > 0 ? .prefill(remainingTokens: safePrompt) : .decode(generatedTokens: 0)
        self.arrivalSequence = arrivalSequence
        self.waitedTicks = 0
        self.initialPromptTokens = safePrompt
        self.waitedDuration = .zero
        self.accumulatedPrefillDuration = .zero
        self.accumulatedDecodeDuration = .zero
        self.preemptionDebt = 0
        self.isInProtectedRecovery = false
    }
}

public enum ForwardFairnessDecision: Sendable, Equatable {
    case idle
    case fastPathSingle(id: String, isDecode: Bool, chunkTokens: Int)
    case decodeStep(ids: [String])
    case prefillChunk(id: String, tokens: Int)
}

public struct ForwardFairnessState: Sendable, Equatable {
    public let policy: ForwardFairnessPolicy
    public var slots: [String: ScheduledRequestSlot] = [:]
    public private(set) var nextSequence: UInt64 = 0
    public private(set) var consecutivePrefillTicks = 0
    public private(set) var consecutiveDecodeTicks = 0
    public private(set) var decodeTicksServed = 0
    public private(set) var prefillTicksServed = 0
    public private(set) var fastPathTicksServed = 0
    public var decodeDebt: Duration = .zero
    public var totalPrefillDuration: Duration = .zero
    public var totalDecodeDuration: Duration = .zero

    public init(policy: ForwardFairnessPolicy = ForwardFairnessPolicy()) {
        self.policy = policy
    }

    public mutating func enqueue(id: String, promptTokens: Int) {
        guard slots[id] == nil else { return }
        nextSequence &+= 1
        slots[id] = ScheduledRequestSlot(id: id, promptTokens: max(0, promptTokens), arrivalSequence: nextSequence)
    }

    public mutating func markFinished(id: String) {
        guard var slot = slots[id] else { return }
        slot.phase = .finished
        slots[id] = slot
    }

    @discardableResult
    public mutating func cancel(id: String) -> Bool {
        guard let slot = slots[id] else { return false }
        if case .finished = slot.phase { return false }
        slots.removeValue(forKey: id)
        return true
    }

    public mutating func removeCompleted(id: String) {
        if case .finished = slots[id]?.phase {
            slots.removeValue(forKey: id)
        }
    }

    public mutating func nextDecision() -> ForwardFairnessDecision {
        let active = slots.values.filter {
            if case .finished = $0.phase { return false }
            return true
        }
        guard !active.isEmpty else { return .idle }
        if policy.enableB1FastPath, active.count == 1, let only = active.first {
            return advanceSingleFastPath(only)
        }
        let decoding = active.filter {
            if case .decode = $0.phase { return true }
            return false
        }.sorted { $0.arrivalSequence < $1.arrivalSequence }
        let prefilling = active.filter {
            if case .prefill = $0.phase { return true }
            return false
        }.sorted { lhs, rhs in
            if lhs.waitedDuration != rhs.waitedDuration { return lhs.waitedDuration > rhs.waitedDuration }
            if lhs.waitedTicks != rhs.waitedTicks { return lhs.waitedTicks > rhs.waitedTicks }
            return lhs.arrivalSequence < rhs.arrivalSequence
        }
        if shouldRunDecode(decoding: decoding, prefilling: prefilling) {
            return advanceDecodeBatch(decoding, waitingPrefills: prefilling)
        }
        if let target = prefilling.first {
            return advancePrefillChunk(target, waitingDecodes: decoding)
        }
        return advanceDecodeBatch(decoding, waitingPrefills: [])
    }

    private func shouldRunDecode(
        decoding: [ScheduledRequestSlot],
        prefilling: [ScheduledRequestSlot]
    ) -> Bool {
        guard !decoding.isEmpty else { return false }
        if prefilling.isEmpty { return true }
        if decodeDebt > .zero {
            let starved = prefilling.contains { $0.waitedDuration >= policy.maxPrefillStarvationWait }
            if !starved { return true }
            if consecutivePrefillTicks < policy.maxConsecutivePrefillTicks { return false }
        }
        return consecutivePrefillTicks >= policy.maxConsecutivePrefillTicks
            || consecutiveDecodeTicks < policy.decodeBurstTicks
    }

    private mutating func advanceSingleFastPath(_ slot: ScheduledRequestSlot) -> ForwardFairnessDecision {
        fastPathTicksServed += 1
        var updated = slot
        switch updated.phase {
        case .prefill(let remaining):
            let chunk = min(remaining, policy.prefillChunkTokens)
            let left = remaining - chunk
            updated.phase = left > 0 ? .prefill(remainingTokens: left) : .decode(generatedTokens: 0)
            slots[updated.id] = updated
            prefillTicksServed += 1
            return .fastPathSingle(id: updated.id, isDecode: false, chunkTokens: chunk)
        case .decode(let generated):
            updated.phase = .decode(generatedTokens: generated + 1)
            slots[updated.id] = updated
            decodeTicksServed += 1
            return .fastPathSingle(id: updated.id, isDecode: true, chunkTokens: 1)
        case .finished:
            return .idle
        }
    }

    private mutating func advanceDecodeBatch(
        _ decoding: [ScheduledRequestSlot],
        waitingPrefills: [ScheduledRequestSlot]
    ) -> ForwardFairnessDecision {
        consecutivePrefillTicks = 0
        consecutiveDecodeTicks += 1
        decodeTicksServed += 1
        let ids = decoding.map(\.id)
        for slot in decoding {
            var updated = slot
            if case .decode(let generated) = updated.phase {
                updated.phase = .decode(generatedTokens: generated + 1)
            }
            updated.waitedTicks = 0
            updated.waitedDuration = .zero
            slots[updated.id] = updated
        }
        for slot in waitingPrefills {
            var updated = slot
            updated.waitedTicks += 1
            slots[updated.id] = updated
        }
        return .decodeStep(ids: ids)
    }

    private mutating func advancePrefillChunk(
        _ slot: ScheduledRequestSlot,
        waitingDecodes: [ScheduledRequestSlot]
    ) -> ForwardFairnessDecision {
        consecutiveDecodeTicks = 0
        consecutivePrefillTicks += 1
        prefillTicksServed += 1
        var updated = slot
        let chunk: Int
        if case .prefill(let remaining) = updated.phase {
            chunk = min(remaining, policy.prefillChunkTokens)
            let left = remaining - chunk
            updated.phase = left > 0 ? .prefill(remainingTokens: left) : .decode(generatedTokens: 0)
        } else {
            chunk = 0
        }
        updated.waitedTicks = 0
        updated.waitedDuration = .zero
        slots[updated.id] = updated
        for decodeSlot in waitingDecodes {
            var waiting = decodeSlot
            waiting.waitedTicks += 1
            slots[waiting.id] = waiting
        }
        return .prefillChunk(id: updated.id, tokens: chunk)
    }
}

public actor ForwardFairnessCoordinator {
    var state: ForwardFairnessState

    public init(policy: ForwardFairnessPolicy = ForwardFairnessPolicy()) {
        self.state = ForwardFairnessState(policy: policy)
    }

    public func enqueue(id: String, promptTokens: Int) {
        state.enqueue(id: id, promptTokens: promptTokens)
    }

    public func markFinished(id: String) {
        state.markFinished(id: id)
    }

    @discardableResult
    public func cancel(id: String) -> Bool {
        state.cancel(id: id)
    }

    public func removeCompleted(id: String) {
        state.removeCompleted(id: id)
    }

    public func nextDecision() -> ForwardFairnessDecision {
        state.nextDecision()
    }

    public var snapshot: ForwardFairnessState { state }
}
