import Foundation

public struct CooperativeDecodeBounds: Sendable, Equatable {
    public var shareRatio: Double
    public var minMs: Double
    public var maxMs: Double
    public var backToBackLeadInWindowSeconds: Double
    public var leadInBudgetMs: Double

    public init(
        shareRatio: Double = 0.5,
        minMs: Double = 50,
        maxMs: Double = 400,
        backToBackLeadInWindowSeconds: Double = 1.0,
        leadInBudgetMs: Double = 100
    ) {
        self.shareRatio = min(1.0, max(0.05, shareRatio.isFinite ? shareRatio : 0.5))
        let safeMin = max(1.0, minMs.isFinite ? minMs : 50)
        let safeMax = max(safeMin, maxMs.isFinite ? maxMs : 400)
        self.minMs = safeMin
        self.maxMs = safeMax
        self.backToBackLeadInWindowSeconds = max(0.0, backToBackLeadInWindowSeconds.isFinite ? backToBackLeadInWindowSeconds : 1.0)
        self.leadInBudgetMs = max(0.0, leadInBudgetMs.isFinite ? leadInBudgetMs : 100)
    }
}

public struct CooperativePrefillPolicy: Sendable, Equatable {
    public var shortPromptThreshold: Int
    public var maxWaitAging: Duration
    public var yieldLengthRatio: Double
    public var maxYieldsPerRequest: Int
    public var decodeBounds: CooperativeDecodeBounds

    public var decodeShareRatio: Double { decodeBounds.shareRatio }
    public var decodeMinMs: Double { decodeBounds.minMs }
    public var decodeMaxMs: Double { decodeBounds.maxMs }
    public var backToBackLeadInWindowSeconds: Double { decodeBounds.backToBackLeadInWindowSeconds }
    public var leadInDecodeBudgetMs: Double { decodeBounds.leadInBudgetMs }

    public init(
        shortPromptThreshold: Int = 1024,
        maxWaitAging: Duration = .seconds(30),
        yieldLengthRatio: Double = 0.5,
        maxYieldsPerRequest: Int = 2,
        decodeBounds: CooperativeDecodeBounds = CooperativeDecodeBounds()
    ) {
        self.shortPromptThreshold = max(1, shortPromptThreshold)
        self.maxWaitAging = maxWaitAging > .zero ? maxWaitAging : .zero
        self.yieldLengthRatio = min(0.95, max(0.05, yieldLengthRatio.isFinite ? yieldLengthRatio : 0.5))
        self.maxYieldsPerRequest = max(0, maxYieldsPerRequest)
        self.decodeBounds = decodeBounds
    }

    public func decodeBudgetMs(forChunkDurationMs chunkMs: Double) -> Double {
        let raw = (chunkMs.isFinite ? max(0, chunkMs) : 0) * decodeShareRatio
        return min(decodeMaxMs, max(decodeMinMs, raw))
    }

    public func shouldYieldPrefill(
        activeRemainingTokens: Int,
        activeYieldCount: Int,
        waitingPromptTokens: Int
    ) -> Bool {
        guard activeRemainingTokens > 0, activeYieldCount < maxYieldsPerRequest else { return false }
        let threshold = Int(Double(activeRemainingTokens) * yieldLengthRatio)
        return waitingPromptTokens > 0 && waitingPromptTokens < threshold
    }

    public func rankWaitingPrefills(
        _ waiting: [ScheduledRequestSlot],
        currentTime: Double? = nil,
        arrivalTimes: [String: Double] = [:]
    ) -> [ScheduledRequestSlot] {
        waiting.sorted { lhs, rhs in
            let lhsAged = isStarvationAged(lhs, now: currentTime, arrivalTimes: arrivalTimes)
            let rhsAged = isStarvationAged(rhs, now: currentTime, arrivalTimes: arrivalTimes)
            if lhsAged != rhsAged { return lhsAged }
            let lhsShort = lhs.initialPromptTokens <= shortPromptThreshold
            let rhsShort = rhs.initialPromptTokens <= shortPromptThreshold
            if lhsShort != rhsShort { return lhsShort }
            if lhsShort && rhsShort && lhs.initialPromptTokens != rhs.initialPromptTokens {
                return lhs.initialPromptTokens < rhs.initialPromptTokens
            }
            if lhs.waitedDuration != rhs.waitedDuration { return lhs.waitedDuration > rhs.waitedDuration }
            return lhs.arrivalSequence < rhs.arrivalSequence
        }
    }

    private func isStarvationAged(
        _ slot: ScheduledRequestSlot,
        now: Double?,
        arrivalTimes: [String: Double]
    ) -> Bool {
        if slot.waitedDuration >= maxWaitAging { return true }
        guard let now, let arrivedAt = arrivalTimes[slot.id] else { return false }
        let agingSeconds = Double(maxWaitAging.components.seconds) + Double(maxWaitAging.components.attoseconds) / 1e18
        return (now - arrivedAt) >= agingSeconds
    }
}

public enum CooperativeFairnessDecision: Sendable, Equatable {
    case idle
    case fastPathSingle(id: String, isDecode: Bool, chunkTokens: Int)
    case decodeSlice(ids: [String], budgetMs: Double)
    case prefillChunk(id: String, tokens: Int)
    case yieldPrefillToSlot(id: String, nextShortId: String, parkedRemainingTokens: Int)
}
