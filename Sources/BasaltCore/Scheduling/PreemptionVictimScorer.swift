import Foundation

public struct PreemptionVictimCandidate: Sendable, Codable, Equatable {
    public let id: String
    public let isOutputBlocked: Bool
    public let preemptionDebt: Int
    public let exclusiveBytes: Int64
    public let replayedInputTokens: Int
    public let accumulatedService: Duration
    public var isInProtectedRecovery: Bool

    public init(
        id: String,
        isOutputBlocked: Bool = false,
        preemptionDebt: Int = 0,
        exclusiveBytes: Int64,
        replayedInputTokens: Int,
        accumulatedService: Duration
    ) {
        self.id = id
        self.isOutputBlocked = isOutputBlocked
        self.preemptionDebt = max(0, preemptionDebt)
        self.exclusiveBytes = max(0, exclusiveBytes)
        self.replayedInputTokens = max(0, replayedInputTokens)
        self.accumulatedService = accumulatedService > .zero ? accumulatedService : .zero
        self.isInProtectedRecovery = false
    }

    public func withProtectedRecovery(_ protected: Bool = true) -> PreemptionVictimCandidate {
        var copy = self
        copy.isInProtectedRecovery = protected
        return copy
    }

    public var exclusiveBytesPerReplayedToken: Double {
        guard exclusiveBytes > 0 else { return 0 }
        guard replayedInputTokens > 0 else { return Double(exclusiveBytes) }
        return Double(exclusiveBytes) / Double(replayedInputTokens)
    }

    enum CodingKeys: String, CodingKey {
        case id
        case isOutputBlocked = "is_output_blocked"
        case preemptionDebt = "preemption_debt"
        case exclusiveBytes = "exclusive_bytes"
        case replayedInputTokens = "replayed_input_tokens"
        case accumulatedService = "accumulated_service"
        case isInProtectedRecovery = "is_in_protected_recovery"
    }
}

public struct PreemptionPlan: Sendable, Codable, Equatable {
    public let targetReclaimBytes: Int64
    public let reclaimedBytes: Int64
    public let remainingShortfallBytes: Int64
    public let victims: [PreemptionVictimCandidate]

    enum CodingKeys: String, CodingKey {
        case targetReclaimBytes = "target_reclaim_bytes"
        case reclaimedBytes = "reclaimed_bytes"
        case remainingShortfallBytes = "remaining_shortfall_bytes"
        case victims
    }
}

public enum PreemptionVictimScorer {
    public static func rankVictims(_ candidates: [PreemptionVictimCandidate]) -> [PreemptionVictimCandidate] {
        candidates.sorted(by: comesBeforeAsVictim)
    }

    public static func selectVictims(
        from candidates: [PreemptionVictimCandidate],
        targetReclaimBytes: Int64,
        allowProtectedFallback: Bool = false
    ) -> PreemptionPlan {
        let target = max(0, targetReclaimBytes)
        guard target > 0 else {
            return PreemptionPlan(targetReclaimBytes: 0, reclaimedBytes: 0, remainingShortfallBytes: 0, victims: [])
        }
        let ranked = rankVictims(candidates)
        let eligible = allowProtectedFallback ? ranked : ranked.filter { !$0.isInProtectedRecovery }
        var remaining = target
        var chosen: [PreemptionVictimCandidate] = []
        for candidate in eligible {
            guard remaining > 0 else { break }
            guard candidate.exclusiveBytes > 0 else { continue }
            chosen.append(candidate)
            remaining = max(0, remaining - candidate.exclusiveBytes)
        }
        let reclaimed = target - remaining
        return PreemptionPlan(
            targetReclaimBytes: target,
            reclaimedBytes: reclaimed,
            remainingShortfallBytes: remaining,
            victims: chosen
        )
    }

    private static func comesBeforeAsVictim(
        _ lhs: PreemptionVictimCandidate,
        _ rhs: PreemptionVictimCandidate
    ) -> Bool {
        if lhs.isInProtectedRecovery != rhs.isInProtectedRecovery {
            return !lhs.isInProtectedRecovery
        }
        if lhs.isOutputBlocked != rhs.isOutputBlocked {
            return lhs.isOutputBlocked
        }
        if lhs.preemptionDebt != rhs.preemptionDebt {
            return lhs.preemptionDebt < rhs.preemptionDebt
        }
        if lhs.exclusiveBytesPerReplayedToken != rhs.exclusiveBytesPerReplayedToken {
            return lhs.exclusiveBytesPerReplayedToken > rhs.exclusiveBytesPerReplayedToken
        }
        if lhs.accumulatedService != rhs.accumulatedService {
            return lhs.accumulatedService < rhs.accumulatedService
        }
        return lhs.id < rhs.id
    }
}
