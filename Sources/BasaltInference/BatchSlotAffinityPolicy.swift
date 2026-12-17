import BasaltCore
import Foundation

public struct RetainedSlotState: Sendable, Equatable {
    public let slotIndex: Int
    public var promptIds: [Int]
    public var turnBoundaryPrefixCount: Int
    public var tokenCount: Int
    public var lastUsedAt: Double
    public var active: Bool
    public var logitBiasKey: String?

    public init(
        slotIndex: Int,
        promptIds: [Int] = [],
        turnBoundaryPrefixCount: Int = 0,
        tokenCount: Int = 0,
        lastUsedAt: Double = 0,
        active: Bool = false
    ) {
        self.slotIndex = slotIndex
        self.promptIds = promptIds
        self.turnBoundaryPrefixCount = max(0, turnBoundaryPrefixCount)
        self.tokenCount = max(0, tokenCount)
        self.lastUsedAt = lastUsedAt
        self.active = active
        self.logitBiasKey = nil
    }

    public func matchesFullOrTurnBoundary(_ incomingPromptIds: [Int]) -> Bool {
        guard !promptIds.isEmpty, !incomingPromptIds.isEmpty else { return false }
        if incomingPromptIds.count >= promptIds.count,
           Array(incomingPromptIds.prefix(promptIds.count)) == promptIds {
            return true
        }
        guard turnBoundaryPrefixCount > 0,
              turnBoundaryPrefixCount <= promptIds.count,
              incomingPromptIds.count >= turnBoundaryPrefixCount else {
            return false
        }
        return Array(incomingPromptIds.prefix(turnBoundaryPrefixCount))
            == Array(promptIds.prefix(turnBoundaryPrefixCount))
    }
}

public struct SlotAffinityPolicy: Sendable, Equatable {
    public let protectedMinTokens: Int
    public let protectedIdleSeconds: Double
    public let maxSoloPromotionsPerRequest: Int
    public let parallelSoloEnabled: Bool

    public init(
        protectedMinTokens: Int = 2048,
        protectedIdleSeconds: Double = 600,
        maxSoloPromotionsPerRequest: Int = 2,
        parallelSoloEnabled: Bool = true
    ) {
        self.protectedMinTokens = max(1, protectedMinTokens)
        self.protectedIdleSeconds = max(0, protectedIdleSeconds)
        self.maxSoloPromotionsPerRequest = max(0, maxSoloPromotionsPerRequest)
        self.parallelSoloEnabled = parallelSoloEnabled
    }

    public static func fromEnvironment(
        _ env: [String: String] = ProcessInfo.processInfo.environment
    ) -> SlotAffinityPolicy {
        let soloEnabled = env["STRATA_PARALLEL_SOLO"] != "0" && env["BASALT_PARALLEL_SOLO"] != "0"
        let keepIdle = env["STRATA_INKLING_KEEP_IDLE_S"].flatMap(Double.init) ?? 600
        return SlotAffinityPolicy(
            protectedIdleSeconds: keepIdle,
            parallelSoloEnabled: soloEnabled
        )
    }

    public func selectSlot(
        for promptIds: [Int],
        slots: [RetainedSlotState],
        now: Double
    ) -> Int {
        guard !slots.isEmpty else { return 0 }
        if let exactOrBoundaryHit = slots.firstIndex(where: { !$0.active && $0.matchesFullOrTurnBoundary(promptIds) }) {
            return exactOrBoundaryHit
        }
        if let idleHit = slots.firstIndex(where: { !$0.active && $0.promptIds.isEmpty }) {
            return idleHit
        }
        let inactive = slots.indices.filter { !slots[$0].active }
        let pool = inactive.isEmpty ? Array(slots.indices) : inactive
        let protectSlot0 = slots[0].tokenCount >= protectedMinTokens
            && (now - slots[0].lastUsedAt) <= protectedIdleSeconds
        let candidates = (protectSlot0 && pool.count > 1)
            ? pool.filter { $0 != 0 }
            : pool
        return candidates.min { slots[$0].lastUsedAt < slots[$1].lastUsedAt } ?? 0
    }
}

public enum SoloBatchExecutionMode: String, Sendable, Equatable {
    case soloSpeculative = "GEN"
    case batched = "BGEN"
}

public enum SoloBatchTransition: Sendable, Equatable {
    case stay(SoloBatchExecutionMode)
    case demoteToBatch(slotIndex: Int, preservedPrefixCount: Int)
    case promoteToSolo(slotIndex: Int)
    case rejectPromotionLimitExceeded
}

public struct SoloBatchHandoffState: Sendable, Equatable {
    public var mode: SoloBatchExecutionMode
    public var activeSlots: Int
    public var promotionCountByRequest: [Int: Int] = [:]

    public init(mode: SoloBatchExecutionMode = .soloSpeculative, activeSlots: Int = 0) {
        self.mode = mode
        self.activeSlots = max(0, activeSlots)
    }

    public mutating func transition(
        requestId: Int,
        concurrentCount: Int,
        slotIndex: Int,
        preservedPrefixCount: Int,
        policy: SlotAffinityPolicy
    ) -> SoloBatchTransition {
        activeSlots = max(0, concurrentCount)
        if concurrentCount >= 2 {
            if mode == .soloSpeculative {
                mode = .batched
                return .demoteToBatch(slotIndex: slotIndex, preservedPrefixCount: preservedPrefixCount)
            }
            return .stay(.batched)
        }
        if concurrentCount == 1, mode == .batched {
            guard policy.parallelSoloEnabled else { return .stay(.batched) }
            let count = promotionCountByRequest[requestId, default: 0]
            guard count < policy.maxSoloPromotionsPerRequest else {
                return .rejectPromotionLimitExceeded
            }
            promotionCountByRequest[requestId] = count + 1
            mode = .soloSpeculative
            return .promoteToSolo(slotIndex: slotIndex)
        }
        return .stay(mode)
    }
}
