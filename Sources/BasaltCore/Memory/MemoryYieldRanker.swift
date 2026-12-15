import Foundation

public enum CacheYieldSubsystem: String, Sendable, Codable, Equatable, CaseIterable, Comparable {
    case spareGranules = "spare_granules"
    case retainedPrefix = "retained_prefix"
    case idleVisionEncoder = "idle_vision_encoder"
    case idleDrafter = "idle_drafter"
    case expertRAMSlab = "expert_ram_slab"
    case expertGPUSlab = "expert_gpu_slab"

    public var orderRank: Int {
        switch self {
        case .spareGranules: 0
        case .retainedPrefix: 1
        case .idleVisionEncoder: 2
        case .idleDrafter: 3
        case .expertRAMSlab: 4
        case .expertGPUSlab: 5
        }
    }

    public static func < (lhs: Self, rhs: Self) -> Bool {
        lhs.orderRank < rhs.orderRank
    }
}

public struct CacheYieldCandidate: Sendable, Codable, Equatable {
    public let id: String
    public let subsystem: CacheYieldSubsystem
    public let heldBytes: Int64
    public let floorBytes: Int64
    public let secondsSaved: Double
    public var isIdle: Bool
    public var canTrimPartially: Bool

    public init(
        id: String,
        subsystem: CacheYieldSubsystem,
        heldBytes: Int64,
        floorBytes: Int64 = 0,
        secondsSaved: Double
    ) {
        let safeHeld = max(0, heldBytes)
        self.id = id
        self.subsystem = subsystem
        self.heldBytes = safeHeld
        self.floorBytes = min(safeHeld, max(0, floorBytes))
        self.secondsSaved = secondsSaved.isFinite && secondsSaved >= 0 ? secondsSaved : 0
        self.isIdle = false
        self.canTrimPartially = false
    }

    public func withBehavior(isIdle: Bool = false, canTrimPartially: Bool = false) -> CacheYieldCandidate {
        var copy = self
        copy.isIdle = isIdle
        copy.canTrimPartially = canTrimPartially
        return copy
    }

    public var evictableBytes: Int64 {
        max(0, heldBytes - floorBytes)
    }

    public var secondsSavedPerByte: Double {
        guard heldBytes > 0 else { return 0 }
        return secondsSaved / Double(heldBytes)
    }

    enum CodingKeys: String, CodingKey {
        case id, subsystem
        case heldBytes = "held_bytes"
        case floorBytes = "floor_bytes"
        case secondsSaved = "seconds_saved"
        case isIdle = "is_idle"
        case canTrimPartially = "can_trim_partially"
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let id = try c.decode(String.self, forKey: .id)
        let subsystem = try c.decode(CacheYieldSubsystem.self, forKey: .subsystem)
        let heldBytes = try c.decode(Int64.self, forKey: .heldBytes)
        let floorBytes = try c.decodeIfPresent(Int64.self, forKey: .floorBytes) ?? 0
        let secondsSaved = try c.decode(Double.self, forKey: .secondsSaved)
        let isIdle = try c.decodeIfPresent(Bool.self, forKey: .isIdle) ?? false
        let canTrimPartially = try c.decodeIfPresent(Bool.self, forKey: .canTrimPartially) ?? false
        self.init(
            id: id,
            subsystem: subsystem,
            heldBytes: heldBytes,
            floorBytes: floorBytes,
            secondsSaved: secondsSaved
        )
        self.isIdle = isIdle
        self.canTrimPartially = canTrimPartially
    }
}

public struct CacheYieldAction: Sendable, Codable, Equatable {
    public let id: String
    public let subsystem: CacheYieldSubsystem
    public let yieldedBytes: Int64
    public let secondsSavedPerByte: Double
    public let postYieldHeldBytes: Int64

    enum CodingKeys: String, CodingKey {
        case id, subsystem
        case yieldedBytes = "yielded_bytes"
        case secondsSavedPerByte = "seconds_saved_per_byte"
        case postYieldHeldBytes = "post_yield_held_bytes"
    }
}

public struct MemoryYieldPlan: Sendable, Codable, Equatable {
    public let targetReclaimBytes: Int64
    public let reclaimedBytes: Int64
    public let remainingShortfallBytes: Int64
    public let actions: [CacheYieldAction]

    enum CodingKeys: String, CodingKey {
        case targetReclaimBytes = "target_reclaim_bytes"
        case reclaimedBytes = "reclaimed_bytes"
        case remainingShortfallBytes = "remaining_shortfall_bytes"
        case actions
    }
}

public struct MemoryCapStatus: Sendable, Codable, Equatable {
    public let capBytes: Int64?
    public let isSleeping: Bool
    public let sleepingModelId: String?
    public let activeModelId: String?
    public let reclaimedBytes: Int64
    public let yieldPlan: MemoryYieldPlan?

    enum CodingKeys: String, CodingKey {
        case capBytes = "cap_bytes"
        case isSleeping = "is_sleeping"
        case sleepingModelId = "sleeping_model_id"
        case activeModelId = "active_model_id"
        case reclaimedBytes = "reclaimed_bytes"
        case yieldPlan = "yield_plan"
    }
}

public struct ModelSleepStatus: Sendable, Codable, Equatable {
    public let status: String
    public let sleeping: Bool
    public let modelId: String?
    public let releasedBytes: Int64

    enum CodingKeys: String, CodingKey {
        case status, sleeping
        case modelId = "model_id"
        case releasedBytes = "released_bytes"
    }
}

public enum MemoryYieldRanker {
    public static func rank(_ candidates: [CacheYieldCandidate]) -> [CacheYieldCandidate] {
        candidates
            .filter { $0.evictableBytes > 0 }
            .sorted(by: comesBeforeInYieldOrder)
    }

    public static func planYield(
        candidates: [CacheYieldCandidate],
        targetReclaimBytes: Int64
    ) -> MemoryYieldPlan {
        let target = max(0, targetReclaimBytes)
        guard target > 0 else {
            return MemoryYieldPlan(targetReclaimBytes: 0, reclaimedBytes: 0, remainingShortfallBytes: 0, actions: [])
        }
        var remaining = target
        var totalReclaimed: Int64 = 0
        var actions: [CacheYieldAction] = []
        for candidate in rank(candidates) {
            guard remaining > 0 else { break }
            let evictable = candidate.evictableBytes
            let take = candidate.canTrimPartially ? min(evictable, remaining) : evictable
            guard take > 0 else { continue }
            remaining = max(0, remaining - take)
            let (nextTotal, overflow) = totalReclaimed.addingReportingOverflow(take)
            totalReclaimed = overflow ? Int64.max : nextTotal
            actions.append(CacheYieldAction(
                id: candidate.id,
                subsystem: candidate.subsystem,
                yieldedBytes: take,
                secondsSavedPerByte: candidate.secondsSavedPerByte,
                postYieldHeldBytes: candidate.heldBytes - take
            ))
        }
        return MemoryYieldPlan(
            targetReclaimBytes: target,
            reclaimedBytes: totalReclaimed,
            remainingShortfallBytes: remaining,
            actions: actions
        )
    }

    public static func planToCap(
        candidates: [CacheYieldCandidate],
        currentBytes: Int64,
        capBytes: Int64
    ) -> MemoryYieldPlan {
        let safeCurrent = max(0, currentBytes)
        let safeCap = max(0, capBytes)
        let needed = max(0, safeCurrent - safeCap)
        return planYield(candidates: candidates, targetReclaimBytes: needed)
    }

    private static func comesBeforeInYieldOrder(
        _ lhs: CacheYieldCandidate,
        _ rhs: CacheYieldCandidate
    ) -> Bool {
        if lhs.secondsSavedPerByte != rhs.secondsSavedPerByte {
            return lhs.secondsSavedPerByte < rhs.secondsSavedPerByte
        }
        if lhs.isIdle != rhs.isIdle {
            return lhs.isIdle
        }
        if lhs.subsystem != rhs.subsystem {
            return lhs.subsystem < rhs.subsystem
        }
        if lhs.evictableBytes != rhs.evictableBytes {
            return lhs.evictableBytes > rhs.evictableBytes
        }
        return lhs.id < rhs.id
    }
}
