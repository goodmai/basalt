import BasaltCore
import Foundation
import MLX
import MLXLMCommon

public struct BatchMTPConfig: Sendable, Equatable {
    public var enabled: Bool
    public var maxVerifySlots: Int
    public var batchGroups: Int
    public var perSlotDraftBufferBytes: Int64

    public static let defaultPerSlotBytes: Int64 = 50 * 1_048_576

    public init(
        enabled: Bool = false,
        maxVerifySlots: Int = 4,
        batchGroups: Int = 1,
        perSlotDraftBufferBytes: Int64 = BatchMTPConfig.defaultPerSlotBytes
    ) {
        self.enabled = enabled
        self.maxVerifySlots = max(1, min(4, maxVerifySlots))
        self.batchGroups = max(1, batchGroups)
        self.perSlotDraftBufferBytes = max(0, perSlotDraftBufferBytes)
    }

    public static func fromEnvironment(
        _ env: [String: String] = ProcessInfo.processInfo.environment
    ) -> BatchMTPConfig {
        let enabled = env["STRATA_BATCH_MTP"] == "1" || env["BASALT_BATCH_MTP"] == "1"
        let groups = env["BASALT_BATCH_GROUPS"].flatMap(Int.init) ?? 1
        return BatchMTPConfig(enabled: enabled, batchGroups: groups)
    }

    public var feasibility: BatchMTPFeasibility {
        guard enabled else { return .disabled(reason: "batch_mtp_off") }
        guard batchGroups <= 1 else {
            return .disabled(reason: "incompatible with --batch-groups \(batchGroups) (> 1)")
        }
        return .enabled
    }

    public func estimatedMemoryBytes(forSlots slotCount: Int) -> Int64 {
        Int64(max(0, slotCount)) * perSlotDraftBufferBytes
    }
}

public enum BatchMTPFeasibility: Sendable, Equatable {
    case enabled
    case disabled(reason: String)

    public var isEnabled: Bool {
        if case .enabled = self { return true }
        return false
    }
}

public struct BatchMTPRotationWindow: Sendable, Equatable {
    public var cursor: Int = 0
    public let maxWindowSlots: Int

    public init(maxWindowSlots: Int = 4) {
        self.maxWindowSlots = max(1, min(4, maxWindowSlots))
    }

    public mutating func nextWindowIndices(activeCount: Int) -> [Int] {
        guard activeCount > 0 else {
            cursor = 0
            return []
        }
        if activeCount <= maxWindowSlots {
            cursor = 0
            return Array(0 ..< activeCount)
        }
        let start = cursor % activeCount
        var indices: [Int] = []
        indices.reserveCapacity(maxWindowSlots)
        for offset in 0 ..< maxWindowSlots {
            indices.append((start + offset) % activeCount)
        }
        cursor = (start + maxWindowSlots) % activeCount
        return indices
    }
}

final class BatchMTPSlotState {
    let slotId: Int
    var draftKVCache: [KVCache]
    var pendingDraftToken: Int?
    var proposedDrafts: Int = 0
    var acceptedDrafts: Int = 0

    init(slotId: Int, draftKVCache: [KVCache], pendingDraftToken: Int? = nil) {
        self.slotId = slotId
        self.draftKVCache = draftKVCache
        self.pendingDraftToken = pendingDraftToken
    }

    func reset() {
        pendingDraftToken = nil
        for cache in draftKVCache {
            _ = cache.trim(cache.offset)
        }
    }
}

public struct BatchMTPVerifyOutcome: Sendable, Equatable {
    public let slotId: Int
    public let committedToken: Int
    public let acceptedDraftToken: Int?
    public let draftProposed: Int
    public let draftAccepted: Int

    public init(
        slotId: Int,
        committedToken: Int,
        acceptedDraftToken: Int?,
        draftProposed: Int,
        draftAccepted: Int
    ) {
        self.slotId = slotId
        self.committedToken = committedToken
        self.acceptedDraftToken = acceptedDraftToken
        self.draftProposed = draftProposed
        self.draftAccepted = draftAccepted
    }
}
