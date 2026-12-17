import BasaltCore
import Foundation
import MLX
import MLXLMCommon

extension BatchCore {
    func ensureRetainedSlotsInitialized(capacity: Int) {
        guard retainedSlots.count < capacity else { return }
        for index in retainedSlots.count ..< capacity {
            retainedSlots.append(RetainedSlotState(slotIndex: index))
        }
    }

    func selectAffinitySlot(
        for promptIds: [Int],
        policy: SlotAffinityPolicy,
        now: Double
    ) -> Int {
        ensureRetainedSlotsInitialized(capacity: decoder.slots)
        return policy.selectSlot(for: promptIds, slots: retainedSlots, now: now)
    }

    func markSlotActive(
        slotIndex: Int,
        promptIds: [Int],
        turnBoundaryPrefixCount: Int,
        logitBiasKey: String?,
        now: Double
    ) {
        ensureRetainedSlotsInitialized(capacity: max(decoder.slots, slotIndex + 1))
        var slot = retainedSlots[slotIndex]
        slot.promptIds = promptIds
        slot.turnBoundaryPrefixCount = turnBoundaryPrefixCount
        slot.tokenCount = promptIds.count
        slot.lastUsedAt = now
        slot.active = true
        slot.logitBiasKey = logitBiasKey
        retainedSlots[slotIndex] = slot
    }

    func retainFinishedSlot(
        slotIndex: Int,
        fullTokenIds: [Int],
        turnBoundaryPrefixCount: Int,
        now: Double
    ) {
        ensureRetainedSlotsInitialized(capacity: max(decoder.slots, slotIndex + 1))
        var slot = retainedSlots[slotIndex]
        slot.promptIds = fullTokenIds
        slot.turnBoundaryPrefixCount = turnBoundaryPrefixCount
        slot.tokenCount = fullTokenIds.count
        slot.lastUsedAt = now
        slot.active = false
        retainedSlots[slotIndex] = slot
    }

    func handoffTransition(
        requestId: Int,
        concurrentCount: Int,
        slotIndex: Int,
        preservedPrefixCount: Int,
        policy: SlotAffinityPolicy = .fromEnvironment()
    ) -> SoloBatchTransition {
        handoffState.transition(
            requestId: requestId,
            concurrentCount: concurrentCount,
            slotIndex: slotIndex,
            preservedPrefixCount: preservedPrefixCount,
            policy: policy
        )
    }
}

extension BatchedDecoder {
    func seatWithAffinity(
        on core: BatchCore,
        promptIds: [Int],
        turnBoundaryPrefixCount: Int = 0,
        logitBiasKey: String? = nil,
        policy: SlotAffinityPolicy = .fromEnvironment(),
        now: Double = Date().timeIntervalSince1970
    ) -> (seat: BatchSeat, slotIndex: Int, checkpointHit: Bool)? {
        guard core.decoder === self else { return nil }
        let chosenSlot = core.selectAffinitySlot(for: promptIds, policy: policy, now: now)
        let hit = chosenSlot < core.retainedSlots.count
            && core.retainedSlots[chosenSlot].matchesFullOrTurnBoundary(promptIds)
        guard let seat = seat(on: core) else { return nil }
        core.markSlotActive(
            slotIndex: chosenSlot,
            promptIds: promptIds,
            turnBoundaryPrefixCount: turnBoundaryPrefixCount,
            logitBiasKey: logitBiasKey,
            now: now
        )
        return (seat, chosenSlot, hit)
    }
}
