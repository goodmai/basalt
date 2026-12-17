import Foundation

extension ExpertSlotTable {
    public func contains(_ expert: Int) -> Bool {
        slotOf[expert] != nil
    }

    public func totalUseCount(of expert: Int) -> Int {
        totalCounts[expert] ?? 0
    }

    @discardableResult
    public mutating func remove(_ expert: Int) -> Int? {
        guard let slot = slotOf.removeValue(forKey: expert) else { return nil }
        expertIn[slot] = nil
        lastUse[slot] = -1
        lastDemandStep[slot] = -Self.prefetchProtectStepsValue
        insertOrder[slot] = -1
        slotHits[slot] = 0
        sieveVisited[slot] = false
        prefetched.remove(expert)
        speculative.remove(expert)
        mutationVersion &+= 1
        return slot
    }

    public func isSpeculative(_ expert: Int) -> Bool {
        speculative.contains(expert)
    }

    mutating func selectDemandVictim(excluding pinned: Set<Int>) -> Int {
        selectVictimSlot(excluding: pinned, protectRecent: false) ?? 0
    }

    mutating func selectSpeculativeVictim(excluding pinned: Set<Int>) -> Int? {
        selectVictimSlot(excluding: pinned, protectRecent: true)
    }

    mutating func selectVictimSlot(excluding pinned: Set<Int>, protectRecent: Bool) -> Int? {
        for slot in 0 ..< capacity where expertIn[slot] == nil {
            return slot
        }
        guard capacity > 0 else { return nil }
        if let state = coreState,
           let coreVictim = selectCoreAwareVictim(excluding: pinned, protectRecent: protectRecent, state: state) {
            return coreVictim
        }
        if evictionPolicy == .sieve {
            return selectSieveVictim(excluding: pinned, protectRecent: protectRecent)
        }
        var bestSlot: Int?
        var bestKey = (Int.max, Int.max)
        for slot in 0 ..< capacity {
            guard let old = expertIn[slot] else { return slot }
            if isBlocked(expert: old, slot: slot, pinned: pinned, protectRecent: protectRecent) {
                continue
            }
            let key = evictionKey(slot: slot, expert: old)
            if key < bestKey { (bestKey, bestSlot) = (key, slot) }
        }
        return bestSlot
    }

    func isBlocked(expert: Int, slot: Int, pinned: Set<Int>, protectRecent: Bool) -> Bool {
        if pinned.contains(expert) { return true }
        guard protectRecent else { return false }
        return !speculative.contains(expert) && demandSteps - lastDemandStep[slot] < Self.prefetchProtectStepsValue
    }

    private mutating func selectSieveVictim(excluding pinned: Set<Int>, protectRecent: Bool) -> Int? {
        if sieveOrder.isEmpty {
            return nil
        }
        var cursor = sieveCursor < sieveOrder.count ? sieveCursor : sieveOrder.count - 1
        let maxPasses = sieveOrder.count * 2
        for _ in 0 ..< maxPasses {
            let slot = sieveOrder[cursor]
            if let old = expertIn[slot], !isBlocked(expert: old, slot: slot, pinned: pinned, protectRecent: protectRecent) {
                if !sieveVisited[slot] {
                    sieveCursor = cursor > 0 ? cursor - 1 : sieveOrder.count - 1
                    return slot
                }
                sieveVisited[slot] = false
            }
            cursor = cursor > 0 ? cursor - 1 : sieveOrder.count - 1
        }
        return nil
    }

    mutating func recordSieveInsert(slot: Int) {
        guard capacity > 0 else { return }
        if let existing = sieveOrder.firstIndex(of: slot) {
            sieveOrder.remove(at: existing)
            sieveOrder.insert(slot, at: 0)
            sieveCursor = existing == 0 ? max(0, sieveOrder.count - 1) : existing
        } else {
            sieveOrder.insert(slot, at: 0)
            if sieveOrder.count == 1 {
                sieveCursor = 0
            } else {
                sieveCursor = min(sieveCursor + 1, sieveOrder.count - 1)
            }
        }
        sieveVisited[slot] = false
    }

    func evictionKey(slot: Int, expert: Int) -> (Int, Int) {
        switch evictionPolicy {
        case .frequencyDecayLRU:
            let freqBucket = min(Self.maxFrequencyBucketValue, Int(decayedScore(of: expert).rounded(.down)))
            return (freqBucket, lastUse[slot])
        case .lru:
            return (0, lastUse[slot])
        case .lfu:
            return (totalCounts[expert] ?? 0, lastUse[slot])
        case .s3fifo:
            let tier = slotHits[slot] > 0 ? 1 : 0
            return (tier, tier == 0 ? insertOrder[slot] : lastUse[slot])
        case .sieve:
            return (sieveVisited[slot] ? 1 : 0, insertOrder[slot])
        }
    }

    public func checkInvariants() -> String? {
        guard slotOf.count <= capacity else {
            return "resident count \(slotOf.count) exceeds capacity \(capacity)"
        }
        var seenExperts: Set<Int> = []
        for slot in 0 ..< capacity {
            guard let expert = expertIn[slot] else { continue }
            guard seenExperts.insert(expert).inserted else {
                return "expert \(expert) occupies multiple slots"
            }
            guard slotOf[expert] == slot else {
                return "slot \(slot) holds expert \(expert) but slotOf maps to \(String(describing: slotOf[expert]))"
            }
        }
        for (expert, slot) in slotOf {
            guard slot >= 0, slot < capacity else {
                return "slotOf[\(expert)] = \(slot) is outside 0..<\(capacity)"
            }
            guard expertIn[slot] == expert else {
                return "slotOf[\(expert)] = \(slot) disagrees with expertIn[\(slot)] = \(String(describing: expertIn[slot]))"
            }
        }
        return nil
    }
}
