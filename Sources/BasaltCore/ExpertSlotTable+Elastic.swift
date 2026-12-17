import Foundation

extension ExpertSlotTable {
    public mutating func fillExactSlot(expert: Int, slot: Int) -> Load? {
        guard slot >= 0, slot < capacity, slotOf[expert] == nil, expertIn[slot] == nil else {
            return nil
        }
        clock += 1
        expertIn[slot] = expert
        slotOf[expert] = slot
        lastUse[slot] = clock
        insertOrder[slot] = clock
        lastDemandStep[slot] = demandSteps
        slotHits[slot] = 0
        recordSieveInsert(slot: slot)
        mutationVersion &+= 1
        if frequencies[expert] == nil {
            frequencies[expert] = FrequencyEntry(score: 1.0, epoch: currentEpoch)
        }
        return Load(expert: expert, slot: slot)
    }

    public mutating func evictSlotRange(_ range: Range<Int>) -> [(slot: Int, expert: Int)] {
        var evicted: [(slot: Int, expert: Int)] = []
        let lo = max(0, range.lowerBound)
        let hi = min(capacity, range.upperBound)
        guard hi > lo else { return evicted }
        for slot in lo ..< hi {
            if let expert = expertIn[slot] {
                evicted.append((slot: slot, expert: expert))
                _ = remove(expert)
            }
        }
        return evicted
    }
}
