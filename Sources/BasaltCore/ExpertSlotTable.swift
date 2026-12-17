import Foundation

public enum ExpertIOMode: UInt8, Sendable, Equatable, Codable {
    case initialFill = 0
    case decode = 1
    case prefill = 2
}

public struct ExpertCacheStats: Sendable, Equatable, Codable {
    public var hits = 0
    public var misses = 0
    public var evictions = 0
    public var warmed = 0
    public var prefetched = 0
    public var prefetchHits = 0
    public var prefetchDropped = 0
    public var prefetchLate = 0
    public var ramHits = 0
    public var ramPromotions = 0
    public var ramDemotions = 0
    public var bytesRead = ByteCount.zero
    public var decodeDemandedBytes = ByteCount.zero
    public var decodeDemandMissBytes = ByteCount.zero
    public var decodeSSDDeliveredBytes = ByteCount.zero
    public var demandMissWaitMs: Double = 0
    public var latePrefetchWaitMs: Double = 0
    public var hostOverheadMs: Double = 0
    public var demandMissCuts = 0
    public var latePrefetchCuts = 0
    public var prefillChunks = 0
    public var prefillLookups = 0
    public var prefillMisses = 0
    public var prefillWaitMs: Double = 0
    public var prefillHostMs: Double = 0
    public var reqBytesHidden = ByteCount.zero
    public var reqBytesExposed = ByteCount.zero
    public var reqCarryoverWasted = ByteCount.zero

    public init() {}

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        hits = try c.decodeIfPresent(Int.self, forKey: .hits) ?? 0
        misses = try c.decodeIfPresent(Int.self, forKey: .misses) ?? 0
        evictions = try c.decodeIfPresent(Int.self, forKey: .evictions) ?? 0
        warmed = try c.decodeIfPresent(Int.self, forKey: .warmed) ?? 0
        prefetched = try c.decodeIfPresent(Int.self, forKey: .prefetched) ?? 0
        prefetchHits = try c.decodeIfPresent(Int.self, forKey: .prefetchHits) ?? 0
        prefetchDropped = try c.decodeIfPresent(Int.self, forKey: .prefetchDropped) ?? 0
        prefetchLate = try c.decodeIfPresent(Int.self, forKey: .prefetchLate) ?? 0
        ramHits = try c.decodeIfPresent(Int.self, forKey: .ramHits) ?? 0
        ramPromotions = try c.decodeIfPresent(Int.self, forKey: .ramPromotions) ?? 0
        ramDemotions = try c.decodeIfPresent(Int.self, forKey: .ramDemotions) ?? 0
        bytesRead = try c.decodeIfPresent(ByteCount.self, forKey: .bytesRead) ?? .zero
        decodeDemandedBytes = try c.decodeIfPresent(ByteCount.self, forKey: .decodeDemandedBytes) ?? .zero
        decodeDemandMissBytes = try c.decodeIfPresent(ByteCount.self, forKey: .decodeDemandMissBytes) ?? .zero
        decodeSSDDeliveredBytes = try c.decodeIfPresent(ByteCount.self, forKey: .decodeSSDDeliveredBytes) ?? .zero
        demandMissWaitMs = try c.decodeIfPresent(Double.self, forKey: .demandMissWaitMs) ?? 0
        latePrefetchWaitMs = try c.decodeIfPresent(Double.self, forKey: .latePrefetchWaitMs) ?? 0
        hostOverheadMs = try c.decodeIfPresent(Double.self, forKey: .hostOverheadMs) ?? 0
        demandMissCuts = try c.decodeIfPresent(Int.self, forKey: .demandMissCuts) ?? 0
        latePrefetchCuts = try c.decodeIfPresent(Int.self, forKey: .latePrefetchCuts) ?? 0
        prefillChunks = try c.decodeIfPresent(Int.self, forKey: .prefillChunks) ?? 0
        prefillLookups = try c.decodeIfPresent(Int.self, forKey: .prefillLookups) ?? 0
        prefillMisses = try c.decodeIfPresent(Int.self, forKey: .prefillMisses) ?? 0
        prefillWaitMs = try c.decodeIfPresent(Double.self, forKey: .prefillWaitMs) ?? 0
        prefillHostMs = try c.decodeIfPresent(Double.self, forKey: .prefillHostMs) ?? 0
        reqBytesHidden = try c.decodeIfPresent(ByteCount.self, forKey: .reqBytesHidden) ?? .zero
        reqBytesExposed = try c.decodeIfPresent(ByteCount.self, forKey: .reqBytesExposed) ?? .zero
        reqCarryoverWasted = try c.decodeIfPresent(ByteCount.self, forKey: .reqCarryoverWasted) ?? .zero
    }

    public func attributionDelta(since baseline: ExpertCacheStats) -> ExpertRequestAttribution {
        ExpertRequestAttribution(
            reqBytesHidden: ByteCount(max(0, reqBytesHidden.rawValue - baseline.reqBytesHidden.rawValue)),
            reqBytesExposed: ByteCount(max(0, reqBytesExposed.rawValue - baseline.reqBytesExposed.rawValue)),
            reqCarryoverWasted: ByteCount(max(0, reqCarryoverWasted.rawValue - baseline.reqCarryoverWasted.rawValue)),
            hits: max(0, hits - baseline.hits),
            misses: max(0, misses - baseline.misses),
            prefetchHits: max(0, prefetchHits - baseline.prefetchHits)
        )
    }

    public var hitRate: Double { hits + misses > 0 ? Double(hits) / Double(hits + misses) : 0 }
    public var prefetchHitRate: Double { prefetched > 0 ? Double(prefetchHits) / Double(prefetched) : 0 }
    public var effectiveByteHitRate: Double {
        decodeDemandedBytes.rawValue > 0
            ? max(0, 1.0 - Double(decodeDemandMissBytes.rawValue) / Double(decodeDemandedBytes.rawValue))
            : 0
    }
    public var arenaOnlyByteHitRate: Double {
        decodeDemandedBytes.rawValue > 0
            ? 1.0 - Double(decodeSSDDeliveredBytes.rawValue) / Double(decodeDemandedBytes.rawValue)
            : 0
    }
    public var totalDecodeWaitMs: Double { demandMissWaitMs + latePrefetchWaitMs }
    public var pureHostBookkeepingMs: Double { max(0, hostOverheadMs - totalDecodeWaitMs) }

    public mutating func recordDecodeDemand(demandedBytes: Int64, demandMissBytes: Int64) {
        decodeDemandedBytes += ByteCount(max(0, demandedBytes))
        decodeDemandMissBytes += ByteCount(max(0, demandMissBytes))
    }

    public mutating func recordIOCompletion(mode: ExpertIOMode, deliveredBytes: Int64) {
        let clamped = max(0, deliveredBytes)
        bytesRead += ByteCount(clamped)
        if mode == .decode {
            decodeSSDDeliveredBytes += ByteCount(clamped)
        }
    }

    public mutating func recordWaitCut(mode: ExpertIOMode, waitMs: Double, hadDemandMiss: Bool) {
        let clamped = waitMs.isFinite ? max(0, waitMs) : 0
        switch mode {
        case .initialFill:
            break
        case .decode:
            if hadDemandMiss {
                demandMissWaitMs += clamped
                demandMissCuts += 1
            } else {
                latePrefetchWaitMs += clamped
                latePrefetchCuts += 1
            }
        case .prefill:
            prefillWaitMs += clamped
        }
    }

    public mutating func recordHostTime(mode: ExpertIOMode, hostMs: Double) {
        let clamped = hostMs.isFinite ? max(0, hostMs) : 0
        switch mode {
        case .initialFill:
            break
        case .decode:
            hostOverheadMs += clamped
        case .prefill:
            prefillHostMs += clamped
        }
    }

    public var summary: String {
        var text = String(
            format: "hit rate %.1f%% (%d hits, %d misses, %d evictions, %@ read)",
            hitRate * 100, hits, misses, evictions, formatRAMBytes(bytesRead.rawValue))
        if warmed > 0 || prefetched > 0 {
            text = String(
                format: "%@, warmed %d, prefetch %d/%d (%.1f%%)",
                text, warmed, prefetchHits, prefetched, prefetchHitRate * 100)
        }
        if ramHits > 0 || ramPromotions > 0 || ramDemotions > 0 {
            text += ", ram \(ramHits) hits (\(ramPromotions) up/\(ramDemotions) down)"
        }
        return text
    }
}

public struct ExpertPrefetchGate: Sendable, Equatable {
    public let threshold: Double
    public private(set) var scores: [Double]

    public init(topK: Int, threshold: Double = 0.5) {
        self.threshold = threshold
        let count = max(0, topK)
        let active = max(1, count / 2)
        scores = (0 ..< count).map { $0 < active ? 0.65 : 0.35 }
    }

    public var budget: Int {
        scores.reduce(0) { $0 + ($1 >= threshold ? 1 : 0) }
    }

    public func select(_ predicted: [Int]) -> [Int] {
        var seen: Set<Int> = []
        return zip(predicted, scores).compactMap { expert, score in
            score >= threshold && seen.insert(expert).inserted ? expert : nil
        }
    }

    public mutating func observe(predicted: [Int], actual: Set<Int>) {
        for index in 0 ..< min(scores.count, predicted.count) {
            let hit = actual.contains(predicted[index]) ? 1.0 : 0.0
            scores[index] = scores[index] * 0.8 + hit * 0.2
        }
    }
}

public struct ExpertSlotTable: Sendable, Equatable {
    public struct Placement: Sendable, Equatable {
        public var slots: [Int]
        public var loads: [Load]
        public var misses: Int
        public var evictions: Int
        public var prefetchHits = 0
        public var carryoverWasted = 0
    }

    public struct Load: Sendable, Equatable {
        public let expert: Int
        public let slot: Int
    }

    struct FrequencyEntry: Sendable, Equatable {
        var score: Double
        var epoch: Int
    }

    static let decayWindow = 16
    static let decayFactor = 0.5
    static let maxFrequencyBucketValue = 3
    static let prefetchProtectStepsValue = 2

    public let capacity: Int
    public let evictionPolicy: ExpertEvictionPolicy
    public internal(set) var mutationVersion: UInt64 = 0
    var slotOf: [Int: Int] = [:]
    var expertIn: [Int?]
    var lastUse: [Int]
    var lastDemandStep: [Int]
    var insertOrder: [Int]
    var slotHits: [Int]
    var sieveVisited: [Bool]
    var sieveOrder: [Int] = []
    var sieveCursor = 0
    var ghostOrder: [Int] = []
    var ghostSet: Set<Int> = []
    var prefetched: Set<Int> = []
    var speculative: Set<Int> = []
    var frequencies: [Int: FrequencyEntry] = [:]
    var totalCounts: [Int: Int] = [:]
    var demandSteps = 0
    var clock = 0
    public var coreState: LoopedCoreTableState? = nil

    public init(slots: Int, evictionPolicy: ExpertEvictionPolicy = .frequencyDecayLRU) {
        capacity = max(0, slots)
        self.evictionPolicy = evictionPolicy
        expertIn = Array(repeating: nil, count: capacity)
        lastUse = Array(repeating: -1, count: capacity)
        lastDemandStep = Array(repeating: -Self.prefetchProtectStepsValue, count: capacity)
        insertOrder = Array(repeating: -1, count: capacity)
        slotHits = Array(repeating: 0, count: capacity)
        sieveVisited = Array(repeating: false, count: capacity)
    }

    public func slot(of expert: Int) -> Int? { slotOf[expert] }

    public mutating func place(_ experts: [Int], prefetch: Bool = false, speculative isSpeculative: Bool = false) -> Placement? {
        guard experts.count <= capacity, Set(experts).count == experts.count else { return nil }
        if isSpeculative {
            return placeSpeculative(experts)
        }
        clock += 1
        if !prefetch {
            demandSteps += 1
            let epoch = currentEpoch
            for expert in experts { recordFrequency(expert, epoch: epoch) }
        }
        let pinned = Set(experts)
        for expert in experts {
            if let slot = slotOf[expert] {
                lastUse[slot] = clock
                if !prefetch {
                    lastDemandStep[slot] = demandSteps
                    slotHits[slot] = min(3, slotHits[slot] + 1)
                    sieveVisited[slot] = true
                }
            }
        }
        var placement = Placement(slots: [], loads: [], misses: 0, evictions: 0)
        for expert in experts where slotOf[expert] == nil {
            let slot = selectDemandVictim(excluding: pinned)
            evictIfOccupied(slot: slot, evictions: &placement.evictions, carryoverWasted: &placement.carryoverWasted)
            let promotedFromGhost = ghostSet.remove(expert) != nil
            (expertIn[slot], slotOf[expert], lastUse[slot], insertOrder[slot]) = (expert, slot, clock, clock)
            slotHits[slot] = promotedFromGhost ? 1 : 0
            recordSieveInsert(slot: slot)
            mutationVersion &+= 1
            lastDemandStep[slot] = prefetch ? -Self.prefetchProtectStepsValue : demandSteps
            placement.loads.append(Load(expert: expert, slot: slot))
            if prefetch { prefetched.insert(expert) }
        }
        placement.slots = experts.map { slotOf[$0]! }
        guard !prefetch else { return placement }
        placement.misses = placement.loads.count
        for expert in experts where prefetched.remove(expert) != nil { placement.misses += 1 }
        for expert in experts where speculative.remove(expert) != nil { placement.prefetchHits += 1 }
        return placement
    }

    public mutating func warm(_ ranked: [Int]) -> Placement {
        var seen: Set<Int> = []
        let target = Array(ranked.filter { seen.insert($0).inserted }.prefix(capacity))
        guard !target.isEmpty else { return Placement(slots: [], loads: [], misses: 0, evictions: 0) }
        let base = clock
        let pinned = Set(target)
        let epoch = currentEpoch
        for (rank, expert) in target.enumerated() {
            if frequencies[expert] == nil { frequencies[expert] = FrequencyEntry(score: 1.0, epoch: epoch) }
            if let slot = slotOf[expert] { lastUse[slot] = base + target.count - rank }
        }
        var placement = Placement(slots: [], loads: [], misses: 0, evictions: 0)
        for (rank, expert) in target.enumerated() where slotOf[expert] == nil {
            let slot = selectDemandVictim(excluding: pinned)
            evictIfOccupied(slot: slot, evictions: &placement.evictions, carryoverWasted: &placement.carryoverWasted)
            (expertIn[slot], slotOf[expert], lastUse[slot], insertOrder[slot]) = (expert, slot, base + target.count - rank, clock)
            recordSieveInsert(slot: slot)
            mutationVersion &+= 1
            placement.loads.append(Load(expert: expert, slot: slot))
        }
        clock = base + target.count
        placement.slots = target.map { slotOf[$0]! }
        return placement
    }

    public mutating func warmPrefill(_ ranked: [Int], hot: [Int]) -> Placement {
        if residentCount == 0 {
            return warm(ranked)
        }
        var loads = fillEmptyRanked(ranked)
        var evictions = 0
        if !hot.isEmpty {
            let promoted = warm(hot)
            loads.append(contentsOf: promoted.loads)
            evictions += promoted.evictions
        }
        return Placement(slots: [], loads: loads, misses: 0, evictions: evictions)
    }

    private mutating func fillEmptyRanked(_ ranked: [Int]) -> [Load] {
        let free = capacity - residentCount
        guard free > 0 else { return [] }
        var missing: [Int] = []
        missing.reserveCapacity(free)
        var seen: Set<Int> = []
        for expert in ranked where slotOf[expert] == nil && seen.insert(expert).inserted {
            missing.append(expert)
            if missing.count == free { break }
        }
        guard !missing.isEmpty else { return [] }
        return fillEmpty(missing.reversed())
    }

    var currentEpoch: Int {
        demandSteps > 0 ? (demandSteps - 1) / Self.decayWindow : 0
    }
}

extension ExpertSlotTable {
    mutating func placeSpeculative(_ candidates: [Int]) -> Placement {
        var placement = Placement(slots: [], loads: [], misses: 0, evictions: 0)
        let pinned = Set(candidates)
        for expert in candidates where slotOf[expert] == nil {
            guard let slot = selectSpeculativeVictim(excluding: pinned) else { continue }
            evictIfOccupied(slot: slot, evictions: &placement.evictions, carryoverWasted: &placement.carryoverWasted)
            (expertIn[slot], slotOf[expert], lastUse[slot], insertOrder[slot]) = (expert, slot, clock, clock)
            slotHits[slot] = 0
            recordSieveInsert(slot: slot)
            mutationVersion &+= 1
            speculative.insert(expert)
            placement.loads.append(Load(expert: expert, slot: slot))
        }
        placement.slots = candidates.compactMap { slotOf[$0] }
        return placement
    }

    func decayedScore(of expert: Int) -> Double {
        guard let entry = frequencies[expert] else { return 0 }
        let delta = currentEpoch - entry.epoch
        guard delta > 0 else { return entry.score }
        if delta >= 64 { return 0 }
        return entry.score * pow(Self.decayFactor, Double(delta))
    }

    mutating func recordFrequency(_ expert: Int, epoch: Int) {
        let next = decayedScore(of: expert) + 1.0
        frequencies[expert] = FrequencyEntry(score: min(next, 1e9), epoch: epoch)
        totalCounts[expert, default: 0] += 1
        coreState?.recordHit(expert)
    }

    mutating func evictIfOccupied(slot: Int, evictions: inout Int, carryoverWasted: inout Int) {
        guard let old = expertIn[slot] else { return }
        if evictionPolicy == .s3fifo, slotHits[slot] == 0, capacity > 0 {
            recordGhost(old)
        }
        slotOf[old] = nil
        mutationVersion &+= 1
        prefetched.remove(old)
        if speculative.remove(old) != nil {
            carryoverWasted += 1
        }
        evictions += 1
    }

    mutating func recordGhost(_ expert: Int) {
        guard ghostSet.insert(expert).inserted else { return }
        ghostOrder.append(expert)
        let cap = max(4, capacity * 2)
        if ghostOrder.count > cap {
            let dropped = ghostOrder.removeFirst()
            ghostSet.remove(dropped)
        }
    }
}

extension ExpertSlotTable {
    public var residentCount: Int { slotOf.count }
    public var residents: [Int] { expertIn.compactMap { $0 } }

    public mutating func replace(_ victim: Int, with expert: Int) -> Load? {
        guard let slot = slotOf[victim], slotOf[expert] == nil else { return nil }
        var evictions = 0
        var wasted = 0
        evictIfOccupied(slot: slot, evictions: &evictions, carryoverWasted: &wasted)
        (expertIn[slot], slotOf[expert], lastUse[slot], insertOrder[slot], lastDemandStep[slot]) = (expert, slot, clock, clock, demandSteps)
        slotHits[slot] = 0
        recordSieveInsert(slot: slot)
        mutationVersion &+= 1
        return Load(expert: expert, slot: slot)
    }

    public mutating func fillEmpty(_ ranked: [Int]) -> [Load] {
        var emptySlots: [Int] = []
        emptySlots.reserveCapacity(max(0, capacity - slotOf.count))
        for slot in 0 ..< capacity where expertIn[slot] == nil {
            emptySlots.append(slot)
        }
        guard !emptySlots.isEmpty else { return [] }
        let epoch = currentEpoch
        var loads: [Load] = []
        loads.reserveCapacity(min(emptySlots.count, ranked.count))
        var nextEmpty = 0
        for expert in ranked where slotOf[expert] == nil {
            guard nextEmpty < emptySlots.count else { break }
            let slot = emptySlots[nextEmpty]
            nextEmpty += 1
            clock += 1
            expertIn[slot] = expert
            slotOf[expert] = slot
            mutationVersion &+= 1
            lastUse[slot] = clock
            insertOrder[slot] = clock
            lastDemandStep[slot] = demandSteps
            slotHits[slot] = 0
            recordSieveInsert(slot: slot)
            if frequencies[expert] == nil {
                frequencies[expert] = FrequencyEntry(score: 1.0, epoch: epoch)
            }
            loads.append(Load(expert: expert, slot: slot))
        }
        return loads
    }

    public mutating func touchResidents(_ experts: [Int]) {
        guard !experts.isEmpty else { return }
        clock += 1
        demandSteps += 1
        let epoch = currentEpoch
        for expert in experts {
            recordFrequency(expert, epoch: epoch)
            if let slot = slotOf[expert] {
                lastUse[slot] = clock
                lastDemandStep[slot] = demandSteps
                slotHits[slot] = min(3, slotHits[slot] + 1)
                sieveVisited[slot] = true
            }
        }
    }
}
