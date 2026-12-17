import Foundation

public enum ExpertEvictionPolicy: String, Sendable, Codable, Equatable, CaseIterable {
    case frequencyDecayLRU = "frequency-decay-lru"
    case lru
    case lfu
    case s3fifo
    case sieve
}

public struct MoEFitToMemoryCalculator: Sendable, Equatable {
    public static let minResidentFraction = 0.05
    public static let maxResidentFraction = 0.95
    public static let defaultPromptHeadroomBytes = ByteCount(4 * 1_073_741_824)

    public struct Input: Sendable, Equatable {
        public var availableBytes: ByteCount
        public var denseWeightsBytes: ByteCount
        public var expertBytesTotal: ByteCount
        public var pleBytes: ByteCount
        public var kvCacheBytes: ByteCount
        public var promptHeadroomBytes: ByteCount
        public var requestedResidentFraction: Double?
        public var ramTierBytes: ByteCount

        public init(
            availableBytes: ByteCount,
            denseWeightsBytes: ByteCount,
            expertBytesTotal: ByteCount,
            pleBytes: ByteCount = .zero,
            kvCacheBytes: ByteCount = .zero,
            promptHeadroomBytes: ByteCount = MoEFitToMemoryCalculator.defaultPromptHeadroomBytes
        ) {
            self.availableBytes = max(.zero, availableBytes)
            self.denseWeightsBytes = max(.zero, denseWeightsBytes)
            self.expertBytesTotal = max(.zero, expertBytesTotal)
            self.pleBytes = max(.zero, pleBytes)
            self.kvCacheBytes = max(.zero, kvCacheBytes)
            self.promptHeadroomBytes = max(.zero, promptHeadroomBytes)
            self.requestedResidentFraction = nil
            self.ramTierBytes = .zero
        }

        public func withOverrides(
            residentFraction: Double? = nil,
            ramTierBytes: ByteCount = .zero
        ) -> Input {
            var copy = self
            copy.requestedResidentFraction = residentFraction
            copy.ramTierBytes = max(.zero, ramTierBytes)
            return copy
        }
    }

    public struct Plan: Sendable, Equatable, Codable {
        public let residentFraction: Double
        public let gpuExpertCacheBytes: ByteCount
        public let ramExpertCacheBytes: ByteCount
        public let reservedPromptHeadroomBytes: ByteCount
        public let pleOffloadedToSSD: Bool
        public let fitsWithinMemory: Bool
        public let shieldProtectedBytes: ByteCount

        enum CodingKeys: String, CodingKey {
            case residentFraction = "resident_fraction"
            case gpuExpertCacheBytes = "gpu_expert_cache_bytes"
            case ramExpertCacheBytes = "ram_expert_cache_bytes"
            case reservedPromptHeadroomBytes = "reserved_prompt_headroom_bytes"
            case pleOffloadedToSSD = "ple_offloaded_to_ssd"
            case fitsWithinMemory = "fits_within_memory"
            case shieldProtectedBytes = "shield_protected_bytes"
        }
    }

    public static func clampFraction(_ fraction: Double) -> Double {
        guard fraction.isFinite else { return minResidentFraction }
        return min(maxResidentFraction, max(minResidentFraction, fraction))
    }

    public static func validateFraction(_ fraction: Double) throws(BasaltError) -> Double {
        guard fraction.isFinite, fraction >= minResidentFraction, fraction <= maxResidentFraction else {
            throw .invalidRequestStructure(
                details: "expert resident_fraction must be within \(minResidentFraction)...\(maxResidentFraction), got \(fraction)"
            )
        }
        return fraction
    }

    public static func calculate(_ input: Input) -> Plan {
        let fixedWithoutPLE = saturatingAdd(
            saturatingAdd(input.denseWeightsBytes, input.kvCacheBytes),
            input.promptHeadroomBytes
        )
        let fullTotal = saturatingAdd(
            saturatingAdd(fixedWithoutPLE, input.expertBytesTotal),
            input.pleBytes
        )
        let offloadPLE = input.pleBytes > .zero && fullTotal > input.availableBytes
        let residentPLE = offloadPLE ? .zero : input.pleBytes
        let fixedFootprint = saturatingAdd(fixedWithoutPLE, residentPLE)
        let headroomForExperts = clampedSubtract(input.availableBytes, fixedFootprint)
        let fraction: Double
        let gpuBytes: ByteCount
        if input.expertBytesTotal == .zero {
            fraction = maxResidentFraction
            gpuBytes = .zero
        } else if let requested = input.requestedResidentFraction {
            fraction = clampFraction(requested)
            gpuBytes = scaleBytes(input.expertBytesTotal, by: fraction)
        } else if headroomForExperts >= input.expertBytesTotal {
            fraction = maxResidentFraction
            gpuBytes = scaleBytes(input.expertBytesTotal, by: fraction)
        } else {
            let rawRatio = Double(headroomForExperts.rawValue) / Double(input.expertBytesTotal.rawValue)
            fraction = clampFraction(rawRatio)
            gpuBytes = min(headroomForExperts, scaleBytes(input.expertBytesTotal, by: fraction))
        }
        let remainingAfterGPU = clampedSubtract(headroomForExperts, gpuBytes)
        let maxOffloaded = clampedSubtract(input.expertBytesTotal, gpuBytes)
        let ramBytes = min(min(input.ramTierBytes, maxOffloaded), remainingAfterGPU)
        let totalProjected = saturatingAdd(saturatingAdd(fixedFootprint, gpuBytes), ramBytes)
        let shieldBytes = saturatingAdd(gpuBytes, ramBytes)
        return Plan(
            residentFraction: fraction,
            gpuExpertCacheBytes: gpuBytes,
            ramExpertCacheBytes: ramBytes,
            reservedPromptHeadroomBytes: input.promptHeadroomBytes,
            pleOffloadedToSSD: offloadPLE,
            fitsWithinMemory: totalProjected <= input.availableBytes && fixedFootprint <= input.availableBytes,
            shieldProtectedBytes: shieldBytes
        )
    }

    private static func scaleBytes(_ bytes: ByteCount, by ratio: Double) -> ByteCount {
        guard bytes.rawValue > 0, ratio.isFinite, ratio > 0 else { return .zero }
        let scaled = (Double(bytes.rawValue) * ratio).rounded(.towardZero)
        guard scaled < Double(Int64.max) else { return ByteCount(Int64.max) }
        return ByteCount(Int64(scaled))
    }

    private static func saturatingAdd(_ lhs: ByteCount, _ rhs: ByteCount) -> ByteCount {
        let (sum, overflow) = max(0, lhs.rawValue).addingReportingOverflow(max(0, rhs.rawValue))
        return overflow ? ByteCount(Int64.max) : ByteCount(sum)
    }

    private static func clampedSubtract(_ lhs: ByteCount, _ rhs: ByteCount) -> ByteCount {
        lhs.rawValue > rhs.rawValue ? ByteCount(lhs.rawValue - rhs.rawValue) : .zero
    }
}

public struct MoESlabAntiEvictionShield: Sendable, Equatable, Codable {
    public static let defaultSafetyMarginBytes = ByteCount(128 << 20)

    public let protectedSlabBytes: ByteCount
    public let safetyMarginBytes: ByteCount

    public init(
        protectedSlabBytes: ByteCount,
        safetyMarginBytes: ByteCount = MoESlabAntiEvictionShield.defaultSafetyMarginBytes
    ) {
        self.protectedSlabBytes = max(.zero, protectedSlabBytes)
        self.safetyMarginBytes = self.protectedSlabBytes > .zero ? max(.zero, safetyMarginBytes) : .zero
    }

    public var totalReservedBytes: ByteCount {
        guard protectedSlabBytes > .zero else { return .zero }
        let (sum, overflow) = protectedSlabBytes.rawValue.addingReportingOverflow(safetyMarginBytes.rawValue)
        return overflow ? ByteCount(Int64.max) : ByteCount(sum)
    }

    public func clampPromptCacheBudget(
        workingSet: ByteCount,
        uncachedActive: ByteCount,
        requestedPromptBudget: ByteCount,
        cacheReserve: ByteCount,
        scratchReserve: ByteCount
    ) -> ByteCount {
        let clampedRequested = max(.zero, requestedPromptBudget)
        guard totalReservedBytes > .zero else { return clampedRequested }
        let protectedFloor = max(max(.zero, uncachedActive), totalReservedBytes)
        let nonPrompt = saturatingSum([protectedFloor, max(.zero, cacheReserve), max(.zero, scratchReserve)])
        let allowed = workingSet > nonPrompt ? workingSet - nonPrompt : .zero
        return min(clampedRequested, allowed)
    }

    public func canAdmitPromptCache(
        currentPromptBytes: ByteCount,
        incomingBytes: ByteCount,
        workingSet: ByteCount,
        uncachedActive: ByteCount,
        cacheReserve: ByteCount,
        scratchReserve: ByteCount
    ) -> Bool {
        let allowed = clampPromptCacheBudget(
            workingSet: workingSet,
            uncachedActive: uncachedActive,
            requestedPromptBudget: workingSet,
            cacheReserve: cacheReserve,
            scratchReserve: scratchReserve
        )
        let projected = saturatingSum([max(.zero, currentPromptBytes), max(.zero, incomingBytes)])
        return projected <= allowed
    }

    private func saturatingSum(_ values: [ByteCount]) -> ByteCount {
        var total: Int64 = 0
        for value in values where value.rawValue > 0 {
            let (next, overflow) = total.addingReportingOverflow(value.rawValue)
            total = overflow ? Int64.max : next
        }
        return ByteCount(total)
    }
}

public protocol ExpertTierOwnershipQuery: Sendable {
    func holds(layer: Int, expert: Int) -> Bool
}

public struct ExchangeSlotRing: Sendable, Equatable {
    private var freeSparesByClass: [[Int]]
    public private(set) var rotatedCount = 0
    public private(set) var avoidedMemcpyBytes: Int64 = 0

    public init(sparesByClass: [[Int]]) {
        self.freeSparesByClass = sparesByClass
    }

    public func spareCount(sizeClass: Int) -> Int {
        freeSparesByClass.indices.contains(sizeClass) ? freeSparesByClass[sizeClass].count : 0
    }

    public mutating func rotate(
        sizeClass: Int,
        incomingSlot: Int,
        evictedSlot: Int,
        payloadBytes: Int = 0
    ) -> Int {
        guard freeSparesByClass.indices.contains(sizeClass),
              !freeSparesByClass[sizeClass].isEmpty
        else { return -1 }
        let nextSpare = freeSparesByClass[sizeClass].removeFirst()
        freeSparesByClass[sizeClass].append(incomingSlot)
        rotatedCount += 1
        if payloadBytes > 0 { avoidedMemcpyBytes += Int64(payloadBytes) }
        _ = evictedSlot
        return nextSpare
    }
}

public struct TwoTierExpertCacheCore: Sendable, Equatable {
    public enum Tier: Sendable, Equatable {
        case gpu(slot: Int)
        case ram(slot: Int)
    }

    public struct Promotion: Sendable, Equatable {
        public let expert: Int
        public let ramSlot: Int
        public let gpuSlot: Int

        public init(expert: Int, ramSlot: Int, gpuSlot: Int) {
            (self.expert, self.ramSlot, self.gpuSlot) = (expert, ramSlot, gpuSlot)
        }
    }

    public struct Demotion: Sendable, Equatable {
        public let expert: Int
        public let gpuSlot: Int
        public let ramSlot: Int

        public init(expert: Int, gpuSlot: Int, ramSlot: Int) {
            (self.expert, self.gpuSlot, self.ramSlot) = (expert, gpuSlot, ramSlot)
        }
    }

    public struct StepDecision: Sendable, Equatable {
        public var gpuSlots: [Int] = []
        public var ramPromotions: [Promotion] = []
        public var diskLoads: [ExpertSlotTable.Load] = []
        public var demotionsToRAM: [Demotion] = []
        public var gpuHits = 0
        public var ramHits = 0
        public var diskMisses = 0
        public var gpuEvictions = 0
        public var ramEvictions = 0
    }

    public let gpuCapacity: Int
    public let ramCapacity: Int
    public let evictionPolicy: ExpertEvictionPolicy
    private var gpuTable: ExpertSlotTable
    private var ramTable: ExpertSlotTable
    public private(set) var totalGPUHits = 0
    public private(set) var totalRAMHits = 0
    public private(set) var totalDiskMisses = 0
    public private(set) var totalRAMPromotions = 0
    public private(set) var totalDemotionsToRAM = 0

    public init(gpuSlots: Int, ramSlots: Int, evictionPolicy: ExpertEvictionPolicy = .frequencyDecayLRU) {
        self.gpuCapacity = max(0, gpuSlots)
        self.ramCapacity = max(0, ramSlots)
        self.evictionPolicy = evictionPolicy
        self.gpuTable = ExpertSlotTable(slots: self.gpuCapacity, evictionPolicy: evictionPolicy)
        self.ramTable = ExpertSlotTable(slots: self.ramCapacity, evictionPolicy: evictionPolicy)
    }

    public func tier(of expert: Int) -> Tier? {
        if let slot = gpuTable.slot(of: expert) { return .gpu(slot: slot) }
        if let slot = ramTable.slot(of: expert) { return .ram(slot: slot) }
        return nil
    }

    public var gpuResidentCount: Int { gpuTable.residentCount }
    public var ramResidentCount: Int { ramTable.residentCount }

    public mutating func step(
        _ experts: [Int],
        layer: Int = 0,
        peerOwnership: (any ExpertTierOwnershipQuery)? = nil
    ) -> StepDecision? {
        guard experts.count <= gpuCapacity, Set(experts).count == experts.count else { return nil }
        let priorGPUBySlot = snapshotResidents(in: gpuTable)
        let priorRAMSlotByExpert = Dictionary(uniqueKeysWithValues: experts.compactMap { id in
            ramTable.slot(of: id).map { (id, $0) }
        })
        let allowed = peerOwnership.map { query in
            experts.filter { gpuTable.slot(of: $0) != nil || !query.holds(layer: layer, expert: $0) }
        } ?? experts
        guard let placed = gpuTable.place(allowed) else { return nil }
        var decision = StepDecision()
        decision.gpuSlots = placed.slots
        decision.gpuEvictions = placed.evictions
        var newlyLoaded: Set<Int> = []
        for load in placed.loads {
            newlyLoaded.insert(load.expert)
            if let ramSlot = priorRAMSlotByExpert[load.expert] {
                _ = ramTable.remove(load.expert)
                decision.ramPromotions.append(Promotion(expert: load.expert, ramSlot: ramSlot, gpuSlot: load.slot))
                decision.ramHits += 1
                totalRAMHits += 1
                totalRAMPromotions += 1
            } else {
                decision.diskLoads.append(load)
                decision.diskMisses += 1
                totalDiskMisses += 1
            }
            if let victim = priorGPUBySlot[load.slot], victim != load.expert, ramCapacity > 0 {
                if let demoted = ramTable.place([victim]), let ramSlot = demoted.slots.first {
                    decision.demotionsToRAM.append(Demotion(expert: victim, gpuSlot: load.slot, ramSlot: ramSlot))
                    decision.ramEvictions += demoted.evictions
                    totalDemotionsToRAM += 1
                }
            }
        }
        decision.gpuHits = allowed.count - newlyLoaded.count
        totalGPUHits += decision.gpuHits
        return decision
    }

    private func snapshotResidents(in table: ExpertSlotTable) -> [Int: Int] {
        var map: [Int: Int] = [:]
        for expert in table.residents {
            if let slot = table.slot(of: expert) {
                map[slot] = expert
            }
        }
        return map
    }
}

public enum Qwen4HyperConnectionPrecisionPolicy {
    public static let minimumSub4BitPackBits = 8

    private static let hyperConnectionRoots = [
        "attn_hyper_connection",
        "mlp_hyper_connection",
        "hyper_connection_mixer",
    ]

    private static let projectionLeaves: Set<Substring> = [
        "input_mix_weight_down",
        "input_mix_weight_up",
        "block_inject_weight",
        "res_proj",
    ]

    public static func isHyperConnectionProjectionPath(_ path: String) -> Bool {
        let clean = path.hasSuffix(".weight") ? String(path.dropLast(".weight".count)) : path
        guard hyperConnectionRoots.contains(where: { clean.contains($0) }) else { return false }
        guard let leaf = clean.split(separator: ".").last else { return false }
        return projectionLeaves.contains(leaf)
    }

    public static func effectiveBits(forPath path: String, packBits: Int) -> Int {
        guard packBits > 0, packBits < 4, isHyperConnectionProjectionPath(path) else { return packBits }
        return minimumSub4BitPackBits
    }
}
