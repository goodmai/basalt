import BasaltCore
import Foundation
import MLX

struct RotatedExchangeState: Sendable, Equatable {
    var ring: ExchangeSlotRing
    let sizeClassOfModule: [Int]
    let payloadBytesOfClass: [Int]
    var gpuDescriptors: [[Int]]
    var ramDescriptors: [[Int]]

    init(
        layouts: [ExpertLayout],
        gpuSlots: [Int],
        ramSlots: [Int],
        sparesPerSizeClass: Int = 4
    ) {
        let distinctBytes = Array(Set(layouts.map { max(1, Int($0.expertBytes.rawValue)) })).sorted()
        var classByBytes: [Int: Int] = [:]
        for (idx, bytes) in distinctBytes.enumerated() { classByBytes[bytes] = idx }
        self.payloadBytesOfClass = distinctBytes
        self.sizeClassOfModule = layouts.map { classByBytes[max(1, Int($0.expertBytes.rawValue))] ?? 0 }

        var gpuDesc: [[Int]] = []
        var ramDesc: [[Int]] = []
        for idx in layouts.indices {
            let gCount = max(0, gpuSlots[idx])
            let rCount = max(0, ramSlots[idx])
            gpuDesc.append(Array(0 ..< gCount))
            ramDesc.append(Array(gCount ..< (gCount + rCount)))
        }
        self.gpuDescriptors = gpuDesc
        self.ramDescriptors = ramDesc

        let spares = max(1, sparesPerSizeClass)
        let baseOffset = (gpuSlots.max() ?? 0) + (ramSlots.max() ?? 0)
        var sparesByClass: [[Int]] = []
        for cls in distinctBytes.indices {
            let start = baseOffset + cls * spares
            sparesByClass.append(Array(start ..< (start + spares)))
        }
        self.ring = ExchangeSlotRing(sparesByClass: sparesByClass)
    }

    var distinctSizeClassCount: Int { payloadBytesOfClass.count }

    mutating func rotateSwap(module: Int, gpuSlot: Int, ramSlot: Int, demoteSlot: Int) -> Bool {
        guard module >= 0, module < sizeClassOfModule.count,
              gpuSlot >= 0, gpuSlot < gpuDescriptors[module].count,
              ramSlot >= 0, ramSlot < ramDescriptors[module].count,
              demoteSlot >= 0, demoteSlot < ramDescriptors[module].count
        else { return false }
        let cls = sizeClassOfModule[module]
        let bytes = payloadBytesOfClass[cls]
        let incomingPhysical = ramDescriptors[module][ramSlot]
        let evictedPhysical = gpuDescriptors[module][gpuSlot]
        let nextSpare = ring.rotate(sizeClass: cls, incomingSlot: evictedPhysical, evictedSlot: evictedPhysical, payloadBytes: bytes)
        guard nextSpare >= 0 else { return false }
        gpuDescriptors[module][gpuSlot] = incomingPhysical
        if demoteSlot == ramSlot {
            ramDescriptors[module][ramSlot] = evictedPhysical
        } else {
            ramDescriptors[module][demoteSlot] = evictedPhysical
            ramDescriptors[module][ramSlot] = nextSpare
        }
        return true
    }

    mutating func rotateRAMToGPU(module: Int, ramSlot: Int, gpuSlot: Int) -> Bool {
        guard module >= 0, module < sizeClassOfModule.count,
              gpuSlot >= 0, gpuSlot < gpuDescriptors[module].count,
              ramSlot >= 0, ramSlot < ramDescriptors[module].count
        else { return false }
        let cls = sizeClassOfModule[module]
        let bytes = payloadBytesOfClass[cls]
        let incoming = ramDescriptors[module][ramSlot]
        let oldGPU = gpuDescriptors[module][gpuSlot]
        let nextSpare = ring.rotate(sizeClass: cls, incomingSlot: oldGPU, evictedSlot: oldGPU, payloadBytes: bytes)
        guard nextSpare >= 0 else { return false }
        gpuDescriptors[module][gpuSlot] = incoming
        ramDescriptors[module][ramSlot] = nextSpare
        return true
    }

    mutating func rotateGPUToRAM(module: Int, gpuSlot: Int, ramSlot: Int) -> Bool {
        guard module >= 0, module < sizeClassOfModule.count,
              gpuSlot >= 0, gpuSlot < gpuDescriptors[module].count,
              ramSlot >= 0, ramSlot < ramDescriptors[module].count
        else { return false }
        let cls = sizeClassOfModule[module]
        let bytes = payloadBytesOfClass[cls]
        let oldGPU = gpuDescriptors[module][gpuSlot]
        let oldRAM = ramDescriptors[module][ramSlot]
        let nextSpare = ring.rotate(sizeClass: cls, incomingSlot: oldRAM, evictedSlot: oldGPU, payloadBytes: bytes)
        guard nextSpare >= 0 else { return false }
        ramDescriptors[module][ramSlot] = oldGPU
        gpuDescriptors[module][gpuSlot] = nextSpare
        return true
    }
}

extension ExpertStore {
    func enableExchangeRotation(sparesPerSizeClass: Int = 4) {
        let gpuCounts = (0 ..< modules.count).map { modules[$0].table.capacity }
        let ramCounts = (0 ..< modules.count).map { $0 < ramTiers.count ? ramTiers[$0].table.capacity : 0 }
        rotatedExchangeState = RotatedExchangeState(
            layouts: layouts,
            gpuSlots: gpuCounts,
            ramSlots: ramCounts,
            sparesPerSizeClass: sparesPerSizeClass
        )
    }

    func rotateExchangeBetweenTiers(module: Int, gpuSlot: Int, ramSlot: Int, demoteSlot: Int) -> Bool {
        guard var state = rotatedExchangeState else { return false }
        let ok = state.rotateSwap(module: module, gpuSlot: gpuSlot, ramSlot: ramSlot, demoteSlot: demoteSlot)
        rotatedExchangeState = state
        return ok
    }

    func rotateRAMToGPU(module: Int, ramSlot: Int, gpuSlot: Int) -> Bool {
        guard var state = rotatedExchangeState else { return false }
        let ok = state.rotateRAMToGPU(module: module, ramSlot: ramSlot, gpuSlot: gpuSlot)
        rotatedExchangeState = state
        return ok
    }

    func rotateGPUToRAM(module: Int, gpuSlot: Int, ramSlot: Int) -> Bool {
        guard var state = rotatedExchangeState else { return false }
        let ok = state.rotateGPUToRAM(module: module, gpuSlot: gpuSlot, ramSlot: ramSlot)
        rotatedExchangeState = state
        return ok
    }
}

struct UnifiedUMASlabPool: ~Copyable {
    let tensor: ExpertTensor
    let gpuSlots: Int
    let ramSlots: Int
    let spareSlots: Int
    var cache: TwoTierExpertCacheCore
    var poolBuffer: SlotBuffer
    var gpuSlotMap: [Int]
    var ramSlotMap: [Int]
    var ring: ExchangeSlotRing
    private(set) var diskReadsCount = 0
    private(set) var rotatedExchangeCount = 0
    private(set) var avoidedMemcpyBytes: Int64 = 0

    init(
        tensor: ExpertTensor,
        gpuSlots: Int,
        ramSlots: Int,
        spareSlots: Int = 2,
        evictionPolicy: ExpertEvictionPolicy = .lru
    ) throws(BasaltError) {
        let g = max(1, gpuSlots)
        let r = max(0, ramSlots)
        let s = max(1, spareSlots)
        self.tensor = tensor
        self.gpuSlots = g
        self.ramSlots = r
        self.spareSlots = s
        self.cache = TwoTierExpertCacheCore(gpuSlots: g, ramSlots: r, evictionPolicy: evictionPolicy)
        self.poolBuffer = try SlotBuffer(slots: g + r + s, tensor: tensor)
        self.gpuSlotMap = Array(0 ..< g)
        self.ramSlotMap = Array(g ..< (g + r))
        self.ring = ExchangeSlotRing(sparesByClass: [Array((g + r) ..< (g + r + s))])
    }

    mutating func fetchZeroMemcpy(
        experts: [Int],
        descriptors: [Int32],
        peerOwnership: (any ExpertTierOwnershipQuery)? = nil
    ) throws(BasaltError) -> TwoTierExpertCacheCore.StepDecision {
        guard let decision = cache.step(experts, peerOwnership: peerOwnership) else {
            throw .inferenceError("unified UMA pool: requested \(experts.count) experts exceeds GPU capacity \(gpuSlots)")
        }
        var recycledRAMSlots: [Int: Int] = [:]
        for promo in decision.ramPromotions {
            let physicalRAM = ramSlotMap[promo.ramSlot]
            let physicalOldGPU = gpuSlotMap[promo.gpuSlot]
            gpuSlotMap[promo.gpuSlot] = physicalRAM
            recycledRAMSlots[promo.ramSlot] = physicalOldGPU
            rotatedExchangeCount += 1
            avoidedMemcpyBytes += Int64(tensor.expertBytes)
        }
        for demotion in decision.demotionsToRAM {
            if let oldFromSwap = recycledRAMSlots.removeValue(forKey: demotion.ramSlot) {
                ramSlotMap[demotion.ramSlot] = oldFromSwap
                continue
            }
            let evictedPhysical = gpuSlotMap[demotion.gpuSlot]
            let displacedRAM = ramSlotMap[demotion.ramSlot]
            let nextSpare = ring.rotate(
                sizeClass: 0,
                incomingSlot: displacedRAM,
                evictedSlot: evictedPhysical,
                payloadBytes: tensor.expertBytes
            )
            if nextSpare >= 0 {
                gpuSlotMap[demotion.gpuSlot] = nextSpare
                ramSlotMap[demotion.ramSlot] = evictedPhysical
                rotatedExchangeCount += 1
                avoidedMemcpyBytes += Int64(tensor.expertBytes)
            }
        }
        for (ramSlot, oldGPUPhysical) in recycledRAMSlots {
            ramSlotMap[ramSlot] = oldGPUPhysical
        }
        for load in decision.diskLoads {
            let loc = try tensor.checkedLocation64(expert: load.expert)
            let physicalSlot = gpuSlotMap[load.slot]
            let dst = UnsafeMutableRawBufferPointer(start: poolBuffer.destination(slot: physicalSlot), count: tensor.expertBytes)
            let read = try ExpertReader.pread64(descriptors[loc.file], into: dst, at: loc.offset)
            guard read == tensor.expertBytes else {
                throw .inferenceError("unified UMA pool: short pread \(read) of \(tensor.expertBytes)")
            }
            diskReadsCount += 1
        }
        return decision
    }

    func physicalGPUSlot(for logicalSlot: Int) -> Int {
        gpuSlotMap[logicalSlot]
    }
}
