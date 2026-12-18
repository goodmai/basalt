import BasaltCore
import Darwin
import Foundation
import MLX

struct RAMSlabBuffer: ~Copyable {
    let slots: Int
    let stride: Int
    private let pointer: UnsafeMutableRawPointer?
    private let allocationBytes: Int

    init(slots: Int, stride: Int) {
        self.slots = max(0, slots)
        self.stride = max(0, stride)
        guard self.slots > 0, self.stride > 0 else {
            self.pointer = nil
            self.allocationBytes = 0
            return
        }
        let padded = SlotBuffer.padded(self.slots * self.stride)
        self.allocationBytes = padded
        self.pointer = UnsafeMutableRawPointer.allocate(byteCount: padded, alignment: SlotBuffer.page)
    }

    var byteCount: Int { slots * stride }
    var isEmpty: Bool { pointer == nil }

    borrowing func address(slot: Int) -> UnsafeMutableRawPointer {
        precondition(slot >= 0 && slot < slots, "RAM slab slot \(slot) out of bounds 0..<\(slots)")
        return pointer! + slot * stride
    }

    deinit {
        pointer?.deallocate()
    }
}

struct TwoTierModuleSlabs: ~Copyable {
    let tensor: ExpertTensor
    var cache: TwoTierExpertCacheCore
    var gpuBuffer: SlotBuffer
    var ramBuffer: RAMSlabBuffer
    private(set) var diskReadsCount = 0
    private(set) var ramPromotionsCount = 0
    private(set) var ramDemotionsCount = 0

    init(
        tensor: ExpertTensor,
        gpuSlots: Int,
        ramSlots: Int,
        evictionPolicy: ExpertEvictionPolicy = .frequencyDecayLRU
    ) throws(BasaltError) {
        self.tensor = tensor
        self.cache = TwoTierExpertCacheCore(
            gpuSlots: gpuSlots,
            ramSlots: ramSlots,
            evictionPolicy: evictionPolicy
        )
        self.gpuBuffer = try SlotBuffer(slots: gpuSlots, tensor: tensor)
        self.ramBuffer = RAMSlabBuffer(slots: ramSlots, stride: tensor.expertBytes)
    }

    var protectedShieldBytes: ByteCount {
        ByteCount(Int64(gpuBuffer.byteCount) + Int64(ramBuffer.byteCount))
    }

    mutating func fetch(
        experts: [Int],
        descriptors: [Int32],
        layer: Int = 0,
        peerOwnership: (any ExpertTierOwnershipQuery)? = nil
    ) throws(BasaltError) -> TwoTierExpertCacheCore.StepDecision {
        guard let decision = cache.step(experts, layer: layer, peerOwnership: peerOwnership) else {
            throw .inferenceError("two-tier expert slabs: requested \(experts.count) experts exceeds GPU slot capacity \(cache.gpuCapacity)")
        }
        if !ramBuffer.isEmpty {
            let destinations = Set(decision.demotionsToRAM.map(\.ramSlot))
            var incoming: [Int: Data] = [:]
            for promo in decision.ramPromotions where destinations.contains(promo.ramSlot) {
                incoming[promo.ramSlot] = Data(bytes: ramBuffer.address(slot: promo.ramSlot), count: tensor.expertBytes)
            }
            for demotion in decision.demotionsToRAM {
                ramBuffer.address(slot: demotion.ramSlot).copyMemory(
                    from: gpuBuffer.destination(slot: demotion.gpuSlot),
                    byteCount: tensor.expertBytes
                )
                ramDemotionsCount += 1
            }
            for promo in decision.ramPromotions {
                let destination = gpuBuffer.destination(slot: promo.gpuSlot)
                if let saved = incoming[promo.ramSlot] {
                    saved.copyBytes(to: UnsafeMutableRawBufferPointer(start: destination, count: tensor.expertBytes))
                } else {
                    destination.copyMemory(from: ramBuffer.address(slot: promo.ramSlot), byteCount: tensor.expertBytes)
                }
                ramPromotionsCount += 1
            }
        }
        for load in decision.diskLoads {
            let loc = try tensor.checkedLocation64(expert: load.expert)
            guard loc.file >= 0, loc.file < descriptors.count else {
                throw .inferenceError("two-tier expert slabs: invalid file index \(loc.file)")
            }
            let dst = UnsafeMutableRawBufferPointer(
                start: gpuBuffer.destination(slot: load.slot),
                count: tensor.expertBytes
            )
            let read = try ExpertReader.pread64(descriptors[loc.file], into: dst, at: loc.offset)
            guard read == tensor.expertBytes else {
                throw .inferenceError("two-tier expert slabs: short pread \(read) of \(tensor.expertBytes) at \(loc.offset)")
            }
            diskReadsCount += 1
        }
        return decision
    }
}

extension ExpertTensor {
    func checkedLocation64(expert: Int) throws(BasaltError) -> (file: Int, offset: UInt64) {
        if let slices {
            guard expert >= 0, expert < slices.count else {
                throw .inferenceError("expert streaming: expert index \(expert) out of bounds 0..<\(slices.count)")
            }
            let slice = slices[expert]
            guard slice.offset >= 0 else {
                throw .inferenceError("expert streaming: negative slice offset \(slice.offset)")
            }
            return (slice.file, UInt64(slice.offset))
        }
        guard offset >= 0 else {
            throw .inferenceError("expert streaming: negative base offset \(offset)")
        }
        let byteOff = try CheckedOffset64.byteOffset(
            base: UInt64(offset),
            index: expert,
            strideBytes: expertBytes,
            context: "expert streaming"
        )
        return (file, byteOff)
    }
}

extension ExpertStore {
    var moESlabShieldBytes: ByteCount {
        max(slotBytes, wiredBytes)
    }

    func applyEvictionPolicy(_ policy: ExpertEvictionPolicy) throws(BasaltError) {
        guard evictionPolicy != policy else { return }
        evictionPolicy = policy
        drainAllInFlight()
        for index in 0 ..< modules.count {
            let cap = modules[index].table.capacity
            modules[index].table = ExpertSlotTable(slots: cap, evictionPolicy: policy)
        }
        gpuSlotMaps.invalidateAll()
        cacheMaskBank.invalidateAll()
        optimisticTracker.reset()
        rebuildRAMTiers()
    }

    func readBias(module: Int) -> MLXArray? {
        let layout = layouts[module]
        guard let tensor = layout.bias, layout.numExperts > 0, tensor.expertBytes > 0 else { return nil }
        let totalBytes = layout.numExperts * tensor.expertBytes
        let padded = SlotBuffer.padded(totalBytes)
        let pointer = UnsafeMutableRawPointer.allocate(byteCount: padded, alignment: SlotBuffer.page)
        let loadRequests = (0 ..< layout.numExperts).map { id -> ExpertReader.Request in
            let loc = tensor.location(expert: id)
            return ExpertReader.Request(
                descriptor: files[loc.file].fileDescriptor,
                offset: loc.offset,
                destination: pointer + id * tensor.expertBytes,
                count: tensor.expertBytes)
        }
        stats.bytesRead += ByteCount(Int64(totalBytes))
        ExpertReader.read(loadRequests)
        let flat = MLXArray(rawPointer: pointer, [padded], dtype: .uint8) { pointer.deallocate() }
        return flat[0 ..< totalBytes].view(dtype: tensor.dtype).reshaped([layout.numExperts] + tensor.shape)
    }
}

public enum NativeKernelRuntimeAudit {
    public static func refreshBackendStatus(registry: NativeKernelStatusRegistry = .shared) {
        let defaultDev = Device.defaultDevice()
        let isMetal = defaultDev.deviceType == .gpu
        let snapshot = registry.snapshot()
        registry.setBackend(
            metalActive: isMetal && snapshot.deviceName != "CPU",
            deviceName: isMetal ? snapshot.deviceName : "CPU",
            gpuArchitecture: isMetal ? snapshot.gpuArchitecture : "cpu"
        )
    }

    public static func recordFusedSDPADispatch(
        registry: NativeKernelStatusRegistry = .shared,
        fused: Bool = true,
        fallbackReason: String? = nil
    ) {
        if fused {
            registry.recordFusedSDPAHit()
        } else {
            registry.recordUnfusedSDPAFallback(reason: fallbackReason)
        }
    }
}
