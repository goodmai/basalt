import BasaltCore
import Darwin
import Foundation
import MLX

struct PromptScratchAllocation: Equatable {
    let pointerAddress: UInt
    let byteCount: Int64
    let isAliased: Bool
    let heldSlotCount: Int

    var pointer: UnsafeMutableRawPointer? {
        UnsafeMutableRawPointer(bitPattern: pointerAddress)
    }
}

final class PooledExpertArena {
    struct SlotRecord {
        var layer: Int = -1
        var expert: Int = -1
        var prev: Int = -1
        var next: Int = -1
        var isPrefetch: Bool = false
        var mode: ExpertIOMode = .initialFill
        var retired: Bool = false
    }

    struct ClassPool {
        let id: Int
        let pageCount: Int
        let baseSlot: Int
        var slotCount: Int
        var head: Int = -1
        var tail: Int = -1

        var slotBytes: Int { pageCount * ExpertSizeClassPlanner.defaultPageSize }
    }

    private struct ChunkMapping {
        let pointer: UnsafeMutableRawPointer
        let byteCount: Int
        let array: MLXArray
    }

    let layerCount: Int
    let expertsPerLayer: Int
    let expertStride: Int
    let classes: [ExpertSizeClassPlanner.SizeClass]
    let layerToClass: [Int]
    private(set) var classPools: [ClassPool]
    private(set) var slots: [SlotRecord]
    private(set) var slotCodes: [ArenaSlotCode]
    private(set) var slotHostAddresses: [UInt]
    private(set) var whereMap: [Int]
    private(set) var smapHost: [UInt32]
    private(set) var fenceTracker: SlotFenceTracker
    private var chunks: [ChunkMapping] = []
    private(set) var smapArray: MLXArray
    private(set) var regionSlots: [Int] = []
    private var regionPointer: UnsafeMutableRawPointer?
    private(set) var regionBytes: Int64 = 0
    private(set) var standaloneRegionBytes: Int64 = 0
    private(set) var regionHeld: Bool = false

    init?(
        layerBytes: [Int],
        expertsPerLayer: Int,
        budgetBytes: Int64,
        minSlots: Int = 64,
        maxWaste: Double = ExpertSizeClassPlanner.defaultMaxWaste,
        maxChunkBytes: Int64 = 8_589_934_592,
        fenceLag: UInt64 = 0
    ) {
        guard !layerBytes.isEmpty, expertsPerLayer > 0, budgetBytes > 0 else { return nil }
        let builtClasses = ExpertSizeClassPlanner.build(layerBytes: layerBytes, maxWaste: maxWaste)
        guard !builtClasses.isEmpty else { return nil }
        let mapping = Self.mapLayerClasses(classes: builtClasses, layerCount: layerBytes.count, expertsPerLayer: expertsPerLayer)
        let slotCounts = Self.computeSlotCounts(
            classes: builtClasses,
            layerCount: layerBytes.count,
            expertsPerLayer: expertsPerLayer,
            activePerClass: mapping.activePerClass,
            minSlots: minSlots,
            budgetBytes: budgetBytes
        )
        guard let chunkPlan = ExpertSizeClassPlanner.planChunks(
            classes: builtClasses,
            slotCounts: slotCounts,
            maxChunkBytes: maxChunkBytes
        ), !chunkPlan.chunkByteSizes.isEmpty,
              let mappedChunks = Self.allocateMappedChunks(chunkPlan.chunkByteSizes) else { return nil }

        self.layerCount = layerBytes.count
        self.expertsPerLayer = expertsPerLayer
        self.expertStride = max(512, expertsPerLayer)
        self.classes = builtClasses
        self.layerToClass = mapping.layerToClass
        self.chunks = mappedChunks
        self.slotCodes = chunkPlan.slotCodes
        self.fenceTracker = SlotFenceTracker(slotCount: chunkPlan.totalSlots, fenceLag: fenceLag)
        self.whereMap = [Int](repeating: -1, count: layerBytes.count * self.expertStride)
        self.smapHost = [UInt32](repeating: ArenaSlotCode.empty.rawValue, count: layerBytes.count * self.expertStride)
        self.smapArray = MLXArray(self.smapHost, [layerBytes.count * self.expertStride])
        self.slotHostAddresses = Self.buildHostAddresses(codes: chunkPlan.slotCodes, chunks: mappedChunks)
        let builtPools = Self.buildClassPools(classes: builtClasses, chunkPlan: chunkPlan)
        self.slots = builtPools.slots
        self.classPools = builtPools.pools
    }

    private static func mapLayerClasses(
        classes: [ExpertSizeClassPlanner.SizeClass],
        layerCount: Int,
        expertsPerLayer: Int
    ) -> (layerToClass: [Int], activePerClass: [Int]) {
        var l2c = [Int](repeating: 0, count: layerCount)
        var active = [Int](repeating: 0, count: classes.count)
        for cls in classes {
            for layer in cls.layers {
                l2c[layer] = cls.id
                active[cls.id] += expertsPerLayer
            }
        }
        return (l2c, active)
    }

    private static func computeSlotCounts(
        classes: [ExpertSizeClassPlanner.SizeClass],
        layerCount: Int,
        expertsPerLayer: Int,
        activePerClass: [Int],
        minSlots: Int,
        budgetBytes: Int64
    ) -> [Int] {
        var ranked: [Int] = []
        ranked.reserveCapacity(layerCount * expertsPerLayer)
        for _ in 0 ..< expertsPerLayer {
            for layer in 0 ..< layerCount { ranked.append(layer) }
        }
        return ExpertSizeClassPlanner.allocateSlotCounts(
            classes: classes,
            rankedLayers: ranked,
            activeExpertsPerClass: activePerClass,
            minSlots: minSlots,
            budgetBytes: budgetBytes
        )
    }

    private static func allocateMappedChunks(_ sizes: [Int64]) -> [ChunkMapping]? {
        var mapped: [ChunkMapping] = []
        mapped.reserveCapacity(sizes.count)
        for bytes in sizes {
            let aligned = max(ExpertSizeClassPlanner.defaultPageSize, Int(bytes))
            let raw = Darwin.mmap(nil, aligned, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0)
            guard raw != MAP_FAILED, let ptr = raw else {
                for existing in mapped { _ = Darwin.munmap(existing.pointer, existing.byteCount) }
                return nil
            }
            let array = MLXArray(rawPointer: ptr, [aligned], dtype: .uint8) { _ = Darwin.munmap(ptr, aligned) }
            mapped.append(ChunkMapping(pointer: ptr, byteCount: aligned, array: array))
        }
        return mapped
    }

    private static func buildHostAddresses(codes: [ArenaSlotCode], chunks: [ChunkMapping]) -> [UInt] {
        codes.map { code in
            let ptr = chunks[code.chunkIndex].pointer + code.pageOffset16KiB * ExpertSizeClassPlanner.defaultPageSize
            return UInt(bitPattern: ptr)
        }
    }

    private static func buildClassPools(
        classes: [ExpertSizeClassPlanner.SizeClass],
        chunkPlan: ExpertSizeClassPlanner.ChunkPlan
    ) -> (pools: [ClassPool], slots: [SlotRecord]) {
        var slotRecords = [SlotRecord](repeating: SlotRecord(), count: chunkPlan.totalSlots)
        var pools: [ClassPool] = []
        for idx in classes.indices {
            let base = chunkPlan.classBaseSlots[idx]
            let count = chunkPlan.classSlotCounts[idx]
            for s in base ..< base + count {
                slotRecords[s].prev = s == base ? -1 : s - 1
                slotRecords[s].next = s + 1 == base + count ? -1 : s + 1
            }
            pools.append(ClassPool(
                id: idx,
                pageCount: classes[idx].pageCount,
                baseSlot: base,
                slotCount: count,
                head: count > 0 ? base : -1,
                tail: count > 0 ? base + count - 1 : -1
            ))
        }
        return (pools, slotRecords)
    }

    deinit {
        if standaloneRegionBytes > 0, let ptr = regionPointer {
            _ = Darwin.munmap(ptr, Int(standaloneRegionBytes))
        }
    }

    var chunkCount: Int { chunks.count }
    var totalSlotCount: Int { slots.count }
    var totalArenaBytes: Int64 { chunks.reduce(0) { $0 + Int64($1.byteCount) } }

    func chunkArrays() -> [MLXArray] { chunks.map(\.array) }

    func hostPointer(slot: Int) -> UnsafeMutableRawPointer? {
        guard slot >= 0, slot < slotHostAddresses.count else { return nil }
        return UnsafeMutableRawPointer(bitPattern: slotHostAddresses[slot])
    }

    func classIndex(ofSlot slot: Int) -> Int {
        for idx in classPools.indices {
            let pool = classPools[idx]
            if slot >= pool.baseSlot && slot < pool.baseSlot + pool.slotCount { return idx }
        }
        return 0
    }

    func reservedSlot(layer: Int, expert: Int) -> Int? {
        let key = layer * expertStride + expert
        guard key >= 0, key < whereMap.count else { return nil }
        let s = whereMap[key]
        return s >= 0 ? s : nil
    }

    func publishedCode(layer: Int, expert: Int) -> ArenaSlotCode {
        let key = layer * expertStride + expert
        guard key >= 0, key < smapHost.count else { return .empty }
        return ArenaSlotCode(rawValue: smapHost[key])
    }
}

extension PooledExpertArena {
    func setFenceLag(_ lag: UInt64) {
        fenceTracker.fenceLag = lag
    }

    func advanceHandshake() {
        fenceTracker.advanceHandshake()
    }

    func pin(layer: Int, expert: Int) {
        if let slot = reservedSlot(layer: layer, expert: expert) {
            fenceTracker.pin(slot: slot)
        }
    }

    func reserveSlot(
        layer: Int,
        expert: Int,
        isPrefetch: Bool,
        mode: ExpertIOMode
    ) -> Int? {
        if let existing = reservedSlot(layer: layer, expert: expert) {
            fenceTracker.pin(slot: existing)
            lruMoveToFront(existing)
            return existing
        }
        let ci = layerToClass[layer]
        guard let victimSlot = selectVictim(classIndex: ci) else { return nil }
        let key = layer * expertStride + expert
        whereMap[key] = victimSlot
        slots[victimSlot].layer = layer
        slots[victimSlot].expert = expert
        slots[victimSlot].isPrefetch = isPrefetch
        slots[victimSlot].mode = mode
        fenceTracker.setIOState(slot: victimSlot, state: .queued)
        fenceTracker.pin(slot: victimSlot)
        if isPrefetch {
            lruMoveToBack(victimSlot)
        } else {
            lruMoveToFront(victimSlot)
        }
        return victimSlot
    }

    func publishCompletion(slot: Int) {
        guard slot >= 0, slot < slots.count else { return }
        let layer = slots[slot].layer
        let expert = slots[slot].expert
        fenceTracker.setIOState(slot: slot, state: .idle)
        guard layer >= 0, expert >= 0 else { return }
        let key = layer * expertStride + expert
        guard key >= 0, key < smapHost.count, whereMap[key] == slot else { return }
        smapHost[key] = slotCodes[slot].rawValue
        smapArray = MLXArray(smapHost, [smapHost.count])
    }

    func releaseCancelledPrefetch(slot: Int) {
        guard slot >= 0, slot < slots.count else { return }
        let layer = slots[slot].layer
        let expert = slots[slot].expert
        if layer >= 0, expert >= 0 {
            let key = layer * expertStride + expert
            if whereMap[key] == slot { whereMap[key] = -1 }
            smapHost[key] = ArenaSlotCode.empty.rawValue
        }
        slots[slot].layer = -1
        slots[slot].expert = -1
        slots[slot].isPrefetch = false
        fenceTracker.setIOState(slot: slot, state: .idle)
        lruMoveToBack(slot)
    }

    func retireUnfilledSlot(_ slot: Int) {
        guard slot >= 0, slot < slots.count, !slots[slot].retired else { return }
        lruUnlink(slot)
        slots[slot].retired = true
        fenceTracker.setIOState(slot: slot, state: .idle)
    }

    private func selectVictim(classIndex ci: Int) -> Int? {
        var cursor = classPools[ci].tail
        while cursor >= 0 {
            if !slots[cursor].retired && fenceTracker.isEvictable(slot: cursor) {
                if slots[cursor].layer >= 0, slots[cursor].expert >= 0 {
                    let oldKey = slots[cursor].layer * expertStride + slots[cursor].expert
                    whereMap[oldKey] = -1
                    smapHost[oldKey] = ArenaSlotCode.empty.rawValue
                }
                slots[cursor].layer = -1
                slots[cursor].expert = -1
                return cursor
            }
            cursor = slots[cursor].prev
        }
        return nil
    }

    private func lruUnlink(_ s: Int) {
        let ci = classIndex(ofSlot: s)
        let prev = slots[s].prev
        let next = slots[s].next
        if prev >= 0 { slots[prev].next = next } else if classPools[ci].head == s { classPools[ci].head = next }
        if next >= 0 { slots[next].prev = prev } else if classPools[ci].tail == s { classPools[ci].tail = prev }
        slots[s].prev = -1
        slots[s].next = -1
    }

    private func lruMoveToFront(_ s: Int) {
        lruUnlink(s)
        let ci = classIndex(ofSlot: s)
        let oldHead = classPools[ci].head
        slots[s].next = oldHead
        slots[s].prev = -1
        if oldHead >= 0 { slots[oldHead].prev = s }
        classPools[ci].head = s
        if classPools[ci].tail < 0 { classPools[ci].tail = s }
    }

    private func lruMoveToBack(_ s: Int) {
        lruUnlink(s)
        let ci = classIndex(ofSlot: s)
        let oldTail = classPools[ci].tail
        slots[s].prev = oldTail
        slots[s].next = -1
        if oldTail >= 0 { slots[oldTail].next = s }
        classPools[ci].tail = s
        if classPools[ci].head < 0 { classPools[ci].head = s }
    }
}

extension PooledExpertArena {
    func borrowRegion(bytes: Int64, forceStandalone: Bool = false) -> PromptScratchAllocation? {
        let page = Int64(ExpertSizeClassPlanner.defaultPageSize)
        let aligned = max(page, ((max(1, bytes) + page - 1) / page) * page)
        if !forceStandalone {
            for chunk in chunks.reversed() {
                if Int64(chunk.byteCount) < aligned + (64 << 20) { continue }
                let chunkEnd = chunk.pointer + chunk.byteCount
                let lo = chunkEnd - Int(aligned)
                let loAddr = UInt(bitPattern: lo)
                let endAddr = UInt(bitPattern: chunkEnd)
                var overlapping: [Int] = []
                var stolen = [Int](repeating: 0, count: classPools.count)
                for s in 0 ..< slots.count {
                    let h = slotHostAddresses[s]
                    let ci = classIndex(ofSlot: s)
                    let sz = UInt(classPools[ci].slotBytes)
                    if h + sz > loAddr && h < endAddr {
                        overlapping.append(s)
                        stolen[ci] += 1
                    }
                }
                let tight = classPools.indices.contains { ci in
                    classPools[ci].slotCount > 0 && (classPools[ci].slotCount - stolen[ci]) < expertsPerLayer
                }
                if !tight {
                    if standaloneRegionBytes > 0, let old = regionPointer {
                        _ = Darwin.munmap(old, Int(standaloneRegionBytes))
                    }
                    regionSlots = overlapping
                    regionPointer = lo
                    regionBytes = aligned
                    standaloneRegionBytes = 0
                    holdRegion(true)
                    return PromptScratchAllocation(
                        pointerAddress: UInt(bitPattern: lo),
                        byteCount: aligned,
                        isAliased: true,
                        heldSlotCount: overlapping.count
                    )
                }
            }
        }
        return allocateStandaloneRegion(alignedBytes: aligned)
    }

    private func allocateStandaloneRegion(alignedBytes: Int64) -> PromptScratchAllocation? {
        if standaloneRegionBytes > 0, let old = regionPointer {
            _ = Darwin.munmap(old, Int(standaloneRegionBytes))
        }
        let raw = Darwin.mmap(nil, Int(alignedBytes), PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0)
        guard raw != MAP_FAILED, let ptr = raw else { return nil }
        regionSlots = []
        regionPointer = ptr
        regionBytes = 0
        standaloneRegionBytes = alignedBytes
        holdRegion(true)
        return PromptScratchAllocation(
            pointerAddress: UInt(bitPattern: ptr),
            byteCount: alignedBytes,
            isAliased: false,
            heldSlotCount: 0
        )
    }

    func holdRegion(_ hold: Bool) {
        regionHeld = hold
        if hold {
            if standaloneRegionBytes > 0, let ptr = regionPointer {
                _ = Darwin.madvise(ptr, Int(standaloneRegionBytes), MADV_FREE_REUSE)
            }
            for s in regionSlots {
                lruUnlink(s)
                if slots[s].layer >= 0, slots[s].expert >= 0 {
                    let key = slots[s].layer * expertStride + slots[s].expert
                    whereMap[key] = -1
                    smapHost[key] = ArenaSlotCode.empty.rawValue
                }
                slots[s].layer = -1
                slots[s].expert = -1
                slots[s].isPrefetch = false
                fenceTracker.setIOState(slot: s, state: .heldForPrefill)
            }
            if regionBytes > 0, let ptr = regionPointer {
                memset(ptr, 0, Int(regionBytes))
            }
        } else {
            for s in regionSlots {
                fenceTracker.setIOState(slot: s, state: .idle)
                if !slots[s].retired { lruMoveToBack(s) }
            }
            if standaloneRegionBytes > 0, let ptr = regionPointer {
                if Darwin.madvise(ptr, Int(standaloneRegionBytes), MADV_FREE_REUSABLE) != 0 {
                    _ = Darwin.madvise(ptr, Int(standaloneRegionBytes), MADV_FREE)
                }
            }
        }
    }

    func releaseRegion() {
        holdRegion(false)
    }
}

extension PooledExpertArena {
    func checkInvariants() -> String? {
        var seen = [Int](repeating: -1, count: slots.count)
        for layer in 0 ..< layerCount {
            for expert in 0 ..< expertsPerLayer {
                let key = layer * expertStride + expert
                let s = whereMap[key]
                if s < 0 {
                    if smapHost[key] != ArenaSlotCode.empty.rawValue {
                        return "smap(\(layer),\(expert)) is populated while whereMap is empty"
                    }
                    continue
                }
                guard s < slots.count else { return "whereMap points outside arena" }
                if seen[s] >= 0 { return "slot \(s) claimed by two experts" }
                seen[s] = key
                if slots[s].layer != layer || slots[s].expert != expert {
                    return "slot \(s) holds (\(slots[s].layer),\(slots[s].expert)) instead of (\(layer),\(expert))"
                }
                if fenceTracker.ioState(of: s) != .idle {
                    return "slot \(s) is not quiescent (ioState=\(fenceTracker.ioState(of: s)))"
                }
                if smapHost[key] != slotCodes[s].rawValue {
                    return "smap(\(layer),\(expert)) does not match slot \(s) code"
                }
                if classIndex(ofSlot: s) != layerToClass[layer] {
                    return "slot \(s) belongs to wrong size class for layer \(layer)"
                }
            }
        }
        return checkClassLRUInvariants()
    }

    private func checkClassLRUInvariants() -> String? {
        for ci in classPools.indices {
            let pool = classPools[ci]
            var count = 0
            var prev = -1
            var cursor = pool.head
            while cursor >= 0 {
                if slots[cursor].prev != prev { return "class \(ci) LRU prev pointer broken at \(cursor)" }
                if classIndex(ofSlot: cursor) != ci { return "class \(ci) LRU contains foreign slot \(cursor)" }
                prev = cursor
                count += 1
                if count > pool.slotCount { return "class \(ci) LRU has a cycle" }
                cursor = slots[cursor].next
            }
            if prev != pool.tail { return "class \(ci) LRU tail mismatch" }
        }
        return nil
    }
}
