import BasaltCore
import Darwin
import Foundation
import MLX

final class ElasticExpertSegment {
    let index: Int
    let slotRange: Range<Int>
    let byteCount: Int
    private var pointer: UnsafeMutableRawPointer?
    private(set) var isWired = false

    var isMapped: Bool { pointer != nil }

    init(index: Int, slotRange: Range<Int>, byteCount: Int) {
        self.index = index
        self.slotRange = slotRange
        self.byteCount = max(0, byteCount)
    }

    func map(wire: Bool = false) -> Bool {
        if pointer != nil { return true }
        let padded = SlotBuffer.padded(max(1, byteCount))
        let ptr = UnsafeMutableRawPointer.allocate(byteCount: padded, alignment: SlotBuffer.page)
        pointer = ptr
        if wire, byteCount > 0 {
            let aligned = (min(byteCount, padded) / SlotBuffer.page) * SlotBuffer.page
            if aligned > 0, Darwin.mlock(ptr, aligned) == 0 {
                isWired = true
            }
        }
        return true
    }

    func unmap() {
        guard let ptr = pointer else { return }
        if isWired, byteCount > 0 {
            let aligned = (byteCount / SlotBuffer.page) * SlotBuffer.page
            if aligned > 0 { _ = Darwin.munlock(ptr, aligned) }
            isWired = false
        }
        pointer = nil
        ptr.deallocate()
    }

    func baseAddress() -> UnsafeMutableRawPointer? {
        pointer
    }

    deinit {
        unmap()
    }
}

final class ElasticExpertArena {
    let segmentBytes: Int64
    let slotsPerSegment: Int
    let totalSlots: Int
    let floorSlots: Int
    let totalSegments: Int
    let minFloorSegments: Int
    private(set) var segments: [ElasticExpertSegment]
    private(set) var activeSegments: Int
    private(set) var evictedSnapshot: [ElasticSlotSnapshotEntry] = []
    private(set) var exactSlotRefills = 0

    init(
        totalSlots: Int,
        bytesPerSlotAllModules: Int64,
        segmentBytes: Int64 = Int64(ElasticVRAMConfig.defaultSegmentMiB) << 20,
        floorSlots: Int = ElasticVRAMConfig.floorSlots
    ) {
        let safeSlots = max(0, totalSlots)
        let safePerSlot = max(1, bytesPerSlotAllModules)
        let safeSegBytes = max(safePerSlot, segmentBytes)
        let perSegSlots = max(1, Int(safeSegBytes / safePerSlot))
        let floor = min(safeSlots, max(1, floorSlots))
        var built: [ElasticExpertSegment] = []
        var cursor = 0
        var idx = 0
        while cursor < safeSlots {
            let end = min(safeSlots, cursor + perSegSlots)
            let bytes = (end - cursor) * Int(safePerSlot)
            let seg = ElasticExpertSegment(index: idx, slotRange: cursor ..< end, byteCount: bytes)
            _ = seg.map(wire: false)
            built.append(seg)
            cursor = end
            idx += 1
        }
        self.segmentBytes = safeSegBytes
        self.slotsPerSegment = perSegSlots
        self.totalSlots = safeSlots
        self.floorSlots = floor
        self.totalSegments = built.count
        self.minFloorSegments = max(1, min(built.count, (floor + perSegSlots - 1) / perSegSlots))
        self.segments = built
        self.activeSegments = built.count
    }

    var activeSlotCount: Int {
        guard activeSegments > 0, activeSegments <= segments.count else { return 0 }
        return segments[activeSegments - 1].slotRange.upperBound
    }

    var activeCacheBytes: Int64 {
        segments.prefix(activeSegments).reduce(0) { $0 + Int64($1.byteCount) }
    }

    var fullCacheBytes: Int64 {
        segments.reduce(0) { $0 + Int64($1.byteCount) }
    }

    func recordEvicted(_ entries: [ElasticSlotSnapshotEntry]) {
        evictedSnapshot.append(contentsOf: entries)
    }

    func takeRefillEntries(upToSlot upperSlot: Int) -> [ElasticSlotSnapshotEntry] {
        var refill: [ElasticSlotSnapshotEntry] = []
        var kept: [ElasticSlotSnapshotEntry] = []
        for entry in evictedSnapshot {
            if entry.slot < upperSlot {
                refill.append(entry)
            } else {
                kept.append(entry)
            }
        }
        evictedSnapshot = kept
        return refill
    }

    func setActiveSegmentCount(_ target: Int, wire: Bool) {
        let clamped = min(totalSegments, max(minFloorSegments, target))
        if clamped < activeSegments {
            for idx in clamped ..< activeSegments {
                segments[idx].unmap()
            }
        } else if clamped > activeSegments {
            for idx in activeSegments ..< clamped {
                _ = segments[idx].map(wire: wire)
            }
        }
        activeSegments = clamped
    }

    func incrementExactRefills(_ count: Int) {
        exactSlotRefills += max(0, count)
    }
}

extension ExpertStore {
    func enableElasticArena(
        segmentMiB: Int = ElasticVRAMConfig.defaultSegmentMiB,
        floorSlots: Int = ElasticVRAMConfig.floorSlots,
        customSegmentBytes: Int64? = nil
    ) {
        let perSlot = layouts.reduce(ByteCount.zero) { $0 + $1.expertBytes }.rawValue
        let slotCount = modules.count > 0 ? modules[0].table.capacity : 0
        let segBytes = customSegmentBytes ?? ElasticVRAMConfig.byteCount(mib: max(ElasticVRAMConfig.minSegmentMiB, segmentMiB))
        elasticArena = ElasticExpertArena(
            totalSlots: slotCount,
            bytesPerSlotAllModules: max(1, perSlot),
            segmentBytes: segBytes,
            floorSlots: floorSlots
        )
    }

    func adjustElasticVRAM(
        reserveMiB: Int?,
        freeMemoryBytes: Int64
    ) -> ElasticVRAMStatus {
        if elasticArena == nil {
            enableElasticArena()
        }
        guard let arena = elasticArena else {
            return ElasticVRAMStatus(
                status: "ok",
                reserveMiB: reserveMiB,
                cache: .init(vramFreeMiB: Int(max(0, freeMemoryBytes) >> 20))
            )
        }
        let targetReserveBytes = ElasticVRAMConfig.byteCount(mib: reserveMiB ?? 0)
        let targetSegs: Int
        if reserveMiB == nil {
            targetSegs = arena.totalSegments
        } else {
            targetSegs = ElasticSegmentPlanner.targetSegments(
                currentActive: arena.activeSegments,
                totalSegments: arena.totalSegments,
                segmentBytes: arena.segmentBytes,
                minFloorSegments: arena.minFloorSegments,
                freeBytes: freeMemoryBytes,
                reserveBytes: targetReserveBytes
            )
        }
        var postFreeBytes = max(0, freeMemoryBytes)
        if targetSegs < arena.activeSegments {
            let released = shrinkElasticArena(arena, toSegments: targetSegs)
            let (total, overflow) = postFreeBytes.addingReportingOverflow(released)
            postFreeBytes = overflow ? .max : total
        } else if targetSegs > arena.activeSegments {
            let acquired = growElasticArena(arena, toSegments: targetSegs)
            postFreeBytes = ByteCount(postFreeBytes).remaining(after: ByteCount(acquired)).rawValue
        }
        return ElasticVRAMStatus(
            status: "ok",
            reserveMiB: reserveMiB,
            cache: .init(
                expertSlots: arena.activeSlotCount,
                expertSlotsFull: arena.totalSlots,
                expertCacheMiB: Int(arena.activeCacheBytes >> 20),
                expertCacheFullMiB: Int(arena.fullCacheBytes >> 20),
                vramFreeMiB: Int(postFreeBytes >> 20)
            ),
            segments: .init(
                promptChunk: ElasticVRAMConfig.floorPromptChunkTokens,
                segmentMiB: Int(max(1, arena.segmentBytes >> 20)),
                activeSegments: arena.activeSegments,
                totalSegments: arena.totalSegments,
                exactSlotRefills: arena.exactSlotRefills
            )
        )
    }

    private func shrinkElasticArena(_ arena: ElasticExpertArena, toSegments target: Int) -> Int64 {
        drainAllInFlight()
        synchronizeAllSlotWrites()
        let prevSlots = arena.activeSlotCount
        let prevBytes = arena.activeCacheBytes
        arena.setActiveSegmentCount(target, wire: false)
        let newSlots = arena.activeSlotCount
        guard newSlots < prevSlots else { return 0 }
        var evicted: [ElasticSlotSnapshotEntry] = []
        for modIdx in 0 ..< modules.count {
            let layer = groups[groupIndex(module: modIdx)].layer
            let pairs = modules[modIdx].table.evictSlotRange(newSlots ..< prevSlots)
            for pair in pairs {
                evicted.append(ElasticSlotSnapshotEntry(module: modIdx, slot: pair.slot, layer: layer, expert: pair.expert))
            }
        }
        arena.recordEvicted(evicted)
        gpuSlotMaps.invalidateAll()
        cacheMaskBank.invalidateAll()
        return max(0, prevBytes - arena.activeCacheBytes)
    }

    private func growElasticArena(_ arena: ElasticExpertArena, toSegments target: Int) -> Int64 {
        let prevBytes = arena.activeCacheBytes
        let shouldWire = wiredBytes > .zero
        arena.setActiveSegmentCount(target, wire: shouldWire)
        let newSlots = arena.activeSlotCount
        let refillEntries = arena.takeRefillEntries(upToSlot: newSlots)
        var loadRequests: [ExpertReader.Request] = []
        var refilled = 0
        for entry in refillEntries {
            guard entry.module >= 0, entry.module < modules.count else { continue }
            let targetExpert = resolveRefillExpert(module: entry.module, preferred: entry.expert)
            guard let targetExpert,
                  let load = modules[entry.module].table.fillExactSlot(expert: targetExpert, slot: entry.slot)
            else { continue }
            loadRequests += requests(module: entry.module, [load])
            refilled += 1
        }
        if !loadRequests.isEmpty {
            ExpertReader.read(loadRequests)
        }
        arena.incrementExactRefills(refilled)
        gpuSlotMaps.invalidateAll()
        cacheMaskBank.invalidateAll()
        return max(0, arena.activeCacheBytes - prevBytes)
    }

    private func resolveRefillExpert(module: Int, preferred: Int) -> Int? {
        if modules[module].table.slot(of: preferred) == nil {
            return preferred
        }
        let numExperts = layouts[module].numExperts
        return (0 ..< numExperts).first { modules[module].table.slot(of: $0) == nil }
    }
}
