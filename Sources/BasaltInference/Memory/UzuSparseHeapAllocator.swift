import BasaltCore
import Foundation
import Metal

public enum UzuSparsePageGranularity: Int, Sendable, CaseIterable, Codable {
    case kb16 = 16_384
    case kb64 = 65_536
    case kb256 = 262_144

    public var metalPageSize: MTLSparsePageSize {
        switch self {
        case .kb16: .size16
        case .kb64: .size64
        case .kb256: .size256
        }
    }

    public var byteCount: Int { rawValue }
}

public struct UzuHeapPageAllocation: Sendable, Equatable, Hashable {
    public let heapID: Int
    public let pageRange: Range<Int>

    public init(heapID: Int, pageRange: Range<Int>) {
        self.heapID = heapID
        self.pageRange = pageRange
    }
}

public struct UzuSparseBufferHandle: Sendable, Equatable, Hashable {
    public let id: UInt64
    public let virtualCapacityBytes: Int
    public let mappedBytes: Int
    public let pageSize: UzuSparsePageGranularity
    public let backingMode: UzuHeapBackingMode

    public init(
        id: UInt64,
        virtualCapacityBytes: Int,
        mappedBytes: Int,
        pageSize: UzuSparsePageGranularity,
        backingMode: UzuHeapBackingMode
    ) {
        self.id = id
        self.virtualCapacityBytes = virtualCapacityBytes
        self.mappedBytes = mappedBytes
        self.pageSize = pageSize
        self.backingMode = backingMode
    }
}

public struct UzuTransientAliasHandle: Sendable, Equatable, Hashable {
    public let id: UInt64
    public let offsetBytes: Int
    public let sizeBytes: Int
    public let heapBacked: Bool

    public init(id: UInt64, offsetBytes: Int, sizeBytes: Int, heapBacked: Bool) {
        self.id = id
        self.offsetBytes = offsetBytes
        self.sizeBytes = sizeBytes
        self.heapBacked = heapBacked
    }
}

public enum UzuHeapBackingMode: String, Sendable, Codable, Equatable {
    case metal4PlacementSparse = "metal4_placement_sparse"
    case trackedVirtualOnly = "tracked_virtual_only"
}

public struct UzuSparseHeapStats: Sendable, Codable, Equatable {
    public let heapCount: Int
    public let totalHeapBytes: Int
    public let mappedPageBytes: Int
    public let peakMappedBytes: Int
    public let activeSparseBuffers: Int
    public let activeTransientBuffers: Int
    public let transientAliasPeakBytes: Int
}

public struct UzuSparseHeapCore: Sendable, Equatable {
    public let pageSize: UzuSparsePageGranularity
    public let pagesPerHeap: Int
    public let transientHeapBytes: Int

    private var nextHeapID: Int = 0
    private var nextHandleID: UInt64 = 1
    private var freePageRanges: [Int: [Range<Int>]] = [:]
    private var transientFreeRanges: [Range<Int>]
    private var transientAllocations: [UInt64: Range<Int>] = [:]
    private var sparseMappings: [UInt64: [UzuHeapPageAllocation]] = [:]
    private var sparseMappedCounts: [UInt64: Int] = [:]
    private var sparseCapacities: [UInt64: Int] = [:]
    public private(set) var mappedPages: Int = 0
    public private(set) var peakMappedBytes: Int = 0
    public private(set) var transientPeakBytes: Int = 0

    public init(
        pageSize: UzuSparsePageGranularity = .kb64,
        pagesPerHeap: Int = 64,
        transientHeapBytes: Int = 16 * 1_048_576
    ) {
        self.pageSize = pageSize
        self.pagesPerHeap = max(1, pagesPerHeap)
        let alignedTransient = max(pageSize.byteCount, transientHeapBytes)
        self.transientHeapBytes = alignedTransient
        self.transientFreeRanges = [0 ..< alignedTransient]
    }

    public var heapCount: Int { freePageRanges.count }

    public var stats: UzuSparseHeapStats {
        let heapBytes = freePageRanges.count * pagesPerHeap * pageSize.byteCount
        return UzuSparseHeapStats(
            heapCount: freePageRanges.count,
            totalHeapBytes: heapBytes,
            mappedPageBytes: mappedPages * pageSize.byteCount,
            peakMappedBytes: peakMappedBytes,
            activeSparseBuffers: sparseCapacities.count,
            activeTransientBuffers: transientAllocations.count,
            transientAliasPeakBytes: transientPeakBytes
        )
    }

    public static func alignUp(_ value: Int, alignment: Int) -> Int {
        let step = max(1, alignment)
        let clamped = max(1, value)
        let rem = clamped % step
        if rem == 0 { return clamped }
        let (sum, ov) = clamped.addingReportingOverflow(step - rem)
        return ov ? (Int.max - (Int.max % step)) : sum
    }

    public func virtualCapacityBytes(for bufferID: UInt64) -> Int? {
        sparseCapacities[bufferID]
    }

    public mutating func registerSparseBuffer(capacityBytes: Int) -> UInt64 {
        let id = nextHandleID
        nextHandleID &+= 1
        let aligned = Self.alignUp(capacityBytes, alignment: pageSize.byteCount)
        sparseCapacities[id] = aligned
        sparseMappings[id] = []
        sparseMappedCounts[id] = 0
        return id
    }

    public mutating func planMapPages(bufferID: UInt64, targetBytes: Int) -> (
        allocations: [UzuHeapPageAllocation],
        startPageIndex: Int,
        newHeapsNeeded: [Int]
    ) {
        guard let capacity = sparseCapacities[bufferID] else { return ([], 0, []) }
        let clampedBytes = min(max(0, targetBytes), capacity)
        let pageBytes = pageSize.byteCount
        let targetPages = clampedBytes == 0 ? 0 : ((clampedBytes - 1) / pageBytes + 1)
        let currentPages = sparseMappedCounts[bufferID, default: 0]
        guard targetPages > currentPages else { return ([], currentPages, []) }
        let needed = targetPages - currentPages
        let (allocations, createdHeaps) = allocatePages(count: needed)
        sparseMappings[bufferID, default: []].append(contentsOf: allocations)
        sparseMappedCounts[bufferID] = targetPages
        return (allocations, currentPages, createdHeaps)
    }

    public mutating func rollbackMapPages(bufferID: UInt64, allocations: [UzuHeapPageAllocation], previousPageCount: Int) {
        guard !allocations.isEmpty, sparseCapacities[bufferID] != nil else { return }
        let dropCount = allocations.count
        if var existing = sparseMappings[bufferID], existing.count >= dropCount {
            existing.removeLast(dropCount)
            sparseMappings[bufferID] = existing
        }
        sparseMappedCounts[bufferID] = previousPageCount
        for alloc in allocations {
            freePages(alloc)
        }
    }

    public mutating func releaseSparseBuffer(id: UInt64) -> Int {
        let pageCount = sparseMappedCounts.removeValue(forKey: id) ?? 0
        sparseCapacities.removeValue(forKey: id)
        if let allocations = sparseMappings.removeValue(forKey: id) {
            for alloc in allocations {
                freePages(alloc)
            }
        }
        return pageCount
    }

    public mutating func allocateTransient(byteCount: Int, alignment: Int = 256) -> (id: UInt64, range: Range<Int>)? {
        let safeAlign = max(1, alignment)
        let alignedSize = Self.alignUp(byteCount, alignment: safeAlign)
        for idx in transientFreeRanges.indices {
            let candidate = transientFreeRanges[idx]
            let rem = candidate.lowerBound % safeAlign
            let alignedStart = rem == 0 ? candidate.lowerBound : (candidate.lowerBound + (safeAlign - rem))
            let (end, endOv) = alignedStart.addingReportingOverflow(alignedSize)
            guard !endOv, end <= candidate.upperBound else { continue }
            let id = nextHandleID
            nextHandleID &+= 1
            let allocated = alignedStart ..< end
            transientFreeRanges.remove(at: idx)
            if alignedStart > candidate.lowerBound {
                transientFreeRanges.insert(candidate.lowerBound ..< alignedStart, at: idx)
            }
            if end < candidate.upperBound {
                let insertIdx = alignedStart > candidate.lowerBound ? idx + 1 : idx
                transientFreeRanges.insert(end ..< candidate.upperBound, at: insertIdx)
            }
            transientAllocations[id] = allocated
            let used = transientAllocations.values.reduce(0) { $0 + $1.count }
            transientPeakBytes = max(transientPeakBytes, used)
            return (id, allocated)
        }
        return nil
    }

    public mutating func freeTransient(id: UInt64) {
        guard let freed = transientAllocations.removeValue(forKey: id) else { return }
        transientFreeRanges.append(freed)
        transientFreeRanges = Self.coalesceRanges(transientFreeRanges)
    }

    private mutating func allocatePages(count: Int) -> ([UzuHeapPageAllocation], [Int]) {
        var remaining = count
        var out: [UzuHeapPageAllocation] = []
        var createdHeaps: [Int] = []
        for heapID in freePageRanges.keys.sorted() where remaining > 0 {
            var ranges = freePageRanges[heapID] ?? []
            var idx = 0
            while remaining > 0, idx < ranges.count {
                let span = ranges[idx]
                let take = min(remaining, span.count)
                out.append(UzuHeapPageAllocation(heapID: heapID, pageRange: span.lowerBound ..< (span.lowerBound + take)))
                remaining -= take
                if take == span.count {
                    ranges.remove(at: idx)
                } else {
                    ranges[idx] = (span.lowerBound + take) ..< span.upperBound
                    idx += 1
                }
            }
            freePageRanges[heapID] = ranges
        }
        while remaining > 0 {
            let heapID = nextHeapID
            nextHeapID += 1
            createdHeaps.append(heapID)
            let take = min(remaining, pagesPerHeap)
            out.append(UzuHeapPageAllocation(heapID: heapID, pageRange: 0 ..< take))
            freePageRanges[heapID] = take < pagesPerHeap ? [take ..< pagesPerHeap] : []
            remaining -= take
        }
        mappedPages += count
        peakMappedBytes = max(peakMappedBytes, mappedPages * pageSize.byteCount)
        return (out, createdHeaps)
    }

    private mutating func freePages(_ alloc: UzuHeapPageAllocation) {
        mappedPages = max(0, mappedPages - alloc.pageRange.count)
        var ranges = freePageRanges[alloc.heapID] ?? []
        ranges.append(alloc.pageRange)
        freePageRanges[alloc.heapID] = Self.coalesceRanges(ranges)
    }

    private static func coalesceRanges(_ ranges: [Range<Int>]) -> [Range<Int>] {
        let sorted = ranges.filter { !$0.isEmpty }.sorted { $0.lowerBound < $1.lowerBound }
        var merged: [Range<Int>] = []
        for range in sorted {
            if let last = merged.last, last.upperBound >= range.lowerBound {
                merged[merged.count - 1] = last.lowerBound ..< max(last.upperBound, range.upperBound)
            } else {
                merged.append(range)
            }
        }
        return merged
    }
}

public actor UzuSparseHeapAllocator {
    private let device: (any MTLDevice)?
    private let sparseQueue: (any MTL4CommandQueue)?
    private var core: UzuSparseHeapCore
    private var sparseHeaps: [Int: any MTLHeap] = [:]
    private var sparseBuffers: [UInt64: any MTLBuffer] = [:]
    private var transientHeap: (any MTLHeap)?
    private var transientBuffers: [UInt64: any MTLBuffer] = [:]
    private var backingModes: [UInt64: UzuHeapBackingMode] = [:]

    public init(
        device: (any MTLDevice)? = MTLCreateSystemDefaultDevice(),
        pageSize: UzuSparsePageGranularity = .kb64,
        pagesPerHeap: Int = 64,
        transientHeapBytes: Int = 16 * 1_048_576
    ) {
        self.device = device
        self.sparseQueue = (device?.supportsFamily(.metal4) == true) ? device?.makeMTL4CommandQueue() : nil
        self.core = UzuSparseHeapCore(
            pageSize: pageSize,
            pagesPerHeap: pagesPerHeap,
            transientHeapBytes: transientHeapBytes
        )
        if let device {
            let desc = MTLHeapDescriptor()
            desc.type = .placement
            desc.storageMode = .private
            desc.size = core.transientHeapBytes
            self.transientHeap = device.makeHeap(descriptor: desc)
        }
    }

    public func currentStats() -> UzuSparseHeapStats {
        core.stats
    }

    public func createSparseBuffer(capacityBytes: Int) -> UzuSparseBufferHandle {
        let id = core.registerSparseBuffer(capacityBytes: capacityBytes)
        let aligned = core.virtualCapacityBytes(for: id) ?? UzuSparseHeapCore.alignUp(capacityBytes, alignment: core.pageSize.byteCount)
        var mode: UzuHeapBackingMode = .trackedVirtualOnly
        if let device,
           sparseQueue != nil,
           let buffer = device.makeBuffer(
               length: aligned,
               options: .storageModePrivate,
               placementSparsePageSize: core.pageSize.metalPageSize
           ) {
            sparseBuffers[id] = buffer
            mode = .metal4PlacementSparse
        }
        backingModes[id] = mode
        return UzuSparseBufferHandle(
            id: id,
            virtualCapacityBytes: aligned,
            mappedBytes: 0,
            pageSize: core.pageSize,
            backingMode: mode
        )
    }

    public func mapSparseBuffer(id: UInt64, upToBytes: Int) throws(BasaltError) -> UzuSparseBufferHandle {
        guard let virtualCap = core.virtualCapacityBytes(for: id) else {
            throw .inferenceError("UzuSparseHeapAllocator unknown sparse buffer id \(id)")
        }
        let plan = core.planMapPages(bufferID: id, targetBytes: upToBytes)
        let mode = backingModes[id] ?? .trackedVirtualOnly
        if mode == .metal4PlacementSparse,
           let device,
           let queue = sparseQueue,
           let buffer = sparseBuffers[id] {
            var createdHeaps: [(Int, any MTLHeap)] = []
            for heapID in plan.newHeapsNeeded {
                guard let heap = makeSparsePlacementHeap(device: device) else {
                    core.rollbackMapPages(bufferID: id, allocations: plan.allocations, previousPageCount: plan.startPageIndex)
                    throw .inferenceError("UzuSparseHeapAllocator failed to allocate placement MTLHeap")
                }
                createdHeaps.append((heapID, heap))
            }
            for (heapID, heap) in createdHeaps {
                sparseHeaps[heapID] = heap
            }
            var pageCursor = plan.startPageIndex
            for alloc in plan.allocations {
                let pageCount = alloc.pageRange.count
                let op = MTL4UpdateSparseBufferMappingOperation(
                    mode: .map,
                    bufferRange: NSRange(location: pageCursor, length: pageCount),
                    heapOffset: alloc.pageRange.lowerBound
                )
                queue.updateMappings(buffer: buffer, heap: sparseHeaps[alloc.heapID], operations: [op])
                pageCursor += pageCount
            }
        }
        let mappedBytes = (plan.startPageIndex + plan.allocations.reduce(0) { $0 + $1.pageRange.count }) * core.pageSize.byteCount
        return UzuSparseBufferHandle(
            id: id,
            virtualCapacityBytes: virtualCap,
            mappedBytes: mappedBytes,
            pageSize: core.pageSize,
            backingMode: mode
        )
    }

    public func releaseSparseBuffer(id: UInt64) {
        let mappedPages = core.releaseSparseBuffer(id: id)
        let mode = backingModes.removeValue(forKey: id)
        if mode == .metal4PlacementSparse,
           mappedPages > 0,
           let queue = sparseQueue,
           let buffer = sparseBuffers.removeValue(forKey: id) {
            let op = MTL4UpdateSparseBufferMappingOperation(
                mode: .unmap,
                bufferRange: NSRange(location: 0, length: mappedPages),
                heapOffset: 0
            )
            queue.updateMappings(buffer: buffer, heap: nil, operations: [op])
        } else {
            sparseBuffers.removeValue(forKey: id)
        }
    }

    public func allocateTransientBuffer(byteCount: Int, alignment: Int = 256) throws(BasaltError) -> UzuTransientAliasHandle {
        guard let allocation = core.allocateTransient(byteCount: byteCount, alignment: alignment) else {
            throw .inferenceError("UzuSparseHeapAllocator transient heap exhausted for \(byteCount) bytes")
        }
        var heapBacked = false
        if let transientHeap,
           let buf = transientHeap.makeBuffer(
               length: allocation.range.count,
               options: .storageModePrivate,
               offset: allocation.range.lowerBound
           ) {
            transientBuffers[allocation.id] = buf
            heapBacked = true
        }
        return UzuTransientAliasHandle(
            id: allocation.id,
            offsetBytes: allocation.range.lowerBound,
            sizeBytes: allocation.range.count,
            heapBacked: heapBacked
        )
    }

    public func releaseTransientBuffer(id: UInt64) {
        if let buf = transientBuffers.removeValue(forKey: id) {
            buf.makeAliasable()
        }
        core.freeTransient(id: id)
    }

    private func makeSparsePlacementHeap(device: any MTLDevice) -> (any MTLHeap)? {
        let desc = MTLHeapDescriptor()
        desc.type = .placement
        desc.storageMode = .private
        desc.size = core.pagesPerHeap * core.pageSize.byteCount
        desc.sparsePageSize = core.pageSize.metalPageSize
        desc.maxCompatiblePlacementSparsePageSize = core.pageSize.metalPageSize
        return device.makeHeap(descriptor: desc)
    }
}
